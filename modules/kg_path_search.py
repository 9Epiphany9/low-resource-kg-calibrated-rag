# -*- coding: utf-8 -*-
"""
kg_path_search.py
知识图谱多跳路径搜索模块（源自 ep3，适配低资源跨语种检索增强）：
1. KGStateSpace: 形式化状态空间 M = <S, A, T, G>，强制已访问实体防环路剪枝；
2. SemanticHeuristic: 利用双语编码器（及可选 FDCU 校准）计算查询与图谱实体节点的跨语种语义启发代价 h(n)；
3. 三大搜索内核：
   - BFS（盲目宽度优先搜索基线）
   - A* 启发式搜索（f(n) = g(n) + h(n) 优先队列剪枝搜索）
   - MCTS 蒙特卡洛树搜索（UCT 选择 - 扩展 - 启发式模拟 - 回溯）
"""

from collections import deque
from dataclasses import dataclass, field
import heapq
import itertools
import math
import random
import time
from typing import Callable, Dict, List, Optional, Set, Tuple

import torch
import torch.nn.functional as F

from data.bilingual_kg import BilingualKnowledgeGraph, extract_query_seed_entities


@dataclass
class KGSearchState:
    current_entity: str
    path: List[Tuple[str, str, str]] = field(default_factory=list)
    visited: Set[str] = field(default_factory=set)
    depth: int = 0
    g_cost: float = 0.0

    def clone_and_apply(self, rel: str, target: str, step_cost: float = 1.0) -> "KGSearchState":
        new_path = list(self.path)
        new_path.append((self.current_entity, rel, target))
        new_visited = set(self.visited)
        new_visited.add(target)
        return KGSearchState(
            current_entity=target,
            path=new_path,
            visited=new_visited,
            depth=self.depth + 1,
            g_cost=self.g_cost + step_cost,
        )


@dataclass
class KGPathCandidate:
    doc_id: str
    path: List[Tuple[str, str, str]]
    score: float
    depth: int


@dataclass
class KGSearchOutput:
    algorithm: str
    seed_entities: List[str]
    candidates: List[KGPathCandidate]
    doc_scores: Dict[str, float]
    expanded_nodes: int
    generated_nodes: int
    search_time_ms: float


class KGSemanticScorer:
    """预编码图谱实体文本，为 A*/MCTS 提供跨语种语义启发打分（支持特征校准开关）。"""

    def __init__(self, kg: BilingualKnowledgeGraph, encoder, calibrator=None):
        self.kg = kg
        self.encoder = encoder
        self.calibrator = calibrator
        self.entities = list(kg.entity_types.keys())
        self.ent_to_idx = {e: i for i, e in enumerate(self.entities)}
        self._build_entity_cache()

    @torch.no_grad()
    def _build_entity_cache(self):
        self.encoder.eval()
        texts = []
        for ent in self.entities:
            aliases = " ".join(self.kg.entity_aliases.get(ent, []))
            texts.append(f"{ent} {aliases}".strip())
        embs = []
        for i in range(0, len(texts), 64):
            embs.append(self.encoder(texts[i : i + 64]))
        raw_mat = torch.cat(embs, dim=0)
        if self.calibrator is not None:
            self.ent_embs = self.calibrator.calibrate_documents(raw_mat)
        else:
            self.ent_embs = raw_mat

    @torch.no_grad()
    def score_query_to_entities(self, query: str) -> Dict[str, float]:
        self.encoder.eval()
        q_emb = self.encoder([query])
        if self.calibrator is not None:
            q_emb, _ = self.calibrator.calibrate_queries(q_emb)
        sims = (q_emb @ self.ent_embs.T).squeeze(0).cpu().tolist()
        return {ent: float(s) for ent, s in zip(self.entities, sims)}


class KGMultiHopSearcher:
    """图谱多跳路径搜索控制器（BFS / A* / MCTS）"""

    TYPE_REMAINING_HOPS = {
        "SeedConcept": 2.4,
        "Mechanism": 1.4,
        "CoreEntity": 0.7,
        "Distractor": 1.6,
        "DomainHub": 3.5,
        "Document": 0.0,
    }

    def __init__(
        self,
        kg: BilingualKnowledgeGraph,
        semantic_scorer: KGSemanticScorer,
        max_depth: int = 4,
    ):
        self.kg = kg
        self.scorer = semantic_scorer
        self.max_depth = max_depth

    def _get_legal_actions(self, state: KGSearchState) -> List[Tuple[str, str]]:
        if state.depth >= self.max_depth:
            return []
        actions = []
        for rel, target in self.kg.get_outgoing_edges(state.current_entity):
            if target not in state.visited:
                actions.append((rel, target))
        return actions

    def _is_goal(self, entity: str) -> bool:
        return self.kg.get_entity_type(entity) == "Document"

    def _heuristic_cost(self, state: KGSearchState, ent_sims: Dict[str, float]) -> float:
        etype = self.kg.get_entity_type(state.current_entity)
        if etype == "Document":
            return 0.0
        dist_prior = self.TYPE_REMAINING_HOPS.get(etype, 2.0)
        sem = max(0.0, ent_sims.get(state.current_entity, 0.0))
        # 对 Hub 与混淆边施加拓扑惩罚，引导 A* 优先沿真实机理多跳路径推进
        hub_penalty = 1.6 if etype == "DomainHub" else 0.0
        dis_penalty = 0.65 if etype == "Distractor" else 0.0
        return max(0.0, dist_prior - 1.35 * sem + hub_penalty + dis_penalty)

    def _path_confidence(self, path: List[Tuple[str, str, str]], ent_sims: Dict[str, float]) -> float:
        if not path:
            return 0.0
        # 聚合中间实体与查询的语义相似度并结合路径长度衰减
        node_scores = []
        for (_, rel, tail) in path:
            if self.kg.get_entity_type(tail) == "Document":
                continue
            s = ent_sims.get(tail, 0.0)
            if rel == "易混关联":
                s -= 0.12
            elif rel in ("涉及机理", "核心效应"):
                s += 0.12
            node_scores.append(s)
        mean_sem = sum(node_scores) / max(len(node_scores), 1)
        # 归一化到 [0, 1] 置信区间
        return round(max(0.0, min(1.0, 0.45 + 0.85 * mean_sem - 0.04 * len(path))), 4)

    def search(self, query: str, algorithm: str = "astar", top_k_paths: int = 3) -> KGSearchOutput:
        algo = algorithm.lower().strip()
        seeds = extract_query_seed_entities(query, self.kg)
        if not seeds:
            return KGSearchOutput(
                algorithm=algo,
                seed_entities=[],
                candidates=[],
                doc_scores={},
                expanded_nodes=0,
                generated_nodes=0,
                search_time_ms=0.0,
            )

        ent_sims = self.scorer.score_query_to_entities(query)
        t0 = time.perf_counter()

        if algo == "bfs":
            cands, exp_n, gen_n = self._run_bfs(seeds, ent_sims, max_hits=6)
        elif algo == "mcts":
            cands, exp_n, gen_n = self._run_mcts(seeds, ent_sims, num_sims=36, max_hits=4)
        else:
            cands, exp_n, gen_n = self._run_astar(seeds, ent_sims, max_hits=4)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        cands.sort(key=lambda c: c.score, reverse=True)

        # 每个文档保留最高置信路径
        best_per_doc: Dict[str, KGPathCandidate] = {}
        for c in cands:
            if c.doc_id not in best_per_doc or c.score > best_per_doc[c.doc_id].score:
                best_per_doc[c.doc_id] = c

        top_cands = sorted(best_per_doc.values(), key=lambda c: c.score, reverse=True)[:top_k_paths]
        doc_scores = {c.doc_id: c.score for c in top_cands}

        return KGSearchOutput(
            algorithm=algo,
            seed_entities=seeds,
            candidates=top_cands,
            doc_scores=doc_scores,
            expanded_nodes=exp_n,
            generated_nodes=gen_n,
            search_time_ms=round(elapsed_ms, 3),
        )

    def _run_bfs(
        self, seeds: List[str], ent_sims: Dict[str, float], max_hits: int = 6
    ) -> Tuple[List[KGPathCandidate], int, int]:
        queue = deque()
        visited_global: Set[str] = set()
        for s in seeds:
            st = KGSearchState(current_entity=s, visited={s})
            queue.append(st)
            visited_global.add(s)

        hits: List[KGPathCandidate] = []
        expanded = 0
        generated = len(seeds)

        while queue and len(hits) < max_hits and expanded < 160:
            curr = queue.popleft()
            if self._is_goal(curr.current_entity):
                hits.append(
                    KGPathCandidate(
                        doc_id=curr.current_entity,
                        path=curr.path,
                        score=self._path_confidence(curr.path, ent_sims),
                        depth=curr.depth,
                    )
                )
                continue

            expanded += 1
            for rel, tgt in self._get_legal_actions(curr):
                if tgt not in visited_global or self._is_goal(tgt):
                    visited_global.add(tgt)
                    nxt = curr.clone_and_apply(rel, tgt)
                    generated += 1
                    queue.append(nxt)

        return hits, expanded, generated

    def _run_astar(
        self, seeds: List[str], ent_sims: Dict[str, float], max_hits: int = 4
    ) -> Tuple[List[KGPathCandidate], int, int]:
        counter = itertools.count()
        open_heap = []
        best_g: Dict[str, float] = {}

        for s in seeds:
            st = KGSearchState(current_entity=s, visited={s})
            h = self._heuristic_cost(st, ent_sims)
            heapq.heappush(open_heap, (st.g_cost + h, next(counter), st))
            best_g[s] = 0.0

        hits: List[KGPathCandidate] = []
        expanded = 0
        generated = len(seeds)

        while open_heap and len(hits) < max_hits and expanded < 80:
            _, _, curr = heapq.heappop(open_heap)
            if self._is_goal(curr.current_entity):
                hits.append(
                    KGPathCandidate(
                        doc_id=curr.current_entity,
                        path=curr.path,
                        score=self._path_confidence(curr.path, ent_sims),
                        depth=curr.depth,
                    )
                )
                continue

            expanded += 1
            for rel, tgt in self._get_legal_actions(curr):
                step_cost = 1.6 if rel in ("所属领域", "包含概念") else (1.25 if rel == "易混关联" else 0.9)
                nxt = curr.clone_and_apply(rel, tgt, step_cost=step_cost)
                generated += 1
                prev = best_g.get(tgt)
                if prev is not None and prev <= nxt.g_cost and not self._is_goal(tgt):
                    continue
                best_g[tgt] = nxt.g_cost
                h = self._heuristic_cost(nxt, ent_sims)
                heapq.heappush(open_heap, (nxt.g_cost + h, next(counter), nxt))

        return hits, expanded, generated

    def _run_mcts(
        self, seeds: List[str], ent_sims: Dict[str, float], num_sims: int = 36, max_hits: int = 4
    ) -> Tuple[List[KGPathCandidate], int, int]:
        rng = random.Random(42)

        class _Node:
            def __init__(self, state: KGSearchState, parent=None):
                self.state = state
                self.parent = parent
                self.children: List[_Node] = []
                self.untried: Optional[List[Tuple[str, str]]] = None
                self.visits = 0
                self.value = 0.0

            def uct_child(self, c: float = 1.2) -> "_Node":
                best, best_sc = None, -1e9
                for ch in self.children:
                    if ch.visits == 0:
                        return ch
                    sc = (ch.value / ch.visits) + c * math.sqrt(math.log(max(self.visits, 1)) / ch.visits)
                    if sc > best_sc:
                        best_sc, best = sc, ch
                return best

        root = _Node(KGSearchState(current_entity="__ROOT__", visited=set(seeds)))
        root.untried = [("起点选择", s) for s in seeds]

        hits: List[KGPathCandidate] = []
        seen_docs: Set[str] = set()
        expanded = 0
        generated = len(seeds)

        for _ in range(num_sims):
            node = root
            # 1. Selection
            while node.state.depth < self.max_depth and not self._is_goal(node.state.current_entity):
                if node.untried is None:
                    acts = self._get_legal_actions(node.state)
                    # 按启发相似度逆序，让高潜动作优先扩展
                    acts.sort(key=lambda a: ent_sims.get(a[1], 0.0) - (0.3 if a[0] == "易混关联" else 0.0))
                    node.untried = acts
                if node.untried:
                    break
                if not node.children:
                    break
                node = node.uct_child()

            # 2. Expansion
            if node.untried:
                rel, tgt = node.untried.pop()
                if node.state.current_entity == "__ROOT__":
                    nxt_state = KGSearchState(current_entity=tgt, visited={tgt}, depth=0, g_cost=0.0)
                else:
                    nxt_state = node.state.clone_and_apply(rel, tgt)
                child = _Node(nxt_state, parent=node)
                node.children.append(child)
                expanded += 1
                generated += 1
                node = child

            # 3. Simulation / Rollout
            sim_state = node.state
            while sim_state.depth < self.max_depth and not self._is_goal(sim_state.current_entity):
                acts = self._get_legal_actions(sim_state)
                if not acts:
                    break
                # 启发引导 rollout
                best_act = max(
                    acts,
                    key=lambda a: ent_sims.get(a[1], 0.0)
                    + (0.35 if self._is_goal(a[1]) else 0.0)
                    - (0.40 if self.kg.get_entity_type(a[1]) == "DomainHub" else 0.0)
                    + rng.uniform(-0.05, 0.05),
                )
                sim_state = sim_state.clone_and_apply(best_act[0], best_act[1])

            if self._is_goal(sim_state.current_entity):
                reward = self._path_confidence(sim_state.path, ent_sims)
                if sim_state.current_entity not in seen_docs:
                    seen_docs.add(sim_state.current_entity)
                    hits.append(
                        KGPathCandidate(
                            doc_id=sim_state.current_entity,
                            path=sim_state.path,
                            score=reward,
                            depth=sim_state.depth,
                        )
                    )
            else:
                reward = max(0.0, 0.25 + 0.5 * ent_sims.get(sim_state.current_entity, 0.0))

            # 4. Backpropagation
            cur = node
            while cur is not None:
                cur.visits += 1
                cur.value += reward
                cur = cur.parent

            if len(hits) >= max_hits:
                break

        return hits, expanded, generated
