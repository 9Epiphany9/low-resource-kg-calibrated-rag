# -*- coding: utf-8 -*-
"""
pipeline.py
统一可消融推理流水线与训练调度模块：
- NativeLLMPipeline（原生无检索基线）
- MonoRAGPipeline（单语 BM25 稀疏检索基线）
- UnifiedCalibratedKGRAGPipeline（本文整合系统：双语对比编码 + FDCU 特征校准 + A*/MCTS 图谱路径引导 + 对比重排 + 事实一致性校验）
"""

import math
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from data.bilingual_kg import BilingualKnowledgeGraph
from modules.bilingual_encoder import (
    BilingualContrastiveEncoder,
    MultilingualNgramTokenizer,
    extract_multilingual_tokens,
)
from modules.feature_calibrator import DomainPriorBank, FeatureDistributionCalibrator
from modules.kg_path_search import KGMultiHopSearcher, KGSemanticScorer
from modules.reranker_verifier import ContrastiveReranker, FactConsistencyVerifier
from modules.generator import LowResourceGenerator


def train_unified_components(dataset: Dict, seed: int = 42) -> Tuple[
    BilingualContrastiveEncoder,
    DomainPriorBank,
    FeatureDistributionCalibrator,
    ContrastiveReranker,
    FactConsistencyVerifier,
    Dict[str, list],
]:
    """训练双语编码器、构建 FDCU 领域先验库、训练对比重排器与事实验证分支。"""
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)

    anchors = dataset["bilingual_anchors"]
    train_items = dataset["train_items"]

    shared_tech_terms = [
        "pcr", "transformer", "rlhf", "bm25", "moe", "onnx", "el nino",
        "nmc", "ccs", "led", "co2", "cnn", "softmax", "rag", "lora", "resnet", "maml",
    ]
    all_anchors = list(anchors) + [(t, t) for t in shared_tech_terms]

    anchor_texts = []
    for sw, zh in all_anchors:
        anchor_texts.extend([sw, zh])
    train_texts = []
    for it in train_items:
        train_texts.extend([it["sw_question"], it["gold_doc"], it["hard_neg"], it["gold_fact"]])

    tokenizer = MultilingualNgramTokenizer(max_len=56)
    tokenizer.build_vocab(anchor_texts, min_freq=1)
    tokenizer.build_vocab(train_texts, min_freq=3)

    encoder = BilingualContrastiveEncoder(tokenizer, embed_dim=96, dropout=0.15)
    reranker = ContrastiveReranker(encoder, filter_thresh=0.24)
    verifier = FactConsistencyVerifier(encoder, fact_thresh=0.48)

    history = {"encoder_loss": [], "reranker_loss": [], "verifier_loss": []}

    # Stage 1: 双语对比语义编码器
    opt_enc = torch.optim.AdamW(encoder.parameters(), lr=0.010, weight_decay=1e-4)
    sw_anchors = [a[0] for a in all_anchors]
    zh_anchors = [a[1] for a in all_anchors]
    tr_q = [it["sw_question"] for it in train_items]
    tr_pos = [it["gold_doc"] for it in train_items]
    tr_hn = [it["hard_neg"] for it in train_items]

    for ep in range(1, 81):
        encoder.train()
        opt_enc.zero_grad()
        loss_anchor = encoder.infonce_contrastive_loss(encoder(sw_anchors), encoder(zh_anchors), temperature=0.08)
        loss_qa = encoder.infonce_contrastive_loss(
            encoder(tr_q), encoder(tr_pos), hard_neg_emb=encoder(tr_hn), temperature=0.10, hard_weight=1.4
        )
        loss = 0.85 * loss_anchor + 0.15 * loss_qa
        loss.backward()
        opt_enc.step()
        history["encoder_loss"].append(round(float(loss.item()), 4))

    # Stage 1.5: 构建 FDCU 领域先验库（利用训练集双语问答对与领域标签）
    encoder.eval()
    with torch.no_grad():
        prior_texts = tr_pos + tr_q
        prior_domains = [it["domain"] for it in train_items] * 2
        prior_embs = encoder(prior_texts)
    prior_bank = DomainPriorBank(feature_dim=encoder.embed_dim, tukey_beta=0.65, shrink_lambda=0.35)
    prior_bank.fit(prior_embs, prior_domains)
    calibrator = FeatureDistributionCalibrator(prior_bank, top_k=2, gamma=0.16, whiten_alpha=0.30)

    # Stage 2: 对比式重排器
    opt_rr = torch.optim.AdamW(reranker.scorer.parameters(), lr=0.004, weight_decay=0.05)
    n_tr = len(train_items)
    for ep in range(1, 29):
        reranker.train()
        opt_rr.zero_grad()
        rand_idx = [(i + int(rng.randint(1, n_tr))) % n_tr for i in range(n_tr)]
        tr_rand = [train_items[j]["gold_doc"] for j in rand_idx]
        loss_rr = reranker.contrastive_rerank_loss(
            reranker(tr_q, tr_pos, freeze_encoder=True),
            reranker(tr_q, tr_hn, freeze_encoder=True),
            reranker(tr_q, tr_rand, freeze_encoder=True),
            margin=0.8,
        )
        loss_rr.backward()
        opt_rr.step()
        history["reranker_loss"].append(round(float(loss_rr.item()), 4))

    # Stage 3: 事实一致性校验分支
    opt_fv = torch.optim.AdamW(verifier.nli_head.parameters(), lr=0.005, weight_decay=0.03)
    tr_fact = [it["gold_fact"] for it in train_items]
    tr_hal = [it["hallucination_prior"] for it in train_items]
    c_pos, e_pos = tr_fact + tr_pos, tr_pos + tr_pos
    c_hal, e_hal = tr_hal + tr_hal, tr_pos + tr_hn
    c_mis, e_mis = tr_fact + tr_pos, tr_hn + tr_hn

    for ep in range(1, 33):
        verifier.train()
        opt_fv.zero_grad()
        loss_fv = verifier.contrastive_fact_loss(
            verifier(c_pos, e_pos, freeze_encoder=True),
            verifier(c_hal, e_hal, freeze_encoder=True),
            verifier(c_mis, e_mis, freeze_encoder=True),
            margin=1.1,
        )
        loss_fv.backward()
        opt_fv.step()
        history["verifier_loss"].append(round(float(loss_fv.item()), 4))

    return encoder, prior_bank, calibrator, reranker, verifier, history


class NativeLLMPipeline:
    def __init__(self, generator: LowResourceGenerator):
        self.generator = generator

    def answer(self, item: Dict) -> Dict:
        t0 = time.perf_counter()
        ans = self.generator.generate_native(item)
        return {
            "answer": ans,
            "draft_answer": ans,
            "retrieved_docs": [],
            "filtered_docs": [],
            "kg_paths": [],
            "calibration_info": {},
            "verifier_triggered": False,
            "hallucination_hint": "",
            "consistency_score": 0.0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }


class MonoRAGPipeline:
    """传统单语 BM25 稀疏检索基线"""

    def __init__(self, knowledge_base: List[Dict], generator: LowResourceGenerator, top_k: int = 3):
        self.kb = knowledge_base
        self.generator = generator
        self.top_k = top_k
        self._build_bm25()

    def _build_bm25(self):
        self.doc_tokens = [extract_multilingual_tokens(d["text"]) for d in self.kb]
        self.doc_lens = [len(toks) for toks in self.doc_tokens]
        self.avg_dl = sum(self.doc_lens) / max(len(self.doc_lens), 1)
        df: Dict[str, int] = {}
        for toks in self.doc_tokens:
            for t in set(toks):
                df[t] = df.get(t, 0) + 1
        n_docs = len(self.kb)
        self.idf = {t: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0) for t, freq in df.items()}

    def _bm25_scores(self, query: str) -> List[float]:
        q_toks = extract_multilingual_tokens(query)
        k1, b = 1.5, 0.75
        scores = []
        for idx, toks in enumerate(self.doc_tokens):
            tf_map: Dict[str, int] = {}
            for t in toks:
                tf_map[t] = tf_map.get(t, 0) + 1
            dl = self.doc_lens[idx]
            sc = 0.0
            for qt in q_toks:
                if qt not in tf_map:
                    continue
                tf = tf_map[qt]
                idf = self.idf.get(qt, 0.0)
                sc += idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / max(self.avg_dl, 1.0)))
            scores.append(sc)
        return scores

    def answer(self, item: Dict) -> Dict:
        t0 = time.perf_counter()
        scores = self._bm25_scores(item["sw_question"])
        ranked_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[: self.top_k]
        retrieved = []
        for i in ranked_idx:
            d = dict(self.kb[i])
            d["bm25_score"] = round(float(scores[i]), 4)
            retrieved.append(d)
        ans = self.generator.generate_with_context(item, retrieved, reranked=False)
        return {
            "answer": ans,
            "draft_answer": ans,
            "retrieved_docs": retrieved,
            "filtered_docs": [],
            "kg_paths": [],
            "calibration_info": {},
            "verifier_triggered": False,
            "hallucination_hint": "",
            "consistency_score": 0.0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }


class UnifiedCalibratedKGRAGPipeline:
    """
    整合系统主流水线：
    双语对比语义编码 -> [FDCU 特征校准] -> [A*/MCTS 图谱多跳路径搜索] -> 对比式重排去噪 -> 事实一致性校验闭环
    """

    def __init__(
        self,
        knowledge_base: List[Dict],
        kg: BilingualKnowledgeGraph,
        encoder: BilingualContrastiveEncoder,
        calibrator: FeatureDistributionCalibrator,
        reranker: ContrastiveReranker,
        verifier: FactConsistencyVerifier,
        generator: LowResourceGenerator,
        init_top_n: int = 8,
        final_top_k: int = 3,
        use_calibrator: bool = True,
        use_kg_search: bool = True,
        kg_algorithm: str = "astar",
        use_reranker: bool = True,
        use_verifier: bool = True,
        kg_fusion_alpha: float = 0.25,
    ):
        self.kb = knowledge_base
        self.doc_map = {d["doc_id"]: d for d in self.kb}
        self.kg = kg
        self.encoder = encoder
        self.calibrator = calibrator
        self.reranker = reranker
        self.verifier = verifier
        self.generator = generator
        self.init_top_n = init_top_n
        self.final_top_k = final_top_k
        self.use_calibrator = use_calibrator
        self.use_kg_search = use_kg_search
        self.kg_algorithm = kg_algorithm
        self.use_reranker = use_reranker
        self.use_verifier = use_verifier
        self.kg_fusion_alpha = kg_fusion_alpha

        self._build_dense_index()
        kg_scorer = KGSemanticScorer(kg, encoder, calibrator=calibrator if use_calibrator else None)
        self.kg_searcher = KGMultiHopSearcher(kg, kg_scorer, max_depth=4)

    @torch.no_grad()
    def _build_dense_index(self):
        self.encoder.eval()
        texts = [d["text"] for d in self.kb]
        embs, tok_embs, tok_masks = [], [], []
        for i in range(0, len(texts), 64):
            batch = texts[i : i + 64]
            embs.append(self.encoder(batch))
            th, tm = self.encoder.encode_token_level(batch)
            tok_embs.append(th)
            tok_masks.append(tm)
        self.raw_kb_embeddings = torch.cat(embs, dim=0)
        self.cal_kb_embeddings = self.calibrator.calibrate_documents(self.raw_kb_embeddings)
        self.kb_tok_embs = torch.cat(tok_embs, dim=0)
        self.kb_tok_masks = torch.cat(tok_masks, dim=0)

    @torch.no_grad()
    def retrieve_and_reason(self, query: str) -> Dict:
        self.encoder.eval()
        q_raw = self.encoder([query])
        cal_meta = {}

        if self.use_calibrator:
            q_cal, metas = self.calibrator.calibrate_queries(q_raw)
            cal_meta = metas[0] if metas else {}
            global_comb = (q_cal @ self.cal_kb_embeddings.T).squeeze(0)
        else:
            global_comb = (q_raw @ self.raw_kb_embeddings.T).squeeze(0)

        tq, mq = self.encoder.encode_token_level([query])
        n_kb = self.kb_tok_embs.shape[0]
        sim_mat = torch.bmm(tq.expand(n_kb, -1, -1), self.kb_tok_embs.transpose(1, 2))
        sim_mat = sim_mat.masked_fill(self.kb_tok_masks.unsqueeze(1) == 0.0, -1e4)
        max_per_qtok, _ = sim_mat.max(dim=2)
        mean_maxsim = (max_per_qtok * mq).sum(dim=1) / torch.clamp(mq.sum(dim=1), min=1.0)

        dense_scores = 0.50 * global_comb + 0.50 * mean_maxsim

        # 图谱多跳路径搜索（A* / MCTS / BFS）
        kg_out = None
        kg_doc_scores: Dict[str, float] = {}
        kg_paths_payload: List[Dict] = []
        if self.use_kg_search:
            kg_out = self.kg_searcher.search(query, algorithm=self.kg_algorithm, top_k_paths=3)
            kg_doc_scores = kg_out.doc_scores
            for cand in kg_out.candidates:
                kg_paths_payload.append({
                    "doc_id": cand.doc_id,
                    "score": cand.score,
                    "depth": cand.depth,
                    "path": cand.path,
                })

        # 将图谱路径得分融合至粗召回分数并补充图谱命中候选
        combined_scores = dense_scores.clone()
        if kg_doc_scores:
            for idx, doc in enumerate(self.kb):
                kg_s = kg_doc_scores.get(doc["doc_id"], 0.0)
                if kg_s > 0.0:
                    combined_scores[idx] = (1.0 - self.kg_fusion_alpha) * combined_scores[idx] + self.kg_fusion_alpha * kg_s

        n_cand = min(self.init_top_n, len(self.kb))
        top_vals, top_idxs = torch.topk(combined_scores, k=n_cand)
        cand_map: Dict[str, Dict] = {}
        for val, idx in zip(top_vals.cpu().tolist(), top_idxs.cpu().tolist()):
            item = dict(self.kb[idx])
            item["dense_score"] = round(float(dense_scores[idx].item()), 4)
            item["kg_score"] = round(float(kg_doc_scores.get(item["doc_id"], 0.0)), 4)
            item["combined_score"] = round(float(val), 4)
            cand_map[item["doc_id"]] = item

        # 若图谱路径发现了未被 Top-N 覆盖的候选文档，补充进精排候选池
        for did, kg_s in kg_doc_scores.items():
            if did in self.doc_map and did not in cand_map:
                idx = next(i for i, d in enumerate(self.kb) if d["doc_id"] == did)
                item = dict(self.doc_map[did])
                item["dense_score"] = round(float(dense_scores[idx].item()), 4)
                item["kg_score"] = round(float(kg_s), 4)
                item["combined_score"] = round(float(combined_scores[idx].item()), 4)
                cand_map[did] = item

        init_cands = sorted(cand_map.values(), key=lambda x: x["combined_score"], reverse=True)

        if not self.use_reranker:
            kept, filtered = init_cands[: self.final_top_k], init_cands[self.final_top_k :]
        else:
            kept, filtered = self.reranker.rerank_and_filter(
                query, init_cands, top_k=self.final_top_k, apply_filter=True, kg_weight=0.28 if self.use_kg_search else 0.0
            )

        return {
            "kept_docs": kept,
            "filtered_docs": filtered,
            "kg_paths": kg_paths_payload,
            "kg_stats": {
                "algorithm": kg_out.algorithm if kg_out else "none",
                "seed_entities": kg_out.seed_entities if kg_out else [],
                "expanded_nodes": kg_out.expanded_nodes if kg_out else 0,
                "generated_nodes": kg_out.generated_nodes if kg_out else 0,
                "search_time_ms": kg_out.search_time_ms if kg_out else 0.0,
            },
            "calibration_info": cal_meta,
        }

    def answer(self, item: Dict) -> Dict:
        t0 = time.perf_counter()
        reason_out = self.retrieve_and_reason(item["sw_question"])
        kept_docs = reason_out["kept_docs"]
        filtered_docs = reason_out["filtered_docs"]
        kg_paths = reason_out["kg_paths"]

        draft = self.generator.generate_with_context(
            item, kept_docs, reranked=self.use_reranker, kg_paths=kg_paths
        )

        final_answer = draft
        verifier_triggered = False
        halluc_hint = ""
        verify_info = {"is_consistent": True, "consistency_score": 1.0}

        if self.use_verifier:
            verify_info = self.verifier.verify_and_diagnose(draft, kept_docs)
            if not verify_info["is_consistent"]:
                verifier_triggered = True
                halluc_hint = verify_info["hallucination_hint"]
                final_answer = self.generator.revise_with_hint(
                    item, draft, halluc_hint, verify_info["best_doc"]
                )

        return {
            "answer": final_answer,
            "draft_answer": draft,
            "retrieved_docs": kept_docs,
            "filtered_docs": filtered_docs,
            "kg_paths": kg_paths,
            "kg_stats": reason_out["kg_stats"],
            "calibration_info": reason_out["calibration_info"],
            "verifier_triggered": verifier_triggered,
            "hallucination_hint": halluc_hint,
            "consistency_score": verify_info.get("consistency_score", 0.0),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
