# -*- coding: utf-8 -*-
"""
reranker_verifier.py
对比式语义重排器与事实一致性校验分支：
1. ContrastiveReranker: 提取 9 维词元延迟交互不变特征，融合语义得分与图谱路径置信度重排并过滤硬负噪声；
2. FactConsistencyVerifier: 提取 8 维跨语句蕴含与实体/数值核验特征，检测幻觉并生成结构化纠偏提示。
"""

import re
from typing import Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from modules.bilingual_encoder import BilingualContrastiveEncoder, extract_multilingual_tokens


def _latin_overlap_ratio(q_text: str, d_text: str) -> float:
    ql = set(re.findall(r"[a-z]{2,}[a-z0-9_-]*", q_text.lower()))
    dl = set(re.findall(r"[a-z]{2,}[a-z0-9_-]*", d_text.lower()))
    if not ql or not dl:
        return 0.0
    return float(len(ql & dl) / max(len(ql), 1))


def _extract_numbers(text: str) -> set:
    return set(re.findall(r"\d+(?:\.\d+)?", text))


def _grounding_overlap_features(claim: str, evidence: str) -> List[float]:
    c_toks = set(extract_multilingual_tokens(claim))
    e_toks = set(extract_multilingual_tokens(evidence))
    if not c_toks:
        return [0.0, 0.0, 1.0, 0.0]

    tok_cover = len(c_toks & e_toks) / max(len(c_toks), 1)
    c_latin = set(re.findall(r"[a-z]{2,}[a-z0-9_-]*", claim.lower()))
    e_latin = set(re.findall(r"[a-z]{2,}[a-z0-9_-]*", evidence.lower()))
    latin_cover = (len(c_latin & e_latin) / len(c_latin)) if c_latin else tok_cover

    c_nums = _extract_numbers(claim)
    e_nums = _extract_numbers(evidence)
    num_consistent = (len(c_nums & e_nums) / len(c_nums)) if c_nums else 1.0
    len_ratio = min(len(c_toks) / max(len(e_toks), 1), 1.5)
    return [float(tok_cover), float(latin_cover), float(num_consistent), float(len_ratio)]


class ContrastiveReranker(nn.Module):
    """结合词元延迟交互特征与对比排序损失的跨语种重排器"""

    def __init__(self, encoder: BilingualContrastiveEncoder, filter_thresh: float = 0.24):
        super().__init__()
        self.encoder = encoder
        self.filter_thresh = filter_thresh
        self.scorer = nn.Sequential(
            nn.Linear(9, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(32, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )

    def _compute_pair_features(self, queries: List[str], docs: List[str], freeze_encoder: bool = True) -> torch.Tensor:
        device = next(self.scorer.parameters()).device
        _, _, q_idfs = self.encoder.tokenizer.encode_batch(queries, device=device)

        if freeze_encoder:
            with torch.no_grad():
                u_q = self.encoder(queries, device=device)
                u_d = self.encoder(docs, device=device)
                tq, mq = self.encoder.encode_token_level(queries, device=device)
                td, md = self.encoder.encode_token_level(docs, device=device)
        else:
            u_q = self.encoder(queries, device=device)
            u_d = self.encoder(docs, device=device)
            tq, mq = self.encoder.encode_token_level(queries, device=device)
            td, md = self.encoder.encode_token_level(docs, device=device)

        global_cos = (u_q * u_d).sum(dim=-1, keepdim=True)
        sim_mat = torch.bmm(tq, td.transpose(1, 2))
        sim_mat = sim_mat.masked_fill(md.unsqueeze(1) == 0.0, -1e4)
        max_per_qtok, _ = sim_mat.max(dim=2)

        valid_cnt = torch.clamp(mq.sum(dim=1, keepdim=True), min=1.0)
        mean_maxsim = (max_per_qtok * mq).sum(dim=1, keepdim=True) / valid_cnt

        idf_denom = torch.clamp((mq * q_idfs).sum(dim=1, keepdim=True), min=1e-6)
        idf_maxsim = (max_per_qtok * mq * q_idfs).sum(dim=1, keepdim=True) / idf_denom
        idf_aligned_cov = (((max_per_qtok >= 0.45).float() * mq * q_idfs).sum(dim=1, keepdim=True)) / idf_denom

        masked_q = max_per_qtok.masked_fill(mq == 0.0, -1e4)
        max_maxsim, _ = masked_q.max(dim=1, keepdim=True)

        top3, _ = torch.topk(masked_q, k=min(3, tq.shape[1]), dim=1)
        top3 = torch.where(top3 < -100.0, torch.zeros_like(top3), top3).mean(dim=1, keepdim=True)
        aligned_hits = ((max_per_qtok >= 0.42).float() * mq).sum(dim=1, keepdim=True) / valid_cnt

        latin_ov = torch.tensor(
            [[_latin_overlap_ratio(q, d)] for q, d in zip(queries, docs)],
            dtype=torch.float32,
            device=device,
        )
        alignment_gap = top3 - mean_maxsim
        return torch.cat(
            [global_cos, idf_maxsim, mean_maxsim, max_maxsim, top3, idf_aligned_cov, aligned_hits, latin_ov, alignment_gap],
            dim=-1,
        )

    def forward(self, queries: List[str], docs: List[str], freeze_encoder: bool = True) -> torch.Tensor:
        return self.scorer(self._compute_pair_features(queries, docs, freeze_encoder=freeze_encoder)).squeeze(-1)

    @staticmethod
    def contrastive_rerank_loss(
        pos_logits: torch.Tensor,
        hard_neg_logits: torch.Tensor,
        rand_neg_logits: torch.Tensor,
        margin: float = 0.8,
    ) -> torch.Tensor:
        bce_pos = F.binary_cross_entropy_with_logits(pos_logits, torch.ones_like(pos_logits))
        bce_hard = F.binary_cross_entropy_with_logits(hard_neg_logits, torch.zeros_like(hard_neg_logits))
        bce_rand = F.binary_cross_entropy_with_logits(rand_neg_logits, torch.zeros_like(rand_neg_logits))
        margin_hard = F.relu(margin - (pos_logits - hard_neg_logits)).mean()
        margin_rand = F.relu(margin - (pos_logits - rand_neg_logits)).mean()
        return bce_pos + 0.9 * bce_hard + 0.4 * bce_rand + 0.9 * margin_hard + 0.4 * margin_rand

    @torch.no_grad()
    def rerank_and_filter(
        self,
        query: str,
        candidates: List[Dict],
        top_k: int = 3,
        apply_filter: bool = True,
        kg_weight: float = 0.28,
    ) -> Tuple[List[Dict], List[Dict]]:
        if not candidates:
            return [], []
        self.eval()
        doc_texts = [c["text"] for c in candidates]
        probs = torch.sigmoid(self.forward([query] * len(doc_texts), doc_texts, freeze_encoder=True)).cpu().tolist()

        scored = []
        for cand, p in zip(candidates, probs):
            item = dict(cand)
            item["rerank_prob"] = round(float(p), 4)
            dense_s = float(cand.get("dense_score", 0.0))
            kg_s = float(cand.get("kg_score", 0.0))
            base_rank = 0.65 * float(p) + 0.35 * dense_s
            item["rank_score"] = round((1.0 - kg_weight) * base_rank + kg_weight * kg_s, 4) if kg_s > 0 else round(base_rank, 4)
            scored.append(item)

        scored.sort(key=lambda x: x["rank_score"], reverse=True)
        if not apply_filter:
            return scored[:top_k], scored[top_k:]

        top1_p = scored[0]["rerank_prob"]
        kept = [
            d for d in scored[:top_k]
            if (d["rerank_prob"] >= self.filter_thresh and d["rerank_prob"] >= (top1_p - 0.40)) or d.get("kg_score", 0.0) >= 0.45
        ]
        filtered = [d for d in scored if d not in kept]
        if not kept and scored[0]["rerank_prob"] >= 0.16:
            kept, filtered = [scored[0]], scored[1:]
        return kept, filtered


class FactConsistencyVerifier(nn.Module):
    """基于关系蕴含与数值/实体锚定的事实验证与幻觉诊断分支"""

    def __init__(self, encoder: BilingualContrastiveEncoder, fact_thresh: float = 0.48):
        super().__init__()
        self.encoder = encoder
        self.fact_thresh = fact_thresh
        self.nli_head = nn.Sequential(
            nn.Linear(8, 24),
            nn.LayerNorm(24),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(24, 12),
            nn.GELU(),
            nn.Linear(12, 1),
        )

    def _build_features(self, claims: List[str], evidences: List[str], freeze_encoder: bool = True) -> torch.Tensor:
        device = next(self.nli_head.parameters()).device
        if freeze_encoder:
            with torch.no_grad():
                u_c = self.encoder(claims, device=device)
                u_e = self.encoder(evidences, device=device)
                tc, mc = self.encoder.encode_token_level(claims, device=device)
                te, me = self.encoder.encode_token_level(evidences, device=device)
        else:
            u_c = self.encoder(claims, device=device)
            u_e = self.encoder(evidences, device=device)
            tc, mc = self.encoder.encode_token_level(claims, device=device)
            te, me = self.encoder.encode_token_level(evidences, device=device)

        cos_sim = (u_c * u_e).sum(dim=-1, keepdim=True)
        sim_mat = torch.bmm(tc, te.transpose(1, 2))
        sim_mat = sim_mat.masked_fill(me.unsqueeze(1) == 0.0, -1e4)
        max_per_ctok, _ = sim_mat.max(dim=2)
        valid_cnt = torch.clamp(mc.sum(dim=1, keepdim=True), min=1.0)
        mean_maxsim = (max_per_ctok * mc).sum(dim=1, keepdim=True) / valid_cnt

        masked_c = max_per_ctok.masked_fill(mc == 0.0, -1e4)
        top4, _ = torch.topk(masked_c, k=min(4, tc.shape[1]), dim=1)
        top4 = torch.where(top4 < -100.0, torch.zeros_like(top4), top4).mean(dim=1, keepdim=True)
        claim_hits = ((max_per_ctok >= 0.45).float() * mc).sum(dim=1, keepdim=True) / valid_cnt

        lex_feats = torch.tensor(
            [_grounding_overlap_features(c, e) for c, e in zip(claims, evidences)],
            dtype=torch.float32,
            device=device,
        )
        return torch.cat([cos_sim, mean_maxsim, top4, claim_hits, lex_feats], dim=-1)

    def forward(self, claims: List[str], evidences: List[str], freeze_encoder: bool = True) -> torch.Tensor:
        return self.nli_head(self._build_features(claims, evidences, freeze_encoder=freeze_encoder)).squeeze(-1)

    @staticmethod
    def contrastive_fact_loss(
        pos_logits: torch.Tensor,
        halluc_logits: torch.Tensor,
        mismatch_logits: torch.Tensor,
        margin: float = 1.1,
    ) -> torch.Tensor:
        bce_pos = F.binary_cross_entropy_with_logits(pos_logits, torch.ones_like(pos_logits))
        bce_hal = F.binary_cross_entropy_with_logits(halluc_logits, torch.zeros_like(halluc_logits))
        bce_mis = F.binary_cross_entropy_with_logits(mismatch_logits, torch.zeros_like(mismatch_logits))
        margin_hal = F.relu(margin - (pos_logits - halluc_logits)).mean()
        margin_mis = F.relu(margin - (pos_logits - mismatch_logits)).mean()
        return bce_pos + bce_hal + 0.8 * bce_mis + 0.8 * margin_hal + 0.6 * margin_mis

    @torch.no_grad()
    def verify_and_diagnose(self, draft_answer: str, evidence_docs: List[Dict]) -> Dict[str, object]:
        if not evidence_docs:
            return {
                "is_consistent": False,
                "consistency_score": 0.0,
                "best_doc": None,
                "hallucination_hint": "[HALLUCINATION_ALERT] 过滤后缺乏高置信支撑文档，禁止参数猜测，建议拒答。",
            }

        self.eval()
        ev_texts = [d["text"] for d in evidence_docs]
        logits = self.forward([draft_answer] * len(ev_texts), ev_texts, freeze_encoder=True)
        probs = torch.sigmoid(logits).cpu().tolist()

        best_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
        best_prob = float(probs[best_idx])
        best_doc = evidence_docs[best_idx]

        tok_cov, _, num_ok, _ = _grounding_overlap_features(draft_answer, best_doc["text"])
        composite_score = 0.60 * best_prob + 0.25 * tok_cov + 0.15 * num_ok
        is_consistent = (composite_score >= self.fact_thresh) and (num_ok >= 0.8) and (tok_cov >= 0.18)

        hint = ""
        if not is_consistent:
            reasons = []
            if best_prob < self.fact_thresh:
                reasons.append(f"语义蕴含支持度偏低(p={best_prob:.2f})")
            if num_ok < 0.8:
                reasons.append("检测到数值陈述与证据冲突")
            if tok_cov < 0.18:
                reasons.append("核心概念词元未锚定参考证据")
            reason_str = "、".join(reasons) if reasons else "综合一致性低于安全阈值"
            hint = (
                f"[HALLUCINATION_ALERT] {reason_str}（得分={composite_score:.2f} < {self.fact_thresh:.2f}）。"
                f"请依据精选证据 [{best_doc['doc_id']}] 重构回答。"
            )

        return {
            "is_consistent": bool(is_consistent),
            "consistency_score": round(float(composite_score), 4),
            "best_doc": best_doc,
            "hallucination_hint": hint,
        }
