# -*- coding: utf-8 -*-
"""
bilingual_encoder.py
双语对比语义编码器（Bilingual Contrastive Semantic Encoder）：
- 针对低资源语种（Swahili 词缀剥离）与高资源中文/英文文档构建受控多粒度词表；
- 采用 IDF 加权池化与残差投影层映射至共享单位语义球面；
- 通过双语锚点对齐损失与难负样本感知 InfoNCE 对比损失联合训练。
"""

import math
import re
from typing import Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

SW_STOPWORDS = {
    "je", "ni", "nini", "ya", "wa", "za", "la", "cha", "vya", "kwa", "na", "katika",
    "vipi", "gani", "au", "kama", "kuwa", "pia", "sana", "tu", "bila", "kuhusu",
    "kupitia", "wakati", "baada", "kabla", "kwenye", "hii", "hiyo", "hizi", "hilo",
    "aina", "ipi", "zipi", "ngapi", "nani", "yapi", "wapi", "ili", "zaidi", "kuliko",
    "kati", "baina", "huathiri", "husababisha", "huweza", "hutumika", "husaidia",
    "hufanya", "ina", "yana", "ziko", "ana", "wana", "huleta", "hupata", "hutoa",
}

ZH_STOPWORDS = {
    "的", "了", "在", "是", "和", "与", "对", "为", "中", "及", "等", "并", "但",
    "其", "而", "可", "使", "由", "于", "或", "且", "将", "把", "被", "从", "向",
    "至", "到", "较", "很", "更", "最", "通过", "进行", "能够", "可以", "主要",
    "通常", "由于", "因此", "从而", "以及", "同时", "属于", "表现", "出现", "产生",
}


def extract_multilingual_tokens(text: str) -> List[str]:
    """提取跨语种核心词元（含 Swahili 常见前缀/后缀剥离与中文 unigram/bigram）。"""
    text_low = text.lower().strip()
    tokens: List[str] = []

    latin_words = re.findall(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*", text_low)
    for w in latin_words:
        if w in SW_STOPWORDS:
            continue
        tokens.append(w)
        if w.isalpha() and len(w) >= 6:
            if w.endswith("ni") and len(w) >= 7:
                tokens.append(w[:-2])
            for pref in ("ku", "hu", "mi", "ma", "ki", "vi", "wa", "mu"):
                if w.startswith(pref) and len(w) - len(pref) >= 4:
                    tokens.append(w[len(pref) :])
                    break

    zh_spans = re.findall(r"[\u4e00-\u9fff]+", text_low)
    for span in zh_spans:
        for ch in span:
            if ch not in ZH_STOPWORDS:
                tokens.append(ch)
        for i in range(len(span) - 1):
            bg = span[i : i + 2]
            if bg not in ZH_STOPWORDS:
                tokens.append(bg)

    return tokens if tokens else ["<unk>"]


class MultilingualNgramTokenizer:
    """受控双语子词词表与逆文档频率（IDF）计算器。"""

    def __init__(self, max_len: int = 56):
        self.max_len = max_len
        self.vocab: Dict[str, int] = {"<pad>": 0, "<unk>": 1}
        self.idf_weights: List[float] = [0.0, 1.0]

    def build_vocab(self, texts: List[str], min_freq: int = 1):
        df: Dict[str, int] = {}
        for t in texts:
            for tok in set(extract_multilingual_tokens(t)):
                df[tok] = df.get(tok, 0) + 1

        n_docs = max(len(texts), 1)
        for tok, freq in sorted(df.items()):
            if freq >= min_freq and tok not in self.vocab:
                self.vocab[tok] = len(self.vocab)
                self.idf_weights.append(float(math.log((n_docs + 1.0) / (freq + 1.0)) + 1.0))

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode_batch(
        self, texts: List[str], device: torch.device = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_ids, batch_masks, batch_idfs = [], [], []
        pad_id = self.vocab["<pad>"]

        for t in texts:
            toks = extract_multilingual_tokens(t)[: self.max_len]
            ids, idfs, mask = [], [], []
            for tok in toks:
                if tok in self.vocab:
                    tid = self.vocab[tok]
                    ids.append(tid)
                    idfs.append(self.idf_weights[tid])
                    mask.append(1.0)
            if not ids:
                ids, idfs, mask = [pad_id], [0.0], [1.0]

            pad_len = self.max_len - len(ids)
            if pad_len > 0:
                ids.extend([pad_id] * pad_len)
                idfs.extend([0.0] * pad_len)
                mask.extend([0.0] * pad_len)

            batch_ids.append(ids[: self.max_len])
            batch_idfs.append(idfs[: self.max_len])
            batch_masks.append(mask[: self.max_len])

        return (
            torch.tensor(batch_ids, dtype=torch.long, device=device),
            torch.tensor(batch_masks, dtype=torch.float32, device=device),
            torch.tensor(batch_idfs, dtype=torch.float32, device=device),
        )


class BilingualContrastiveEncoder(nn.Module):
    """双语对比语义共享编码器。"""

    def __init__(self, tokenizer: MultilingualNgramTokenizer, embed_dim: int = 96, dropout: float = 0.15):
        super().__init__()
        self.tokenizer = tokenizer
        self.embed_dim = embed_dim

        self.embedding = nn.Embedding(tokenizer.vocab_size, embed_dim, padding_idx=0)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.04)
        with torch.no_grad():
            self.embedding.weight[0].zero_()

        self.drop = nn.Dropout(dropout)
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim, bias=False),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim, bias=False),
        )

    def encode_token_level(self, texts: List[str], device: torch.device = None) -> Tuple[torch.Tensor, torch.Tensor]:
        if device is None:
            device = self.embedding.weight.device
        ids, mask, _ = self.tokenizer.encode_batch(texts, device=device)
        emb = self.embedding(ids)
        tok_h = emb + 0.30 * self.proj(emb)
        return F.normalize(tok_h, p=2, dim=-1), mask

    def forward(self, texts: List[str], device: torch.device = None) -> torch.Tensor:
        if device is None:
            device = self.embedding.weight.device
        ids, mask, idfs = self.tokenizer.encode_batch(texts, device=device)
        emb = self.embedding(ids)
        if self.training:
            emb = self.drop(emb)

        weights = (idfs * mask).unsqueeze(-1)
        denom = torch.clamp(weights.sum(dim=1), min=1e-6)
        pooled = (emb * weights).sum(dim=1) / denom
        out = pooled + 0.35 * self.proj(pooled)
        return F.normalize(out, p=2, dim=-1)

    @staticmethod
    def infonce_contrastive_loss(
        q_emb: torch.Tensor,
        pos_emb: torch.Tensor,
        hard_neg_emb: torch.Tensor = None,
        temperature: float = 0.12,
        hard_weight: float = 1.4,
    ) -> torch.Tensor:
        sim_matrix = (q_emb @ pos_emb.T) / temperature
        if hard_neg_emb is not None:
            hard_sim = ((q_emb * hard_neg_emb).sum(dim=-1, keepdim=True)) / temperature
            logits = torch.cat([sim_matrix, hard_sim * hard_weight], dim=1)
        else:
            logits = sim_matrix
        labels = torch.arange(q_emb.shape[0], device=q_emb.device)
        return F.cross_entropy(logits, labels)
