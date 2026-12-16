# -*- coding: utf-8 -*-
"""
feature_calibrator.py
小样本特征分布校准模块（Feature Distribution Calibration Unit, FDCU，源自 ep4 扩展至跨语种语义空间）：
1. signed_tukey_transform: 对高维语义向量执行符号幂变换，压缩长尾偏度与极端激活维；
2. DomainPriorBank: 基于训练集构建四领域（medical/ai/agriculture/materials）原型均值与 Ledoit-Wolf 收缩协方差先验；
3. FeatureDistributionCalibrator: 结合 Top-K 领域先验收缩均值修正与逆平方根协方差白化（Whitening），
   缓解低资源跨语种编码的各向异性与原型漂移问题。
"""

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn.functional as F


def signed_tukey_transform(x: torch.Tensor, beta: float = 0.65, eps: float = 1e-6) -> torch.Tensor:
    """符号保留 Tukey 幂变换：sign(x) * (|x| + eps)^beta，压缩异质方差并降低偏度。"""
    return torch.sign(x) * torch.pow(torch.abs(x) + eps, beta)


def compute_mean_abs_skewness(x: torch.Tensor) -> float:
    """统计特征各维度的平均绝对偏度，用于量化校准前后的高斯化效果。"""
    if x.shape[0] < 3:
        return 0.0
    mean = x.mean(dim=0, keepdim=True)
    diff = x - mean
    std = torch.sqrt((diff ** 2).mean(dim=0, keepdim=True) + 1e-8)
    skew = ((diff / std) ** 3).mean(dim=0)
    return float(torch.abs(skew).mean().item())


class DomainPriorBank:
    """低资源多领域语义分布先验库：存储各领域原型均值与收缩正则化协方差。"""

    def __init__(self, feature_dim: int, tukey_beta: float = 0.65, shrink_lambda: float = 0.35):
        self.feature_dim = feature_dim
        self.tukey_beta = tukey_beta
        self.shrink_lambda = shrink_lambda
        self.domain_names: List[str] = []
        self.domain_means: Optional[torch.Tensor] = None
        self.domain_covs: Optional[torch.Tensor] = None
        self.global_inv_sqrt: Optional[torch.Tensor] = None
        self.raw_skewness: float = 0.0
        self.tukey_skewness: float = 0.0

    @torch.no_grad()
    def fit(self, embeddings: torch.Tensor, domains: List[str]):
        """从训练集双语文本表征中估计各领域均值原型与收缩协方差。"""
        self.raw_skewness = compute_mean_abs_skewness(embeddings)
        feats = signed_tukey_transform(embeddings, self.tukey_beta)
        feats = F.normalize(feats, p=2, dim=-1)
        self.tukey_skewness = compute_mean_abs_skewness(feats)

        unique_domains = sorted(set(domains))
        self.domain_names = unique_domains
        eye = torch.eye(self.feature_dim, device=feats.device, dtype=feats.dtype)

        means, covs = [], []
        for dom in unique_domains:
            mask = torch.tensor([d == dom for d in domains], device=feats.device)
            cls_feats = feats[mask]
            mu = F.normalize(cls_feats.mean(dim=0, keepdim=True), p=2, dim=-1).squeeze(0)
            centered = cls_feats - mu.unsqueeze(0)
            n = max(cls_feats.shape[0] - 1, 1)
            cov = (centered.T @ centered) / n
            diag_mean = torch.trace(cov) / self.feature_dim
            cov_reg = (1.0 - self.shrink_lambda) * cov + self.shrink_lambda * diag_mean * eye
            means.append(mu)
            covs.append(cov_reg)

        self.domain_means = torch.stack(means, dim=0)
        self.domain_covs = torch.stack(covs, dim=0)

        # 全局收缩白化矩阵 Sigma^{-1/2}，通过谱截断阻尼避免小样本噪声维度放大
        g_centered = feats - feats.mean(dim=0, keepdim=True)
        g_cov = (g_centered.T @ g_centered) / max(feats.shape[0] - 1, 1)
        g_diag = torch.trace(g_cov) / self.feature_dim
        g_reg = 0.35 * g_cov + 0.65 * max(float(g_diag.item()), 1e-3) * eye
        eigvals, eigvecs = torch.linalg.eigh(g_reg)
        eigvals_clamped = torch.clamp(eigvals, min=max(float(g_diag.item()) * 0.5, 1e-3))
        self.global_inv_sqrt = eigvecs @ torch.diag(torch.rsqrt(eigvals_clamped)) @ eigvecs.T


class FeatureDistributionCalibrator:
    """
    特征分布校准器（FDCU）：
    1. 对输入语义向量应用 Tukey 幂变换缓解偏态；
    2. 检索 Top-K 相似领域先验并执行贝叶斯收缩均值修正；
    3. 通过全局收缩协方差白化变换消除向量空间各向异性漂移。
    """

    def __init__(
        self,
        prior_bank: DomainPriorBank,
        top_k: int = 2,
        gamma: float = 0.16,
        whiten_alpha: float = 0.30,
    ):
        self.prior_bank = prior_bank
        self.top_k = top_k
        self.gamma = gamma
        self.whiten_alpha = whiten_alpha

    @torch.no_grad()
    def calibrate_queries(self, embeddings: torch.Tensor) -> Tuple[torch.Tensor, List[Dict]]:
        """对查询向量执行 Tukey + 领域先验收缩校准 + 白化混合。"""
        z_t = signed_tukey_transform(embeddings, self.prior_bank.tukey_beta)
        z_t = F.normalize(z_t, p=2, dim=-1)

        if self.prior_bank.domain_means is None:
            return z_t, [{} for _ in range(embeddings.shape[0])]

        base_means = self.prior_bank.domain_means  # (M, D)
        calibrated_list = []
        meta_list = []

        for idx in range(z_t.shape[0]):
            vec = z_t[idx]
            cos_sim = F.cosine_similarity(vec.unsqueeze(0), base_means, dim=1)
            k = min(self.top_k, base_means.shape[0])
            top_vals, top_idx = torch.topk(cos_sim, k=k)
            weights = F.softmax(top_vals * 6.0, dim=0)

            prior_mu = (weights.unsqueeze(1) * base_means[top_idx]).sum(dim=0)
            # 基于领域先验置信度自适应收缩
            top_conf = float(torch.clamp(top_vals[0], min=0.0, max=1.0).item())
            eff_gamma = self.gamma * (0.5 + 0.5 * top_conf)
            mu_cal = (1.0 - eff_gamma) * vec + eff_gamma * prior_mu

            if self.prior_bank.global_inv_sqrt is not None:
                whitened = self.prior_bank.global_inv_sqrt @ mu_cal
                whitened = F.normalize(whitened, p=2, dim=0)
                mu_cal = F.normalize(mu_cal, p=2, dim=0)
                out_vec = F.normalize((1.0 - self.whiten_alpha) * mu_cal + self.whiten_alpha * whitened, p=2, dim=0)
            else:
                out_vec = F.normalize(mu_cal, p=2, dim=0)

            calibrated_list.append(out_vec)
            meta_list.append({
                "matched_domain": self.prior_bank.domain_names[int(top_idx[0].item())],
                "domain_confidence": round(top_conf, 4),
                "shrinkage_gamma": round(eff_gamma, 4),
            })

        return torch.stack(calibrated_list, dim=0), meta_list

    @torch.no_grad()
    def calibrate_documents(self, embeddings: torch.Tensor) -> torch.Tensor:
        """对知识库文档嵌入执行同构 Tukey 变换与轻量白化对齐，保持空间一致性。"""
        z_t = F.normalize(signed_tukey_transform(embeddings, self.prior_bank.tukey_beta), p=2, dim=-1)
        if self.prior_bank.global_inv_sqrt is None:
            return z_t
        whitened = z_t @ self.prior_bank.global_inv_sqrt.T
        whitened = F.normalize(whitened, p=2, dim=-1)
        return F.normalize((1.0 - self.whiten_alpha) * z_t + self.whiten_alpha * whitened, p=2, dim=-1)
