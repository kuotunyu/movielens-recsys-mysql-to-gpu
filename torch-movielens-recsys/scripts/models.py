"""模型定義(單一事實來源):BiasedMF / GMF / NeuMF / 閉式阻尼 bias。"""

from __future__ import annotations

import torch
import torch.nn as nn


class BiasedMF(nn.Module):
    """r̂ = μ + b_u + b_i + p_u·q_i;μ 固定為 train 均值不學習(bias 語意乾淨)。"""

    def __init__(self, n_users: int, n_items: int, dim: int = 64, mu: float = 0.0):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, dim)
        self.item_emb = nn.Embedding(n_items, dim)
        self.user_bias = nn.Embedding(n_users, 1)
        self.item_bias = nn.Embedding(n_items, 1)
        std = 0.1 / dim ** 0.5  # 初始內積雜訊 ~0.01,起點貼近 bias model
        nn.init.normal_(self.user_emb.weight, std=std)
        nn.init.normal_(self.item_emb.weight, std=std)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)
        self.register_buffer("mu", torch.tensor(float(mu)))

    def forward(self, u: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
        dot = (self.user_emb(u) * self.item_emb(i)).sum(-1)
        return self.mu + self.user_bias(u).squeeze(-1) + self.item_bias(i).squeeze(-1) + dot

    def l2_batch(self, u: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
        """顯式 in-batch L2(Koren 原始目標函數;AdamW 會衰減未出現在 batch 的向量)。"""
        return (self.user_emb(u).pow(2).sum(-1) + self.item_emb(i).pow(2).sum(-1)
                + self.user_bias(u).squeeze(-1).pow(2)
                + self.item_bias(i).squeeze(-1).pow(2)).mean()


class GMF(nn.Module):
    """score = h·(p_u ⊙ q_i),輸出 logit(配 BCEWithLogits)。"""

    def __init__(self, n_users: int, n_items: int, dim: int = 32):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, dim)
        self.item_emb = nn.Embedding(n_items, dim)
        self.h = nn.Linear(dim, 1, bias=True)
        nn.init.normal_(self.user_emb.weight, std=0.01)
        nn.init.normal_(self.item_emb.weight, std=0.01)

    def forward(self, u: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
        return self.h(self.user_emb(u) * self.item_emb(i)).squeeze(-1)


class NeuMF(nn.Module):
    """GMF 分支(獨立 embedding d=32)+ MLP 分支(embedding 各 d=64 → [128,64,32])
    → concat(32+32) → Linear → logit。joint from scratch(原論文另有預訓練)。"""

    def __init__(self, n_users: int, n_items: int, gmf_dim: int = 32, mlp_dim: int = 64):
        super().__init__()
        self.gmf_user = nn.Embedding(n_users, gmf_dim)
        self.gmf_item = nn.Embedding(n_items, gmf_dim)
        self.mlp_user = nn.Embedding(n_users, mlp_dim)
        self.mlp_item = nn.Embedding(n_items, mlp_dim)
        self.mlp = nn.Sequential(
            nn.Linear(2 * mlp_dim, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
        )
        self.out = nn.Linear(gmf_dim + 32, 1)
        for emb in (self.gmf_user, self.gmf_item, self.mlp_user, self.mlp_item):
            nn.init.normal_(emb.weight, std=0.01)

    def forward(self, u: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
        gmf = self.gmf_user(u) * self.gmf_item(i)
        mlp = self.mlp(torch.cat([self.mlp_user(u), self.mlp_item(i)], dim=-1))
        return self.out(torch.cat([gmf, mlp], dim=-1)).squeeze(-1)


@torch.no_grad()
def damped_bias(u: torch.Tensor, i: torch.Tensor, r: torch.Tensor,
                n_users: int, n_items: int, mu: float,
                lam_i: float = 25.0, lam_u: float = 10.0) -> tuple[torch.Tensor, torch.Tensor]:
    """閉式阻尼平均(Netflix Prize 經典):先 item 後 user,恰兩趟。
    b_i = Σ_{u∈R(i)}(r-μ) / (λ_i+|R(i)|);b_u = Σ_{i∈R(u)}(r-μ-b_i) / (λ_u+|R(u)|)。"""
    dev = r.device
    cnt_i = torch.zeros(n_items, device=dev).scatter_add_(0, i, torch.ones_like(r))
    sum_i = torch.zeros(n_items, device=dev).scatter_add_(0, i, r - mu)
    b_i = sum_i / (lam_i + cnt_i)
    cnt_u = torch.zeros(n_users, device=dev).scatter_add_(0, u, torch.ones_like(r))
    sum_u = torch.zeros(n_users, device=dev).scatter_add_(0, u, r - mu - b_i[i])
    b_u = sum_u / (lam_u + cnt_u)
    return b_u, b_i
