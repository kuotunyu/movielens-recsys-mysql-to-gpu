"""共用資料工具:parquet → GPU 張量、CSR、精確 rejection 負採樣。"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"


def load_split(name: str, device: str = "cuda") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """回傳 (user_idx int32, movie_idx int32, rating float32);embedding 原生吃 IntTensor。"""
    df = pl.read_parquet(SPLITS / f"{name}.parquet")
    u = torch.from_numpy(df["user_idx"].to_numpy()).to(device)
    i = torch.from_numpy(df["movie_idx"].to_numpy()).to(device)
    r = torch.from_numpy(df["rating"].to_numpy()).to(device)
    return u, i, r


def build_csr(u: torch.Tensor, i: torch.Tensor, n_users: int) -> tuple[torch.Tensor, torch.Tensor]:
    """互動集合 → CSR(indptr[n_users+1], indices),供評估遮罩與負採樣查碰撞。
    依 (user, item) 排序;indices 為 int32。"""
    key = u.long() * (i.max().long() + 1) + i.long()
    order = torch.argsort(key)
    su, si = u[order].long(), i[order]
    counts = torch.bincount(su, minlength=n_users)
    indptr = torch.zeros(n_users + 1, dtype=torch.long, device=u.device)
    indptr[1:] = counts.cumsum(0)
    return indptr, si.contiguous()


def sorted_keys(u: torch.Tensor, i: torch.Tensor, n_items: int) -> torch.Tensor:
    """已互動 (u,i) 的排序組合鍵(int64),供 searchsorted 精確查碰撞。"""
    key = u.long() * n_items + i.long()
    return torch.sort(key).values


def sample_negatives(u_pos: torch.Tensor, keys: torch.Tensor, n_items: int, k: int,
                     generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """每個正例配 k 個「精確不在互動集」的均勻負例(GPU 向量化 rejection)。
    平均 degree 154/59,047 → 碰撞率 ~0.26%,重抽 2–3 輪即全淨。"""
    device = u_pos.device
    u_rep = u_pos.repeat_interleave(k)
    cand = torch.randint(0, n_items, (len(u_rep),), device=device,
                         dtype=torch.int32, generator=generator)
    base_key = u_rep.long() * n_items
    rounds = 0
    while True:
        key = base_key + cand.long()
        pos = torch.searchsorted(keys, key).clamp(max=len(keys) - 1)
        hit = keys[pos] == key
        n_hit = int(hit.sum())
        if n_hit == 0:
            break
        rounds += 1
        if rounds > 50:  # 理論上不可能:護欄防死迴圈
            raise RuntimeError(f"負採樣 rejection 超過 50 輪仍有 {n_hit} 碰撞")
        cand[hit] = torch.randint(0, n_items, (n_hit,), device=device,
                                  dtype=torch.int32, generator=generator)
    return u_rep.int(), cand
