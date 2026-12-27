"""全品項排序評估(單一事實來源,被 train_ranking / report 共用)。

- 制度:對每個評估用戶,給全部 59,047 品項打分、遮罩已看(-inf)、
  以 rank = 1 + (score > s_target).sum() 取精確名次——**絕不用抽樣負例評估**
  (sampled metrics 有系統性偏差,Krichene & Rendle 2020)。
- 遮罩:互動 CSR 常駐 GPU,對 user-chunk 以向量化 index 寫 -inf,O(nnz)。
- tie:同分數(strictly-greater 對 target 樂觀)另計 tie 率,>0.1% 需調查。
- 指標:HR@10、NDCG@10(單一 held-out → 1/log2(rank+1))、MRR@10;
  Recall@10 ≡ HR@10(單一相關品項),不重複列。
"""

from __future__ import annotations

import time
from typing import Callable

import torch


@torch.no_grad()
def full_ranking_eval(
    score_fn: Callable[[torch.Tensor], torch.Tensor],  # (user_ids int32[C]) -> scores f32[C, n_items]
    eval_users: torch.Tensor,      # int32 [U] 要評估的用戶
    target_items: torch.Tensor,    # int32 [U] 每用戶的 held-out 正例
    mask_indptr: torch.Tensor,     # CSR:要遮罩的互動(評 val 遮 train;評 test 遮 train+val)
    mask_indices: torch.Tensor,
    n_items: int,
    chunk: int = 2048,
    k: int = 10,
) -> dict:
    """Reject invalid batches before any metrics can be used for model selection."""
    if eval_users.ndim != 1 or not eval_users.numel() or target_items.shape != eval_users.shape:
        raise ValueError("expected one target item per evaluation user and at least one user")
    if target_items.dtype not in (torch.int32, torch.int64):
        raise ValueError("target item IDs must be integers")
    if not ((target_items >= 0) & (target_items < n_items)).all():
        raise ValueError("target item ID outside the catalog")
    device = eval_users.device
    hr = ndcg = mrr = 0.0
    ties = 0
    t0 = time.perf_counter()
    for s in range(0, len(eval_users), chunk):
        uc = eval_users[s:s + chunk].long()
        tc = target_items[s:s + chunk].long()
        c = len(uc)
        scores = score_fn(uc.int()).float()          # [C, n_items]

        if scores.shape != (c, n_items):
            raise ValueError(f"expected score shape {(c, n_items)}, got {tuple(scores.shape)}")
        # 在遮罩前檢查原始分數。只歸約極值，避免額外配置整批大小的布林矩陣。
        low, high = torch.aminmax(scores)
        if not (torch.isfinite(low) & torch.isfinite(high)):
            raise ValueError(f"non-finite ranking scores in evaluation rows [{s}, {s + c})")

        # 向量化遮罩:攤平 chunk 內所有 (row, col) 一次 index 寫入
        starts, ends = mask_indptr[uc], mask_indptr[uc + 1]
        counts = ends - starts
        total = int(counts.sum())
        if total:
            row_ids = torch.repeat_interleave(torch.arange(c, device=device), counts)
            offs = torch.cumsum(counts, 0) - counts   # exclusive cumsum
            flat = torch.arange(total, device=device) - offs[row_ids] + starts[row_ids]
            scores[row_ids, mask_indices[flat].long()] = float("-inf")

        s_t = scores[torch.arange(c, device=device), tc]
        if total and not torch.isfinite(s_t).all():
            raise ValueError("held-out target item was masked as already seen")
        rank = 1 + (scores > s_t.unsqueeze(1)).sum(1)
        ties += int((scores == s_t.unsqueeze(1)).sum().item()) - c  # 扣掉 target 自身
        in_k = rank <= k
        hr += int(in_k.sum())
        ndcg += float((1.0 / torch.log2(rank[in_k].float() + 1.0)).sum())
        mrr += float((1.0 / rank[in_k].float()).sum())
    n = len(eval_users)
    tie_rate = ties / (n * n_items)
    if tie_rate > 0.001:  # docstring 的 0.1% 調查門檻,程式化執行而非只寫在註解
        print(f"[warn] tie 率 {tie_rate:.2e} > 0.1% 調查門檻——先查打分精度與遮罩,再採信名次")
    return {
        "hr": hr / n, "ndcg": ndcg / n, "mrr": mrr / n,
        "tie_rate": tie_rate,
        "n_users": n, "seconds": round(time.perf_counter() - t0, 2),
    }


def make_dot_score_fn(user_vecs: torch.Tensor, item_vecs: torch.Tensor,
                      bias: float = 0.0) -> Callable:
    """dot 家族(Pop/GMF 化簡後)的打分器:一個 GEMM。"""
    def fn(uc: torch.Tensor) -> torch.Tensor:
        return user_vecs[uc.long()] @ item_vecs.T + bias
    return fn
