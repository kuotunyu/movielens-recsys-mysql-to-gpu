"""CPU unit tests for the exact full-ranking evaluator."""

import math

import torch

from data import build_csr
from eval_ranking import full_ranking_eval, make_dot_score_fn


def _fixture():
    n_items = 5
    scores = torch.tensor([
        [0.1, 0.9, 0.5, 0.2, 0.0],   # user 0: item 1 is already seen and must be masked
        [0.9, 0.8, 0.7, 0.6, 0.5],   # user 1: nothing masked
    ])
    eval_users = torch.tensor([0, 1], dtype=torch.int32)
    targets = torch.tensor([2, 4], dtype=torch.int32)
    seen_u = torch.tensor([0], dtype=torch.int32)
    seen_i = torch.tensor([1], dtype=torch.int32)
    indptr, indices = build_csr(seen_u, seen_i, n_users=2)
    return scores, eval_users, targets, indptr, indices, n_items


def test_masked_history_and_exact_ranks_at_k10():
    scores, users, targets, indptr, indices, n_items = _fixture()
    out = full_ranking_eval(lambda uc: scores[uc.long()], users, targets, indptr, indices,
                            n_items, chunk=1, k=10)
    # user 0: after masking item 1, target item 2 (0.5) is rank 1 -> 1.0 / 1.0 / 1.0
    # user 1: target item 4 (0.5) is rank 5 -> hit, ndcg 1/log2(6), mrr 1/5
    assert out["n_users"] == 2
    assert out["hr"] == 1.0
    # the evaluator accumulates in float32, so compare at float32 precision
    assert math.isclose(out["ndcg"], (1.0 + 1.0 / math.log2(6)) / 2, rel_tol=1e-6)
    assert math.isclose(out["mrr"], (1.0 + 0.2) / 2, rel_tol=1e-6)
    assert out["tie_rate"] == 0.0


def test_hit_rate_respects_k():
    scores, users, targets, indptr, indices, n_items = _fixture()
    out = full_ranking_eval(lambda uc: scores[uc.long()], users, targets, indptr, indices,
                            n_items, chunk=2, k=3)
    assert out["hr"] == 0.5 and out["mrr"] == 0.5 and out["ndcg"] == 0.5


def test_dot_score_fn_is_one_gemm_with_bias():
    user_vecs = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    item_vecs = torch.tensor([[2.0, 3.0], [4.0, 5.0], [6.0, 7.0]])
    fn = make_dot_score_fn(user_vecs, item_vecs, bias=0.5)
    out = fn(torch.tensor([1, 0], dtype=torch.int32))
    assert out.tolist() == [[3.5, 5.5, 7.5], [2.5, 4.5, 6.5]]
