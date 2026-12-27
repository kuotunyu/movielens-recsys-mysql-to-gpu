"""CPU unit tests for the exact full-ranking evaluator."""

import math

import pytest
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


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("item", [2, 1, 3], ids=["target", "seen", "other"])
def test_rejects_nonfinite_scores_before_masking(value, item):
    scores, users, targets, indptr, indices, n_items = _fixture()
    scores[0, item] = value
    with pytest.raises(ValueError, match="non-finite"):
        full_ranking_eval(lambda uc: scores[uc.long()], users, targets, indptr, indices, n_items)


def test_invalid_later_chunk_cannot_return_partial_selection_metrics():
    scores, users, targets, indptr, indices, n_items = _fixture()
    scores[1, 4] = math.nan
    with pytest.raises(ValueError, match="non-finite"):
        full_ranking_eval(lambda uc: scores[uc.long()], users, targets, indptr, indices,
                          n_items, chunk=1)


def test_rejects_held_out_target_in_seen_history_even_when_k_covers_catalog():
    scores, users, targets, indptr, indices, n_items = _fixture()
    targets[0] = 1
    with pytest.raises(ValueError, match="masked"):
        full_ranking_eval(lambda uc: scores[uc.long()], users, targets, indptr, indices, n_items)


@pytest.mark.parametrize("target", [-1, 5])
def test_rejects_out_of_range_target_ids(target):
    scores, users, targets, indptr, indices, n_items = _fixture()
    targets[1] = target
    with pytest.raises(ValueError, match="target"):
        full_ranking_eval(lambda uc: scores[uc.long()], users, targets, indptr, indices, n_items)


def test_rejects_incomplete_score_matrix():
    scores, users, targets, indptr, indices, n_items = _fixture()
    with pytest.raises(ValueError, match="shape"):
        full_ranking_eval(lambda uc: scores[uc.long(), :-1], users, targets, indptr, indices, n_items)


def test_finite_tie_and_seen_mask_are_chunk_independent():
    scores, users, targets, indptr, indices, n_items = _fixture()
    scores[0, 0] = scores[0, 2]
    for chunk in (1, 2):
        result = full_ranking_eval(lambda uc: scores[uc.long()], users, targets, indptr,
                                   indices, n_items, chunk=chunk, k=1)
        assert result["hr"] == result["ndcg"] == result["mrr"] == 0.5
        assert result["tie_rate"] == 0.1


def test_rejects_misaligned_or_fractional_targets():
    scores, users, targets, indptr, indices, n_items = _fixture()
    for invalid in (targets[:1], targets.float() + 0.5):
        with pytest.raises(ValueError, match="target"):
            full_ranking_eval(lambda uc: scores[uc.long()], users, invalid,
                              indptr, indices, n_items)
