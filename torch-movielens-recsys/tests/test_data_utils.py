"""CPU unit tests for the CSR and exact-rejection negative sampling helpers."""

import torch

from data import build_csr, sample_negatives, sorted_keys


def _toy():
    # user 0 -> items {1, 3}; user 1 -> item {0}; user 2 -> nothing
    u = torch.tensor([0, 1, 0], dtype=torch.int32)
    i = torch.tensor([3, 0, 1], dtype=torch.int32)
    return u, i


def test_build_csr_groups_items_per_user_in_sorted_order():
    u, i = _toy()
    indptr, indices = build_csr(u, i, n_users=3)
    assert indptr.tolist() == [0, 2, 3, 3]
    assert indices[indptr[0]:indptr[1]].tolist() == [1, 3]
    assert indices[indptr[1]:indptr[2]].tolist() == [0]


def test_sorted_keys_are_unique_sorted_composite_keys():
    u, i = _toy()
    keys = sorted_keys(u, i, n_items=4)
    assert keys.tolist() == [0 * 4 + 1, 0 * 4 + 3, 1 * 4 + 0]


def test_sample_negatives_never_returns_an_interacted_item():
    u, i = _toy()
    n_items = 4
    keys = sorted_keys(u, i, n_items)
    gen = torch.Generator(device="cpu").manual_seed(0)
    u_pos = torch.tensor([0] * 50 + [1] * 50, dtype=torch.int32)
    u_rep, neg = sample_negatives(u_pos, keys, n_items, k=3, generator=gen)
    assert u_rep.shape == neg.shape == (300,)
    assert u_rep.dtype == torch.int32 and neg.dtype == torch.int32
    seen = {(0, 1), (0, 3), (1, 0)}
    assert not any((int(a), int(b)) in seen for a, b in zip(u_rep, neg))
    assert int(neg.min()) >= 0 and int(neg.max()) < n_items
