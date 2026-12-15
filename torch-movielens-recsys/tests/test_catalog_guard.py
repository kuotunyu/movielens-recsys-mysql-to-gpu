import json

import polars as pl
import pytest

import make_splits
from catalog_guard import (
    export_identity, mapping_id, training_maps, verify_checkpoint, verify_export,
)


def maps(user=20, movie=25):
    return (pl.DataFrame({"user_id": [10, user], "user_idx": [0, 1]}),
            pl.DataFrame({"movie_id": [10, movie, 30], "movie_idx": [0, 1, 2]}))


@pytest.mark.parametrize("candidate", [maps(movie=21), maps(user=22)])
def test_same_size_catalog_change_is_never_accepted(candidate):
    ckpt = dict(n_users=2, n_items=3, kind="gmf", maps=mapping_id(*maps()))
    assert verify_checkpoint(ckpt, "gmf", *maps())
    with pytest.raises(ValueError, match="do not match"):
        verify_checkpoint(ckpt, "gmf", *candidate, allow_legacy=True)


def test_legacy_requires_consent_and_correct_shape():
    ckpt = dict(n_users=2, n_items=3, kind="gmf")
    with pytest.raises(ValueError, match="legacy"):
        verify_checkpoint(ckpt, "gmf", *maps())
    assert not verify_checkpoint(ckpt, "gmf", *maps(), allow_legacy=True)
    with pytest.raises(ValueError, match="mismatch"):
        verify_checkpoint(ckpt, "neumf", *maps(), allow_legacy=True)
    with pytest.raises(ValueError, match="mismatch"):
        verify_checkpoint({**ckpt, "n_items": 4}, "gmf", *maps(), allow_legacy=True)


def test_reordered_rows_and_invalid_indices():
    u, m = maps()
    assert mapping_id(u, m) == mapping_id(u.reverse(), m)
    with pytest.raises(ValueError):
        mapping_id(u, pl.DataFrame({"movie_id": [10, 25, 30], "movie_idx": [0, 0, 2]}))


def test_split_pipeline(tmp_path, monkeypatch):
    u, m = maps()
    u.write_parquet(tmp_path / "user_map.parquet")
    m.write_parquet(tmp_path / "movie_map.parquet")
    ratings = tmp_path / "ratings.parquet"
    pl.DataFrame({"user_idx": [0]*3 + [1]*3, "movie_idx": [0,1,2]*2,
                  "rating": [4.0]*6, "rated_at": list(range(6))}).write_parquet(ratings)
    identity = export_identity(tmp_path)
    manifest = {"mysql": {"rows": 6, "sum_rating_x2": 48}, "n_users": 2, "identity": identity}
    path = tmp_path / "export_manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    for key, value in {"DATA": tmp_path, "SPLITS": tmp_path/"splits", "MANIFEST": path,
                       "REPORT": tmp_path/"report.md"}.items():
        monkeypatch.setattr(make_splits, key, value)
    with pytest.raises(ValueError, match="Missing"):
        training_maps(tmp_path)
    make_splits.main()
    assert training_maps(tmp_path) == identity["maps"]
    (tmp_path / "splits/loo_train.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        training_maps(tmp_path)
    ratings.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Export mismatch"):
        verify_export(tmp_path, manifest)
