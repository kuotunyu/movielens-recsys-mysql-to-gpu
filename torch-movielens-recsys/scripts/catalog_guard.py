"""Bind ranking checkpoints to the exact export and split used for training."""
import hashlib
import json

import polars as pl


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def mapping_id(users, movies):
    result = {}
    for entity, frame in (("user", users), ("movie", movies)):
        ordered = frame.sort(entity + "_idx")
        ids = ordered[entity + "_id"].to_list()
        indices = ordered[entity + "_idx"].to_list()
        if (not ids or any(type(x) is not int for x in ids + indices)
                or indices != list(range(len(ids))) or ids != sorted(set(ids))):
            raise ValueError(f"Invalid {entity} mapping")
        encoded = json.dumps(ids, separators=(",", ":")).encode()
        result[entity] = hashlib.sha256(encoded).hexdigest()
    return result


def read_mapping(data):
    return mapping_id(pl.read_parquet(data / "user_map.parquet"),
                      pl.read_parquet(data / "movie_map.parquet"))


def export_identity(data):
    return {"maps": read_mapping(data), "ratings": digest(data / "ratings.parquet")}


def verify_export(data, manifest):
    expected = manifest.get("identity")
    if not expected or expected != export_identity(data):
        raise ValueError("Export mismatch or legacy export: rebuild export before splitting")
    return expected


def split_identity(folder, maps):
    return {"maps": maps, "files": {
        name: digest(folder / f"loo_{name}.parquet") for name in ("train", "val", "test")
    }}


def training_maps(data):
    folder = data / "splits"
    record = folder / "ranking_identity.json"
    if not record.is_file():
        raise ValueError("Missing ranking identity: rebuild splits before training")
    maps = read_mapping(data)
    if json.loads(record.read_bytes()) != split_identity(folder, maps):
        raise ValueError("Ranking split or mapping changed")
    return maps


def verify_checkpoint(ckpt, kind, users, movies, allow_legacy=False):
    if (ckpt["kind"], ckpt["n_users"], ckpt["n_items"]) != (kind, len(users), len(movies)):
        raise ValueError("Model type or catalog size mismatch")
    current = mapping_id(users, movies)
    if "maps" not in ckpt and allow_legacy:
        return False
    if "maps" not in ckpt:
        raise ValueError("Unverified legacy checkpoint: review before using --allow-legacy")
    if ckpt["maps"] != current:
        raise ValueError("Checkpoint and ID maps do not match")
    return True
