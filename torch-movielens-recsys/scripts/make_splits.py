"""M2:兩軌切分 + 對帳 → data/splits/*.parquet + DATA_REPORT §2。

- Track A(RMSE):per-user 隨機 80/10/10,seed=42。
  作法:每列配一個 rng uniform → 在 user 內以 ordinal rank 換算分位 q∈[0,1)
  → q<0.8 train、q<0.9 val、其餘 test。全向量化 window 運算。
- Track B(LOO):每 user 依 (rated_at, movie_idx) 排序的最後一筆=test、
  倒數第二=val、其餘=train。movie_idx 是 movie_id 的保序映射,排序語意等同
  (rated_at, movie_id);組合鍵 rated_at*131072+movie_idx(int64)確定性排序。
- 對帳(紅線):rmse 三份合計=全量、checksum(sum rating*2)合計=manifest;
  loo_val=loo_test=用戶數、三份合計=全量。assert 全過才算完成。
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from catalog_guard import split_identity, verify_export  # noqa: E402
from report_utils import upsert_section  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SPLITS = DATA / "splits"
MANIFEST = DATA / "export_manifest.json"
REPORT = ROOT / "results" / "DATA_REPORT.md"
DOC_TITLE = "# DATA_REPORT — MySQL → parquet 匯出與切分對帳"
SECTION = "## 2. 切分(RMSE 80/10/10 + Leave-Last-One-Out)"

SEED = 42


def x2_sum(df: pl.DataFrame) -> int:
    return int(df.select((pl.col("rating") * 2).round(0).cast(pl.Int64).sum()).item())


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    identity = verify_export(DATA, manifest)
    total_rows = manifest["mysql"]["rows"]
    total_x2 = manifest["mysql"]["sum_rating_x2"]
    n_users = manifest["n_users"]

    SPLITS.mkdir(parents=True, exist_ok=True)
    wall0 = time.perf_counter()
    df = pl.read_parquet(DATA / "ratings.parquet")
    assert len(df) == total_rows, f"ratings.parquet 列數 {len(df):,} ≠ manifest {total_rows:,}"

    # ---- Track A:per-user 隨機 80/10/10 ----
    print("[1/2] RMSE per-user 80/10/10 …", flush=True)
    rng = np.random.default_rng(SEED)
    df_a = df.with_columns(pl.Series("rnd", rng.random(len(df)))).with_columns(
        ((pl.col("rnd").rank(method="ordinal").over("user_idx") - 1)
         / pl.len().over("user_idx")).alias("q"))
    rmse_train = df_a.filter(pl.col("q") < 0.8).drop("rnd", "q")
    rmse_val = df_a.filter((pl.col("q") >= 0.8) & (pl.col("q") < 0.9)).drop("rnd", "q")
    rmse_test = df_a.filter(pl.col("q") >= 0.9).drop("rnd", "q")

    a_counts = (len(rmse_train), len(rmse_val), len(rmse_test))
    assert sum(a_counts) == total_rows
    assert x2_sum(rmse_train) + x2_sum(rmse_val) + x2_sum(rmse_test) == total_x2
    per_user_train_min = int(rmse_train.group_by("user_idx").len()["len"].min())
    assert rmse_train["user_idx"].n_unique() == n_users and per_user_train_min >= 1

    # 冷門電影:val/test 出現但 train 未見(只計數,不過濾——過濾會破壞對帳)
    train_movies = set(rmse_train["movie_idx"].unique().to_list())
    cold_val = int((~rmse_val["movie_idx"].is_in(sorted(train_movies))).sum())
    cold_test = int((~rmse_test["movie_idx"].is_in(sorted(train_movies))).sum())

    # ---- Track B:leave-last-one-out ----
    print("[2/2] LOO(rated_at, movie_idx)…", flush=True)
    df_b = df.with_columns(
        (pl.col("rated_at") * 131072 + pl.col("movie_idx")).alias("key")).with_columns(
        pl.col("key").rank(method="ordinal", descending=True).over("user_idx").alias("pos"))
    loo_test = df_b.filter(pl.col("pos") == 1).drop("key", "pos")
    loo_val = df_b.filter(pl.col("pos") == 2).drop("key", "pos")
    loo_train = df_b.filter(pl.col("pos") > 2).drop("key", "pos")

    assert len(loo_test) == n_users and len(loo_val) == n_users
    assert len(loo_train) == total_rows - 2 * n_users
    assert x2_sum(loo_train) + x2_sum(loo_val) + x2_sum(loo_test) == total_x2

    files = {
        "rmse_train": rmse_train, "rmse_val": rmse_val, "rmse_test": rmse_test,
        "loo_train": loo_train, "loo_val": loo_val, "loo_test": loo_test,
    }
    for name, part in files.items():
        part.write_parquet(SPLITS / f"{name}.parquet", compression="zstd")
    (SPLITS / "ranking_identity.json").write_text(
        json.dumps(split_identity(SPLITS, identity["maps"])), encoding="utf-8")
    wall = time.perf_counter() - wall0

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        SECTION, "",
        f"執行時間:{now};seed={SEED};總耗時 {wall:.1f}s", "",
        "| 檔案 | 列數 | sum(rating×2) |", "|---|---:|---:|",
    ]
    for name, part in files.items():
        lines.append(f"| {name} | {len(part):,} | {x2_sum(part):,} |")
    lines += [
        "",
        f"- ✅ RMSE 三份合計 {sum(a_counts):,} = 全量 {total_rows:,};checksum 合計 = manifest",
        f"- ✅ LOO:val = test = {n_users:,}(每用戶各一筆);train = {len(loo_train):,};三份合計 = 全量",
        f"- ✅ RMSE train 覆蓋全部 {n_users:,} 用戶,per-user train 最少 {per_user_train_min} 筆",
        f"- ℹ️ 冷門電影(train 未見):val {cold_val:,} 筆、test {cold_test:,} 筆"
        "(不過濾;BiasedMF 對其退化為 μ+b_u,報告如實呈現)",
        "",
    ]
    upsert_section(REPORT, SECTION, "\n".join(lines), DOC_TITLE)
    print(f"[done] 六檔寫入 {SPLITS},對帳全過,{wall:.1f}s;報告 {REPORT}")


if __name__ == "__main__":
    main()
