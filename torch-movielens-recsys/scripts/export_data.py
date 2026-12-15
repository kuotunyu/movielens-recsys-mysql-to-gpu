"""M1:MySQL ratings → data/ratings.parquet + id mapping + movies.parquet。

- SSCursor 串流(fetchmany 500k):25M 列不塞爆客戶端記憶體;
  對帳基準數用另一條普通連線,且在匯出前先抓。
- 因子化:user_idx / movie_idx = 原始 id 排序後名次(np.unique 的 inverse),
  確定性映射,重跑必得同一 mapping;只收錄被評過的 59,047 部電影。
- 對帳(紅線):MySQL 端 COUNT(*), SUM(rating*2), SUM(user_id), SUM(movie_id)
  vs「重讀落盤 parquet」計算的同四項——全整數、必須完全相等
  (rating*2 化整數避開浮點求和誤差;rating 半星值在 float32 下本身可精確表示)。
- 冪等:export_manifest.json 記錄基準數;重跑若 parquet 實際列數與 manifest 相符
  即跳過;--force 強制重匯。只有本腳本需要 MySQL 在線。
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl
import pymysql.cursors

sys.path.insert(0, str(Path(__file__).resolve().parent))
from catalog_guard import export_identity  # noqa: E402
from db import connect  # noqa: E402
from report_utils import upsert_section  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RATINGS_PQ = DATA / "ratings.parquet"
USER_MAP_PQ = DATA / "user_map.parquet"
MOVIE_MAP_PQ = DATA / "movie_map.parquet"
MOVIES_PQ = DATA / "movies.parquet"
MANIFEST = DATA / "export_manifest.json"
REPORT = ROOT / "results" / "DATA_REPORT.md"
DOC_TITLE = "# DATA_REPORT — MySQL → parquet 匯出與切分對帳"
SECTION = "## 1. 匯出(MySQL → parquet)"

CHUNK = 500_000


def mysql_baseline() -> dict:
    conn = connect()
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*), SUM(rating*2), SUM(user_id), SUM(movie_id) FROM ratings")
        n, sx2, su, sm = cur.fetchone()
    conn.close()
    return {"rows": int(n), "sum_rating_x2": int(sx2), "sum_user_id": int(su), "sum_movie_id": int(sm)}


def stream_ratings() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """串流讀 25M 列,回傳 numpy 欄陣列(users, movies, rating_x2, ts)。"""
    conn = connect(cursorclass=pymysql.cursors.SSCursor)
    users_parts, movies_parts, x2_parts, ts_parts = [], [], [], []
    fetched = 0
    t0 = time.perf_counter()
    with conn.cursor() as cur:
        cur.execute("SELECT user_id, movie_id, rating*2, UNIX_TIMESTAMP(rated_at) FROM ratings")
        while rows := cur.fetchmany(CHUNK):
            arr = np.asarray(rows, dtype=np.int64)  # rating*2 是整數,DECIMAL→int 無損
            users_parts.append(arr[:, 0].astype(np.int32))
            movies_parts.append(arr[:, 1].astype(np.int32))
            x2_parts.append(arr[:, 2].astype(np.int8))
            ts_parts.append(arr[:, 3])
            fetched += len(rows)
            if fetched % 5_000_000 < CHUNK:
                print(f"  … {fetched:,} 列({fetched / (time.perf_counter() - t0):,.0f} rows/s)", flush=True)
    conn.close()
    return (np.concatenate(users_parts), np.concatenate(movies_parts),
            np.concatenate(x2_parts), np.concatenate(ts_parts))


def export_movies() -> int:
    conn = connect()
    with conn.cursor() as cur:
        cur.execute("SELECT movie_id, title, `year`, genres FROM movies")
        rows = cur.fetchall()
    conn.close()
    df = pl.DataFrame(
        {"movie_id": [r[0] for r in rows], "title": [r[1] for r in rows],
         "year": [r[2] for r in rows], "genres": [r[3] for r in rows]},
        schema={"movie_id": pl.Int32, "title": pl.Utf8, "year": pl.Int16, "genres": pl.Utf8},
    )
    df.write_parquet(MOVIES_PQ, compression="zstd")
    return len(df)


def reconcile_from_disk() -> dict:
    """重讀落盤 parquet 算四項——驗的是「落盤的東西」,不是記憶體中的 df。"""
    df = pl.read_parquet(RATINGS_PQ)
    umap = pl.read_parquet(USER_MAP_PQ)
    mmap = pl.read_parquet(MOVIE_MAP_PQ)
    sum_x2 = int(df.select((pl.col("rating") * 2).round(0).cast(pl.Int64).sum()).item())
    su = int(df.join(umap, on="user_idx").select(pl.col("user_id").cast(pl.Int64).sum()).item())
    sm = int(df.join(mmap, on="movie_idx").select(pl.col("movie_id").cast(pl.Int64).sum()).item())
    return {"rows": len(df), "sum_rating_x2": sum_x2, "sum_user_id": su, "sum_movie_id": sm}


def main() -> None:
    force = "--force" in sys.argv
    DATA.mkdir(parents=True, exist_ok=True)

    if MANIFEST.exists() and RATINGS_PQ.exists() and not force:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        actual = pl.scan_parquet(RATINGS_PQ).select(pl.len()).collect().item()
        if actual == manifest["mysql"]["rows"]:
            print(f"[skip] 已匯出且列數相符({actual:,});--force 可重匯")
            return
        print(f"[warn] parquet 列數 {actual:,} ≠ manifest {manifest['mysql']['rows']:,},重匯")

    wall0 = time.perf_counter()
    print("[1/5] MySQL 基準數(匯出前先抓)…", flush=True)
    base = mysql_baseline()
    print(f"      rows={base['rows']:,} sum_x2={base['sum_rating_x2']:,}")

    print("[2/5] SSCursor 串流讀取 25M 列…", flush=True)
    t0 = time.perf_counter()
    users, movies, x2, ts = stream_ratings()
    t_stream = time.perf_counter() - t0
    print(f"      完成:{len(users):,} 列,{t_stream:.1f}s({len(users) / t_stream:,.0f} rows/s)")

    print("[3/5] 因子化 + 寫 parquet…", flush=True)
    t0 = time.perf_counter()
    uniq_u, user_idx = np.unique(users, return_inverse=True)   # 排序名次 = 確定性映射
    uniq_m, movie_idx = np.unique(movies, return_inverse=True)
    df = pl.DataFrame({
        "user_idx": user_idx.astype(np.int32),
        "movie_idx": movie_idx.astype(np.int32),
        "rating": (x2.astype(np.float32) / 2.0),
        "rated_at": ts,
    })
    df.write_parquet(RATINGS_PQ, compression="zstd")
    pl.DataFrame({"user_id": uniq_u, "user_idx": np.arange(len(uniq_u), dtype=np.int32)}
                 ).write_parquet(USER_MAP_PQ, compression="zstd")
    pl.DataFrame({"movie_id": uniq_m, "movie_idx": np.arange(len(uniq_m), dtype=np.int32)}
                 ).write_parquet(MOVIE_MAP_PQ, compression="zstd")
    t_write = time.perf_counter() - t0
    print(f"      users={len(uniq_u):,} movies={len(uniq_m):,},{t_write:.1f}s")

    print("[4/5] movies.parquet …", flush=True)
    n_movies = export_movies()

    print("[5/5] 對帳:重讀落盤 parquet vs MySQL 基準數…", flush=True)
    t0 = time.perf_counter()
    disk = reconcile_from_disk()
    t_rec = time.perf_counter() - t0
    ok = all(base[k] == disk[k] for k in base)
    wall = time.perf_counter() - wall0

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        SECTION, "",
        f"執行時間:{now};串流 {t_stream:.1f}s、因子化+寫檔 {t_write:.1f}s、對帳 {t_rec:.1f}s、總計 {wall:.1f}s", "",
        f"users = {len(uniq_u):,}(idx 0..{len(uniq_u) - 1});movies(被評過)= {len(uniq_m):,}"
        f"(idx 0..{len(uniq_m) - 1});movies.parquet 目錄 = {n_movies:,} 列", "",
        "### 對帳(紅線:四項全整數、必須完全相等)", "",
        "| 項目 | MySQL | parquet(重讀落盤) | 相等 |", "|---|---:|---:|---|",
    ]
    for k in base:
        mark = "✅" if base[k] == disk[k] else "❌"
        lines.append(f"| {k} | {base[k]:,} | {disk[k]:,} | {mark} |")
    lines.append("")
    upsert_section(REPORT, SECTION, "\n".join(lines), DOC_TITLE)

    MANIFEST.write_text(json.dumps(
        {"exported_at_utc": now, "mysql": base, "parquet": disk,
         "n_users": int(len(uniq_u)), "n_movies_rated": int(len(uniq_m)),
         "identity": export_identity(DATA) if ok else None,
         "stream_seconds": round(t_stream, 1)}, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[report] {REPORT}")
    if not ok:
        sys.exit("[FAIL] 對帳不相等!查因,絕不硬過。")
    print(f"[done] 對帳全過,總計 {wall:.1f}s")


if __name__ == "__main__":
    main()
