"""第三階段全迴路:MySQL ↔ 模型 ↔ MySQL。

用法(從系列根,借 torch-movielens-recsys 的 venv):
    uv --directory torch-movielens-recsys run python recsys/recommend.py --user-id 123
    (或 make recommend USER_ID=123)

流程(紅線:SQL 查詢與模型推論都真實跑通,逐段計時):
1. SQL①:該用戶最近 20 筆觀影歷史(展示用;WHERE user_id=? 走 PK 前綴索引)。
2. SQL②:該用戶全部看過的 movie_id(排除用;同一索引)。
3. 模型:載入第二階段訓練好的模型(預設 NeuMF 勝者),對全部 59,047 部
   打分、排除已看、取 Top-K。
   語意註記:GMF/NeuMF 是 ID-based——歷史用於展示與排除,推薦來自訓練時
   學到的 user embedding;把「最近序列」當模型輸入的是 SASRec(本系列選配)。
4. SQL③:Top-K 的 movie_id JOIN movies 取片名/年份/類型。
5. 輸出「他最近看過 / 我們推薦」兩欄對照。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

SERIES_ROOT = Path(__file__).resolve().parents[1]
TORCH_PROJ = SERIES_ROOT / "torch-movielens-recsys"
sys.path.insert(0, str(TORCH_PROJ / "scripts"))

import polars as pl  # noqa: E402
import torch  # noqa: E402

from db import connect  # noqa: E402  (torch 專案的 db.py:讀該專案 .env,絕不向上層找)
from models import GMF, NeuMF  # noqa: E402
from catalog_guard import verify_checkpoint  # noqa: E402


def load_model(kind: str, device: str, users, movies, allow_legacy: bool):
    ckpt = torch.load(TORCH_PROJ / "data" / "models" / f"{kind}.pt",
                      map_location=device, weights_only=True)
    try:
        verified = verify_checkpoint(ckpt, kind, users, movies, allow_legacy)
    except ValueError as exc:
        sys.exit(f"[error] {exc}")
    if not verified:
        print("[warning] 舊權重缺少 ID 映射指紋，無法驗證歷史版本", file=sys.stderr)
    model = (GMF(ckpt["n_users"], ckpt["n_items"]) if kind == "gmf"
             else NeuMF(ckpt["n_users"], ckpt["n_items"]))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt["n_items"]


@torch.no_grad()
def score_all_items(model, kind: str, user_idx: int, n_items: int, device: str) -> torch.Tensor:
    items = torch.arange(n_items, device=device, dtype=torch.int32)
    users = torch.full((n_items,), user_idx, device=device, dtype=torch.int32)
    if kind == "neumf" and device == "cuda":
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            return model(users, items).float()
    return model(users, items).float()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user-id", type=int, required=True, help="MovieLens 原始 user_id")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--allow-legacy", action="store_true",
                    help="明確接受無指紋的歷史模型，仍拒絕已知版本衝突")
    ap.add_argument("--model", choices=["neumf", "gmf"], default="neumf")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- 映射:原始 id ↔ 訓練用連續 idx ----
    t0 = time.perf_counter()
    umap = pl.read_parquet(TORCH_PROJ / "data" / "user_map.parquet")
    mmap = pl.read_parquet(TORCH_PROJ / "data" / "movie_map.parquet")
    row = umap.filter(pl.col("user_id") == args.user_id)
    if row.is_empty():
        lo, hi = int(umap["user_id"].min()), int(umap["user_id"].max())
        sys.exit(f"[error] user_id {args.user_id} 不存在(有效範圍 {lo}–{hi})")
    user_idx = int(row["user_idx"][0])
    movie_id_of = mmap.sort("movie_idx")["movie_id"].to_numpy()  # movie_idx → movie_id
    t_map = time.perf_counter() - t0

    # ---- SQL①②:歷史(展示)+ 看過清單(排除),走 PK (user_id, movie_id) 前綴 ----
    t0 = time.perf_counter()
    conn = connect()
    with conn.cursor() as cur:
        cur.execute(
            "SELECT r.movie_id, r.rating, r.rated_at, m.title, m.genres "
            "FROM ratings r JOIN movies m ON m.movie_id = r.movie_id "
            "WHERE r.user_id = %s ORDER BY r.rated_at DESC, r.movie_id DESC LIMIT 20",
            (args.user_id,))
        history = cur.fetchall()
        cur.execute("SELECT movie_id FROM ratings WHERE user_id = %s", (args.user_id,))
        seen_ids = {r[0] for r in cur.fetchall()}
    t_sql_read = time.perf_counter() - t0

    # ---- 模型推論:全品項打分 → 排除已看 → Top-K ----
    t0 = time.perf_counter()
    model, n_items = load_model(args.model, device, umap, mmap, args.allow_legacy)
    t_load = time.perf_counter() - t0

    t0 = time.perf_counter()
    scores = score_all_items(model, args.model, user_idx, n_items, device)
    seen_idx = mmap.filter(pl.col("movie_id").is_in(sorted(seen_ids)))["movie_idx"].to_numpy()
    if len(seen_idx) != len(seen_ids):
        sys.exit("[error] 看過清單有電影不在訓練目錄——DB 與匯出快照失同步,"
                 "請重跑 make export / make train 後再試(靜默漏排會推薦看過的片)")
    max_k = n_items - len(seen_idx)
    if not 1 <= args.k <= max_k:
        sys.exit(f"[error] --k 需在 1–{max_k}(訓練目錄 {n_items:,} − 已看 {len(seen_idx):,};"
                 "超過會把 -inf 的已看片撿回來)")
    scores[torch.from_numpy(seen_idx.astype("int64")).to(device)] = float("-inf")
    top = torch.topk(scores, args.k)
    top_movie_ids = [int(movie_id_of[i]) for i in top.indices.cpu().tolist()]
    if device == "cuda":
        torch.cuda.synchronize()
    t_infer = time.perf_counter() - t0

    # ---- SQL③:推薦結果 JOIN movies 取片名/類型 ----
    t0 = time.perf_counter()
    with conn.cursor() as cur:
        ph = ",".join(["%s"] * len(top_movie_ids))
        cur.execute(f"SELECT movie_id, title, genres FROM movies WHERE movie_id IN ({ph})",
                    top_movie_ids)
        meta = {r[0]: (r[1], r[2]) for r in cur.fetchall()}
    conn.close()
    t_sql_join = time.perf_counter() - t0

    # ---- 輸出 ----
    print(f"\n=== user {args.user_id}(共評過 {len(seen_ids):,} 部)"
          f"— 模型 {args.model.upper()}({device})===\n")
    print(f"【他最近看過(近 20 筆,新→舊)】")
    for mid, rating, ts, title, genres in history:
        print(f"  {rating}★  {title}  〔{genres}〕  {ts:%Y-%m-%d}")
    print(f"\n【我們推薦 Top-{args.k}(已排除他看過的 {len(seen_ids):,} 部)】")
    for rank, mid in enumerate(top_movie_ids, 1):
        title, genres = meta[mid]
        print(f"  {rank:2d}. {title}  〔{genres}〕")
    print(f"\n[耗時] 映射 {t_map * 1000:.0f}ms|SQL 歷史+看過 {t_sql_read * 1000:.0f}ms|"
          f"模型載入 {t_load * 1000:.0f}ms|全品項推論+TopK {t_infer * 1000:.0f}ms|"
          f"SQL JOIN {t_sql_join * 1000:.0f}ms|"
          f"合計 {(t_map + t_sql_read + t_load + t_infer + t_sql_join) * 1000:.0f}ms")


if __name__ == "__main__":
    main()
