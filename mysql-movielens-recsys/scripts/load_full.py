"""正式全量載入:25M ratings(勝出方法 LOAD DATA,5 塊 × 5M)+ movies/tags/links,
載完執行 post_load.sql(先載後建索引、填 movie_genres、ANALYZE),最後逐表對帳。

- 對帳紅線:每表 COUNT(*) 與原始檔資料列數的差異必須為 0,不符即以非零碼結束,
  絕不調整數字交差。
- 冪等/續載:ratings 若 COUNT(*) 是 5M 的整數倍 → 從下一塊續載;
  已滿 25,000,095 → 跳過;其他值 → TRUNCATE 全部重載(絕不 DELETE 部分列)。
- 報告:以 report_utils.upsert_section 更新 results/LOAD_REPORT.md 的「## 2.」章節,
  不碰 benchmark 的「## 1.」章節;跳過項目在報告中明確標註,不偽裝成耗時數字。
"""

from __future__ import annotations

import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from db import connect, sql_path  # noqa: E402
from apply_schema import split_statements  # noqa: E402
from report_utils import upsert_section  # noqa: E402
import preprocess_movies  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "ml-25m"
CHUNK_DIR = ROOT / "data" / "chunks"
TSV = ROOT / "data" / "prepared" / "movies.tsv"
UNPARSED = ROOT / "data" / "prepared" / "movies_year_unparsed.txt"
REPORT = ROOT / "results" / "LOAD_REPORT.md"
SECTION_HEADING = "## 2. 正式全量載入(25M → MySQL)"

CHUNK_ROWS = 5_000_000
N_CHUNKS = 5
RATINGS_TOTAL = 25_000_095

# ml-25m 四個 CSV 實測皆為 CRLF(\r\n)行尾;用 '\n' 會把 \r 黏進最後一欄——
# 數值欄(epoch)被 MySQL 容忍,但 links 的空 tmdbId 會變成 '\r' 使 NULLIF 失效
COMMON_CSV = ("CHARACTER SET utf8mb4 "
              "FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '\"' ESCAPED BY '' "
              "LINES TERMINATED BY '\\r\\n'")


def count_data_rows(path: Path, has_header: bool = True) -> int:
    n = 0
    last = b""
    with open(path, "rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            n += chunk.count(b"\n")
            last = chunk
    if last and not last.endswith(b"\n"):
        n += 1
    return n - 1 if has_header else n


def make_chunks() -> list[tuple[Path, int]]:
    """ratings.csv → 5 個無 header 的 chunk 檔(二進位串流)。
    前 4 塊各 5,000,000 列,最後一塊收餘數(5,000,095 列)——
    固定塊長會把 25,000,095 的尾端 95 列丟掉。冪等:總列數正確就跳過。
    回傳 [(chunk 路徑, 實際列數)]。"""
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    chunks = [CHUNK_DIR / f"ratings_chunk_{i:02d}.csv" for i in range(N_CHUNKS)]
    if all(c.exists() for c in chunks):
        counts = [count_data_rows(c, has_header=False) for c in chunks]
        if sum(counts) == RATINGS_TOTAL:
            print(f"[skip] chunk 檔已存在且總列數正確({sum(counts):,})")
            return list(zip(chunks, counts))
        print(f"[warn] chunk 總列數 {sum(counts):,} ≠ {RATINGS_TOTAL:,},重切")
    src = RAW / "ratings.csv"
    result = []
    with open(src, "rb") as f:
        f.readline()  # header
        for ci, chunk_path in enumerate(chunks):
            last = ci == N_CHUNKS - 1
            written = 0
            with open(chunk_path, "wb") as out:
                for line in f:
                    out.write(line)
                    written += 1
                    if not last and written == CHUNK_ROWS:
                        break
            result.append((chunk_path, written))
            print(f"[chunk] {chunk_path.name}: {written:,} 列", flush=True)
    assert sum(n for _, n in result) == RATINGS_TOTAL, "chunk 總列數與 25,000,095 不符"
    return result


def load_ratings(conn, chunks: list[tuple[Path, int]]) -> list[tuple[str, float, int, int]]:
    """回傳 [(chunk 名, 秒數, 本塊列數, 累計列數)];已載滿則回傳空。
    續載規則:COUNT(*) 恰為某塊結尾的累計值 → 從下一塊續載;否則 TRUNCATE 重載。"""
    boundaries = []  # 每塊載完後的累計列數
    cum = 0
    for _, n in chunks:
        cum += n
        boundaries.append(cum)

    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM ratings")
        count = cur.fetchone()[0]
    if count == RATINGS_TOTAL:
        print(f"[skip] ratings 已載滿 {count:,} 列")
        return []
    if count == 0:
        start = 0
    elif count in boundaries:
        start = boundaries.index(count) + 1
        print(f"[resume] ratings 現有 {count:,} 列,從第 {start} 塊續載")
    else:
        print(f"[reset] ratings 現有 {count:,} 列不在任何塊邊界,TRUNCATE 重載")
        with conn.cursor() as cur:
            cur.execute("TRUNCATE TABLE ratings")
        conn.commit()
        start = 0
    timings = []
    loaded = boundaries[start - 1] if start > 0 else 0
    for chunk_path, n_rows in chunks[start:]:
        sql = (f"LOAD DATA LOCAL INFILE '{sql_path(chunk_path)}' INTO TABLE ratings "
               f"{COMMON_CSV} (user_id, movie_id, rating, @ts) "
               f"SET rated_at = FROM_UNIXTIME(@ts)")
        t0 = time.perf_counter()
        with conn.cursor() as cur:
            cur.execute(sql)
        conn.commit()
        dt = time.perf_counter() - t0
        loaded += n_rows
        timings.append((chunk_path.name, dt, n_rows, loaded))
        print(f"[load] {chunk_path.name}: {dt:7.2f}s ({n_rows / dt:>9,.0f} rows/s) 累計 {loaded:,}",
              flush=True)
    return timings


def load_small_tables(conn) -> list[tuple[str, float, int]]:
    """movies(TSV)/ tags / links;冪等:表非空就跳過。回傳 [(表名, 秒數, 列數)]。"""
    jobs = [
        ("movies",
         f"LOAD DATA LOCAL INFILE '{sql_path(TSV)}' INTO TABLE movies "
         "CHARACTER SET utf8mb4 FIELDS TERMINATED BY '\\t' ESCAPED BY '' "
         "LINES TERMINATED BY '\\n' "
         "(movie_id, title, @year, genres) SET `year` = NULLIF(@year, '')"),
        ("tags",
         f"LOAD DATA LOCAL INFILE '{sql_path(RAW / 'tags.csv')}' INTO TABLE tags "
         f"{COMMON_CSV} IGNORE 1 LINES "
         "(user_id, movie_id, @tag, @ts) "
         "SET tag = NULLIF(@tag, ''), tagged_at = FROM_UNIXTIME(@ts)"),
        ("links",
         f"LOAD DATA LOCAL INFILE '{sql_path(RAW / 'links.csv')}' INTO TABLE links "
         f"{COMMON_CSV} IGNORE 1 LINES "
         "(movie_id, imdb_id, @tmdb) SET tmdb_id = NULLIF(@tmdb, '')"),
    ]
    results = []
    for table, sql in jobs:
        with conn.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) FROM {table}")
            existing = cur.fetchone()[0]
        if existing > 0:
            print(f"[skip] {table} 已有 {existing:,} 列")
            results.append((table, None, existing))  # None = 跳過,報告端明確標註,不得偽裝成 0.00s
            continue
        t0 = time.perf_counter()
        with conn.cursor() as cur:
            cur.execute(sql)
        conn.commit()
        dt = time.perf_counter() - t0
        with conn.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) FROM {table}")
            n = cur.fetchone()[0]
        results.append((table, dt, n))
        print(f"[load] {table}: {dt:.2f}s,{n:,} 列", flush=True)
    return results


def run_post_load(conn) -> list[tuple[str, float]]:
    """執行 post_load.sql,逐語句計時;ALTER/INSERT 有冪等防護。"""
    stmts = split_statements((ROOT / "post_load.sql").read_text(encoding="utf-8"))
    timings = []
    for stmt in stmts:
        head = " ".join(stmt.split()[:4])
        if stmt.upper().startswith("ALTER TABLE RATINGS"):
            with conn.cursor() as cur:
                cur.execute("SHOW INDEX FROM ratings WHERE Key_name = 'idx_movie_rating'")
                if cur.fetchall():
                    print("[skip] idx_movie_rating 已存在")
                    timings.append((head, None))  # 跳過也要進報告,明確標註
                    continue
        if stmt.upper().startswith("INSERT INTO MOVIE_GENRES"):
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM movie_genres")
                if cur.fetchone()[0] > 0:
                    print("[skip] movie_genres 已填充")
                    timings.append((head, None))
                    continue
        t0 = time.perf_counter()
        with conn.cursor() as cur:
            cur.execute(stmt)
        conn.commit()
        dt = time.perf_counter() - t0
        timings.append((head, dt))
        print(f"[post] {head} … {dt:.2f}s", flush=True)
    return timings


def reconcile(conn) -> tuple[list[tuple[str, int, int, int]], list[str], bool]:
    """核對表:CSV 資料列數 vs 表列數。回傳 (主對帳表, 衍生檢核行, 是否全過)。"""
    expected = {
        "ratings": count_data_rows(RAW / "ratings.csv"),
        "movies": count_data_rows(RAW / "movies.csv"),
        "tags": count_data_rows(RAW / "tags.csv"),
        "links": count_data_rows(RAW / "links.csv"),
    }
    rows = []
    ok = True
    for table, exp in expected.items():
        with conn.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) FROM {table}")
            got = cur.fetchone()[0]
        diff = got - exp
        ok = ok and diff == 0
        rows.append((table, exp, got, diff))

    # movie_genres 期望值:Σ(每片 pipe token 數),排除 "(no genres listed)"
    import csv as _csv
    exp_genres = 0
    with open(RAW / "movies.csv", "r", encoding="utf-8-sig", newline="") as f:
        reader = _csv.reader(f)
        next(reader)
        for _mid, _title, genres in reader:
            if genres != "(no genres listed)":
                exp_genres += len(genres.split("|"))
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM movie_genres")
        got_genres = cur.fetchone()[0]
    diff = got_genres - exp_genres
    ok = ok and diff == 0
    rows.append(("movie_genres(衍生)", exp_genres, got_genres, diff))

    derived = []
    with conn.cursor() as cur:
        cur.execute("SELECT GROUP_CONCAT(DISTINCT rating ORDER BY rating) FROM ratings")
        distinct_ratings = cur.fetchone()[0]
        expected_ratings = "0.5,1.0,1.5,2.0,2.5,3.0,3.5,4.0,4.5,5.0"
        mark = "✅" if distinct_ratings == expected_ratings else "❌"
        ok = ok and distinct_ratings == expected_ratings
        derived.append(f"- {mark} `DISTINCT rating` = {distinct_ratings}(應恰為 0.5–5.0 十個值)")

        cur.execute("SELECT MIN(rated_at), MAX(rated_at) FROM ratings")
        mn, mx = cur.fetchone()
        # 月級界線,與報告聲稱的強度一致(年級判斷會放過 2019-12 的異常值)
        in_range = datetime(1995, 1, 1) <= mn and mx < datetime(2019, 12, 1)
        mark = "✅" if in_range else "❌"
        ok = ok and in_range
        derived.append(f"- {mark} `rated_at` 範圍:{mn} ~ {mx}(UTC,應落在 1995-01 ~ 2019-11)")

        cur.execute("SELECT COUNT(*) FROM movies WHERE `year` IS NULL")
        year_null = cur.fetchone()[0]
        unparsed_n = count_data_rows(UNPARSED, has_header=False) if UNPARSED.exists() else -1
        mark = "✅" if year_null == unparsed_n else "❌"
        ok = ok and year_null == unparsed_n
        derived.append(f"- {mark} `movies.year IS NULL` = {year_null:,}"
                       f"(前處理失敗清單 {unparsed_n:,} 筆,見 data/prepared/movies_year_unparsed.txt)")

        # CRLF 事故的迴歸檢查:原始檔空 tmdbId(行內容以 ',' 結尾)筆數必須等於 DB 的 NULL 數
        # (若誤用 LINES TERMINATED BY '\n',空值會變成 '\r',NULLIF 失效、被轉成 0)
        exp_tmdb_null = 0
        with open(RAW / "links.csv", "rb") as f:
            f.readline()  # header
            for line in f:
                if line.rstrip(b"\r\n").endswith(b","):
                    exp_tmdb_null += 1
        cur.execute("SELECT COUNT(*) FROM links WHERE tmdb_id IS NULL")
        got_tmdb_null = cur.fetchone()[0]
        mark = "✅" if got_tmdb_null == exp_tmdb_null else "❌"
        ok = ok and got_tmdb_null == exp_tmdb_null
        derived.append(f"- {mark} `links.tmdb_id IS NULL` = {got_tmdb_null:,}"
                       f"(原始檔空 tmdbId {exp_tmdb_null:,} 筆,必須相等)")

        cur.execute("SELECT COUNT(*) FROM tags WHERE tag IS NULL")
        derived.append(f"- ℹ️ `tags.tag IS NULL` = {cur.fetchone()[0]:,}(CSV 空字串轉 NULL)")
    return rows, derived, ok


def main() -> None:
    wall0 = time.perf_counter()
    preprocess_movies.main()
    chunks = make_chunks()
    conn = connect()

    ratings_timings = load_ratings(conn, chunks)
    small_timings = load_small_tables(conn)
    post_timings = run_post_load(conn)
    rows, derived, ok = reconcile(conn)
    conn.close()
    wall = time.perf_counter() - wall0

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [SECTION_HEADING, "", f"執行時間:{now};方法:LOAD DATA LOCAL INFILE(招牌實驗勝出方法)", ""]

    lines += ["### ratings:5 塊(前 4 塊各 5,000,000 列、末塊 5,000,095 列;無 header,每塊一個交易)", ""]
    if ratings_timings:
        lines += ["| chunk | 秒數 | 本塊列數 | rows/sec | 累計列數 |", "|---|---:|---:|---:|---:|"]
        for name, dt, n_rows, cum in ratings_timings:
            lines.append(f"| {name} | {dt:.2f} | {n_rows:,} | {n_rows / dt:,.0f} | {cum:,} |")
        total_load = sum(t for _, t, _, _ in ratings_timings)
        total_rows = sum(n for _, _, n, _ in ratings_timings)
        lines += ["", f"ratings 載入小計:**{total_load:.2f}s**"
                      f"(平均 {total_rows / total_load:,.0f} rows/s)", ""]
    else:
        lines += ["(本次執行時 ratings 已載滿,未重載)", ""]

    lines += ["### movies / tags / links", "",
              "| 表 | 秒數 | 列數 |", "|---|---:|---:|"]
    for table, dt, n in small_timings:
        cell = "跳過(沿用既有資料)" if dt is None else f"{dt:.2f}"
        lines.append(f"| {table} | {cell} | {n:,} |")

    lines += ["", "### 載入後步驟(先載後建索引)", "",
              "| 步驟 | 秒數 |", "|---|---:|"]
    for head, dt in post_timings:
        cell = "跳過(已存在)" if dt is None else f"{dt:.2f}"
        lines.append(f"| `{head} …` | {cell} |")

    lines += ["", "### 對帳核對表(紅線:差異必須為 0)", "",
              "| 表 | CSV 資料列數 | 載入列數 | 差異 |", "|---|---:|---:|---:|"]
    for table, exp, got, diff in rows:
        mark = "✅" if diff == 0 else "❌"
        lines.append(f"| {table} | {exp:,} | {got:,} | {diff} {mark} |")

    lines += ["", "### 衍生檢核", ""] + derived
    had_skips = (not ratings_timings or any(dt is None for _, dt, _ in small_timings)
                 or any(dt is None for _, dt in post_timings))
    skip_note = ("(本回合含跳過項目,總耗時僅涵蓋實際執行的工作,非乾淨全量成本)"
                 if had_skips else "(本回合自乾淨資料庫完整執行,無任何跳過項目)")
    lines += ["", f"**本階段總耗時(前處理+切塊+載入+索引+ANALYZE+對帳):{wall:.1f}s** {skip_note}", ""]
    upsert_section(REPORT, SECTION_HEADING, "\n".join(lines))

    print(f"\n[report] 已寫入 {REPORT}")
    if not ok:
        sys.exit("[FAIL] 對帳未通過!差異非 0,依 PLAN.md 紅線查因,絕不硬過。")
    print(f"[done] 全部對帳通過,總耗時 {wall:.1f}s")


if __name__ == "__main__":
    main()
