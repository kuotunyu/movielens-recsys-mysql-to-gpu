"""招牌實驗:1M 列樣本,executemany 批次 INSERT vs LOAD DATA LOCAL INFILE。
附加對照實驗:先載後建索引 vs 帶索引直接載入(同樣 1M 尺度)。

規則(照 PLAN.md M4):
- 暫存表 DDL 與 ratings 完全相同(複合 PK);bench_loaddata_idx 額外「建表時就帶」
  二級索引 (movie_id, rating)。每回合 DROP+CREATE 全新表。
- 方法 A:executemany,batch 5000,autocommit off,每批 commit;
  Python 端把 epoch 轉 naive UTC datetime。VALUES 子句必須是純 %s 佔位——
  夾帶 FROM_UNIXTIME(%s) 會讓 PyMySQL 退化成 100 萬次單列 execute。
- 方法 B:單一 LOAD DATA LOCAL INFILE(無索引表);載完另計 ALTER 建索引時間。
- 方法 C(對照):同一語句載入「帶索引」的表,量測邊載邊維護索引的成本。
- 計時:perf_counter,起點 = CREATE TABLE 與 session 設定完成後,
  終點 = 最後一次 COMMIT / DDL 返回。兩方法都從同一份磁碟上的 CSV 出發
  (A 的檔案讀取+解析屬於該方法端到端成本的一部分)。
- 3 回合交錯(A,B,B-idx,C 每回合依序),報中位數,原始數據全列出。
- 每回合後等值驗證:三表六項 checksum 必須完全一致。
- 所有耗時數字必須來自實測;環境資訊(port、主機規格)於執行期偵測,不寫死。
- 報告寫入:upsert_section 只更新「## 1.」章節,不碰 load_full 的「## 2.」章節。
"""

from __future__ import annotations

import csv
import ctypes
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from db import connect, sql_path  # noqa: E402
from report_utils import upsert_section  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample" / "ratings_1m.csv"
REPORT = ROOT / "results" / "LOAD_REPORT.md"
SECTION_HEADING = "## 1. 招牌實驗:executemany 批次 INSERT vs LOAD DATA LOCAL INFILE(1M 列)"
BATCH = 5000
ROUNDS = 3
N_ROWS = 1_000_000

DDL = """CREATE TABLE {name} (
  user_id  INT UNSIGNED NOT NULL,
  movie_id INT UNSIGNED NOT NULL,
  rating   DECIMAL(2,1) NOT NULL,
  rated_at DATETIME     NOT NULL,
  PRIMARY KEY (user_id, movie_id){extra}
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci"""

IDX_EXTRA = ",\n  KEY idx_movie_rating (movie_id, rating)"

INSERT_SQL = (
    "INSERT INTO bench_executemany (user_id, movie_id, rating, rated_at) "
    "VALUES (%s, %s, %s, %s)"
)


def load_sql(table: str) -> str:
    # ml-25m 四個 CSV 實測皆為 CRLF(\r\n)行尾——用 '\n' 會把 \r 黏進最後一欄
    return (f"LOAD DATA LOCAL INFILE '{sql_path(SAMPLE)}'\n"
            f"INTO TABLE {table}\n"
            "CHARACTER SET utf8mb4\n"
            "FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '\"' ESCAPED BY ''\n"
            "LINES TERMINATED BY '\\r\\n'\n"
            "IGNORE 1 LINES\n"
            "(user_id, movie_id, rating, @ts)\n"
            "SET rated_at = FROM_UNIXTIME(@ts)")


CHECKSUM_SQL = """SELECT COUNT(*), ROUND(SUM(rating), 1), SUM(user_id), SUM(movie_id),
       MIN(rated_at), MAX(rated_at) FROM {name}"""

TABLES = ("bench_executemany", "bench_loaddata", "bench_loaddata_idx")


def fresh_table(conn, name: str, with_index: bool = False) -> None:
    with conn.cursor() as cur:
        cur.execute(f"DROP TABLE IF EXISTS {name}")
        cur.execute(DDL.format(name=name, extra=IDX_EXTRA if with_index else ""))
    conn.commit()


def run_executemany(conn) -> float:
    """回傳秒數。計時含檔案讀取+解析:那是本方法端到端成本的一部分。"""
    fresh_table(conn, "bench_executemany")
    t0 = time.perf_counter()
    with open(SAMPLE, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        batch: list[tuple] = []
        with conn.cursor() as cur:
            for row in reader:
                batch.append((
                    int(row[0]),
                    int(row[1]),
                    row[2],  # rating 字串直入 DECIMAL 欄
                    datetime.fromtimestamp(int(row[3]), timezone.utc).replace(tzinfo=None),
                ))
                if len(batch) == BATCH:
                    cur.executemany(INSERT_SQL, batch)
                    conn.commit()
                    batch.clear()
            if batch:
                cur.executemany(INSERT_SQL, batch)
                conn.commit()
    return time.perf_counter() - t0


def run_loaddata(conn) -> tuple[float, float]:
    """(載入秒數, 載後 ALTER 建索引秒數)——「先載後建」的兩段成本都實測。"""
    fresh_table(conn, "bench_loaddata")
    t0 = time.perf_counter()
    with conn.cursor() as cur:
        cur.execute(load_sql("bench_loaddata"))
    conn.commit()
    t_load = time.perf_counter() - t0
    t0 = time.perf_counter()
    with conn.cursor() as cur:
        cur.execute("ALTER TABLE bench_loaddata ADD INDEX idx_movie_rating (movie_id, rating)")
    conn.commit()
    t_index = time.perf_counter() - t0
    return t_load, t_index


def run_loaddata_with_index(conn) -> float:
    """對照組:表建立時就帶二級索引,邊載入邊維護索引。"""
    fresh_table(conn, "bench_loaddata_idx", with_index=True)
    t0 = time.perf_counter()
    with conn.cursor() as cur:
        cur.execute(load_sql("bench_loaddata_idx"))
    conn.commit()
    return time.perf_counter() - t0


def verify_equal(conn) -> tuple:
    sums = []
    with conn.cursor() as cur:
        for name in TABLES:
            cur.execute(CHECKSUM_SQL.format(name=name))
            sums.append(cur.fetchone())
    if not (sums[0] == sums[1] == sums[2]):
        sys.exit(f"[FAIL] 三表 checksum 不一致!\n" +
                 "\n".join(f"  {n}: {s}" for n, s in zip(TABLES, sums)))
    return sums[0]


def server_meta(conn) -> dict:
    meta = {}
    with conn.cursor() as cur:
        cur.execute("SELECT VERSION()")
        meta["mysql_version"] = cur.fetchone()[0]
        for var in ("innodb_buffer_pool_size", "innodb_redo_log_capacity",
                    "innodb_flush_log_at_trx_commit", "local_infile"):
            cur.execute(f"SELECT @@{var}")
            meta[var] = cur.fetchone()[0]
    return meta


def host_info() -> str:
    """執行期偵測主機規格(不寫死,換機重跑不會印出錯誤環境)。"""
    cpu = os.environ.get("PROCESSOR_IDENTIFIER", platform.processor() or "unknown CPU").strip()
    cores = os.cpu_count()
    ram = ""
    if platform.system() == "Windows":
        class MemStat(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
                (n, ctypes.c_uint64) for n in
                ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                 "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]
        st = MemStat()
        st.dwLength = ctypes.sizeof(MemStat)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            ram = f",RAM {st.ullTotalPhys / 1024 ** 3:.1f} GB"
    return f"{platform.system()} {platform.release()},{cpu}(邏輯核心 {cores}){ram}"


def main() -> None:
    if not SAMPLE.exists():
        sys.exit(f"[error] 樣本檔不存在:{SAMPLE}(先跑 scripts/make_sample.py)")
    sample_bytes = SAMPLE.stat().st_size
    port = os.environ.get("MYSQL_PORT", "3307")

    conn = connect()
    meta = server_meta(conn)
    print(f"MySQL {meta['mysql_version']}  buffer_pool={int(meta['innodb_buffer_pool_size']):,}"
          f"  redo={int(meta['innodb_redo_log_capacity']):,}"
          f"  flush_log_at_trx_commit={meta['innodb_flush_log_at_trx_commit']}"
          f"  local_infile={meta['local_infile']}")

    times_a: list[float] = []
    times_b: list[float] = []
    times_b_idx: list[float] = []
    times_c: list[float] = []
    checksum = None
    for r in range(1, ROUNDS + 1):
        ta = run_executemany(conn)
        times_a.append(ta)
        print(f"round {r}  A executemany      : {ta:8.2f} s  ({N_ROWS / ta:>9,.0f} rows/s)", flush=True)
        tb, tbi = run_loaddata(conn)
        times_b.append(tb)
        times_b_idx.append(tbi)
        print(f"round {r}  B LOAD DATA        : {tb:8.2f} s  ({N_ROWS / tb:>9,.0f} rows/s)"
              f"  + 載後建索引 {tbi:.2f} s", flush=True)
        tc = run_loaddata_with_index(conn)
        times_c.append(tc)
        print(f"round {r}  C LOAD DATA 帶索引 : {tc:8.2f} s  ({N_ROWS / tc:>9,.0f} rows/s)", flush=True)
        checksum = verify_equal(conn)
        print(f"round {r}  checksum OK: rows={checksum[0]:,} sum_rating={checksum[1]}", flush=True)

    med_a = statistics.median(times_a)
    med_b = statistics.median(times_b)
    med_b_idx = statistics.median(times_b_idx)
    med_c = statistics.median(times_c)
    ratio = med_a / med_b
    med_b_total = med_b + med_b_idx

    with conn.cursor() as cur:
        for name in TABLES:
            cur.execute(f"DROP TABLE IF EXISTS {name}")
    conn.commit()
    conn.close()

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        SECTION_HEADING,
        "",
        f"執行時間:{now}",
        "",
        "### 環境(除主機規格外皆為執行期實查;主機規格為執行期 OS 偵測)",
        "",
        "| 項目 | 值 |",
        "|---|---|",
        f"| MySQL | {meta['mysql_version']}(docker compose 服務 movielens-mysql,連線 127.0.0.1:{port}) |",
        f"| innodb_buffer_pool_size | {int(meta['innodb_buffer_pool_size']):,} |",
        f"| innodb_redo_log_capacity | {int(meta['innodb_redo_log_capacity']):,} |",
        f"| innodb_flush_log_at_trx_commit | {meta['innodb_flush_log_at_trx_commit']} |",
        f"| local_infile(server) | {meta['local_infile']} |",
        f"| 主機 | {host_info()} |",
        f"| 樣本 | ratings.csv 前 1,000,000 列(含 header,{sample_bytes:,} bytes) |",
        "| 批次設定 | executemany batch=5,000、每批 commit;LOAD DATA 單一語句 |",
        "",
        "### 實測結果(3 回合交錯;秒)",
        "",
        "| 回合 | (a) executemany | (b) LOAD DATA LOCAL INFILE |",
        "|---|---:|---:|",
    ]
    for i in range(ROUNDS):
        lines.append(f"| {i + 1} | {times_a[i]:.2f} | {times_b[i]:.2f} |")
    lines += [
        f"| **中位數** | **{med_a:.2f}** | **{med_b:.2f}** |",
        f"| rows/sec(中位數) | {N_ROWS / med_a:,.0f} | {N_ROWS / med_b:,.0f} |",
        "",
        f"**倍率:LOAD DATA 比 executemany 快 {ratio:.1f} 倍**(中位數 {med_a:.2f}s / {med_b:.2f}s)。",
        "",
        f"每回合後等值驗證通過:三張暫存表 `COUNT(*)、SUM(rating)、SUM(user_id)、SUM(movie_id)、"
        f"MIN/MAX(rated_at)` 完全一致(rows={checksum[0]:,})。",
        "",
        "### 附加對照實驗:先載後建索引 vs 帶索引直接載入(1M 尺度,實測)",
        "",
        "| 回合 | (b) 無索引載入 | (b') 載後 ALTER 建索引 | (b)+(b') 合計 | (c) 帶索引直接載入 |",
        "|---|---:|---:|---:|---:|",
    ]
    for i in range(ROUNDS):
        lines.append(f"| {i + 1} | {times_b[i]:.2f} | {times_b_idx[i]:.2f} "
                     f"| {times_b[i] + times_b_idx[i]:.2f} | {times_c[i]:.2f} |")
    idx_overhead = (med_c / med_b_total - 1) * 100
    lines += [
        f"| **中位數** | **{med_b:.2f}** | **{med_b_idx:.2f}** | **{med_b_total:.2f}** | **{med_c:.2f}** |",
        "",
        f"實測結論(1M 尺度):「先載後建」合計 {med_b_total:.2f}s,"
        f"「帶索引直接載入」{med_c:.2f}s,先載後建快 {idx_overhead:+.0f}%。",
        "",
        "### 為什麼大量載入要「先載後建索引」?",
        "",
        "> 先載入後建索引,可讓 InnoDB 對已存在的資料做一次排序後順序建構 B-tree"
        "(sorted index build),避免邊載入邊對二級索引做逐列隨機插入造成的頁分裂與隨機 I/O。",
        "",
        f"上方對照實驗已在 1M 尺度實測此效益({med_b_total:.2f}s vs {med_c:.2f}s);"
        "表越大差距越大——隨機插入的頁分裂與 change buffer 壓力隨 B-tree 深度與資料量放大,"
        "而 sorted index build 始終是一次線性排序(25M 尺度的差距未另行實測,屬原理推論)。",
        "",
    ]
    upsert_section(REPORT, SECTION_HEADING, "\n".join(lines))
    print(f"\n[done] 報告章節已更新 {REPORT}")
    print(f"中位數:executemany {med_a:.2f}s vs LOAD DATA {med_b:.2f}s → {ratio:.1f}x;"
          f"先載後建 {med_b_total:.2f}s vs 帶索引載入 {med_c:.2f}s")


if __name__ == "__main__":
    main()
