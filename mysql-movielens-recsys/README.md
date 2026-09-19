# mysql-movielens-recsys — 第一階段:ml-25m 大量載入 MySQL 實測

把 MovieLens **ml-25m**(25,000,095 筆評分)灌進 Docker 上的 MySQL 8.4,
核心主題是「**大量載入的正確做法**」與真實實測數據:

- 招牌實驗:`pymysql executemany` 批次 INSERT vs `LOAD DATA LOCAL INFILE`,
  1M 列樣本、3 回合交錯實測 → [results/LOAD_REPORT.md](results/LOAD_REPORT.md)
- 先載後建索引(load-first-index-later)策略與逐表對帳(差異必須為 0)
- 6 題 SQL 探索(視窗函數、長尾集中度、加權評分、稀疏度)
  → [results/SQL_REPORT.md](results/SQL_REPORT.md)

這是「從 MySQL 到 GPU 深度學習」系列的第一階段;實作藍圖見 [PLAN.md](PLAN.md)。

## 範圍註明

ml-25m 的 `genome-scores.csv` / `genome-tags.csv`(tag genome 相關性矩陣)
**本階段跳過**,不解壓、不建表;後續深度學習階段有需要再納入。

## 環境需求

- Windows / macOS / Linux + Docker(Compose v2)
- [uv](https://docs.astral.sh/uv/)(Python 由 uv 管理,pin 3.12)
- 磁碟約 11 GB(原始資料 ~1 GB、chunk 中間檔 ~0.7 GB、MySQL datadir ~6–9 GB)

## 與其他專案的隔離

本專案假設本機 3306 已有別的 MySQL:
- 對外 port 預設 **3307**(`.env` 的 `MYSQL_PORT` 可改)
- Docker named volume 獨立命名 `movielens_mysql_data`
- compose project name 固定 `movielens`

啟動前先依[系列根目錄的連接埠檢查說明](../README.md#mysql-啟動前檢查與替代埠)檢查；替代埠須同步到第二階段 `.env`，獨立 volume 不會避免與其他專案的主機埠衝突。

## 重現步驟

```bash
# 0) 憑證:複製 .env.example 為 .env,填入自己的密碼
cp .env.example .env

# 1) 起 MySQL 8.4(等 healthcheck 變 healthy)
uv run python scripts/check_mysql_port.py  # First/stopped DB only; skip if this DB already runs
# Continue only if the pre-start check succeeds.
docker compose up -d

# 2) Python 環境
uv sync

# 3) 下載 ml-25m(~262 MB)並解壓四個 CSV,印欄位與筆數
uv run python scripts/fetch_data.py

# 4) 建 schema(ratings 不含二級索引——先載後建)
uv run python scripts/apply_schema.py

# 5) 招牌實驗:兩種載入法實測(1M 列樣本)→ results/LOAD_REPORT.md
uv run python scripts/make_sample.py
uv run python scripts/benchmark_load.py

# 6) 全量載入 25M + 建索引 + ANALYZE + 對帳 → 附加到 LOAD_REPORT.md
uv run python scripts/load_full.py

# 7) 六題 SQL 探索 → results/SQL_REPORT.md
uv run python scripts/run_sql_report.py
```

## 專案結構

```
docker-compose.yml      MySQL 8.4:utf8mb4、local_infile、skip-log-bin、
                        buffer pool 4G、redo 2G、flush_log_at_trx_commit=2
schema.sql              4+1 張表 DDL(型別/索引附註解;ratings 無二級索引)
post_load.sql           載入後:建 (movie_id, rating) 索引、填 movie_genres、ANALYZE
scripts/
  db.py                 連線單一事實來源(UTC session、local_infile、絕對路徑 .env)
  report_utils.py       LOAD_REPORT 章節 upsert(各腳本只擁有自己的章節,重跑不互毀)
  fetch_data.py         下載/解壓/印欄位與筆數
  apply_schema.py       套用 schema.sql(引號感知的語句切割)
  make_sample.py        前 1M 列樣本(二進位串流,原樣保留 CRLF 行尾)
  benchmark_load.py     招牌實驗 + 先載後建對照實驗(3 回合交錯、中位數、等值驗證)
  preprocess_movies.py  title → year 解析(regex 錨定字尾),輸出 TSV
  load_full.py          分塊 LOAD DATA、post_load、逐表對帳(紅線:差異=0)
  run_sql_report.py     跑 sql/01–06,產出含真實耗時的報告
sql/01…06_*.sql         一題一檔(檔頭 -- name / -- interpretation)
results/                LOAD_REPORT.md、SQL_REPORT.md(實測交付物)
data/                   原始資料與中間檔(gitignore,可由腳本重現)
```

## 大量載入的四個關鍵決策(含一個實戰坑)

1. **LOAD DATA LOCAL INFILE 而非逐批 INSERT**:實測倍率見 LOAD_REPORT。
   兩端都要開旗標:server `--local-infile=1` + client `local_infile=True`。
2. **先載後建索引**:先載入後建索引,可讓 InnoDB 對已存在的資料做一次
   排序後順序建構 B-tree(sorted index build),避免邊載入邊對二級索引做
   逐列隨機插入造成的頁分裂與隨機 I/O。1M 尺度的對照實測
   (先載後建 vs 帶索引直接載入)見 LOAD_REPORT 的附加實驗章節。
3. **載入期伺服器調校**:`--skip-log-bin`(單機分析庫不需要 binlog)、
   `--innodb-flush-log-at-trx-commit=2`(資料可重載,不必每 commit fsync)、
   `--innodb-redo-log-capacity=2G`(吸收 5M 列/塊的寫入尖峰)。
4. **行尾一定要用位元組驗證,不能用猜的**:ml-25m 四個 CSV 實測皆為
   **CRLF(`\r\n`)行尾**。若用 `LINES TERMINATED BY '\n'`,`\r` 會黏進每列最後一欄:
   數值欄被 MySQL 默默容忍(值恰好正確),但 links 的空 tmdbId 會變成 `'\r'`,
   `NULLIF(@v,'')` 失效、被轉成 0——**列數對帳全過也抓不到**。
   對策:`LINES TERMINATED BY '\r\n'` + 對帳加入「原始檔空值筆數 = DB NULL 筆數」檢查。
