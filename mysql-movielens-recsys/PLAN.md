# mysql-movielens-recsys 第一階段:ml-25m 大量載入 MySQL 實測計畫

> 本檔是實作藍圖:實作全程照此執行,過程中的調整需先回寫本檔再動工。

## Context(背景與目標)

把 MovieLens ml-25m(25,000,095 筆評分)灌進 Docker 上的 MySQL 8,核心交付是
「大量載入的正確做法」與**真實實測數據**:executemany 批次 INSERT vs
`LOAD DATA LOCAL INFILE` 的招牌對比實驗、先載後建索引策略、逐表對帳,以及 6 題
SQL 探索報告。這是「從 MySQL 到 GPU 深度學習」系列的第一階段,之後會整理上 GitHub。

**⚠️ 最高優先安全規則**:上層資料夾已存在一個含真實第三方 API 金鑰的 `.env`,
任何腳本與任何步驟都不得讀寫、覆蓋或搬移它。本專案的 MySQL 憑證放在專案根目錄
自己的 `.env`(全新檔案),`python-dotenv` 一律用專案根的絕對路徑載入,
不讓它向上層目錄搜尋。

## 環境現況(2026-07-18 驗證)

| 項目 | 狀態 |
|---|---|
| OS / 硬體 | Windows 11 Home,i7-13700(16C/24T),RAM 31.7 GB,C: 剩 139 GB |
| Docker | Docker 29.6.1 + Compose v5.3.0 |
| Port | 本專案固定用 **3307**(3306 保留給另一專案);volume 獨立命名 `movielens_mysql_data` |
| Python | uv 管理、pin 3.12 |
| 磁碟需求估算 | 原始資料 ~1 GB + chunk 副本 0.7 GB + MySQL datadir ~6–9 GB ≈ 11 GB |

## 關鍵決策總表(每項一個定案)

| 決策點 | 定案 | 一行理由 |
|---|---|---|
| MySQL image | `mysql:8.4`(LTS) | `mysql:8` 是浮動 tag;8.4 鎖 major.minor 仍自動吃安全 patch |
| buffer pool | 4G | 主機與其他專案共用,4G 已容納 ratings 工作集(~2 GB) |
| 載入期伺服器旗標 | `--skip-log-bin`、`--innodb-redo-log-capacity=2G`、`--innodb-flush-log-at-trx-commit=2`、`--local-infile=1` | 單機分析庫:關 binlog 省一倍寫入;redo 2G 吸收 5M 列/批尖峰;資料可重載容忍掉 1 秒 |
| 8.4 地雷 | 不設 `default-authentication-plugin`(已移除);不用 `innodb_log_file_size`(已移除);PyMySQL 必裝 `cryptography`(caching_sha2_password) | 從 8.0 教學抄設定會直接啟動失敗 |
| Python 依賴 | `pymysql` + `cryptography` + `python-dotenv`,僅此三個 | 最薄;下載用 stdlib urllib |
| 欄位命名 | snake_case:`user_id / movie_id / rating / rated_at` | 依 spec |
| rating 型別 | `DECIMAL(2,1)` | 可讀性優先,免 /2.0 換算;比 TINYINT 半星編碼僅多 ~25 MB |
| rated_at 型別 | `DATETIME`(UTC) | 避開 TIMESTAMP 2038 與時區隱式換算;每條連線先 `SET time_zone='+00:00'` 再 `FROM_UNIXTIME` |
| ratings PK | 複合 `(user_id, movie_id)` | CSV 依 userId 排序 → clustered 近乎循序插入;免 8B 代理鍵 |
| ratings 二級索引 | 只建一個 `(movie_id, rating)`,**載入後才建** | JOIN + per-movie 聚合的 covering index;先載後建走 sorted index build |
| tags PK | `tag_id INT UNSIGNED AUTO_INCREMENT` | (user,movie,tag) 官方不保證唯一,且 ai_ci 大小寫不敏感會撞鍵 |
| imdb_id | `VARCHAR(10)` 保留前導零 | "0114709" 是識別碼,直接可組 `tt`-URL |
| tmdb_id | `INT UNSIGNED NULL` + `NULLIF(@v,'')` | CSV 有空值;strict mode 下空字串進 INT 會報錯 |
| year 解析 | Python 前處理(62k 列,輸出 TSV) | regex 可測、解析失敗可逐筆記錄進報告;title 保留原始完整字串 |
| genres 拆分 | 建永久正規化表 `movie_genres`(載入後用 JSON_TABLE 拆一次) | 之後每個查詢都是普通 JOIN;未來 GPU 階段特徵工程也用得到 |
| 全量分塊 | ratings 切 5 塊、無 header:前 4 塊各 5,000,000 列,末塊 5,000,095 列(收餘數,固定塊長會丟尾端 95 列) | 進度可視、失敗只重載一塊、寫入量低於 redo 2G;無 header → 五塊共用同一條語句 |
| LOAD DATA 通用子句 | `CHARACTER SET utf8mb4 FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '"' ESCAPED BY '' LINES TERMINATED BY '\r\n'` | ml-25m 是 RFC4180(`""` 跳脫);`ESCAPED BY ''` 防止 tag 內反斜線被吃掉;**實作時實測四個 CSV 皆為 CRLF 行尾**——用 `'\n'` 會把 `\r` 黏進末欄(links 空 tmdbId 因此 NULLIF 失效變 0),對帳需含「原始檔空 tmdbId 數 = DB NULL 數」迴歸檢查 |
| Benchmark 回合 | 每方法 3 回合、交錯執行(A,B,A,B,A,B)、報**中位數**,原始 6 筆全列出 | 吸收 Windows 背景抖動;1M 列單回合成本低 |
| git | 本階段**不 git init**(使用者之後自行整理上 GitHub),但 `.gitignore` + `.env.example` 先備妥 | 使用者自行處理 GitHub |
| 文件語言 | 繁體中文(README、報告、註解) | 與使用者溝通語言一致 |

## 專案結構

```
mysql-movielens-recsys/
├── PLAN.md                  ← 本檔
├── README.md                ← M7 收尾寫(含 genome 兩檔跳過的註明、如何重現)
├── docker-compose.yml
├── .env                     ← 只放 MySQL 憑證(gitignore)
├── .env.example             ← 進 git,值為 changeme 佔位
├── .gitignore
├── pyproject.toml           ← uv 管理,pin Python 3.12
├── schema.sql               ← 4+1 張表 DDL;ratings 不含二級索引
├── post_load.sql            ← 載入後:建二級索引 + 填 movie_genres + ANALYZE
├── scripts/
│   ├── db.py                ← 連線單一事實來源
│   ├── report_utils.py      ← LOAD_REPORT 章節 upsert(各腳本只擁有自己的章節,重跑不摧毀他人章節)
│   ├── fetch_data.py        ← 下載/解壓/印欄位與筆數
│   ├── apply_schema.py      ← 套用 schema.sql(引號感知的語句切割,亦被 load_full 引用)
│   ├── preprocess_movies.py ← title → year 解析,輸出 TSV
│   ├── make_sample.py       ← 二進位串流取前 1M 列樣本
│   ├── benchmark_load.py    ← 招牌實驗 + 先載後建對照實驗 → results/LOAD_REPORT.md
│   ├── load_full.py         ← 全量載入 + post_load + 對帳
│   └── run_sql_report.py    ← 跑 sql/01–06 → results/SQL_REPORT.md
├── sql/01…06_*.sql          ← 一題一檔
├── data/{raw,sample,chunks} ← 全部 gitignore
└── results/{LOAD_REPORT.md, SQL_REPORT.md}
```

## 里程碑(依序執行,M4 招牌實驗一定在 M5 全量之前)

### M0 專案骨架
目錄結構、`.gitignore`(最先)、`.env`(隨機 24 字元密碼)+`.env.example`、
`uv init` + `uv python pin 3.12` + `uv add pymysql cryptography python-dotenv`;
之後所有腳本用 `uv run scripts/xxx.py` 執行。

### M1 Docker MySQL 起服務
啟動 Docker Desktop(輪詢 `docker info`)→ `docker compose up -d` → 等 healthy →
驗證 `SELECT @@local_infile, @@innodb_buffer_pool_size, @@version`。
compose 要點:mysql:8.4、3307:3306、named volume `movielens_mysql_data`、
utf8mb4、`--local-infile=1 --skip-log-bin --innodb-buffer-pool-size=4G
--innodb-redo-log-capacity=2G --innodb-flush-log-at-trx-commit=2`、
healthcheck `mysqladmin ping`(`$$` 逃逸讓密碼於容器內展開)、`start_period: 60s`。

### M2 資料下載(scripts/fetch_data.py)
- 下載 `https://files.grouplens.org/datasets/movielens/ml-25m.zip`(~262 MB)到
  `data/raw/`,已存在且大小正確則跳過(冪等)。
- 只解壓 ratings/movies/tags/links 四個 CSV + README.txt(genome 兩檔本階段跳過)。
- 印出每檔欄位名與資料筆數(8 MB 區塊二進位數 `\n`)。
  預期:ratings 25,000,095 / movies 62,423 / tags 1,093,360 / links 62,423(以實際印出為準)。

### M3 Schema(schema.sql + scripts/db.py)
- db.py:`pymysql.connect(…, charset='utf8mb4', local_infile=True, autocommit=False)`;
  每條連線建立後 `SET time_zone='+00:00'; SET unique_checks=0; SET foreign_key_checks=0;`
  sql_mode 維持預設 STRICT。
- DDL 定案:

```sql
CREATE TABLE ratings (
  user_id  INT UNSIGNED NOT NULL,
  movie_id INT UNSIGNED NOT NULL,
  rating   DECIMAL(2,1) NOT NULL,
  rated_at DATETIME     NOT NULL,
  PRIMARY KEY (user_id, movie_id)   -- CSV 依 userId 排序 → 循序 clustered 插入
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
-- 二級索引一律延後到 post_load.sql(先載後建)

CREATE TABLE movies (
  movie_id INT UNSIGNED NOT NULL PRIMARY KEY,
  title    VARCHAR(255) NOT NULL,           -- 保留原始完整字串(含年份括號)
  year     SMALLINT UNSIGNED NULL,          -- 由 title 解析;解析不到為 NULL
  genres   VARCHAR(255) NOT NULL            -- 原始 pipe 字串;正規化版在 movie_genres
);

CREATE TABLE tags (
  tag_id    INT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
  user_id   INT UNSIGNED NOT NULL,
  movie_id  INT UNSIGNED NOT NULL,
  tag       VARCHAR(500) NULL,              -- 空字串 NULLIF 轉 NULL
  tagged_at DATETIME     NOT NULL
);

CREATE TABLE links (
  movie_id INT UNSIGNED NOT NULL PRIMARY KEY,
  imdb_id  VARCHAR(10)  NOT NULL,           -- 保留前導零
  tmdb_id  INT UNSIGNED NULL                -- 空值→NULL
);

CREATE TABLE movie_genres (                 -- post_load 時填充
  movie_id INT UNSIGNED NOT NULL,
  genre    VARCHAR(32)  NOT NULL,
  PRIMARY KEY (movie_id, genre)
);
```

### M4 招牌實驗(scripts/benchmark_load.py)→ results/LOAD_REPORT.md
1. `make_sample.py`:**二進位模式**串流複製 header + 前 1,000,000 條資料列
   → `data/sample/ratings_1m.csv`(避免 Windows 文字模式把 `\n` 寫成 `\r\n`)。
2. 兩張暫存表 `bench_executemany` / `bench_loaddata`,DDL 與 ratings 完全相同;
   每回合 `DROP TABLE IF EXISTS` + `CREATE TABLE`。
3. 方法 A(executemany):batch 5000、autocommit off、每批 commit(共 200 次);
   Python 端把 epoch 轉 naive UTC datetime。
   **陷阱**:VALUES 子句必須是純 `%s` 佔位——夾帶 `FROM_UNIXTIME(%s)` 會讓 PyMySQL 的
   executemany 退化成 100 萬次單列 execute,基準直接失真。
4. 方法 B(LOAD DATA):單一語句(通用子句 + `IGNORE 1 LINES`)
   `(user_id, movie_id, rating, @ts) SET rated_at = FROM_UNIXTIME(@ts)` + COMMIT;
   SQL 內路徑一律正斜線 `C:/...`。
5. 計時:`time.perf_counter()`,起點 = CREATE TABLE 與 session 設定完成後,
   終點 = 最後一次 COMMIT 返回。3 回合交錯(A,B,A,B,A,B),報中位數。
6. 每回合後等值驗證:兩表 `COUNT(*)、ROUND(SUM(rating),1)、SUM(user_id)、SUM(movie_id)、MIN/MAX(rated_at)` 必須一致。
7. LOAD_REPORT.md 記錄:6 筆原始秒數 + 中位數 + 倍率、MySQL 版本與關鍵變數、
   主機規格、樣本檔 bytes/列數、執行時刻(UTC),以及需求指定的一句話:
   > 先載入後建索引,可讓 InnoDB 對已存在的 2,500 萬列做一次排序後順序建構 B-tree
   >(sorted index build),避免邊載入邊對二級索引做 2,500 萬次隨機插入造成的頁分裂與隨機 I/O。
8. **附加對照實驗(先載後建 vs 帶索引載入,1M 尺度)**:第三張暫存表
   `bench_loaddata_idx` 與 ratings DDL 相同但「建表時就帶」二級索引
   `(movie_id, rating)`;每回合實測 (B) 無索引載入 + 載後 ALTER 建索引 的合計
   vs (C) 帶索引直接載入,讓「先載後建」的效益成為實測結論而非純理論句
   (報告註明 1M 尺度,並說明差距隨表量級放大的原理)。
9. 報告寫入採 `report_utils.upsert_section`:benchmark 只擁有「## 1.」章節,
   load_full 只擁有「## 2.」章節,任一腳本單獨重跑都不得摧毀對方章節。
10. 實驗完 DROP 三張暫存表。

### M5 全量載入(scripts/load_full.py)
1. `preprocess_movies.py` 解析年份,輸出 TSV(`movie_id \t title \t year(空字串=NULL) \t genres`):
   `YEAR_RE = re.compile(r'\((\d{4})(?:\s*[–-]\s*\d{0,4})?\)\)?\s*$')`
   (尾端 `\)?` 容忍 ml-25m 少數括號不平衡的 title,如 "...(1983))"),
   命中後再以 `1850 <= year <= 2030` 值域過濾;失敗清單寫進 LOAD_REPORT。
2. ratings 切 5 塊(前 4 塊各 5M、末塊 5,000,095 列收餘數;無 header、二進位串流)→ `data/chunks/`。
3. 逐塊 `LOAD DATA LOCAL INFILE` + 每塊一個 COMMIT,印每塊秒數與 rows/sec。
   中斷恢復:`COUNT(*)` 恰為某塊結尾的累計值 → 從下一塊續載;否則 TRUNCATE 全部重載。
4. 其餘三表各一條語句(`IGNORE 1 LINES`):
   - movies:TSV(`FIELDS TERMINATED BY '\t'`),`SET year = NULLIF(@year,'')`
   - links:`SET tmdb_id = NULLIF(@tmdb,'')`
   - tags:`SET tag = NULLIF(@tag,''), tagged_at = FROM_UNIXTIME(@ts)`
5. `post_load.sql`(各步驟計時):
   `SET SESSION innodb_ddl_threads=8, innodb_parallel_read_threads=8, innodb_ddl_buffer_size=536870912;`
   → `ALTER TABLE ratings ADD INDEX idx_movie_rating (movie_id, rating), ALGORITHM=INPLACE, LOCK=NONE;`
   → `INSERT INTO movie_genres … JSON_TABLE(CONCAT('["',REPLACE(genres,'|','","'),'"]') …)
      WHERE genres <> '(no genres listed)';`
   → `ANALYZE TABLE ratings, movies, tags, links, movie_genres;`
6. **對帳(紅線)**:每表 `SELECT COUNT(*)` vs 原始檔二進位行數(減 header),差異必須為 0;
   不符 → 逐塊重驗、`SHOW WARNINGS`、檢查行尾,**絕不調整數字交差**。
   衍生檢核:`DISTINCT rating` 恰為 0.5–5.0 十個值、`MIN/MAX(rated_at)` 落在
   1995-01~2019-11、`year IS NULL` 筆數、`tmdb_id IS NULL` 筆數、
   `movie_genres` 列數 = Σ pipe tokens − no-genre 片數。
   結果與總耗時彙總寫入 LOAD_REPORT.md。

### M6 SQL 探索(sql/ + scripts/run_sql_report.py)→ results/SQL_REPORT.md
- 慣例:一檔恰一條最終 SELECT;檔頭 `-- name:` 與 `-- interpretation:`(解讀手寫、
  跟查詢一起版本化;數字與耗時永遠來自本次真實執行)。
- 六題定案形狀:
  1. **01_rating_distribution**:`GROUP BY rating` + `SUM(COUNT(*)) OVER ()` 算占比。
  2. **02_top1pct_concentration**:CTE per_movie 計數 →
     `PERCENT_RANK() OVER (ORDER BY cnt DESC)`(ties 名次可重現,優於 NTILE)
     + `SUM(cnt) OVER ()`,取 `pr <= 0.01` 的評分量占比。
  3. **03_decade_genre_volume**:`(m.year DIV 10)*10` + JOIN movie_genres,
     `ROW_NUMBER() OVER (PARTITION BY decade ORDER BY rating_cnt DESC)` 取每年代前 5;
     報告註明一筆評分會計入該片每個 genre(聲量本意)。
  4. **04_top20_active_users**:`GROUP BY user_id ORDER BY COUNT(*) DESC LIMIT 20`(附平均分)。
  5. **05_weighted_top_movies**:IMDb WR 公式 `v/(v+m)*R + m/(v+m)*C`,`m=1000`,
     `HAVING COUNT(*) >= 1000`,C 在 CTE 算一次,LIMIT 20。
  6. **06_sparsity**:單趟 `COUNT(*)、COUNT(DISTINCT user_id)、COUNT(DISTINCT movie_id)`;
     分母採「實際被評分過的電影數」,報告點名與 62,423(目錄數)的差異。
- Runner:每檔 `perf_counter()` 包住 execute+fetchall,渲染 markdown 表(>50 列截斷加註),
  全部成功才原子性寫出報告(暫存檔 rename);報告頭含產生時間(UTC)、MySQL 版本、
  五表列數;附錄放 Sanity Check 對照表。

### M7 README 與收尾
README.md(zh-TW):專案定位、環境需求、重現步驟(M1→M6 順序)、genome 兩檔
本階段跳過的註明、兩份報告連結、port 3307/獨立 volume 的隔離說明。
最終自檢後停下等使用者驗收。

## Sanity Check 預期值(ml-25m 公開常識的近似值,只做方向驗證,嚴禁未執行就抄進報告)

| 項目 | 預期(近似) |
|---|---|
| 01 峰值 | 4.0(約 26–27%),整星遠多於半星 |
| 全域平均 C | ≈ 3.53 |
| 02 Top 1% 集中度 | ~50%±10(Top 1% ≈ 590 部) |
| 04 第一名用戶 | 評分數萬級;所有用戶 ≥ 20 筆 |
| 05 冠軍 | The Shawshank Redemption (1994),WR ≈ 4.4 |
| 06 | density ≈ 0.26%(分母用實際被評電影數)/ sparsity ≈ 99.74% |
| 耗時量級 | executemany 1M:30–90s;LOAD DATA 1M:5–15s(快 4–10 倍);全量 25M:3–8 min;ADD INDEX:1–4 min |

任一實際結果偏離一個量級 → 優先懷疑載入或 JOIN fan-out 錯誤,回頭查因。

> **實測後註記(2026-07-18)**:四項耗時實測全數快於上表預期下限
>(executemany 1M ≈ 7s、LOAD DATA 1M ≈ 1.6s、全量 25M ratings ≈ 40s、ADD INDEX ≈ 14s)。
> 已依規則查因:對帳差異全為 0 排除漏載;偏快可由 NVMe SSD、4G buffer pool、
> `--skip-log-bin`、`flush_log_at_trx_commit=2` 與 i7-13700 合理解釋——
> 上表預期是以較保守的機械碟/預設參數情境估的,方向(倍率 4–10x)命中。

## 紅線(逐字遵守)

1. 兩種載入法與正式載入的**耗時必須真實實測**,嚴禁估計值充當實測。
2. 對帳表差異必須為 0;對不上就查因,不准硬過、不准調數字。
3. 上層含 API 金鑰的 `.env` 絕不讀寫;`.gitignore` 先於一切建立。
4. 做完停下等使用者驗收,不自行 git init / push。
