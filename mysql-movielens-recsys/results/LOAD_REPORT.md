# LOAD_REPORT — ml-25m 大量載入實測

## 1. 招牌實驗:executemany 批次 INSERT vs LOAD DATA LOCAL INFILE(1M 列)

執行時間:2026-07-18 00:51:04 UTC

### 環境(除主機規格外皆為執行期實查;主機規格為執行期 OS 偵測)

| 項目 | 值 |
|---|---|
| MySQL | 8.4.10(docker compose 服務 movielens-mysql,連線 127.0.0.1:3307) |
| innodb_buffer_pool_size | 4,831,838,208 |
| innodb_redo_log_capacity | 2,147,483,648 |
| innodb_flush_log_at_trx_commit | 2 |
| local_infile(server) | 1 |
| 主機 | Windows 11,Intel64 Family 6 Model 183 Stepping 1, GenuineIntel(邏輯核心 24),RAM 31.7 GB |
| 樣本 | ratings.csv 前 1,000,000 列(含 header,25,622,956 bytes) |
| 批次設定 | executemany batch=5,000、每批 commit;LOAD DATA 單一語句 |

### 實測結果(3 回合交錯;秒)

| 回合 | (a) executemany | (b) LOAD DATA LOCAL INFILE |
|---|---:|---:|
| 1 | 6.73 | 1.35 |
| 2 | 6.76 | 1.35 |
| 3 | 6.96 | 1.37 |
| **中位數** | **6.76** | **1.35** |
| rows/sec(中位數) | 147,951 | 738,414 |

**倍率:LOAD DATA 比 executemany 快 5.0 倍**(中位數 6.76s / 1.35s)。

每回合後等值驗證通過:三張暫存表 `COUNT(*)、SUM(rating)、SUM(user_id)、SUM(movie_id)、MIN/MAX(rated_at)` 完全一致(rows=1,000,000)。

### 附加對照實驗:先載後建索引 vs 帶索引直接載入(1M 尺度,實測)

| 回合 | (b) 無索引載入 | (b') 載後 ALTER 建索引 | (b)+(b') 合計 | (c) 帶索引直接載入 |
|---|---:|---:|---:|---:|
| 1 | 1.35 | 0.84 | 2.20 | 2.49 |
| 2 | 1.35 | 0.84 | 2.19 | 2.49 |
| 3 | 1.37 | 0.92 | 2.29 | 2.59 |
| **中位數** | **1.35** | **0.84** | **2.20** | **2.49** |

實測結論(1M 尺度):「先載後建」合計 2.20s,「帶索引直接載入」2.49s,先載後建快 +13%。

### 為什麼大量載入要「先載後建索引」?

> 先載入後建索引,可讓 InnoDB 對已存在的資料做一次排序後順序建構 B-tree(sorted index build),避免邊載入邊對二級索引做逐列隨機插入造成的頁分裂與隨機 I/O。

上方對照實驗已在 1M 尺度實測此效益(2.20s vs 2.49s);表越大差距越大——隨機插入的頁分裂與 change buffer 壓力隨 B-tree 深度與資料量放大,而 sorted index build 始終是一次線性排序(25M 尺度的差距未另行實測,屬原理推論)。

## 2. 正式全量載入(25M → MySQL)

執行時間:2026-07-18 00:52:06 UTC;方法:LOAD DATA LOCAL INFILE(招牌實驗勝出方法)

### ratings:5 塊(前 4 塊各 5,000,000 列、末塊 5,000,095 列;無 header,每塊一個交易)

| chunk | 秒數 | 本塊列數 | rows/sec | 累計列數 |
|---|---:|---:|---:|---:|
| ratings_chunk_00.csv | 6.89 | 5,000,000 | 725,350 | 5,000,000 |
| ratings_chunk_01.csv | 7.46 | 5,000,000 | 670,399 | 10,000,000 |
| ratings_chunk_02.csv | 7.81 | 5,000,000 | 639,967 | 15,000,000 |
| ratings_chunk_03.csv | 7.58 | 5,000,000 | 659,789 | 20,000,000 |
| ratings_chunk_04.csv | 7.46 | 5,000,095 | 670,195 | 25,000,095 |

ratings 載入小計:**37.20s**(平均 671,988 rows/s)

### movies / tags / links

| 表 | 秒數 | 列數 |
|---|---:|---:|
| movies | 0.42 | 62,423 |
| tags | 2.20 | 1,093,360 |
| links | 0.34 | 62,423 |

### 載入後步驟(先載後建索引)

| 步驟 | 秒數 |
|---|---:|
| `SET SESSION innodb_ddl_threads = …` | 0.00 |
| `SET SESSION innodb_parallel_read_threads = …` | 0.00 |
| `SET SESSION innodb_ddl_buffer_size = …` | 0.00 |
| `ALTER TABLE ratings ADD …` | 13.05 |
| `INSERT INTO movie_genres (movie_id, …` | 0.39 |
| `ANALYZE TABLE ratings, movies, …` | 0.02 |

### 對帳核對表(紅線:差異必須為 0)

| 表 | CSV 資料列數 | 載入列數 | 差異 |
|---|---:|---:|---:|
| ratings | 25,000,095 | 25,000,095 | 0 ✅ |
| movies | 62,423 | 62,423 | 0 ✅ |
| tags | 1,093,360 | 1,093,360 | 0 ✅ |
| links | 62,423 | 62,423 | 0 ✅ |
| movie_genres(衍生) | 107,245 | 107,245 | 0 ✅ |

### 衍生檢核

- ✅ `DISTINCT rating` = 0.5,1.0,1.5,2.0,2.5,3.0,3.5,4.0,4.5,5.0(應恰為 0.5–5.0 十個值)
- ✅ `rated_at` 範圍:1995-01-09 11:46:49 ~ 2019-11-21 09:15:03(UTC,應落在 1995-01 ~ 2019-11)
- ✅ `movies.year IS NULL` = 410(前處理失敗清單 410 筆,見 data/prepared/movies_year_unparsed.txt)
- ✅ `links.tmdb_id IS NULL` = 107(原始檔空 tmdbId 107 筆,必須相等)
- ℹ️ `tags.tag IS NULL` = 0(CSV 空字串轉 NULL)

**本階段總耗時(前處理+切塊+載入+索引+ANALYZE+對帳):62.4s** (本回合自乾淨資料庫完整執行,無任何跳過項目)
