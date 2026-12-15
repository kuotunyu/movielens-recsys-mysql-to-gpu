# movielens-recsys-mysql-to-gpu

**從 MySQL 到 GPU 深度學習的 MovieLens 推薦系統**——用 ml-25m(25,000,095 筆評分)
走完一條完整的資料工程 × 深度學習管線:大量載入 MySQL、SQL 分析、GPU 訓練推薦模型、
再回到資料庫做即時推薦。全系列的招牌是「**真實實測數據**」:每個效能數字都出自
真實執行、附原始值與對帳,審查後的誠實揭露(倍率拆解、tie 處理、與文獻不可比警語)
都寫進報告。

## 架構

```mermaid
flowchart LR
    A["ml-25m CSV<br/>(25M ratings, CRLF!)"] -->|"LOAD DATA LOCAL INFILE<br/>先載後建索引"| B[("MySQL 8.4<br/>Docker :3307")]
    B -->|"六題 SQL 探索<br/>window functions"| B
    B -->|"SSCursor 串流匯出<br/>+ 整數 checksum 對帳"| C["parquet<br/>兩軌切分"]
    C -->|"GPU 常駐張量<br/>零 DataLoader"| D["PyTorch @ RTX 4090<br/>BiasedMF / GMF / NeuMF"]
    D -->|"訓練好的模型"| E["recsys/recommend.py"]
    B -->|"SQL:歷史 + 看過清單<br/>(PK 索引)"| E
    E -->|"Top-10(排除已看)<br/>JOIN movies 顯示片名"| F["兩欄對照輸出<br/>~0.5 秒全迴路"]
```

## 兩個招牌數字(+一個誠實拆解)

| 實驗 | 結果 |
|---|---|
| **載入法對決**:`LOAD DATA LOCAL INFILE` vs pymysql executemany(1M 列,3 回合中位數) | **快 5.0×**(1.35s vs 6.76s) |
| **模型對決**:NeuMF vs Popularity(全 59,047 品項無抽樣排序,HR@10) | **提升 1.65×**(0.0736 vs 0.0446) |
| GPU vs CPU 訓練(同程式碼同資料,BiasedMF 20M 列) | 公平對照 **22.1×**;總倍率 171.9× 誠實拆解 = batch 效應 6.5×(CPU 也受益)× 裝置效應 26.3× |

## 模型與資料版本

新匯出會核對使用者與電影 ID 映射、評分檔 SHA-256。切分後另外記錄三個排序資料檔的指紋，訓練前重新核對。GMF 和 NeuMF 將兩張映射的指紋存進權重，推薦前核對模型類型、尺寸與 ID 對應。請依序執行匯出、切分與訓練，避免在同一資料夾同時改寫檔案。舊匯出及切分缺少必要紀錄，重新訓練前需從匯出開始。

歷史權重沒有映射指紋，預設停止推薦。若自行確認舊模型和資料來源並接受無法驗證的限制，可從專案根目錄執行 `uv --directory torch-movielens-recsys run python ../recsys/recommend.py --user-id 123 --allow-legacy`。此選項只接受缺少指紋的舊模型，已知衝突仍會拒絕。歷史結果與分數不變。

## 質性示例:`make recommend USER_ID=123`

```
=== user 123(共評過 128 部)— 模型 NEUMF(cuda)===

【他最近看過(近 20 筆,新→舊)】
  2.0★  Ghost (1990)  〔Comedy|Drama|Fantasy|Romance|Thriller〕  2001-01-31
  3.0★  Bhaji on the Beach (1993)  〔Comedy|Drama〕  2001-01-31
  3.0★  Mask, The (1994)  〔Action|Comedy|Crime|Fantasy〕  2001-01-31
  4.0★  Men in Black (a.k.a. MIB) (1997)  〔Action|Comedy|Sci-Fi〕  2001-01-31
  …

【我們推薦 Top-10(已排除他看過的 128 部)】
   1. Star Wars: Episode IV - A New Hope (1977)  〔Action|Adventure|Sci-Fi〕
   2. Star Wars: Episode VI - Return of the Jedi (1983)  〔Action|Adventure|Sci-Fi〕
   3. Star Wars: Episode V - The Empire Strikes Back (1980)  〔Action|Adventure|Sci-Fi〕
   4. Twelve Monkeys (a.k.a. 12 Monkeys) (1995)  〔Mystery|Sci-Fi|Thriller〕
   …

[耗時] 映射 13ms|SQL 歷史+看過 35ms|模型載入 281ms|全品項推論+TopK 155ms|SQL JOIN 3ms|合計 487ms
```

語意註記:GMF/NeuMF 是 ID-based 模型——「最近看過」用於展示與排除,推薦來自訓練時
學到的 user embedding;把觀影序列當模型輸入的 SASRec 列為系列選配。

## 重現(Windows/macOS/Linux;需 Docker、uv、GNU make、NVIDIA GPU)

```bash
# 憑證:兩個子專案各自 cp .env.example .env 並填入同一組 MySQL 密碼
uv --directory mysql-movielens-recsys run python scripts/check_mysql_port.py  # First/stopped DB only
# Continue only on success; skip the check if this project's DB already runs.
make db-up      # MySQL 8.4(port 3307、獨立 volume,與其他專案隔離)
make fetch      # 下載 ml-25m(~262MB)並解壓
make load       # schema + 載入法招牌實驗 + 25M 全量載入 + 對帳(差異必須為 0)
make sql        # 六題 SQL 探索報告
make export     # MySQL → parquet + 兩軌切分(整數 checksum 對帳)
make train      # GPU vs CPU 招牌實驗 + Track A/B 模型訓練
make eval       # 產出訓練報告與曲線圖
make recommend USER_ID=123   # DB → 模型 → DB 全迴路
```

Windows 沒有 make 的話:`winget install ezwinports.make`。

## MySQL 啟動前檢查與替代埠

本案與 Enterprise Query Agent 都預設使用主機 **3307**；獨立 volume 不會避免埠衝突。第一次啟動或本案 MySQL 已停止時，在系列根目錄先執行：

```bash
uv --directory mysql-movielens-recsys run python scripts/check_mysql_port.py
```

檢查成功後再 `make db-up`。工具只讀本地 env 並測試 socket，不連資料庫、不改設定、不停止服務。若本案 MySQL 已經在運作，跳過此檢查，`make db-up` 仍可重複執行。檢查是當下快照，Compose 仍是最終檢查。

若 3307 已被其他專案使用，選擇另一個空閒埠（例如 **3317**），並把以下兩份本機檔案的 `MYSQL_PORT` 一起改為該值：

- `mysql-movielens-recsys/.env`：Compose 與第一階段 SQL client。
- `torch-movielens-recsys/.env`：匯出與 `make recommend` 的 client。

保留密碼、主機與其他內容。工具核對第一份檔案及已存在的第二份檔案；只做第一階段時可尚未建立第二份，日後建立必須使用相同埠。Shell 的 `MYSQL_PORT` 優先於 env 檔，檢查與啟動必須在相同 shell 設定下執行；建議清除過期覆寫。埠值使用 literal 整數，不內插其他變數。容器內仍使用 3306，Compose project 與 volume 名稱不變；不要為解決埠衝突刪除 volume 或停止其他專案。

## 系列結構與報告

| 目錄 | 內容 | 實測報告 |
|---|---|---|
| [mysql-movielens-recsys/](mysql-movielens-recsys/) | 第一階段:Docker MySQL 8.4、大量載入的正確做法、六題 SQL | [LOAD_REPORT](mysql-movielens-recsys/results/LOAD_REPORT.md)、[SQL_REPORT](mysql-movielens-recsys/results/SQL_REPORT.md) |
| [torch-movielens-recsys/](torch-movielens-recsys/) | 第二階段:parquet 匯出、GPU vs CPU、BiasedMF/GMF/NeuMF、全品項評估 | [DATA_REPORT](torch-movielens-recsys/results/DATA_REPORT.md)、[TRAIN_REPORT](torch-movielens-recsys/results/TRAIN_REPORT.md) |
| [recsys/](recsys/) | 第三階段:資料庫 ↔ 模型全迴路推薦 | (輸出見上方質性示例) |

每個子專案都先寫實作藍圖(決策總表逐項附理由)再實作、
調整回寫,是本系列的工作紀律。

## 實測環境

Windows 11、i7-13700(16C/24T)、RAM 31.7GB、NVIDIA RTX 4090 24GB、NVMe;
MySQL 8.4(Docker)、Python 3.12(uv)、PyTorch 2.11+cu128。

## 資料授權與引用

本專案使用 [MovieLens ml-25m](https://grouplens.org/datasets/movielens/25m/)
(GroupLens Research),僅供研究/教學用途;**原始資料不隨本 repo 散布**
(`data/` 已 gitignore,由 `make fetch` 自官方下載)。使用請引用:

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets:
> History and Context. ACM Transactions on Interactive Intelligent Systems
> (TiiS) 5, 4, Article 19. https://doi.org/10.1145/2827872
