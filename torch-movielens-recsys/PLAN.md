# torch-movielens-recsys 第二階段:從 MySQL 到 GPU 深度學習推薦模型

> 本檔是實作藍圖:實作全程照此執行,過程中的調整需先回寫本檔再動工。
> 系列前作:`../mysql-movielens-recsys/`(ml-25m 已入庫、對帳全綠)。

## Context(背景與目標)

把第一階段灌進 MySQL 的 25,000,095 筆評分接上 PyTorch,在 RTX 4090 上完成
兩條推薦模型軌道,延續系列招牌「**真實實測數據**」:

- **招牌實驗:GPU vs CPU 訓練速度對比**(同程式碼、同資料、同模型,唯一變因是裝置/精度)
- **Track A 評分預測(RMSE)**:Global mean → 閉式 Bias → BiasedMF
- **Track B 隱式 Top-K 排序**:Popularity → GMF → NeuMF,**全品項無抽樣排序評估**
- SASRec 序列模型 = 選配 backlog,不阻塞驗收

**⚠️ 最高優先安全規則(沿用第一階段)**:上兩層資料夾存在含真實 API 金鑰的
`.env`,任何腳本不得讀寫;本專案 `.env` 為專案根全新檔案,`load_dotenv` 一律
絕對路徑,不向上搜尋。

## 環境現況(2026-07-18 驗證)

| 項目 | 狀態 |
|---|---|
| GPU | **RTX 4090,24,564 MiB VRAM**,driver 591.86,CUDA toolkit 12.0(PyTorch 自帶 runtime,不依賴 nvcc) |
| CPU / RAM | i7-13700(16C/24T),31.7 GB |
| 資料來源 | MySQL 8.4 @ 127.0.0.1:3307,db `movielens`(容器 movielens-mysql;**只有匯出步驟需要它在線**) |
| Python | uv 管理、pin 3.12;torch 走 cu128 index |
| 資料規模 | ratings 25,000,095;users 162,541;被評電影 59,047;稀疏度 99.74% |

## 專案結構

```
torch-movielens-recsys/            ← 與 mysql-movielens-recsys 同層
├── PLAN.md                        ← 本檔
├── README.md                      ← M7 收尾寫
├── pyproject.toml                 ← uv;torch>=2.7 走 cu128 explicit index
├── .env / .env.example            ← 六個 MySQL key,自己的副本(.env gitignore)
├── .gitignore                     ← .env / .venv/ / data/ / __pycache__/
├── scripts/
│   ├── db.py                      ← 移植第一階段(絕對路徑 load_dotenv)
│   ├── report_utils.py            ← 移植第一階段(章節 upsert,重跑不互毀)
│   ├── export_data.py             ← M1:MySQL → parquet + 對帳 + manifest
│   ├── make_splits.py             ← M2:兩軌切分 + 對帳
│   ├── benchmark_gpu.py           ← M3:招牌實驗 → TRAIN_REPORT §1
│   ├── models.py                  ← BiasedMF / GMF / NeuMF / 閉式 bias
│   ├── data.py                    ← parquet→GPU 常駐張量、批次器、CSR、負採樣
│   ├── eval_ranking.py            ← chunked 全品項排序 + 遮罩 + HR/NDCG/MRR
│   ├── train_rating.py            ← M4:Track A 入口
│   ├── train_ranking.py           ← M6:Track B 入口
│   └── report_train.py            ← runs/*.json → TRAIN_REPORT §2/§3 + 曲線 PNG
├── data/                          ← 全 gitignore(ratings/mapping/splits parquet + manifest)
├── results/
│   ├── DATA_REPORT.md             ← 匯出與切分對帳報告
│   ├── TRAIN_REPORT.md            ← §1 招牌實驗、§2 Track A、§3 Track B
│   ├── runs/*.json                ← 每 run 機器可讀紀錄(hparams/曲線/耗時/環境)
│   └── figs/*.png                 ← 兩張訓練曲線圖(A/B 各一)
```

依賴(不多不少):`torch`(cu128)、`polars`、`numpy`、`matplotlib`、
`pymysql`、`cryptography`、`python-dotenv`。

```toml
[[tool.uv.index]]
name = "pytorch-cu128"
url = "https://download.pytorch.org/whl/cu128"
explicit = true

[tool.uv.sources]
torch = [{ index = "pytorch-cu128" }]
```

## 關鍵決策總表(每項一個定案)

### 資料層

| 決策點 | 定案 | 一行理由 |
|---|---|---|
| IO 函式庫 | polars(不裝 pandas/pyarrow) | Rust parquet 讀寫 + window 運算一包搞定,依賴最薄 |
| MySQL 讀取 | PyMySQL SSCursor 串流 + fetchmany(500k);對帳基準數用另一條連線在匯出前先抓 | 25M 列不塞爆客戶端記憶體;SSCursor 期間同連線不能發第二條查詢 |
| ratings.parquet | `user_idx Int32, movie_idx Int32, rating Float32, rated_at Int64(epoch)`,zstd | idx 是訓練唯一 key;epoch 秒無時區歧義 |
| 因子化 | idx = 原始 id 排序後名次(user 0..162,540;被評電影 0..59,046);mapping 存 parquet | 確定性映射重跑必同;只收被評過的片,embedding 不養殭屍列 |
| 對帳(紅線) | MySQL `COUNT(*), SUM(rating*2), SUM(user_id), SUM(movie_id)` vs **重讀落盤 parquet** 計算,四項全整數完全相等 | rating×2 化整數避開浮點誤差;驗「落盤的東西」不驗記憶體 |
| 冪等 | export_manifest.json 記基準數;重跑核列數相符即跳過,--force 重匯 | 綁實際列數,半殘檔騙不過 |

### 切分

| 決策點 | 定案 | 一行理由 |
|---|---|---|
| Track A | per-user 隨機 80/10/10,seed=42,polars rank().over() 向量化 | 每用戶 train 保有歷史(≥16 筆);符合「已知用戶打分」評估語意 |
| Track B | leave-last-one-out:每用戶依 `(rated_at, movie_id)` 排序,最後=test、倒數第二=val | ml-25m 大量同秒評分,movie_id 第二鍵讓切分完全確定 |
| 隱式正例 | 全部互動(不設 rating≥4 門檻) | 依 NCF 原論文協定;門檻會砍掉部分用戶的 test 正例 |
| 對帳 | rmse 三份合計=25,000,095;loo_val=loo_test=162,541、loo_train=24,675,013;checksum 合計=manifest | 紅線同第一階段:差異必須為 0 |

### 招牌實驗(GPU vs CPU)

| 決策點 | 定案 | 一行理由 |
|---|---|---|
| 模型 | BiasedMF d=64(參數 ~14.4M),Adam lr=3e-3,dense embedding | 夠重讓 GPU 展現差距,CPU epoch 仍可行;dense 讓兩裝置程式路徑逐字相同 |
| 公平性 | 同一 `train_one_epoch(model, data, device, use_amp)`;初始權重 seed=42 產一次複製到各 variant;資料兩邊都全量常駐(GPU→VRAM ~400MB,CPU→RAM)手動切片,零 DataLoader | 唯一變因=裝置/精度;Windows spawn 與 collate 開銷整類繞過 |
| CPU 執行緒 | `torch.set_num_threads(16)`(實體核心)、interop=1,寫進環境表 | 頻寬受限工作,HT 24 緒只添爭用 |
| 變因矩陣(審查後回寫:加 CPU 大 batch 對照) | 6 列:①CPU fp32 b=8192(基準)②CPU fp32 b=65536(隔離 batch 效應)③GPU fp32 b=8192(公平對照)④GPU bf16 b=8192 ⑤GPU fp32 b=65536 ⑥GPU bf16 b=65536(tuned) | ③對①唯一差異=裝置;②讓總倍率可拆解為「batch 效應 × 裝置效應」——大 batch 使 dense Adam 全表掃描次數縮減 8×,對 CPU 也有利,缺此對照會把 batch 效應誤歸因給硬體(2026-07-18 審查發現後回寫) |
| AMP | bf16(免 GradScaler) | Ada 上與 fp32 同動態範圍,不分岔程式路徑 |
| 計時 | 1 warmup + 3 measured epochs 報中位數,原始值全列;GPU 前後 synchronize | 沿用第一階段 3 回合誠實慣例 |
| 對等檢查 | ①vs② 皆 fp32 同 batch:assert |ΔRMSE|<0.01(CUDA atomicAdd 非確定性,bit-level 不可比) | 證明「快」沒偷走「對」 |
| 確定性旗標 | 不開 use_deterministic_algorithms(會禁 atomicAdd 扭曲效能) | RMSE 對等已由 epsilon 把關 |
| 註:benchmark batch 8192 ≠ 正式訓練 batch 131,072 | 前者遷就 CPU 快取求公平,後者吃滿 GPU | 兩個實驗目的不同,報告明寫 |

### Track A(評分預測)

| 決策點 | 定案 | 一行理由 |
|---|---|---|
| Baseline | Global mean;閉式阻尼 bias(λ_i=25 → λ_u=10,恰兩趟) | Netflix Prize 經典;免調參、GPU scatter_add 秒級、公式即程式 |
| BiasedMF | r̂=μ+b_u+b_i+p_u·q_i;μ 固定;d=64;init N(0,(0.1/√d)²);Adam lr=3e-3 | 154 筆/人支撐 64 因子;μ 固定讓 bias 語意乾淨 |
| 正則化 | 顯式 in-batch L2 進 loss,λ=1e-2(非 optimizer weight_decay) | AdamW 會衰減未出現在 batch 的向量;顯式 L2 即 Koren 原始目標函數 |
| 訓練 | batch 2^17、上限 20 epochs、val RMSE early stop patience=3、回存最佳權重、預測 clamp [0.5,5.0] | 153 step/epoch GPU 利用率高;clamp 免費且語意正確 |

### Track B(隱式 Top-K)

| 決策點 | 定案 | 一行理由 |
|---|---|---|
| 模型 | Pop(train 計數,同分以 movie_idx 決勝)/ GMF d=32 / NeuMF(GMF 分支 d=32 + MLP 分支 d=64→[128,64,32],joint from scratch) | 依 NCF 原論文;joint 砍掉預訓練流程複雜度,報告註明原文有預訓練 |
| Loss | BCEWithLogits + 取樣負例 K=4,兩模型統一;每 epoch 重採 | 與原文一致、GMF/NeuMF 完全可比 |
| 負採樣 | 精確 rejection,GPU 向量化:排序鍵 `u*59047+i` + searchsorted 查碰撞(~0.26%)重抽至淨 | 零偽負例,成本趨近免費;免建 162k 個 Python set |
| 訓練 | Adam lr=1e-3、batch 2^17、上限 15 epochs、val HR@10 early stop patience=2 | NCF 家族 5–10 epoch 到峰 |
| 訓練期驗證 | 固定 seed 抽 10,000 users 全品項排序 | 控成本且 epoch 間可比 |

### 評估(全品項排序)

| 決策點 | 定案 | 一行理由 |
|---|---|---|
| 制度 | 全 59,047 品項無抽樣排序;**絕不用 sampled negatives 評估** | 抽樣指標有系統性偏差(Krichene & Rendle 2020) |
| 名次 | `rank = 1 + (scores > s_target).sum(dim=1)`(遮罩後);tie 數記錄,>0.1% 調查 | 一次比較掃描,比全列 sort 便宜 |
| 遮罩 | train(評 val)/ train+val(評 test)互動 CSR 常駐 GPU,index_put -inf | O(nnz) 遮罩,免 162k×59k 布林矩陣 |
| 指標 | HR@10、NDCG@10(=1/log2(rank+1))、MRR@10;註記 Recall@10≡HR@10 不重複列 | 單一 held-out item 的標準定義 |
| 最終測試 | 全部 162,541 users;chunk:dot 家族 2048 users、NeuMF 256 users + bf16 隱藏層 | NeuMF 全量估 1–4 分鐘,可行不打折 |
| NeuMF 打分展開(實作中修正) | score_fn 內部再按 **item 分塊 8192**,且每 epoch 訓練後 `empty_cache()` 再評估 | 一次展開 256×59,047 的 embedding concat(fp32)~7.7GB,疊上訓練殘留碎片會 OOM;item 分塊把峰值壓到 ~1GB(2026-07-18 實測 OOM 後回寫) |

### 紀律

| 決策點 | 定案 |
|---|---|
| 超參數 | 每模型一組固定預設(本表數值);不做 grid search,明列 future work |
| Seed | headline 用 seed=42 單次;CUDA 非確定性(第 3 位小數抖動)報告註記 |
| Run 紀錄 | `results/runs/{track}_{model}_seed42.json`:hparams、per-epoch 曲線與秒數、final test、環境、UTC 時間戳 |
| 報告 | TRAIN_REPORT §1 由 benchmark_gpu.py 直寫(並落 benchmark runs json 供溯源),§2/§3 由 report_train.py 從 runs/*.json 產生;環境資訊 runtime 偵測零硬編碼;章節 upsert 不互毀 |

## 里程碑(依序)

- **M0 骨架**:目錄、.gitignore(最先)、.env(+example)、pyproject(cu128)、
  `uv sync` 後驗證 `torch.cuda.is_available()` 與 GPU 名稱。
- **M1 匯出**:export_data.py(需 MySQL 在線)→ ratings/mapping/movies parquet
  + 四項整數 checksum 對帳 + manifest → DATA_REPORT §1。
- **M2 切分**:make_splits.py → 六個 split parquet + 列數/checksum 對帳
  + 冷門電影計數 → DATA_REPORT §2。
- **M3 招牌實驗**:benchmark_gpu.py 6-variant(先跑 1 個 CPU 探測 epoch 估時;
  若 >15 分/epoch → 全部 variants 一致降為 1+2 epochs,嚴禁抽樣資料或只給 CPU 降 dim);
  報告含「裝置效應 vs batch 效應」拆解與 CPU 漂移揭露;附 runs json
  → TRAIN_REPORT §1。
- **M4 Track A**:閉式 baselines + BiasedMF 訓練 → runs json;
  Sanity 帶寬(global mean ~1.04–1.07、bias ~0.86–0.88、MF ~0.78–0.82,僅方向驗證)。
- **M5 排序評估管線**:eval_ranking.py 先用 Popularity 打通(零訓練成本除錯)。
- **M6 Track B**:GMF → NeuMF 訓練 + 全量最終測試 → runs json。
- **M7 收尾**:report_train.py 產 TRAIN_REPORT §2/§3 + 兩張曲線 PNG、README、
  多代理對抗式審查、停下等驗收。
- **Backlog(選配,不阻塞驗收)**:SASRec(max_len 200、2 blocks、同一 LOO
  全品項評估管線直接重用)——補上時序訊號敘事。

## Sanity Check 預期(近似地標,僅方向驗證,嚴禁未執行就抄進報告)

| 項目 | 地標 |
|---|---|
| Track A | global mean 1.00–1.10;bias 0.84–0.90;BiasedMF d=64 0.76–0.84 |
| Track B(全品項!) | Pop HR@10 0.005–0.08;GMF 0.03–0.15;NeuMF 0.03–0.18(對 GMF 相對 +0–25%) |
| ⚠️ 警語 | 文獻 NCF HR@10≈0.6–0.7 是「100 抽樣負例」制度,與全品項排序**完全不可比**,低一個量級是正確現象 |
| 嚴格序 | NeuMF ≥ GMF > Pop 被打破 → 先查負採樣與遮罩 |
| 招牌實驗 | CPU epoch ~2–6 min;GPU 同 batch ~3–10s;tuned ~1–3s;公平對照倍率 ~15–40×(估計) |
| 全程 GPU 時數 | << 1 小時;VRAM 峰值訓練 <3GB、NeuMF 評估 ~1–2GB(item 分塊後;實測峰值 1.49GB) |

> 帶寬回寫註記(2026-07-18):原稿較窄的帶(如 BiasedMF ~0.78–0.82、NeuMF 相對 +0–15%)
> 在實作時放寬為上表——文獻地標因切分協定/正則化差異本就有寬區間,實測
> BiasedMF 0.7668、NeuMF/GMF +18.8% 均屬合理而超出原稿;依「調整需回寫」規則
> 同步本表,report_train.py 的程式化檢查帶與本表一致(單一事實來源)。

## 紅線(逐字遵守,沿用第一階段)

1. 所有效能與指標數字**必須真實實測**;跳過/沿用的項目在報告明確標註,嚴禁偽裝成量測值。
2. 匯出與切分對帳差異必須為 0;對不上就查因,不准硬過。
3. 上兩層含 API 金鑰的 `.env` 絕不讀寫;`.gitignore` 先於一切建立。
4. 招牌實驗兩裝置同資料同模型同程式碼;任何只利於單邊的調整(抽樣、降維)都是違規。
5. 做完停下等使用者驗收,不自行 git init / push。

## 驗證方式

- M0:`uv run python -c "import torch; print(torch.cuda.get_device_name(0))"` 印出 RTX 4090。
- M1/M2:DATA_REPORT 對帳表全 0 差異;manifest 與 parquet 列數相符。
- M3:6 列變因矩陣原始 epoch 秒全列;①③(fp32 同 batch)RMSE 對等檢查通過;
  倍率拆解(batch 效應 × 裝置效應)與 CPU 漂移句出現在報告。
- M4/M6:runs json 齊全;Sanity 帶寬逐項對照;早停 epoch 與曲線一致。
- M7:TRAIN_REPORT 三章齊全、數字與 runs json 一致;README 重現步驟可走;
  上層 `.env` byte 不變。
