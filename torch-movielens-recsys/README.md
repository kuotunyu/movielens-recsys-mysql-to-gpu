# torch-movielens-recsys — 第二階段:GPU 深度學習推薦模型

接續第一階段([mysql-movielens-recsys](../mysql-movielens-recsys/))灌好的
MovieLens ml-25m(25,000,095 筆評分),用 PyTorch 在 RTX 4090 上完成兩條
推薦模型軌道,延續系列招牌「**真實實測數據**」:

- **招牌實驗:GPU vs CPU 訓練速度**(同程式碼、同資料、同模型,唯一變因=裝置)
  → 公平對照(同 batch)**22.1×**;總倍率 **171.9×**,並誠實拆解為
  **batch 效應 6.5×(CPU 也受益)× 裝置效應 26.3×**
  → [results/TRAIN_REPORT.md](results/TRAIN_REPORT.md) §1
- **Track A 評分預測(RMSE)**:Global mean 1.060 → 閉式阻尼 Bias 0.860 →
  **BiasedMF 0.7651**(test RMSE,GPU 上每 epoch 1 秒、總訓練 9.4s)
- **Track B 隱式 Top-K 排序**:Popularity 0.0446 → GMF 0.0620 →
  **NeuMF 0.0736**(test HR@10,**對 Popularity 1.65×**),
  **全 59,047 品項無抽樣排序評估**(拒絕有系統性偏差的 sampled metrics)
- 資料對帳紅線:MySQL ↔ parquet 四項整數 checksum 完全相等
  → [results/DATA_REPORT.md](results/DATA_REPORT.md)

實作藍圖見 [PLAN.md](PLAN.md);SASRec 序列模型列為選配 backlog。

## 環境需求

- NVIDIA GPU(本專案實測 RTX 4090 24GB;driver ≥ 525)
- [uv](https://docs.astral.sh/uv/);torch 走 cu128 wheel index(pyproject 已設定)
- 第一階段的 MySQL 在線(**只有匯出步驟需要**,port 3307)
- RAM ≥ 16GB、磁碟 ~3GB(parquet + 切分 + 模型權重)

## 重現步驟

```bash
# 0) 憑證:複製 .env.example 為 .env(與第一階段 MySQL 同一組)
cp .env.example .env

# 1) 環境(自動抓 cu128 torch)
uv sync
uv run python -c "import torch; print(torch.cuda.get_device_name(0))"

# 2) 匯出:MySQL → parquet + 四項整數對帳(需 MySQL 在線;~4 分鐘)
uv run python scripts/export_data.py

# 3) 切分:RMSE per-user 80/10/10 + LOO(秒級,離線)
uv run python scripts/make_splits.py

# 4) 招牌實驗:GPU vs CPU 6 變因矩陣(CPU 部分最耗時,~20 分鐘)
uv run python scripts/benchmark_gpu.py

# 5) Track A:global mean / 閉式 bias / BiasedMF(RTX 4090 實測 ~15 秒)
uv run python scripts/train_rating.py

# 6) Track B:Popularity / GMF / NeuMF + 全量最終測試(RTX 4090 實測 ~5 分鐘)
uv run python scripts/train_ranking.py --model all

# 7) 報告:runs/*.json → TRAIN_REPORT §2/§3 + 曲線圖
uv run python scripts/report_train.py
```

## 專案結構

```
PLAN.md                    實作藍圖(決策總表:每個值都有理由)
pyproject.toml             uv + torch cu128 explicit index
scripts/
  db.py                    MySQL 連線(絕對路徑 .env、UTC session)
  report_utils.py          報告章節 upsert(重跑不互毀)
  export_data.py           SSCursor 串流 25M 列 → parquet;四項整數 checksum 對帳
  make_splits.py           兩軌切分 + 對帳(80/10/10、leave-last-one-out)
  benchmark_gpu.py         招牌實驗:6 變因、1+3 epochs 中位數、RMSE 對等檢查、倍率拆解
  models.py                BiasedMF / GMF / NeuMF / 閉式阻尼 bias
  data.py                  GPU 常駐張量、CSR、精確 rejection 負採樣
  eval_ranking.py          全品項排序評估(CSR 遮罩、精確名次、HR/NDCG/MRR@10)
  train_rating.py          Track A 訓練入口
  train_ranking.py         Track B 訓練入口(pop/gmf/neumf)
  report_train.py          runs json → 報告 + 曲線 PNG
data/                      parquet/切分/模型權重(gitignore,可由腳本重現)
results/                   DATA_REPORT、TRAIN_REPORT、runs/*.json、figs/*.png
```

## 這個專案的四個講究

1. **公平的 GPU vs CPU 對照 + 倍率拆解**:同一個 `train_one_epoch()`、同初始權重、
   兩邊資料都全量常駐(零 DataLoader、迴圈內零 H2D 拷貝),唯一變因是裝置;
   fp32 同 batch 的 val RMSE 差必須 < 0.01(「快」不能偷走「對」)。
   六變因矩陣特別含 **CPU 大 batch 對照組**——大 batch 讓 CPU 自己也快 6.5×,
   所以總倍率 171.9× 不能全記在硬體頭上(純裝置效應 ~26–27×)。
   另一個誠實發現:小 batch 下 GPU 是 kernel-launch bound,bf16 AMP 幾乎不加速
   ——大 batch 才是 4090 吞吐的鑰匙(0.84s/epoch,~2,400 萬 samples/s)。
2. **全品項排序評估**:對每個用戶給全部 59,047 部電影打分後取精確名次,
   不用「抽 100 個負例」——sampled metrics 有系統性偏差
   (Krichene & Rendle, KDD 2020),且與文獻抽樣數字不可比(報告有警語)。
3. **精確 rejection 負採樣**:GPU `searchsorted` 查碰撞(碰撞率 ~0.26%),
   重抽至零偽負例,成本趨近免費。
4. **對帳紅線**:匯出用 `SUM(rating*2)` 等四項**整數** checksum 重讀落盤檔比對
   (浮點求和誤差無從混入);切分三份合計必須等於全量。

## 資料授權

MovieLens ml-25m 由 GroupLens Research 提供,僅供研究/教學用途,
原始資料不隨本 repo 散布(`data/` 已 gitignore),使用請引用:
F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets:
History and Context. ACM TiiS 5, 4, Article 19.
