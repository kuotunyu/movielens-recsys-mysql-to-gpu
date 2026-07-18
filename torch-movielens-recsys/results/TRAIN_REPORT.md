# TRAIN_REPORT — GPU 深度學習訓練實測

## 1. 招牌實驗:GPU vs CPU 訓練速度(BiasedMF d=64,20M 列)

執行時間:2026-07-18 12:45:22 UTC;1 warmup + 3 measured epochs,報中位數;seed=42;計時含 randperm 洗牌;GPU 計時前後 synchronize。

### 環境(全部執行期偵測)

| 項目 | 值 |
|---|---|
| torch / CUDA runtime | 2.11.0+cu128 / 12.8 |
| GPU | NVIDIA GeForce RTX 4090(24.0 GB,driver 591.86) |
| CPU | Intel64 Family 6 Model 183 Stepping 1, GenuineIntel(邏輯核心 24;訓練用 16 threads,interop=1) |
| RAM / OS / Python | 31.7 GB / Windows 11 / 3.12.13 |
| 訓練資料 | rmse_train 20,062,533 列(users 162,541 × items 59,047);模型 BiasedMF d=64(純 MSE,Adam lr=0.003) |
| 資料駐留 | 兩邊皆全量常駐(GPU→VRAM / CPU→RAM)手動切片,零 DataLoader |
| GPU 峰值 VRAM | 1.49 GB |

### 實測結果(秒;原始值全列)

| # | 變因 | batch | warmup | e1 | e2 | e3 | 中位數 | samples/s | val RMSE | vs #1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | CPU fp32(基準) | 8,192 | 138.63 | 148.62 | 150.17 | 148.72 | **148.72** | 134,899 | 0.8098 | 1.0× |
| 2 | CPU fp32(CPU 大 batch 對照(隔離 batch 效應)) | 65,536 | 23.55 | 22.31 | 23.87 | 22.76 | **22.76** | 881,559 | 0.7806 | 6.5× |
| 3 | GPU fp32(公平對照(vs #1 唯一差異=裝置)) | 8,192 | 7.45 | 6.73 | 6.72 | 6.97 | **6.73** | 2,982,037 | 0.8093 | 22.1× |
| 4 | GPU bf16 AMP(同 batch 下 AMP 淨效果) | 8,192 | 7.25 | 6.79 | 6.62 | 6.85 | **6.79** | 2,955,690 | 0.8096 | 21.9× |
| 5 | GPU fp32(b65536 下的裝置對照(vs #2)) | 65,536 | 1.19 | 0.84 | 0.84 | 0.86 | **0.84** | 23,944,825 | 0.7806 | 177.5× |
| 6 | GPU bf16 AMP(GPU tuned(總倍率含 batch 效應)) | 65,536 | 1.22 | 0.90 | 0.86 | 0.87 | **0.87** | 23,189,417 | 0.7806 | 171.9× |

### 倍率拆解(裝置效應 vs batch 效應)

- **公平對照(#1 vs #3,b=8192 同精度,唯一差異=裝置):22.1×**(148.72s vs 6.73s/epoch)。
- b=65,536 下的裝置對照(#2 vs #5,同精度):27.2×(22.76s vs 0.84s)。
- CPU 自身的大 batch 增益(#1 vs #2):6.5×——optimizer step 從 2,450 次降到 307 次,dense Adam 全表掃描同比縮減,**大 batch 對 CPU 也有利**。
- **總倍率(#1 vs #6,GPU tuned):171.9×,組成 ≈ batch 效應 6.5× × 裝置效應 26.3×**——不要把總倍率全部歸因於硬體;#4–#6 收斂軌跡不同,RMSE 不與 #1 對等比較。

對等檢查:#1 vs #3 皆 fp32 同 batch,val RMSE 差 0.0005 < 0.01 ✅(CUDA scatter atomicAdd 非確定性,bit-level 不可比,epsilon 檢查即可)。

### 為什麼 GPU 在 embedding 訓練上快這麼多?

> embedding 訓練不是大矩陣乘——每步是 gather(讀 batch×64 稀疏列)→ elementwise
> → scatter-add 梯度 → Adam 全表掃描,屬**記憶體頻寬受限**工作。RTX 4090 的
> ~1 TB/s GDDR6X 對桌機雙通道 DDR 的數十 GB/s 是一個數量級的差距,加上數千
> 執行緒把 gather 延遲藏掉——倍率來源是頻寬與平行度,而非 Tensor Core。

### 誠實註記

- 磁碟載入不在計時內(雙方皆預先駐留);迴圈內無 H2D 拷貝。
- CPU 版是 PyTorch 原生實作(非手工 MKL 極限調校);倍率是「同程式碼換裝置」的倍率。
- CPU 基準三個 epoch 漂移 1%(原始值全列;疑似熱漂移/背景負載。公平對照以最快 epoch 計為 22.1×、中位數計為 22.1×——headline 對估計量選擇的敏感度如實揭露)。
- benchmark 目標函數為純 MSE(無 L2 項);Track A 正式訓練另有完整目標函數。
- 單機單日測量,variants 間 30s 冷卻,未控制室溫。

## 2. Track A:評分預測(RMSE,per-user 80/10/10)

報告產生:2026-07-18 12:45:23 UTC;數字來自 results/runs/rating_*.json(真實執行輸出);預測一律 clamp [0.5, 5.0]。

計時邊界:「耗時(含評估)」= 該模型從求解/訓練到 val+test 評估完成的 wall time;Global mean 無訓練成分(其秒數全為評估,且含首次 CUDA kernel 熱身),BiasedMF 含每 epoch 的 val 評估。

| 模型 | val RMSE | val MAE | test RMSE | test MAE | 耗時(含評估) |
|---|---:|---:|---:|---:|---:|
| Global mean(μ=3.5343) | 1.0602 | 0.8408 | 1.0603 | 0.8403 | 0.05s |
| 閉式阻尼 Bias(λi=25, λu=10) | 0.8612 | 0.6577 | 0.8597 | 0.6567 | 0.02s |
| BiasedMF d=64(best e6) | 0.7668 | 0.5769 | 0.7651 | 0.5759 | 9.4s |

BiasedMF 對 Bias baseline 的 test RMSE 改善:**0.0946**(11.0%);超參數:lr=0.003、L2 λ=0.01(顯式 in-batch)、batch 131,072、patience 3。

![Track A 曲線](figs/trackA_curves.png)

### Sanity Check(近似地標僅方向驗證;實際值全部來自本次執行)

| 項目 | 地標帶寬 | 實際(val) | 判定 |
|---|---|---|---|
| Global mean RMSE | 1.0–1.1 | 1.0602 | ✅ |
| Bias RMSE | 0.84–0.9 | 0.8612 | ✅ |
| BiasedMF RMSE | 0.76–0.84 | 0.7668 | ✅ |

## 3. Track B:隱式 Top-K 排序(leave-last-one-out,全品項無抽樣評估)

報告產生:2026-07-18 12:45:23 UTC;協定:每用戶對**全部 59,047 品項**打分、遮罩已看、精確名次;訓練期驗證用固定 10k users,最終測試全 162,541 users。

⚠️ **與文獻不可比警語**:NCF 系列論文的 HR@10≈0.6–0.7 是「100 個抽樣負例」制度;全品項排序的數字天生低一個量級,這是正確現象(抽樣指標有系統性偏差,Krichene & Rendle 2020)。Recall@10 ≡ HR@10(單一 held-out),不重複列。

打分精度與 tie 揭露:Pop/GMF 以 fp32 打分(GMF 走代數化簡,與 forward 數學恆等);**NeuMF 以 bf16 autocast 打分**(記憶體流量減半),bf16 量化使其 tie 率較高(換算約 4.1 個同分品項/用戶)。名次採 strictly-greater(同分不擠壓 target,對有 tie 的模型為樂觀約定);三模型 tie 率皆遠低於 0.1% 調查門檻(evaluator 內建程式化檢查),對 NeuMF>GMF>Pop 的結論無影響。

| 模型 | HR@10 | NDCG@10 | MRR@10 | 全量評估耗時 | tie 率 | 早停 | 總耗時 |
|---|---:|---:|---:|---:|---:|---|---:|
| popularity | 0.0446 | 0.0224 | 0.0157 | 0.69s | 0.0e+00 | — | 0.7s |
| gmf | 0.0620 | 0.0309 | 0.0216 | 0.8s | 1.6e-09 | best e9 | 30.4s |
| neumf | 0.0736 | 0.0376 | 0.0268 | 66.74s | 6.9e-05 | best e10 | 187.7s |

**neumf 對 Popularity 的 HR@10 提升:1.65×**(0.0736 vs 0.0446);訓練:BCE + 每正例 4 個精確 rejection 負例(每 epoch 重採)、lr=0.001、batch 131,072、patience 2。

![Track B 曲線](figs/trackB_curves.png)

### Sanity Check(近似地標僅方向驗證;全品項制度)

| 項目 | 地標帶寬 | 實際(test) | 判定 |
|---|---|---|---|
| Popularity HR@10 | 0.005–0.08 | 0.0446 | ✅ |
| GMF HR@10 | 0.03–0.15 | 0.0620 | ✅ |
| NeuMF HR@10 | 0.03–0.18 | 0.0736 | ✅ |
| 嚴格序 NeuMF/GMF > Pop | — | 成立 | ✅ |
