# MovieLens 系列進度總帳(從 MySQL 到 GPU 深度學習)

> 目的:隔一段時間回來,讀這一份就能接上進度。
> 維護規則:每完成/調整一個里程碑就更新本檔;細節藍圖在各子專案的 PLAN.md,
> 本檔只記「做到哪、還剩什麼、怎麼接手」。
>
> **最後更新:2026-07-18**

---

## 一眼看懂目前狀態

| 階段 | 位置 | 狀態 |
|---|---|---|
| 第一階段:ml-25m 大量載入 MySQL 實測 | `mysql-movielens-recsys/` | ✅ **完成,已驗收(2026-07-18)** |
| 第二階段:PyTorch GPU 推薦模型 | `torch-movielens-recsys/` | ✅ **實作完成 + 審查修正完畢(2026-07-18),待使用者驗收** |
| 第三階段:全迴路 + 收尾上 GitHub | 系列根(`recsys/`、Makefile、README) | ✅ **實作完成 + 審查修正 + git init/commit(2026-07-18);僅剩 push,等使用者 `gh auth login` 與確認** |

---

## 第一階段:已完成的事(mysql-movielens-recsys)

**交付物**:`PLAN.md`(藍圖)、`README.md`、`results/LOAD_REPORT.md`、`results/SQL_REPORT.md`

**招牌數字(全部真實實測,2026-07-18,同一回合乾淨執行)**:
- executemany(batch 5000)中位數 **6.76s** vs LOAD DATA LOCAL INFILE **1.35s** → **快 5.0 倍**(1M 列、3 回合交錯)
- 附加對照實驗:先載後建索引合計 **2.20s** vs 帶索引直接載入 **2.49s**(1M 尺度實測)
- 全量 25,000,095 筆:ratings 載入 **37.2s**(~67 萬 rows/s)、建索引 13.05s、含對帳總計 **62.4s**
- 對帳:5 張表差異全為 0;空 tmdbId 107 筆=DB NULL 107 筆
- 六題 SQL:峰值 4.0(26.56%)、Top 1% 電影吃 47.63% 評分量、Shawshank WR 4.403、稀疏度 99.74%

**架構重點**:MySQL 8.4(Docker,**port 3307**,volume `movielens_mysql_data`,與 3306 的另一專案隔離)、
utf8mb4、`--local-infile=1 --skip-log-bin --innodb-buffer-pool-size=4G --innodb-redo-log-capacity=2G`、
5 張表(ratings 複合 PK + 載後建的 (movie_id,rating) covering index、movie_genres 正規化表)。

**兩個實戰坑(已解決,寫進 README 與記憶)**:
1. **ml-25m 四個 CSV 是 CRLF 行尾**——用 `'\n'` 載入會把 `\r` 黏進末欄,links 空 tmdbId 變 0 而非 NULL,列數對帳抓不到;已全面改 `'\r\n'` + 加「原始檔空值數=DB NULL 數」迴歸對帳。
2. **這台機器的 Docker Desktop 會因殭屍 socket 啟動即 crash**——解法是把 `%LOCALAPPDATA%\Docker\run` / `docker-secrets-engine` 改名再重啟(詳見下方「環境備忘」)。

**品質流程**:16 個代理的對抗式審查,12 發現確認 11 個,已全數修正
(重點:報告章節 upsert 不互毀、跳過項明確標註、報告數字全部出自同一回合乾淨執行)。

---

## 第二階段:已完成 vs 未完成(torch-movielens-recsys)

**已完成**:
- ✅ 範圍拍板(2026-07-18):兩軌都做(RMSE + Top-K)、MF + NeuMF(SASRec 選配)、獨立同層資料夾
- ✅ 硬體驗證:RTX 4090 24GB、driver 591.86、CUDA 12.0 toolkit
- ✅ `torch-movielens-recsys/PLAN.md` 定稿(兩個規劃代理設計後合成)

**里程碑(2026-07-18 實作)**:
- ✅ M0 骨架:torch 2.11.0+cu128、RTX 4090 24GB 驗證
- ✅ M1 匯出:25,000,095 列 SSCursor 串流 255.5s(~98k rows/s),四項整數對帳全過
- ✅ M2 切分:rmse_train 20,062,533;loo_train 24,675,013;對帳全過
- ✅ M3 **招牌實驗(審查後升級為 6 變因,含 CPU 大 batch 對照)**:
  公平對照 **22.1×**(148.72s vs 6.73s/epoch);總倍率 **171.9×**,
  誠實拆解 = batch 效應 6.5×(CPU 也受益)× 裝置效應 26.3×;
  b65536 純裝置對照 27.2×;對等檢查 ΔRMSE 0.0005;
  誠實發現:小 batch 下 GPU 是 launch-bound,bf16 幾乎無增益
- ✅ M4 Track A:global mean 1.060 → bias 0.860 → **BiasedMF test RMSE 0.7651**(訓練共 9.4s)
- ✅ M5 全品項排序評估管線(CSR 遮罩、162,541×59,047 精確名次)
- ✅ M6 Track B:Pop 0.0446 → GMF 0.0620 → **NeuMF test HR@10 0.0736(vs Pop 1.65×)**;
  嚴格序成立;途中修一個 NeuMF 評估 OOM(item 分塊 8192,已回寫 PLAN)
- ✅ M7 收尾:TRAIN_REPORT 三章 + DATA_REPORT + 曲線圖 + README;
  14 代理對抗式審查 10 發現確認 9 個、全數修正(含招牌實驗升級為 6 變因拆解);
  Track A/B 成績:BiasedMF test RMSE **0.7651**;NeuMF test HR@10 **0.0736**(vs Pop 1.65×)
- ⬜ Backlog(選配):SASRec

---

## 第三階段:全迴路 + 收尾(2026-07-18 實作完成,待 push)

**目標**:把「資料庫 ↔ 模型」接成完整迴路並收尾上 GitHub。

**工作項(2026-07-18 實作)**:
- ✅ `recsys/recommend.py`:全迴路實測通過——user 123 合計 **487ms**
 (SQL 35ms + 推論 155ms),極端用戶 72315(排除 32,202 部)562ms;
  兩欄對照 + JOIN movies 片名/類型;語意註記(ID-based,歷史用於展示與排除)寫進輸出說明。
- ✅ Makefile(系列根):db-up/db-down/fetch/load/sql/export/train/eval/recommend + help;
  GNU make 4.4.1 已 winget 安裝,`make recommend USER_ID=42 K=5` 冒煙測試通過。
- ✅ README 定稿(repo 門面):mermaid 架構、招牌數字(載入 5.0×、NeuMF vs Pop 1.65×、
  GPU 22.1× 含拆解)、user 123 質性示例、make 重現步驟、GroupLens 引用授權。
- 🔄 `gh repo create movielens-recsys-mysql-to-gpu --public --source=. --push`
  + topics——**等使用者 `gh auth login` 與當下確認後執行**。
- ⬜(選配)Gradio 極簡介面;(選配)HF 上傳模型權重(model card 註明授權限制)。

**已定案的四項決策(2026-07-18)**:
1. **單一 repo,系列根目錄當 repo root**(兩個子專案 + recsys/ + PROGRESS.md 一起)。
2. **repo 名稱:`movielens-recsys-mysql-to-gpu`**(避免與第一階段子資料夾同名混淆)。
3. **裝 GNU make(winget)**,Makefile 當單一事實來源,本機與 GitHub 讀者跑同一份。
4. **HF 上傳列選配**,最後視情況做;token 由使用者屆時另行提供。

**紅線**:recommend.py 展示 DB→模型→DB 全迴路,SQL 查詢與模型推論都要真實跑通。

**git 現況(2026-07-18)**:
- ✅ 已 git init(main)+ 全部 staged + 本地 commit;金鑰安全經**雙重驗證**:
  三個 `.env` 與兩個 `data/` 均 `git check-ignore` 確認被擋、索引中無任何 .env/data,
  staged 檔案 grep 無真實密碼/金鑰(僅 changeme 佔位與 `${VAR}` 插值)。
- ⏸️ **push 前使用者要做的兩件事**:(1) `gh auth login` 重登(舊 token 失效,帳號 tun0000);
  (2) 跟 Claude 說一聲確認 → 執行 `gh repo create movielens-recsys-mysql-to-gpu
  --public --source=. --push` + topics。

---

## 下次回來怎麼接手(quick start)

1. **讀進度**:本檔 → 再讀要動工的子專案 `PLAN.md`(藍圖=合約,改設計先改 PLAN)。
2. **起 MySQL**(只有第二階段 M1 匯出、或想重跑第一階段時需要):
   ```powershell
   # Docker Desktop 沒開先開;若啟動即 crash 見下方環境備忘
   cd mysql-movielens-recsys; docker compose up -d   # 等 healthy,port 3307
   ```
3. **重現第一階段**:`mysql-movielens-recsys/README.md` 的 7 步指令,全部冪等。
4. **繼續第二階段**:照 `torch-movielens-recsys/PLAN.md` 里程碑順序做,做完一個回來勾一格。
5. **憑證**:各子專案自己的 `.env`(gitignore);**系列根目錄的 `.env` 是別的用途(含真實 API 金鑰),絕不要動、絕不要 commit**。

## 環境備忘(這台機器特有)

- **Docker Desktop 殭屍 socket crash**:症狀=啟動即彈「unexpected error」,log
  (`%LOCALAPPDATA%\Docker\log\host\com.docker.backend.exe.log` 搜 `"error":"`)出現
  `remove ...dockerInference / engine.sock: The file cannot be accessed by the system`。
  解法:殺掉 Docker 程序 → 把 `%LOCALAPPDATA%\Docker\run` 和
  `%LOCALAPPDATA%\docker-secrets-engine` **整個資料夾改名**(檔案本身刪不掉)→ 重啟。
  2026-07-18 已處理過一次,留有 `run_stale*` / `*_stale2_0718` 舊資料夾可清。
- port 3306 被另一個 MySQL 專案佔用;本系列固定 **3307**。
- WSL 有 `Ubuntu-bench` 常駐跑其他專案;跑 CPU benchmark 時注意背景負載。
- Windows 主控台印繁中前先 `$env:PYTHONUTF8='1'`。
