# movielens-recsys-mysql-to-gpu — 系列指令入口(單一事實來源)
# 需求:GNU make(Windows 可 `winget install ezwinports.make`)、Docker、uv
# 完整重現順序:make db-up → fetch → load → sql → export → train → eval → recommend

P1 = mysql-movielens-recsys
P2 = torch-movielens-recsys
USER_ID ?= 123
K ?= 10

.PHONY: help db-up db-down fetch load sql export train eval recommend

help:
	@echo "make db-up      - 啟動 MySQL 8.4(port 3307,獨立 volume)"
	@echo "make fetch      - 下載 ml-25m 並解壓,印欄位與筆數"
	@echo "make load       - 建 schema + 招牌實驗(兩種載入法)+ 25M 全量載入 + 對帳"
	@echo "make sql        - 六題 SQL 探索 -> $(P1)/results/SQL_REPORT.md"
	@echo "make export     - MySQL -> parquet + 兩軌切分(對帳)"
	@echo "make train      - GPU vs CPU 招牌實驗 + Track A/B 模型訓練"
	@echo "make eval       - runs json -> $(P2)/results/TRAIN_REPORT.md + 曲線圖"
	@echo "make recommend  - 全迴路推薦,例:make recommend USER_ID=123 K=10"
	@echo "make db-down    - 停止 MySQL(資料保留在 named volume)"

db-up:
	cd $(P1) && docker compose up -d

db-down:
	cd $(P1) && docker compose stop

fetch:
	uv --directory $(P1) run python scripts/fetch_data.py

load:
	uv --directory $(P1) run python scripts/apply_schema.py
	uv --directory $(P1) run python scripts/make_sample.py
	uv --directory $(P1) run python scripts/benchmark_load.py
	uv --directory $(P1) run python scripts/load_full.py

sql:
	uv --directory $(P1) run python scripts/run_sql_report.py

export:
	uv --directory $(P2) run python scripts/export_data.py
	uv --directory $(P2) run python scripts/make_splits.py

train:
	uv --directory $(P2) run python scripts/benchmark_gpu.py
	uv --directory $(P2) run python scripts/train_rating.py
	uv --directory $(P2) run python scripts/train_ranking.py --model all

eval:
	uv --directory $(P2) run python scripts/report_train.py

recommend:
	uv --directory $(P2) run python ../recsys/recommend.py --user-id $(USER_ID) --k $(K)
