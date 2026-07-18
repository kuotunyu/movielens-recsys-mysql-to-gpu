"""M3 招牌實驗:同一份 BiasedMF 訓練程式碼,GPU vs CPU 實測(6 變因矩陣)。

公平性(照 PLAN):
- 同一個 train_one_epoch(),device/精度/batch 是僅有參數;
  初始權重以 seed=42 產生一次,state_dict 複製到每個 variant。
- 兩邊資料都全量常駐(GPU→VRAM、CPU→RAM),手動切片,零 DataLoader。
- CPU:torch.set_num_threads(16 實體核心)、interop=1。
- 1 warmup + 3 measured epochs 報中位數(CPU warmup 兼探測:>900s 則全部
  variants 一致降為 1+2,嚴禁抽樣資料或只給單邊降規格)。
- 計時含 randperm(那是真實訓練工作);GPU 前後 synchronize。
- 對等檢查:①CPU fp32 vs ②GPU fp32(同 batch)最終 val RMSE 差 < 0.01
  (CUDA scatter atomicAdd 非確定性,bit-level 不可比)。
- benchmark 用純 MSE(不含 Track A 的 L2 項):量的是「同程式換裝置」的速度,
  Track A 正式訓練另有完整目標函數。
- 環境資訊全部執行期偵測;報告 upsert TRAIN_REPORT §1,原始數據全列。
"""

from __future__ import annotations

import copy
import ctypes
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import polars as pl
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import BiasedMF  # noqa: E402
from report_utils import upsert_section  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"
REPORT = ROOT / "results" / "TRAIN_REPORT.md"
DOC_TITLE = "# TRAIN_REPORT — GPU 深度學習訓練實測"
SECTION = "## 1. 招牌實驗:GPU vs CPU 訓練速度(BiasedMF d=64,20M 列)"

SEED = 42
DIM = 64
LR = 3e-3
CPU_THREADS = 16          # i7-13700 實體核心數(8P+8E);HT 24 緒對頻寬受限工作只添爭用
PROBE_LIMIT_S = 900.0     # CPU warmup 探測門檻:>15 分/epoch → 全部 variants 降為 1+2
COOLDOWN_S = 30

VARIANTS = [
    # (名稱, device, use_amp, batch, 定位)
    ("CPU fp32",       "cpu",  False, 8192,  "基準"),
    ("CPU fp32",       "cpu",  False, 65536, "CPU 大 batch 對照(隔離 batch 效應)"),
    ("GPU fp32",       "cuda", False, 8192,  "公平對照(vs #1 唯一差異=裝置)"),
    ("GPU bf16 AMP",   "cuda", True,  8192,  "同 batch 下 AMP 淨效果"),
    ("GPU fp32",       "cuda", False, 65536, "b65536 下的裝置對照(vs #2)"),
    ("GPU bf16 AMP",   "cuda", True,  65536, "GPU tuned(總倍率含 batch 效應)"),
]


def load_tensors(name: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    df = pl.read_parquet(SPLITS / f"{name}.parquet")
    u = torch.from_numpy(df["user_idx"].to_numpy().astype("int64"))
    i = torch.from_numpy(df["movie_idx"].to_numpy().astype("int64"))
    r = torch.from_numpy(df["rating"].to_numpy())
    return u, i, r


def train_one_epoch(model, opt, u, i, r, device: str, use_amp: bool, batch: int) -> float:
    """回傳 epoch 秒數。唯一變因 = device / use_amp / batch。"""
    n = len(r)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    perm = torch.randperm(n, device=device)  # 洗牌是真實訓練工作,計入
    for s in range(0, n, batch):
        idx = perm[s:s + batch]
        bu, bi, br = u[idx], i[idx], r[idx]
        if use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = F.mse_loss(model(bu, bi), br)
        else:
            loss = F.mse_loss(model(bu, bi), br)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    if device == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter() - t0


@torch.no_grad()
def val_rmse(model, u, i, r, device: str) -> float:
    se = 0.0
    n = len(r)
    for s in range(0, n, 1_000_000):
        pred = model(u[s:s + 1_000_000], i[s:s + 1_000_000]).clamp(0.5, 5.0)
        se += F.mse_loss(pred, r[s:s + 1_000_000], reduction="sum").item()
    return (se / n) ** 0.5


def host_ram_gb() -> float:
    class MemStat(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
            (nm, ctypes.c_uint64) for nm in
            ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
             "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]
    st = MemStat()
    st.dwLength = ctypes.sizeof(MemStat)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    return st.ullTotalPhys / 2 ** 30


def detect_env() -> dict:
    try:
        driver = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15).stdout.strip()
    except Exception:
        driver = "unknown"
    props = torch.cuda.get_device_properties(0)
    return {
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0), "vram_gb": round(props.total_memory / 2 ** 30, 1),
        "driver": driver,
        "cpu": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()).strip(),
        "logical_cores": os.cpu_count(), "ram_gb": round(host_ram_gb(), 1),
        "os": f"{platform.system()} {platform.release()}", "python": platform.python_version(),
    }


def main() -> None:
    torch.set_num_threads(CPU_THREADS)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)

    u_cpu, i_cpu, r_cpu = load_tensors("rmse_train")
    vu_cpu, vi_cpu, vr_cpu = load_tensors("rmse_val")
    n_users = int(u_cpu.max().item()) + 1
    # n_items 必須涵蓋 val:冷門電影可能只出現在 val,只取 train max 會讓
    # val_rmse 的 embedding 查表越界(是否觸發取決於切分運氣,不是程式保證)
    n_items = int(max(int(i_cpu.max().item()), int(vi_cpu.max().item()))) + 1
    mu = float(r_cpu.mean().item())
    n = len(r_cpu)
    print(f"train={n:,}  users={n_users:,}  items={n_items:,}  mu={mu:.4f}")

    init_model = BiasedMF(n_users, n_items, DIM, mu)
    init_state = copy.deepcopy(init_model.state_dict())

    cuda_data = tuple(t.cuda() for t in (u_cpu, i_cpu, r_cpu))
    cuda_val = tuple(t.cuda() for t in (vu_cpu, vi_cpu, vr_cpu))

    env = detect_env()
    measured_epochs = 3
    results = []
    for vi_, (name, device, use_amp, batch, role) in enumerate(VARIANTS, 1):
        model = BiasedMF(n_users, n_items, DIM, mu)
        model.load_state_dict(init_state)
        model.to(device)
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        data = cuda_data if device == "cuda" else (u_cpu, i_cpu, r_cpu)
        val = cuda_val if device == "cuda" else (vu_cpu, vi_cpu, vr_cpu)

        warm = train_one_epoch(model, opt, *data, device, use_amp, batch)
        print(f"[{vi_}/{len(VARIANTS)}] {name} b={batch}  warmup {warm:7.2f}s", flush=True)
        if vi_ == 1 and warm > PROBE_LIMIT_S:
            measured_epochs = 2
            print(f"      CPU 探測 >{PROBE_LIMIT_S:.0f}s → 全部 variants 降為 1+{measured_epochs}")
        times = []
        for e in range(measured_epochs):
            dt = train_one_epoch(model, opt, *data, device, use_amp, batch)
            times.append(dt)
            print(f"      epoch {e + 1}: {dt:7.2f}s  ({n / dt:>11,.0f} samples/s)", flush=True)
        rmse = val_rmse(model, *val, device)
        print(f"      val RMSE = {rmse:.4f}")
        results.append({"name": name, "device": device, "amp": use_amp, "batch": batch,
                        "role": role, "warmup": warm, "times": times,
                        "median": statistics.median(times), "rmse": rmse})
        del model, opt
        if device == "cuda":
            torch.cuda.empty_cache()
        if vi_ < len(VARIANTS):
            time.sleep(COOLDOWN_S)  # variants 間冷卻,降低熱節流污染

    base = results[0]       # CPU fp32 b8192
    cpu_big = results[1]    # CPU fp32 b65536
    fair = results[2]       # GPU fp32 b8192
    gpu_big = results[4]    # GPU fp32 b65536
    tuned = results[5]      # GPU bf16 b65536
    parity = abs(base["rmse"] - fair["rmse"])
    assert parity < 0.01, f"[FAIL] CPU/GPU fp32 對等檢查失敗:ΔRMSE={parity:.4f} ≥ 0.01"
    peak_vram = torch.cuda.max_memory_allocated() / 2 ** 30

    fair_ratio = base["median"] / fair["median"]            # 同 batch 同精度,純裝置
    device_big = cpu_big["median"] / gpu_big["median"]      # b65536 同精度,純裝置
    batch_gain_cpu = base["median"] / cpu_big["median"]     # CPU 自身的大 batch 增益
    total_ratio = base["median"] / tuned["median"]          # 總倍率(含 batch 效應)
    cpu_drift = (max(base["times"]) - min(base["times"])) / min(base["times"]) * 100

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    ep_cols = " | ".join(f"e{k + 1}" for k in range(measured_epochs))
    lines = [
        SECTION, "",
        f"執行時間:{now};1 warmup + {measured_epochs} measured epochs,報中位數;"
        f"seed={SEED};計時含 randperm 洗牌;GPU 計時前後 synchronize。", "",
        "### 環境(全部執行期偵測)", "",
        "| 項目 | 值 |", "|---|---|",
        f"| torch / CUDA runtime | {env['torch']} / {env['cuda_runtime']} |",
        f"| GPU | {env['gpu']}({env['vram_gb']} GB,driver {env['driver']}) |",
        f"| CPU | {env['cpu']}(邏輯核心 {env['logical_cores']};訓練用 {CPU_THREADS} threads,interop=1) |",
        f"| RAM / OS / Python | {env['ram_gb']} GB / {env['os']} / {env['python']} |",
        f"| 訓練資料 | rmse_train {n:,} 列(users {n_users:,} × items {n_items:,});"
        f"模型 BiasedMF d={DIM}(純 MSE,Adam lr={LR}) |",
        f"| 資料駐留 | 兩邊皆全量常駐(GPU→VRAM / CPU→RAM)手動切片,零 DataLoader |",
        f"| GPU 峰值 VRAM | {peak_vram:.2f} GB |", "",
        "### 實測結果(秒;原始值全列)", "",
        f"| # | 變因 | batch | warmup | {ep_cols} | 中位數 | samples/s | val RMSE | vs #1 |",
        "|---|---|---:|---:|" + "---:|" * measured_epochs + "---:|---:|---:|---:|",
    ]
    for k, res in enumerate(results, 1):
        eps = " | ".join(f"{t:.2f}" for t in res["times"])
        speedup = base["median"] / res["median"]
        lines.append(
            f"| {k} | {res['name']}({res['role']}) | {res['batch']:,} | {res['warmup']:.2f} "
            f"| {eps} | **{res['median']:.2f}** | {n / res['median']:,.0f} "
            f"| {res['rmse']:.4f} | {speedup:.1f}× |")
    lines += [
        "",
        "### 倍率拆解(裝置效應 vs batch 效應)",
        "",
        f"- **公平對照(#1 vs #3,b=8192 同精度,唯一差異=裝置):{fair_ratio:.1f}×**"
        f"({base['median']:.2f}s vs {fair['median']:.2f}s/epoch)。",
        f"- b=65,536 下的裝置對照(#2 vs #5,同精度):{device_big:.1f}×"
        f"({cpu_big['median']:.2f}s vs {gpu_big['median']:.2f}s)。",
        f"- CPU 自身的大 batch 增益(#1 vs #2):{batch_gain_cpu:.1f}×"
        "——optimizer step 從 2,450 次降到 307 次,dense Adam 全表掃描同比縮減,"
        "**大 batch 對 CPU 也有利**。",
        f"- **總倍率(#1 vs #6,GPU tuned):{total_ratio:.1f}×,"
        f"組成 ≈ batch 效應 {batch_gain_cpu:.1f}× × 裝置效應 {total_ratio / batch_gain_cpu:.1f}×**"
        "——不要把總倍率全部歸因於硬體;#4–#6 收斂軌跡不同,RMSE 不與 #1 對等比較。",
        "",
        f"對等檢查:#1 vs #3 皆 fp32 同 batch,val RMSE 差 {parity:.4f} < 0.01 ✅"
        "(CUDA scatter atomicAdd 非確定性,bit-level 不可比,epsilon 檢查即可)。",
        "",
        "### 為什麼 GPU 在 embedding 訓練上快這麼多?",
        "",
        "> embedding 訓練不是大矩陣乘——每步是 gather(讀 batch×64 稀疏列)→ elementwise",
        "> → scatter-add 梯度 → Adam 全表掃描,屬**記憶體頻寬受限**工作。RTX 4090 的",
        "> ~1 TB/s GDDR6X 對桌機雙通道 DDR 的數十 GB/s 是一個數量級的差距,加上數千",
        "> 執行緒把 gather 延遲藏掉——倍率來源是頻寬與平行度,而非 Tensor Core。",
        "",
        "### 誠實註記",
        "",
        "- 磁碟載入不在計時內(雙方皆預先駐留);迴圈內無 H2D 拷貝。",
        "- CPU 版是 PyTorch 原生實作(非手工 MKL 極限調校);倍率是「同程式碼換裝置」的倍率。",
        f"- CPU 基準三個 epoch 漂移 {cpu_drift:.0f}%(原始值全列;疑似熱漂移/背景負載。"
        f"公平對照以最快 epoch 計為 {min(base['times']) / fair['median']:.1f}×、"
        f"中位數計為 {fair_ratio:.1f}×——headline 對估計量選擇的敏感度如實揭露)。",
        "- benchmark 目標函數為純 MSE(無 L2 項);Track A 正式訓練另有完整目標函數。",
        "- 單機單日測量,variants 間 30s 冷卻,未控制室溫。",
        "",
    ]
    upsert_section(REPORT, SECTION, "\n".join(lines), DOC_TITLE)

    runs_dir = ROOT / "results" / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    (runs_dir / f"benchmark_gpu_seed{SEED}.json").write_text(json.dumps({
        "variants": results, "measured_epochs": measured_epochs,
        "fair_ratio": fair_ratio, "device_ratio_b65536": device_big,
        "cpu_batch_gain": batch_gain_cpu, "total_ratio": total_ratio,
        "parity_drmse": parity, "peak_vram_gb": round(peak_vram, 2),
        "cpu_drift_pct": round(cpu_drift, 1), "n_train": n, "env": env},
        ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[report] {REPORT}")
    print(f"[done] 公平對照 {fair_ratio:.1f}x;b65536 裝置對照 {device_big:.1f}x;"
          f"CPU batch 增益 {batch_gain_cpu:.1f}x;總倍率 {total_ratio:.1f}x;"
          f"ΔRMSE={parity:.4f}")


if __name__ == "__main__":
    main()
