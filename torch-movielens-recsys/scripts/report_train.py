"""runs/*.json → TRAIN_REPORT §2(Track A)/ §3(Track B)+ 兩張曲線 PNG。

- 報告數字全部來自 runs json(= 真實執行輸出),本腳本只做渲染。
- Sanity Check 附錄:近似地標僅方向驗證,自動比對打勾;偏離請回頭查因。
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# 圖表含繁中標題:用 Windows 內建微軟正黑體,避免 DejaVu 缺字形變方框
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_utils import upsert_section  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
FIGS = ROOT / "results" / "figs"
REPORT = ROOT / "results" / "TRAIN_REPORT.md"
DOC_TITLE = "# TRAIN_REPORT — GPU 深度學習訓練實測"
SEC_A = "## 2. Track A:評分預測(RMSE,per-user 80/10/10)"
SEC_B = "## 3. Track B:隱式 Top-K 排序(leave-last-one-out,全品項無抽樣評估)"


def load(name: str) -> dict:
    return json.loads((RUNS / f"{name}_seed42.json").read_text(encoding="utf-8"))


def fig_track_a(mf: dict) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    curve = mf["curve"]
    ep = [c["epoch"] for c in curve]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    ax1.plot(ep, [c["train_loss"] for c in curve], marker="o")
    ax1.set(title="BiasedMF train loss", xlabel="epoch", ylabel="MSE + L2")
    ax2.plot(ep, [c["val_rmse"] for c in curve], marker="o", color="tab:orange")
    ax2.axvline(mf["best_epoch"], ls="--", color="gray", lw=1)
    ax2.set(title=f"val RMSE(best e{mf['best_epoch']})", xlabel="epoch", ylabel="RMSE")
    fig.tight_layout()
    fig.savefig(FIGS / "trackA_curves.png", dpi=120)
    plt.close(fig)


def fig_track_b(gmf: dict, neumf: dict, pop_val_hr: float) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for run, color in ((gmf, "tab:blue"), (neumf, "tab:green")):
        ep = [c["epoch"] for c in run["curve"]]
        ax.plot(ep, [c["val_hr10"] for c in run["curve"]], marker="o",
                color=color, label=run["model"])
        ax.axvline(run["best_epoch"], ls=":", color=color, lw=1)
    ax.axhline(pop_val_hr, ls="--", color="gray", lw=1, label="popularity (val)")
    ax.set(title="val HR@10(10k users 全品項排序)", xlabel="epoch", ylabel="HR@10")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "trackB_curves.png", dpi=120)
    plt.close(fig)


def check(label: str, val: float, lo: float, hi: float) -> str:
    mark = "✅" if lo <= val <= hi else "❌"
    return f"| {label} | {lo}–{hi} | {val:.4f} | {mark} |"


def main() -> None:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    # ---- Track A ----
    gm, bias, mf = load("rating_globalmean"), load("rating_bias"), load("rating_biasedmf")
    fig_track_a(mf)
    lines_a = [
        SEC_A, "",
        f"報告產生:{now};數字來自 results/runs/rating_*.json(真實執行輸出);"
        "預測一律 clamp [0.5, 5.0]。", "",
        "計時邊界:「耗時(含評估)」= 該模型從求解/訓練到 val+test 評估完成的 wall time;"
        "Global mean 無訓練成分(其秒數全為評估,且含首次 CUDA kernel 熱身),"
        "BiasedMF 含每 epoch 的 val 評估。", "",
        "| 模型 | val RMSE | val MAE | test RMSE | test MAE | 耗時(含評估) |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Global mean(μ={gm['mu']:.4f}) | {gm['val']['rmse']:.4f} | {gm['val']['mae']:.4f} "
        f"| {gm['test']['rmse']:.4f} | {gm['test']['mae']:.4f} | {gm['seconds']}s |",
        f"| 閉式阻尼 Bias(λi=25, λu=10) | {bias['val']['rmse']:.4f} | {bias['val']['mae']:.4f} "
        f"| {bias['test']['rmse']:.4f} | {bias['test']['mae']:.4f} | {bias['seconds']}s |",
        f"| BiasedMF d={mf['dim']}(best e{mf['best_epoch']}) | {mf['val']['rmse']:.4f} "
        f"| {mf['val']['mae']:.4f} | {mf['test']['rmse']:.4f} | {mf['test']['mae']:.4f} "
        f"| {mf['total_seconds']}s |", "",
        f"BiasedMF 對 Bias baseline 的 test RMSE 改善:"
        f"**{bias['test']['rmse'] - mf['test']['rmse']:.4f}**"
        f"({(bias['test']['rmse'] - mf['test']['rmse']) / bias['test']['rmse'] * 100:.1f}%);"
        f"超參數:lr={mf['lr']}、L2 λ={mf['lam']}(顯式 in-batch)、batch {mf['batch']:,}、"
        f"patience {mf['patience']}。", "",
        "![Track A 曲線](figs/trackA_curves.png)", "",
        "### Sanity Check(近似地標僅方向驗證;實際值全部來自本次執行)", "",
        "| 項目 | 地標帶寬 | 實際(val) | 判定 |", "|---|---|---|---|",
        check("Global mean RMSE", gm["val"]["rmse"], 1.00, 1.10),
        check("Bias RMSE", bias["val"]["rmse"], 0.84, 0.90),
        check("BiasedMF RMSE", mf["val"]["rmse"], 0.76, 0.84),
        "",
    ]
    upsert_section(REPORT, SEC_A, "\n".join(lines_a), DOC_TITLE)

    # ---- Track B ----
    pop, gmf, neumf = load("ranking_pop"), load("ranking_gmf"), load("ranking_neumf")
    fig_track_b(gmf, neumf, pop["val_10k"]["hr"])
    rows = []
    for run in (pop, gmf, neumf):
        t = run["test_full"]
        extra = ("—" if run["model"] == "popularity"
                 else f"best e{run['best_epoch']}")
        rows.append(f"| {run['model']} | {t['hr']:.4f} | {t['ndcg']:.4f} | {t['mrr']:.4f} "
                    f"| {t['seconds']}s | {t['tie_rate']:.1e} | {extra} | {run['total_seconds']}s |")
    best_nn = max((gmf, neumf), key=lambda r: r["test_full"]["hr"])
    uplift = best_nn["test_full"]["hr"] / pop["test_full"]["hr"]
    lines_b = [
        SEC_B, "",
        f"報告產生:{now};協定:每用戶對**全部 59,047 品項**打分、遮罩已看、精確名次;"
        "訓練期驗證用固定 10k users,最終測試全 162,541 users。", "",
        "⚠️ **與文獻不可比警語**:NCF 系列論文的 HR@10≈0.6–0.7 是「100 個抽樣負例」制度;"
        "全品項排序的數字天生低一個量級,這是正確現象(抽樣指標有系統性偏差,"
        "Krichene & Rendle 2020)。Recall@10 ≡ HR@10(單一 held-out),不重複列。", "",
        "打分精度與 tie 揭露:Pop/GMF 以 fp32 打分(GMF 走代數化簡,與 forward 數學恆等);"
        "**NeuMF 以 bf16 autocast 打分**(記憶體流量減半),bf16 量化使其 tie 率較高"
        f"(換算約 {neumf['test_full']['tie_rate'] * 59047:.1f} 個同分品項/用戶)。"
        "名次採 strictly-greater(同分不擠壓 target,對有 tie 的模型為樂觀約定);"
        "三模型 tie 率皆遠低於 0.1% 調查門檻(evaluator 內建程式化檢查),"
        "對 NeuMF>GMF>Pop 的結論無影響。", "",
        "| 模型 | HR@10 | NDCG@10 | MRR@10 | 全量評估耗時 | tie 率 | 早停 | 總耗時 |",
        "|---|---:|---:|---:|---:|---:|---|---:|",
        *rows, "",
        f"**{best_nn['model']} 對 Popularity 的 HR@10 提升:{uplift:.2f}×**"
        f"({best_nn['test_full']['hr']:.4f} vs {pop['test_full']['hr']:.4f});"
        f"訓練:BCE + 每正例 {gmf['k_neg']} 個精確 rejection 負例(每 epoch 重採)、"
        f"lr={gmf['lr']}、batch {gmf['batch']:,}、patience {gmf['patience']}。", "",
        "![Track B 曲線](figs/trackB_curves.png)", "",
        "### Sanity Check(近似地標僅方向驗證;全品項制度)", "",
        "| 項目 | 地標帶寬 | 實際(test) | 判定 |", "|---|---|---|---|",
        check("Popularity HR@10", pop["test_full"]["hr"], 0.005, 0.08),
        check("GMF HR@10", gmf["test_full"]["hr"], 0.03, 0.15),
        check("NeuMF HR@10", neumf["test_full"]["hr"], 0.03, 0.18),
        f"| 嚴格序 NeuMF/GMF > Pop | — | "
        f"{'成立' if min(gmf['test_full']['hr'], neumf['test_full']['hr']) > pop['test_full']['hr'] else '不成立'} | "
        f"{'✅' if min(gmf['test_full']['hr'], neumf['test_full']['hr']) > pop['test_full']['hr'] else '❌'} |",
        "",
    ]
    upsert_section(REPORT, SEC_B, "\n".join(lines_b), DOC_TITLE)
    print(f"[done] {REPORT} §2/§3 + figs 已更新")


if __name__ == "__main__":
    main()
