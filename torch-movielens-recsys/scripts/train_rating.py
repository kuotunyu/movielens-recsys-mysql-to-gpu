"""M4 Track A:評分預測(RMSE)——global mean / 閉式阻尼 bias / BiasedMF。

- BiasedMF:d=64、Adam lr=3e-3、顯式 in-batch L2(λ=1e-2)、batch 2^17、
  上限 20 epochs、val RMSE early stop patience=3、回存最佳權重、預測 clamp [0.5,5.0]。
- 每 run 落 results/runs/rating_{model}_seed42.json(hparams/曲線/秒數/環境);
  最佳權重存 data/models/(第三階段 recommend.py 會用)。
- 所有數字真實實測;Sanity 帶寬僅方向驗證(與 PLAN.md Sanity 表一致:
  global 1.00–1.10、bias 0.84–0.90、MF 0.76–0.84),偏離查因不抄數字。
"""

from __future__ import annotations

import copy
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_split  # noqa: E402
from models import BiasedMF, damped_bias  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
MODELS_DIR = ROOT / "data" / "models"

SEED = 42
DIM = 64
LR = 3e-3
LAM = 1e-2
BATCH = 131_072
MAX_EPOCHS = 20
PATIENCE = 3


@torch.no_grad()
def rmse_mae(pred_fn, u, i, r) -> tuple[float, float]:
    se = ae = 0.0
    for s in range(0, len(r), 1_000_000):
        pred = pred_fn(u[s:s + 1_000_000], i[s:s + 1_000_000]).clamp(0.5, 5.0)
        d = pred - r[s:s + 1_000_000]
        se += float(d.pow(2).sum())
        ae += float(d.abs().sum())
    return (se / len(r)) ** 0.5, ae / len(r)


def save_run(name: str, payload: dict) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    path = RUNS / f"rating_{name}_seed{SEED}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[run] {path}")


def env_info() -> dict:
    return {"torch": torch.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0), "seed": SEED,
            "utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")}


def main() -> None:
    torch.manual_seed(SEED)
    dev = "cuda"
    u, i, r = load_split("rmse_train", dev)
    vu, vi, vr = load_split("rmse_val", dev)
    tu, ti, tr = load_split("rmse_test", dev)
    n_users = int(u.max()) + 1
    n_items = int(max(int(i.max()), int(vi.max()), int(ti.max()))) + 1
    mu = float(r.mean())
    ul, il = u.long(), i.long()
    print(f"train={len(r):,} users={n_users:,} items={n_items:,} mu={mu:.4f}")

    # --- 1) global mean ---
    t0 = time.perf_counter()
    gm = lambda uu, ii: torch.full((len(uu),), mu, device=dev)  # noqa: E731
    v = rmse_mae(gm, vu, vi, vr)
    t = rmse_mae(gm, tu, ti, tr)
    save_run("globalmean", {"model": "global_mean", "mu": mu,
                            "val": {"rmse": v[0], "mae": v[1]}, "test": {"rmse": t[0], "mae": t[1]},
                            "seconds": round(time.perf_counter() - t0, 2), "env": env_info()})
    print(f"global mean       val RMSE {v[0]:.4f}  test RMSE {t[0]:.4f}")

    # --- 2) 閉式阻尼 bias ---
    t0 = time.perf_counter()
    b_u, b_i = damped_bias(ul, il, r, n_users, n_items, mu)
    bias_fn = lambda uu, ii: mu + b_u[uu.long()] + b_i[ii.long()]  # noqa: E731
    v = rmse_mae(bias_fn, vu, vi, vr)
    t = rmse_mae(bias_fn, tu, ti, tr)
    dt = time.perf_counter() - t0
    save_run("bias", {"model": "damped_bias", "lam_i": 25.0, "lam_u": 10.0, "mu": mu,
                      "val": {"rmse": v[0], "mae": v[1]}, "test": {"rmse": t[0], "mae": t[1]},
                      "seconds": round(dt, 2), "env": env_info()})
    print(f"damped bias       val RMSE {v[0]:.4f}  test RMSE {t[0]:.4f}  ({dt:.1f}s)")

    # --- 3) BiasedMF ---
    model = BiasedMF(n_users, n_items, DIM, mu).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    n = len(r)
    best = {"rmse": float("inf"), "epoch": -1, "state": None}
    curve = []
    wall0 = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        t0 = time.perf_counter()
        perm = torch.randperm(n, device=dev)
        tot_loss = 0.0
        for s in range(0, n, BATCH):
            idx = perm[s:s + BATCH]
            bu, bi, br = ul[idx], il[idx], r[idx]
            pred = model(bu, bi)
            loss = F.mse_loss(pred, br) + LAM * model.l2_batch(bu, bi)
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            tot_loss += float(loss.detach()) * len(idx)
        t_train = time.perf_counter() - t0
        vrmse, vmae = rmse_mae(model, vu, vi, vr)
        curve.append({"epoch": epoch, "train_loss": tot_loss / n,
                      "val_rmse": vrmse, "val_mae": vmae, "seconds": round(t_train, 2)})
        star = ""
        if vrmse < best["rmse"]:
            best = {"rmse": vrmse, "epoch": epoch,
                    "state": copy.deepcopy(model.state_dict())}
            star = "  *best"
        print(f"epoch {epoch:2d}  loss {tot_loss / n:.4f}  val RMSE {vrmse:.4f}  "
              f"({t_train:.1f}s){star}", flush=True)
        if epoch - best["epoch"] >= PATIENCE:
            print(f"[early stop] val RMSE 連續 {PATIENCE} epoch 未破 best(epoch {best['epoch']})")
            break
    model.load_state_dict(best["state"])
    v = rmse_mae(model, vu, vi, vr)
    t = rmse_mae(model, tu, ti, tr)
    wall = time.perf_counter() - wall0

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best["state"], "n_users": n_users, "n_items": n_items,
                "dim": DIM, "mu": mu}, MODELS_DIR / "biasedmf.pt")
    save_run("biasedmf", {
        "model": "biasedmf", "dim": DIM, "lr": LR, "lam": LAM, "batch": BATCH,
        "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "mu": mu,
        "best_epoch": best["epoch"], "curve": curve,
        "val": {"rmse": v[0], "mae": v[1]}, "test": {"rmse": t[0], "mae": t[1]},
        "total_seconds": round(wall, 1), "env": env_info()})
    print(f"BiasedMF(best e{best['epoch']}) val RMSE {v[0]:.4f}  test RMSE {t[0]:.4f}  "
          f"總耗時 {wall:.1f}s")


if __name__ == "__main__":
    main()
