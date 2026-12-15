"""M5/M6 Track B:隱式 Top-K 排序——Popularity / GMF / NeuMF。

- 隱式正例 = 全部互動;loss = BCEWithLogits + 每正例 K=4 個精確 rejection 負例
  (每 epoch 重採);Adam lr=1e-3、batch 2^17、上限 15 epochs、
  val HR@10(固定 seed 抽 10,000 users 全品項排序)early stop patience=2。
- 最終測試:全部 162,541 users 全品項無抽樣排序(遮 train+val),
  chunk:dot 家族 2048、NeuMF 256 + bf16 隱藏層。
- Popularity 同分以 rank 轉換破除(unique 整數分數,float32 精確)。
- 每 run 落 results/runs/ranking_{model}_seed42.json;權重存 data/models/。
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
from data import build_csr, load_split, sample_negatives, sorted_keys  # noqa: E402
from eval_ranking import full_ranking_eval, make_dot_score_fn  # noqa: E402
from catalog_guard import training_maps  # noqa: E402
from models import GMF, NeuMF  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
MODELS_DIR = ROOT / "data" / "models"

SEED = 42
K_NEG = 4
LR = 1e-3
BATCH = 131_072
MAX_EPOCHS = 15
PATIENCE = 2
VAL_USERS = 10_000


def env_info() -> dict:
    return {"torch": torch.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0), "seed": SEED,
            "utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")}


def save_run(name: str, payload: dict) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    path = RUNS / f"ranking_{name}_seed{SEED}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[run] {path}")


class Ctx:
    """Track B 共用資料(載一次,三個模型共用)。"""

    def __init__(self) -> None:
        self.maps = training_maps(ROOT / "data")
        dev = "cuda"
        self.u, self.i, _ = load_split("loo_train", dev)
        vu, vi, _ = load_split("loo_val", dev)
        tu, ti, _ = load_split("loo_test", dev)
        self.n_users = int(self.u.max()) + 1
        self.n_items = int(max(int(self.i.max()), int(vi.max()), int(ti.max()))) + 1

        # 每用戶恰一筆 val/test → 依 user 排序後對齊成 target[user]
        def aligned(uu: torch.Tensor, ii: torch.Tensor) -> torch.Tensor:
            order = torch.argsort(uu)
            assert torch.equal(uu[order].long(), torch.arange(self.n_users, device=dev))
            return ii[order].contiguous()

        self.val_target = aligned(vu, vi)
        self.test_target = aligned(tu, ti)
        self.all_users = torch.arange(self.n_users, device=dev, dtype=torch.int32)

        g = torch.Generator(device=dev).manual_seed(SEED)
        self.val_users_10k = self.all_users[
            torch.randperm(self.n_users, device=dev, generator=g)[:VAL_USERS]].contiguous()

        self.keys_train = sorted_keys(self.u, self.i, self.n_items)      # 負採樣查碰撞
        self.mask_val = build_csr(self.u, self.i, self.n_users)          # 評 val:遮 train
        self.mask_test = build_csr(torch.cat([self.u, vu]), torch.cat([self.i, vi]),
                                   self.n_users)                         # 評 test:遮 train+val
        print(f"loo_train={len(self.u):,} users={self.n_users:,} items={self.n_items:,}")


def pop_run(ctx: Ctx) -> None:
    t0 = time.perf_counter()
    counts = torch.bincount(ctx.i.long(), minlength=ctx.n_items)
    # rank 轉換破 tie:count 降冪、movie_idx 升冪 → unique 整數分數(float32 精確)
    order = torch.argsort(counts * ctx.n_items - torch.arange(ctx.n_items, device="cuda"),
                          descending=True)
    scores = torch.empty(ctx.n_items, device="cuda")
    scores[order] = torch.arange(ctx.n_items, 0, -1, device="cuda", dtype=torch.float32)
    score_row = scores.unsqueeze(0)

    def fn(uc: torch.Tensor) -> torch.Tensor:
        return score_row.expand(len(uc), -1).clone()  # clone:評估器要就地寫 -inf

    test = full_ranking_eval(fn, ctx.all_users, ctx.test_target, *ctx.mask_test,
                             ctx.n_items, chunk=2048)
    val = full_ranking_eval(fn, ctx.val_users_10k, ctx.val_target[ctx.val_users_10k.long()],
                            *ctx.mask_val, ctx.n_items, chunk=2048)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"scores": scores.cpu(), "counts": counts.cpu()}, MODELS_DIR / "pop.pt")
    save_run("pop", {"model": "popularity", "val_10k": val, "test_full": test,
                     "total_seconds": round(time.perf_counter() - t0, 1), "env": env_info()})
    print(f"Pop  test HR@10 {test['hr']:.4f}  NDCG@10 {test['ndcg']:.4f}  "
          f"(eval {test['seconds']}s, ties {test['tie_rate']:.2e})")


def make_score_fn(model, ctx: Ctx, kind: str):
    if kind == "gmf":
        # h(p⊙q)+b ≡ p·(q⊙w)+b → 一個 GEMM
        q_eff = model.item_emb.weight * model.h.weight.squeeze(0)
        return make_dot_score_fn(model.user_emb.weight, q_eff, float(model.h.bias))
    all_items = torch.arange(ctx.n_items, device="cuda", dtype=torch.int32)
    ITEM_BLOCK = 8192  # user-chunk × 全品項一次展開會爆 VRAM(fp32 cat ~7.7GB),item 分塊壓峰值

    def fn(uc: torch.Tensor) -> torch.Tensor:
        c = len(uc)
        out = torch.empty(c, ctx.n_items, device="cuda")
        for s in range(0, ctx.n_items, ITEM_BLOCK):
            ib = all_items[s:s + ITEM_BLOCK]
            b = len(ib)
            uu = uc.repeat_interleave(b)
            ii = ib.repeat(c)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(uu, ii)
            out[:, s:s + b] = logits.view(c, b).float()
        return out
    return fn


def train_neural(ctx: Ctx, kind: str) -> None:
    torch.manual_seed(SEED)
    g = torch.Generator(device="cuda").manual_seed(SEED + 1)
    model = (GMF(ctx.n_users, ctx.n_items) if kind == "gmf"
             else NeuMF(ctx.n_users, ctx.n_items)).cuda()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    n_pos = len(ctx.u)
    ones = torch.ones(n_pos, device="cuda", dtype=torch.uint8)

    best = {"hr": -1.0, "epoch": -1, "state": None}
    curve = []
    wall0 = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        t0 = time.perf_counter()
        u_neg, i_neg = sample_negatives(ctx.u, ctx.keys_train, ctx.n_items, K_NEG, g)
        all_u = torch.cat([ctx.u, u_neg])
        all_i = torch.cat([ctx.i, i_neg])
        all_y = torch.cat([ones, torch.zeros(len(u_neg), device="cuda", dtype=torch.uint8)])
        t_sample = time.perf_counter() - t0

        t0 = time.perf_counter()
        n = len(all_y)
        perm = torch.randperm(n, device="cuda")
        tot_loss = 0.0
        for s in range(0, n, BATCH):
            idx = perm[s:s + BATCH]
            loss = F.binary_cross_entropy_with_logits(
                model(all_u[idx], all_i[idx]), all_y[idx].float())
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            tot_loss += float(loss.detach()) * len(idx)
        t_train = time.perf_counter() - t0
        del all_u, all_i, all_y, perm
        torch.cuda.empty_cache()  # 釋放 125M 樣本批次的碎片,評估才有連續 VRAM

        chunk = 2048 if kind == "gmf" else 256
        with torch.no_grad():
            val = full_ranking_eval(make_score_fn(model, ctx, kind), ctx.val_users_10k,
                                    ctx.val_target[ctx.val_users_10k.long()],
                                    *ctx.mask_val, ctx.n_items, chunk=chunk)
        curve.append({"epoch": epoch, "train_loss": tot_loss / n,
                      "val_hr10": val["hr"], "val_ndcg10": val["ndcg"],
                      "sample_s": round(t_sample, 2), "train_s": round(t_train, 2),
                      "val_s": val["seconds"]})
        star = ""
        if val["hr"] > best["hr"]:
            best = {"hr": val["hr"], "epoch": epoch,
                    "state": copy.deepcopy(model.state_dict())}
            star = "  *best"
        print(f"{kind} e{epoch:2d}  loss {tot_loss / n:.4f}  val HR@10 {val['hr']:.4f} "
              f"NDCG {val['ndcg']:.4f}  (sample {t_sample:.1f}s train {t_train:.1f}s "
              f"val {val['seconds']}s){star}", flush=True)
        if epoch - best["epoch"] >= PATIENCE:
            print(f"[early stop] val HR@10 連續 {PATIENCE} epoch 未破 best(e{best['epoch']})")
            break

    model.load_state_dict(best["state"])
    torch.cuda.empty_cache()
    chunk = 2048 if kind == "gmf" else 256
    with torch.no_grad():
        test = full_ranking_eval(make_score_fn(model, ctx, kind), ctx.all_users,
                                 ctx.test_target, *ctx.mask_test, ctx.n_items, chunk=chunk)
    wall = time.perf_counter() - wall0
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best["state"], "n_users": ctx.n_users,
                "n_items": ctx.n_items, "kind": kind, "maps": ctx.maps},
               MODELS_DIR / f"{kind}.pt")
    save_run(kind, {"model": kind, "k_neg": K_NEG, "lr": LR, "batch": BATCH,
                    "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
                    "best_epoch": best["epoch"], "curve": curve, "test_full": test,
                    "total_seconds": round(wall, 1), "env": env_info()})
    print(f"{kind}(best e{best['epoch']}) test HR@10 {test['hr']:.4f}  "
          f"NDCG@10 {test['ndcg']:.4f}  MRR@10 {test['mrr']:.4f}  "
          f"(eval {test['seconds']}s, ties {test['tie_rate']:.2e})  總耗時 {wall:.1f}s")


def main() -> None:
    which = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else "all"
    ctx = Ctx()
    if which in ("pop", "all"):
        pop_run(ctx)
    if which in ("gmf", "all"):
        train_neural(ctx, "gmf")
    if which in ("neumf", "all"):
        train_neural(ctx, "neumf")


if __name__ == "__main__":
    main()
