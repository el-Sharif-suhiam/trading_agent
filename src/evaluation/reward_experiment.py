"""Phase 3 — controlled reward-variant experiments.

Variants (env coefficients only — architecture and data untouched):
  A "pure"      : base net log growth ONLY (all shaping = 0)
  B "base+dd"   : base + bleed drawdown penalty only (lambda = bleed_penalty)
  C "original"  : the current config verbatim (all doctrine terms)

Each run: fresh small model (CPU-sized), fixed seeds, N updates of PPO on
the train split, then a FIXED validation battery (fair_eval segments) that
reports net return, alpha vs buy-hold, maxDD, Sharpe, Sortino, Calmar,
turnover, exposure — NOT training reward.

Usage:
  python -m src.evaluation.reward_experiment --variant A --seed 0 \
      --updates 150 --tag exp1
"""
import argparse, json, os, time
import numpy as np
import torch

from ..dataset import AssetDataset
from ..model import TradingAgent
from ..training.environment import SpotTradingEnv
from ..training.ppo import PPO
from ..evaluation import fair_eval

VARIANTS = {
    "A": {"bleed_penalty": 0.0, "cash_drag": 0.0, "purity_coef": 0.0,
          "trend_patience_coef": 0.0, "ecstasy_cap": 0.0,
          "survival_bonus": 0.0, "peak_ambition_coef": 0.0,
          "timing_scale": 0.0, "ecstasy_scale": 0.0},
    "B": {"bleed_penalty": 0.004, "cash_drag": 0.0, "purity_coef": 0.0,
          "trend_patience_coef": 0.0, "ecstasy_cap": 0.0,
          "survival_bonus": 0.0, "peak_ambition_coef": 0.0,
          "timing_scale": 0.0, "ecstasy_scale": 0.0},
    # round 2: one-factor-at-a-time around B
    "B2": {"bleed_penalty": 0.002, "cash_drag": 0.0, "purity_coef": 0.0,
           "trend_patience_coef": 0.0, "ecstasy_cap": 0.0,
           "survival_bonus": 0.0, "peak_ambition_coef": 0.0,
           "timing_scale": 0.0, "ecstasy_scale": 0.0},   # lambda 0.5x
    "B3": {"bleed_penalty": 0.008, "cash_drag": 0.0, "purity_coef": 0.0,
           "trend_patience_coef": 0.0, "ecstasy_cap": 0.0,
           "survival_bonus": 0.0, "peak_ambition_coef": 0.0,
           "timing_scale": 0.0, "ecstasy_scale": 0.0},   # lambda 2x
    "B5": {"bleed_penalty": 0.012, "cash_drag": 0.0, "purity_coef": 0.0,
           "trend_patience_coef": 0.0, "ecstasy_cap": 0.0,
           "survival_bonus": 0.0, "peak_ambition_coef": 0.0,
           "timing_scale": 0.0, "ecstasy_scale": 0.0},   # lambda 3x
    "B6": {"bleed_penalty": 0.016, "cash_drag": 0.0, "purity_coef": 0.0,
           "trend_patience_coef": 0.0, "ecstasy_cap": 0.0,
           "survival_bonus": 0.0, "peak_ambition_coef": 0.0,
           "timing_scale": 0.0, "ecstasy_scale": 0.0},   # lambda 4x
    "B4": {"bleed_penalty": 0.004, "cash_drag": 0.002, "purity_coef": 0.0,
           "trend_patience_coef": 0.0, "ecstasy_cap": 0.0,
           "survival_bonus": 0.0, "peak_ambition_coef": 0.0,
           "timing_scale": 0.0, "ecstasy_scale": 0.0},   # + cash_drag only
    "C": None,  # use cfg verbatim
}


def variant_cfg(cfg, variant):
    v = dict(cfg)
    if VARIANTS[variant] is not None:
        v.update(VARIANTS[variant])
    return v


def make_env(cfg, ds, rng, num_envs):
    """Training envs under the variant's coefficients."""
    envs = []
    for k in range(num_envs):
        r = np.random.default_rng(rng.integers(1 << 31))
        asset, s = ds.sample(r, cfg["episode_steps"], cfg["window"],
                             crisis_bias=cfg.get("crisis_bias", 0.15))
        envs.append(SpotTradingEnv(
            asset["features"], asset["close"], asset["start"], asset["end"],
            cfg["window"], cfg["rollout_steps"], cfg["fee"], cfg["slippage"],
            cfg["initial_cash"],
            bleed_start=cfg.get("bleed_start", .012),
            bleed_max=cfg.get("bleed_max", .05),
            bleed_penalty=cfg.get("bleed_penalty", .004),
            purity_coef=cfg.get("purity_coef", .25),
            trend_patience_coef=cfg.get("trend_patience_coef", .15),
            ecstasy_cap=cfg.get("ecstasy_cap", .2),
            timing_horizon=cfg.get("timing_horizon", 8),
            survival_bonus=cfg.get("survival_bonus", .3),
            peak_ambition_coef=cfg.get("peak_ambition_coef", .5),
            obs_noise=0.0, obs_dropout=0.0,
            cash_drag=cfg.get("cash_drag", 0.0),
            timing_scale=cfg.get("timing_scale", 1.0),
            ecstasy_scale=cfg.get("ecstasy_scale", 1.0)))
        envs[-1].reset(seed=int(r.integers(1 << 31)), options={"start": s})
    return envs


def rollout(model, envs, device, T):
    N = len(envs)
    obs_np = np.stack([e._obs() for e in envs])
    obs_t = torch.from_numpy(obs_np).to(device)
    O = torch.empty(N, T, *obs_t.shape[1:])
    A = torch.empty(N, T); LP = torch.empty(N, T); R = torch.empty(N, T)
    V = torch.empty(N, T); D = torch.empty(N, T)
    h = None
    for t in range(T):
        with torch.no_grad():
            dist, val, h = model(obs_t[:, None], h)
            act = dist.sample().clamp(1e-5, 1 - 1e-5)
            lp = dist.log_prob(act)
        nxt, rs, dn = [], [], []
        for j, e in enumerate(envs):
            no, r, te, tr, _ = e.step(np.array([act[j].item()], np.float32))
            nxt.append(no); rs.append(r); dn.append(te or tr)
        O[:, t] = obs_t; A[:, t] = act; LP[:, t] = lp
        R[:, t] = torch.tensor(rs); V[:, t] = val
        D[:, t] = torch.tensor(dn, dtype=torch.float32)
        obs_t = torch.from_numpy(np.ascontiguousarray(np.stack(nxt)))
    with torch.no_grad():
        _, last_v, _ = model(obs_t[:, None], h)
    return O, A, LP, R, V, D, last_v


def train_small(cfg, ds, device, seed, updates, num_envs=8, verbose=True):
    """Small CPU model, plain PPO, no torch.compile, no adapt state."""
    torch.set_num_threads(4)  # allow parallel variant runs without thrashing
    torch.manual_seed(seed); np.random.seed(seed)
    model = TradingAgent(ds.feature_count + 5, 64, 64, 1, review_size=64).to(device)
    ppo = PPO(model, lr=3e-4, gamma=cfg["gamma"], gae_lambda=cfg["gae_lambda"],
              clip_coef=cfg["clip_coef"], entropy_coef=cfg["entropy_coef"],
              value_coef=cfg["value_coef"], max_grad_norm=cfg["max_grad_norm"],
              epochs=cfg["ppo_epochs"], minibatch_size=4,
              max_kl=cfg["max_kl"], weight_decay=cfg.get("weight_decay", 0.0))
    rng = np.random.default_rng(seed)
    for u in range(updates):
        envs = make_env(cfg, ds, rng, num_envs)
        O, A, LP, R, V, D, last_v = rollout(model, envs, device,
                                            cfg["rollout_steps"])
        ppo.update(O, A, LP, R, V, D, last_v)
        if verbose and (u + 1) % 25 == 0:
            print(f"  [{seed}] update {u+1}/{updates}", flush=True)
    return model


def metrics_battery(rows, seg_steps):
    """Selection metrics from fair-eval segment rows (net, not reward)."""
    ret = np.array([r["model_ret"] for r in rows]) * 100
    alpha = np.array([r["alpha"] for r in rows]) * 100
    dd = np.array([r["dd"] for r in rows]) * 100
    tr = np.array([r["trades"] for r in rows], dtype=np.float64)
    downside = ret[ret < 0]
    dstd = downside.std() if len(downside) > 1 else 0.0
    return {
        "net_ret_mean_pct": float(ret.mean()),
        "alpha_mean_pct": float(alpha.mean()),
        "alpha_t": float(alpha.mean() / (alpha.std() / np.sqrt(len(alpha)))
                        if len(alpha) > 2 and alpha.std() > 0 else 0.0),
        "beat_buyhold": float((alpha > 0).mean()),
        "sharpe_seg": float(ret.mean() / ret.std()) if ret.std() > 0 else 0.0,
        "sortino_seg": float(ret.mean() / dstd) if dstd > 0 else 0.0,
        "calmar_seg": float(ret.mean() / abs(dd.mean())) if abs(dd.mean()) > 1e-9 else 0.0,
        "maxdd_mean_pct": float(dd.mean()),
        "purity": float(np.mean([r["purity"] for r in rows])),
        "turnover_per_day": float(tr.mean() / (seg_steps / 24.0)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config/default.json")
    p.add_argument("--variant", required=True, choices=list(VARIANTS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--updates", type=int, default=150)
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--tag", default="exp")
    p.add_argument("--eval-segments", type=int, default=2)
    a = p.parse_args()
    base_cfg = json.load(open(a.config))
    cfg = variant_cfg(base_cfg, a.variant)
    device = torch.device("cpu")
    ds = AssetDataset(cfg["processed_dir"], "train", cfg["window"])
    val_ds = AssetDataset(cfg["processed_dir"], "validation", cfg["window"])
    t0 = time.time()
    model = train_small(cfg, ds, device, a.seed, a.updates, a.num_envs)
    train_min = (time.time() - t0) / 60
    # fixed validation battery (seed fixed at 1234 for ALL variants/seeds)
    res = fair_eval.run_segments(model, val_ds.assets, cfg, device,
                                 seg_steps=cfg["rollout_steps"],
                                 per_asset=a.eval_segments, seed=1234,
                                 batch_size=16)
    m = metrics_battery(res["segments"], cfg["rollout_steps"])
    m.update({"variant": a.variant, "seed": a.seed, "updates": a.updates,
              "train_minutes": round(train_min, 1)})
    print(json.dumps(m, indent=2))
    os.makedirs("logs/reward_exp", exist_ok=True)
    out = f"logs/reward_exp/{a.tag}_v{a.variant}_s{a.seed}.json"
    json.dump({"metrics": m, "per_asset": res["per_asset"]}, open(out, "w"),
              indent=2)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
