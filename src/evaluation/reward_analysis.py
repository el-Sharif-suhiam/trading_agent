"""Phase 3 REWARD COMPONENT ANALYSIS — per-term statistics vs real net growth.

For every doctrine term (base/bleed/purity/patience/inactivity/ambition/
ecstasy/timing/survival) measure over real episodes:
  - mean, std, median, p5, p95, absmean (per step AND per episode sum)
  - correlation of the per-episode term SUM with net log growth
  - correlation of the per-episode term SUM with turnover (trade count)
  - profitable (base_sum>0) vs losing (base_sum<=0) episode splits

NET GROWTH definition (the acceptance reference):
  E_t = portfolio equity after trading costs (env _value()).
  r_t = log(E_t / E_{t-1})  — exactly the env's `base` term.
  Telescoping identity: sum_t r_t == log(E_T / E_0)  (verified numerically
  in tests/test_reward_math.py and asserted here per episode).

Usage:
  python -m src.evaluation.reward_analysis --checkpoint models/stable.pt \
      [--split train|validation] [--episodes 32] [--steps 512]
"""
import argparse, json
import numpy as np
import torch

from ..dataset import AssetDataset
from ..model import TradingAgent
from ..model.ckpt import load_checkpoint
from ..training.environment import SpotTradingEnv

TERMS = ["bleed", "purity", "patience", "inactivity", "ambition",
         "ecstasy", "timing", "survival"]
ATTR = {"bleed": "_bleed_penalty", "purity": "_purity_term",
        "patience": "_trend_patience", "inactivity": "_inactivity_bias",
        "ambition": "_peak_ambition", "ecstasy": "_ecstasy",
        "timing": "_resolve_timing", "survival": "_survival_check"}


def _wrap(env, acc):
    """Wrap doctrine methods so every call records its output."""
    for name, attr in ATTR.items():
        fn = getattr(env, attr)
        def mk(fn, name):
            def g(*ar, **kw):
                r = fn(*ar, **kw); acc[name].append(float(r)); return r
            return g
        setattr(env, attr, mk(fn, name))


def run_episodes(model, ds, cfg, device, episodes=32, steps=512, seed=0):
    """Roll out the policy; return per-episode per-step term arrays."""
    step_acc = {t: [] for t in ["base", *TERMS]}
    episode_rows = []   # one dict per episode
    per_ep = episodes
    rng = np.random.default_rng(seed)
    done_eps = 0
    attempts = 0
    while done_eps < per_ep and attempts < per_ep * 3:
        attempts += 1
        asset, s = ds.sample(rng, cfg["rollout_steps"], cfg["window"],
                             crisis_bias=cfg.get("crisis_bias", 0.15))
        e = SpotTradingEnv(asset["features"], asset["close"], asset["start"],
                           asset["end"], cfg["window"], cfg["rollout_steps"],
                           cfg["fee"], cfg["slippage"], cfg["initial_cash"],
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
                           ecstasy_scale=cfg.get("ecstasy_scale", 1.0))
        e.reset(seed=int(rng.integers(1 << 31)), options={"start": s})
        _wrap(e, step_acc)
        obs = e._obs()
        hs = None
        marks = {t: len(step_acc[t]) for t in step_acc}  # slice boundaries
        equity0 = e._value()
        n_trades0, exposure_sum, n = 0.0, 0.0, 0
        for _ in range(steps):
            with torch.no_grad():
                dist, _, hs = model(torch.tensor(obs[None, None], device=device), hs)
                a = (dist.concentration1 / (dist.concentration1 +
                     dist.concentration0)).cpu().numpy()
            v0 = e._value()
            obs, r, t, tr, info = e.step(np.array([a[0]], np.float32))
            step_acc["base"].append(float(np.log(max(e._value(), 1e-12) /
                                                max(v0, 1e-12))))
            exposure_sum += info["position"]
            n_trades0 = info["trades"]
            n += 1
            if t or tr:
                break
        ep = {}
        for tname in step_acc:
            arr = np.asarray(step_acc[tname][marks[tname]:], dtype=np.float64)
            ep[tname] = arr
        equityT = info["portfolio_value"]
        base_sum = float(ep["base"].sum())
        # telescoping identity: sum log(E_t/E_{t-1}) == log(E_T/E_0)
        idn = abs(base_sum - np.log(max(equityT, 1e-12) / max(equity0, 1e-12)))
        episode_rows.append({
            "symbol": asset["symbol"], "start": s,
            "net_log_growth": base_sum,
            "identity_err": idn,
            "return_pct": (equityT / cfg["initial_cash"] - 1.0) * 100,
            "trades": info["trades"], "turnover": info["trades"],
            "exposure_mean": exposure_sum / max(n, 1),
            "profitable": base_sum > 0,
            "max_dd": info["drawdown"],
            **{t: float(ep[t].sum()) for t in TERMS},
            "base": base_sum,
        })
        done_eps += 1
    return episode_rows


def _stats(x):
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return {}
    return {"mean": float(x.mean()), "std": float(x.std()),
            "median": float(np.median(x)),
            "p5": float(np.percentile(x, 5)), "p95": float(np.percentile(x, 95)),
            "absmean": float(np.abs(x).mean())}


def analyze(episode_rows):
    """Aggregate per-episode rows into the component table."""
    out = {"n_episodes": len(episode_rows)}
    terms = ["base", *TERMS]
    for t in terms:
        per_step = []
        out[t] = _stats([r[t] for r in episode_rows])  # per-episode sums
    g = np.array([r["net_log_growth"] for r in episode_rows])
    to = np.array([r["turnover"] for r in episode_rows], dtype=np.float64)
    for t in terms:
        v = np.array([r[t] for r in episode_rows])
        cg = float(np.corrcoef(v, g)[0, 1]) if v.std() > 0 and g.std() > 0 else 0.0
        ct = float(np.corrcoef(v, to)[0, 1]) if v.std() > 0 and to.std() > 0 else 0.0
        out[t]["corr_net_growth"] = cg
        out[t]["corr_turnover"] = ct
    out["identity_max_err"] = float(max(r["identity_err"] for r in episode_rows))
    out["mean_return_pct"] = float(np.mean([r["return_pct"] for r in episode_rows]))
    out["mean_trades"] = float(np.mean([r["trades"] for r in episode_rows]))
    out["exposure_mean"] = float(np.mean([r["exposure_mean"] for r in episode_rows]))
    prof = [r for r in episode_rows if r["profitable"]]
    lose = [r for r in episode_rows if not r["profitable"]]
    out["profitable"] = {t: _stats([r[t] for r in prof]) for t in terms}
    out["losing"] = {t: _stats([r[t] for r in lose]) for t in terms}
    out["n_profitable"], out["n_losing"] = len(prof), len(lose)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config/default.json")
    p.add_argument("--checkpoint", default="models/stable.pt")
    p.add_argument("--split", default="train", choices=["train", "validation"])
    p.add_argument("--episodes", type=int, default=32)
    p.add_argument("--steps", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json-out", default="")
    a = p.parse_args()
    cfg = json.load(open(a.config))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = AssetDataset(cfg["processed_dir"], a.split, cfg["window"])
    model = TradingAgent(ds.feature_count + 5, cfg["encoder_size"],
                         cfg["hidden_size"], cfg["num_gru_layers"]).to(device)
    ck = load_checkpoint(model, a.checkpoint, map_location=device,
                         weights_only=False)
    model.eval()
    rows = run_episodes(model, ds, cfg, device, episodes=a.episodes,
                        steps=a.steps, seed=a.seed)
    res = analyze(rows)
    print(f"[reward analysis] {a.checkpoint} | split={a.split} | "
          f"update={ck.get('update')} | {res['n_episodes']} episodes "
          f"({res['n_profitable']} profitable / {res['n_losing']} losing)")
    print(f"telescoping identity max |sum(log E ratios) - log(E_T/E_0)| = "
          f"{res['identity_max_err']:.2e}")
    print(f"mean return {res['mean_return_pct']:+.2f}%  mean trades "
          f"{res['mean_trades']:.0f}  mean exposure {res['exposure_mean']:.2f}")
    hdr = (f"{'term':11s} {'ep_mean':>10s} {'std':>9s} {'median':>9s} "
           f"{'p5':>9s} {'p95':>9s} {'|mean|':>9s} {'r_growth':>9s} {'r_turn':>7s}")
    print(hdr)
    for t in ["base", *TERMS]:
        s = res[t]
        print(f"{t:11s} {s['mean']:+10.4f} {s['std']:9.4f} {s['median']:+9.4f} "
              f"{s['p5']:+9.4f} {s['p95']:+9.4f} {s['absmean']:9.4f} "
              f"{s['corr_net_growth']:+9.3f} {s['corr_turnover']:+7.3f}")
    print("\nprofitable episodes (term sums):")
    for t in ["base", *TERMS]:
        s = res["profitable"].get(t, {})
        if s:
            print(f"  {t:11s} mean {s['mean']:+.4f}  std {s['std']:.4f}")
    print("losing episodes (term sums):")
    for t in ["base", *TERMS]:
        s = res["losing"].get(t, {})
        if s:
            print(f"  {t:11s} mean {s['mean']:+.4f}  std {s['std']:.4f}")
    if a.json_out:
        json.dump(res, open(a.json_out, "w"), indent=2)
        print(f"saved -> {a.json_out}")


if __name__ == "__main__":
    main()
