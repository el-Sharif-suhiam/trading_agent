"""W3 REWARD AUDIT — is money the dominant signal, or are shaping terms?

Decomposes the per-step reward of the CURRENT policy into its doctrine
component list (base / bleed / purity / patience / inactivity(cash_drag) /
ambition / ecstasy / timing / survival) over a real rollout from the train
dataset with the given checkpoint.

This is the permanent guard against the measured root cause of the stale
training: the bleed penalty used to carry ~22x the variance of the money
term (−0.138/step vs money std 0.0074), so PPO optimized drawdown-avoidance
instead of profit. Config recalibration (bleed 0.35→0.004, cash_drag 0.002,
timing ×0.25) must flip that — verify here every time a coefficient moves.

Exit code 0 when money dominates, 1 otherwise (CI-friendly).

Usage: python -m src.evaluation.reward_audit [--checkpoint models/latest.pt]
"""
import argparse, json, sys
import numpy as np
import torch

from ..dataset import AssetDataset
from ..model import TradingAgent
from ..model.ckpt import load_checkpoint
from ..training.environment import SpotTradingEnv


# ---------- C-diagnostics: correlation helpers (additive, no gate changes) --

def pearson(x, y):
    """Pearson correlation of two equal-length series; NaN when either has
    zero variance (a constant component has no defined correlation)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 2 or y.size < 2 or x.size != y.size:
        return float("nan")
    xs, ys = x.std(), y.std()
    if xs < 1e-15 or ys < 1e-15:
        return float("nan")
    xm, ym = x - x.mean(), y - y.mean()
    return float(np.clip((xm * ym).mean() / (xs * ys), -1.0, 1.0))


def spearman(x, y):
    """Spearman rank correlation; NaN when either series has zero variance
    in VALUES (all-equal ranks make the correlation undefined)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 2 or y.size < 2 or x.size != y.size:
        return float("nan")
    # constant series have no ranking information
    if x.std() < 1e-15 or y.std() < 1e-15:
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    return pearson(rx, ry)


# relative-std threshold for the suspicious flag (large relative to money)
SUSPICIOUS_STD_RATIO = 0.5      # component std >= 50% of money std
SUSPICIOUS_ABS_CORR = 0.15      # but |corr| with money < 0.15


def suspicious_components(component_stats, comp_money_corr, money_std):
    """Flag components that can dominate learning WITHOUT trading signal:
    std >= SUSPICIOUS_STD_RATIO * money_std while |corr(component, money)|
    < SUSPICIOUS_ABS_CORR. This is the W-era pathology (bleed carried 22x
    money variance) expressed per component. Zero-variance components are
    never suspicious. Returns list of {name, std_ratio, abs_corr, reason}."""
    out = []
    for name, cs in component_stats.items():
        c = comp_money_corr.get(name, float("nan"))
        if not np.isfinite(c):
            # zero-variance (or otherwise uncorrelatable) components cannot
            # dominate gradient signal — they are constant drips at worst,
            # and the mean-bias gate already covers those.
            continue
        ratio = cs["std"] / (money_std + 1e-30)
        if ratio >= SUSPICIOUS_STD_RATIO and abs(c) < SUSPICIOUS_ABS_CORR:
            out.append({"name": name, "std_ratio": float(ratio),
                        "abs_corr": float(abs(c)),
                        "reason": f"std={ratio:.2f}x money but |corr|={abs(c):.3f}"})
    return out


def episode_totals(episodes):
    """Aggregate episode-level accounting into diagnostics totals.

    Each episode dict: {reward_sum, v0, v1, fees, slippage, trades,
    exposure_sum, steps, gross_gain, gross_loss, max_drawdown}.
    Returns the additive diagnostics block (money PnL split, costs,
    turnover, exposure, drawdown, correlation between per-step total reward
    and the money term)."""
    if not episodes:
        return {}
    n = len(episodes)
    tot_reward = sum(e["reward_sum"] for e in episodes)
    net_ret = sum(e["v1"] / e["v0"] - 1.0 for e in episodes) / n
    realized = sum(e["gross_gain"] - e["gross_loss"] for e in episodes)
    # unrealized = (final equity) - (initial equity) - realized PnL
    # (all in dollars, aggregated over episodes; includes fee/slip costs)
    total_v0 = sum(e["v0"] for e in episodes)
    total_v1 = sum(e["v1"] for e in episodes)
    unrealized = (total_v1 - total_v0) - realized
    fees = sum(e["fees"] for e in episodes)
    slip = sum(e["slippage"] for e in episodes)
    trades = sum(e["trades"] for e in episodes)
    # turnover: traded notional / initial equity; notional = fees / fee_rate
    turnover = sum(e["turnover"] for e in episodes) / n
    exposure = sum(e["exposure_sum"] / max(e["steps"], 1) for e in episodes) / n
    mdd = min(e["max_drawdown"] for e in episodes)
    return {
        "n_episodes": int(n),
        "total_reward": float(tot_reward),
        "total_reward_per_step": float(tot_reward / max(sum(e["steps"] for e in episodes), 1)),
        "net_return_mean": float(net_ret),
        "realized_pnl": float(realized),
        "unrealized_pnl": float(unrealized),
        "fees_total": float(fees),
        "slippage_total": float(slip),
        "turnover_mean": float(turnover),
        "trades_total": int(trades),
        "exposure_mean": float(exposure),
        "max_drawdown_worst": float(mdd),
    }


def audit(model, cfg, train_ds, device, n_envs=16, steps=256):
    """Roll out the current policy on sampled train episodes; log every
    doctrine term per step via wrapped env methods. Returns dict of stats."""
    envs = []
    for k in range(n_envs):
        rng = np.random.default_rng(1000 + k)
        asset, s = train_ds.sample(rng, cfg["rollout_steps"], cfg["window"],
                                   crisis_bias=cfg.get("crisis_bias", 0.15))
        e = SpotTradingEnv(asset["features"], asset["close"], asset["start"], asset["end"],
                           cfg["window"], cfg["rollout_steps"], cfg["fee"], cfg["slippage"],
                           cfg["initial_cash"],
                           bleed_start=cfg.get("bleed_start", .012), bleed_max=cfg.get("bleed_max", .05),
                           bleed_penalty=cfg.get("bleed_penalty", .004),
                           purity_coef=cfg.get("purity_coef", .25),
                           trend_patience_coef=cfg.get("trend_patience_coef", .15),
                           ecstasy_cap=cfg.get("ecstasy_cap", .2),
                           timing_horizon=cfg.get("timing_horizon", 8),
                           survival_bonus=cfg.get("survival_bonus", .3),
                           peak_ambition_coef=cfg.get("peak_ambition_coef", .5),
                           obs_noise=cfg.get("obs_noise", 0.0),
                           obs_dropout=cfg.get("obs_dropout", 0.0),
                           cash_drag=cfg.get("cash_drag", 0.0),
                           timing_scale=cfg.get("timing_scale", 1.0),
                           ecstasy_scale=cfg.get("ecstasy_scale", 1.0))
        e.reset(seed=1, options={"start": s})
        envs.append(e)
    TERM = {"bleed": "_bleed_penalty", "purity": "_purity_term",
            "patience": "_trend_patience", "inactivity": "_inactivity_bias",
            "ambition": "_peak_ambition", "ecstasy": "_ecstasy",
            "timing": "_resolve_timing", "survival": "_survival_check"}
    ACC = {k: [] for k in ["base", *TERM]}
    for e in envs:  # wrap methods to record their per-step outputs
        for name, attr in TERM.items():
            fn = getattr(e, attr)
            def mk(fn, name):
                def g(*ar, **kw):
                    r = fn(*ar, **kw); ACC[name].append(r); return r
                return g
            setattr(e, attr, mk(fn, name))
    obs = np.stack([e._obs() for e in envs])
    hs = None
    done = [False] * n_envs
    # C-diagnostics accumulators (additive): per-step total reward + per-episode
    # accounting records. ACC["base"] already holds the per-step money series.
    STEP_TOTAL = []          # the env's returned reward, one per env-step
    EPISODES = []            # per-episode totals for episode_totals()
    reward_sum = [0.0] * n_envs
    exposure_sum = [0.0] * n_envs
    for _loop in range(steps):
        with torch.no_grad():
            dist, _, hs = model(torch.tensor(obs[:, None], device=device), hs)
            acts_arr = (dist.concentration1 / (dist.concentration1 + dist.concentration0)).cpu().numpy()
            # flatten (n,1) -> (n,) so acts_arr[j] is a scalar, not a 1-D array
            if acts_arr.ndim == 2 and acts_arr.shape[1] == 1:
                acts_arr = acts_arr[:, 0]
        nxt = []; any_left = False
        for j, e in enumerate(envs):
            if done[j]:
                continue
            v0 = e._value()
            no, r, t, tr, info = e.step(np.array([float(acts_arr[j])], np.float32))
            v1 = e._value()
            STEP_TOTAL.append(float(r))
            reward_sum[j] += float(r)
            exposure_sum[j] += float(info["position"])
            ACC["base"].append(np.log(max(v1, 1e-12) / max(v0, 1e-12)))
            if t or tr:
                done[j] = True
                fee = float(cfg.get("fee", 0.0))
                EPISODES.append({
                    "reward_sum": reward_sum[j],
                    "v0": float(e.initial_cash), "v1": float(info["portfolio_value"]),
                    "fees": float(info["fees"]), "slippage": float(e.slippage_paid),
                    "trades": int(info["trades"]),
                    "exposure_sum": exposure_sum[j],
                    "steps": int(e.steps),
                    "gross_gain": float(info.get("gross_gain", 0.0)),
                    "gross_loss": float(info.get("gross_loss", 0.0)),
                    "max_drawdown": float(info["drawdown"]),
                    "turnover": float(info["fees"]) / fee / e.initial_cash if fee > 0 else 0.0,
                })
            else:
                nxt.append(no); any_left = True
        if not any_left:
            break
        obs = np.stack(nxt)
        if hs is not None:
            live = np.array([j for j in range(n_envs) if not done[j]])
            if isinstance(hs, tuple):
                st, rc = hs; hs = (st[:, live], rc[live])
            else:
                hs = hs[:, live]
    stats = {}
    for k, v in ACC.items():
        v = np.array(v, dtype=np.float64)
        stats[k] = {"mean": float(v.mean()), "std": float(v.std()),
                    "absmean": float(np.abs(v).mean())}
    total_std = np.sqrt(sum(stats[k]["std"] ** 2 for k in stats if k != "base"))
    money = stats["base"]
    # phase-3 addition: the std-only gate misses DETERMINISTIC drips
    # (constant-mean terms have ~0 std but large episode sums — e.g. the
    # old ecstasy/timing drips paid +0.56/episode in LOSING episodes while
    # passing this gate). The mean-bias share exposes them.
    shaped_mean = sum(abs(stats[k]["mean"]) for k in stats
                      if k not in ("base", "_summary"))
    money_mean = abs(money["mean"])
    drip_share = shaped_mean / (shaped_mean + money_mean + 1e-30)
    stats["_summary"] = {
        "money_std_share": float(money["std"] ** 2 / (money["std"] ** 2 + total_std ** 2 + 1e-30)),
        "shaped_mean_share": float(drip_share),
        "dominance_ok": bool(all(money["std"] >= 2.0 * stats[k]["std"] for k in stats
                                 if k not in ("base", "_summary"))
                             and drip_share <= 0.5)}
    # ---------- C-diagnostics (ADDITIVE — computed always, printed with
    # --diagnostics only; existing keys/gates are untouched) ----------
    money_series = np.array(ACC["base"], dtype=np.float64)
    total_series = np.array(STEP_TOTAL, dtype=np.float64)
    comp_corr = {}
    comp_spear = {}
    for k in ACC:
        if k == "base":
            continue
        comp_corr[k] = pearson(ACC[k], money_series)
        comp_spear[k] = spearman(ACC[k], money_series)
    diag = {
        "reward_money_pearson": pearson(total_series, money_series),
        "reward_money_spearman": spearman(total_series, money_series),
        "component_money_pearson": comp_corr,
        "component_money_spearman": comp_spear,
        "episode_totals": episode_totals(EPISODES),
        "suspicious": suspicious_components(
            {k: stats[k] for k in ACC if k != "base"}, comp_corr,
            money["std"]),
    }
    stats["_diagnostics"] = diag
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config/default.json")
    p.add_argument("--checkpoint", default="models/latest.pt")
    p.add_argument("--diagnostics", action="store_true",
                   help="additionally print episode totals, correlations and "
                        "the suspicious-component report (additive C-diagnostics)")
    a = p.parse_args()
    cfg = json.load(open(a.config))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = AssetDataset(cfg["processed_dir"], "train", cfg["window"])
    model = TradingAgent(ds.feature_count + 5, cfg["encoder_size"], cfg["hidden_size"],
                         cfg["num_gru_layers"]).to(device)
    ck = load_checkpoint(model, a.checkpoint, map_location=device, weights_only=False)
    model.eval()
    st = audit(model, cfg, ds, device,
               n_envs=cfg["num_envs"], steps=min(cfg["rollout_steps"], 512))
    print(f"[reward audit] {a.checkpoint} | update={ck.get('update')}")
    print(f"{'term':11s} {'mean/step':>12s} {'std':>10s} {'abs mean':>10s}")
    for k, v in st.items():
        if not isinstance(v, dict) or k in ("_summary", "_diagnostics"):
            continue
        print(f"{k:11s} {v['mean']:+12.6f} {v['std']:10.6f} {v['absmean']:10.6f}")
    s = st["_summary"]
    print(f"\nmoney-term variance share: {s['money_std_share']*100:.1f}%")
    print(f"shaped mean-bias share: {s['shaped_mean_share']*100:.1f}% "
          f"(>50% = drips dominate the mean — phase-3 gate)")
    print(f"dominance check (money std >= 2x every non-money term AND "
          f"mean-bias <= 50%): {'PASS' if s['dominance_ok'] else 'FAIL'}")
    if a.diagnostics:
        d = st["_diagnostics"]
        ep = d.get("episode_totals") or {}
        print("\n--- episode diagnostics (additive) ---")
        print(f"episodes completed:      {ep.get('n_episodes', 0)}")
        print(f"total episode reward:    {ep.get('total_reward', 0.0):+.6f}")
        print(f"reward / step:           {ep.get('total_reward_per_step', 0.0):+.6f}")
        print(f"net return (mean):       {ep.get('net_return_mean', 0.0)*100:+.4f}%")
        print(f"realized PnL (all eps):  {ep.get('realized_pnl', 0.0):+.2f}")
        print(f"unrealized PnL (all):    {ep.get('unrealized_pnl', 0.0):+.2f}")
        print(f"fees total:              {ep.get('fees_total', 0.0):.4f}")
        print(f"slippage total:          {ep.get('slippage_total', 0.0):.4f}")
        print(f"turnover (mean /ep):     {ep.get('turnover_mean', 0.0):.4f}x equity")
        print(f"trades total:            {ep.get('trades_total', 0)}")
        print(f"exposure (mean):         {ep.get('exposure_mean', 0.0)*100:.1f}%")
        print(f"max drawdown (worst):    {ep.get('max_drawdown_worst', 0.0)*100:.2f}%")
        print(f"\ncorr(total reward, money): pearson={d['reward_money_pearson']:+.4f} "
              f"spearman={d['reward_money_spearman']:+.4f}")
        print(f"{'term':11s} {'pearson':>9s} {'spearman':>9s} {'std/money':>10s}")
        for k in sorted(d["component_money_pearson"]):
            pc = d["component_money_pearson"][k]
            sc = d["component_money_spearman"][k]
            ratio = st[k]["std"] / (st["base"]["std"] + 1e-30)
            pcs = f"{pc:+9.4f}" if np.isfinite(pc) else "      nan"
            scs = f"{sc:+9.4f}" if np.isfinite(sc) else "      nan"
            print(f"{k:11s} {pcs} {scs} {ratio:10.3f}")
        if d["suspicious"]:
            print("\nSUSPICIOUS components (large std vs money, near-zero corr):")
            for w in d["suspicious"]:
                print(f"  ! {w['name']}: {w['reason']}")
        else:
            print("\nno suspicious components (none has large std with "
                  "near-zero money correlation)")
    sys.exit(0 if s["dominance_ok"] else 1)


if __name__ == "__main__":
    main()
