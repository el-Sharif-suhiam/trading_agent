"""ADVANTAGE DECOMPOSITION — the definitive test of whether the shaped
doctrine terms redirect PPO optimization away from money.

Rationale: GAE advantages are LINEAR in the per-step rewards, so
    adv_full = sum_k adv_k   (adv_k = GAE computed from component k alone)
exactly. The policy gradient is E[grad log pi * A], so what matters for
"incentive dominance" is the advantage VARIANCE each component carries and
the DIRECTION its signal points relative to the money term:

  - var share of each component's advantage (does it carry gradient signal?)
  - corr(adv_k, adv_money) (is its signal aligned or perverse?)
  - cosine(adv_full, adv_money) (how much do the drips ROTATE the objective?)
  - cosine(adv_full_minus_k, adv_full) (what does removing term k change?)

If cosine(adv_full, adv_money) ~ 1.0 the drips are cosmetic for learning and
the mean-bias share warning is a metric artifact (rectified one-sided terms
have nonzero means by construction; a frozen policy would PASS the gate —
the gate punishes the active policy and praises the frozen one).
If the cosine is low, the drips genuinely redirect learning.

Usage: python -m src.evaluation.advantage_decomposition [--checkpoint ...]
CPU-only by default; ~2 minutes.
"""
import argparse, json
import numpy as np
import torch

from ..dataset import AssetDataset
from ..model import TradingAgent
from ..model.ckpt import load_checkpoint
from ..training.environment import SpotTradingEnv


def gae(rewards, values, last_value, gamma, lam, nonterm=None):
    """Replicates ppo.py's advantage recursion exactly (env-major)."""
    N, T = rewards.shape
    adv = np.zeros((N, T), dtype=np.float64)
    g = np.zeros(N, dtype=np.float64)
    nv = np.full(N, last_value, dtype=np.float64)
    nt = np.ones((N, T), dtype=np.float64) if nonterm is None else nonterm
    for t in reversed(range(T)):
        delta = rewards[:, t] + gamma * nv * nt[:, t] - values[:, t]
        g = delta + gamma * lam * nt[:, t] * g
        adv[:, t] = g
        nv = values[:, t]
    return adv


def cosine(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-30 or nb < 1e-30:
        return float("nan")
    return float(a @ b / (na * nb))


def run(cfg, ckpt_path, device, n_envs=16, steps=512, seed0=1000):
    ds = AssetDataset(cfg["processed_dir"], "train", cfg["window"])
    model = TradingAgent(ds.feature_count + 5, cfg["encoder_size"],
                         cfg["hidden_size"], cfg["num_gru_layers"]).to(device)
    load_checkpoint(model, ckpt_path, map_location=device, weights_only=False)
    model.eval()

    envs = []
    for k in range(n_envs):
        rng = np.random.default_rng(seed0 + k)
        asset, s = ds.sample(rng, cfg["rollout_steps"], cfg["window"],
                             crisis_bias=cfg.get("crisis_bias", 0.15))
        e = SpotTradingEnv(asset["features"], asset["close"], asset["start"],
                           asset["end"], cfg["window"], steps,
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
        e.reset(seed=1, options={"start": s})
        envs.append(e)

    TERM = {"bleed": "_bleed_penalty", "purity": "_purity_term",
            "patience": "_trend_patience", "inactivity": "_inactivity_bias",
            "ambition": "_peak_ambition", "ecstasy": "_ecstasy",
            "timing": "_resolve_timing", "survival": "_survival_check"}
    ACC = {k: [] for k in ["base", *TERM]}
    for e in envs:
        for name, attr in TERM.items():
            fn = getattr(e, attr)
            def mk(fn, name):
                def g(*ar, **kw):
                    r = fn(*ar, **kw); ACC[name].append(r); return r
                return g
            setattr(e, attr, mk(fn, name))

    gamma, lam = cfg["gamma"], cfg["gae_lambda"]
    obs = np.stack([e._obs() for e in envs])
    hs = None
    C = {k: np.zeros((n_envs, steps)) for k in ACC}   # per-step component series
    values = np.zeros((n_envs, steps))
    alive = list(range(n_envs))
    for t in range(steps):
        with torch.no_grad():
            dist, v, hs = model(torch.tensor(obs[:, None], device=device), hs)
            a = (dist.concentration1 / (dist.concentration1 + dist.concentration0))
            a = a.cpu().numpy().ravel()
            v = v.cpu().numpy().ravel()
        nxt = []
        for j, e in enumerate(envs):
            v0 = e._value()
            no, r, term, trunc, info = e.step(np.array([float(a[j])], np.float32))
            v1 = e._value()
            values[j, t] = float(v[j])
            C["base"][j, t] = float(np.log(max(v1, 1e-12) / max(v0, 1e-12)))
            for k in TERM:
                C[k][j, t] = float(ACC[k][-1])
            if term or trunc:
                alive.remove(j)
            else:
                nxt.append(no)
        if not alive:
            break
        obs = np.stack(nxt)
        live = np.array(alive)
        if isinstance(hs, tuple):
            st, rc = hs; hs = (st[:, live], rc[live])
        else:
            hs = hs[:, live]

    # value targets for GAE bootstrap: use the model's value of the last obs
    with torch.no_grad():
        _, v_last, _ = model(torch.tensor(obs[:, None], device=device), None)
    last_v = float(np.mean(v_last.cpu().numpy()))
    # NOTE: some envs died early — pad their remaining steps with 0 reward and
    # hold their last value (nonterm=0 from the death step onward)
    nonterm = np.ones((n_envs, steps))
    for j in range(n_envs):
        died = next((t for t in range(steps)
                     if t > 0 and abs(C["base"][j, t]) == 0.0 and
                     (C["base"][j, t] == 0.0 and values[j, t] == 0.0)), None)
        # simpler: envs that died have zero value rows after death
        dead = np.flatnonzero(values[j] == 0.0)
        if len(dead):
            nonterm[j, dead] = 0.0
            values[j, dead] = values[j, dead[0] - 1] if dead[0] > 0 else cfg["initial_cash"]
            C["base"][j, dead] = 0.0
            for k in TERM:
                C[k][j, dead] = 0.0

    comps = ["base", *TERM]
    advs_raw = {k: gae(C[k], values, last_v, gamma, lam, nonterm) for k in comps}
    # GAE is AFFINE in rewards: A(r) = A(0) + L(r) — the bootstrap+baseline
    # constant A(0) = gae(zeros) enters every component. Center each component
    # by A(0) so that sum_k centered == full-centered EXACTLY.
    adv_zero = gae(np.zeros_like(C["base"]), values, last_v, gamma, lam, nonterm)
    advs = {k: advs_raw[k] - adv_zero for k in comps}
    adv_full = sum(advs.values())
    direct = gae(sum(C[k] for k in comps), values, last_v, gamma, lam, nonterm) - adv_zero
    assert np.allclose(adv_full, direct, atol=1e-9), \
        f"affine-consistency check failed: {np.abs(adv_full - direct).max()}"
    # sanity: affine identity A(r1)+A(r2) = A(r1+r2) + A(0)
    assert np.allclose(sum(advs_raw.values()),
                       gae(sum(C[k] for k in comps), values, last_v,
                           gamma, lam, nonterm) + (len(comps) - 1) * adv_zero,
                       atol=1e-9), "affine identity failed"
    advs_raw.clear()

    money = advs["base"]
    total_var = float(np.var(adv_full))
    print(f"=== advantage decomposition | {ckpt_path} | "
          f"{n_envs} envs x {steps} steps (CPU, no obs-noise) ===")
    print(f"linearity check: PASSED (affine-consistent: sum(adv_k - A0) == adv_full - A0, 1e-9)")
    print(f"{'term':11s} {'adv_var_share':>14s} {'corr(adv_k,money)':>18s} "
          f"{'std_ratio':>10s} {'mean/step':>11s}")
    for k in comps:
        av = float(np.var(advs[k]))
        share = av / (av + sum(float(np.var(advs[x])) for x in comps if x != "base") + 1e-30)
        c = cosine(advs[k], money) if k != "base" else 1.0
        m = float(C[k].mean())
        print(f"{k:11s} {share:13.1%} {c:+18.4f} "
              f"{np.sqrt(av)/ (np.sqrt(float(np.var(money)))+1e-30):10.3f} {m:+11.6f}")
    print(f"\ncosine(adv_full, adv_money_only) = {cosine(adv_full, money):+.4f}")
    print(f"var(adv_full) vs var(adv_money):  {total_var:.3e} vs {float(np.var(money)):.3e} "
          f"(ratio {total_var/(float(np.var(money))+1e-30):.2f}x)")
    print("removal impact — cosine(adv_full_minus_k, adv_full):")
    for k in TERM:
        rest = sum(advs[x] for x in comps if x != k)
        print(f"  drop {k:10s}: {cosine(rest, adv_full):+.4f}")
    # the counterfactual the mean-bias gate implies: money-only training
    print(f"\ncounterfactual (money-only advantages, drips zeroed): "
          f"cosine vs full = {cosine(money, adv_full):+.4f}")
    # the frozen-policy thought experiment: a policy in cash forever has
    # money_mean=0 AND all drips=0 -> drip_share=0/(0+0)=0 -> the mean-bias
    # gate PASSES the frozen policy and FAILS the active one.
    return {"adv_var_share": {k: float(np.var(advs[k])) / (total_var + 1e-30)
                              for k in comps},
            "cos_full_money": cosine(adv_full, money),
            "corr_adv_money": {k: float(np.corrcoef(advs[k].ravel(),
                                                    money.ravel())[0, 1])
                               for k in comps if k != "base"}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config/default.json")
    p.add_argument("--checkpoint", default="models/latest.pt")
    p.add_argument("--n-envs", type=int, default=16)
    p.add_argument("--steps", type=int, default=512)
    a = p.parse_args()
    cfg = json.load(open(a.config))
    device = torch.device("cpu")   # CPU-only per task rules
    run(cfg, a.checkpoint, device, n_envs=a.n_envs, steps=a.steps)


if __name__ == "__main__":
    main()
