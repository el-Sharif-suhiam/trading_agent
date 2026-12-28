"""FAIR evaluation: episodes shaped exactly like training.

Why this module exists (measured, not assumed): the old validation ran ONE
continuous ~8,000-step episode per asset with the GRU hidden state carried
for a year, while training is 512-step episodes with a reset hidden state.
`best`/`stable` were therefore graded on a distribution the model never
trains on.

Fair protocol:
  - N segments of `seg_steps` (default = rollout_steps = 512) per asset
  - same start margin as training (weekly frame needs 168*8 = 1344 candles)
  - reset from cash, like every training episode
  - alpha = model return MINUS buy-and-hold return on the SAME candles
    (raw return only rewards riding a bull market; alpha isolates skill)
  - deterministic given the seed; batch size must not change results
    (hidden-state slicing is tested bit-for-bit across batch sizes)
  - Two segment-placement modes:
      (a) non-overlapping (default, cfg.fair_nonoverlap=True): partition the
          valid range into equal non-overlapping blocks, ONE segment per
          block; fewer blocks than fair_per_asset -> fewer segments, never
          forced overlap.
      (b) legacy random placement (cfg.fair_nonoverlap=False): per_asset
          random starts drawn without replacement — the STARTS are distinct
          but the 512-step spans MAY overlap; kept for comparison only.

Statistical design (asset-level inference):
  - Cluster = ASSET, not segment. Overlapping segments share candles, so
    segment-level t statistics are inflated (clustered dependence).
  - Descriptive (segment-level): mean/median/std alpha, beat-buyhold rate,
    purity, drawdown over individual segments.
  - Inferential (asset-level): per-asset mean alpha, then
    t = mean(asset_alphas) / (std(asset_alphas) / sqrt(n_assets)).
  - Bootstrap CI at the asset level (seeded from cfg seed).
  - ci_reliable=False and ci95=None when n_assets < 5 — never manufacture
    significance from too few clusters.

Hidden-state hygiene: every segment starts from h=None (fresh state) and
finished segments are dropped from the batch together with their hidden
state — segment k+1 NEVER inherits warm state from segment k.
"""

import numpy as np
import torch

from ..training.environment import SpotTradingEnv

MARGIN = 1344  # deepest historical reach of the weekly coarse frame


def _start_margin(window):
    return max(window, 96, 168 * 8) - 1


def sample_starts(assets, cfg, seg_steps, per_asset, seed):
    """Deterministic segment starts per asset (respects eval margin).

    LEGACY overlapped placement (fair_nonoverlap=False): distinct starts,
    but spans may overlap. Kept only for comparison with the corrected
    non-overlapping path."""
    rng = np.random.default_rng(seed)
    jobs = []
    for a in assets:
        margin = max(_start_margin(cfg["window"]), MARGIN)
        # contract §10: NEVER place a segment whose feature rows precede the
        # xgb artifact's information cutoff — training assets carry the OOF
        # warm-up boundary, unseen assets the post-cutoff boundary
        lo = max(a["start"] + margin, a.get("xgb_valid_idx", 0) + margin)
        hi = a["end"] - seg_steps - 1
        if hi <= lo:
            continue
        ks = min(per_asset, hi - lo + 1)
        for s in rng.choice(np.arange(lo, hi + 1), size=ks, replace=False):
            jobs.append((a, int(s)))
    return jobs


def sample_starts_nonoverlap(assets, cfg, seg_steps, per_asset, seed):
    """Non-overlapping placement: partition each asset's valid range into
    equal blocks and place ONE segment per block. Returns jobs plus the
    number of blocks actually available per asset (<= per_asset)."""
    rng = np.random.default_rng(seed)
    jobs = []
    blocks_per_asset = []
    for a in assets:
        margin = max(_start_margin(cfg["window"]), MARGIN)
        # contract §10: honor the xgb artifact cutoff boundary (unseen
        # assets carry the post-cutoff start; training assets the OOF warm-up)
        lo = max(a["start"] + margin, a.get("xgb_valid_idx", 0) + margin)
        hi = a["end"] - seg_steps  # exclusive end of a segment span
        span = hi - lo
        if span <= 0:
            blocks_per_asset.append(0)
            continue
        # equal non-overlapping blocks: at most span // seg_steps of them;
        # integer widths (w >= seg_steps) so a span can NEVER spill into
        # the next block — no linspace rounding edge cases
        n_blocks = min(per_asset, span // seg_steps)
        if n_blocks == 0:
            blocks_per_asset.append(0)
            continue
        w = span // n_blocks  # >= seg_steps by construction
        starts = []
        for k in range(n_blocks):
            s_lo = lo + k * w
            s_hi = lo + (k + 1) * w - seg_steps  # segment must end in-block
            # jitter inside the block so starts are not always block-left
            s = int(rng.integers(s_lo, s_hi + 1)) if s_hi > s_lo else s_lo
            starts.append(s)
        blocks_per_asset.append(len(starts))
        for s in starts:
            jobs.append((a, s))
    return jobs, blocks_per_asset


def count_overlaps(jobs, seg_steps):
    """Number of candle-sharing segment pairs within the same asset."""
    by_sym = {}
    for a, s in jobs:
        by_sym.setdefault(a["symbol"], []).append(s)
    total = 0
    for sym, starts in by_sym.items():
        starts = sorted(starts)
        for i in range(len(starts)):
            for j in range(i + 1, len(starts)):
                if starts[j] < starts[i] + seg_steps:
                    total += 1
    return total


def _run_batched(model, jobs, cfg, device, seg_steps, batch_size, ablate_context=False):
    """Run the segment jobs in batches with a carried hidden state per batch
    (the proven run_batch pattern). Results are batch-size invariant.

    Hidden-state hygiene: `hs` starts as None per batch and finished segments
    are dropped from `active` together with their hidden-state slice, so a
    segment NEVER inherits warm state from a previous segment. Each env also
    resets from cash (initial_cash) — segments are independent episodes."""
    out = []
    B = max(1, batch_size)
    fine = cfg["window"]
    ctx_from = fine + 32  # 24 (4h) + 8 (12h) rows precede the daily block
    fee = cfg["fee"]
    init_cash = cfg["initial_cash"]
    for b0 in range(0, len(jobs), B):
        chunk = jobs[b0:b0 + B]
        envs = []
        for a, s in chunk:
            e = SpotTradingEnv(a["features"], a["close"], s, a["end"], cfg["window"],
                               seg_steps, fee, cfg["slippage"], init_cash)
            e.reset(seed=1, options={"start": s})
            envs.append(e)
        obs = np.stack([e._obs() for e in envs])
        if ablate_context:
            obs = obs.copy()
            obs[:, ctx_from:, :envs[0].features.shape[1]] = 0.0
        hs = None
        active = list(range(len(envs)))
        infos = [None] * len(envs)
        # per-segment exposure/step bookkeeping (updated DURING the episode —
        # the final info dict carries only end-of-episode values)
        invested_steps = [0] * len(envs)
        total_steps = [0] * len(envs)
        while active:
            with torch.no_grad():
                dist, _, hs = model(torch.tensor(obs[:, None], device=device), hs)
                acts = (dist.concentration1 / (dist.concentration1 + dist.concentration0)).cpu().numpy()
            nxt, still = [], []
            for k, j in enumerate(active):
                no, r, t, tr, info = envs[j].step(np.array([acts[k]], np.float32))
                total_steps[j] += 1
                if envs[j].asset > 1e-12:  # nonzero position this step
                    invested_steps[j] += 1
                if t or tr:
                    infos[j] = info
                else:
                    nxt.append(no)
                    still.append(k)
            if nxt:
                obs = np.stack(nxt)
                if ablate_context:
                    obs = obs.copy()
                    obs[:, ctx_from:, :envs[0].features.shape[1]] = 0.0
                if hs is not None and len(still) < len(active):
                    idx = torch.tensor(still, device=device)
                    if isinstance(hs, tuple):
                        stacked, r_cache = hs
                        stacked = stacked[:, idx]
                        r_cache = r_cache[idx] if r_cache is not None else None
                        hs = (stacked, r_cache)
                    else:
                        hs = hs[:, idx]
            active = [active[k] for k in still]
        for k, ((a, s), info) in enumerate(zip(chunk, infos)):
            bh = a["close"][s + seg_steps] / a["close"][s] * (1 - fee) - 1.0
            ret = info["portfolio_value"] / init_cash - 1.0
            env = envs[k]
            # slippage is tracked on the env (not in info) — read directly
            slip = float(getattr(env, "slippage_paid", 0.0))
            # turnover = total traded notional / initial equity (fees are
            # gross*fee, so traded notional = fees/fee)
            turnover = float(info["fees"]) / fee / init_cash if fee > 0 else 0.0
            out.append({"symbol": a["symbol"], "start": s,
                        "model_ret": ret, "bh_ret": bh, "alpha": ret - bh,
                        "purity": info.get("purity", 0.0), "dd": info["drawdown"],
                        "trades": info["trades"], "fees": float(info["fees"]),
                        "slippage": slip, "turnover": turnover,
                        "exposure": invested_steps[k] / max(total_steps[k], 1),
                        "gross_gain": float(info.get("gross_gain", 0.0)),
                        "gross_loss": float(info.get("gross_loss", 0.0))})
    return out


# ------------------------------------------------------------ statistics --

def _asset_level_t(asset_means):
    """t = mean(per-asset alphas) / (std(per-asset alphas) / sqrt(n_assets)).
    Cluster = asset: overlapping segments are dependent, assets are the only
    plausibly independent units."""
    a = np.asarray(asset_means, dtype=np.float64)
    n = len(a)
    if n < 2 or a.std(ddof=1) == 0:
        return 0.0
    return float(a.mean() / (a.std(ddof=1) / np.sqrt(n)))


def _bootstrap_ci(asset_means, seed, n_boot=2000, level=0.95):
    """Asset-level bootstrap CI for the mean alpha. Returns
    (low, high, reliable). With fewer than 5 clusters (assets) the CI is
    NOT reliable — returns (None, None, False) rather than a fabricated
    interval."""
    a = np.asarray(asset_means, dtype=np.float64)
    n = len(a)
    if n < 5:
        return None, None, False
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = a[idx].mean(axis=1)
    lo_q = 100.0 * (1.0 - level) / 2.0
    return (float(np.percentile(means, lo_q)),
            float(np.percentile(means, 100.0 - lo_q)), True)


def _profit_factor(gg, gl):
    """(gross gains) / (gross losses); None when no losses are realized
    (infinite factor is not a printable number) or nothing was traded."""
    gg, gl = float(gg), float(gl)
    if gg <= 0 and gl <= 0:
        return None
    if gl < 1e-12:
        return None
    return gg / gl


def _row_metrics(rows):
    """Common segment arrays (pct scale) for a set of segment rows."""
    al = np.array([r["alpha"] for r in rows]) * 100.0
    mr = np.array([r["model_ret"] for r in rows]) * 100.0
    bh = np.array([r["bh_ret"] for r in rows]) * 100.0
    return al, mr, bh


def aggregate_stats(rows, cfg, seg_steps, segment_overlap=None):
    """Build the full aggregate dict from segment rows.

    Descriptive layer = SEGMENT-level (rows may share candles -> dependent).
    Inferential layer = ASSET-level (cluster = asset)."""
    n = len(rows)
    al, mr, bh = _row_metrics(rows)
    pur = np.array([r["purity"] for r in rows])
    dd = np.array([r["dd"] for r in rows])
    trades = np.array([r["trades"] for r in rows], dtype=np.float64)
    turnover = np.array([r["turnover"] for r in rows], dtype=np.float64)
    exposure = np.array([r["exposure"] for r in rows], dtype=np.float64)
    fees = np.array([r["fees"] for r in rows], dtype=np.float64)
    slip = np.array([r["slippage"] for r in rows], dtype=np.float64)

    t_seg = float(al.mean() / (al.std() / np.sqrt(n))) if n > 2 and al.std() > 0 else 0.0

    # ---- inferential: asset-level (cluster = asset)
    syms = sorted({r["symbol"] for r in rows})
    per_asset_alpha = []
    for sym in syms:
        sel = [r for r in rows if r["symbol"] == sym]
        per_asset_alpha.append(float(np.mean([r["alpha"] for r in sel])) * 100.0)
    n_assets = len(syms)
    t_asset = _asset_level_t(per_asset_alpha)
    ci_lo, ci_hi, ci_ok = _bootstrap_ci(per_asset_alpha, cfg.get("seed", 42))

    gg = sum(r["gross_gain"] for r in rows)
    gl = sum(r["gross_loss"] for r in rows)

    return {
        # descriptive (segment-level — dependent by construction)
        "alpha_mean_pct": float(al.mean()), "alpha_median_pct": float(np.median(al)),
        "alpha_std_pct": float(al.std()), "alpha_t": t_seg,
        "n_segments": n,
        "beat_buyhold": float((al > 0).mean()), "positive": float((mr > 0).mean()),
        "model_ret_pct": float(mr.mean()), "buyhold_ret_pct": float(bh.mean()),
        "purity": float(pur.mean()), "max_drawdown": float(dd.mean()),
        # inferential (asset-level — the honest test)
        "asset_alpha_mean_pct": float(np.mean(per_asset_alpha)),
        "asset_alpha_t": t_asset,
        "ci95_low": ci_lo, "ci95_high": ci_hi, "ci_reliable": bool(ci_ok),
        "n_assets": n_assets,
        "segment_overlap": int(segment_overlap or 0),
        "independent_units": "asset",
        # extended execution/dispersion metrics (NET of fee+slippage by
        # construction: the env debits both on every trade)
        "turnover": float(turnover.mean()),
        "trades_per_segment": float(trades.mean()),
        "market_exposure": float(exposure.mean()),
        "fees_paid": float(fees.mean()),
        "slippage_paid": float(slip.mean()),
        "segment_ret_std_pct": float(mr.std()),
        "win_rate": float((mr > 0).mean()),
        "profit_factor": _profit_factor(gg, gl),
    }


def run_segments(model, assets, cfg, device, seg_steps=None, per_asset=None,
                 seed=0, batch_size=32, ablate_context=False):
    """Evaluate segments per asset under the configured placement.

    Placement: cfg["fair_nonoverlap"] (default True) -> non-overlapping
    blocks; False -> legacy random overlapped placement (comparison only).
    Returns {"aggregate": {...}, "per_asset": [...], "segments": rows,
             "segment_overlap": int}.
    Trainer contract preserved: aggregate["alpha_mean_pct"], aggregate["purity"],
    per_asset list of per-symbol dicts (keys only added, never removed)."""
    seg_steps = int(seg_steps or cfg.get("rollout_steps", 512))
    per_asset = int(per_asset or cfg.get("fair_per_asset", 6))
    nonoverlap = bool(cfg.get("fair_nonoverlap", True))
    if nonoverlap:
        jobs, _blocks = sample_starts_nonoverlap(assets, cfg, seg_steps,
                                                 per_asset, seed)
    else:
        jobs = sample_starts(assets, cfg, seg_steps, per_asset, seed)
    if not jobs:
        raise ValueError("no evaluable segment: assets too short for the frame margin")
    rows = _run_batched(model, jobs, cfg, device, seg_steps, batch_size,
                        ablate_context)
    overlap = count_overlaps(jobs, seg_steps)
    agg = aggregate_stats(rows, cfg, seg_steps, segment_overlap=overlap)
    per_asset_out = []
    for sym in sorted({r["symbol"] for r in rows}):
        sel = [r for r in rows if r["symbol"] == sym]
        sa, smr, _ = _row_metrics(sel)
        sp = np.array([r["purity"] for r in sel])
        gg = sum(r["gross_gain"] for r in sel)
        gl = sum(r["gross_loss"] for r in sel)
        per_asset_out.append({
            "symbol": sym, "n": len(sel), "alpha_pct": float(sa.mean()),
            "purity": float(sp.mean()),
            "model_ret_pct": float(smr.mean()),
            "bh_ret_pct": float(np.mean([r["bh_ret"] for r in sel]) * 100.0),
            "trades": float(np.mean([r["trades"] for r in sel])),
            "turnover": float(np.mean([r["turnover"] for r in sel])),
            "exposure": float(np.mean([r["exposure"] for r in sel])),
            "fees": float(np.mean([r["fees"] for r in sel])),
            "slippage": float(np.mean([r["slippage"] for r in sel])),
            "ret_std_pct": float(smr.std()),
            "win_rate": float((smr > 0).mean()),
            "profit_factor": _profit_factor(gg, gl),
        })
    return {"aggregate": agg, "per_asset": per_asset_out, "segments": rows,
            "segment_overlap": overlap}


def stable_score(alphas, purities):
    """Doctrine-weighted consistency score over the last 10 evals:
    mean alpha is discounted (never boosted) by purity — a model whose gains
    dwarf its losses scores full alpha; a bleeding model is worth half."""
    if len(alphas) < 10:
        return None
    m = float(np.mean(alphas[-10:]))
    p = float(np.mean(purities[-10:]))
    return m * (0.5 + 0.5 * max(0.0, p))
