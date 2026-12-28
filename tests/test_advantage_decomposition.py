"""Advantage decomposition tool — math regression tests (CPU, tiny).

Guards the two properties the tool's attribution logic depends on:
1. gae() replicates ppo.py's GAE recursion exactly (hand-checked values).
2. GAE is AFFINE in rewards: A(r1)+A(r2) = A(r1+r2) + A(0) — so per-component
   attribution MUST center by the zero-reward advantage A(0). This is the
   trap that motivated the tool (a naive linearity assert fails).
"""
import numpy as np
import pytest

from src.evaluation.advantage_decomposition import gae


def test_gae_matches_hand_computed_recursion():
    # A = delta_t + gamma*lam*nonterm*A_{t+1}, delta = r + gamma*V_{t+1} - V_t
    r = np.array([[1.0, 2.0, 3.0]])
    V = np.array([[10.0, 20.0, 30.0]])
    a = gae(r, V, 5.0, gamma=0.9, lam=0.8)
    assert np.allclose(a, [[3.816, -7.2, -22.5]], atol=1e-12)


def test_gae_is_affine_not_linear_in_rewards():
    rng = np.random.default_rng(0)
    N, T = 3, 64
    r1, r2 = rng.normal(size=(N, T)), rng.normal(size=(N, T))
    V = rng.normal(size=(N, T))
    kw = dict(gamma=0.99, lam=0.95)
    a0 = gae(np.zeros_like(r1), V, 0.0, **kw)
    # NAIVE linearity FAILS (documents the trap):
    naive = gae(r1, V, 0.0, **kw) + gae(r2, V, 0.0, **kw)
    assert not np.allclose(naive, gae(r1 + r2, V, 0.0, **kw), atol=1e-6)
    # AFFINE identity holds exactly:
    assert np.allclose(naive, gae(r1 + r2, V, 0.0, **kw) + a0, atol=1e-9)


def test_centered_component_attribution_sums_to_full():
    """The tool's core invariant: sum_k (adv_k - A0) == adv_full - A0."""
    rng = np.random.default_rng(1)
    N, T = 4, 128
    V = rng.normal(size=(N, T))
    comps = [rng.normal(size=(N, T)) * s for s in (1.0, 0.05, 0.02, 0.01)]
    kw = dict(gamma=0.99, lam=0.95)
    a0 = gae(np.zeros((N, T)), V, 0.0, **kw)
    centered_sum = sum(gae(c, V, 0.0, **kw) - a0 for c in comps)
    full = gae(sum(comps), V, 0.0, **kw) - a0
    assert np.allclose(centered_sum, full, atol=1e-9)

