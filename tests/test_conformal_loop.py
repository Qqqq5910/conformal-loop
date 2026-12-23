"""Comprehensive test suite for conformal-loop (envs, baselines, elasticity probe, metrics, plots)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from conformal_loop.elasticity import ElasticityAwareCP
from conformal_loop.envs import ENV_REGISTRY, make_env
from conformal_loop.methods import (
    ACI,
    MFPCP,
    POGO,
    ConformalPID,
    DampedPOGO,
    DtACI,
    OnlineMethod,
    PhaseSplit,
    SplitCP,
)
from conformal_loop.metrics import (
    alarm_detection_delay,
    bootstrap_ci,
    compute_run_metrics,
    empty_rate,
    false_alarm_rate,
    q_total_variation,
    vacuous_rate,
    worst_window_coverage,
)
from conformal_loop.plotting import generate_all_figures
from conformal_loop.runner import default_method_factories, run_suite, run_trajectory


@pytest.mark.parametrize("env_name", sorted(ENV_REGISTRY))
def test_env_determinism_and_contract(env_name: str) -> None:
    env_a = make_env(env_name, horizon=200, alpha=0.10, tau=0)
    env_b = make_env(env_name, horizon=200, alpha=0.10, tau=0)
    env_a.reset(seed=7)
    env_b.reset(seed=7)

    for t in range(200):
        assert env_a.peek_group(t) == env_b.peek_group(t)
        assert env_a.peek_group(t) in {0, 1}
        oa = env_a.step(t, 6.0)
        ob = env_b.step(t, 6.0)
        assert oa == ob
        assert oa.score >= 0.0
        assert math.isclose(abs(oa.y - oa.y_hat), oa.score, rel_tol=1e-9, abs_tol=1e-9)
        fb_a = env_a.pop_feedback(t)
        fb_b = env_b.pop_feedback(t)
        assert fb_a == fb_b
        assert len(fb_a) == 1
        assert fb_a[0][0] == t
        assert math.isclose(fb_a[0][1], oa.score, abs_tol=1e-12)


def test_env_delayed_feedback_alignment() -> None:
    tau = 10
    env = make_env("eta_congestion", horizon=80, tau=tau, beta=0.7)
    env.reset(seed=3)
    recorded_scores: dict[int, tuple[float, int]] = {}
    delivered: dict[int, tuple[float, int]] = {}

    for t in range(80):
        obs = env.step(t, 7.5)
        assert obs.is_delayed is True
        assert obs.observed_score is None
        recorded_scores[t] = (obs.score, obs.group)

        fb = env.pop_feedback(t)
        if t < tau:
            assert fb == []
        else:
            assert len(fb) == 1
            obs_step, score, grp = fb[0]
            assert obs_step == t - tau
            assert math.isclose(score, recorded_scores[obs_step][0], abs_tol=1e-12)
            assert grp == recorded_scores[obs_step][1]
            delivered[obs_step] = (score, grp)

    assert len(delivered) == 80 - tau


def test_regime_jump_switches_beta_at_jump_step() -> None:
    env = make_env("regime_jump", horizon=300, beta_pre=0.3, beta=1.2, jump_step=150)
    env.reset(seed=0)
    for t in range(300):
        obs = env.step(t, 5.0)
        expected = 0.3 if t < 150 else 1.2
        assert math.isclose(obs.true_beta, expected, abs_tol=1e-12)


def test_pogo_exact_eq10_update_matches_hand_calc() -> None:
    # Paper arXiv:2606.00419v5 Eq. 10 closed-form check for binary augmented c_t = [1, I(g=0), I(g=1)]
    alpha = 0.10
    pogo = POGO(num_groups=2, use_groups=True, max_width=35.0)
    pogo.reset(alpha=alpha, seed=0)

    # Step 0: k=3, W0 = [1/3, 1/3, 1/3], seen=0, misses=0 -> lam = 0.5
    lam0 = 0.5
    beta0 = (lam0 - alpha) / (alpha * (1.0 - alpha))
    beta0_clipped = float(np.clip(beta0, -1.0 / (1.0 - alpha), 1.0 / alpha))
    expected_tau0 = float(np.clip(beta0_clipped * (1.0 / 3.0) * 2.0, 0.0, 35.0))
    qt0, qd0 = pogo.predict(0, group=0)
    assert math.isclose(qt0, expected_tau0, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(qd0, expected_tau0, rel_tol=1e-9, abs_tol=1e-9)

    # Observe miss on group=0 (score > qd0): g = [0 - (1 - alpha)] * c = [-0.9, -0.9, 0]
    q_hist = np.array([qd0], dtype=np.float64)
    pogo.update(0, [(0, qd0 + 1.0, 0)], q_hist)

    # Step 1, group=0: c=[1,1,0], seen=[1,1,0], misses=[1,1,0]
    c0 = np.array([1.0, 1.0, 0.0])
    g0 = (0.0 - (1.0 - alpha)) * c0
    w1 = (np.full(3, 1.0 / 3.0)) * np.maximum(1e-12, 1.0 - beta0_clipped * g0)
    lam1 = np.array([(1.0 + 0.5) / 2.0, (1.0 + 0.5) / 2.0, 0.5 / 1.0])
    beta1 = np.clip((lam1 - alpha) / (alpha * (1.0 - alpha)), -1.0 / (1.0 - alpha), 1.0 / alpha)
    expected_tau1 = float(np.clip(np.dot(beta1 * w1, c0), 0.0, 35.0))
    qt1, _ = pogo.predict(1, group=0)
    assert math.isclose(qt1, expected_tau1, rel_tol=1e-9, abs_tol=1e-9)


def test_all_default_methods_protocol_finite_and_delayed_safe() -> None:
    factories = default_method_factories()
    assert len(factories) >= 9

    for name, factory in factories:
        method = factory(35.0)
        assert isinstance(method, OnlineMethod), f"{name} missing OnlineMethod protocol"
        summary, trace = run_trajectory(
            "eta_congestion",
            method,
            seed=1,
            horizon=300,
            alpha=0.10,
            env_kwargs={"beta": 0.7, "tau": 8},
            record_trace=True,
        )
        assert summary["env"] == "eta_congestion"
        assert 0.0 <= summary["marginal_coverage"] <= 1.0
        assert 0.0 <= summary["worst_window_coverage"] <= 1.0
        assert 0.0 <= summary["vacuous_rate"] <= 1.0
        assert 0.0 <= summary["empty_rate"] <= 1.0
        assert math.isfinite(summary["mean_width"])
        assert math.isfinite(summary["q_total_variation"])
        assert isinstance(trace, dict)
        assert len(trace["q_target"]) == 300
        assert len(trace["q_deployed"]) == 300
        assert np.all(np.isfinite(trace["q_target"]))
        assert np.all(np.isfinite(trace["q_deployed"]))
        assert np.all((trace["q_deployed"] >= 0.0) & (trace["q_deployed"] <= 35.0))


def test_up_ocp_and_standalone_baselines_smoke() -> None:
    for method in (
        SplitCP(calib_size=50, max_width=35.0),
        ACI(gamma=0.02, max_width=35.0),
        DtACI(max_width=35.0),
        ConformalPID(max_width=35.0),
        POGO(use_groups=False, max_width=35.0),
        MFPCP(calib_budget=120, l_assumed=0.5, max_width=35.0),
    ):
        summary, _ = run_trajectory("exogenous", method, seed=0, horizon=250, alpha=0.10)
        assert math.isfinite(summary["marginal_coverage"])
        assert 0.0 <= summary["mean_width"] <= 35.0


def test_elasticity_null_se_matches_theory_and_low_false_alarm() -> None:
    # Under exogenous beta=0 (sigma_tilde ~ sqrt(1 + 1/25) * sigma ~ 1.02),
    # SE(beta_hat) = sigma_tilde / (eps * sqrt(W)) for eps=0.25, W=400 -> ~0.204
    eps = 0.25
    window = 400
    false_alarms = 0
    n_seeds = 20
    final_ses: list[float] = []
    final_betas: list[float] = []

    for seed in range(n_seeds):
        method = ElasticityAwareCP(
            base=lambda: ACI(gamma=0.02, max_width=35.0),
            eps=eps,
            probe_window=window,
            baseline_window=25,
            min_samples=120,
            confirm_steps=20,
            max_width=35.0,
        )
        summary, _ = run_trajectory(
            "exogenous",
            method,
            seed=seed,
            horizon=2000,
            alpha=0.10,
        )
        diag = method.diagnostics()
        final_betas.append(float(diag["beta_hat"][-1]))
        final_ses.append(float(diag["beta_se"][-1]))
        if summary["false_alarm_rate"] == 1.0:
            false_alarms += 1

    # Mean beta_hat near 0, analytical SE close to ~0.20-0.22 (residual diff adds minor variance)
    assert abs(float(np.mean(final_betas))) < 0.10
    mean_se = float(np.mean(final_ses))
    assert 0.15 <= mean_se <= 0.30
    # Conservative ci_low >= 1.0 for 20 consecutive steps should keep FAR <= 5%
    assert false_alarms / n_seeds <= 0.05


def test_elasticity_detects_strong_positive_feedback() -> None:
    eps = 0.25
    detected = 0
    n_seeds = 10
    tail_betas: list[float] = []

    for seed in range(n_seeds):
        method = ElasticityAwareCP(
            base=lambda: ACI(gamma=0.02, max_width=35.0),
            eps=eps,
            probe_window=400,
            min_samples=120,
            confirm_steps=20,
            max_width=35.0,
        )
        summary, _ = run_trajectory(
            "strategic_credit",
            method,
            seed=seed,
            horizon=2500,
            alpha=0.10,
            env_kwargs={"beta": 1.3, "tau": 0},
        )
        diag = method.diagnostics()
        bh = diag["beta_hat"]
        finite_bh = bh[np.isfinite(bh)]
        tail_betas.append(float(np.median(finite_bh[-300:])))
        if summary["alarm_triggered"]:
            detected += 1

    assert detected >= 8, f"Expected >=8/10 alarms at beta=1.3, got {detected}; tail_betas={tail_betas}"


def test_elasticity_clipping_at_max_width_bias_probe() -> None:
    # Diagnostic regression test for one-sided clipping when q_target == max_width.
    # Only the -eps arm survives when q_target is pinned at max_width=35.0,
    # so zero-intercept OLS against mu_prev can shrink beta_hat downward.
    mw = 35.0
    eps = 0.25
    true_beta = 1.3
    rng = np.random.default_rng(123)
    method = ElasticityAwareCP(
        base=lambda: SplitCP(calib_size=1, max_width=mw, q_init=mw),
        eps=eps,
        probe_window=400,
        baseline_window=25,
        min_samples=120,
        max_width=mw,
    )
    method.reset(alpha=0.10, seed=0)
    q_hist = np.empty(600, dtype=np.float64)
    for t in range(600):
        _, q_dep = method.predict(t, group=0)
        q_hist[t] = q_dep
        score = float(5.0 + true_beta * (q_dep - 5.0) + rng.normal(0.0, 1.0))
        method.update(t, [(t, score, 0)], q_hist[: t + 1])

    beta_est = float(method.diagnostics()["beta_hat"][-1])
    # Documented assertion: check how close zero-intercept OLS stays to true_beta=1.3 at wall
    assert math.isfinite(beta_est)
    # Tight check flags severe downward shrinkage if present (e.g. ~0.65 instead of ~1.30)
    assert abs(beta_est - true_beta) < 0.35, (
        f"One-sided max_width clipping bias detected: beta_hat={beta_est:.3f} vs true_beta={true_beta:.3f}"
    )


def test_elasticity_delayed_feedback_matches_obs_step() -> None:
    tail_medians: list[float] = []
    for seed in range(5):
        method = ElasticityAwareCP(
            base=lambda: ACI(gamma=0.02, max_width=35.0),
            eps=0.25,
            probe_window=400,
            min_samples=120,
            max_width=35.0,
        )
        summary, _ = run_trajectory(
            "strategic_credit",
            method,
            seed=seed,
            horizon=1800,
            alpha=0.10,
            env_kwargs={"beta": 0.6, "tau": 10},
        )
        bh = method.diagnostics()["beta_hat"]
        finite_bh = bh[np.isfinite(bh)]
        assert finite_bh.size > 500
        tail_medians.append(float(np.median(finite_bh[-300:])))
        assert math.isfinite(summary["marginal_coverage"])
    mean_est = float(np.mean(tail_medians))
    assert 0.35 < mean_est < 0.85, f"Expected mean beta_hat ~0.6 under tau=10, got {mean_est:.3f} ({tail_medians})"


def test_metrics_edge_cases() -> None:
    cov = np.array([1, 1, 0, 0, 0, 1, 1, 1], dtype=float)
    assert math.isclose(worst_window_coverage(cov, window=3), 0.0, abs_tol=1e-12)
    assert math.isnan(worst_window_coverage(np.array([]), window=3))

    widths = np.array([0.0, 5.0, 35.0, math.inf, 10.0])
    assert math.isclose(vacuous_rate(widths, max_width=35.0), 0.4, abs_tol=1e-12)
    assert math.isclose(empty_rate(widths), 0.2, abs_tol=1e-12)

    assert math.isclose(q_total_variation(np.array([1.0, 4.0, 2.0, 2.0])), 5.0, abs_tol=1e-12)
    assert math.isclose(q_total_variation(np.array([1.0, 4.0, 2.0]), normalize=True), 2.5, abs_tol=1e-12)
    assert q_total_variation(np.array([7.0])) == 0.0

    tb = np.array([0.3, 0.3, 0.3, 1.2, 1.2, 1.2])
    alarm = np.array([False, False, False, False, False, True])
    assert alarm_detection_delay(alarm, tb) == 2.0
    assert false_alarm_rate(alarm, tb) == 0.0
    alarm_early = np.array([False, True, False, False, False, True])
    assert false_alarm_rate(alarm_early, tb) == 1.0

    m, lo, hi = bootstrap_ci(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), n_boot=500, seed=0)
    assert lo <= m <= hi
    assert math.isnan(bootstrap_ci(np.array([]))[0])

    row = compute_run_metrics(
        covered=np.array([1, 1, 0, 1]),
        groups=np.array([0, 0, 1, 1]),
        q_deployed=np.array([5.0, 35.0, 0.0, 6.0]),
        true_beta=np.array([0.2, 0.2, 1.2, 1.2]),
        alarm=np.array([False, False, False, True]),
        max_width=35.0,
        window=2,
    )
    assert math.isclose(float(row["group0_coverage"]), 1.0)
    assert math.isclose(float(row["group1_coverage"]), 0.5)
    assert row["alarm_triggered"] is True
    assert row["alarm_step"] == 3
    assert row["alarm_detection_delay"] == 1.0


def test_quick_runner_and_plotting_smoke(tmp_path: Path) -> None:
    res_dir = tmp_path / "results"
    fig_dir = tmp_path / "figures"
    paths = run_suite(res_dir, quick=True)
    for key in ("runs", "traces", "phase_grid"):
        assert paths[key].exists()
        assert paths[key].stat().st_size > 0

    fig_paths = generate_all_figures(res_dir, fig_dir)
    assert len(fig_paths) >= 8  # 4+ PNG+SVG pairs
    for fp in fig_paths:
        assert fp.exists()
        assert fp.stat().st_size > 1000


def test_phase_split_delay0_exact_parity_with_pogo() -> None:
    s_raw, t_raw = run_trajectory(
        "exogenous",
        POGO(num_groups=2, use_groups=True, max_width=35.0),
        seed=5,
        horizon=400,
        alpha=0.10,
        record_trace=True,
    )
    s_ps, t_ps = run_trajectory(
        "exogenous",
        PhaseSplit(lambda: POGO(num_groups=2, use_groups=True, max_width=35.0), delay=0, max_width=35.0),
        seed=5,
        horizon=400,
        alpha=0.10,
        record_trace=True,
    )
    assert t_raw is not None and t_ps is not None
    assert np.allclose(t_raw["q_deployed"], t_ps["q_deployed"], atol=1e-12)
    assert math.isclose(s_raw["marginal_coverage"], s_ps["marginal_coverage"], abs_tol=1e-12)


def test_damped_pogo_delay0_exact_parity_with_pogo() -> None:
    _, t_raw = run_trajectory(
        "exogenous",
        POGO(num_groups=2, use_groups=True, max_width=35.0),
        seed=9,
        horizon=400,
        alpha=0.10,
        record_trace=True,
    )
    _, t_dp = run_trajectory(
        "exogenous",
        DampedPOGO(delay=0, beta_cap=None, num_groups=2, use_groups=True, max_width=35.0),
        seed=9,
        horizon=400,
        alpha=0.10,
        record_trace=True,
    )
    assert t_raw is not None and t_dp is not None
    assert np.allclose(t_raw["q_deployed"], t_dp["q_deployed"], atol=1e-12)


def test_pogo_delay_bankruptcy_and_phase_split_damped_rescue() -> None:
    # Reproduce exact tau=25 wealth explosion/bankruptcy in raw POGO at beta=0 (exogenous)
    raw = POGO(num_groups=2, use_groups=True, max_width=35.0)
    s_raw, _ = run_trajectory(
        "exogenous", raw, seed=0, horizon=2000, alpha=0.10, env_kwargs={"tau": 25}
    )
    w_raw = raw.diagnostics()["wealth0"]
    assert float(np.max(w_raw)) >= 1e5, f"Expected wealth explosion, got max={np.max(w_raw)}"
    assert float(np.min(w_raw)) <= 1e-10, f"Expected wealth bankruptcy, got min={np.min(w_raw)}"
    assert s_raw["vacuous_rate"] > 0.30

    ps = PhaseSplit(lambda: POGO(num_groups=2, use_groups=True, max_width=35.0), delay=25, max_width=35.0)
    s_ps, _ = run_trajectory(
        "exogenous", ps, seed=0, horizon=2000, alpha=0.10, env_kwargs={"tau": 25}
    )
    w_ps = ps.diagnostics()["wealth0"]
    assert float(np.max(w_ps)) < 100.0
    assert float(np.min(w_ps)) > 1e-3
    assert s_ps["vacuous_rate"] < 0.05

    dp = DampedPOGO(delay=25, num_groups=2, use_groups=True, max_width=35.0)
    s_dp, _ = run_trajectory(
        "exogenous", dp, seed=0, horizon=2000, alpha=0.10, env_kwargs={"tau": 25}
    )
    assert s_dp["vacuous_rate"] < 0.05
    assert s_dp["q_total_variation"] < s_raw["q_total_variation"]


def test_ec_aci_compensates_subcritical_and_resets_gamma() -> None:
    ec = ElasticityAwareCP(
        base=lambda: ACI(gamma=0.02, max_width=35.0),
        eps=0.50,
        probe_window=400,
        min_samples=120,
        safe_mode="compensate",
        max_width=35.0,
    )
    run_trajectory(
        "strategic_credit",
        ec,
        seed=0,
        horizon=1200,
        alpha=0.10,
        env_kwargs={"beta": 0.6, "tau": 0},
    )
    g_eff = ec.diagnostics()["gamma_eff"]
    assert np.all(np.isfinite(g_eff))
    # With eps=0.50 and beta=0.6, ci_high < 1.0 activates boosted gain > 0.02
    assert float(np.max(g_eff)) > 0.03
    assert float(np.min(g_eff)) >= 0.02 - 1e-12

    # Ensure reset() restores base gamma cleanly
    ec.reset(alpha=0.10, seed=1)
    assert math.isclose(ec.base.gamma, 0.02, abs_tol=1e-12)


def test_score_floor_none_allows_unclamped_negative_scores() -> None:
    env = make_env("strategic_credit", horizon=100, alpha=0.10, beta=1.4, score_floor=None)
    env.reset(seed=0)
    obs = env.step(0, 0.0)
    # 5.0 + 1.4*(0 - 5.0) = -2.0 mean -> strongly negative unclamped score
    vals = [env.step(t, 0.0).score for t in range(1, 50)]
    vals.append(obs.score)
    assert min(vals) < 0.0


def test_traces_record_w_exo_column() -> None:
    _, trace = run_trajectory(
        "strategic_credit",
        ACI(gamma=0.02, max_width=35.0),
        seed=0,
        horizon=50,
        alpha=0.10,
        env_kwargs={"beta": 1.3, "w_exo": 0.4},
        record_trace=True,
        experiment="w_exo_damping",
    )
    assert trace is not None
    assert "w_exo" in trace
    assert np.allclose(trace["w_exo"], 0.4, atol=1e-12)
