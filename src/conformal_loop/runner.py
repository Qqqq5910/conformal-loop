"""Parallelized experiment runner for conformal-loop (v0.1 + v0.2 suites).

Executes reproducible closed-loop experiments across five synthetic performative
environments, writes columnar Parquet ledgers to ``results/``:
  v0.1 (backwards-compatible):
    - ``results/runs.parquet``
    - ``results/traces.parquet`` (now includes ``w_exo`` column)
    - ``results/phase_grid.parquet``
  v0.2 (substantive contributions):
    - ``results/v02_mixture_alpha.parquet``
    - ``results/v02_pogo_delay.parquet``
    - ``results/v02_pogo_wealth_trace.parquet``
    - ``results/v02_unclamped_high_beta.parquet``
    - ``results/v02_ec_aci_ablation.parquet``

Uses ``ProcessPoolExecutor`` with ``spawn`` context (zero Python 3.12 fork warnings)
and prints DuckDB bootstrap 95% CI summary tables.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing
import os
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from conformal_loop.elasticity import ElasticityAwareCP
from conformal_loop.envs import make_env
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
from conformal_loop.metrics import bootstrap_ci, compute_run_metrics, empty_rate, vacuous_rate

MethodFactory = Callable[[float], OnlineMethod]


def _make_method(
    method_key: str,
    max_width: float,
    eps: float = 0.25,
    delay: int = 0,
) -> OnlineMethod:
    """Top-level picklable factory for multiprocessing workers."""
    if method_key == "SplitCP":
        return SplitCP(calib_size=500, max_width=max_width, name="SplitCP")
    if method_key == "ACI(g=0.005)":
        return ACI(gamma=0.005, max_width=max_width, name="ACI(g=0.005)")
    if method_key == "ACI(g=0.02)":
        return ACI(gamma=0.02, max_width=max_width, name="ACI(g=0.02)")
    if method_key == "ACI(g=0.05)":
        return ACI(gamma=0.05, max_width=max_width, name="ACI(g=0.05)")
    if method_key == "DtACI":
        return DtACI(max_width=max_width, name="DtACI")
    if method_key == "ConformalPID":
        return ConformalPID(max_width=max_width, name="ConformalPID")
    if method_key == "POGO":
        return POGO(num_groups=2, use_groups=True, max_width=max_width, name="POGO")
    if method_key == "PhaseSplit(POGO)":
        return PhaseSplit(
            base_factory=lambda: POGO(num_groups=2, use_groups=True, max_width=max_width, name="POGO"),
            delay=delay,
            max_width=max_width,
            name="PhaseSplit(POGO)",
        )
    if method_key == "DampedPOGO":
        return DampedPOGO(
            delay=delay,
            num_groups=2,
            use_groups=True,
            max_width=max_width,
            name="DampedPOGO",
        )
    if method_key == "MF-PCP(L=0.5)":
        return MFPCP(calib_budget=1000, l_assumed=0.5, max_width=max_width, name="MF-PCP(L=0.5)")
    if method_key == "ElasticityCP(ACI)":
        return ElasticityAwareCP(
            base=lambda: ACI(gamma=0.02, max_width=max_width, name="ACI(g=0.02)"),
            eps=eps,
            safe_mode="warn_only",
            max_width=max_width,
            name=f"ElasticityCP(ACI,e={eps:g})",
        )
    if method_key == "EC-ACI":
        return ElasticityAwareCP(
            base=lambda: ACI(gamma=0.02, max_width=max_width, name="ACI(g=0.02)"),
            eps=eps,
            safe_mode="compensate",
            max_width=max_width,
            name=f"EC-ACI(e={eps:g})",
        )
    if method_key == "ElasticityCP(POGO)":
        return ElasticityAwareCP(
            base=lambda: POGO(num_groups=2, use_groups=True, max_width=max_width, name="POGO"),
            eps=eps,
            safe_mode="warn_only",
            max_width=max_width,
            name=f"ElasticityCP(POGO,e={eps:g})",
        )
    raise ValueError(f"Unknown method_key: {method_key!r}")


ALL_METHOD_KEYS: tuple[str, ...] = (
    "SplitCP",
    "ACI(g=0.005)",
    "ACI(g=0.02)",
    "ACI(g=0.05)",
    "DtACI",
    "ConformalPID",
    "POGO",
    "MF-PCP(L=0.5)",
    "ElasticityCP(ACI)",
    "ElasticityCP(POGO)",
)


def default_method_factories() -> list[tuple[str, MethodFactory]]:
    """Return all baseline methods plus ElasticityAwareCP wrappers."""
    return [(k, (lambda mw, _k=k: _make_method(_k, mw))) for k in ALL_METHOD_KEYS]


def _recovery_steps(
    covered: np.ndarray,
    jump_step: int,
    alpha: float,
    window: int = 100,
) -> float:
    """Steps after ``jump_step`` until trailing coverage returns within 0.02 of 1-alpha.

    First locates a post-jump dip below ``(1 - alpha) - 0.05``; returns ``0.0`` if no dip
    occurs, or ``nan`` if coverage fails to recover before the end of the horizon.
    """
    n = covered.size
    if n < window or jump_step >= n:
        return math.nan
    csum = np.concatenate(([0.0], np.cumsum(covered)))
    roll = (csum[window:] - csum[:-window]) / float(window)  # index i corresponds to step i+window-1
    start_i = max(0, jump_step - (window - 1))
    target = 1.0 - alpha
    dips = np.flatnonzero(roll[start_i:] < (target - 0.05))
    if dips.size == 0:
        return 0.0
    dip_i = start_i + int(dips[0])
    rec = np.flatnonzero(roll[dip_i:] >= (target - 0.02))
    if rec.size == 0:
        return math.nan
    rec_step = (dip_i + int(rec[0])) + (window - 1)
    return float(max(0, rec_step - jump_step))


def run_trajectory(
    env_name: str,
    method: OnlineMethod,
    seed: int,
    *,
    horizon: int = 5000,
    alpha: float = 0.10,
    env_kwargs: dict[str, Any] | None = None,
    record_trace: bool = False,
    experiment: str = "main",
) -> tuple[dict[str, Any], dict[str, np.ndarray] | None]:
    """Run one closed-loop episode and return (summary_row, columnar trace_dict)."""
    kw = dict(env_kwargs or {})
    env = make_env(env_name, horizon=horizon, alpha=alpha, **kw)
    env.reset(seed=seed)
    method.reset(alpha=alpha, seed=seed)

    t_len = env.horizon
    q_target_arr = np.empty(t_len, dtype=np.float64)
    q_dep_arr = np.empty(t_len, dtype=np.float64)
    score_arr = np.empty(t_len, dtype=np.float64)
    covered_arr = np.empty(t_len, dtype=np.float64)
    group_arr = np.empty(t_len, dtype=np.int64)
    true_beta_arr = np.empty(t_len, dtype=np.float64)

    for t in range(t_len):
        g = env.peek_group(t)
        q_target, q_dep = method.predict(t, group=g)
        obs = env.step(t, q_dep)
        obs_list = env.pop_feedback(t)

        q_target_arr[t] = float(q_target)
        q_dep_arr[t] = float(q_dep)
        score_arr[t] = float(obs.score)
        covered_arr[t] = 1.0 if float(obs.score) <= float(q_dep) else 0.0
        group_arr[t] = int(obs.group)
        true_beta_arr[t] = float(obs.true_beta)

        method.update(t, obs_list, q_dep_arr[: t + 1])

    diag = method.diagnostics() if hasattr(method, "diagnostics") else {}
    beta_hat_arr = diag.get("beta_hat", np.full(t_len, math.nan, dtype=np.float64))
    beta_ci_low_arr = diag.get("beta_ci_low", np.full(t_len, math.nan, dtype=np.float64))
    beta_ci_high_arr = diag.get("beta_ci_high", np.full(t_len, math.nan, dtype=np.float64))
    alarm_arr = diag.get("alarm", np.zeros(t_len, dtype=bool))
    wealth0_arr = diag.get("wealth0", np.full(t_len, math.nan, dtype=np.float64))
    gamma_eff_arr = diag.get("gamma_eff", np.full(t_len, math.nan, dtype=np.float64))

    eps_val = float(getattr(method, "eps", 0.0))
    tau_val = int(env.params.get("tau", 0))
    w_exo_val = float(env.params.get("w_exo", 0.0))
    nominal_beta = float(env.params.get("beta", 0.0))

    m = compute_run_metrics(
        covered=covered_arr,
        groups=group_arr,
        q_deployed=q_dep_arr,
        true_beta=true_beta_arr,
        alarm=alarm_arr,
        max_width=env.max_width,
        window=100,
        alarm_threshold=1.0,
    )
    target_vac = vacuous_rate(q_target_arr, max_width=env.max_width)
    target_emp = empty_rate(q_target_arr)

    finite_bh = beta_hat_arr[np.isfinite(beta_hat_arr)]
    beta_hat_final = float(np.median(finite_bh[-200:])) if finite_bh.size else math.nan
    finite_ge = gamma_eff_arr[np.isfinite(gamma_eff_arr)]
    mean_gamma_eff = float(np.mean(finite_ge)) if finite_ge.size else math.nan

    jump_step = env.params.get("score_jump_step")
    if jump_step is not None:
        js = int(jump_step)
        post_jump_cov = float(np.mean(covered_arr[js:])) if js < t_len else math.nan
        rec_steps = _recovery_steps(covered_arr, js, alpha=alpha, window=100)
    else:
        post_jump_cov = math.nan
        rec_steps = math.nan

    summary_row: dict[str, Any] = {
        "experiment": experiment,
        "env": env.name,
        "method": method.name,
        "seed": int(seed),
        "T": int(t_len),
        "alpha": float(alpha),
        "true_beta": nominal_beta,
        "eps": eps_val,
        "tau": tau_val,
        "w_exo": w_exo_val,
        "marginal_coverage": float(m["marginal_coverage"]),
        "worst_window_coverage": float(m["worst_window_coverage"]),
        "group0_coverage": float(m["group0_coverage"]),
        "group1_coverage": float(m["group1_coverage"]),
        "mean_width": float(m["mean_width"]),
        "median_width": float(m["median_width"]),
        "p95_width": float(m["p95_width"]),
        "vacuous_rate": float(target_vac),
        "empty_rate": float(target_emp),
        "q_total_variation": float(m["q_total_variation"]),
        "alarm_triggered": bool(m["alarm_triggered"]),
        "alarm_step": int(m["alarm_step"]),
        "alarm_detection_delay": float(m["alarm_detection_delay"]),
        "false_alarm_rate": float(m["false_alarm_rate"]),
        "_beta_hat_final": beta_hat_final,
        "_mean_gamma_eff": mean_gamma_eff,
        "_post_jump_cov": post_jump_cov,
        "_recovery_steps": rec_steps,
    }

    trace_dict: dict[str, np.ndarray] | None = None
    if record_trace:
        tol = 1e-6
        is_vac = (~np.isfinite(q_target_arr)) | (q_target_arr >= env.max_width - tol)
        is_emp = q_target_arr <= 1e-9
        trace_dict = {
            "experiment": np.full(t_len, experiment, dtype=object),
            "env": np.full(t_len, env.name, dtype=object),
            "method": np.full(t_len, method.name, dtype=object),
            "seed": np.full(t_len, int(seed), dtype=np.int64),
            "t": np.arange(t_len, dtype=np.int64),
            "group": group_arr,
            "w_exo": np.full(t_len, w_exo_val, dtype=np.float64),
            "q_target": q_target_arr,
            "q_deployed": q_dep_arr,
            "score": score_arr,
            "covered": covered_arr >= 0.5,
            "true_beta": true_beta_arr,
            "beta_hat": np.asarray(beta_hat_arr, dtype=np.float64),
            "beta_ci_low": np.asarray(beta_ci_low_arr, dtype=np.float64),
            "beta_ci_high": np.asarray(beta_ci_high_arr, dtype=np.float64),
            "alarm": np.asarray(alarm_arr, dtype=bool),
            "width": q_dep_arr,
            "is_vacuous": is_vac,
            "is_empty": is_emp,
            "_wealth0": np.asarray(wealth0_arr, dtype=np.float64),
            "_tau": np.full(t_len, tau_val, dtype=np.int64),
        }

    return summary_row, trace_dict


def _run_job(
    job: tuple[
        str, str, dict[str, Any], str, float, int, int, int, float, float, bool, str | None
    ],
) -> tuple[str, dict[str, Any], dict[str, np.ndarray] | None]:
    kind, env_name, env_kw, method_key, eps, delay, seed, horizon, alpha, max_width, rec_trace, exp_name = job
    method = _make_method(method_key, max_width=max_width, eps=eps, delay=delay)
    summary, trace = run_trajectory(
        env_name,
        method,
        seed=seed,
        horizon=horizon,
        alpha=alpha,
        env_kwargs=env_kw,
        record_trace=rec_trace,
        experiment=exp_name or "main",
    )
    return kind, summary, trace


def _strip_private(row: dict[str, Any], schema: pa.Schema) -> dict[str, Any]:
    return {name: row[name] for name in schema.names}


def _write_parquet(rows: list[dict[str, Any]], path: Path, schema: pa.Schema) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = [_strip_private(r, schema) for r in rows]
    table = pa.Table.from_pylist(cleaned, schema=schema)
    pq.write_table(table, path)


def _write_trace_parquet(traces: list[dict[str, np.ndarray]], path: Path, schema: pa.Schema) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tables = [pa.table({name: t[name] for name in schema.names}, schema=schema) for t in traces]
    pq.write_table(pa.concat_tables(tables), path)


RUNS_SCHEMA = pa.schema(
    [
        ("experiment", pa.string()),
        ("env", pa.string()),
        ("method", pa.string()),
        ("seed", pa.int64()),
        ("T", pa.int64()),
        ("alpha", pa.float64()),
        ("true_beta", pa.float64()),
        ("eps", pa.float64()),
        ("tau", pa.int64()),
        ("w_exo", pa.float64()),
        ("marginal_coverage", pa.float64()),
        ("worst_window_coverage", pa.float64()),
        ("group0_coverage", pa.float64()),
        ("group1_coverage", pa.float64()),
        ("mean_width", pa.float64()),
        ("median_width", pa.float64()),
        ("p95_width", pa.float64()),
        ("vacuous_rate", pa.float64()),
        ("empty_rate", pa.float64()),
        ("q_total_variation", pa.float64()),
        ("alarm_triggered", pa.bool_()),
        ("alarm_step", pa.int64()),
        ("alarm_detection_delay", pa.float64()),
        ("false_alarm_rate", pa.float64()),
    ]
)

TRACES_SCHEMA = pa.schema(
    [
        ("experiment", pa.string()),
        ("env", pa.string()),
        ("method", pa.string()),
        ("seed", pa.int64()),
        ("t", pa.int64()),
        ("group", pa.int64()),
        ("w_exo", pa.float64()),
        ("q_target", pa.float64()),
        ("q_deployed", pa.float64()),
        ("score", pa.float64()),
        ("covered", pa.bool_()),
        ("true_beta", pa.float64()),
        ("beta_hat", pa.float64()),
        ("beta_ci_low", pa.float64()),
        ("beta_ci_high", pa.float64()),
        ("alarm", pa.bool_()),
        ("width", pa.float64()),
        ("is_vacuous", pa.bool_()),
        ("is_empty", pa.bool_()),
    ]
)

PHASE_SCHEMA = pa.schema(
    [
        ("grid_type", pa.string()),
        ("true_beta", pa.float64()),
        ("eps", pa.float64()),
        ("tau", pa.int64()),
        ("method", pa.string()),
        ("seed", pa.int64()),
        ("marginal_coverage", pa.float64()),
        ("worst_window_coverage", pa.float64()),
        ("vacuous_rate", pa.float64()),
        ("mean_width", pa.float64()),
        ("q_total_variation", pa.float64()),
        ("beta_hat_final", pa.float64()),
        ("alarm_triggered", pa.bool_()),
        ("false_alarm_rate", pa.float64()),
    ]
)

V02_MIXTURE_SCHEMA = pa.schema(
    [
        ("alpha", pa.float64()),
        ("w_exo", pa.float64()),
        ("true_beta", pa.float64()),
        ("method", pa.string()),
        ("seed", pa.int64()),
        ("marginal_coverage", pa.float64()),
        ("worst_window_coverage", pa.float64()),
        ("mean_width", pa.float64()),
        ("vacuous_rate", pa.float64()),
        ("empty_rate", pa.float64()),
        ("q_total_variation", pa.float64()),
    ]
)

V02_POGO_DELAY_SCHEMA = pa.schema(
    [
        ("tau", pa.int64()),
        ("true_beta", pa.float64()),
        ("method", pa.string()),
        ("seed", pa.int64()),
        ("marginal_coverage", pa.float64()),
        ("worst_window_coverage", pa.float64()),
        ("mean_width", pa.float64()),
        ("vacuous_rate", pa.float64()),
        ("empty_rate", pa.float64()),
        ("q_total_variation", pa.float64()),
    ]
)

V02_POGO_TRACE_SCHEMA = pa.schema(
    [
        ("t", pa.int64()),
        ("tau", pa.int64()),
        ("method", pa.string()),
        ("q_target", pa.float64()),
        ("q_deployed", pa.float64()),
        ("score", pa.float64()),
        ("covered", pa.bool_()),
        ("wealth_0", pa.float64()),
        ("is_vacuous", pa.bool_()),
        ("is_empty", pa.bool_()),
    ]
)

V02_UNCLAMPED_SCHEMA = pa.schema(
    [
        ("true_beta", pa.float64()),
        ("method", pa.string()),
        ("seed", pa.int64()),
        ("marginal_coverage", pa.float64()),
        ("worst_window_coverage", pa.float64()),
        ("mean_width", pa.float64()),
        ("vacuous_rate", pa.float64()),
        ("empty_rate", pa.float64()),
        ("q_total_variation", pa.float64()),
        ("beta_hat_final", pa.float64()),
        ("alarm_triggered", pa.bool_()),
        ("false_alarm_rate", pa.float64()),
    ]
)

V02_EC_ACI_SCHEMA = pa.schema(
    [
        ("true_beta", pa.float64()),
        ("method", pa.string()),
        ("seed", pa.int64()),
        ("marginal_coverage", pa.float64()),
        ("post_jump_cov", pa.float64()),
        ("worst_window_coverage", pa.float64()),
        ("recovery_steps", pa.float64()),
        ("mean_width", pa.float64()),
        ("vacuous_rate", pa.float64()),
        ("q_total_variation", pa.float64()),
        ("mean_gamma_eff", pa.float64()),
        ("alarm_triggered", pa.bool_()),
        ("false_alarm_rate", pa.float64()),
    ]
)


def _execute_jobs(jobs: list[Any], workers: int | None) -> list[Any]:
    n_workers = workers if workers is not None else min(4, os.cpu_count() or 1)
    if n_workers <= 1:
        return [_run_job(j) for j in jobs]
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
        return list(pool.map(_run_job, jobs, chunksize=8))


def run_v02_suite(
    out_dir: Path,
    *,
    n_seeds: int = 20,
    quick: bool = False,
    workers: int | None = None,
) -> dict[str, Path]:
    """Execute the 4 substantive v0.2 contribution experiments."""
    t0 = time.perf_counter()
    if quick:
        n_seeds = min(n_seeds, 4)
        t_mix = t_delay = t_unc = 1200
        t_ec = 1500
        alphas = [0.10, 0.20]
        w_exos = [0.0, 0.60, 0.80, 0.92]
        taus = [0, 5, 25]
        unc_betas = [0.8, 1.25, 1.4]
        ec_betas = [0.0, 0.7]
    else:
        t_mix = t_delay = t_unc = 4000
        t_ec = 5000
        alphas = [0.05, 0.10, 0.20, 0.30]
        w_exos = [0.0, 0.2, 0.4, 0.6, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.92, 0.95, 0.98]
        taus = [0, 1, 5, 10, 25, 50]
        unc_betas = [0.8, 1.0, 1.25, 1.4]
        ec_betas = [0.0, 0.5, 0.7, 0.85]

    jobs: list[Any] = []

    # 1. Mixture-Tail Stability Law: alpha x w_exo at beta=1.3, unclamped (q_ref=0.0)
    for alpha in alphas:
        for w_exo in w_exos:
            for mkey in ("ACI(g=0.02)", "ConformalPID", "POGO"):
                for seed in range(n_seeds):
                    jobs.append(
                        (
                            "v02_mix",
                            "strategic_credit",
                            {
                                "beta": 1.3,
                                "w_exo": w_exo,
                                "q_ref": 0.0,
                                "score_floor": None,
                                "max_width": 35.0,
                            },
                            mkey,
                            0.0,
                            0,
                            seed,
                            t_mix,
                            alpha,
                            35.0,
                            False,
                            "v02_mixture_alpha",
                        )
                    )

    # 2. POGO delay bankruptcy vs PhaseSplit(POGO) vs DampedPOGO vs ACI
    for tau in taus:
        for mkey in ("POGO", "PhaseSplit(POGO)", "DampedPOGO", "ACI(g=0.02)"):
            for seed in range(n_seeds):
                rec = seed == 0 and tau == 25
                jobs.append(
                    (
                        "v02_delay",
                        "exogenous",
                        {"beta": 0.0, "tau": tau, "max_width": 35.0},
                        mkey,
                        0.0,
                        tau,
                        seed,
                        t_delay,
                        0.10,
                        35.0,
                        rec,
                        "v02_pogo_delay",
                    )
                )

    # 3. Unclamped high-beta comparison (removes zero-clamped basin at beta=1.4 & SplitCP)
    for beta in unc_betas:
        for mkey in ("SplitCP", "ACI(g=0.02)", "DtACI", "ConformalPID", "POGO", "ElasticityCP(ACI)"):
            for seed in range(n_seeds):
                jobs.append(
                    (
                        "v02_unc",
                        "strategic_credit",
                        {"beta": beta, "q_ref": 0.0, "score_floor": None, "max_width": 35.0},
                        mkey,
                        0.25 if mkey == "ElasticityCP(ACI)" else 0.0,
                        0,
                        seed,
                        t_unc,
                        0.10,
                        35.0,
                        False,
                        "v02_unclamped_high_beta",
                    )
                )

    # 4. EC-ACI ablation: +2.5 exogenous jump at t=T//2 inside 0 <= beta < 1 (unclamped, cap=60)
    ec_methods: list[tuple[str, float]] = [
        ("ACI(g=0.02)", 0.0),
        ("DtACI", 0.0),
        ("ConformalPID", 0.0),
        ("ElasticityCP(ACI)", 0.25),
        ("EC-ACI", 0.25),
        ("EC-ACI", 0.50),
    ]
    for beta in ec_betas:
        for mkey, eps in ec_methods:
            for seed in range(n_seeds):
                jobs.append(
                    (
                        "v02_ec",
                        "strategic_credit",
                        {
                            "beta": beta,
                            "q_ref": 5.0,
                            "score_floor": None,
                            "max_width": 60.0,
                            "score_jump": 2.5,
                            "score_jump_step": t_ec // 2,
                        },
                        mkey,
                        eps,
                        0,
                        seed,
                        t_ec,
                        0.10,
                        60.0,
                        False,
                        "v02_ec_aci_ablation",
                    )
                )

    results = _execute_jobs(jobs, workers=workers)

    mix_rows: list[dict[str, Any]] = []
    delay_rows: list[dict[str, Any]] = []
    pogo_traces: list[dict[str, np.ndarray]] = []
    unc_rows: list[dict[str, Any]] = []
    ec_rows: list[dict[str, Any]] = []

    for kind, s, tr in results:
        if kind == "v02_mix":
            mix_rows.append(s)
        elif kind == "v02_delay":
            delay_rows.append(s)
            if tr is not None:
                pogo_traces.append(
                    {
                        "t": tr["t"],
                        "tau": tr["_tau"],
                        "method": tr["method"],
                        "q_target": tr["q_target"],
                        "q_deployed": tr["q_deployed"],
                        "score": tr["score"],
                        "covered": tr["covered"],
                        "wealth_0": tr["_wealth0"],
                        "is_vacuous": tr["is_vacuous"],
                        "is_empty": tr["is_empty"],
                    }
                )
        elif kind == "v02_unc":
            s["beta_hat_final"] = s["_beta_hat_final"]
            unc_rows.append(s)
        elif kind == "v02_ec":
            s["post_jump_cov"] = s["_post_jump_cov"]
            s["recovery_steps"] = s["_recovery_steps"]
            s["mean_gamma_eff"] = s["_mean_gamma_eff"]
            ec_rows.append(s)

    p_mix = out_dir / "v02_mixture_alpha.parquet"
    p_delay = out_dir / "v02_pogo_delay.parquet"
    p_wtr = out_dir / "v02_pogo_wealth_trace.parquet"
    p_unc = out_dir / "v02_unclamped_high_beta.parquet"
    p_ec = out_dir / "v02_ec_aci_ablation.parquet"

    _write_parquet(mix_rows, p_mix, V02_MIXTURE_SCHEMA)
    _write_parquet(delay_rows, p_delay, V02_POGO_DELAY_SCHEMA)
    _write_trace_parquet(pogo_traces, p_wtr, V02_POGO_TRACE_SCHEMA)
    _write_parquet(unc_rows, p_unc, V02_UNCLAMPED_SCHEMA)
    _write_parquet(ec_rows, p_ec, V02_EC_ACI_SCHEMA)

    elapsed = time.perf_counter() - t0
    print(
        f"Completed v0.2 suite in {elapsed:.1f}s | "
        f"mix={len(mix_rows)}, delay={len(delay_rows)}, w_trace={sum(int(t['t'].size) for t in pogo_traces)}, "
        f"unclamped={len(unc_rows)}, ec_aci={len(ec_rows)}"
    )
    print_v02_summary(p_mix, p_delay, p_unc, p_ec)
    return {
        "v02_mixture_alpha": p_mix,
        "v02_pogo_delay": p_delay,
        "v02_pogo_wealth_trace": p_wtr,
        "v02_unclamped_high_beta": p_unc,
        "v02_ec_aci_ablation": p_ec,
    }


def run_suite(
    out_dir: Path,
    *,
    n_seeds: int = 20,
    phase_seeds: int = 10,
    horizon: int = 5000,
    alpha: float = 0.10,
    quick: bool = False,
    workers: int | None = None,
) -> dict[str, Path]:
    """Run v0.1 main benchmark, illusion, w_exo damping sweep (with w_exo in traces), and phase grids."""
    t0 = time.perf_counter()
    if quick:
        n_seeds = min(n_seeds, 4)
        phase_seeds = min(phase_seeds, 3)
        horizon = min(horizon, 1200)

    max_width = 35.0
    jobs: list[Any] = []

    main_envs: list[tuple[str, dict[str, Any], str]] = [
        ("exogenous", {}, "main"),
        ("eta_congestion", {}, "main"),
        ("routing_feedback", {}, "main"),
        ("strategic_credit", {"beta": 0.6}, "main"),
        ("regime_jump", {"beta_pre": 0.3, "beta": 1.2, "jump_step": horizon // 2}, "main"),
        ("strategic_credit", {"beta": 1.25}, "illusion_high_beta"),
    ]
    for env_name, env_kw, exp_name in main_envs:
        for method_key in ALL_METHOD_KEYS:
            for seed in range(n_seeds):
                jobs.append(
                    ("run", env_name, env_kw, method_key, 0.25, 0, seed, horizon, alpha, max_width, seed == 0, exp_name)
                )

    w_exo_values = [0.0, 0.2, 0.4, 0.6, 0.8]
    damp_keys = ("ACI(g=0.02)", "ConformalPID", "POGO", "ElasticityCP(ACI)")
    for w_exo in w_exo_values:
        for method_key in damp_keys:
            for seed in range(n_seeds):
                rec = seed == 0 and w_exo in {0.0, 0.4, 0.8}
                jobs.append(
                    (
                        "run",
                        "strategic_credit",
                        {"beta": 1.3, "w_exo": w_exo},
                        method_key,
                        0.25,
                        0,
                        seed,
                        horizon,
                        alpha,
                        max_width,
                        rec,
                        "w_exo_damping",
                    )
                )

    beta_eps_betas = [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4]
    eps_values = [0.02, 0.05, 0.10, 0.25, 0.50]
    if quick:
        beta_eps_betas = [0.0, 0.6, 1.0, 1.2]
        eps_values = [0.05, 0.25]
    for beta in beta_eps_betas:
        for eps in eps_values:
            for seed in range(phase_seeds):
                jobs.append(
                    (
                        "beta_eps",
                        "strategic_credit",
                        {"beta": beta, "tau": 0},
                        "ElasticityCP(ACI)",
                        eps,
                        0,
                        seed,
                        horizon,
                        alpha,
                        max_width,
                        False,
                        "phase_beta_eps",
                    )
                )

    beta_tau_betas = [0.0, 0.3, 0.6, 0.8, 0.9, 1.0, 1.2, 1.4]
    tau_values = [0, 1, 5, 10, 25, 50]
    if quick:
        beta_tau_betas = [0.0, 0.6, 1.0, 1.2]
        tau_values = [0, 10]
    for beta in beta_tau_betas:
        for tau in tau_values:
            for method_key in ("ACI(g=0.02)", "ConformalPID", "POGO"):
                for seed in range(phase_seeds):
                    jobs.append(
                        (
                            "beta_tau",
                            "strategic_credit",
                            {"beta": beta, "tau": tau},
                            method_key,
                            0.0,
                            0,
                            seed,
                            horizon,
                            alpha,
                            max_width,
                            False,
                            "phase_beta_tau",
                        )
                    )

    results = _execute_jobs(jobs, workers=workers)

    runs_rows: list[dict[str, Any]] = []
    traces: list[dict[str, np.ndarray]] = []
    phase_rows: list[dict[str, Any]] = []

    for kind, summary, trace in results:
        if kind == "run":
            runs_rows.append(summary)
            if trace is not None:
                traces.append(trace)
        else:
            phase_rows.append(
                {
                    "grid_type": kind,
                    "true_beta": summary["true_beta"],
                    "eps": summary["eps"] if kind == "beta_eps" else 0.0,
                    "tau": summary["tau"],
                    "method": summary["method"],
                    "seed": summary["seed"],
                    "marginal_coverage": summary["marginal_coverage"],
                    "worst_window_coverage": summary["worst_window_coverage"],
                    "vacuous_rate": summary["vacuous_rate"],
                    "mean_width": summary["mean_width"],
                    "q_total_variation": summary["q_total_variation"],
                    "beta_hat_final": summary["_beta_hat_final"] if kind == "beta_eps" else math.nan,
                    "alarm_triggered": summary["alarm_triggered"] if kind == "beta_eps" else False,
                    "false_alarm_rate": summary["false_alarm_rate"] if kind == "beta_eps" else math.nan,
                }
            )

    runs_path = out_dir / "runs.parquet"
    traces_path = out_dir / "traces.parquet"
    phase_path = out_dir / "phase_grid.parquet"

    _write_parquet(runs_rows, runs_path, RUNS_SCHEMA)
    _write_trace_parquet(traces, traces_path, TRACES_SCHEMA)
    _write_parquet(phase_rows, phase_path, PHASE_SCHEMA)

    elapsed = time.perf_counter() - t0
    print(
        f"Completed v0.1 suite in {elapsed:.1f}s | "
        f"runs={len(runs_rows)}, traces={sum(int(t['t'].size) for t in traces)}, phase={len(phase_rows)}"
    )
    print_summary(runs_path)
    return {"runs": runs_path, "traces": traces_path, "phase_grid": phase_path}


def print_summary(runs_path: Path) -> None:
    """Query results/runs.parquet with DuckDB and print bootstrap 95% CI summaries."""
    con = duckdb.connect()
    rows = con.execute(
        """
        SELECT experiment, env, method,
               LIST(marginal_coverage) AS covs,
               LIST(worst_window_coverage) AS ww_covs,
               LIST(mean_width) AS widths,
               LIST(vacuous_rate) AS vacs,
               LIST(q_total_variation) AS tvs,
               AVG(CASE WHEN alarm_triggered THEN 1.0 ELSE 0.0 END) AS alm_rate,
               LIST(false_alarm_rate) AS fars
        FROM read_parquet(?)
        WHERE experiment IN ('main', 'illusion_high_beta')
        GROUP BY experiment, env, method
        ORDER BY experiment, env, method
        """,
        [str(runs_path)],
    ).fetchall()
    con.close()

    header = (
        f"{'exp':<18} {'env':<17} {'method':<25} "
        f"{'cov [95% CI]':<22} {'worstW':<8} {'width':<7} {'vac%':<6} {'TV':<8} {'alm%':<5} {'FAR':<5}"
    )
    print("\n" + header)
    print("-" * len(header))
    for exp, env, method, covs, ww_covs, widths, vacs, tvs, alm_rate, fars in rows:
        cm, cl, ch = bootstrap_ci(np.asarray(covs, dtype=np.float64), n_boot=1000, seed=0)
        wm, _, _ = bootstrap_ci(np.asarray(ww_covs, dtype=np.float64), n_boot=500, seed=0)
        wd, _, _ = bootstrap_ci(np.asarray(widths, dtype=np.float64), n_boot=500, seed=0)
        vc, _, _ = bootstrap_ci(np.asarray(vacs, dtype=np.float64), n_boot=500, seed=0)
        tv, _, _ = bootstrap_ci(np.asarray(tvs, dtype=np.float64), n_boot=500, seed=0)
        far_arr = np.asarray([np.nan if x is None else x for x in fars], dtype=np.float64)
        far_val = float(np.nanmean(far_arr)) if np.any(np.isfinite(far_arr)) else math.nan
        far_str = f"{far_val:4.2f}" if math.isfinite(far_val) else "  - "
        print(
            f"{exp:<18} {env:<17} {method:<25} "
            f"{cm:.3f} [{cl:.3f},{ch:.3f}] "
            f"{wm:6.3f}   {wd:6.2f}  {100.0 * vc:5.1f}  {tv:7.0f}  {100.0 * alm_rate:4.0f}  {far_str}"
        )


def print_v02_summary(p_mix: Path, p_delay: Path, p_unc: Path, p_ec: Path) -> None:
    """Print concise DuckDB summaries for all 4 v0.2 contribution experiments."""
    con = duckdb.connect()
    print("\n=== v0.2 Exp 1: Mixture-Tail Cliff (ACI g=0.02, beta=1.3, unclamped) ===")
    for r in con.execute(
        """
        SELECT alpha, w_exo, AVG(marginal_coverage), AVG(vacuous_rate), AVG(mean_width)
        FROM read_parquet(?) WHERE method='ACI(g=0.02)'
        GROUP BY alpha, w_exo ORDER BY alpha, w_exo
        """,
        [str(p_mix)],
    ).fetchall():
        print(f"alpha={r[0]:.2f} w_exo={r[1]:.2f} | cov={r[2]:.3f} vac={100*r[3]:5.1f}% w={r[4]:5.2f}")

    print("\n=== v0.2 Exp 2: POGO Delay Fix (beta=0.0, exogenous) ===")
    for r in con.execute(
        """
        SELECT tau, method, AVG(marginal_coverage), AVG(worst_window_coverage), AVG(vacuous_rate), AVG(mean_width), AVG(q_total_variation)
        FROM read_parquet(?) GROUP BY tau, method ORDER BY tau, method
        """,
        [str(p_delay)],
    ).fetchall():
        print(f"tau={r[0]:2d} {r[1]:<18} | cov={r[2]:.3f} worst={r[3]:.3f} vac={100*r[4]:5.1f}% w={r[5]:5.2f} tv={r[6]:6.0f}")

    print("\n=== v0.2 Exp 3: Unclamped High-Beta (q_ref=0, score_floor=None) ===")
    for r in con.execute(
        """
        SELECT true_beta, method, AVG(marginal_coverage), AVG(vacuous_rate), AVG(empty_rate), AVG(mean_width), AVG(beta_hat_final), AVG(CAST(alarm_triggered AS INT))
        FROM read_parquet(?) GROUP BY true_beta, method ORDER BY true_beta, method
        """,
        [str(p_unc)],
    ).fetchall():
        bh = f"{r[6]:.2f}" if r[6] is not None and math.isfinite(r[6]) else "  - "
        print(f"beta={r[0]:.2f} {r[1]:<25} | cov={r[2]:.3f} vac={100*r[3]:5.1f}% emp={100*r[4]:5.1f}% w={r[5]:5.2f} bhat={bh} alm={100*r[7]:3.0f}%")

    print("\n=== v0.2 Exp 4: EC-ACI Ablation (+2.5 jump @ T/2, cap=60, unclamped) ===")
    for r in con.execute(
        """
        SELECT true_beta, method, AVG(marginal_coverage), AVG(post_jump_cov), AVG(worst_window_coverage),
               MEDIAN(recovery_steps) FILTER (WHERE isfinite(recovery_steps)),
               AVG(mean_width), AVG(mean_gamma_eff), AVG(CAST(alarm_triggered AS INT))
        FROM read_parquet(?) GROUP BY true_beta, method ORDER BY true_beta, method
        """,
        [str(p_ec)],
    ).fetchall():
        rec = f"{r[5]:5.0f}" if r[5] is not None and math.isfinite(r[5]) else "  nan"
        ge = f"{r[7]:.3f}" if r[7] is not None and math.isfinite(r[7]) else "  -  "
        print(f"beta={r[0]:.2f} {r[1]:<25} | cov={r[2]:.3f} post={r[3]:.3f} worst={r[4]:.3f} rec={rec} w={r[6]:5.2f} geff={ge} alm={100*r[8]:3.0f}%")
    con.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run conformal-loop closed-loop experiments.")
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--phase-seeds", type=int, default=10)
    parser.add_argument("--horizon", type=int, default=5000)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--quick", action="store_true", help="Fast smoke run.")
    parser.add_argument("--v02-only", action="store_true", help="Run only the 4 v0.2 contribution experiments.")
    parser.add_argument("--v01-only", action="store_true", help="Run only the v0.1 suite (regenerates traces.parquet with w_exo).")
    args = parser.parse_args()

    if args.v02_only:
        run_v02_suite(args.out_dir, n_seeds=args.seeds, quick=args.quick, workers=args.workers)
    elif args.v01_only:
        run_suite(
            args.out_dir,
            n_seeds=args.seeds,
            phase_seeds=args.phase_seeds,
            horizon=args.horizon,
            alpha=args.alpha,
            quick=args.quick,
            workers=args.workers,
        )
    else:
        run_suite(
            args.out_dir,
            n_seeds=args.seeds,
            phase_seeds=args.phase_seeds,
            horizon=args.horizon,
            alpha=args.alpha,
            quick=args.quick,
            workers=args.workers,
        )
        run_v02_suite(args.out_dir, n_seeds=args.seeds, quick=args.quick, workers=args.workers)


if __name__ == "__main__":
    main()
