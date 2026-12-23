# conformal-loop

**Closed-loop benchmark, failure-mode discoveries, and drop-in stabilizers for online conformal prediction under performative feedback.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-1B4F91.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-17191C.svg)](pyproject.toml)
[![Interactive Playground](https://img.shields.io/badge/Live_Demo-Interactive_Playground-D63B24.svg)](https://qqqq5910.github.io/conformal-loop/)

> When deployed uncertainty intervals change the future (e.g., navigation ETAs causing congestion, wait-time signs shifting arrivals, risk thresholds altering borrower outcomes), standard online conformal algorithms (`ACI`, `DtACI`, `ConformalPID`, `POGO`) can still look healthy on aggregate averages while **collapsing into vacuous caps, delayed bankruptcy oscillations, or broken tails**.

`conformal-loop` is a lightweight, **zero-LLM, zero-telemetry**, pure-Python (`NumPy` / `SciPy` / `DuckDB` / `Parquet`) research repository — plus a **28 KB zero-dependency interactive browser playground** ([`docs/index.html`](docs/index.html)) — built for reproducible experimentation.

---

## Live Interactive Playground

Try breaking **`POGO`** with delayed feedback (`τ = 25`), rescuing it with **`PhaseSplit`**, and dragging un-reactive holdout share **`w_exo`** past **`1 − α`** directly in your browser (0.1 s load, zero external CDNs, 100% client-side):

**→ https://qqqq5910.github.io/conformal-loop/**

---

## Three Core Contributions & Verified Findings (`v0.2`, 20 seeds each)

### 1. Mixture-Tail Stability Law: Conformal Quantiles Break Unless `w_exo > 1 − α`

In performative *mean-risk* minimization ([Lee & Zrnic, arXiv:2606.07890](https://arxiv.org/abs/2606.07890)), mixing in a small un-reactive holdout cohort (`w_exo > 1 − 1/β`, e.g., **23%** at `β = 1.30`) damps feedback contraction.

**For conformal quantiles, that intuition fails completely.** As long as reactive mass exceeds `α` (`1 − w_exo > α`), the upper tail stays pinned above the width cap — so coverage plateaus at **`≈ w_exo`** and vacuous-set rate stays **~98–100%** until **`w_exo > 1 − α`**:

![Figure 5: Mixture-Tail Stability Law across α = 0.05, 0.10, 0.20, 0.30](figures/fig5_mixture_tail_alpha_cliff.png)

| Target `1 − α` | Predicted Cliff `w* = 1 − α` | Below Cliff (`ACI γ=0.02`, 20 seeds) | At Cliff | Above Cliff |
| :---: | :---: | :---: | :---: | :---: |
| **95%** (`α = 0.05`) | **95%** | `96.3%` vacuous `@ w=0.92` | `37.8%` `@ w=0.95` | **`2.1%`** `@ w=0.98` (`cov 94.7%`) |
| **90%** (`α = 0.10`) | **90%** | `99.6%` vacuous `@ w=0.85` | `43.8%` `@ w=0.90` | **`1.0%`** `@ w=0.95` (`cov 89.9%`) |
| **80%** (`α = 0.20`) | **80%** | `99.6%` vacuous `@ w=0.75` | `50.7%` `@ w=0.80` | **`2.4%`** `@ w=0.85` (`cov 80.0%`) |
| **70%** (`α = 0.30`) | **70%** | `98.3%` vacuous `@ w=0.65` | `49.9%` `@ w=0.70` | **`1.3%`** `@ w=0.75` (`cov 70.0%`) |

*(Same cliff confirmed on `POGO` and `ConformalPID`. Unclamped signed linear scores `score_floor=None`, `β = 1.30`, `T = 4,000`. See the 6-line proof in [`METHODOLOGY.md`](METHODOLOGY.md).)*

---

### 2. Delayed-Feedback Bankruptcy in Raw `POGO` + Drop-In `PhaseSplit` & `DampedPOGO` Fixes

Even with **zero performativity (`β = 0.0`, purely exogenous data)**, parameter-free betting OCP (**`POGO`**, [Bharti et al., arXiv:2606.00419v5](https://arxiv.org/abs/2606.00419)) suffers severe **wealth blowup and bankruptcy** under delayed feedback `τ`. Because initial `β₀ = +4.44` at `α = 0.10`, each miss multiplies wealth by `5×` — `τ` stale misses compound as `~5^τ`, driving `W₀` from `1.00e+06` (cap) straight down to **`2.59e-35`** in alternating ping-pong waves.

![Figure 6: Raw POGO wealth explosion/bankruptcy under delay τ and PhaseSplit / DampedPOGO fixes](figures/fig6_pogo_delay_fix.png)

| Delay `τ` (`β = 0`, 20 seeds) | Raw `POGO` | **`PhaseSplit(POGO, τ)`** (interleaved) | **`DampedPOGO`** (fractional Kelly) | `ACI (γ = 0.02)` |
| :---: | :---: | :---: | :---: | :---: |
| `τ = 5` | `cov 86.3%`, `vac 13.6%`, `TV 5,080` | `cov 85.4%`, **`vac 0.0%`**, `TV 6,076` | `cov 85.5%`, **`vac 0.0%`**, **`TV 1,005`** | `cov 89.7%`, `vac 0.9%`, `TV 631` |
| `τ = 10` | `cov 84.5%`, `vac 56.9%`, `TV 3,576` | `cov 83.9%`, **`vac 0.1%`**, `TV 7,123` | `cov 83.7%`, **`vac 0.0%`**, **`TV 796`** | `cov 89.5%`, `vac 1.2%`, `TV 977` |
| `τ = 25` | `cov 71.8%`, **`vac 68.3%`**, `worst 29.5%` | **`cov 81.1%`**, **`vac 0.1%`**, **`worst 48.1%`** | `cov 80.0%`, **`vac 0.0%`**, **`TV 557`** | `cov 88.7%`, `vac 2.3%`, `worst 60.2%` |
| `τ = 50` | `cov 55.0%`, **`vac 54.3%`**, `worst 0.0%` | **`cov 77.9%`**, **`vac 0.0%`**, **`worst 43.5%`** | `cov 75.4%`, **`vac 0.2%`**, **`TV 407`** | `cov 87.8%`, `vac 3.4%`, `worst 40.0%` |

- **`PhaseSplit(base_factory, delay)`** is a **drop-in generic wrapper** generalizing interleaved-phase updates from `ACI` (`arXiv:2609.07251`) to betting/portfolio OCP (`W₀` stays in `[0.333, 9.88]` at `τ = 25`). *Tradeoff:* each sub-instance sees `T/(τ+1)` cold-start steps, raising total variation (`TV`).
- **`DampedPOGO`** suppresses `TV` **4.4× vs. raw `POGO` and 15–25× vs. `PhaseSplit`** with `0.0%–0.2%` vacuous sets, *at the cost of lower worst-window coverage at `τ = 25–50`*.

---

### 3. Local Elasticity Probing (`ElasticityAwareCP`) & Honest `EC-ACI` Ablation

Global Total Variation sensitivity `L` ([Mahrous & Di Pietro, arXiv:2611.05277](https://arxiv.org/abs/2611.05277)) is **not directly estimable** from tiny threshold perturbations or `0/1` coverage indicators in finite streams (`~28K` binary samples just to detect `Δp = 0.01`). Instead, `ElasticityAwareCP` deploys centered Rademacher threshold randomization (`q_dep = q_center ± ε`) with drift-canceling continuous residual differences to estimate **local continuous score-response elasticity** `β̂ = dE[S_t] / dq_t` with heteroskedasticity-robust 95% CIs (`β̂ ≠ L_TV` — we never conflate them!).

| ![Figure 1: Capped feedback runaway at β = 1.25](figures/fig1_ninety_percent_illusion.png) | ![Figure 2: β × ε probe error and β × τ phase transition](figures/fig2_phase_heatmap.png) |
| :---: | :---: |
| *Fig 1: At `β = 1.25` with cap `35`, every online method pins at cap (`98–99%` vacuous, `0.7–1.7%` cov).* | *Fig 2: Sharp `β = 1.0` cliff (right); hatched blind zone honestly flags `ε ≤ 0.05` noise dominance (left).* |

| ![Figure 3: Real-time β = 0.3 → 1.2 regime-jump alarm](figures/fig3_regime_jump_timeline.png) | ![Figure 4: Exogenous holdout sweep at β = 1.30](figures/fig4_exogenous_damping.png) |
| :---: | :---: |
| *Fig 3: `0.0%` false alarms pre-jump; `15/20` (`75%`) alarms fire post-jump (median delay `718` steps).* | *Fig 4: Initial clamped test revealing the holdout failure & bimodal mixture SE inflation.* |

#### Honest `EC-ACI` (`safe_mode="compensate"`) Ablation — Wins **and** Losses

![Figure 7: Honest EC-ACI ablation across β = 0.0, 0.5, 0.7, 0.85](figures/fig7_ec_aci_ablation.png)

Inside the damped regime (`0 ≤ β < 1`, exogenous `+2.5` score jump at `t = 2,500`, 20 seeds):
- **Where `EC-ACI (ε = 0.5)` wins:** Raises **worst-window coverage** vs. `ACI(γ=0.02)` by **`+4.8 pp` at `β = 0.5`** (`81.3%` vs. `76.5%`) and **`+4.2 pp` at `β = 0.7`** (`79.5%` vs. `75.3%`), with **`0.0%` harm at `β = 0.0`** (`81.4%` vs. `81.2%`) and `+11.6–11.7 pp` over `DtACI` at `β = 0.5–0.7`.
- **Where it loses (no cherry-picking):** Boosted step sizes slightly overshoot after the jump, yielding **slower ±2% settling** (`590 / 556 / 403` mean recovery steps vs. `ACI` `340 / 285 / 272` and `DtACI` `123 / 117 / 113`) and slightly wider intervals (`+0.25–0.29`).

---

## Important Honest Limitations & Traps Documented

1. **Zero-clamped basin (`max(0, s)`):** When scores are clamped at `0.0`, shrinking `q ≈ 0` at `β = 1.4` can look falsely "covered." Running our unclamped companion check (`v02_unclamped_high_beta.parquet`, `score_floor=None`) confirms **all** baselines (`SplitCP`, `ACI`, `DtACI`, `ConformalPID`, `POGO`) hit **`0.0%` coverage (`99.8%–100.0%` vacuous)** at `β = 1.4`, while `ElasticityCP(ACI, ε=0.25)` tracks **`β̂ = 1.38` (`100%` alarms)**.
2. **One-sided boundary clipping bias:** Centering the Rademacher probe inside `[ε, max_width - ε]` is essential — naive post-hoc clipping at `max_width` drops the `+ε` arm and biases `β̂` down by `0.5×` precisely when feedback hits the ceiling.
3. **Probe amplitude & mixture variance:** Tiny probes (`ε ≤ 0.05`) are buried in noise (`MAE = 0.78–3.24`, `10–50%` false alarms); bimodal reactive/exogenous mixtures inflate Rademacher `β̂` SD (`±3.58–3.89` at `w_exo = 40–80%`).
4. **Ethics & scope:** Only randomize thresholds where `±ε` perturbations are benign (never high-stakes clinical/safety cutoffs). See [`SAFETY.md`](SAFETY.md).

---

## Quickstart & Full Reproduction

```bash
git clone https://github.com/Qqqq5910/conformal-loop.git
cd conformal-loop

uv sync --dev
uv run ruff check src tests
uv run pytest -v                              # 22/22 unit & regression tests
uv run python -m conformal_loop.runner        # writes 8 reproducible Parquet ledgers to results/
uv run python -m conformal_loop.plotting      # renders all 7 figures (300-DPI PNG + SVG) to figures/
```

### Repository Layout

```text
src/conformal_loop/
  types.py        # Shared StepObs, OnlineMethod protocol, schema definitions
  envs.py         # 5 closed-loop simulators (exogenous, eta_congestion, routing, strategic_credit, regime_jump)
  methods.py      # SplitCP, ACI, DtACI, ConformalPID, POGO (verbatim), MF-PCP, PhaseSplit, DampedPOGO
  elasticity.py   # ElasticityAwareCP (centered Rademacher probe, HC0 SE/CI, warn_only & EC-ACI compensate)
  metrics.py      # Coverage, worst-window, vacuous/empty rate, TV, alarm delay/FAR, bootstrap CIs
  runner.py       # Parallel multi-seed experiment runner (spawn context) + DuckDB summary tables
  plotting.py     # Publication-grade Matplotlib renderer for Figures 1–7
tests/            # 22 deterministic unit & regression tests
docs/index.html   # 28 KB standalone zero-CDN interactive playground
figures/          # Rendered 300-DPI PNG figures shown above
METHODOLOGY.md    # Derivations, 6-line Mixture-Tail proof, POGO 5^tau analysis, caveats
SAFETY.md         # Ethical probing limits & non-advice disclaimers
DATA_LICENSES.md  # 100% synthetic seeded generators (zero PII / zero external datasets)
CITATION.cff      # CFF 1.2.0 citation metadata
NOTICE            # Literature attributions
```

---

## References & License

- **Bharti, Pal, Teneggi, & Sulam (2026)** — *Parameter-Free and Group Conditional Online Conformal Prediction* (`POGO`), [`arXiv:2606.00419v5`](https://arxiv.org/abs/2606.00419) ([`beepulbharti/pogo`](https://github.com/beepulbharti/pogo))
- **Mahrous & Di Pietro (2026)** — *Conformal Prediction at Performative Equilibrium: The Price of Performativity* (`MF-PCP`), [`arXiv:2611.05277v1`](https://arxiv.org/abs/2611.05277)
- **Lee & Zrnic (2026)** — *Partially Performative Prediction*, [`arXiv:2606.07890v1`](https://arxiv.org/abs/2606.07890)
- **Angelopoulos et al. (2023)** — *Conformal PID Control* | **Gibbs & Candès (2021, 2024)** — *ACI* & *DtACI*
- **License:** [`Apache-2.0`](LICENSE) · All data are synthetic seeded simulations; outputs are research diagnostics, not financial, medical, legal, or safety-critical guarantees.
