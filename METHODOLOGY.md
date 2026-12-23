# Methodology & Mathematical Notes

This document records the formal derivations, estimator definitions, simulator assumptions, and explicit limitations behind **`conformal-loop` v0.2**.

---

## 1. Mixture-Tail Stability Law ($w_{\text{exo}} > 1 - \alpha$)

### Setting
Consider a closed-loop deployment emitting threshold $q_t$ and receiving a conformity score $S_t$ drawn from a mixture between an un-reactive exogenous component $P_{\text{exo}}$ (probability $w_{\text{exo}} \in [0, 1]$, independent of $q_t$, with CDF $F_{\text{exo}}$ and quantile function $Q_{\text{exo}}$) and a reactive performative component $D_{\text{react}}(q_t)$ (probability $1 - w_{\text{exo}}$):

$$
D_t(q) = w_{\text{exo}}\, P_{\text{exo}} + (1 - w_{\text{exo}})\, D_{\text{react}}(q).
$$

On the reactive component, take an unclamped linear score response (`score_floor=None`):

$$
S_{\text{react}}(q) = \mu_t + \beta (q - q_{\text{ref}}) + \varepsilon_t,
$$

where $\varepsilon_t$ is zero-mean noise independent of $q$ with CDF $F_\varepsilon$.

### Proof (6 lines)
1. The reactive margin is $S_{\text{react}}(q) - q = (\mu_t - \beta q_{\text{ref}}) + (\beta - 1)q + \varepsilon_t$.
2. When feedback is supercritical ($\beta > 1$), $(\beta - 1)q \to +\infty$ as $q \to +\infty$, so $\mathbb{P}(S_{\text{react}}(q) \le q) = F_\varepsilon\bigl((\beta q_{\text{ref}} - \mu_t) - (\beta - 1)q\bigr) \to 0$.
3. Expanding the mixture coverage at any finite threshold $q$ gives:
   $$\mathbb{P}_{D_t(q)}(S \le q) = w_{\text{exo}}\, F_{\text{exo}}(q) + (1 - w_{\text{exo}})\, \mathbb{P}(S_{\text{react}}(q) \le q).$$
4. Because $F_{\text{exo}}(q) \le 1$, we have $\mathbb{P}_{D_t(q)}(S \le q) \le w_{\text{exo}} + (1 - w_{\text{exo}})\,F_\varepsilon\bigl((\beta q_{\text{ref}} - \mu_t) - (\beta - 1)q\bigr)$.
5. **If $w_{\text{exo}} < 1 - \alpha$:** for all sufficiently large $q$, the reactive term falls below $(1 - \alpha) - w_{\text{exo}}$, so **no finite large threshold achieves target coverage $1 - \alpha$**. Online controllers (`ACI`, `ConformalPID`, `POGO`) chase miscoverage to $q_{\max}$ (vacuous intervals) while coverage plateaus near $w_{\text{exo}}$.
6. **If $w_{\text{exo}} > 1 - \alpha$:** as $\beta \to \infty$ (where $\mathbb{P}(S_{\text{react}}(q) \le q) \to 0$), a finite fixed point exists and converges to:
   $$q^* \to Q_{\text{exo}}\!\left(\frac{1 - \alpha}{w_{\text{exo}}}\right) < \infty.$$

### Contrast with Mean-Risk Damping (`arXiv:2606.07890v1`)
In Lee & Zrnic (`arXiv:2606.07890v1`, Remark 3.3 — where their exogenous mixture weight is denoted $\alpha_t$, renamed $w_{\text{exo}}$ here to avoid clashing with conformal miscoverage $\alpha$), mixing in an exogenous holdout scales the contraction factor linearly by $(1 - w_{\text{exo}})$, so repeated risk minimization stabilizes under the weaker condition $(1 - w_{\text{exo}})\beta < 1$, i.e. $w_{\text{exo}} > 1 - 1/\beta$ (only **23.1%** at $\beta = 1.3$). For **conformal $(1 - \alpha)$-quantiles**, the reactive tail escapes above $q$ for any $\beta > 1$, so stability instead requires:

$$
w_{\text{exo}}^* = 1 - \alpha
$$

— **90%** at $\alpha = 0.10$, **95%** at $\alpha = 0.05$, **80%** at $\alpha = 0.20$, and **70%** at $\alpha = 0.30$. A "20% exogenous holdout" stabilizes mean risk at $\beta = 1.3$ but leaves 90% conformal intervals unstable.

### Non-Negative Clamping Caveat (`score_floor=0.0` vs. `None`)
With `score_floor=0.0` (the default realistic non-negative conformity score $S_t = \max(0, \text{raw}_t)$), when $\beta$ is sufficiently large that $\mu_t - \beta q_{\text{ref}} < 0$ (e.g., $\mu = 5, q_{\text{ref}} = 5, \beta = 1.4 \implies -2.0$), a small threshold near $q = 0$ can remain temporarily pinned in a zero-clamped basin where $S_t = 0$ satisfies $S_t \le q_t$. Running both `score_floor=0.0` and `score_floor=None` separates this boundary artifact from true closed-loop divergence.

---

## 2. `POGO` Delay-Induced Wealth Bankruptcy & `PhaseSplit` Fix

### Origin of the Collapse ($\beta = 0, \tau > 0$)
In `POGO` (Bharti, Pal, Teneggi, & Sulam, `arXiv:2606.00419v5`, Eq. 10), coordinate $j \in \{0, \dots, k-1\}$ uses the Jeffreys-prior betting fraction:

$$
\lambda_j = \frac{\text{misses}_j + 0.5}{\text{seen}_j + 1.0}, \qquad
\beta_j = \mathrm{clip}\!\left(\frac{\lambda_j - \alpha}{\alpha(1 - \alpha)},\; -\frac{1}{1-\alpha},\; \frac{1}{\alpha}\right),
$$

with subgradient $g_{t,j} = \bigl(\mathbf{1}\{S_t \le q_{\text{dep}, t}\} - (1 - \alpha)\bigr) c_j(X_t)$ and multiplicative wealth update $W_j \leftarrow \min\!\bigl(W_{\text{cap}},\, W_j \cdot \max(10^{-12}, 1 - \beta_{\text{obs}, j}\, g_{t,j})\bigr)$, predicting $\tau_{\text{raw}} = \sum_j (\beta_j W_j)\, c_j(X_t)$.

At initialization ($\text{seen}_j = \text{misses}_j = 0$) and $\alpha = 0.10$:

$$
\lambda_0 = 0.5 \implies \beta_0 = \frac{0.5 - 0.10}{0.10 \times 0.90} = +\frac{4}{0.9} \approx +4.444.
$$

On a **miss**, $g_0 = -(1 - \alpha) = -0.9$, giving a single-step multiplier of:

$$
1 - \beta_0 g_0 = 1 + 4.444 \times 0.9 = 5.0\times.
$$

Under exact feedback delay $\tau$, steps $t = 0, \dots, \tau - 1$ all execute *before* step $0$'s outcome arrives, so all share the stale $(\lambda_0, \beta_0)$. When `q_init` starts below the true quantile, a batch of $\tau$ consecutive misses compounds as:

$$
W_{\text{after misses}} \sim 5^{\tau} W_0.
$$

At $\tau = 5$, $5^5 = 3{,}125\times$; at $\tau = 25$, $5^{25} \approx 2.98 \times 10^{17}$, saturating `wealth_cap = 1e6` and pinning $q_t = q_{\max}$. Simultaneously, the accumulated misses drive $\lambda_0 \to 1$, pushing $\beta_0$ toward its upper clip $1/\alpha = 10.0$. When the subsequent batch of predictions made at $q_{\max}$ returns as consecutive **hits** ($g_0 = +\alpha = +0.1$), each stale hit multiplies wealth by $1 - \beta_{\text{obs}}\alpha \to 0$ (clamped only by numerical floor `1e-12`), crashing wealth toward bankruptcy ($W_0 \ll 1$, $q_t \approx 0$–$1.5$) and inducing persistent $q \approx 0 \leftrightarrow q_{\max}$ oscillation — even with zero performative feedback ($\beta = 0$).

This failure mode affects betting/portfolio online conformal updates (`POGO` / `UP-OCP`) and is distinct from delayed `ACI` (`arXiv:2609.07251`, which did not analyze betting wealth compounding).

### Fixes Evaluated in v0.2
- **`PhaseSplit(base_factory, delay=τ)`:** Routes step $t$ to independent sub-instance $t \bmod (\tau + 1)$. Each sub-instance observes feedback from its previous prediction before predicting again, eliminating overlapping stale updates identically without modifying the base algorithm. *Trade-off:* each sub-instance sees $T/(\tau+1)$ samples, slowing adaptation by factor $\tau + 1$; requires an upper bound on delay $\tau$.
- **`DampedPOGO` (control):** Applies fractional-step wealth damping $W \leftarrow W \cdot (1 - \beta_{\text{obs}} g)^{1/(\tau+1)}$ to separate genuine de-aliasing (`PhaseSplit`) from simple step-size shrinking.

---

## 3. Rademacher Local Elasticity Estimator (`ElasticityAwareCP`)

Rather than attempting to estimate the unidentifiable global Total Variation Lipschitz constant $L$ from `arXiv:2611.05277` using binary `0/1` coverage outcomes, `ElasticityAwareCP` (`src/conformal_loop/elasticity.py`) applies symmetric Rademacher perturbations around the target threshold:

$$
q_{\text{dep}, t} = q_{\text{center}, t} + \varepsilon Z_t, \qquad Z_t \in \{-1, +1\},
$$

records the realized perturbation $\delta_t = q_{\text{dep}, t} - q_{\text{target}, t}$ (handling boundary clipping when $2\varepsilon > q_{\max}$), and removes slow exogenous drift via causal baseline differencing $\tilde{S}_t = S_t - \bar{S}_{t-B : t-1}$ (`baseline_window` $B = 25$). Over a rolling window of length $W = 400$ (`min_samples = 120`):

$$
\hat{\beta}_W = \frac{\sum \delta_i \tilde{S}_i}{\sum \delta_i^2}, \qquad
\mathrm{SE}(\hat{\beta}_W) = \frac{\sqrt{\sum \delta_i^2 (\tilde{S}_i - \hat{\beta}_W \delta_i)^2}}{\sum \delta_i^2},
$$

forming the Eicker–Huber–White confidence interval $\hat{\beta}_W \pm z_{\text{crit}}\,\mathrm{SE}$ ($z_{\text{crit}} = 1.96$). The runaway-feedback alarm activates when $\mathrm{CI}_{\text{low}} \ge 1.0$ for `confirm_steps = 20` consecutive updates.

### What $\hat{\beta}_W$ Is — and Is **NOT**
- **$\hat{\beta}_W \neq L_{\text{TV}}$:** `arXiv:2611.05277` bounds distribution shifts globally via $\mathrm{TV}(D(q), D(q')) \le L |q - q'|$. Our $\hat{\beta}_W$ estimates only the **local linear expected score-response slope** $\partial \mathbb{E}[S_t] / \partial q_t$ inside $[q_{\text{target}} - \varepsilon, q_{\text{target}} + \varepsilon]$.
- **Blind spots (false negatives):** $\hat{\beta}_W$ can read near zero even under destabilizing feedback if (a) $q_t$ shifts **variance/heavy tails** without changing the mean, (b) a cliff occurs outside $\pm \varepsilon$, or (c) feedback arrives with unmodeled lag relative to the probe pairing.
- **Mixture attenuation caveat:** When $w_{\text{exo}} > 0$, Rademacher probing estimates the **mixture-averaged slope** $\hat{\beta}_{\text{eff}} \approx (1 - w_{\text{exo}})\beta$, *not* the reactive-component slope $\beta$. Observing $\hat{\beta}_{\text{eff}} < 1$ does **not** certify conformal stability when $w_{\text{exo}} < 1 - \alpha$ (see Section 1).
- **Subcritical compensation (`EC-ACI` / `safe_mode="compensate"`):** In the subcritical regime ($0 < \beta < 1$), closed-loop coverage sensitivity scales down by $(1 - \beta)$. `EC-ACI` tests gently scaling base `ACI` step size by $1 / \max(\delta_{\min}, 1 - \mathrm{clip}(\hat{\beta}_t, 0, 0.85))$ **only** when $\mathrm{CI}_{\text{high}} < 1.0$; it cannot and does not overcome $\beta \ge 1$ divergence.

---

## 4. Synthetic Environments & Reproducibility

All experiments in `conformal-loop` run on deterministic, seeded synthetic simulators (`numpy.random.default_rng`) in `src/conformal_loop/envs.py`:
- `exogenous`: control ($\beta = 0$) with mild seasonal/group drift.
- `eta_congestion`: wait-time ETA feedback with AR(1) queue persistence and delay.
- `routing_feedback`: commute-wave routing spillover with carryover.
- `strategic_credit`: clean threshold-gaming linear response (mirroring `2611.05277` §2.4).
- `regime_jump`: abrupt transition from $\beta_{\text{pre}} = 0.3$ to $\beta_{\text{post}} = 1.2$.

Re-run `uv run pytest`, `uv run python -m conformal_loop.runner`, and `uv run python -m conformal_loop.plotting` to reproduce all parquet artifacts and figures locally with zero network access or telemetry.
