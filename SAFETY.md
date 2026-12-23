# Safety, Ethics & Scope Limitations

`conformal-loop` is an **open-source research and diagnostic library** for studying online conformal prediction under closed-loop feedback on synthetic simulations.

## 1. Do Not Randomize High-Stakes Thresholds
`ElasticityAwareCP` intentionally injects symmetric Rademacher perturbations ($q_{\text{dep}, t} = q_{\text{center}, t} \pm \varepsilon$) into the deployed threshold to measure local score-response elasticity.

- **NEVER** deploy randomized threshold probing directly on **safety-critical, clinical, medical, legal, credit-denial, emergency-dispatch, or critical-infrastructure decisions** without formal domain ethics review, legal sign-off, and explicit informed-consent / governance approval.
- In domains affecting real people (e.g., healthcare triage, lending, bail/sentencing, traffic safety), threshold perturbation can raise fairness, due-process, and safety concerns. Use `ElasticityAwareCP` in **offline simulators, shadow-evaluation pipelines, or benign A/B-permitted settings** only.

## 2. Warnings & Metrics Are Not Truth or Safety Guarantees
- **Not a certificate:** Passing simulation checks, avoiding an instability alarm, or observing $\hat{\beta}_W < 1$ is **NOT proof** of calibration, causal validity, fairness, regulatory compliance, or future coverage under distribution shifts or sudden shocks.
- **Known estimator blind spots:** Local score-response elasticity $\hat{\beta}_W$ does not equal the global Total Variation Lipschitz constant $L$ (`arXiv:2611.05277`). Variance/tail-only shifts, nonlinear cliffs outside $\pm \varepsilon$, and exogenous mixture dilution ($\hat{\beta}_{\text{eff}} = (1 - w_{\text{exo}})\beta$ while $w_{\text{exo}} < 1 - \alpha$) can mask instability. See [`METHODOLOGY.md`](METHODOLOGY.md).
- **`PhaseSplit` assumptions:** `PhaseSplit` eliminates stale-update compounding only when actual feedback delay is bounded by the configured `delay` parameter. Delays exceeding `delay` re-introduce stale updates.

## 3. Non-Advice Disclaimer
Nothing in this repository, its outputs, plots, or documentation constitutes:
- **Medical or clinical advice** (not an FDA-cleared medical device, SaMD, or clinical decision support system);
- **Financial, investment, credit, or trading advice** (not SEC/FINRA/CFTC-compliant risk tooling);
- **Legal, fairness, or regulatory-compliance certification** (e.g., EU AI Act, state AI laws such as Colorado SB26-189, ECOA, or IRB approval);
- **Emergency-dispatch or power-grid control instructions.**

Software is provided **"AS IS"**, without warranty of any kind, under the **Apache License 2.0** (`LICENSE`).

## 4. Privacy & Local-First Operation
- `conformal-loop` makes **zero network requests**, collects **zero telemetry**, and calls **zero external LLM/AI APIs**.
- The browser playground (`docs/index.html`) executes entirely client-side with zero uploads, zero cookies, and zero external CDN assets.
- Do **not** commit real PII, patient records, customer loan files, or confidential operational datasets to issues, pull requests, or test fixtures.

## 5. Reporting Safety or Mathematical Issues
If you find a mathematical bug, reproducibility mismatch, or safety issue, please open a GitHub issue on [`Qqqq5910/conformal-loop`](https://github.com/Qqqq5910/conformal-loop) with a minimal reproducible seed and version hash.
