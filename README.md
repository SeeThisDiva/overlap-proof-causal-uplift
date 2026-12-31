# Causal Uplift & Off-Policy Evaluation (OPE) Suite

A from-scratch causal uplift modelling (`S`, `T`, `X`, and K-fold cross-fitted `DR` learners) and off-policy evaluation suite (`DM`, `IPS`, `SNIPS`, `Clipped-IPS`, `DR`, `SNDR`, `Clipped-DR`, and Kish's `ESS`) validated on synthetic counterfactual ground truth, verified to machine precision against Open Bandit Pipeline (`obp`), and benchmarked on **Criteo Uplift v2.1** (1.5M stratified rows) and **ZOZOTOWN Open Bandit Dataset** with a `$100K` campaign budget simulator and interactive Streamlit explorer.

> **Key finding:** Raw IPS variance exploded at minimum propensity **`p_min = 0.05`** (RMSE `2.16x` baseline, Kish's `ESS = 22.9%`, collapsing to **`4.7%`** at `p_min = 0.005`), while cross-fitted **`DR-Learner`** targeting under a fixed **`$100K` coupon budget** (`$15` coupon, `$180` margin, unconfounded RCT holdout) swung net profit by **`+$150.6K`** (from **`-$96.7K`** to **`+$53.9K`** oracle; `+$51.8K` empirical) and cut baseline-converter waste by **`47.9%`** vs high-AUC conversion-propensity targeting. Honestly, simpler **`S-Learner`** beat `DR-Learner` on both synthetic PEHE (`0.0442` vs `0.1074`) and Criteo Qini (`0.1885` vs `0.0939`), and **`SNIPS`** beat `DR` under misspecified linear `q_hat` in the overlap stress test.

## 1. Benchmark Results

### A. Synthetic Counterfactual Ground Truth (Confounded Train → Unconfounded RCT Holdout, `n=25,000`)
*Train set has `confounding_strength=1.0` (`corr(e(x), mu0(x)) = 0.941`, naive diff-in-means ATE `+0.1961` vs true `+0.0210`). Test set is an independent unconfounded RCT (`confounding_strength=0.0`, `seed=43`).*

| Uplift Learner (LightGBM Base) | PEHE (Lower = Better) | Qini Coeff (95% CI) | AUUC (95% CI) | Uplift@20% (95% CI) |
| :--- | :---: | :---: | :---: | :---: |
| Constant ATE (Naive Obs. Diff) | `0.2080` | — | — | — |
| Conversion Propensity (`P(Y=1\|X)`) | `0.4639` | `-0.0066 [-0.0168, +0.0034]` | `-51.76 [-130.83, +26.94]` | `+0.0084 [-0.0177, +0.0317]` |
| Random Targeting | — | `+0.0002 [-0.0116, +0.0088]` | `-0.43 [-91.35, +64.68]` | `+0.0155 [-0.0167, +0.0398]` |
| **S-Learner** (best learned) | **`0.0442`** | **`+0.0867 [+0.0756, +0.0971]`** | **`+673.12 [+588.65, +754.75]`** | **`+0.2005 [+0.1675, +0.2235]`** |
| X-Learner (5-fold Cross-Fitted) | `0.0705` | `+0.0750 [+0.0633, +0.0847]` | `+583.79 [+489.66, +658.06]` | `+0.1766 [+0.1529, +0.2070]` |
| T-Learner | `0.0973` | `+0.0576 [+0.0489, +0.0705]` | `+447.42 [+383.22, +544.21]` | `+0.1444 [+0.1174, +0.1711]` |
| DR-Learner (5-fold Cross-Fitted) | `0.1074` | `+0.0599 [+0.0486, +0.0713]` | `+467.64 [+378.02, +550.56]` | `+0.1371 [+0.1095, +0.1680]` |
| Oracle `tau(x)` (upper bound) | `0.0000` | `+0.0927 [+0.0822, +0.1020]` | `+717.33 [+634.63, +783.80]` | `+0.2076 [+0.1799, +0.2354]` |

*Cross-fitting ablation:* In-sample leaky DR appeared better on PEHE (`0.0898` vs cross-fitted `0.1074`) due to nuisance overfitting; strict K-fold cross-fitting is proven structurally via row-hash spy tests and anti-memorizer tests in [`tests/test_crossfit.py`](tests/test_crossfit.py).

### B. OPE Propensity Overlap Stress Test (40 Trials × 5,000 Rounds, Misspecified Linear `q_hat`)
*Exact `MSE = Bias² + Variance` (`ddof=0`) verified to machine precision across all `p_min` values. Raw IPS explosion threshold triggers at **`p_min = 0.05`** (RMSE `2.16x` baseline AND `ESS% < 25%`).*

| Min Propensity (`p_min`) | DM RMSE | IPS RMSE (ESS%) | **SNIPS RMSE** (ESS%) | Clipped-IPS (20) RMSE | DR RMSE | SNDR RMSE | Clipped-DR (20) RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.20` (Good Overlap) | `0.1333` | `0.0120` (`62.4%`) | **`0.0094`** (`62.4%`) | `0.0120` | `0.0098` | `0.0094` | `0.0098` |
| `0.10` (Mild) | `0.1686` | `0.0158` (`39.1%`) | **`0.0098`** (`39.1%`) | `0.0158` | `0.0116` | `0.0104` | `0.0116` |
| `0.05` (**Explosion Threshold**) | `0.1879` | `0.0259` (`22.9%`) | **`0.0165`** (`22.9%`) | `0.0259` | `0.0201` | `0.0174` | `0.0201` |
| `0.02` (Severe) | `0.2029` | `0.0310` (`11.8%`) | **`0.0207`** (`11.8%`) | `0.0432` | `0.0224` | `0.0208` | `0.0268` |
| `0.01` (Very Severe) | `0.2113` | `0.0441` (`7.1%`) | **`0.0291`** (`7.1%`) | `0.1026` | `0.0338` | `0.0297` | `0.0640` |
| `0.005` (Extreme Violation) | `0.2061` | `0.0482` (`4.7%`) | **`0.0271`** (`4.7%`) | `0.1384` | `0.0335` | `0.0287` | `0.0847` |

*Exact `obp==0.5.7` parity verification:* `max |diff| = 1.11e-16` (Phase 4, synthetic + ZOZOTOWN `random/men` `len_list=3`) and **`1.30e-18`** (Phase 6, all 3 ZOZOTOWN campaigns), 12 orders of magnitude tighter than `atol=1e-6`.

### C. Real-World Benchmarks (Criteo Uplift v2.1 & ZOZOTOWN Open Bandit Dataset)

**Criteo Uplift v2.1** — Stratified `1,500,000` sample from `13,979,592` rows (`85%` treated, `0.2917%` conversion rate, `max_stratum_prop_abs_diff = 1e-7`, 70/30 split → `450,000` test rows):

| Model | Conv. ROC-AUC | Qini Coeff (95% CI) | AUUC (95% CI) | Uplift@20% (95% CI) | Unique Scores (`max tie%`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random | `0.4905` | `-0.0113 [-0.0672, +0.0248]` | `-12.80 [-73.39, +26.37]` | `+0.00083 [-0.00009, +0.00165]` | `450,000` (`0.00%`) |
| Conversion Propensity | **`0.9590`** | `+0.1859 [+0.1210, +0.2661]` | `+208.54 [+139.66, +281.36]` | `+0.00497 [+0.00341, +0.00656]` | `106,321` (`2.43%`) |
| **S-Learner** | `0.8768` | **`+0.1885 [+0.1020, +0.2555]`** | **`+211.42 [+122.23, +278.44]`** | **`+0.00503 [+0.00320, +0.00642]`** | `108,651` (`3.38%`) |
| X-Learner (5-fold) | `0.7601` | `+0.1205 [+0.0482, +0.1807]` | `+134.97 [+55.48, +199.14]` | `+0.00424 [+0.00278, +0.00565]` | `147,369` (`0.47%`) |
| DR-Learner (5-fold) | `0.6973` | `+0.0939 [+0.0268, +0.1750]` | `+104.47 [+29.14, +190.64]` | `+0.00374 [+0.00242, +0.00551]` | `18,169` (`76.36%`) |
| T-Learner | `0.7233` | `+0.0868 [-0.0042, +0.1479]` | `+97.17 [-5.36, +171.84]` | `+0.00383 [+0.00188, +0.00523]` | `133,910` (`1.14%`) |

**Open Bandit Dataset (ZOZOTOWN)** — 50/50 split on `bts` (`5,000` policy-est / `5,000` ground-truth rounds) across 3 campaigns:

| Campaign | Direction | Best Estimator | Best Rel. Error | IPS Rel. Error | IPS ESS% (`max W`) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `all` | `random → bts` | `clipped_ips_5` | `49.54%` | `52.09%` | `26.15%` (`9.7`) |
| `all` | `bts → random` | `dm` | `14.18%` | `37.90%` | `3.40%` (`277.8`) |
| `men` | `random → bts` | `dm` | `16.32%` | `19.54%` | `29.00%` (`7.3`) |
| `men` | `bts → random` | `dm` | `16.94%` | `34.60%` | `6.56%` (`178.3`) |
| `women` | `random → bts` | `ips` | `35.38%` | `35.38%` | `35.58%` (`6.6`) |
| `women` | `bts → random` | `sndr` | `0.41%` | `61.69%` | **`0.02%`** (`21,739.1`) |

### D. Budgeted `$100K` Campaign Allocation Simulator

*Synthetic Unconfounded RCT Holdout (`n=25,000`): `$15` coupon cost, `$180` incremental margin, `$100,000` budget (`6,666` coupons, `8.33%` break-even lift).*

| Targeting Strategy | Users Targeted | Inc. Conversions (95% CI, Emp.) | Baseline-Converter Waste (USD, Oracle) | Net Profit (USD, Emp. / Oracle) | Sleeping Dogs |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Targeting | `6,666` | `+122.4 [-38.8, +277.4]` | `$36,963` | `-$77,964` / `-$76,899` | `3,623` |
| Conversion-Propensity (High AUC) | `6,666` | `+64.3 [-56.7, +211.4]` | `$71,416` | `-$88,424` / `-$96,744` | `3,141` |
| **S-Learner** (best learned) | `6,666` | **`+925.1 [+756.3, +1,056.8]`** | **`$35,417`** (`-50.4%`) | **`+$66,522` / `+$88,033`** | `846` |
| X-Learner (5-fold) | `6,666` | `+958.2 [+806.7, +1,099.3]` | `$35,327` (`-50.5%`) | `+$72,494` / `+$75,973` | `1,034` |
| T-Learner | `6,666` | `+772.0 [+601.0, +912.7]` | `$37,219` (`-47.9%`) | `+$38,970` / `+$58,189` | `1,449` |
| DR-Learner (5-fold) | `6,666` | `+843.4 [+688.8, +964.6]` | `$37,219` (`-47.9%`) | `+$51,831` / `+$53,903` | `1,455` |
| Oracle `tau(x)` | `6,666` | `+1,118.4 [+960.9, +1,254.7]` | `$27,596` (`-61.4%`) | `+$101,331` / `+$103,382` | `0` |

*Criteo Uplift held-out display-ad sensitivity (`$0.20` impression cost, `$180` margin, `0.111%` break-even lift):* Targeting all `450,000` users (`$90.0K` spend) yields only `+$3,106` (`[-$28.6K, +$26.8K]`), whereas **`DR-Learner (Break-Even)`** stops at `30,765` users (`$6,153` spend) and delivers **`+$42,435` (`[+$21.6K, +$65.3K]`)**.

## 2. Where This Breaks (Known Limitations)

1. **Propensity overlap collapse (`p_min <= 0.05`):** Raw IPS RMSE doubles at `p_min = 0.05` (`ESS = 22.9%`) and climbs to `4.0x` at `p_min = 0.005` (`ESS = 4.7%`). In real ZOZOTOWN `women (bts -> random)` logs, a single observation (`pscore = 1e-6`, `w = 21,739.1`) collapses `ESS` to **`0.02%` (~2 effective rounds)** — making `SNDR`'s `0.41%` error luck, not reliability.
2. **Aggressive clipping bias trap:** At `p_min = 0.005`, `Clipped-IPS(5)` slashes variance at the cost of massive downward bias (`RMSE = 0.2470`, worse than unclipped `IPS = 0.0482` and even biased `DM = 0.2061`). Even `Clipped-DR(20)` (`0.0847`) underperforms unclipped `DR` (`0.0335`).
3. **Rare-outcome & control-arm starvation on Criteo Uplift v2.1:** With `85/15` treatment split and `0.29%` conversion rate, train control has only `~305` positive conversions. Two-model and AIPW pseudo-outcomes suffer heavy variance; `DR-Learner` collapses **`76.36%`** of test rows into one constant prediction (`0.000158`). Meanwhile, `Conversion Propensity` (`AUC = 0.9590`) statistically ties `S-Learner` (`Qini = 0.1859` vs `0.1885`, overlapping 95% CIs) because Criteo has very few sleeping dogs.
4. **Static policy approximation on ZOZOTOWN `random -> bts`:** Evaluating a context-free marginal `P̂(a | l)` ignores contextual/time-varying Thompson Sampling dynamics, causing systematic `16%–52%` error even when `ESS` is `26%–36%`.
5. **Unconfoundedness assumption:** Every uplift learner and OPE estimator assumes no unobserved confounders (`(Y(0), Y(1)) ⊥ T | X`).

## 3. Repository Map & Runtime Profile

Full Phases 1–7 pipeline (`python -m src.causal.run_all --skip-criteo-sample`) completed in **`256.70s`** with peak RSS **`1.09 GB`** (well under the `6.00 GB` limit):

| Phase | Module | Runtime | Peak RSS | Report | Figure |
| :---: | :--- | :---: | :---: | :--- | :--- |
| 1 | `src/causal/dgp.py` | `0.09s` | `59.5 MB` | `reports/metrics_phase_1.json` | — |
| 2 | `src/causal/uplift.py` | `17.00s` | `287.3 MB` | `reports/metrics_phase_2.json` | `figures/phase2_synthetic_cate_pehe.png` |
| 3 | `src/causal/metrics.py` | `4.90s` | `308.8 MB` | `reports/metrics_phase_3.json` | `figures/phase3_synthetic_qini_curves.png` |
| 4 | `src/causal/ope.py` | `11.51s` | `453.4 MB` | `reports/metrics_phase_4.json` | — |
| 5 | `src/causal/stress_test.py` | `13.06s` | `458.9 MB` | `reports/metrics_phase_5.json` | `figures/phase5_overlap_stress_test.png` |
| 6 | `src/causal/benchmarks.py` | `193.73s` | `1,113.6 MB` | `reports/metrics_phase_6.json` (`93 KB`) | `figures/phase6_criteo_qini_curves.png`, `phase6_obd_ope_benchmark.png` |
| 7 | `src/causal/budget_sim.py` | `13.04s` | `649.5 MB` | `reports/metrics_phase_7.json` | `figures/phase7_budget_simulator_roi.png` |

## 4. Reproduce Everything

**Python 3.11–3.13 note:** `obp==0.5.7` declares `Requires-Python: >=3.8,<3.11`, imports `torch` at module level, and calls `drop(columns=..., axis=1)` (removed in pandas 3.x). `setup.sh` / `Makefile` install CPU-only `torch` and `obp==0.5.7 --ignore-requires-python --no-deps`, and [`src/causal/obp_compat.py`](src/causal/obp_compat.py) cleanly subclasses `OpenBanditDataset.pre_process()` without touching site-packages.

```bash
make setup           # Create .venv, install deps + CPU torch + obp==0.5.7 + editable pkg
make check           # Run ruff lint + mypy typecheck + full pytest suite
make test            # Run all unit, cross-fitting, obp parity, API, stress, and AppTest tests
make reproduce       # Run Phases 1-7 end-to-end (including Criteo 1.5M stratified sample)
make reproduce-fast  # Re-run Phases 1-7 reusing data/processed/criteo_sample.parquet
make api             # Launch FastAPI scoring & OPE service on :8000 (/health, /v1/*)
make app             # Launch Streamlit USD campaign ROI & overlap explorer on :8501
make docker-build    # Build non-root python:3.12-slim container image
```

## 5. Engineering & Production Serving
- **Packaging & static checks:** Configured in [`pyproject.toml`](pyproject.toml) (installable editable package, `pytest`, `ruff`, and `mypy`).
- **CI/CD:** [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs `ruff check src tests app`, `mypy src`, and `pytest -v tests/` on every push and pull request.
- **FastAPI microservice:** [`src/causal/api.py`](src/causal/api.py) exposes strict Pydantic v2 endpoints with structured JSON request logging, `X-Request-ID`, and `X-Process-Time-Ms` headers:
  - `GET /health` — liveness & version check
  - `POST /v1/ope/evaluate` — DM/IPS/SNIPS/Clipped-IPS/DR/SNDR policy value, 95% CIs, Kish's `ESS`, and `max_weight`
  - `POST /v1/budget/simulate` — budgeted USD campaign allocation with formatted USD outputs and break-even cutoff
- **Containerization:** [`Dockerfile`](Dockerfile) builds a non-root `python:3.12-slim` image with `libgomp1`, health check, and default `uvicorn` entrypoint (override command to run `streamlit run app/simulator.py`).

## 6. Mathematical Reference & Engineering Notes
- Mathematical derivations & DR proof: [`docs/math_foundations.md`](docs/math_foundations.md)
- Decisions, traps & failures log: [`decisions_and_failures.md`](decisions_and_failures.md)
