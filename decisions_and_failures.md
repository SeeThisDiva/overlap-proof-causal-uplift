# Decisions & Failures Log

Chronological log of every causal trap, overlap collapse, serialization failure, estimator trade-off, and environment workaround discovered while building and benchmarking the causal uplift, OPE, and simulator pipeline.

---

### [2026-12-30] — `obp==0.5.7` on Python 3.13 + `pandas 3.1.2` + CPU-only `torch`
- **Phase:** Environment Setup / Phase 4
- **What I expected:** `pip install obp` would work out of the box inside Python 3.13 `.venv`.
- **What actually happened:** `obp==0.5.7` failed metadata check (`Requires-Python: >=3.8,<3.11`), raised `ModuleNotFoundError: No module named 'torch'` from `obp/utils.py:13`, and crashed inside `OpenBanditDataset.pre_process()` (`real.py:203`) because `pandas 3.1` forbids `drop(columns=[...], axis=1)`.
- **Root cause:** Legacy 2022 packaging pins in `st-tech/zr-obp` (and `pyieoe`/`pingouin` turned out unused by core `obp.dataset`/`obp.ope`).
- **Fix / Trade-off accepted:** Installed CPU-only `torch` and `obp==0.5.7 --ignore-requires-python --no-deps`, copied bundled OBD CSVs to `data/raw/obd/`, and created `src/causal/obp_compat.py` subclassing `OpenBanditDataset.pre_process()` cleanly without modifying site-packages. Verified exact parity (`max |diff| = 1.11e-16` Phase 4, `1.30e-18` Phase 6).

---

### [2026-12-30] — Criteo official `http://go.criteo.net/...` 404 → HuggingFace mirror
- **Phase:** Dataset Acquisition (Phase 6)
- **What I expected:** Direct HTTP download from `go.criteo.net/criteo-research-uplift-v2.1.csv.gz`.
- **What actually happened:** Returned HTTP `404 Not Found`.
- **Root cause:** Criteo's legacy redirect URL expired/moved.
- **Fix / Trade-off accepted:** Downloaded the verified identical `criteo-research-uplift-v2.1.csv.gz` (`311,422,618` bytes, `297.00 MiB`, 16 columns) from HuggingFace (`criteo/criteo-uplift`). Pass 2 in `prepare_criteo_stratified_sample` used `gzip_chunked_polars` fallback for `.csv.gz` streaming, keeping peak RAM at `1.00 GB` (`1,003 MB`) across all `13,979,592` rows.

---

### [2026-12-30] — Confounded synthetic test set inflated naive `Random` `Uplift@20%` by 10x
- **Phase:** Phase 2 / Phase 3 / Phase 7
- **What I expected:** `score_random` should yield `Uplift@20% ≈ +0.021` (true ATE) and negative coupon ROI (`~-$78.0K`), below `Oracle`.
- **What actually happened:** Initial run split a single `confounding_strength=1.0` dataset (`corr(e(x), mu0(x)) = 0.941`). Naive empirical `Uplift@20%` for `Random` jumped to **`+0.1965`** (10.7x inflated!), empirical profit flipped from **`-$78.0K`** to **`+$126.7K`**, `DR`/`X`/`T` falsely beat `Oracle` on `Uplift@20%`, and `Oracle` Decile 7 (`+0.306`) beat Decile 1 (`+0.281`) via Simpson's paradox.
- **Root cause:** Unadjusted empirical Qini, `Uplift@k`, and RCT profit assume `T ⊥ (Y(0), Y(1))` on the evaluation cohort.
- **Fix / Trade-off accepted:** Kept `confounding_strength=1.0` on observational `train` (25k rows) and generated an independent **unconfounded RCT holdout `test` set** (`confounding_strength=0.0`, `seed=43`, 25k rows). Post-fix: `Random` `Uplift@20% = +0.0155`, profit `-$78.0K` (matching oracle `-$76.9K`), and `Oracle` (`+0.2076`) cleanly tops `S-Learner` (`+0.2005`) > `X-Learner` (`+0.1766`) > `T-Learner` (`+0.1444`) > `DR-Learner` (`+0.1371`).

---

### [2026-12-30] — Simpler `S-Learner` beat `DR-Learner` on PEHE, Qini, and Profit
- **Phase:** Phase 2 / Phase 3 / Phase 7
- **What I expected:** Cross-fitted `DR-Learner` might win on synthetic CATE recovery.
- **What actually happened:** `S-Learner` achieved PEHE **`0.0442`**, Qini **`+0.0867`**, and oracle `$100K` profit **`+$88.0K`** vs `DR-Learner` PEHE **`0.1074`**, Qini **`+0.0599`**, and profit **`+$53.9K`**. Moreover, `leaky_dr_ablation` artificially showed lower PEHE (`0.0898`) than cross-fitted `DR` (`0.1074`).
- **Root cause:** Inverse-propensity residuals inflate Stage-2 target variance (`psi_std ≈ 0.91` vs `true_tau_std = 0.11`), whereas our smooth quadrant DGP strongly rewards shared representation learning in `S-Learner`.
- **Fix / Trade-off accepted:** Kept strict K-fold cross-fitting mandatory (proven by spy-hash and anti-memorizer tests) and published `S-Learner > X-Learner > T-Learner > DR-Learner` honestly in `README.md`.

---

### [2026-12-30] — Overlap explosion at `p_min = 0.05`, `SNIPS` beating `DR`, and clipping bias trap
- **Phase:** Phase 5
- **What I expected:** DR would outperform all other OPE estimators across the sweep, and aggressive clipping would help RMSE.
- **What actually happened:** Raw IPS crossed the failure threshold at **`p_min = 0.05`** (`RMSE = 0.02592`, `2.16x` baseline, `ESS = 22.94%`, `max_w = 15.73`), reaching `0.04816` (`ESS = 4.65%`, `max_w = 124.3`) at `p_min = 0.005`. **`SNIPS`** achieved lowest RMSE at every single `p_min` (`0.0094` at `0.20` to `0.0271` at `0.005`, slightly ahead of `SNDR` `0.0287` and `DR` `0.0335`). Aggressive clipping (`Clipped-IPS(5)`) collapsed under severe overlap (`RMSE = 0.2470`, worse than biased `DM = 0.2061`!).
- **Root cause:** Phase 5 intentionally fits a mildly misspecified linear ridge `q_hat` (additive-only) against nonlinear `q_true`, so DR inherits slight control-variate noise while self-normalization (`SNIPS`) removes huge scale variance with near-zero bias. Clipping weights down to `5` truncates high-value target actions systematically downward.
- **Fix / Trade-off accepted:** Fixed `variance` to exact `ddof=0` MSE decomposition (`rmse² == bias² + variance` to `1e-19`) and reported `SNIPS` and `SNDR` ahead of raw `DR` honestly.

---

### [2026-12-30] — `reports/metrics_phase_6.json` bloated to `229.8 MB`
- **Phase:** Phase 6
- **What I expected:** Lightweight JSON report `< 200 KB`.
- **What actually happened:** File hit `240,984,858` bytes (exceeding GitHub's 100 MB push limit and taking `33s` / `690 MB` RAM to parse in Streamlit).
- **Root cause:** `_summarize_crossfit_audit` in `benchmarks.py` only summarized lists with `len > 50`. Because `train_indices` and `val_indices` are 5-element lists of `840k`/`210k` int arrays (`len == 5`), 10.5M integers were dumped verbatim.
- **Fix / Trade-off accepted:** Updated `_summarize_crossfit_audit` to summarize nested array lists compactly (`n_folds`, `fold_sizes`, `disjoint_all_folds`). Regenerated `metrics_phase_6.json` shrank to **`93.1 KB`** (a **2,588x reduction**).

---

### [2026-12-30] — Criteo control-arm starvation, `DR-Learner` 76.4% tie collapse, and `AUC` vs `Qini`
- **Phase:** Phase 6 (Criteo Uplift v2.1)
- **What I expected:** Clear uplift separation over high-AUC conversion propensity on real ad data.
- **What actually happened:** `S-Learner` (`Qini = 0.1885 [0.1020, 0.2555]`) and `Conversion Propensity` (`AUC = 0.9590`, `Qini = 0.1859 [0.1210, 0.2661]`) statistically tied (overlapping CIs). `DR-Learner` collapsed **`76.36%`** (`343,614 / 450,000`) of test predictions onto a single constant (`0.000158`), scoring `Qini = 0.0939` and `T-Learner = 0.0868`.
- **Root cause:** `85/15` treatment split + `0.2917%` conversion rate leaves only `~305` positive conversions in the training control arm (`436 × 0.70`), starving two-model and AIPW Stage-2 regressors under L2/leaf regularization. Also Criteo display ads have almost no sleeping dogs.
- **Fix / Trade-off accepted:** Logged `n_unique_scores` and `largest_tie_pct` per model, tightened `high_auc_vs_low_qini_observed` to require non-overlapping CIs (`False`), saved `criteo_test_preds.parquet` in `Float64`, and added the `$0.20` display-ad sensitivity regime in Phase 7 (where `DR-Learner (Break-Even)` hits `+$42.4K` on just `30,765` users vs `+$3.1K` targeting everyone!).

---

### [2026-12-30] — ZOZOTOWN `women (bts → random)` `0.02%` ESS collapse & static BTS policy bias
- **Phase:** Phase 6 (ZOZOTOWN OBD)
- **What I expected:** Clean cross-policy accuracy across all 3 ZOZOTOWN campaigns.
- **What actually happened:** On `women (bts → random)`, `ESS` collapsed to **`0.0208%`** (`2.08 / 10,000` rounds, `max_weight = 21,739.1`), driving raw `IPS` error to `61.69%` and `DR` to `64.65%` (while `SNDR` landed at `0.41%` by chance). On `random → bts`, `all` had `49%–59%` error across all estimators despite `26%` ESS.
- **Root cause:** Real row `idx=8409` in `women/bts` has logged `pscore = 1e-6` (`r=0`), giving `w = (1/46)/1e-6 = 21,739.1` (removing that 1 row restores ESS from `0.02%` to `5.37%`!). On `random → bts`, approximating contextual, non-stationary BTS with a static context-free marginal `P̂(a|l)` introduces systematic policy-misspecification error.
- **Fix / Trade-off accepted:** Split `fb_bts` cleanly 50/50 (`5,000` policy-est / `5,000` ground-truth rounds), fixed `0.02%` bar label precision in `phase6_obd_ope_benchmark.png`, and documented both failure modes plainly.
