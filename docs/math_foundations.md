# Mathematical Foundations — Causal Uplift & Off-Policy Evaluation

This document records the identification assumptions, estimator derivations, double-robustness proof, cross-fitting theory, uplift ranking metrics, and contextual bandit off-policy evaluation (OPE) formulas implemented from scratch in `causal-uplift-ope`.

---

## 1. Potential Outcomes, CATE & Identification Assumptions

For each unit (customer) $i \in \{1, \dots, n\}$, observe covariates $X_i \in \mathcal{X}$, a binary treatment indicator $T_i \in \{0, 1\}$, and a scalar factual outcome $Y_i \in \mathbb{R}$. Under the Neyman–Rubin potential outcomes framework, each unit has two potential outcomes:

- $Y_i(1)$: outcome if unit $i$ receives the treatment (e.g., \$15 coupon),
- $Y_i(0)$: outcome if unit $i$ receives no treatment (control).

The **Fundamental Problem of Causal Inference** is that we observe only one potential outcome per unit:

$$Y_i = T_i Y_i(1) + (1 - T_i) Y_i(0).$$

Define the conditional response surfaces, the Conditional Average Treatment Effect (**CATE**), and the Average Treatment Effect (**ATE**):

$$\mu_t(x) \triangleq \mathbb{E}[Y(t) \mid X = x], \quad t \in \{0, 1\},$$

$$\tau(x) \triangleq \mathbb{E}[Y(1) - Y(0) \mid X = x] = \mu_1(x) - \mu_0(x), \qquad \tau_{\text{ATE}} \triangleq \mathbb{E}[\tau(X)].$$

Define the **propensity score**:

$$e(x) \triangleq \mathbb{P}(T = 1 \mid X = x).$$

### Identification Assumptions

To identify $\tau(x)$ from observational data $\{(X_i, T_i, Y_i)\}_{i=1}^n$, three assumptions are required:

1. **SUTVA (Stable Unit Treatment Value Assumption):**
   - *No interference:* Unit $i$'s potential outcomes do not depend on the treatments assigned to other units $j \neq i$.
   - *Consistency / no hidden treatment versions:* Observing $T_i = t$ implies $Y_i = Y_i(t)$.
2. **Conditional Ignorability (Unconfoundedness):**
   $$(Y(0), Y(1)) \perp\!\!\!\perp T \mid X.$$
   All confounders affecting both treatment assignment and potential outcomes are measured in $X$.
3. **Positivity (Strict Overlap):**
   $$\exists\, p_{\min} > 0 \quad \text{such that} \quad p_{\min} \le e(x) \le 1 - p_{\min} \quad \forall\, x \in \operatorname{supp}(X).$$
   Every covariate profile has non-zero probability of receiving either treatment or control.

Under SUTVA, unconfoundedness, and positivity:

$$\mathbb{E}[Y \mid X = x, T = t] = \mathbb{E}[Y(t) \mid X = x, T = t] = \mathbb{E}[Y(t) \mid X = x] = \mu_t(x),$$

and hence $\tau(x) = \mathbb{E}[Y \mid X = x, T = 1] - \mathbb{E}[Y \mid X = x, T = 0]$.

### The Four Uplift Segments

| Segment | Baseline $\mu_0(x)$ | CATE $\tau(x)$ | Effect of Coupon / Treatment |
| :--- | :--- | :--- | :--- |
| **Persuadable** | Low to moderate | $\tau(x) > 0$ | Buys *only* if treated — target |
| **Sure Thing** | High | $\tau(x) \approx 0$ | Buys regardless — wastes coupon budget |
| **Lost Cause** | Low | $\tau(x) \approx 0$ | Does not buy regardless — wastes budget |
| **Sleeping Dog** | Moderate to high | $\tau(x) < 0$ | Treatment hurts conversion — actively suppress |

A standard conversion-propensity model ranks users by $\mu_0(x)$ or $\mu_1(x)$ and puts **Sure Things** at the top of the list, burning campaign budget on zero incremental conversions. An uplift model ranks by $\tau(x)$, prioritizing **Persuadables** and excluding **Sleeping Dogs**.

---

## 2. Uplift Meta-Learners (S, T, X, and Cross-Fitted DR)

In addition to a non-causal conversion propensity baseline $\hat{p}(x) = \hat{\mathbb{E}}[Y \mid X = x]$, `src/causal/uplift.py` implements four CATE meta-learners from scratch on top of LightGBM (or user-supplied estimator factories).

### 2.1 S-Learner (`SLearner`)

Fits a single outcome model $\hat{\mu}(x, t)$ on the concatenated feature matrix $[X, T]$ and computes the difference across treatment indicators:

$$\hat{\tau}_{\text{S}}(x) = \hat{\mu}(x, 1) - \hat{\mu}(x, 0).$$

### 2.2 T-Learner (`TLearner`)

Fits separate control and treated outcome models $\hat{\mu}_0(x)$ (on $\{i : T_i = 0\}$) and $\hat{\mu}_1(x)$ (on $\{i : T_i = 1\}$), then subtracts them:

$$\hat{\tau}_{\text{T}}(x) = \hat{\mu}_1(x) - \hat{\mu}_0(x).$$

### 2.3 Cross-Fitted X-Learner (`XLearner`, Künzel et al., 2019)

Partition the training indices $\{1, \dots, n\}$ into $K$ disjoint folds $\mathcal{I}_1, \dots, \mathcal{I}_K$ (stratified by $(T, Y)$ for binary outcomes when every stratum has at least $K$ rows, otherwise stratified by $T$). Let $k(i)$ denote the fold containing observation $i$, and let $\hat{\mu}_0^{(-k)}, \hat{\mu}_1^{(-k)}, \hat{e}^{(-k)}$ be nuisance estimators fitted strictly on $\{1, \dots, n\} \setminus \mathcal{I}_k$.

1. **Stage 1 (out-of-fold nuisance predictions & imputed treatment effects):**
   For each treated unit ($T_i = 1$) and control unit ($T_i = 0$), compute the imputed treatment effect strictly from out-of-fold nuisance predictions:
   $$D_i^1 = Y_i - \hat{\mu}_0^{(-k(i))}(X_i) \quad (T_i = 1), \qquad D_i^0 = \hat{\mu}_1^{(-k(i))}(X_i) - Y_i \quad (T_i = 0).$$
   For propensity diagnostics (IPW weights and Kish's ESS), out-of-fold propensities are clipped to $\hat{e}_{\text{clip}} = \operatorname{clip}(\hat{e}, \epsilon, 1 - \epsilon)$ (default $\epsilon = 0.01$).

2. **Stage 2 (separate CATE regressions):**
   Fit regressor $\hat{\tau}_1(x)$ on $\{(X_i, D_i^1) : T_i = 1\}$ and regressor $\hat{\tau}_0(x)$ on $\{(X_i, D_i^0) : T_i = 0\}$.

3. **Propensity-weighted combination:**
   Using the fold-averaged clipped propensity $g(x) = \operatorname{clip}\!\left(\frac{1}{K}\sum_{k=1}^K \hat{e}^{(-k)}(x),\, \epsilon,\, 1 - \epsilon\right)$:
   $$\hat{\tau}_{\text{X}}(x) = g(x)\,\hat{\tau}_0(x) + \bigl(1 - g(x)\bigr)\,\hat{\tau}_1(x).$$
   This up-weights $\hat{\tau}_0$ where control observations are scarce ($e(x)$ large) and $\hat{\tau}_1$ where treated observations are scarce ($e(x)$ small).

### 2.4 Cross-Fitted Doubly Robust (DR) Learner (`DRLearner`)

The DR-learner (Kennedy, 2023) turns CATE estimation into a two-stage regression problem using the Augmented Inverse Probability Weighting (AIPW) pseudo-outcome.

Using the same strictly disjoint $K$-fold stratified splits $\mathcal{I}_1, \dots, \mathcal{I}_K$, fit $\hat{\mu}_0^{(-k)}, \hat{\mu}_1^{(-k)}, \hat{e}^{(-k)}$ on $\{1, \dots, n\} \setminus \mathcal{I}_k$ (when `known_propensity` is provided, it replaces the estimated $\hat{e}^{(-k)}$).

#### Propensity Clipping & Cross-Fitted Pseudo-Outcome

Before constructing inverse probability weights, propensities are clipped symmetrically to prevent variance explosion:

$$\hat{e}_{\text{clip}}^{(-k(i))}(X_i) = \operatorname{clip}\!\left(\hat{e}^{(-k(i))}(X_i),\, \epsilon,\, 1 - \epsilon\right), \qquad \epsilon = 0.01 \;\text{(default, max IPW weight } = 1/\epsilon = 100\text{)}.$$

For every held-out observation $i \in \mathcal{I}_k$:

$$\hat{\psi}_i^{(-k(i))} = \hat{\mu}_1^{(-k(i))}(X_i) - \hat{\mu}_0^{(-k(i))}(X_i) + \frac{T_i\!\left(Y_i - \hat{\mu}_1^{(-k(i))}(X_i)\right)}{\hat{e}_{\text{clip}}^{(-k(i))}(X_i)} - \frac{(1 - T_i)\!\left(Y_i - \hat{\mu}_0^{(-k(i))}(X_i)\right)}{1 - \hat{e}_{\text{clip}}^{(-k(i))}(X_i)}.$$

In Stage 2, a strongly regularized LightGBM regressor estimates $\hat{\tau}_{\text{DR}}(x)$ by regressing the out-of-fold pseudo-outcomes $\hat{\psi}_i^{(-k(i))}$ on $X_i$:

$$\hat{\tau}_{\text{DR}} = \arg\min_{f \in \mathcal{F}} \frac{1}{n} \sum_{i=1}^n \left(\hat{\psi}_i^{(-k(i))} - f(X_i)\right)^2.$$

Because AIPW pseudo-outcomes carry amplified residual variance from inverse weighting, `DRLearner`'s default Stage-2 regressor overrides the base LightGBM defaults (`min_child_samples=40`, `reg_lambda=0.0`) with heavier leaf and L2 regularization (`min_child_samples=60`, `reg_lambda=5.0`).

---

## 3. Algebraic Proof of Double Robustness

**Theorem (Double Robustness of the DR Pseudo-Outcome).**
Let $\hat{\mu}_0, \hat{\mu}_1, \hat{e}$ be nuisance functions trained on a sample strictly independent of $(X_i, T_i, Y_i)$, with $\hat{e}(x) \in (0, 1)$. Under SUTVA, unconfoundedness, and positivity,

$$\mathbb{E}[\psi_i \mid X_i = x] = \tau(x)$$

whenever **either** the outcome models are correctly specified ($\hat{\mu}_0(x) = \mu_0(x)$ and $\hat{\mu}_1(x) = \mu_1(x)$) **or** the propensity model is correctly specified ($\hat{e}(x) = e(x)$).

### Proof

Condition on $X_i = x$. Because $\hat{\mu}_0, \hat{\mu}_1, \hat{e}$ are fitted out-of-fold (independent of $(T_i, Y_i)$ given $X_i = x$), they act as fixed constants inside the expectation:

$$\mathbb{E}[\psi_i \mid X_i = x] = \hat{\mu}_1(x) - \hat{\mu}_0(x) + \frac{\mathbb{E}\!\left[T_i(Y_i - \hat{\mu}_1(x)) \mid X_i = x\right]}{\hat{e}(x)} - \frac{\mathbb{E}\!\left[(1 - T_i)(Y_i - \hat{\mu}_0(x)) \mid X_i = x\right]}{1 - \hat{e}(x)}.$$

By consistency ($T_i Y_i = T_i Y_i(1)$, $(1-T_i) Y_i = (1-T_i) Y_i(0)$) and unconfoundedness ($(Y_i(0), Y_i(1)) \perp\!\!\!\perp T_i \mid X_i$):

$$\mathbb{E}\!\left[T_i(Y_i - \hat{\mu}_1(x)) \mid X_i = x\right] = \mathbb{E}[T_i \mid X_i = x]\,\mathbb{E}[Y_i(1) - \hat{\mu}_1(x) \mid X_i = x] = e(x)\bigl(\mu_1(x) - \hat{\mu}_1(x)\bigr),$$

$$\mathbb{E}\!\left[(1 - T_i)(Y_i - \hat{\mu}_0(x)) \mid X_i = x\right] = \mathbb{E}[1 - T_i \mid X_i = x]\,\mathbb{E}[Y_i(0) - \hat{\mu}_0(x) \mid X_i = x] = \bigl(1 - e(x)\bigr)\bigl(\mu_0(x) - \hat{\mu}_0(x)\bigr).$$

Substituting back yields:

$$\mathbb{E}[\psi_i \mid X_i = x] = \hat{\mu}_1(x) - \hat{\mu}_0(x) + \frac{e(x)}{\hat{e}(x)}\bigl(\mu_1(x) - \hat{\mu}_1(x)\bigr) - \frac{1 - e(x)}{1 - \hat{e}(x)}\bigl(\mu_0(x) - \hat{\mu}_0(x)\bigr).$$

Now add and subtract $\tau(x) = \mu_1(x) - \mu_0(x)$:

$$\hat{\mu}_1(x) - \hat{\mu}_0(x) = \tau(x) - \bigl(\mu_1(x) - \hat{\mu}_1(x)\bigr) + \bigl(\mu_0(x) - \hat{\mu}_0(x)\bigr).$$

Grouping the $\mu_1 - \hat{\mu}_1$ and $\mu_0 - \hat{\mu}_0$ terms:

$$\begin{aligned}
\mathbb{E}[\psi_i \mid X_i = x] - \tau(x)
&= \left(\frac{e(x)}{\hat{e}(x)} - 1\right)\bigl(\mu_1(x) - \hat{\mu}_1(x)\bigr) + \left(1 - \frac{1 - e(x)}{1 - \hat{e}(x)}\right)\bigl(\mu_0(x) - \hat{\mu}_0(x)\bigr) \\
&= \left(\frac{e(x) - \hat{e}(x)}{\hat{e}(x)}\right)\bigl(\mu_1(x) - \hat{\mu}_1(x)\bigr) + \left(\frac{e(x) - \hat{e}(x)}{1 - \hat{e}(x)}\right)\bigl(\mu_0(x) - \hat{\mu}_0(x)\bigr).
\end{aligned}$$

Verify the second coefficient:

$$1 - \frac{1 - e(x)}{1 - \hat{e}(x)} = \frac{(1 - \hat{e}(x)) - (1 - e(x))}{1 - \hat{e}(x)} = \frac{e(x) - \hat{e}(x)}{1 - \hat{e}(x)}.$$

Therefore:

- **Case 1 (Correct outcome models):** $\hat{\mu}_1(x) = \mu_1(x)$ and $\hat{\mu}_0(x) = \mu_0(x) \implies \mu_t(x) - \hat{\mu}_t(x) = 0$ for both $t \implies \mathbb{E}[\psi_i \mid X_i = x] = \tau(x)$, even if $\hat{e}(x)$ is misspecified.
- **Case 2 (Correct propensity model):** $\hat{e}(x) = e(x) \implies e(x) - \hat{e}(x) = 0 \implies \mathbb{E}[\psi_i \mid X_i = x] = \tau(x)$, even if $\hat{\mu}_0(x), \hat{\mu}_1(x)$ are misspecified.
- **Second-order error rate (Neyman orthogonality):** Even when *both* nuisance models are imperfect, the bias is a **product of errors**: $\mathcal{O}\!\left(\|\hat{e} - e\|\cdot(\|\hat{\mu}_1 - \mu_1\| + \|\hat{\mu}_0 - \mu_0\|)\right)$. If each nuisance model converges at $o_P(n^{-1/4})$, their product is $o_P(n^{-1/2})$ — enabling valid downstream inference and faster CATE convergence. $\blacksquare$

---

## 4. Why Skipping $K$-Fold Cross-Fitting Causes Bias

Fitting $\hat{\mu}_0, \hat{\mu}_1, \hat{e}$ and constructing $\hat{\psi}_i$ (or X-learner imputed treatment effects) on the **same rows** violates the independence assumption used in Section 3 and introduces four severe failure modes:

1. **Residual Collapse (In-Sample Overfitting):** Flexible learners (e.g., boosted trees) fit training labels tightly, shrinking $Y_i - \hat{\mu}_{T_i}(X_i)$ artificially toward zero on training rows. The IPW bias-correction term disappears, silently collapsing the DR pseudo-outcome into a biased plug-in T-learner difference $\hat{\mu}_1(X_i) - \hat{\mu}_0(X_i)$.
2. **Correlated Nuisance Errors (Own-Observation Bias):** When $\hat{e}$ and $\hat{\mu}_t$ see observation $(X_i, T_i, Y_i)$, the expectation factorization $\mathbb{E}[T_i(Y_i - \hat{\mu}_1(X_i))/\hat{e}(X_i) \mid X_i] = \frac{e(X_i)}{\hat{e}(X_i)}(\mu_1(X_i) - \hat{\mu}_1(X_i))$ fails because the estimation errors are correlated with $Y_i$ and $T_i$ on the exact same row (Chernozhukov et al., 2018).
3. **Failure of Donsker / Empirical-Process Conditions:** Classical semi-parametric arguments assume low-complexity function classes satisfying Donsker entropy bounds. High-capacity ML ensembles (LightGBM, random forests, neural nets) violate Donsker conditions; without sample splitting, overfitting bias does not vanish at the $n^{-1/2}$ rate.
4. **Variance Explosion from Memorized Propensities:** An overfit propensity model pushes $\hat{e}(X_i)$ close to $1$ for treated training rows and close to $0$ for control training rows, or vice versa in leaf artifacts, inflating inverse weights $1/\hat{e}$ and creating extreme outlier pseudo-outcomes that poison Stage 2 regression.

**Enforcement:** In this repository, strict fold-index disjointness between nuisance fitting and pseudo-outcome construction is mandatory and asserted by automated `pytest` checks.

---

## 5. Uplift Evaluation Metrics (Radcliffe 2007, Tie-Safe)

Because individual $\tau_i$ is unobserved on real data (e.g., Criteo Uplift), models are evaluated by ranking units in descending order of predicted score $\hat{\tau}(x)$ and measuring cumulative incremental outcomes.

### Tie-Safe Block Aggregation

When a tree model assigns identical scores $\hat{\tau}(x)$ to many users (common on sparse binary datasets with ~0.29% conversion rate), breaking ties by row order can artificially inflate Qini/AUUC. We enforce **tie-safe block aggregation**: all observations sharing an identical $\hat{\tau}$ value are aggregated into a single atomic block and evaluated at the block endpoint, interpolating linearly across tied blocks so the metric is strictly permutation-invariant.

Let the cumulative statistics after including the top $k$ units (with $p = k/N \in [0, 1]$) be:

- $N_T(k) = \sum_{i \le k} T_i$, $\quad N_C(k) = \sum_{i \le k} (1 - T_i)$,
- $Y_T(k) = \sum_{i \le k} T_i Y_i$, $\quad Y_C(k) = \sum_{i \le k} (1 - T_i) Y_i$,

with full-sample totals $N_T = N_T(N)$, $N_C = N_C(N)$, $Y_T = Y_T(N)$, $Y_C = Y_C(N)$.

### Qini Curve & Qini Coefficient

Following Radcliffe (2007), the tie-safe incremental-gains **Qini curve** (`qini_curve`) evaluates cumulative incremental conversions at each descending unique-score block $b$ (with cumulative headcount $N(b) = N_T(b) + N_C(b) \in [0, N]$):

$$G(b) = Y_T(b) - Y_C(b)\,\frac{N_T(b)}{N_C(b)}, \qquad G(0) = 0.$$

*(Zero-control prefix convention matching `src/causal/metrics.py`: when cumulative control count $N_C(b) = 0$, the scaling ratio $N_T(b) / N_C(b)$ is set to `0.0`, yielding $G(b) = Y_T(b)$. This matches standard Radcliffe / scikit-uplift / causalml convention and prevents the pathological $\text{Qini}_{\text{norm}} > 1$ artifact that arises if pure-treated converters at the top of the ranking are zeroed out.)*

The random-targeting baseline is the straight line joining $(0, 0)$ to $(N, G(N))$:

$$G_{\text{rand}}(x) = G(N)\,\frac{x}{N}, \qquad x \in [0, N].$$

Using trapezoidal integration over headcount $x \in [0, N]$, let $A_{\text{model}} = \int_0^N G(x)\,dx$ and $A_{\text{rand}} = \frac{1}{2}\,N\,G(N)$. In `qini_auc_score`, two scales are exposed explicitly:

- **Unnormalized mean Qini gain (`qini_unnorm`, `normalize=False`):**
  $$\text{Qini}_{\text{unnorm}} = \frac{A_{\text{model}} - A_{\text{rand}}}{N},$$
  equivalently $\int_0^1 \bigl(G(pN) - p\,G(N)\bigr)\,dp$ in incremental-conversion-count units.
- **Normalized Qini coefficient (`qini_coeff`, `normalize=True`, default):**
  $$\text{Qini}_{\text{norm}} = \frac{A_{\text{model}} - A_{\text{rand}}}{A_{\text{perfect}} - A_{\text{rand}}},$$
  returning `0.0` when $|A_{\text{perfect}} - A_{\text{rand}}| \le 10^{-12}$.

**Distinction between factual-perfect ordering, oracle $\tau(x)$, and `qini_unnorm`:**
- The denominator $A_{\text{perfect}}$ uses the **factual-perfect ordering** $\tilde{s}_i = T_i Y_i - (1 - T_i) Y_i$, which ranks $(T=1, Y=1)$ first, neutral zero-outcome rows next, and $(T=0, Y=1)$ last (and generalizes to finite continuous $Y$). For all non-negative outcomes $Y \ge 0$, this guarantees $\text{Qini}_{\text{norm}} \le 1.0$.
- By contrast, the **oracle $\tau(x)$ ordering** (available only on synthetic DGPs) ranks by the true expected CATE $\tau(x_i) = \mu_1(x_i) - \mu_0(x_i)$. Because it cannot observe realized outcome noise $Y_i - \mu_{T_i}(X_i)$, its normalized Qini score is strictly below $1.0$ against the factual-perfect denominator.
- **`qini_unnorm`** omits the $A_{\text{perfect}} - A_{\text{rand}}$ denominator altogether and reports average excess cumulative incremental conversions over random targeting.

Every report states the exact scale explicitly alongside 95% bootstrap confidence intervals ($\ge 100$ resamples, `SEED = 42`).

### AUUC (Area Under the Uplift Curve, Headcount Units & Centered Over Random)

Following `src/causal/metrics.py`, the tie-safe cumulative **uplift curve** (`uplift_curve`) is expressed in **headcount units** at each unique-score block $b$:

$$U(b) = \begin{cases} \left(\dfrac{Y_T(b)}{N_T(b)} - \dfrac{Y_C(b)}{N_C(b)}\right) N(b), & \text{if } N_T(b) > 0 \text{ and } N_C(b) > 0, \\[8pt] 0, & \text{otherwise}, \end{cases} \qquad U(0) = 0.$$

The random-targeting baseline is $U_{\text{rand}}(x) = U(N)\,\frac{x}{N}$, with trapezoidal area $A_{U,\text{rand}} = \frac{1}{2}\,N\,U(N)$. Both AUUC variants in `auuc_score` are **centered over the random baseline** (so a random or constant predictor scores exactly `0.0`):

- **Unnormalized AUUC (`auuc`, `normalize=False`, default):**
  $$\text{AUUC} = \frac{A_U - A_{U,\text{rand}}}{N} = \frac{\int_0^N U(x)\,dx - \frac{1}{2}\,N\,U(N)}{N}.$$
- **Normalized AUUC (`auuc_norm`, `normalize=True`):**
  $$\text{AUUC}_{\text{norm}} = \frac{A_U - A_{U,\text{rand}}}{A_{U,\text{perfect}} - A_{U,\text{rand}}},$$
  returning `0.0` when $|A_{U,\text{perfect}} - A_{U,\text{rand}}| \le 10^{-12}$.

Here $A_{U,\text{perfect}}$ uses the factual-perfect uplift ordering score aligned to the outcome midpoint $y_{\text{mid}} = \frac{1}{2}(\min_j Y_j + \max_j Y_j)$:

$$\tilde{u}_i = (2 T_i - 1)\bigl(Y_i - y_{\text{mid}}\bigr).$$

For binary $Y \in \{0, 1\}$, $y_{\text{mid}} = 0.5$, so $\tilde{u}_i$ ranks $(T=1, Y=1)$ and $(T=0, Y=0)$ together in the top block (equivalent to $\mathbb{I}[T_i = Y_i]$). This avoids the $N_C(b) = 0 \implies U(b) = 0$ collapse in cumulative rate differences and stays well-defined even when $\text{ATE} = 0$. *(When $N_T(b)/N(b) = 0.5$, $U(b) = 2\,G(b)$; under imbalanced splits such as Criteo's ~85/15 split, $G(b)$ and $U(b)$ weight strata differently.)*

### Uplift@k (Fractional, Tie-Safe)

In `uplift_at_k`, $k \in (0, 1]$ is a **targeting fraction** (not an integer row count), defining target headcount $m = \max(1, \operatorname{round}(k N))$. Let $b^*$ be the first descending unique-score block with cumulative count $N(b^*) \ge m$:

- If $b^* = 0$ (the entire top-$k$ falls inside the first tied block), use the full block totals $(\tilde{N}_T, \tilde{N}_C, \tilde{Y}_T, \tilde{Y}_C) = (n_{T,0}, n_{C,0}, y_{T,0}, y_{C,0})$, guaranteeing bit-exact equality with overall $\text{ATE}$ for constant predictors.
- Otherwise, apply exact fractional weighting $f = \dfrac{m - N(b^* - 1)}{n_{b^*}}$ to the boundary tie block:
  $$\tilde{N}_T = N_T(b^*-1) + f\,n_{T,b^*}, \quad \tilde{N}_C = N_C(b^*-1) + f\,n_{C,b^*}, \quad \tilde{Y}_T = Y_T(b^*-1) + f\,y_{T,b^*}, \quad \tilde{Y}_C = Y_C(b^*-1) + f\,y_{C,b^*}.$$

Then:

$$\text{Uplift@}k = \begin{cases} \dfrac{\tilde{Y}_T}{\tilde{N}_T} - \dfrac{\tilde{Y}_C}{\tilde{N}_C}, & \text{if } \tilde{N}_T > 0 \text{ and } \tilde{N}_C > 0, \\[8pt] \text{NaN}, & \text{otherwise (single-arm slice)}. \end{cases}$$

For a budget-constrained cohort of $n_{\text{targeted}} = \min(N, \lfloor B / c \rfloor)$ users (coupon cost $c$, incremental margin $m_{\text{inc}}$ per converted customer), expected net incremental profit (USD) is:

$$\Pi(n_{\text{targeted}}) = n_{\text{targeted}} \cdot \text{Uplift} \cdot m_{\text{inc}} - n_{\text{targeted}} \cdot c.$$

---

## 6. Off-Policy Evaluation (OPE) for Contextual Bandits

Consider logged multi-position contextual bandit data $\mathcal{D} = \{(x_i, a_i, l_i, r_i, p_i)\}_{i=1}^n$ generated by a known stochastic **behavior (logging) policy** $\pi_0(a \mid x, l)$, where arrays are normalized in `src/causal/ope.py` to canonical 3D shape `(n, K, L)` ($n$ rounds, $K = |\mathcal{A}|$ actions, $L$ slate positions; 2D `(n, K)` inputs map to $L = 1, l_i = 0$):

- $x_i \sim \mathbb{P}(X)$ is the context,
- $l_i \in \{0, \dots, L - 1\}$ is the logged slot/position index (defaults to $l_i = 0$ when omitted),
- $a_i \sim \pi_0(\cdot \mid x_i, l_i)$ is the logged action with propensity $p_i = \pi_0(a_i \mid x_i, l_i) \in (0, 1]$,
- $r_i \in \mathbb{R}$ is the observed reward with conditional mean $q(x, a, l) = \mathbb{E}[r \mid x, a, l]$.

We wish to estimate the value of a new **evaluation policy** $\pi_e(a \mid x, l)$ without deploying it online:

$$V(\pi_e) \triangleq \mathbb{E}_{(x, l),\, a \sim \pi_e(\cdot \mid x, l)}\bigl[q(x, a, l)\bigr].$$

Define the **importance weight** for round $i$:

$$w_i \triangleq \frac{\pi_e(a_i \mid x_i, l_i)}{p_i} = \frac{\pi_e(a_i \mid x_i, l_i)}{\pi_0(a_i \mid x_i, l_i)}.$$

Let $\hat{q}(x, a, l)$ denote an estimated reward model (shape `(n, K, L)`, fitted strictly out-of-fold / cross-fitted when learned on $\mathcal{D}$).

### Estimator Definitions

1. **Direct Method (DM):**
   $$\hat{V}_{\text{DM}}(\pi_e) = \frac{1}{n} \sum_{i=1}^n \sum_{a \in \mathcal{A}} \pi_e(a \mid x_i, l_i)\,\hat{q}(x_i, a, l_i).$$

2. **Inverse Propensity Scoring (IPS):**
   $$\hat{V}_{\text{IPS}}(\pi_e) = \frac{1}{n} \sum_{i=1}^n w_i r_i.$$

3. **Self-Normalized IPS (SNIPS / Hájek):**
   $$\hat{V}_{\text{SNIPS}}(\pi_e) = \frac{\sum_{i=1}^n w_i r_i}{\sum_{i=1}^n w_i} \qquad \left(\text{requires } \sum_{i=1}^n w_i > 0\right).$$

4. **Clipped-IPS (cIPS, finite threshold $M > 0$):**
   $$\hat{V}_{\text{cIPS}}(\pi_e; M) = \frac{1}{n} \sum_{i=1}^n \min(w_i, M)\, r_i.$$
   *(Note: weight clipping caps the ratio $w_i$ at $M$, which differs subtly from propensity clipping $w_i = \pi_e(a_i \mid x_i, l_i) / \max(p_i, \epsilon)$. Both introduce truncation bias in exchange for bounded variance $\le M^2 \mathbb{E}[r^2] / n$. `estimate_clipped_ips` strictly requires finite $M > 0$.)*

5. **Doubly Robust (DR; Dudík et al., 2011):**
   $$\hat{V}_{\text{DR}}(\pi_e) = \frac{1}{n} \sum_{i=1}^n \left[ \sum_{a \in \mathcal{A}} \pi_e(a \mid x_i, l_i)\,\hat{q}(x_i, a, l_i) + w_i\bigl(r_i - \hat{q}(x_i, a_i, l_i)\bigr) \right].$$

6. **Clipped Doubly Robust (Clipped-DR, threshold $M > 0$):**
   $$\hat{V}_{\text{cDR}}(\pi_e; M) = \frac{1}{n} \sum_{i=1}^n \left[ \sum_{a \in \mathcal{A}} \pi_e(a \mid x_i, l_i)\,\hat{q}(x_i, a, l_i) + \min(w_i, M)\bigl(r_i - \hat{q}(x_i, a_i, l_i)\bigr) \right].$$
   *(In `estimate_dr(..., clip_max=M)`, setting `clip_max=None` or `np.inf` leaves weights unclipped, matching `obp`'s `lambda_=np.inf` default.)*

7. **Self-Normalized Doubly Robust (SNDR):**
   $$\hat{V}_{\text{SNDR}}(\pi_e) = \frac{1}{n} \sum_{i=1}^n \sum_{a \in \mathcal{A}} \pi_e(a \mid x_i, l_i)\,\hat{q}(x_i, a, l_i) + \frac{\sum_{i=1}^n w_i\bigl(r_i - \hat{q}(x_i, a_i, l_i)\bigr)}{\sum_{i=1}^n w_i} \qquad \left(\text{requires } \sum_{i=1}^n w_i > 0\right).$$

### Bias–Variance Summary

| Estimator | Unbiased? | Consistent? | Typical Bias | Typical Variance | Needs $\hat{q}$? | Needs $\pi_0$? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **DM** | No (unless $\hat{q}=q$) | Only if $\hat{q} \to q$ | High under misspecification | Low | Yes | No |
| **IPS** | Yes (exact $\pi_0$) | Yes | Zero | Very high under small $p_{\min}$ | No | Yes |
| **SNIPS** | No (finite $n$) | Yes | Low ($\mathcal{O}(1/n)$) | Lower than IPS; bounded in $[r_{\min}, r_{\max}]$ | No | Yes |
| **Clipped-IPS** | No | Only if $M_n \to \infty$ | Bias grows as $M$ drops | Capped by $M^2$ | No | Yes |
| **DR** | Yes (if $\hat{q}=q$ OR $\hat{\pi}_0=\pi_0$) | Yes | Product-of-errors | Lower than IPS when $\hat{q}$ is informative | Yes | Yes |
| **Clipped-DR** | No (unless $\hat{q}=q$) | Only if $M_n \to \infty$ or $\hat{q}=q$ | Truncation bias times residual error | Residual variance capped by $M^2$ | Yes | Yes |
| **SNDR** | No (finite $n$) | Yes | Low + product-of-errors | Often lowest variance DR variant | Yes | Yes |

### Double Robustness Identity for Contextual Bandits

With out-of-fold $\hat{q}$ and estimated logging propensities $\hat{\pi}_0$:

$$\mathbb{E}\bigl[\hat{V}_{\text{DR}}(\pi_e)\bigr] - V(\pi_e) = \mathbb{E}_{(x, l),\, a \sim \pi_e(\cdot \mid x, l)}\!\left[\left(\frac{\pi_0(a \mid x, l)}{\hat{\pi}_0(a \mid x, l)} - 1\right)\bigl(q(x, a, l) - \hat{q}(x, a, l)\bigr)\right].$$

Thus DR is unbiased if **either** $\hat{\pi}_0 = \pi_0$ **or** $\hat{q} = q$.

### Kish's Effective Sample Size (ESS)

To diagnose importance-weight concentration alongside every IPS, SNIPS, Clipped-IPS, DR, Clipped-DR, and SNDR estimate, compute **Kish's Effective Sample Size** (implemented with max-weight rescaling $\tilde{w}_i = w_i / \max_j w_j$ to prevent float64 overflow/underflow):

$$\text{ESS} \triangleq \begin{cases} \dfrac{\left(\sum_{i=1}^n \tilde{w}_i\right)^2}{\sum_{i=1}^n \tilde{w}_i^2} \in [1, n], & \text{if } \max_i w_i > 0 \text{ and } \sum_{i=1}^n \tilde{w}_i^2 > 0, \\[8pt] 0.0, & \text{otherwise (all weights zero)}, \end{cases} \qquad \text{ESS\%} = 100 \cdot \frac{\text{ESS}}{n}.$$

- When all weights are equal and positive ($w_i = c > 0$, e.g., on-policy $\pi_e = \pi_0$), $\text{ESS} = n$ ($\text{ESS\%} = 100\%$).
- When all weights vanish ($\max_i w_i = 0$, e.g., disjoint policy support), `kish_ess` explicitly returns `(0.0, 0.0)` instead of `NaN`.
- If a single logged round dominates ($w_1 \gg w_2, \dots, w_n$), $\text{ESS} \to 1$: an $n = 100{,}000$ dataset effectively behaves like 1 observation.

### Variance Explosion Intuition ($\operatorname{Var} \sim 1 / p_{\min}$)

For exact IPS, $\mathbb{E}[w_i r_i] = V(\pi_e)$, and the variance is:

$$\operatorname{Var}\bigl(\hat{V}_{\text{IPS}}(\pi_e)\bigr) = \frac{1}{n}\left(\mathbb{E}_{x,\, a \sim \pi_0}\!\left[\frac{\pi_e(a \mid x)^2}{\pi_0(a \mid x)^2}\,r^2\right] - V(\pi_e)^2\right).$$

Changing measure from $a \sim \pi_0$ to $a \sim \pi_e$ (since $\pi_0(a \mid x)\,\frac{\pi_e^2}{\pi_0^2} = \pi_e(a \mid x)\,\frac{\pi_e}{\pi_0}$):

$$\operatorname{Var}\bigl(\hat{V}_{\text{IPS}}(\pi_e)\bigr) = \frac{1}{n}\left(\mathbb{E}_{x,\, a \sim \pi_e}\!\left[\frac{\pi_e(a \mid x)}{\pi_0(a \mid x)}\,\mathbb{E}[r^2 \mid x, a]\right] - V(\pi_e)^2\right).$$

Suppose there is a context region of probability mass $\alpha > 0$ where the evaluation policy puts substantial weight $\pi_e(a^* \mid x) \approx 1$ on an action rarely logged by the behavior policy ($\pi_0(a^* \mid x) \approx p_{\min}$), with $\mathbb{E}[r^2 \mid x, a^*] \ge c > 0$. Then:

$$\operatorname{Var}\bigl(\hat{V}_{\text{IPS}}(\pi_e)\bigr) \gtrsim \frac{\alpha c}{n\, p_{\min}}, \qquad \max_i w_i \le \frac{1}{p_{\min}}.$$

Therefore:

- **Standard error scales as $\mathcal{O}\!\left(1 / \sqrt{n\, p_{\min}}\right)$** — shrinking $p_{\min}$ by $10\times$ requires $10\times$ more logged rounds just to keep estimator variance constant.
- Even when DR uses an accurate $\hat{q}$, residual noise $\sigma_r^2(x, a) = \operatorname{Var}(r \mid x, a)$ is still multiplied by $w_i^2$, so $\operatorname{Var}(\hat{V}_{\text{DR}})$ remains $\mathcal{O}(1 / (n\,p_{\min}))$ under irreducible reward noise (though substantially smaller than IPS when $\mathbb{E}[(r - \hat{q})^2] \ll \mathbb{E}[r^2]$).
- Always report $\text{ESS}$, $\max_i w_i$, and $\min_i p_i$ alongside every policy-value estimate, and publish the $p_{\min}$ threshold where raw IPS confidence intervals become uninformative.

---

## 7. Budgeted Campaign Allocation, Segment Decomposition & Waste (`budget_sim.py`)

Given a total budget $B \ge 0$, unit coupon/incentive cost $c > 0$, and incremental margin $m_{\text{inc}} \ge 0$ per converted customer, the maximum affordable headcount is $K_{\max} = \min(N, \lfloor B / c \rfloor)$ (with spend strictly $\le B$). When `stop_at_breakeven=True`, targeting additionally stops at the break-even uplift threshold $\tau_{\text{be}} = c / m_{\text{inc}}$ (selecting only rows with score $> \tau_{\text{be}}$, or zero rows when $m_{\text{inc}} = 0$).

### Monotonic-Coupling Segment Decomposition

Because joint potential outcomes $(Y_i(0), Y_i(1))$ are never simultaneously observed, `budget_sim._compute_segment_breakdown` decomposes each targeted unit into expected segment probabilities using **monotonic (comonotonic) coupling** on clipped marginals $\bar{\mu}_0 = \operatorname{clip}(\mu_0, 0, 1)$ and $\bar{\mu}_1 = \operatorname{clip}(\mu_0 + \tau, 0, 1)$ (where $\tau = \mu_1 - \mu_0$):

$$\begin{aligned}
p_{\text{Sure Thing}}(x)   &= \min(\bar{\mu}_0, \bar{\mu}_1), \\
p_{\text{Persuadable}}(x)  &= \max(\bar{\mu}_1 - \bar{\mu}_0, 0) = \max(\tau, 0) \;\; (\text{unclipped}), \\
p_{\text{Sleeping Dog}}(x) &= \max(\bar{\mu}_0 - \bar{\mu}_1, 0) = \max(-\tau, 0) \;\; (\text{unclipped}), \\
p_{\text{Lost Cause}}(x)   &= \max\bigl(1 - \max(\bar{\mu}_0, \bar{\mu}_1), 0\bigr).
\end{aligned}$$

These four probabilities are non-negative and sum identically to $1$ ($100\%$).

### Baseline-Converter ("Sure-Thing") Waste

Spend spent on customers who would have converted *without* treatment ($Y(0) = 1$) is measured as:

$$W_{\text{oracle}}(\mathcal{S}) = \sum_{i \in \mathcal{S}} \mathbb{E}[Y_i(0) \mid X_i] \cdot c = c \sum_{i \in \mathcal{S}} \mu_0(X_i),$$

with its empirical RCT counterpart on targeted cohort $\mathcal{S}$:

$$W_{\text{emp}}(\mathcal{S}) = |\mathcal{S}| \cdot \hat{p}_0(\mathcal{S}) \cdot c, \qquad \hat{p}_0(\mathcal{S}) = \frac{\sum_{i \in \mathcal{S}} (1 - T_i)\,Y_i}{\sum_{i \in \mathcal{S}} (1 - T_i)}.$$

*(Note: $\mathbb{E}[Y(0)] \times c$ captures all baseline converters — both Sure Things and Sleeping Dogs — because under monotonic coupling $\mu_0 = p_{\text{Sure Thing}} + p_{\text{Sleeping Dog}}$.)*

---

## 8. References

- Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018). *Double/debiased machine learning for treatment and structural parameters.* The Econometrics Journal, 21(1), C1–C68.
- Dudík, M., Langford, J., & Li, L. (2011). *Doubly robust policy evaluation and learning.* ICML.
- Kennedy, E. H. (2023). *Towards optimal doubly robust estimation of heterogeneous causal effects.* Electronic Journal of Statistics, 17(2), 3008–3049.
- Radcliffe, N. (2007). *Using control groups to target on predicted lift: Building and assessing uplift model.* Direct Marketing Analytics Journal, 14–21.
- Saito, Y., Aihara, S., Matsutani, M., & Narita, Y. (2021). *Open Bandit Dataset and Pipeline: Towards realistic and reproducible off-policy evaluation.* NeurIPS Datasets & Benchmarks.
- Swaminathan, A., & Joachims, T. (2015). *The self-normalized estimator for counterfactual learning.* NeurIPS.
