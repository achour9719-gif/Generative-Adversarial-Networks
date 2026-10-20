# Research Overview

This document explains *why* the project exists, *what* it set out to answer, *which data* it uses, *how* the methodology is built, and *what was found*. It covers only what the notebook `returnsGANs_clean.ipynb` contains. Anything the notebook does not state is marked **[not documented in the notebook]**.

---

## 1. Financial motivation

### 1.1 Why generate synthetic returns?

Many quantitative workflows need large numbers of *plausible* return paths:

| Use case | Why one historical path is not enough |
|---|---|
| Risk (VaR / Expected Shortfall) | Tail estimates from one history are noisy, and extreme events are rare |
| Stress testing | Scenarios are needed that are *like* crises but not identical to past ones |
| Strategy back-testing | A strategy tuned on one path over-fits it, and alternative paths test robustness |
| Data augmentation | ML models trained on financial data are data-starved |

Classical answers include bootstrap resampling, Gaussian or Student-t random walks, and GARCH-family models. Each imposes structure. For example, a Gaussian has zero excess kurtosis, and GARCH fixes the functional form of volatility dynamics. A **Generative Adversarial Network (GAN)** instead learns a sampler `G(z)` whose outputs are hard to distinguish from real data, without a parametric likelihood.

### 1.2 Stylized facts of equity returns

The notebook measures several well-known empirical regularities, the "stylized facts", of daily equity index returns:

1. **Heavy tails.** Extreme moves are far more frequent than a Gaussian predicts. In this dataset, normalized SPX returns have an **excess kurtosis of 17.29**.
2. **Negative skewness.** Large down moves are somewhat more common than large up moves. The data shows a **skew of −0.11**.
3. **Volatility clustering and regimes.** High-volatility days follow high-volatility days. The notebook measures this with run lengths of high rolling volatility (§7) and with Markov transition matrices between volatility classes (§8).
4. **Little linear autocorrelation in returns.** This is a classical stylized fact. **The notebook does not test it.**

A useful generator must reproduce (1)–(3) to be valuable for risk applications.

---

## 2. Research questions

The notebook has section headers but no prose statement of its research questions. The questions below are **inferred from the structure of the experiments**:

1. **Which GAN objective best reproduces the marginal distribution of SPX returns, including tails?** The candidates are a vanilla GAN, WGAN with weight clipping and WGAN-GP (§4–§6).
2. **Can training be "stabilized" towards the right higher moments?** WGAN-GP-stab adds a phase-2 moment-matching penalty and a learning-rate drop (§4).
3. **Do generated sequences reproduce volatility clustering?** See the rolling-volatility exceedance runs in §7.
4. **How should a volatility regime be encoded as a conditioning label?** The candidates are discrete terciles and volatility × direction (§8).
5. **Is continuous volatility conditioning better than discrete regime labels?** This compares FiLM-CGAN with three classes against a log-σ CGAN with a calibration penalty (§9–§11).

---

## 3. Dataset

| Item | Value | Source in notebook |
|---|---|---|
| File | `hist_fixing.xlsx`, sheet `SPX` | Cell 3 |
| Columns | `Date`, `SPX index` (index level) | Cell 3 |
| Period | 1927-12-30 → 2026-10-20 | Read from file (not printed in notebook) |
| Number of prices | 24,818 | Read from file |
| Number of returns | **24,817** | Cell 3 output |
| Frequency | Daily (trading days) | Inferred from dates |
| Data vendor / source | **[not documented in the notebook]** | – |

The `Date` column has timezone offsets (`-05:00` / `-04:00`), which triggers the pandas `UserWarning` / `FutureWarning` in cell 3. The warnings are harmless for the analysis because only the order of the rows is used.

### 3.1 Preprocessing

1. **Simple returns.** `r_t = P_t / P_{t-1} − 1` (`pct_change`). The notebook does not use log-returns.
2. **Z-scoring.** `r̃_t = (r_t − mean(r)) / std(r)`, using full-sample mean and standard deviation. Since revision 1 the notebook prints the raw values: mean 0.000316 and std 0.011905 per day.
3. **Resulting statistics.** Mean 0, std 1, skew **−0.1105**, excess kurtosis **17.2858**.
4. **Windowing.** Overlapping windows of length 32 with stride 1 give `X ∈ ℝ^{24,786 × 32}`.

Because the windows overlap, each interior return appears in up to 32 windows. Statistics computed on the flattened `X` therefore weight observations slightly differently from the raw series: the flattened kurtosis is 17.2762 against 17.2858 for the raw series.

> **Note on standardization.** Full-sample z-scoring uses information from the whole history. That is acceptable for unconditional distribution modelling, but it would be look-ahead bias in any forecasting or back-testing use.

---

## 4. Methodology

### 4.1 Common architecture

All unconditional models share the same two networks:

- **Generator** `G: ℝ^128 → ℝ^32`. Linear(128→256), ReLU, Linear(256→256), ReLU, Linear(256→256), ReLU, Linear(256→32). The output layer is linear, so any real value is possible.
- **Critic/Discriminator** `C: ℝ^32 → ℝ`. Linear(32→256), LeakyReLU(0.2), ×3, then Linear(256→1). It has no sigmoid and no batch normalization.

Parameter counts, derived from the layer sizes: the generator has **172,832** parameters and the critic **140,289**. Both values match the checkpoint file sizes at 4 bytes per float32.

### 4.2 Training objectives compared

| Model | Idea |
|---|---|
| Vanilla GAN | Discriminator classifies real/fake with binary cross-entropy. The generator uses the non-saturating loss. |
| WGAN-Clip | Critic estimates the Wasserstein-1 distance. A Lipschitz constraint is enforced by clipping weights to [−0.01, 0.01]. |
| WGAN-GP | Same objective, with Lipschitz enforced by a gradient-norm penalty on interpolates (λ = 10). |
| WGAN-GP-stab | WGAN-GP. Once kurtosis exceeds 9, the LR is divided by 4 and the generator loss gains skewness and kurtosis penalties. |

Shared training ingredients:

- **Batch size** 256, **96 batches per epoch**. That is `range(0, 24786−256+1, 256)`, so 210 windows per epoch are left out at random.
- **Exponential moving average** of generator weights with β = 0.995. The EMA generator is the one evaluated and saved.
- **Periodic evaluation** every 50 epochs: three samples of 24,786 windows each, from which the KS statistic, kurtosis and skewness are computed.
- **Composite score**: `KS/0.02 + |kurt − kurt_real|/2 + |skew − skew_real|/0.2`. A checkpoint is saved whenever the score improves.
- Seed `torch.manual_seed(42)` and `np.random.seed(42)` before each training run.

See [`mathematical_foundations.md`](mathematical_foundations.md) for the derivations and [`notebook_walkthrough.md`](notebook_walkthrough.md) for code-level detail.

### 4.3 Evaluation tools

- **Moments.** Mean, std, skewness, excess kurtosis (Fisher definition, `scipy.stats.kurtosis`).
- **Two-sample Kolmogorov–Smirnov statistic** between real and generated flattened values.
- **Histograms and QQ plots.** QQ quantiles run from 0.1% to 99.9%.
- **Kurtosis trajectory** over training, from the evaluation logs.
- **Temporal structure.** Rolling 32-day standard deviation; periods above each series' own 70th percentile; mean and maximum run length of those periods.

### 4.4 Conditional extension

The unconditional models produce one "average" window distribution. To control the **volatility regime**, the notebook builds two conditional GANs:

1. **Label design (§8).** It compares candidate labels: **A**, terciles of window std (3 classes), and **B**, median std × sign of the cumulative window return (4 classes). It looks at per-class statistics, pairwise KS and Markov transition matrices. Candidate A is used afterwards (`K_CLASSES = 3`, `CTX = labels_A`). **The notebook does not state why A was chosen.**
2. **Discrete FiLM-CGAN (§9).** Feature-wise Linear Modulation: each hidden layer of both G and C is modulated as `γ(c)·h + β(c)` with per-class embeddings. Training is warm-started from the WGAN-GP-stab generator and critic weights.
3. **Continuous log-σ CGAN (§10).** The context is the standardized log of the window's own standard deviation. `γ` and `β` are linear functions of the context. A **calibration penalty** forces the generated window std to equal the requested σ over the full observed σ range.
4. **Comparison (§11).** Per-bucket scores, conditioning response curve, and replay of the historical volatility path.

---

## 5. Findings

See [`experiments_and_results.md`](experiments_and_results.md) for all numbers. This section summarises them and separates observation from interpretation.

### 5.1 Observed (directly from notebook outputs)

- WGAN-GP-stab achieved the lowest composite score (**4.80**). It was followed by WGAN-GP (6.28), WGAN-Clip (7.97) and GAN-Van (10.69).
- WGAN-Clip had the lowest KS statistic (**0.0150**) but a low kurtosis (3.06).
- GAN-Van produced a too-narrow distribution (std 0.59) with light tails (kurtosis 1.88).
- No model exceeded an excess kurtosis of 9.84, against 17.28 for the real data.
- WGAN-GP over-produced negative skew (−0.39 against −0.11). The phase-2 skew penalty of WGAN-GP-stab brought it to −0.14.
- In the rolling-volatility analysis, real high-volatility runs had a mean length of 51.4 days and a maximum of 335. The models ranged from 22.3 to 32.4 (mean) and 90 to 162 (maximum).
- Volatility-tercile labels are persistent: the diagonal of the transition matrix is 0.63 / 0.45 / 0.68.
- Continuous log-σ conditioning scored 2.19, against 4.32 for discrete labels (seeded re-evaluation, revision 1). Its generated std followed the requested σ closely up to ≈ 1.5. **The comparison is not conclusive**: the saved discrete-CGAN checkpoint does not match its training log and appears under-trained (see `CHANGELOG.md`, I3).
- When replaying the historical σ path, model B's 20-draw maximum rolling vol range brackets the real maximum of 4.63 ([3.72, 5.38] seeded in revision 1; [3.92, 4.92] in the earlier unseeded run). Model A's range lies below it ([1.91, 4.11]; previously [1.79, 3.84]).

### 5.2 Interpretation (not proven by the notebook)

- The Wasserstein objective gives a useful gradient even when real and fake distributions barely overlap. That is consistent with GAN-Van's collapse and the WGANs' better fit.
- The kurtosis gap probably reflects the scarcity of extreme observations (a few crisis days) and the smoothing bias of MLP generators fed Gaussian noise.
- Because windows are generated independently, persistence longer than 32 days cannot be represented. Volatility regimes have to come from outside the generator, which is what model B's conditioning provides.
- Model B "decodes" a volatility level into a return window. To produce genuinely new scenarios, it would need a separate model of the volatility path, for example GARCH or a regime-switching model. **The notebook does not implement this.**

---

## 6. Open points and missing information

| Topic | Status |
|---|---|
| Data vendor / licence of `hist_fixing.xlsx` | Not documented |
| Raw (pre-normalization) mean and std of returns | Printed since revision 1: 0.000316 / 0.011905 |
| Training hardware and run time | Not documented. The final execution ran on CPU, loading checkpoints. |
| Training curves (losses, Wasserstein estimates) | Code exists, but the outputs are absent because all models were loaded from disk |
| Rationale for score weights (0.02, 2.0, 0.2) | Not documented |
| Rationale for phase-2 kurtosis target 10.5 | Not documented. It equals the training-time reference kurtosis (≈ 10.54) inferred from the logs. |
| Why Candidate A labels were selected | Not documented |
| Data version used to train checkpoints | Differs from the current file. Reference kurtosis/skew recovered exactly (10.5386 / −0.1156), but the file itself could not be identified (`CHANGELOG.md`, I2). |
| Discrete-CGAN checkpoint | Does not match its log's best epoch, so model A results are not representative of a fully trained discrete CGAN (`CHANGELOG.md`, I3). |
| Out-of-sample / held-out evaluation | Not performed |
| Downstream financial use (VaR, pricing) | Not performed |
