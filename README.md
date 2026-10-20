# Financial Returns GANs

**Generative Adversarial Networks for synthetic S&P 500 daily returns: from vanilla GANs to volatility-conditioned WGAN-GP.**

This repository documents a research notebook that trains, compares and conditions several GAN variants on 32-day windows of standardized S&P 500 (SPX) daily returns. The aim is to reproduce the *stylized facts* of equity returns, above all heavy tails (excess kurtosis), slight negative skew and volatility clustering, which simple parametric models such as the Gaussian tend to miss.

> All research code, results and figures are in a single notebook, [`returnsGANs_clean.ipynb`](returnsGANs_clean.ipynb). The files under [`docs/`](docs/) explain it from first principles.
>
> **Revision 1 (2026-10-20):** verified bug fixes and a reproducibility audit. No experiment or hyper-parameter was changed and no model was retrained. See [`docs/CHANGELOG.md`](docs/CHANGELOG.md).

---

## Research motivation

Risk management, stress testing and strategy back-testing all need return scenarios. Historical simulation has only one realised path, and Gaussian or GARCH-type models impose a parametric form. A GAN learns to sample from the empirical distribution of return *windows* without assuming a parametric family. The open questions are whether it reproduces the features that matter in finance:

- **Fat tails.** Normalized SPX daily returns have an excess kurtosis of about 17 in this dataset, against 0 for a Gaussian.
- **Asymmetry.** The skew is slightly negative (≈ −0.11).
- **Volatility regimes and clustering.** Calm and turbulent periods persist.

## Methodology at a glance

| Step | What the notebook does |
|---|---|
| Data | SPX daily closes, 1927-12-30 → 2026-10-20 (24,818 prices → 24,817 simple returns) |
| Preprocessing | Simple returns `pct_change()`, z-scored with full-sample mean and standard deviation |
| Samples | Overlapping (stride 1) windows of 32 consecutive returns → 24,786 training windows |
| Backbone | 4-layer MLP generator (noise 128 → 256 → 256 → 256 → 32) and MLP critic (32 → 256 → 256 → 256 → 1) |
| Unconditional models | Vanilla GAN, WGAN with weight clipping, WGAN-GP, and WGAN-GP with a "stabilization" phase (moment-matching penalty and LR drop) |
| Model selection | Composite score `KS/0.02 + abs(Δkurtosis)/2 + abs(Δskew)/0.2` on an EMA generator every 50 epochs, keeping the best checkpoint |
| Evaluation | Moments, two-sample Kolmogorov–Smirnov, histograms, QQ plots, kurtosis trajectories, rolling-volatility run lengths |
| Conditional models | Two conditional WGAN-GPs warm-started from WGAN-GP-stab, using FiLM conditioning: **(A)** discrete volatility tercile labels and **(B)** continuous standardized log-volatility with a volatility-calibration penalty |

## Models implemented

| Model | Loss | Optimizer | Key hyper-parameters |
|---|---|---|---|
| **GAN-Van** | Non-saturating BCE GAN | Adam(1e-4, β=(0.5, 0.999)) | 1 D-step / G-step, 2000 epochs |
| **WGAN-Clip** | Wasserstein critic, weight clipping | RMSprop(5e-5) | clip = 0.01, n_critic = 5, 2000 epochs |
| **WGAN-GP** | Wasserstein and gradient penalty | Adam(1e-4, β=(0, 0.9)) | λ = 10, n_critic = 5, 2000 epochs |
| **WGAN-GP-stab** | WGAN-GP; a phase 2 (triggered when kurtosis > 9) adds skew and kurtosis penalties and divides the LR by 4 | Adam(1e-4 → 2.5e-5) | skew_w = 0.5, kurt_w = 0.02, kurtosis target 10.5 ± 1 |
| **CGAN-FiLM (discrete)** | Conditional WGAN-GP, 3 volatility-tercile classes | Adam(G 2e-5, C 5e-5) | warm-started from WGAN-GP-stab, 400 epochs |
| **CGAN log-σ (continuous)** | Conditional WGAN-GP with calibration penalty `λ_cal·(std(G(z,σ))/σ − 1)²` | Adam(1e-4, β=(0, 0.9)) | λ_cal = 10, warm-started, 200 epochs |

Every unconditional model also keeps an exponential moving average (EMA, β = 0.995) of the generator weights, and that EMA generator is the one evaluated and checkpointed.

## Key results (as reported in the notebook)

All numbers below are the published checkpoints evaluated on the current data file; see *Limitations* for the data-version and checkpoint caveats.

**Unconditional models.** Statistics computed on 24,786 × 32 generated values from each best checkpoint (notebook §6):

| Model | mean | std | skew | excess kurt | KS | score ↓ |
|---|---:|---:|---:|---:|---:|---:|
| **Real** | 0.0001 | 1.0004 | −0.1105 | 17.2762 | – | – |
| GAN-Van | 0.0129 | 0.5913 | −0.1576 | 1.8849 | 0.0551 | 10.69 |
| WGAN-Clip | 0.0045 | 0.9217 | −0.1318 | 3.0615 | **0.0150** | 7.97 |
| WGAN-GP | −0.0013 | 0.9607 | −0.3869 | 9.7397 | 0.0226 | 6.28 |
| WGAN-GP-stab | 0.0029 | 0.9730 | −0.1390 | **9.8340** | 0.0187 | **4.80** |

<p align="center"><img src="docs/figures/03_qq_plots.png" width="640" alt="QQ plots of real vs generated quantiles for the four unconditional models"></p>

**Conditional models.** Per-volatility-bucket scores, where lower is better (notebook §11, seeded re-evaluation):

| Model | low_vol score | mid_vol score | high_vol score | **average** |
|---|---:|---:|---:|---:|
| A: discrete labels (FiLM) ⚠ | 4.54 | 1.45 | 6.97 | 4.32 |
| B: continuous log-σ (calibrated) | 2.55 | 1.34 | 2.69 | **2.19** |

⚠ An audit showed that the saved discrete-CGAN checkpoint is **not** the best model recorded in its training log. It behaves like an early-epoch checkpoint, most likely from an interrupted re-run. **The A-vs-B comparison is therefore not conclusive.** The table reports what the published checkpoints produce, not a fair test of discrete against continuous conditioning.

<p align="center"><img src="docs/figures/08_conditioning_response.png" width="480" alt="Generated window std as a function of the conditioning sigma"></p>

**What the outputs show:**
- The Wasserstein variants match the real marginal distribution far better than the vanilla GAN, which collapses towards a narrow, light-tailed distribution (std 0.59, kurtosis 1.9).
- WGAN-GP-stab has the best composite score and the most faithful QQ plot. **No model reaches the real excess kurtosis**: the best is ≈ 9.8 against 17.3.
- Unconditional window generators do not reproduce long-lived volatility regimes. High-volatility runs average 51 days (maximum 335) in the real data, against 22–32 days (maximum 90–162) for the models.
- Continuous log-σ conditioning gives a nearly linear volatility response up to σ ≈ 1.5, under-shooting above that (≈ 3.9 at σ = 4.5). The saved discrete model's response stays almost flat (≈ 0.6–0.9), but see the checkpoint caveat above.

For the full figures, interpretation and caveats, see [`docs/experiments_and_results.md`](docs/experiments_and_results.md).

## Limitations

- **Tails are under-fit.** Even the best model reaches only about 57% of the real excess kurtosis.
- **Selection is in-sample.** Checkpoints are chosen with the same data and statistics used for the final comparison, and there is no held-out period.
- **There is no temporal dependence between windows.** Each 32-day window is generated independently, so the models cannot generate regimes longer than one window unless an external volatility path is supplied, as model B does.
- **Model B is conditioned on realized volatility.** Its close match to the historical volatility path is mostly a consequence of design, not a forecast.
- **The data version does not match the checkpoints.** The training-time selection scores are reproduced exactly only with a reference kurtosis of 10.5386 and skew of −0.1156, while the current dataset gives 17.29 and −0.11 (details in [`docs/experiments_and_results.md`](docs/experiments_and_results.md#3-reproducibility-note-data-version)). The checkpoints were trained on a different version of the data file, which could not be identified. The notebook now prints a provenance warning about this.
- **The discrete-CGAN checkpoint does not match its log** (see above). Model A's numbers describe that checkpoint only, and no conclusion about discrete vs continuous conditioning should be drawn from them.
- **The CGANs were warm-started from the final WGAN-GP-stab critic,** not the critic paired with the selected generator (best epoch 1200, final epoch 2000). The code now saves the paired critic, but the reported CGAN results come from checkpoints that predate that fix.
- The notebook has no economic back-test (VaR, option pricing, portfolio stress tests).

## Repository contents

```
financial-returns-gans/
├── returnsGANs_clean.ipynb          # The research notebook (revision 1: bug fixes, re-executed)
├── README.md
├── requirements.txt                 # Packages imported by the notebook
├── .gitignore                       # Excludes data, checkpoints, .npy outputs, local archives
└── docs/
    ├── CHANGELOG.md                 # Revision 1: every correction, audit findings, known limitations
    ├── research_overview.md         # Motivation, questions, data, method, findings
    ├── mathematical_foundations.md  # GAN / WGAN / WGAN-GP / FiLM-CGAN maths
    ├── notebook_walkthrough.md      # Cell-by-cell explanation in execution order
    ├── experiments_and_results.md   # Every experiment and number, observed vs interpreted
    ├── interview_preparation.md     # Q&A study guide
    └── figures/                     # Figures extracted from the notebook outputs
```

### Not included in this repository

- `hist_fixing.xlsx`: the SPX price history used as input. It is not redistributed (see *Data* below).
- `*.pth`: trained model checkpoints (`G_van`, `G_clip`, `G_gp_vanilla`, `G_gp_stab`, `C_gp_stab`, `G_cgan`, `G_cgan_sigma`).
- `*.npy`: evaluation logs (`*_log.npy`) and generated samples (`*_fakes.npy`).

## Reproducing

```bash
pip install -r requirements.txt
jupyter notebook returnsGANs_clean.ipynb
```

- **Data.** Place an Excel file `hist_fixing.xlsx` next to the notebook. It needs a sheet `SPX` with columns `Date` and `SPX index` holding daily closing levels. The current file covers 1927-12-30 to 2026-10-20 (SHA-256 `824d61a2…dd11ee`). The saved checkpoints were trained on a different, unidentified version, so retraining on this file will not reproduce them exactly.
- **Checkpoints.** Each training cell loads `<model>.pth` if it exists and otherwise **trains from scratch** (2000 epochs per unconditional model). Without the checkpoints, a full run is computationally expensive. The notebook was last executed on CPU.
- **Environment.** The original run used Python 3.13.9 in an Anaconda environment. One f-string in §8 needs Python ≥ 3.12.

## Contributors

This research was conducted collaboratively by:

- **Aymane Achour**: Quantitative Research, project supervision and collaborative research.
- **Sacha Guillou Keredan**: Quantitative Research Intern, collaborative research and implementation.

## Disclaimer

This is an independent research project shared for educational purposes. It is not an official publication of, nor endorsed by, any employer or financial institution. Nothing here is investment advice.
