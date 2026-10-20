# Notebook Walkthrough

This document follows `returnsGANs_clean.ipynb` (**revision 1**) **cell by cell in execution order**. Cells are numbered from 0 (49 cells), and execution counts run 1–37 with no gaps, so the saved outputs come from a single top-to-bottom run. That run used the existing checkpoints and retrained nothing. Each entry gives the cell's purpose, the key formulas and hyper-parameters, the saved output, and remarks.

> - **✅ Fixed (Cx)** marks a bug corrected in revision 1. See [`CHANGELOG.md`](CHANGELOG.md) for the cause and the verification.
> - **⚠ Observation** marks a remaining point that was deliberately left unchanged.
> - The pre-revision notebook is archived locally and not published. The changelog uses its cell numbers: original cells 0–2 are now 1–3, and original cells ≥ 3 are now +2.

---

### Cell 0: Revision note (markdown)

Points to the changelog and lists the three known limitations of the saved results: the data-version mismatch, the discrete-CGAN checkpoint/log mismatch and the final-critic warm start.

## Section 1: Setup & Data

### Cell 2: Imports, constants, seeds

```python
WINDOW = 32   # length of each return window (≈ 1.5 trading months)
NOISE  = 128  # latent dimension
BATCH  = 256
HIDDEN = 256  # width of hidden layers
torch.manual_seed(42); np.random.seed(42)
```

- Libraries: `numpy`, `pandas`, `matplotlib`, `torch`, `scipy.stats` (`skew`, `kurtosis`, `ks_2samp`).
- **Output:** `Device : cpu`. The saved run was executed on CPU.

### Cell 3: Load data, compute and standardize returns

- Reads sheet `SPX` of `hist_fixing.xlsx`. Columns are `Date` and `SPX index`.
- `returns = pct_change()`, the simple daily return. The first NaN is dropped.
- Z-score: `returns_norm = (returns − mean) / std` over the full sample. `real_series` is the resulting NumPy array.
- Plots a 200-bin histogram ([figure](figures/01_spx_normalized_returns.png)). The x-axis spans roughly −18 to +15σ, which shows the extreme crash days.
- **Output:** `24817 points | mean=-0.0000 std=1.0000 skew=-0.1105 kurt=17.2858`.
- ✅ **Fixed (C2).** Dates are parsed with `utc=True`. The source strings carry mixed `-05:00`/`-04:00` offsets, and pandas warned this would become an error. The remaining `UserWarning` about `dayfirst` is harmless with ISO dates. `dayfirst=True` was kept because the original data source may have used day-first dates.

### Cell 4: Data provenance check (added in revision 1)

- Asserts that dates are strictly increasing and unique.
- Prints the data file's SHA-256, the return-date range and the **raw** daily return mean and std, which were not reported before.
- Compares the current kurtosis and skew with the reference values the saved checkpoints were selected against (10.5386 / −0.1156, recovered from `*_log.npy`). It prints a warning if they differ.
- **Output:**

```
Data file SHA-256 : 824d61a2cb89fb3bd38b34691ac9af3fc9b00d2d0c9005fd018e59fc44dd11ee
Return dates : 1928-01-03 -> 2026-10-20 | returns : 24817
Raw daily returns : mean=0.000316 std=0.011905
WARNING : current data (kurt=17.2858, skew=-0.1105) differs from the data the saved checkpoints were selected on (kurt=10.5386, skew=-0.1156).
Training-time scores in *_log.npy are not comparable with the scores computed in this notebook.
```

---

## Section 2: Architectures

### Cell 6: `make_windows`, `Generator`, `Critic`

- `make_windows(series, w)` stacks all overlapping windows `series[i:i+w]`, so stride = 1. It returns a float32 tensor of shape `(N−w+1, w)`.
- **Generator:** `Linear(128,256) → ReLU → Linear(256,256) → ReLU → Linear(256,256) → ReLU → Linear(256,32)`. The output is linear (unbounded) and has 172,832 parameters.
- **Critic:** `Linear(32,256) → LeakyReLU(0.2) → … ×3 → Linear(256,1)`. It has 140,289 parameters and no normalisation layers, which is a requirement for WGAN-GP. It doubles as the **logit-output discriminator** for the vanilla GAN.
- Layer names in the `state_dict` are `net.0`, `net.2`, `net.4`, `net.6` (Linear layers). The activations are at the odd indices. These names matter later for `load_backbone`.

---

## Section 3: Common functions

### Cell 8: Evaluation, gradient penalty and plotting helpers

| Function | Purpose |
|---|---|
| `KURT_REAL, SKEW_REAL` | Kurtosis/skew of `real_series` (17.2858 / −0.1105 with the current data) |
| `evaluate_and_save(G_eval, X, real_flat, best_score, path, ep, eval_log, n_draws=3)` | Generates `len(X)` windows 3 times. For each draw it computes KS against `real_flat`, kurtosis and skew. It averages them, computes `score = KS/0.02 + abs(kurt − KURT_REAL)/2 + abs(skew − SKEW_REAL)/0.2`, appends `(ep, KS, kurt_mean, kurt_std, skew, score)` to `eval_log`, and saves `state_dict` to `path` if the score improves. |
| `gradient_penalty(C, real, fake)` | WGAN-GP penalty $\mathbb{E}[(\|\nabla_{\hat x}C(\hat x)\|_2-1)^2]$ on random interpolates (see [maths §3](mathematical_foundations.md#3-wgan-with-gradient-penalty-wgan-gp)) |
| `plot_hist(real, fake, title)` | Overlaid density histograms |
| `evaluate(G, X, title)` | One draw: histogram, then prints mean/std/skew/kurt for REAL and FAKE and the KS statistic with its p-value |
| `plot_training(loss_a, loss_b, metric, labels, metric_label)` | Two panels: losses, and a monitored metric such as `W_est` |

`evaluate_and_save` evaluates in `eval()` mode under `no_grad`, then switches back to `train()`. The model has no dropout or batch norm, so this has no numerical effect but is good practice.

✅ **Fixed (C3).** `evaluate_and_save` also writes `<path>_log.npy` at every evaluation. Previously the log was written only at the end of training while the checkpoint was written at every improvement, so an interrupted run left a new checkpoint next to an old log (see I3 in the changelog).

---

## Section 4: Training loops

All four functions share this skeleton:

```
init G, C (or D), G_ema = deepcopy(G) (frozen)
for ep in range(2000):
    random permutation of windows
    for each of the 96 batches of 256:
        [critic/discriminator update(s)]
        generator update
        EMA update: θ_ema ← 0.995·θ_ema + 0.005·θ
    record epoch-average losses
    every 50 epochs  → evaluate_and_save(G_ema, ...)   (model selection)
    every 500 epochs → evaluate(G_ema) + training plots
save eval_log → <path>_log.npy
reload best checkpoint → generate len(X) windows → <path>_fakes.npy
return G_ema, eval_log
```

### Cell 10: `train_gan_van`, the vanilla GAN

- Loss: `BCEWithLogitsLoss`. D loss = `BCE(D(real),1) + BCE(D(fake),0)`. G loss = `BCE(D(G(z)),1)` (non-saturating).
- Adam, `lr=1e-4`, `betas=(0.5, 0.999)`. One D step per G step.
- Extra monitoring: mean `sigmoid(D(real))` and `sigmoid(D(fake))`, plotted against 0.5.

### Cell 11: `train_wgan_clip`, WGAN with weight clipping

- `n_critic=5` critic steps per G step, **reusing the same real batch** with fresh noise each step.
- Critic loss `C(fake).mean() − C(real).mean()`, then `clamp_(-0.01, 0.01)` on all critic parameters.
- G loss `−C(G(z)).mean()`.
- RMSprop, `lr=5e-5`. `W_est = −lC` is tracked.

### Cell 12: `train_wgan_gp_vanilla`, WGAN-GP

- Critic loss `C(fake).mean() − C(real).mean() + 10·GP`. `n_critic=5`, again reusing the real batch.
- Adam, `lr=1e-4`, `betas=(0.0, 0.9)`.
- `W_est = C(real).mean() − C(fake).mean()`, evaluated after the G step. This costs an extra forward pass per batch.

### Cell 13: `train_wgan_gp_stab`, WGAN-GP with phase-2 stabilisation

Identical to cell 12, plus:

- **Trigger.** At a 50-epoch evaluation, if not yet in phase 2 and the logged EMA kurtosis `eval_log[-1][2] > kurt_trigger (9.0)`, it sets `phase2 = True`, divides both LRs by `lr_drop=4` and prints `--- PHASE 2 ---`.
- **Phase-2 generator loss.** It adds `skew_w·(ŝ − SKEW_REAL)² + kurt_w·relu(|k̂ − kurt_target| − kurt_tol)²`, with `skew_w=0.5`, `kurt_w=0.02`, `kurt_target=10.5` and `kurt_tol=1.0`, computed on the standardised flattened batch.
- It **saves the critic** too. `path.replace("G","C",1)` turns `G_gp_stab.pth` into `C_gp_stab.pth`.

✅ **Fixed (C4).** Originally the critic was saved once, at the **end** of training (epoch 2000), whereas `G_gp_stab.pth` is the best generator (epoch 1200 per the log). Both are used together as the CGAN warm start. The critic is now saved to `C_gp_stab.pth` **whenever the best generator is saved**, and the final critic to `C_gp_stab_final.pth`. **The existing `C_gp_stab.pth` was produced by the old code, so it is the final critic.** The published CGAN results therefore used the final critic as their warm start (see the changelog).

✅ **Fixed (C4b).** The kurtosis target and tolerance were literals (`10.5`, `1.0`). They are now named arguments with the same defaults, so behaviour is unchanged.

⚠ **Observation (M1).** The value 10.5 matches the reference kurtosis of the data the checkpoints were trained on (≈ 10.54), not the current data (17.29). See the [maths §4](mathematical_foundations.md#4-wgan-gp-stab-moment-matching-regularisation) note. It is a research choice and was left unchanged.

---

## Section 5: Training (load-or-train)

### Cell 15: Build training windows

- `X = make_windows(real_series, 32)`.
- **Output:** `Training windows : 24786 | shape : (24786, 32)`.

### Cells 16–19: Load or train each model

Each cell follows this pattern:

```python
if os.path.exists(PATH): load best checkpoint into a fresh Generator, eval()
else: re-seed 42, train_*(X, path=PATH), then load the best checkpoint the same way
```

| Cell | Model | Checkpoint | Output |
|---|---|---|---|
| 16 | Vanilla GAN | `G_van.pth` | `Model loaded from G_van.pth` |
| 17 | WGAN-Clip | `G_clip.pth` | `Model loaded from G_clip.pth` |
| 18 | WGAN-GP | `G_gp_vanilla.pth` | `Model loaded from G_gp_vanilla.pth` |
| 19 | WGAN-GP-stab | `G_gp_stab.pth` | `Model loaded from G_gp_stab.pth` |

✅ **Fixed (C6, cell 18).** The message printed `PATH_CLIP`. The correct model was always loaded; only the text was wrong.

✅ **Fixed (C5).** On the *training* branch, `G_van = train_gan_van(X)` bound a **tuple** `(G_ema, eval_log)`, and it held the **final** EMA model while the load branch holds the **best** checkpoint. The training branch now reloads the best checkpoint, so both branches give the same model. The saved run took the load branch, so recorded outputs were not affected.

**Checkpoint audit.** Each unconditional checkpoint generates kurtosis and skew consistent with its log's best epoch. See the changelog (I3) for details.

**Consequence of loading.** No training curves, losses or intermediate histograms appear in the notebook. They exist in code (every 500 epochs) but were not produced in this run.

---

## Section 6: Statistical comparison

### Cell 21: Regenerate samples from each best checkpoint

- `torch.manual_seed(43)`, a different seed from training.
- For each of `G_van`, `G_clip`, `G_gp_vanilla`, `G_gp_stab`: load, generate `len(X) = 24,786` windows, flatten to 793,152 values, and **overwrite** `<stem>_fakes.npy`.
- **Output:** `G_van : done`, …, `G_gp_stab : done`.
- The revision-1 re-execution regenerated `*_fakes.npy` files that are **byte-identical** to the originals, so the table below is exactly reproducible from the checkpoints.

### Cell 22: Moment / KS / score table and histogram grid

- Loads `fakes` (from cell 21) and `logs` (`*_log.npy` from training).
- `real_flat = X.flatten()`, which uses overlapping windows. That is why the REAL row shows kurt 17.2762 rather than 17.2858.
- `composite_score` repeats the training score formula.
- **Output table:**

```
Model              mean      std     skew     kurt       KS   score
----------------------------------------------------------------
REAL             0.0001   1.0004  -0.1105  17.2762        -       -
GAN-Van          0.0129   0.5913  -0.1576   1.8849   0.0551   10.69
WGAN-Clip        0.0045   0.9217  -0.1318   3.0615   0.0150    7.97
WGAN-GP         -0.0013   0.9607  -0.3869   9.7397   0.0226    6.28
WGAN-GP-stab     0.0029   0.9730  -0.1390   9.8340   0.0187    4.80
```

- **Figure:** a 2×2 grid of real vs generated density histograms, x ∈ [−8, 8] ([figure](figures/02_distributions_real_vs_models.png)).

### Cell 23: QQ plots

- 1,000 quantiles from 0.1% to 99.9% of real against generated. The dashed line is y = x ([figure](figures/03_qq_plots.png)).
- How to read it: points **flatter than the diagonal in the tails** mean the generated tails are too thin.

### Cell 24: Kurtosis trajectories

- Plots column 2 of each log (EMA kurtosis, mean of 3 draws) against epoch, with a dashed line at `KURT_REAL` ([figure](figures/04_kurtosis_trajectories.png)).

---

## Section 7: Temporal structure analysis

### Cell 26: `temporal_analysis(fakes, real_series, window_vol=32, n_gen=5000, quantile=0.70)`

- Takes the **first 5,000 values** of each series:
  - Real: the first 5,000 trading days of history, starting 1928, which includes the 1929–1930s period.
  - Generated: the first 5,000 values of the flattened sample, i.e. ≈156 independently generated 32-day windows **concatenated**.
- Computes the 32-day rolling std, its 70th-percentile threshold (`seuil`, French for threshold), and shades exceedance periods in red.
- Counts runs of consecutive exceedances and prints the mean and maximum run length.

⚠ **Observation.** `stats_rows` also stores the number of exceedance points, but the print statement shows only the mean and maximum run. The printed header has two columns (`mean`, `max`).

### Cell 27: Run it

```
Series                mean        max
------------------------------------------------
Real SPX             51.4        335
GAN-Van              22.3         94
WGAN-Clip            32.4        162
WGAN-GP              28.1        113
WGAN-GP-stab         25.7         90
```

[Figure](figures/05_rolling_vol_temporal.png): rolling volatility panels. The real panel shows long high-vol blocks, especially in the early sample. The model panels show short, isolated bursts.

---

## Section 8: CGAN label design

### Cell 29: Two candidate labelings of each window

- `sigma_w = X.std(dim=1)` is the per-window std (unbiased). `cumret_w = X.sum(dim=1)` is the cumulative standardized return.
- **Candidate A (3 classes):** terciles of `sigma_w`, giving `low_vol`, `mid_vol`, `high_vol` (`np.digitize`).
- **Candidate B (4 classes):** `vol_high = sigma_w > median`, `bull = cumret_w > 0`, `label = bull + 2·vol_high`, giving `low_vol_bear`, `low_vol_bull`, `high_vol_bear`, `high_vol_bull`.

### Cell 30: Per-class statistics

Pools all values of the windows in each class and prints count, share, std, skew and kurtosis (see [results](experiments_and_results.md#5-experiment-3-conditioning-label-design-8)).

### Cell 31: Pairwise KS between classes

Measures how distinguishable the classes are. A larger KS means a more distinct conditional distribution.

### Cell 32: Markov transition matrices and label timeline

- `lab = labels[::32]` gives labels of 775 **non-overlapping** windows, so 774 transitions. Transition counts are taken between consecutive windows.
- Prints the row-stochastic matrices $\hat P_{ij} = N_{ij}/\sum_{j'}N_{ij'}$ and the number of outgoing transitions `n` per class.
- [Figure](figures/06_cgan_label_candidates.png): labels over time for A and B.
- **Output (revision 1):**

```
from \ to              low_vol        mid_vol       high_vol
low_vol         |          0.632|          0.304|          0.064   (n=250)
mid_vol         |          0.301|          0.451|          0.248   (n=266)
high_vol        |          0.050|          0.267|          0.682   (n=258)
------------------------------------------------------
from \ to         low_vol_bear   low_vol_bull  high_vol_bear  high_vol_bull
low_vol_bear    |          0.266|          0.462|          0.168|          0.105   (n=143)
low_vol_bull    |          0.308|          0.446|          0.146|          0.100   (n=240)
high_vol_bear   |          0.063|          0.156|          0.380|          0.400   (n=205)
high_vol_bull   |          0.097|          0.188|          0.366|          0.349   (n=186)
```

✅ **Fixed (C1).** The code was `T = T / counts`, which normalises **columns** because NumPy broadcasts `counts` of shape `(K,)` across rows (see [maths §6.5](mathematical_foundations.md#65-markov-transition-matrix-8)). Rows of Candidate B summed to 0.74–1.26. It is now `T / counts[:, None]`. Diagonals were already correct and are unchanged.

⚠ **Observation.** `f"{'from \\ to':<15}"` uses a backslash inside an f-string expression, which is only valid from **Python 3.12** onward.

---

## Section 9: CGAN, FiLM from WGAN-GP-stab

### Cell 34: Discrete FiLM conditional networks

- `K_CLASSES = 3`, `CTX = labels_A` as a long tensor. **Candidate A is the one used.**
- `FiLM(n_classes, width)`: `gamma`/`beta` are `nn.Embedding(3, 256)`, initialised to 1/0, and `forward = gamma(c)*h + beta(c)`.
- `CGenerator` and `CCritic` are the same layer sizes as `Generator`/`Critic`, with a FiLM after each of the three hidden linear layers, before the activation.
- `load_backbone(state_dict)` copies `net.0/2/4/6` weights and biases into `fc1/fc2/fc3/out`. Together with the identity FiLM init, this makes the CGAN start as the unconditional WGAN-GP-stab.

### Cell 35: `gradient_penalty_cond(C, real, fake, c)`

The same penalty as before, with the critic evaluated at `(interp, c)`.

### Cell 36: `evaluate_cgan(...)`

- For each class `k`, generates as many windows as there are real windows of class `k`, 3 times. It computes KS, kurtosis and skew against **that class's** real values, and a per-class score using the class's own real moments.
- The global score is the mean of the 3 class scores. The log row is `(ep, avg, [KS, kurt, skew, score] × 3)`, i.e. 14 columns. The best checkpoint is saved.

### Cell 37: `train_cgan_film(...)`

- Loads `G_gp_stab.pth` and `C_gp_stab.pth` as backbones.
- Hyper-parameters: `epochs=400`, `lam=10`, `n_critic=5`, `lr_G=2e-5`, `lr_C=5e-5` (critic faster than generator), Adam `(0, 0.9)`, EMA 0.995.
- Batches pair each real window with **its own label** `c = CTX[idx]`. The generator is asked to produce windows for the same label mix.
- Evaluation every 20 epochs, plots every 100.

✅ **Fixed (C3).** `evaluate_cgan` writes the log at every evaluation.

### Cell 38: Load or train

**Output:** `Model loaded from G_cgan.pth`. It also loads `G_cgan_log.npy` into `log_cgan`.

✅ **Fixed (C5).** The training branch previously kept the **final** EMA model in `G_cgan`, which §11 would then have evaluated. It now reloads the best checkpoint, like the load branch.

⚠ **Checkpoint mismatch (I3).** The saved `G_cgan.pth` does **not** correspond to the best epoch (340) of `G_cgan_log.npy`. Its outputs match an early epoch (≈ 40) and its FiLM parameters are close to their initial values. This is most likely an interrupted re-run. The §11 discrete-vs-continuous comparison is therefore not conclusive.

---

## Section 10: CGAN, continuous log-sigma

### Cell 40: Continuous context

- `LOGSIG = log(sigma_w)`. `LS_MEAN`, `LS_STD`, `LOGS_MIN` and `LOGS_MAX` are stored.
- `sig_to_ctx(s) = (log s − LS_MEAN)/LS_STD`. `CTX_C` has shape `(24786, 1)`.
- `LAM_CAL = 10`.
- Defines `bucket_ids = labels_A` and per-bucket real values `real_flat_b` and kurtosis `real_kurt`. These are used for evaluation, so the continuous model is still **scored by volatility tercile**.
- ✅ **Fixed (C7).** The per-bucket dict used to be named `real_flat`, which overwrote the §6 array of the same name.
- **Output:**

```
n windows : 24786
min=0.161 | med=0.666 | q99=3.322 | max=4.634
windows sigma>2 : 1144 | >3 : 339 | >4 : 92

low_vol   | n=8262 | std=0.451 | skew=-0.110 | kurt=0.83 | sigma=[0.16, 0.56]
mid_vol   | n=8262 | std=0.680 | skew=-0.078 | kurt=0.63 | sigma=[0.56, 0.82]
high_vol  | n=8262 | std=1.528 | skew=-0.008 | kurt=8.01 | sigma=[0.82, 4.63]
```

- [Figure](figures/07_sigma_distribution.png): σ is right-skewed, and log σ is roughly bell-shaped.

### Cell 41: `FiLMC`, `CGeneratorC`, `CCriticC`

These have the same structure as cell 34. `gamma` and `beta` are `nn.Linear(1, 256)` maps of the scalar context, with weights initialised to 0 and biases to 1 (γ) and 0 (β), so the layers start as the identity. Each class has its own `load_backbone`.

### Cell 42: `gradient_penalty_c(D, real, fake, c)`

The conditional gradient penalty used by `train_cganv2`. The maths is identical to `gradient_penalty_cond`, with `grad_outputs=ones_like` replacing explicit ones.

✅ **Fixed (C8).** It used to be named `gradient_penalty`, which **redefined** the 3-argument function from cell 8 with a 4-argument signature. Re-running the unconditional training functions (cells 12–13) after this cell would have crashed. It is now renamed and verified numerically identical to `gradient_penalty_cond`.

### Cell 43: `eval_buckets(G_eval, CTX_eval, n_per_bucket=2000)`

- For each tercile, it samples 2,000 window indices from that bucket **with replacement** (`np.random.choice`), uses their contexts, generates, and computes KS and kurtosis against the bucket's real values.
- Score: `KS/0.02 + |kurt − kurt_real|/2`. It has **no skew term** and returns the mean over buckets.

### Cell 44: `train_cganv2(G, D, X, CTX, path, ...)`

The loop differs from the earlier ones:

| Aspect | `train_cganv2` | Earlier loops |
|---|---|---|
| Batch sampling | `torch.randint`, with replacement, new batch **for every critic step** | permutation, same real batch across critic steps |
| Steps per epoch | `N // batch` = 96 | 96 |
| EMA | **none**, evaluates and saves `G` directly | EMA generator |
| Extra loss | calibration penalty (below) | – |
| Defaults | 200 epochs, eval every 20, lr = 1e-4 for both, Adam(0, 0.9), λ_GP = 10, λ_cal = 10 | – |

Calibration penalty, added to the generator loss:

```python
log_s   = LOGS_MIN + U[0,1]·(LOGS_MAX − LOGS_MIN)        # uniform in log-σ
sig_cal = exp(log_s)
c_cal   = (log_s − LS_MEAN) / LS_STD
cal_pen = mean( (std(G(z, c_cal), dim=1) / sig_cal − 1)² )
lossG   = −D(fake, c).mean() + lam_cal · cal_pen
```

At the end it reloads the best checkpoint and prints `>>> best : ep … | avg_score=…`.

✅ **Fixed (C3).** The log is written at every evaluation.

### Cell 45: Load or train

**Output:** `Model loaded from G_cgan_sigma.pth`. On the training branch, it would build `CGeneratorC`/`CCriticC`, warm-start them from `G_gp_stab.pth`/`C_gp_stab.pth`, and call `train_cganv2`.

---

## Section 11: Discrete labels vs log-sigma

The section heading (cell 46) carries a revision-1 caveat: the discrete-CGAN checkpoint appears under-trained, so the comparison is not conclusive.

### Cell 47: Score comparison and conditioning-response curve

- Re-evaluates both models with `eval_buckets`. The discrete model uses `CTX` (labels) and the continuous one uses `CTX_C`.
- ✅ **Fixed (C9).** Seeded with `np.random.seed(45); torch.manual_seed(45)`. Previously unseeded, so every run gave different numbers.
- **Output (revision 1, seeded):**

```
A : discrete               avg_score=4.32
low_vol: KS=0.0717 kurt=2.75 sc=4.54 | mid_vol: KS=0.0134 kurt=2.19 sc=1.45 | high_vol: KS=0.0849 kurt=2.56 sc=6.97
B : log-sigma              avg_score=2.19
low_vol: KS=0.0485 kurt=0.57 sc=2.55 | mid_vol: KS=0.0249 kurt=0.44 sc=1.34 | high_vol: KS=0.0147 kurt=4.09 sc=2.69
```

- The pre-revision unseeded run printed 4.12 and 2.20. The difference is sampling noise, with the same checkpoints.
- ⚠ The discrete model's checkpoint is suspect (I3), so the A row does not represent a fully trained discrete CGAN.

- `gen_std(G, c, n=2000)` is the std of 2,000 generated windows at a fixed context.
- [Figure](figures/08_conditioning_response.png): for A, a horizontal segment per class spanning that class's σ range at the generated std. For B, generated std at 15 σ values from 0.2 to 4.5, compared with the line y = x.

### Cell 48: Replaying the historical volatility path

- `sig_hist = sigma_w[::32]` is the realized σ of each non-overlapping real window (775 windows; 774 transitions in the Markov analysis).
- Contexts: A uses the bucket labels of those windows, and B uses `sig_to_ctx(sig_hist)`.
- For each model, 20 times: generate 775 windows with those contexts, concatenate them into a 24,800-day path, and compute the rolling 32-day std.
- The plot shows the 10–90% band and median across draws against the real rolling vol. The title reports the range of the per-draw **maximum** rolling vol against the real maximum.
- ✅ **Fixed (C9).** Seeded with `torch.manual_seed(46)`.
- **Output (from figure titles, revision 1):** A gives `max range=[1.91, 4.11] (real 4.63)`. B gives `max range=[3.72, 5.38] (real 4.63)`. The pre-revision unseeded run gave [1.79, 3.84] and [3.92, 4.92]. [Figure](figures/09_historical_vol_replay.png).
- The `RuntimeWarning: All-NaN slice` comes from the first 31 positions of the rolling std being NaN in every draw. It is harmless.

---

## Files read and written by the notebook

| File | Written by | Read by |
|---|---|---|
| `hist_fixing.xlsx` | (input) | cell 3 |
| `G_van.pth`, `G_clip.pth`, `G_gp_vanilla.pth`, `G_gp_stab.pth` | training functions (best EMA G) | cells 16–19, 21 |
| `C_gp_stab.pth` | `train_wgan_gp_stab`: critic paired with best G (revision 1). **The existing file is the final critic from the old code.** | CGAN warm starts (cells 37, 45) |
| `C_gp_stab_final.pth` | `train_wgan_gp_stab`, final critic (revision 1; not yet present) | – |
| `*_log.npy` (6 columns: ep, KS, kurt, kurt_sd, skew, score) | training functions, at every evaluation (revision 1) | cells 22, 24 |
| `*_fakes.npy` | training functions; **overwritten** by cell 21 | cell 22 |
| `G_cgan.pth`, `G_cgan_log.npy` (14 cols) | `train_cgan_film` | cells 38, 47 |
| `G_cgan_sigma.pth`, `G_cgan_sigma_log.npy` (11 cols: ep, avg, [KS, kurt, sc]×3) | `train_cganv2` | cell 45 |
