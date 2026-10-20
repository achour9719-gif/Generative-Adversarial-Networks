# Interview Preparation Guide

A study guide for discussing this project in quantitative research interviews. The answers rely on what the notebook shows. Where an answer goes beyond the notebook, for example "what would you do next", it is labelled as a **proposal**.

**Suggested order of study:** §1 (pitch), then §2–§4 (theory), §5–§6 (finance and evaluation), §8 (project deep-dive) and §9 (critique). Memorise §11 (key numbers).

---

## 1. The pitch

### 30-second version

> "We trained GANs to generate realistic 32-day windows of S&P 500 daily returns, using almost 100 years of data. We compared a vanilla GAN, WGAN with weight clipping and WGAN-GP, plus a stabilized WGAN-GP that adds moment-matching penalties once tails start to form. The stabilized WGAN-GP matched the distribution best, with KS ≈ 0.019 and excess kurtosis ≈ 9.8, but no model reached the real kurtosis of ≈ 17, and independently generated windows can't reproduce long volatility regimes. So we built conditional GANs with FiLM layers, warm-started from the best model. Conditioning on continuous log-volatility with a calibration penalty gave a near-linear volatility dial up to about 1.5σ. An audit later showed our discrete-label checkpoint was under-trained, so that head-to-head comparison is still open."

### 2-minute version: structure

1. **Problem.** Why synthetic returns are useful: risk, stress tests, back-test robustness. Which stylized facts matter: fat tails, skew, volatility clustering.
2. **Data and setup.** SPX 1927–2026, z-scored simple returns, overlapping 32-day windows, MLP generator and critic.
3. **Objective comparison.** Vanilla GAN → WGAN-Clip → WGAN-GP → WGAN-GP-stab. Selection by a composite score of KS + kurtosis error + skew error, on an EMA generator.
4. **Result.** Wasserstein variants ≫ vanilla. The stabilized version is best. Tails are still under-fit by about 43%.
5. **Temporal gap.** Real high-vol runs average 51 days; generated runs 22–32.
6. **Conditional extension.** Label study (volatility terciles are persistent, direction isn't), then discrete FiLM-CGAN vs continuous log-σ CGAN with calibration (score 4.32 vs 2.19; not conclusive, because the discrete checkpoint turned out to be under-trained).
7. **Honest limitations.** In-sample selection, conditioning on realized volatility, a data-version mismatch and a checkpoint/log mismatch found in our own audit (the code cause is fixed; the published checkpoints predate the fix), no downstream back-test.

---

## 2. GAN fundamentals

**Q: What is a GAN?**
Two networks play a game. A generator $G$ maps noise $z$ to samples. A discriminator $D$ tries to tell real samples from generated ones. $G$ is trained to fool $D$. At the equilibrium of the ideal game, $p_G = p_{data}$ and $D \equiv 1/2$.

**Q: Write the original objective and explain what it minimises.**
$\min_G\max_D \mathbb{E}[\log D(x)] + \mathbb{E}[\log(1-D(G(z)))]$. The optimal $D^* = p_r/(p_r+p_g)$. Substituting it gives $2\,\mathrm{JS}(p_r\|p_g) - \log 4$, so $G$ minimises the Jensen–Shannon divergence.

**Q: What is the non-saturating loss and why use it?**
The generator maximises $\log D(G(z))$ instead of minimising $\log(1-D(G(z)))$. Early in training $D(G(z)) \approx 0$, and the original loss has a near-zero gradient there. The non-saturating version has a strong gradient there and the same fixed point. The notebook implements it as `BCE(D(G(z)), 1)`.

**Q: Why BCEWithLogitsLoss rather than Sigmoid + BCELoss?**
It is numerically stable. It uses the log-sum-exp trick and avoids $\log(0)$ when the sigmoid saturates.

**Q: What is mode collapse? Did you see it?**
Mode collapse is when the generator covers only part of the data distribution. In the vanilla GAN we saw a symptom of it: std 0.59 instead of 1.0 and kurtosis 1.9 instead of 17. The generator concentrates on the high-density centre and ignores the tails, which are exactly the "modes" that matter for risk.

**Q: Why do GANs have vanishing-gradient problems?**
Real and generated distributions often lie on low-dimensional manifolds that barely overlap. JS is then constant at $\log 2$, so a well-trained discriminator gives the generator almost no gradient.

**Q: GAN vs VAE vs normalizing flows vs diffusion for this problem?**
- **VAE:** explicit likelihood lower bound and stable training. With a Gaussian decoder its samples tend to be blurry or over-smoothed, which means thin tails.
- **Flows:** exact likelihood, can capture heavy tails with suitable base distributions, but architectural constraints apply.
- **Diffusion:** state of the art for sample quality, slower sampling.
- **GAN:** sharp samples and fast sampling, but unstable training and no likelihood.

The notebook uses only GANs. The others would be natural baselines (**proposal**).

---

## 3. Wasserstein GANs

**Q: Define the Wasserstein-1 distance.**
$W_1 = \inf_{\gamma\in\Pi(P,Q)}\mathbb{E}_{(x,y)\sim\gamma}\|x-y\|$: the minimum expected transport cost. In 1D, $W_1 = \int|F-G|$.

**Q: Why is it a better training signal than JS?**
It is continuous in the parameters and gives meaningful gradients even with disjoint supports. For two point masses at 0 and θ, $W_1 = |\theta|$, while JS jumps between log 2 and 0.

**Q: State Kantorovich–Rubinstein duality and how WGAN uses it.**
$W_1 = \sup_{\|f\|_L\le1}\mathbb{E}_P f - \mathbb{E}_Q f$. The critic network approximates $f$, and the generator minimises the resulting estimate. The critic outputs an unbounded score with no sigmoid.

**Q: How do you enforce the Lipschitz constraint?**
1. **Weight clipping** to $[-c, c]$: crude, and it can under-use capacity or cause vanishing or exploding gradients.
2. **Gradient penalty**, $\lambda\,\mathbb{E}[(\|\nabla_{\hat x}C\|-1)^2]$ on interpolates.
3. **Spectral normalization**, which is not used here.

The notebook uses 1 for WGAN-Clip and 2 for WGAN-GP.

**Q: Why interpolate between real and fake for the gradient penalty?**
The optimal critic has unit gradient norm almost everywhere along straight lines between pairs coupled by the optimal transport plan. Enforcing the constraint everywhere is intractable, so sampling those lines is a practical approximation.

**Q: Why λ = 10, n_critic = 5, Adam(β1 = 0, β2 = 0.9), no batch norm?**
These are the defaults from Gulrajani et al. Momentum (β1 > 0) interacts badly with the non-stationary adversarial objective. Batch norm makes the critic's output for one sample depend on the others in the batch, which invalidates the per-sample gradient penalty. Several critic steps keep the critic near-optimal, so it gives a good estimate of $W_1$.

**Q: Why RMSprop for WGAN-Clip?**
The original WGAN paper reported instability with momentum-based optimizers under clipping and recommended RMSprop with lr = 5e-5, which is what the notebook uses.

**Q: Can the critic loss be used as a convergence diagnostic?**
To some extent. $-L_C$ estimates $W_1$ up to the Lipschitz constant. In WGAN-GP, the penalty term makes the critic loss differ from $-W_1$, which is why the notebook logs `W_est = C(real) − C(fake)` separately. It is a noisy, biased estimate, and it is not comparable across different critics.

---

## 4. Training stability and tricks

**Q: What was the "stabilized" WGAN-GP?**
Once the EMA generator's kurtosis first exceeded 9 at a 50-epoch evaluation (here at epoch 650), two things happen:
1. Both learning rates are divided by 4.
2. Two terms are added to the generator loss: $0.5(\text{skew}-\text{skew}_{real})^2$ and $0.02\,[\max(0,|\text{kurt}-10.5|-1)]^2$, computed on the standardised generated batch.

**Q: Why a dead-zone on kurtosis?**
Sample kurtosis from a batch of 8,192 values is very noisy because it is dominated by a few extremes. A dead zone avoids chasing noise, and penalises only when the batch is clearly outside [9.5, 11.5].

**Q: Why 10.5 and not the real kurtosis?**
The notebook does not say. The training logs imply that the reference kurtosis at training time was ≈ 10.54, so the target probably matched the data version used then. The current data has 17.3.

**Q: How do you know the stabilisation helped?**
WGAN-GP and WGAN-GP-stab share seed and code, and their logs are identical until epoch 650. Afterwards WGAN-GP's kurtosis decays from about 10 to about 7, while WGAN-GP-stab holds about 9.5–10.5. Final-table skew is −0.39 vs −0.14, and the composite score is 6.28 vs 4.80. It is a clean ablation, but it does not separate the effect of the LR drop from the penalty.

**Q: What is EMA of weights and why use it?**
$\theta_{EMA} \leftarrow 0.995\,\theta_{EMA} + 0.005\,\theta$ after every generator step, which averages over about 200 steps. GAN iterates oscillate around equilibria, and averaging reduces that noise and usually improves sample quality. The notebook evaluates and saves the EMA generator.

**Q: How did you choose checkpoints?**
Every 50 epochs: 3 draws of 24,786 windows each, then `score = KS/0.02 + |Δkurt|/2 + |Δskew|/0.2`, keeping the best. Caveat: this is in-sample, with no validation period.

**Q: Why might a model's kurtosis decline late in training (as WGAN-GP's did)?**
**Interpretation:** tail events are rare in a batch (a 5σ day appears in only a few windows), so the critic's gradient signal for tails is weak and noisy compared with the bulk. The generator may trade tail fidelity for bulk fidelity, which KS rewards. Lower learning rates and explicit tail objectives counter this.

**Q: Other stabilisation techniques you could try?**
**Proposals:** spectral normalization, TTUR (different learning rates for G and C, partly done in the discrete CGAN with lr_G = 2e-5 and lr_C = 5e-5), R1 penalty, minibatch discrimination, heavy-tailed latent noise (Student-t z), and Lambert-W or other tail transforms of the data (as in Quant GANs).

---

## 5. Financial time series

**Q: What are the stylized facts of equity returns?**
1. Heavy tails (excess kurtosis > 0).
2. Negative skew or gain/loss asymmetry.
3. Volatility clustering: autocorrelation of |r| and r² decays slowly.
4. Little linear autocorrelation of r.
5. Leverage effect: negative correlation between returns and future volatility.
6. Aggregational Gaussianity: tails thin at longer horizons.

The notebook measures 1, 2 and (indirectly) 3.

**Q: Why simple returns, not log returns?**
The notebook uses `pct_change()`. For daily data the two are nearly identical except in extreme moves. Log returns are additive over time, which is convenient for multi-day aggregation. Simple returns are additive across assets in a portfolio. The notebook does not discuss the choice.

**Q: Is z-scoring with full-sample statistics a problem?**
For learning an unconditional distribution, no. It is just a rescaling. For any forecasting or back-test use, it is look-ahead bias. It also mixes volatility regimes across 100 years, so a "1σ" day in 1932 is very different from one in 1965.

**Q: Why overlapping windows?**
They give the most training samples (24,786 vs 775 non-overlapping). The cost is that samples are highly dependent, and each return appears up to 32 times. That is fine for training, but it invalidates i.i.d.-based tests such as KS p-values.

**Q: Why can't these generators reproduce volatility clustering beyond 32 days?**
Each window is generated independently from fresh noise. Concatenating windows creates independent blocks, so any persistence longer than one window is absent by construction. The rolling-vol run analysis confirms it: mean runs of 51 days (real) vs 22–32 (models).

**Q: How would you fix the temporal limitation?**
**Proposals:**
- Condition on a volatility path generated by GARCH or a regime-switching or Markov model. The tercile transition matrix (diagonal 0.63 / 0.45 / 0.68) is already a simple regime model.
- Use recurrent or temporal-convolution generators (TimeGAN, Quant GANs with TCNs).
- Condition each window on the previous window, autoregressive in blocks.
- Use longer windows.

**Q: What is a regime, and how did you define it?**
A regime is a persistent market state. Candidate A uses terciles of window volatility. Candidate B uses volatility above or below the median crossed with the sign of the window's cumulative return. A is persistent; B's direction component is close to unpredictable from the previous window. A was used.

---

## 6. Statistical evaluation

**Q: How do you evaluate a generative model of returns?**
- **Marginals:** moments, KS or Anderson–Darling, QQ plots, tail quantiles (VaR at 1% and 0.1%), tail-index estimates (Hill).
- **Dependence:** ACF of r, |r| and r²; volatility clustering; leverage.
- **Higher-level:** distribution of drawdowns, of window volatility, of maximum loss.
- **Utility:** does a downstream risk model or strategy calibrated on synthetic data behave like one calibrated on real data?
- **Diversity / memorisation:** nearest-neighbour distances to training windows.

The notebook covers moments, KS, QQ and rolling-vol runs.

**Q: What does the KS statistic measure, and what are its weaknesses here?**
It measures the maximum vertical distance between empirical CDFs. It is most sensitive near the median and weak in the tails. With 793k values, p-values are meaningless (everything is significant), and the data is not i.i.d. The notebook uses KS as a distance.

**Q: Why combine KS with kurtosis and skew in the score?**
To catch tail and asymmetry failures that KS misses. WGAN-Clip has the best KS (0.0150) but kurtosis of only 3.06. On KS alone it would have "won".

**Q: Weaknesses of kurtosis as a metric?**
It is driven by a handful of extreme points, so it has high estimator variance (the logs show standard deviations of up to 0.8 across draws). It does not exist (is infinite) for very heavy-tailed laws with tail index ≤ 4. A tail-index estimate or tail quantiles are more robust (**proposal**).

**Q: What does a QQ plot that is "flatter than the diagonal" in the tails mean?**
Generated extreme quantiles are smaller in magnitude than real ones, i.e. the tails are too thin. GAN-Van's QQ flattens to about ±2.4 where real quantiles are about ±6.4.

**Q: How would you test volatility clustering formally?**
**Proposals:** compare the ACF of |r| and r² at lags 1–100, Ljung–Box tests on r², fitted GARCH(1,1) persistence α + β, or the Hurst exponent of |r|.

**Q: Is selecting the checkpoint on the evaluation metric a problem?**
Yes. It is optimistic selection bias. A proper protocol would split by time, for example train up to 2010, select on 2010–2016 and test on 2016 onward, or report multiple seeds.

---

## 7. Conditional generation and FiLM

**Q: What is a conditional GAN?**
Both G and the critic receive a condition $c$, and the model learns $p(x \mid c)$. In the notebook, $c$ is the volatility regime (discrete) or log-σ (continuous). Each real window is paired with its own label.

**Q: What is FiLM?**
Feature-wise Linear Modulation: $h \mapsto \gamma(c)\odot h + \beta(c)$, applied per hidden unit. It is more expressive than concatenating $c$ to the input, because the condition can rescale and shift every layer's features.

**Q: Why initialise FiLM to identity and load the unconditional weights?**
With γ = 1 and β = 0, the conditional network starts **exactly** as the trained WGAN-GP-stab. That is a strong warm start, so training only learns regime-specific deviations. It needs fewer epochs (400 and 200 vs 2000) and smaller learning rates.

**Q: Why did discrete labels underperform?**
There are two candidate explanations, and the honest answer is that we can't yet separate them:
1. **Structural.** A single label for the top tercile covers σ from 0.82 to 4.63, so the generator learns one average shape. The saved model's generated std per class was about 0.62 / 0.72 / 0.89 against real 0.45 / 0.68 / 1.53, so the mapping is compressed.
2. **Under-training.** The saved discrete checkpoint does not match the best epoch in its training log. It behaves like an early-epoch model, most likely from an interrupted re-run. So the published comparison is not a fair test of the two schemes.

**Q: What is the calibration penalty?**
Sample log σ uniformly over the observed range, generate windows with that context, and penalise $(\text{std}(G)/\sigma - 1)^2$ with weight 10. It makes σ a faithful control knob, including for rare high-σ values that the adversarial loss alone under-weights.

**Q: Why log-σ, standardised?**
σ is strongly right-skewed (median 0.67, max 4.63), while log σ is roughly symmetric. Standardising keeps the input in a well-scaled range for the network.

**Q: The log-σ model tracks historical volatility almost perfectly. Is that impressive?**
Not on its own. It is conditioned on each window's **realized** σ, so tracking the volatility path is close to tautological. It is a check that conditioning works. The real value is as a **decoder** from a volatility scenario to a return path. You still need a model that produces the volatility scenario.

**Q: Where does the log-σ model fail?**
Above σ ≈ 1.5 the generated std falls short (≈ 3.9 at σ = 4.5), and high-bucket kurtosis is still too low (4.17 vs 8.01). Interpretation: few training windows have high σ, with only 339 above σ = 3.

---

## 8. Project deep-dive questions

**Q: Walk me through your architecture.**
MLP generator 128 → 256 → 256 → 256 → 32 with ReLU and a linear output (172,832 parameters). MLP critic 32 → 256 ×3 → 1 with LeakyReLU(0.2) (140,289 parameters). There is no convolution or recurrence: each 32-day window is treated as a 32-dimensional vector.

**Q: Why an MLP and not a TCN or LSTM?**
It is simple, fast and enough for fixed-length windows. The limitation is that it learns no explicit temporal inductive bias. **Proposal:** TCNs with dilations (Quant GANs) for longer horizons.

**Q: Why window length 32?**
The notebook does not justify it. It is about 1.5 trading months, a power of 2, long enough to contain local volatility structure and short enough for an MLP.

**Q: How many gradient steps did you train?**
96 batches per epoch × 2000 epochs = 192,000 generator steps per unconditional model. The WGANs also take 960,000 critic steps (5 per generator step).

**Q: What surprised you?**
Answers grounded in the outputs:
- WGAN-Clip had the best KS yet poor tails.
- WGAN-GP's tails eroded late in training.
- Direction labels have almost no persistence while volatility labels do.

**Q: What would you do differently?**
**Proposals:**
1. A time-based train / validation / test split.
2. Multiple seeds with confidence intervals.
3. Baselines: Gaussian, Student-t, GARCH-t, bootstrap.
4. Tail-specific metrics such as VaR/ES at 1% and 0.1% and the Hill estimator.
5. ACF-based clustering tests.
6. A volatility-path model feeding the log-σ CGAN.
7. Pin the data version and log a data hash.
8. Fix the minor code issues (Markov normalisation, critic checkpoint pairing).

**Q: What bugs or quirks did you find in your own code, and how did you find them?**
Being upfront about these comes across well in an interview. All are fixed in revision 1 (`CHANGELOG.md`):
- **Markov matrix normalised by column instead of row.** It was spotted because Candidate B's rows did not sum to 1. Diagonals were unaffected.
- **Checkpoint/log desynchronisation.** Checkpoints were saved at every improvement but logs only at the end, so an interrupted run left a new checkpoint next to an old log. It was found by an inference-only audit: the discrete CGAN's generated kurtosis per class (2.71 / 2.09 / 3.31) matched epoch 40 of the log, not the best epoch 340 (0.85 / 0.61 / 4.73).
- **Data-version drift.** It was found by fitting the two reference constants of the score formula to 160 logged scores. The fit was exact at kurtosis 10.5386 / skew −0.1156, against 17.29 / −0.11 for the current file.
- **Final critic used with the best generator** for the CGAN warm start.
- **Smaller issues:** a function silently redefined with a new signature, a global variable overwritten with a different type, a tuple bound to a model variable on the training branch, an unseeded evaluation, and a wrong log message.

Lesson: version the data (hash it), write logs atomically with checkpoints, seed every stochastic evaluation, and audit saved artifacts against their logs.

**Q: How long did it take to train, on what hardware?**
Not recorded in the notebook. The final run loaded checkpoints on CPU.

---

## 9. Limitations (be ready to volunteer these)

1. **Tails are under-fit:** best kurtosis is 9.8 vs 17.3.
2. **No temporal dependence across windows.** Long regimes require external conditioning.
3. **In-sample selection and evaluation:** no hold-out, single seed.
4. **Non-stationarity.** One model for 1928–2026 mixes very different market structures.
5. **The log-σ CGAN uses realized volatility as its input**, so it is a decoder, not a scenario generator.
6. **Reproducibility.** The checkpoints were trained on a different data version (reference kurtosis 10.54 vs 17.29 now). The discrete-CGAN checkpoint does not match its log, and the CGANs were warm-started from the final rather than the paired critic. The code causes are fixed, but the published checkpoints predate the fixes, and these limitations are documented rather than resolved.
7. **Univariate:** no cross-asset dependence.
8. **No economic validation** such as a VaR back-test or option pricing.

---

## 10. Applications in quantitative finance

| Application | How this work would be used | What's still missing |
|---|---|---|
| Risk scenario generation (VaR/ES) | Sample many windows, compute P&L distribution | Tail accuracy, temporal dependence, validation against realized exceedances |
| Stress testing | Log-σ CGAN: request σ = 3–4 to generate crisis-like windows | Calibration at high σ (under-shoots), plausibility review |
| Strategy robustness | Back-test on synthetic paths to see P&L dispersion | Realistic autocorrelation and regime persistence |
| Data augmentation for ML | Enlarge training sets, especially rare high-vol regimes | Evidence it improves out-of-sample performance |
| Option pricing / hedging (deep hedging) | Generate paths for training hedging policies | Multi-asset, longer horizons, risk-neutral considerations |
| Privacy / data sharing | Share synthetic data instead of proprietary data | Memorisation checks |

**Q: Would you trust a GAN for regulatory risk numbers?**
Not alone. It could be a challenger model next to historical and parametric approaches, with documented validation: back-testing, tail diagnostics and stability across seeds. Regulators require explainability and stability that GANs only partly offer.

---

## 11. Key numbers to remember

| Quantity | Value |
|---|---|
| Data | SPX 1927-12-30 → 2026-10-20, 24,817 returns |
| Real skew / excess kurtosis | −0.11 / 17.29 |
| Windows | 24,786 × 32 (overlapping) |
| Batch / batches per epoch / epochs | 256 / 96 / 2000 |
| Noise dim / hidden width | 128 / 256 |
| Best unconditional model | WGAN-GP-stab: KS 0.0187, kurtosis 9.83, skew −0.139, score 4.80 |
| Best KS | WGAN-Clip, 0.0150 |
| Vanilla GAN | std 0.59, kurtosis 1.88, score 10.69 |
| Phase-2 trigger | Epoch 650 (kurtosis 9.11 > 9) |
| High-vol run length real vs models | 51.4 (max 335) vs 22–32 (max 90–162) |
| Tercile persistence (diagonal) | 0.63 / 0.45 / 0.68 |
| CGAN score: discrete vs log-σ | 4.32 vs 2.19 (seeded; discrete checkpoint suspect) |
| Historical replay max vol (real 4.63) | A [1.91, 4.11], B [3.72, 5.38] (seed 46) |

---

## 12. Quick self-test

Answers are in the sections above.

1. Derive the optimal discriminator.
2. Show why JS gives no gradient for disjoint supports.
3. Write the WGAN-GP critic loss with every term.
4. Why must the critic not use batch norm under GP?
5. What does `create_graph=True` do in the gradient penalty, and why is it needed?
6. Compute the score for KS = 0.02, kurtosis = 15.29, skew = −0.31, with real kurtosis 17.29 and skew −0.11. (Answer: 1 + 1 + 1 = 3.)
7. Why does KS not detect thin tails well?
8. Why are KS p-values invalid on overlapping windows?
9. Explain FiLM and identity initialisation.
10. Why does conditioning on realized σ make the historical replay unsurprising?
11. Name three ways to add temporal dependence across windows.
12. What does the Markov normalisation bug change, and what does it not change?
