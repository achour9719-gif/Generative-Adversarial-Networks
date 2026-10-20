# Mathematical Foundations

This document derives the mathematics behind **every model and statistic actually used in the notebook**. Each section ends with a short *"In the code"* box that maps the formulas to the implementation in `returnsGANs_clean.ipynb`.

Notation:

| Symbol | Meaning |
|---|---|
| $x \in \mathbb{R}^{32}$ | A real window of 32 consecutive standardized returns |
| $\mathbb{P}_r$ | Distribution of real windows |
| $z \sim \mathcal{N}(0, I_{128})$ | Latent noise (`NOISE = 128`) |
| $G_\theta(z)$ | Generator, $\mathbb{P}_\theta$ = distribution of $G_\theta(z)$ |
| $D_\phi(x)$ / $C_\phi(x)$ | Discriminator (vanilla GAN) / critic (WGAN), both the same MLP `Critic` |
| $c$ | Conditioning variable (class label or continuous log-volatility) |

---

## 1. The vanilla GAN

### 1.1 Minimax objective

Goodfellow et al. (2014) define a two-player game:

$$
\min_G \max_D \; V(D,G) = \mathbb{E}_{x\sim\mathbb{P}_r}[\log D(x)] + \mathbb{E}_{z}[\log(1 - D(G(z)))],
$$

where $D(x) \in (0,1)$ is the probability that $x$ is real.

**Optimal discriminator.** For fixed $G$, maximising pointwise $p_r(x)\log D + p_g(x)\log(1-D)$ gives

$$
D^*(x) = \frac{p_r(x)}{p_r(x) + p_g(x)}.
$$

Substituting back:

$$
V(D^*, G) = -\log 4 + 2\,\mathrm{JS}(\mathbb{P}_r \,\|\, \mathbb{P}_g),
$$

so with an optimal discriminator the generator minimises the **Jensen–Shannon divergence**.

### 1.2 Why vanilla GANs struggle

- **Vanishing gradients.** If the supports of $\mathbb{P}_r$ and $\mathbb{P}_g$ are (nearly) disjoint, which is typical for distributions on low-dimensional manifolds in $\mathbb{R}^{32}$, then $\mathrm{JS} = \log 2$ is constant. A near-perfect discriminator then gives the generator almost no gradient.
- **Non-saturating fix.** Instead of minimising $\log(1 - D(G(z)))$, the generator *maximises* $\log D(G(z))$. This has the same fixed point, but gradients are stronger when $D(G(z)) \approx 0$.
- **Mode collapse.** The generator can concentrate on a few "safe" regions. For return data this shows up as **too-narrow, light-tailed outputs**, which is exactly what the notebook observes for GAN-Van (std 0.59, kurtosis 1.88).

> **In the code (`train_gan_van`).** The discriminator outputs **logits** and uses `nn.BCEWithLogitsLoss`, which applies the sigmoid internally and is numerically stable.
> - Discriminator loss: `BCE(D(real), 1) + BCE(D(fake), 0)`, i.e. $-\log\sigma(D(x)) - \log(1-\sigma(D(G(z))))$.
> - Generator loss: `BCE(D(G(z)), 1)`, i.e. $-\log\sigma(D(G(z)))$, the **non-saturating** form.
> - Adam, lr = 1e-4, β = (0.5, 0.999), one D step per G step.
> - Monitored: $\overline{\sigma(D(x))}$ and $\overline{\sigma(D(G(z)))}$, plotted against 0.5 (the equilibrium value).

---

## 2. Wasserstein GAN (WGAN)

### 2.1 The Wasserstein-1 (Earth Mover's) distance

$$
W_1(\mathbb{P}_r, \mathbb{P}_g) = \inf_{\gamma \in \Pi(\mathbb{P}_r, \mathbb{P}_g)} \mathbb{E}_{(x,y)\sim\gamma}\big[\|x - y\|\big],
$$

where $\Pi$ is the set of couplings (joint distributions with the given marginals). Intuitively, $W_1$ is the minimum "mass × distance" needed to transport one distribution onto the other.

**Why it is better than JS.** $W_1$ is continuous in the generator parameters and is almost everywhere differentiable under mild conditions, even when the supports are disjoint. If $\mathbb{P}_g$ is a point mass at $\theta$ and $\mathbb{P}_r$ at 0, then $W_1 = |\theta|$, while $\mathrm{JS}$ jumps from $\log 2$ to 0. A distance that shrinks smoothly as the distributions approach each other gives a useful training signal.

**One-dimensional intuition (links to the KS test).** For univariate distributions with CDFs $F$ and $G$:

$$
W_1 = \int_{-\infty}^{\infty} |F(t) - G(t)|\,dt, \qquad \mathrm{KS} = \sup_t |F(t) - G(t)|.
$$

Both compare CDFs. $W_1$ integrates the gap, so it is sensitive to how far tail mass is displaced. KS takes the maximum gap, which is dominated by the centre of the distribution where the CDF changes fastest.

### 2.2 Kantorovich–Rubinstein duality

The primal problem is intractable, but

$$
W_1(\mathbb{P}_r, \mathbb{P}_g) = \sup_{\|f\|_L \le 1} \; \mathbb{E}_{x\sim\mathbb{P}_r}[f(x)] - \mathbb{E}_{x\sim\mathbb{P}_g}[f(x)],
$$

where the supremum is over **1-Lipschitz** functions. The critic $C_\phi$ is a neural network that approximates the optimal $f$. The WGAN game is therefore

$$
\min_G \max_{C \in \text{1-Lip}} \; \mathbb{E}_{x\sim\mathbb{P}_r}[C(x)] - \mathbb{E}_{z}[C(G(z))].
$$

The critic outputs an unbounded **score**, not a probability, so there is no sigmoid.

### 2.3 Enforcing the Lipschitz constraint by weight clipping

Arjovsky et al. (2017) clip every critic weight to $[-c, c]$ after each update. Since the network is a composition of linear maps and 1-Lipschitz activations (LeakyReLU slope ≤ 1), bounded weights imply that $C$ is $K$-Lipschitz for some $K$ depending on $c$ and the architecture. The estimate is then $K \cdot W_1$, which is fine for optimisation because only the gradient direction matters.

Weaknesses of clipping:

- If $c$ is too small, gradients vanish. If $c$ is too large, the constraint is slow to take effect.
- It biases the critic towards overly simple functions, with weights saturating at $\pm c$.
- Momentum-based optimisers interact badly with it, which is why the WGAN paper recommends **RMSprop**.

> **In the code (`train_wgan_clip`).**
> - Critic loss `lC = C(fake).mean() - C(real).mean()`. Minimising it **maximises** $\mathbb{E}[C(x)] - \mathbb{E}[C(G(z))]$.
> - After each critic step: `p.data.clamp_(-0.01, 0.01)`.
> - `n_critic = 5` critic steps per generator step. The **same real batch** is reused for the 5 critic steps with fresh noise each time. The original paper draws a new real batch per critic step.
> - Generator loss `lG = -C(G(z)).mean()`.
> - Wasserstein estimate logged as `W_est = -lC`.
> - RMSprop, lr = 5e-5 (the values recommended in the WGAN paper).

---

## 3. WGAN with Gradient Penalty (WGAN-GP)

### 3.1 The penalty

Gulrajani et al. (2017) note that a differentiable function is 1-Lipschitz if and only if $\|\nabla f\| \le 1$ everywhere. They also show that the **optimal critic has gradient norm exactly 1** along straight lines between coupled points of $\mathbb{P}_r$ and $\mathbb{P}_g$. They therefore penalise deviations from unit norm on random interpolates:

$$
\hat{x} = \alpha x + (1-\alpha)\tilde{x}, \quad x\sim\mathbb{P}_r,\; \tilde{x}\sim\mathbb{P}_g,\; \alpha\sim U[0,1],
$$

$$
L_C = \underbrace{\mathbb{E}[C(\tilde x)] - \mathbb{E}[C(x)]}_{\text{negative Wasserstein estimate}} + \lambda\, \mathbb{E}_{\hat x}\Big[\big(\|\nabla_{\hat x} C(\hat x)\|_2 - 1\big)^2\Big].
$$

Practical rules from the paper, all followed in the notebook:

- $\lambda = 10$.
- **No batch normalization in the critic.** The penalty is per sample, and batch norm couples samples.
- Adam with $\beta_1 = 0$, $\beta_2 = 0.9$.
- `n_critic = 5`.

The penalty is **two-sided**: it also pushes norms *up* towards 1, not only down.

### 3.2 Computing the gradient norm

The gradient $\nabla_{\hat x} C(\hat x)$ is obtained with `torch.autograd.grad(..., create_graph=True)`. Keeping the graph allows back-propagation **through** the gradient norm into the critic parameters, which is a second-order derivative.

> **In the code (`gradient_penalty`, `train_wgan_gp_vanilla`).**
> - `alpha = torch.rand(bs, 1).expand_as(real)` gives one $\alpha$ per window, shared across its 32 dimensions.
> - `((grads.view(bs,-1).norm(2, dim=1) - 1)**2).mean()`
> - `lC = C(fake).mean() - C(real).mean() + lam * gp`, with `lam = 10`.
> - `lG = -C(fake).mean()`.
> - Logged `W_est = C(real).mean() - C(fake).mean()`, computed **after** the generator update.

---

## 4. WGAN-GP-stab: moment-matching regularisation

The "stabilized" variant keeps the WGAN-GP critic objective but switches to a **phase 2** when the EMA generator's kurtosis (evaluated every 50 epochs) first exceeds `kurt_trigger = 9.0`:

1. **Learning-rate drop.** Both generator and critic learning rates are divided by `lr_drop = 4` (1e-4 → 2.5e-5).
2. **Moment penalties added to the generator loss.** These are computed on the whole generated batch, flattened, so $256 \times 32$ values:

$$
\tilde f = \frac{f - \bar f}{s_f + 10^{-8}}, \qquad \widehat{\text{skew}} = \overline{\tilde f^3}, \qquad \widehat{\text{kurt}} = \overline{\tilde f^4} - 3,
$$

$$
L_G = -\mathbb{E}[C(G(z))] + w_s\big(\widehat{\text{skew}} - \text{skew}_{real}\big)^2 + w_k \Big[\max\big(0,\, |\widehat{\text{kurt}} - 10.5| - 1\big)\Big]^2,
$$

with $w_s = 0.5$ and $w_k = 0.02$.

- The kurtosis term is a **dead-zone (ε-insensitive) squared penalty**. It is zero when the batch kurtosis is in $[9.5, 11.5]$ and quadratic outside.
- The kurtosis target is **10.5**. It was a literal in the original code and is the `kurt_target` argument since revision 1, with the same default. It is *not* tied to `KURT_REAL`, which is 17.29 on the current data. The training logs imply that the reference kurtosis at training time was ≈ 10.54 (see `experiments_and_results.md`), so 10.5 was very likely set to match the data used at that time. **This is an inference.**
- Batch-level higher moments are noisy estimates. Kurtosis in particular is driven by a few extreme values, which is one reason for the small weight $w_k$ and the dead zone.
- $s_f$ is `torch.std`, the unbiased ($N-1$) estimator. This differs negligibly from SciPy's biased estimators at $N = 8192$.

**Why this works as an ablation.** WGAN-GP and WGAN-GP-stab use the same seed and identical code until phase 2. Their evaluation logs are **bit-identical up to epoch 650**, which is when the trigger fired (kurtosis 9.11 > 9). After that, any difference is caused by the LR drop and the moment penalties.

---

## 5. Exponential Moving Average (EMA) of generator weights

After each generator step:

$$
\theta_{\text{EMA}} \leftarrow \beta\,\theta_{\text{EMA}} + (1-\beta)\,\theta, \qquad \beta = 0.995.
$$

- The effective averaging horizon is $\approx 1/(1-\beta) = 200$ generator steps, about 2 epochs at 96 steps per epoch.
- GAN training often oscillates around an equilibrium rather than converging. Averaging the iterates (Polyak averaging) damps these oscillations and usually gives better samples.
- In the notebook **the EMA generator, not the raw one, is evaluated and checkpointed** for all unconditional models and for the discrete CGAN. The continuous log-σ CGAN (`train_cganv2`) does **not** use EMA.

---

## 6. Evaluation statistics

### 6.1 Moments

SciPy defaults (`bias=True`, `fisher=True`) are used:

$$
\text{skew} = \frac{m_3}{m_2^{3/2}}, \qquad \text{kurt}_{\text{excess}} = \frac{m_4}{m_2^2} - 3, \qquad m_k = \frac{1}{n}\sum (x_i - \bar x)^k.
$$

A Gaussian has skew 0 and excess kurtosis 0. A Student-t with $\nu$ degrees of freedom has excess kurtosis $6/(\nu-4)$ for $\nu > 4$. An excess kurtosis of 17 would correspond roughly to $\nu \approx 4.35$. This last figure is an illustrative comparison and is not computed in the notebook.

**Caveat.** Sample kurtosis is extremely sensitive to the largest observations. The real series contains moves of about −17σ (visible in the histogram's range), and removing a handful of crisis days would change the kurtosis a lot.

### 6.2 Two-sample Kolmogorov–Smirnov statistic

$$
D_{n,m} = \sup_t \big|\hat F_{real}(t) - \hat F_{fake}(t)\big|.
$$

- It ranges over $[0, 1]$, and lower is better.
- With 793,152 values per sample, even tiny differences are "significant", so p-values are near 0 and not informative. Overlapping windows also make the values **non-i.i.d.**, which violates the test's assumptions. The notebook therefore uses the statistic as a **distance**, not as a hypothesis test.
- KS is most sensitive in the centre of the distribution and weak in the tails. That is why the composite score adds a kurtosis term.

### 6.3 Composite model-selection score

$$
\text{score} = \frac{\mathrm{KS}}{0.02} + \frac{|\text{kurt}_{fake} - \text{kurt}_{real}|}{2} + \frac{|\text{skew}_{fake} - \text{skew}_{real}|}{0.2}.
$$

Each term is a deviation divided by a "tolerance". A KS of 0.02, a kurtosis error of 2, or a skew error of 0.2 each contribute 1 point. **The rationale for these tolerances is not documented.** The conditional evaluation in §11 (`eval_buckets`) drops the skew term: `KS/0.02 + |Δkurt|/2`.

### 6.4 Rolling volatility and exceedance runs (§7)

For a series $(r_t)$, the rolling volatility is $\hat\sigma_t = \operatorname{std}(r_{t-31}, \dots, r_t)$. With threshold $q_{0.70}$ equal to the 70th percentile of that series' own $\hat\sigma_t$, a **run** is a maximal block of consecutive $t$ with $\hat\sigma_t > q_{0.70}$. The notebook reports the mean and maximum run length. Long runs indicate **volatility persistence** (clustering).

### 6.5 Markov transition matrix (§8)

For a label sequence $(\ell_k)$ on **non-overlapping** windows, the maximum-likelihood estimate of a first-order Markov chain is

$$
\hat P_{ij} = \frac{N_{ij}}{\sum_{j'} N_{ij'}},
$$

where $N_{ij}$ counts transitions $i \to j$. Rows must sum to 1. A large diagonal means regimes persist.

> **In the code (`markov_matrix`).** The original `T = T / counts`, with `counts = T.sum(axis=1)` of shape `(K,)`, let NumPy broadcasting divide **column** $j$ by `counts[j]` instead of row $i$ by `counts[i]`. Diagonals were correct, but off-diagonal entries were rescaled by `counts[j]/counts[i]`, and rows of Candidate B did not sum to 1. **Fixed in revision 1** as `T / counts[:, None]`, the general idiom for row-normalising a matrix with a 1-D vector of row sums.

---

## 7. Conditional GANs

### 7.1 Conditional objective

A conditional GAN learns $\mathbb{P}(x \mid c)$. Both networks receive the condition:

$$
\min_G \max_{C\in\text{1-Lip}} \; \mathbb{E}_{(x,c)\sim\mathbb{P}_r}[C(x, c)] - \mathbb{E}_{c\sim\mathbb{P}_c,\, z}[C(G(z,c), c)] - \lambda\,\mathrm{GP},
$$

with the gradient penalty taken w.r.t. $x$ only, at the **same** $c$: $\nabla_{\hat x} C(\hat x, c)$. During training, $c$ is the label of the real window in the batch, so the conditioning distribution $\mathbb{P}_c$ is the empirical one.

### 7.2 FiLM: Feature-wise Linear Modulation

FiLM (Perez et al., 2018) conditions a network by an affine transformation of its hidden activations:

$$
\mathrm{FiLM}(h \mid c) = \gamma(c) \odot h + \beta(c).
$$

In the notebook it is applied **after each hidden linear layer and before the activation**, in both G and C:

$$
h_{l+1} = \mathrm{act}\big(\gamma_l(c) \odot (W_l h_l + b_l) + \beta_l(c)\big).
$$

| Variant | $\gamma(c)$, $\beta(c)$ | Initialisation |
|---|---|---|
| Discrete (`FiLM`) | `nn.Embedding(K, 256)` lookup per class | $\gamma = 1$, $\beta = 0$ |
| Continuous (`FiLMC`) | `nn.Linear(1, 256)` of scalar $c$: $\gamma(c) = w_\gamma c + b_\gamma$ | $w_\gamma = 0, b_\gamma = 1$; $w_\beta = 0, b_\beta = 0$ |

**Identity initialisation and warm start.** With $\gamma \equiv 1$ and $\beta \equiv 0$, each FiLM layer is the identity. Loading the WGAN-GP-stab weights into the linear layers (`load_backbone`) therefore makes the CGAN **exactly equal to the unconditional model at step 0**, and training only has to learn how to *deviate* by regime. This is a form of transfer learning or fine-tuning.

### 7.3 Continuous conditioning and the calibration penalty

**Context variable.** For window $w$, $\sigma_w = \operatorname{std}(x_w)$, computed with `torch.std` (unbiased). The context is

$$
c_w = \frac{\log \sigma_w - \mu_{\log\sigma}}{s_{\log\sigma}}.
$$

The log makes the right-skewed $\sigma$ distribution roughly symmetric (figure `07_sigma_distribution.png`), and standardisation keeps $c$ in a range of order 1 for the network.

**Calibration penalty.** The adversarial loss alone only enforces realism *on average over the empirical* $c$ distribution, where high-σ windows are rare. To make σ a faithful **control knob**, the generator receives an extra loss on a separate batch of contexts drawn **uniformly in log-σ** over the observed range $[\log\sigma_{min}, \log\sigma_{max}]$:

$$
\log s \sim U[\log\sigma_{min}, \log\sigma_{max}], \qquad
L_{cal} = \mathbb{E}\Big[\Big(\frac{\operatorname{std}(G(z, c(s)))}{s} - 1\Big)^2\Big],
$$

$$
L_G = -\mathbb{E}[C(G(z,c), c)] + \lambda_{cal} L_{cal}, \qquad \lambda_{cal} = 10.
$$

- The penalty is a **relative** error, so a 10% error costs the same at σ = 0.2 as at σ = 4.
- Sampling uniformly in log-σ over-represents rare high-volatility contexts compared with their empirical frequency. This counteracts data imbalance at the tails of σ.

### 7.4 Discrete vs continuous: what differs mathematically

- A discrete label carries only $\log_2 3 \approx 1.6$ bits about the volatility level. All windows in the high-vol tercile, with σ from 0.82 to 4.63, share one embedding, so the model learns one mixture distribution for the whole class.
- A continuous context carries the exact level. Given σ, the remaining randomness is the *shape* of the window, which is closer to a scale-family model $x = \sigma \cdot \varepsilon$.

---

## 8. Further reading

- Goodfellow et al. (2014), *Generative Adversarial Nets*.
- Arjovsky, Chintala, Bottou (2017), *Wasserstein GAN*.
- Gulrajani et al. (2017), *Improved Training of Wasserstein GANs*.
- Mirza & Osindero (2014), *Conditional Generative Adversarial Nets*.
- Perez et al. (2018), *FiLM: Visual Reasoning with a General Conditioning Layer*.
- Cont (2001), *Empirical properties of asset returns: stylized facts and statistical issues*.
- Wiese et al. (2020), *Quant GANs: Deep Generation of Financial Time Series*.
- Yoon, Jarrett, van der Schaar (2019), *Time-series Generative Adversarial Networks*.

These references are background on the methods. **The notebook itself does not cite any references.**
