# Changelog

## Revision 1: 2026-10-20 (bug fixes and reproducibility audit)

**Scope.** This revision fixes verified implementation bugs, adds a data-provenance check and audits the saved checkpoints against their training logs. **No architecture, hyper-parameter, loss, selection criterion or experiment was changed. No model was retrained.**

**Backup.** Before any change, the unmodified notebook and every checkpoint and log were archived locally with SHA-256 checksums. The archive is not part of this repository.

**How the outputs were produced.** The corrected notebook was re-executed top to bottom on CPU. It took about 20 s because every cell took its *load* branch and nothing trained. Afterwards:

- every `*.pth` and `*_log.npy` file was byte-identical to the archived originals;
- the regenerated `*_fakes.npy` files (cell "§6 regenerate samples", seed 43) were **byte-identical** to the originals. The §6 comparison table is therefore reproduced exactly from the saved checkpoints.

Cell references below use the **original** cell numbers (0-based). The revised notebook adds two cells, a revision note at the top and a provenance check after the data-loading cell. Original cells 0–2 therefore move to 1–3, and original cells ≥ 3 move by +2.

---

### Corrections

| ID | Issue | Cause (verified) | Fix | Effect on existing results |
|---|---|---|---|---|
| **C1** | Markov transition matrices not row-stochastic (cell 30) | `T / counts` with `counts.shape == (K,)` broadcasts across **columns**, so entry *(i, j)* was divided by `counts[j]` instead of `counts[i]`. Candidate B rows summed to 0.74 / 1.26 / 1.05 / 0.95. | `T / counts[:, None]` | Printed matrices corrected. Diagonals unchanged. Re-executed output matches the reconstruction from the old printed values to within 0.001. No checkpoint depends on it. |
| **C2** | Pandas `FutureWarning`: mixed-offset timestamps "will raise an error" in future pandas (cell 2) | The `Date` column holds strings with `-05:00` / `-04:00` offsets (EST/EDT) | `pd.to_datetime(..., dayfirst=True, utc=True)` | None. Dates are not used numerically, and data statistics are identical. `dayfirst=True` is kept because the original source may have been day-first (see I2). |
| **C3** | Logs could get out of sync with checkpoints. This is the root cause of issue I3. | All training functions saved `*.pth` on **every** score improvement but wrote `*_log.npy` only **at the end** of training. An interrupted run leaves a new checkpoint next to an old log. | `evaluate_and_save`, `evaluate_cgan` and `train_cganv2` now also write the log at every evaluation | Future runs only. Selection logic unchanged. |
| **C4** | WGAN-GP-stab critic checkpoint not paired with its generator (cell 11) | `G_gp_stab.pth` = best EMA generator (epoch 1200 per log), but `C_gp_stab.pth` was the critic at the **end** of training (epoch 2000). Both are used together to warm-start the CGANs. | The critic is now saved to `C_gp_stab.pth` **when the best generator is saved**. The final critic is also saved to `C_gp_stab_final.pth`. | Future runs only. **The existing `C_gp_stab.pth` is the final critic (old behaviour)**, so both existing CGANs were warm-started from it. See "Experiments to rerun". |
| **C4b** | Hard-coded phase-2 kurtosis target | `torch.abs(ku - 10.5) - 1.0` used literals | Exposed as `kurt_target=10.5, kurt_tol=1.0` | None. Defaults are identical. The *value* is a research choice, flagged in M1 and not changed. |
| **C5** | Training branch of the load-or-train cells bound a **tuple** to the model variable (cells 14–17), and returned the final rather than the best model (cells 14–17, 36) | `train_*` return `(G_ema, eval_log)`, assigned to `G_van` etc. The load branch loads the **best** checkpoint, while the training branch kept the **final** EMA model. | The training branch now calls `train_*(X, path=PATH)` and then reloads the best checkpoint, exactly like the load branch. Cell 36 does the same for `G_cgan`. | None for the saved run (load branch). On retraining, §11 would otherwise have evaluated the final rather than the best discrete CGAN. |
| **C6** | Wrong log message (cell 16) | Printed `PATH_CLIP` | Prints `PATH_GP_VANILLA` | Output text only. The correct model was always loaded. |
| **C7** | Global name collision: `real_flat` (cell 38) | Cell 38 rebound `real_flat`, the §6 array, to a per-bucket **dict**. Re-running §6/§7 cells after §10 would fail or silently misbehave. | Dict renamed `real_flat_b` (cells 38, 41) | None. |
| **C8** | `gradient_penalty` silently redefined with a different signature (cell 40) | A 4-argument version replaced the 3-argument one from cell 6, so `train_wgan_gp_*` would crash if re-run after §10 | Renamed `gradient_penalty_c`, used by `train_cganv2` | None. Verified numerically identical to `gradient_penalty_cond`. |
| **C9** | §11 results not reproducible (cells 45–46) | `eval_buckets` uses `np.random.choice`, and the replay uses `torch.randn`, with no seeds | `np.random.seed(45); torch.manual_seed(45)` in cell 45 and `torch.manual_seed(46)` in cell 46 | **The numbers changed because of the new random draws, not because of any model change.** Discrete avg score 4.12 → 4.32, log-σ 2.20 → 2.19. Replay maximum ranges: A [1.79, 3.84] → [1.91, 4.11], B [3.92, 4.92] → [3.72, 5.38]. |
| **P1** | No record of which data the checkpoints correspond to | – | New cell after data loading. It asserts dates are sorted and unique, and prints the data SHA-256, return dates and **raw return mean/std** (previously unreported: 0.000316 / 0.011905). It warns if the data statistics differ from the checkpoints' reference (I2). | Adds output only. The warning fires on the current data. |
| **P2** | Publication clean-up | Two warning outputs (cells 3 and 48) contained local file-system paths | Paths replaced by `<ipython-input>` and `<site-packages>/…` in the saved output text. The revision note (cell 0) now lists the known limitations, and the §11 heading (cell 46) states that the comparison is not conclusive. | Saved output text and markdown only. No code changed and nothing re-executed. |

### Verification performed

All checks are lightweight. They ran in a scratch directory on copies of the inputs.

1. All 37 code cells parse.
2. The corrected Markov matrices are row-stochastic and match the reconstruction from the previously printed values (max abs diff < 0.002).
3. `gradient_penalty_c` equals `gradient_penalty_cond` on random inputs, and the 3-argument `gradient_penalty` is no longer shadowed.
4. Smoke runs on 300–600 windows:
   - `train_wgan_gp_stab`: 100 epochs, phase 2 forced, so the phase-2 code path is exercised. Paired and final critic files are written, and the log is written at evaluation time. A second run with a stubbed evaluator (best score at epoch 50) confirmed the paired critic differs from the final critic.
   - `train_gan_van`: 50 epochs.
   - `train_cgan_film`: 20 epochs.
   - `train_cganv2`: 1 epoch.
5. The training branches of all five load-or-train cells were run with stub trainers, and each now binds a model (previously a tuple).
6. A full notebook re-execution in load mode left all artifacts byte-identical, as described above.

---

### Investigations: issues that cannot be fixed in code

#### I2. Saved checkpoints were trained on a different data version

- **Evidence.** The training-time score `KS/0.02 + |kurt − K|/2 + |skew − S|/0.2` reproduces all 160 logged scores of the four unconditional models **exactly** (max error < 1e-5) only with K = 10.5386 and S = −0.1156. The current `hist_fixing.xlsx` gives K = 17.2858 and S = −0.1105. The CGAN logs are also inconsistent with the current per-bucket statistics. For example, the log-σ CGAN's high-vol score at epoch 140 implies a reference kurtosis of ≈ 4.75 or ≈ 5.61, while the current high-vol kurtosis is 8.01.
- **Search.** No sub-period of the current file with year-boundary start and end dates reproduces (10.5386, −0.1156). The closest is **2000-01-03 → 2026-10-20** (10.552, −0.121). Truncating the end date with a 1928 start always gives kurtosis ≥ 17.2.
- **Interpretation (unverified).** The checkpoints were trained on a different extract or source, possibly starting around 2000. The `dayfirst=True` argument suggests that file used day-first dates, while the current one uses ISO dates with UTC offsets.
- **Consequence.** The training-time scores in `*_log.npy` are on a different scale from every score the notebook computes now. The phase-2 target of 10.5 matches the old data, not the current data (17.3). Results remain internally valid as "these checkpoints evaluated on the current data", but **the checkpoints are not reproducible from the current data file**.
- **Status.** Unresolved in this release. The original data file is not available and no model was retrained, so the published checkpoints and logs document the original run, evaluated on the current file.

#### I3. `G_cgan.pth` does not correspond to the best epoch in `G_cgan_log.npy`

- **Evidence.**
  1. `G_cgan.pth` was modified at 18:13, after the bulk copy of all other artifacts at 17:57.
  2. Its generated per-class kurtosis is 2.71 / 2.09 / 3.31 (low / mid / high; 5 draws × 8,262 windows). The output is data-independent, so this compares directly with the log. The log's best epoch (340) has **0.85 / 0.61 / 4.73**. The nearest logged epoch is **40** (2.82 / 2.40 / 3.05).
  3. Its FiLM parameters differ from the identity initialisation by only ≈ 2% on average, and its linear layers by 2–7% from the WGAN-GP-stab backbone. The fully trained log-σ CGAN moved 15–25%.
- **Most likely cause.** A later re-run of `train_cgan_film` was interrupted early. Because of C3, it overwrote `G_cgan.pth` with an early-epoch checkpoint and never rewrote the log.
- **Consequence.** The discrete-CGAN results in §11 come from an **under-trained checkpoint**. The comparison "discrete 4.32 vs log-σ 2.19" is therefore **not a fair comparison** of the two conditioning schemes.
- **For comparison.** All four unconditional checkpoints are consistent with their logs' best epochs: kurtosis within draw noise and nearest logged epoch equal to the best epoch, except WGAN-GP-stab, which is nearest to epoch 1100, a neighbouring evaluation. That includes `G_van.pth` despite its later timestamp.

---

### Methodological points (flagged, *not* changed)

These are research decisions. Changing them would alter the experiments.

| ID | Point |
|---|---|
| M1 | The phase-2 kurtosis target (10.5 ± 1) matches the old data. On the current data the real kurtosis is 17.29, so the penalty would pull a model trained on the current data *away* from it. |
| M2 | Checkpoint selection and final evaluation use the same in-sample data. There is no held-out period and only one seed. |
| M3 | Evaluation criteria differ between experiments. Unconditional and discrete-CGAN training use 3 draws, a skew term and the EMA model. `eval_buckets` (log-σ training and §11) uses 1 draw, no skew term, sampling with replacement, and no EMA. |
| M4 | `train_cganv2` uses random sampling with replacement and no EMA. The other loops use a per-epoch permutation and EMA. |
| M5 | WGAN-Clip and WGAN-GP reuse the same real batch for all 5 critic steps, whereas the original papers draw a new one. |
| M6 | Full-sample z-scoring. Fine for unconditional modelling, look-ahead for any forecasting use. |
| M7 | The score uses `KURT_REAL` from the raw series (17.2858), while KS uses overlapping-window values, whose kurtosis is 17.2762. The effect is negligible. |
| M8 | The log-σ CGAN and the replay condition on each window's *realized* volatility, so the replay is in-sample by construction. |
| M9 | The temporal analysis uses a single 5,000-day segment, starting in 1928. |

---

### Results affected by known limitations

No model was retrained for this release. The table records which published results each limitation affects.

| Limitation | Affected results | Unaffected |
|---|---|---|
| Discrete-CGAN checkpoint does not match its log (I3) | §9 conditioning response of model A; §11 model A scores and replay. **The §11 discrete-vs-continuous comparison is not conclusive.** | Model B results |
| CGANs warm-started from the final, not the paired, WGAN-GP-stab critic (C4) | Both CGANs (§9–§11): their starting critic differs from the one the selected generator was trained against | Unconditional models (§4–§7) |
| Checkpoints trained on a different data version (I2) | Reproducibility of every checkpoint from the current file; comparability of `*_log.npy` scores with notebook scores | §6/§7 tables as evaluations of the published checkpoints on the current data (reproduced exactly); §8 label design (computed from data only) |

**Note for anyone retraining.** The load-or-train cells train only when the `.pth` file is missing, and training reuses the same file names, so existing checkpoints are overwritten.
