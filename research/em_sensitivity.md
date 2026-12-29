# EM cap and floor sensitivity on synthetic audits

This exploratory check addresses the simulation part of [#4](https://github.com/amohash/blindspot/issues/4). It uses the existing `Discoverer` and `validate` implementations. It does not expose new JSON/CLI diagnostics, change defaults or compare against new Waterbirds fits. The primary studies and their recorded results are unchanged.

## Frozen design

- Unit: one independently drawn row; each condition has 600 discovery rows and a separate 600 confirmation rows. Seeds **46000–46011**, inclusive. Each seed spawns two separate random streams; all settings for a seed use the same split and initialization seed. The two regimes deliberately reuse these seeds and are not independent replications of each other.
- Each row draws a latent group with probabilities `(.35, .35, .30)` and a three-dimensional normal feature vector. The group means are `(1, .10, .45)`, `(1, -.10, .20)` and `(1, .25, -.25)`. The first two groups have coordinate SD 0.40, and the third has SD 0.40 in **overlap** or 0.015 in **compact**. Within each group, errors are drawn independently of the feature noise at rates 0.08, 0.12 and 0.27. Predictions are fixed at class 0 with probabilities `(.75, .25)`; synthetic labels encode these errors. There is no model training, calibration, acquisition, or labeling budget.
- Both the standard Gaussian mixture (`gmm`) and the error-aware mixture (`aware`, error weight 2) use three components, no PCA or confidence feature, and the existing discovery normalization. The reference is `max_iter=100`, `variance_floor=1e-3`, `tol=1e-6`. Vary one factor at a time: cap 500, floor `1e-4`, or floor `1e-2`. No setting is selected based on the results.
- Only aware fitting uses discovery labels; neither method uses latent group identities. On confirmation, assign from embeddings and probabilities without labels, then run the ordinary one-sided Fisher tests against the complement, Holm-corrected within the three-component family, with alpha 0.05, minimum support 20, and 2,000 bootstrap resamples for contrasts. These are within-fit decisions, not tests of differences between variants.
- Compare each variant to its own method, regime and seed reference. Match component columns by maximum total overlap of hard assignments on the same confirmation features, without using errors. Report changed hard assignments and mean row-wise total variation of the aligned soft weights. Use the original hard assignments and validation outcomes even for tied posterior scores. Report whether any matched component changes its `confirmed`, `unconfirmed`, or `insufficient` status. Equal-overlap matchings can be ambiguous, so matching does not imply semantic equivalence.
- Report all 192 fits, including cap hits, with iteration count, final absolute per-row objective change, clamped variance count and confirmation support and status. Stop after the frozen grid; no failed runs, seeds or variants are omitted.

## Observed results

Each line is 12 paired seeds. “At floor” counts seeds with at least one fitted diagonal variance exactly at the configured floor. Hard change and TV are means across seeds, in percent. A changed status counts the seed once even if multiple components change.

| Regime | Method | Setting | Converged | At floor | Hard change | Soft TV | Status changed |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Overlap | Aware | Reference | 11/12 | 0/12 | 0.00% | 0.00% | 0/12 |
| Overlap | Aware | Cap 500 | 12/12 | 0/12 | 0.01% | 0.01% | 0/12 |
| Overlap | Aware | Floor 1e-4 | 11/12 | 0/12 | 0.00% | 0.00% | 0/12 |
| Overlap | Aware | Floor 1e-2 | 11/12 | 0/12 | 0.00% | 0.00% | 0/12 |
| Overlap | GMM | Reference | 11/12 | 0/12 | 0.00% | 0.00% | 0/12 |
| Overlap | GMM | Cap 500 | 12/12 | 0/12 | 1.04% | 1.16% | 0/12 |
| Overlap | GMM | Floor 1e-4 | 11/12 | 0/12 | 0.00% | 0.00% | 0/12 |
| Overlap | GMM | Floor 1e-2 | 11/12 | 0/12 | 0.00% | 0.00% | 0/12 |
| Compact | Aware | Reference | 12/12 | 11/12 | 0.00% | 0.00% | 0/12 |
| Compact | Aware | Cap 500 | 12/12 | 11/12 | 0.00% | 0.00% | 0/12 |
| Compact | Aware | Floor 1e-4 | 12/12 | 0/12 | 0.07% | 0.10% | 0/12 |
| Compact | Aware | Floor 1e-2 | 12/12 | 11/12 | 1.31% | 1.40% | 0/12 |
| Compact | GMM | Reference | 12/12 | 11/12 | 0.00% | 0.00% | 0/12 |
| Compact | GMM | Cap 500 | 12/12 | 11/12 | 0.00% | 0.00% | 0/12 |
| Compact | GMM | Floor 1e-4 | 12/12 | 0/12 | 0.07% | 0.10% | 0/12 |
| Compact | GMM | Floor 1e-2 | 12/12 | 11/12 | 1.15% | 1.32% | 0/12 |

In overlap, the aware fit with seed **46008** and the standard fit with seed **46002** hit the 100-iteration cap at every floor. Their reference final absolute objective changes were approximately `1.90e-6` and `7.29e-4`, respectively. Extending the cap gave convergence in 104 and 140 iterations, changing one and 75 of their 600 hard assignments, respectively. Neither changed any component's confirmation status. In compact, all fits converged; the higher floor moved memberships even with the original cap and tolerance. No change in status does **not** show membership equivalence or establish a bound on status changes in other data. This small, descriptive design does not estimate real-world failure rates, compare predictive quality, select a floor or iteration cap, or replace the separate Waterbirds study.

## Reproduce

From the checkout with the project's Python core dependencies installed:

```sh
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src \
  python -m benchmarks.em_sensitivity > /tmp/blindspot-em-sensitivity.json
```

All seed-level metrics are in the JSON; no synthetic feature matrices or individual labels are written. CPython 3.12.16, NumPy 2.3.5, SciPy 1.17.0, Linux x86_64 on AMD EPYC 7763 and the one-thread settings above produced byte-identical JSON twice: SHA-256 `e900c29e5ff8100731b8c888a6ac595842b27896f1fbbf0c0bfb8e5cb84492e4`. Quantities near a convergence threshold may vary with BLAS, floating-point implementation or dependency versions.
