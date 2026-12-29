# Repeated-subject null study

This exploratory study for [#14](https://github.com/amohash/blindspot/issues/14) isolates
confirmation under dependence within a subject. It changes neither Blindspot's
confirmation procedure nor the [primary protocol](protocol.md).

## Design fixed before running the study

- **Units and roles.** The independent unit is the synthetic subject. The frozen audit
  has eight prespecified slices, each containing 30 subjects and six rows per subject
  (240 subjects, 1,440 rows). Each subject belongs to exactly one slice. There is no
  training, discovery, model selection, data download or human labeling. This is a
  confirmation-only experiment, with slice assignments fixed before errors are drawn.
- **Global null.** Every subject receives an independent common Bernoulli error
  with probability 0.12. Each of its six rows uses that common error independently
  with probability √ρ; otherwise it uses a fresh Bernoulli(0.12) error. Each row
  therefore has the same marginal error probability in every slice, and a pair
  of rows from the same subject has correlation ρ. Different subjects are independent.
- **Comparison.** Run the same one-sided Fisher test against the complement with
  Holm correction over all eight slices at α = 0.05, positive excess, and minimum
  support of 20 units on both sides. The baseline uses all rows as if they were
  independent. The comparator uses only the first scheduled row per subject,
  fixed without consulting the errors. Both call the package's existing
  `validate` function, using only the confirmation decision and not its row
  bootstrap intervals.
- **Metric and stopping rule.** Count an audit with any confirmed slice as a
  false positive. Use 2,000 replicates at each of ρ = 0, 0.1, 0.3, 0.6, and 1,
  with the complete seed range 14000 through 15999 inclusive reused across
  conditions. Stop after the scheduled trials, with no exclusions and no fit
  or convergence steps. Report marginal 95% Wilson intervals over simulated audits,
  not simultaneous intervals or intervals for differences between methods.

## Results

| Within-subject ρ | Row-level false positives / 2,000 | Rate (95% interval) | One row per subject / 2,000 | Rate (95% interval) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 59 | 2.95% (2.29–3.79%) | 48 | 2.40% (1.81–3.17%) |
| 0.1 | 259 | 12.95% (11.55–14.49%) | 52 | 2.60% (1.99–3.39%) |
| 0.3 | 756 | 37.80% (35.70–39.95%) | 59 | 2.95% (2.29–3.79%) |
| 0.6 | 1,252 | 62.60% (60.46–64.69%) | 65 | 3.25% (2.56–4.12%) |
| 1 | 1,569 | 78.45% (76.59–80.20%) | 56 | 2.80% (2.16–3.62%) |

The first-row comparator has one independent Bernoulli outcome per subject
under this null, so it avoids treating within-subject repeats as independent
evidence. The finite-sample discrete test can be conservative even at ρ = 0.
The row analysis can become strongly anti-conservative without any change in
marginal error rates or the audit's family of slices.

Keeping subjects in separate roles is necessary but does not make the rows
within confirmation independent. Before making confirmatory claims on repeated
subjects, define the target population, sampling unit, outcome and slice membership
before revealing confirmation labels, ensure sufficient independent units on both
sides, and use a test justified for the sampling and assignment scheme. If using a
single prespecified observation per subject, the inference concerns that observation
schedule, not all rows, and requires independent subjects with exchangeable binary
outcomes under the null. This comparison does not cover subjects spanning slices,
informative cluster sizes, different time trends, or power under a real effect.
It does not provide a cluster-robust method in the product.

## Reproduce

From the repository root with Blindspot's Python dependencies installed:

```sh
PYTHONPATH=src python -m benchmarks.repeated_subject_null
```

The [script](../benchmarks/repeated_subject_null.py) prints the aggregate JSON to stdout.
Reference run: Linux x86_64 (AMD EPYC 7763, CPU only), CPython 3.12.16, NumPy 2.3.5,
SciPy 1.17.0; numerical library thread count set to one. The stdout SHA-256 was
`15360e77c43331cf75cc676ff94d3bce2333724fb53694f8723d2ac2ceb71886`
(a reproducibility check for this environment, not a cross-version contract).
