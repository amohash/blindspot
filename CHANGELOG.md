# Change history

## 0.1.0 · local release candidate

Unpublished. This is the first packaged version. No earlier registry or checkpoint compatibility is implied.

### Added

- A typed SDK for single-label image and text classification with explicit roles, array import, callback, PyTorch and Hugging Face pipeline adapters.
- NumPy PCA, diagonal EM, an optional powered error term, four discovery baselines, temperature scaling, uncertainty metrics, exact confirmation, support checks and Holm correction.
- Eight one-shot labeling policies and a regularized linear head with class or slice weighting, optional validation, warm starts and numerical checkpoints.
- A CLI, SQLite registry, bounded local input archive, FastAPI job service, React dashboard and HTML, JSON and CSV exports.
- Redacted report exports (`export_report(..., redact=True)`, CLI `report --redact`) that keep aggregate slice metrics, intervals and calibration while omitting sample IDs, metadata associations and raw sample records, so reports can be shared.
- A synthetic sensor demo, example scripts, executed notebooks and twenty executable lessons.
- Waterbirds, controlled CIFAR-10 and CLINC150 domain classification studies with saved predictions, independent verification, ablations, profiles, figures, an offline comparison tool and a technical report.

### Known limits

The release targets trusted single-user workflows and bounded input sizes. The primary comparison supports the proposed policy against random on one corpus. It does not establish an advantage over entropy. See [limitations](docs/limitations.md), [the audit](docs/final-audit.md) and [the roadmap](ROADMAP.md).
