# Input and output formats

## Prediction archive

The console and the dashboard import one NumPy ZIP archive (`.npz`). It contains named arrays, never a model. Create it with `blindspot.artifacts.write_batches` for validation or `numpy.savez_compressed`. Each array follows a single stable row order within its role. Feature coordinates, class columns and preprocessing must mean the same thing across roles.

|Field|Shape and dtype|Rules|
|---|---|---|
|`ids`|`(n,)` Unicode|Required. Unique, nonblank, valid UTF-8 text without NUL, at most 256 characters per stored ID. Disjoint across roles|
|`embeddings`|`(n,d)` real|Required. Finite, `d ≥ 1`. Zero rows remain zero through unit normalization|
|`logits`|`(n,C)` real|Finite raw classifier scores, `C ≥ 2`|
|`probabilities`|`(n,C)` real|Each value in [0,1], each row sums to one within absolute tolerance 1e-6|
|`labels`|`(n,)` integer|Zero-based class index for every labeled row. No missing-value sentinel|
|`predictions`|`(n,)` integer|Optional integrity check. Must equal the first maximum probability index|
|`metadata`|`(bytes,)` uint8 or `(n,)` Unicode|Optional UTF-8 JSON array of objects as bytes, or one JSON object string per row|

Provide logits or probabilities, or both. When both are present, normalized probabilities must match softmax of the logits within absolute tolerance 1e-6 and give the same first maximum in every row. With probabilities alone the package uses their log with a finite floor when temperature scaling is requested. A single predicted class cannot reconstruct uncertainty. Use fixed-width numeric dtypes up to 64 bits. Never store Python objects. The loader accepts NPY header versions 1 and 2, stored or deflated ZIP entries, a 4 KiB header limit, and only recognized array names. It rejects duplicate names, encryption, path components, pickled objects, inconsistent declared sizes and unexpected ranks.

## Two input layouts

- **Automatic split.** Use unprefixed `ids`, `embeddings`, `labels` and `logits` or `probabilities`. The SDK reserves approximately 20% for calibration and divides the remainder between discovery and confirmation.
- **Explicit split.** Use `discovery_ids`, `discovery_embeddings`, `discovery_labels`, `discovery_logits` and corresponding `confirmation_` fields. Optional `calibration_` arrays follow the same pattern. Without calibration the temperature stays at one.

Either layout may add `pool_` and `anchors_` roles. Both must be unlabeled in an archive. They still require IDs, features and model outputs. Anchors represent existing training examples. Supplying the pool enables recommendations. Existing training labels, validation and final evaluation data for refitting are separate SDK arguments. An archive cannot combine automatic and explicit audit roles.

```python
from pathlib import Path
from blindspot.artifacts import read_batches, write_batches
from blindspot.demo import demo_batches

batches = demo_batches()
write_batches("sensor.npz", batches)
saved = read_batches(Path("sensor.npz"))
assert saved["confirmation"].ids == batches["confirmation"].ids
assert saved["pool"].labels is None
```

For an automatic-split SDK archive pass `{"dataset": batch}` to `write_batches`. See [the minimal NumPy example](quickstart.md#3-bring-a-model). Validate your file using `read_batches` before processing if you build archives yourself. The SDK in-memory `Batch` bypasses file size limits. Memory consumption can exceed the archive's expanded size.

## Convert tabular predictions from CSV

Use a CSV with one row per sample. Keep a stable ID, a zero-based label, fixed feature columns, and one probability column per class. A predicted class by itself is not enough. This example creates synthetic rows so it can run without a model, a download, or existing data. If you already have predictions, replace only the CSV-writing step and adapt the column names.

Run this Python block in a new private working directory:

```python
import csv
from pathlib import Path

import numpy as np

from blindspot import Batch
from blindspot.artifacts import read_batches, write_batches

csv_path = Path("synthetic-predictions.csv")
rng = np.random.default_rng(17)
with csv_path.open("w", encoding="utf-8", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["id", "label", "feature_0", "feature_1", "prob_0", "prob_1"])
    for index, (x0, x1) in enumerate(rng.normal(size=(120, 2))):
        p1 = 0.5 + 0.4 * np.tanh(x0 + x1)
        writer.writerow([f"row-{index:03}", int(x0 > 0), x0, x1, 1 - p1, p1])

with csv_path.open(encoding="utf-8", newline="") as stream:
    rows = list(csv.DictReader(stream))
batch = Batch(
    ids=[row["id"] for row in rows],
    labels=np.asarray([int(row["label"]) for row in rows]),
    embeddings=np.asarray([[float(row["feature_0"]), float(row["feature_1"])] for row in rows]),
    probabilities=np.asarray([[float(row["prob_0"]), float(row["prob_1"])] for row in rows]),
)
write_batches("tabular.npz", {"dataset": batch})
assert read_batches("tabular.npz")["dataset"].ids == batch.ids

Path("tabular.yaml").write_text(
    "data: tabular.npz\n"
    "run_id: tabular-example\n"
    "model_name: Synthetic classifier\n"
    "dataset_name: Tabular example\n"
    "class_names: [Negative, Positive]\n"
    "seed: 17\n"
    "slices:\n  k: 3\n  min_support: 8\n  bootstrap: 100\n",
    encoding="utf-8",
)
```

Run the audit from that same directory. This writes local results to `.blindspot-tabular` and prints the run summary:

```sh
blindspot audit --config tabular.yaml --home .blindspot-tabular --json
```

The archive uses the automatic split above. If you already have independent partitions, build a separate `Batch` for each role instead; do not concatenate them just to use this example. If your input contains logits rather than probabilities, pass `logits=` to `Batch` and keep those columns in the same order as the labels and class names. The `task` setting still accepts only `image_classification` (the default) or `text_classification`; there is no separate tabular task flag.

## Metadata

Each row is a plain mapping of string keys to JSON strings, finite numbers, Booleans or null. Nested lists and objects are unsupported. The inspector renders `input` as text and supports `image` as a base64 data URL for PNG, JPEG or WebP. Use small thumbnails only. Local paths and remote URLs are never fetched for previews. Missing media leaves an ID for joining in your own application.

Categorical descriptions use discovery metadata, considering the first 50 sorted eligible fields with 2–20 distinct values and values of at most 80 characters. A candidate value needs at least five rows and more than five percentage points of enrichment over the discovery cohort. The predicted class is considered separately. Fields `id`, `image`, `input`, `label` and `path` are excluded from these descriptions. These are exploratory descriptions. Excluded fields can still appear verbatim in full exports.

## Local limits

Default limits per archive are 64 MiB on disk, 256 MiB expanded, an additional 256 MiB estimate for converted numeric payloads, 32 MiB per metadata member, 50,000 rows per partition, 4,096 feature columns and 512 classes. A numerical file can hit the byte cap long before reaching the width or row limits. `blindspot.artifacts.Limits` can adjust compressed, expanded, row, feature and class limits in trusted Python code. CLI `--upload-mib` and `--max-rows` set two of these. See [performance sizing](performance.md#sizing-a-run). Lower limits on shared or memory-constrained systems.

## Configuration

Run `blindspot init sensor` for a complete example. A minimal explicit dataset configuration is below. Project and run IDs begin with an ASCII alphanumeric character, followed by up to 63 letters, digits, underscores or hyphens. A run ID is unique across projects in a store. A configuration is safe-loaded YAML up to 64 KiB with duplicate keys, aliases and anchors rejected. `data` must resolve to an NPZ file within the configuration directory or its descendants. No absolute paths. Unknown settings fail validation.

```yaml
project: lab
run_id: camera-v1
data: sensor.npz
model_name: Axis detector
dataset_name: Synthetic sensor
task: image_classification
class_names: [Vertical, Horizontal]
method: aware
seed: 17
slices:
  k: 5
  min_support: 20
  bootstrap: 2000
```

Omitting `project` and `run_id` yields `default` and `audit`. `class_names` is optional and ordered by output column. JSON settings for the HTTP upload use the same fields except `project`, `run_id` and `data`.

### Slice settings

|Field|Default|Meaning|
|---|---:|---|
|`k`|8|Size of the frozen family, at least 2, no more than the discovery count|
|`dimensions`|12|Positive retained PCA dimensions, capped by rank bounds. YAML `null` bypasses PCA in discovery|
|`error_weight`|2.0|Nonnegative exponent on the training error channel in `aware`|
|`variance_floor`|0.001|Positive lower bound on each diagonal variance|
|`confidence_feature`|true|Append normalized prediction entropy|
|`min_support`|20|Minimum examples on each side of the contrast|
|`alpha`|0.05|Family-wise threshold strictly between zero and one|
|`bootstrap`|2000|Positive within-arm draw count for the descriptive contrast interval|
|`max_iter`|100|Positive EM iteration cap|
|`tol`|0.000001|Positive absolute tolerance on mean objective change|

The stored-run settings cap `k` at 64, requested dimensions at 512, bootstrap draws at 100,000 and EM iterations at 1,000. Fix settings without access to confirmation outcomes.

## Output schema 1

- **HTML** includes methodology, cohort metrics, candidate evidence, association summaries, reliability visualization, example IDs and settings. It is a shareable format only after privacy review.
- **JSON** includes `schema`, `counts`, `metrics`, `resources`, `diagnostics`, `calibration`, `samples`, `slices`, `queue` and `queue_info` plus run settings and class names. Stored runs add run ID, project and input digest. Undefined intervals and rates are null. Raw sample metadata may include input content.
- **CSV** uses `rank,id,group,prediction,confidence,entropy,membership,score`. Rank starts at one. Component IDs start at zero, while the UI displays labels starting at S01. Formula-like IDs are escaped with an apostrophe for spreadsheet safety. For exact joins use the original ID in JSON or Python. Recommendation scores depend on the policy and selection step.
- **Head checkpoints** are separate numeric NPZ files for `LinearHead.save` and `LinearHead.load`. Load only trusted local checkpoints. Store the feature convention and temperature separately. They cannot be imported as predictions.

For study-specific IDs, codes, matrices and digest fields see the [research record map](../results/README.md).
