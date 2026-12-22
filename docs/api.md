# Python reference

The public entry points are `Auditor`, `Audit`, `Batch`, `SliceConfig` and `compare` from `blindspot`. The adapter, statistical and training modules are available for advanced use. This is an early release, so pin a version when reproducing a study. [Installation](installation.md) · [Schema](formats.md) · [Local HTTP API](http.md)

## Numeric observations

`Batch(ids, embeddings, *, logits=None, probabilities=None, labels=None, predictions=None, metadata=None)` validates a single aligned set of observations. Numeric arrays are copied into read-only storage. Stable IDs are strings and class IDs are zero-based integers. Two-class logits need two columns. If the model returns a single binary log-odds value `z`, pass `np.column_stack((np.zeros_like(z), z))`. If it returns a positive-class probability `p`, pass `np.column_stack((1-p, p))` instead. Never apply softmax a second time to probabilities.

`batch.labeled()` requires labels. `.errors` returns a Boolean vector and `.losses` returns per-example negative log likelihood in nats. `.take(indices)` returns selected rows with their original IDs and will reject repeated IDs. `.without_labels()` strips labels **and metadata**. `.scaled(T)` returns a new temperature-scaled batch. Do not rescale inputs before passing them to an audit that already fits a temperature.

```python
from blindspot import Auditor, SliceConfig
from blindspot.demo import demo_batches

data = demo_batches()
x = data["confirmation"]
auto = Auditor.from_arrays(
    ids=x.ids, embeddings=x.embeddings, labels=x.labeled(),
    logits=x.logits, predictions=x.predictions, metadata=x.metadata,
    config=SliceConfig(k=5), seed=17,
).run()
print(auto.snapshot()["counts"])
```

`Auditor.from_arrays` takes keyword arguments. `Auditor(dataset=batch)` also accepts a single labeled batch. Both shuffle using a NumPy generator seeded by `seed`. Calibration gets `max(1, n // 5)` examples, discovery gets half of the remainder rounded down and confirmation gets the rest. At least `k` discovery rows are needed. With the default `groups=None`, this random split assumes independent observations. It performs no subject grouping, time ordering, deduplication by content or label stratification.

For repeated subjects or related observations, pass `groups=subject_ids` to `Auditor.from_arrays`. Supply one nonempty string or integer group ID per evaluation row, aligned with `ids`. At least three distinct groups are required. Groups are shuffled using the audit seed, reserving approximately 20% of groups for calibration and splitting the rest between discovery and confirmation. All rows from each group stay together, so row counts can differ substantially from the default proportions for unequal-sized groups. The discovery partition must still have at least `k` rows. No group tags are used in the model features. Grouping prevents the same identified subject from crossing these three roles, but does not adjust statistical inference for correlation among rows within a subject, or enforce group separation against external pools or subsequent refits. Use independent partitions and appropriate group-aware statistical methods where required.

## Independent partitions

Use this path for predeclared research splits. Calibration is optional. Without it the temperature is one. All supplied batches must have distinct IDs across roles, the same feature width and the same class columns. Independence of sources and consistency of class meanings remain the caller's responsibility.

```python
from blindspot import Auditor, SliceConfig
from blindspot.demo import demo_batches

parts = demo_batches()
audit = Auditor.from_partitions(
    parts["discovery"], parts["confirmation"],
    calibration=parts["calibration"],
    task="image_classification", model_name="Axis detector",
    dataset_name="Synthetic frames", class_names=["Vertical", "Horizontal"],
    method="aware", config=SliceConfig(k=5), seed=17, progress=print,
).run(stage="prepared")
rule = audit.discover_slices()
evidence = audit.validate_slices()
membership = audit.membership(parts["pool"])
assert membership.shape == (500, 5)
assert any(row.confirmed for row in evidence)
```

`.run()` defaults to `stage="validated"`. `"prepared"` stops after extracting and calibrating, `"discovered"` after fitting the transfer rule. The resulting `Audit` keeps its own settings and caches fitted steps. Returned evidence lists, recommendations and snapshots can be edited without altering the fitted audit. Calling `discover_slices()` or `validate_slices()` again on that object reuses them. `Auditor.run()` creates a new audit. A `progress` callback receives short stage names. Library messages use logger `blindspot`. The SDK seed default is zero. The CLI settings default to 17.

|Argument|Contract|
|---|---|
|`task`|`image_classification` or `text_classification`, one class per example|
|`class_names`|One unique display name per output column in original order. Defaults to index strings|
|`method`|`aware`, `gmm`, `kmeans`, `errors` or `random`. The errors-only baseline falls back to all discovery rows if there are fewer errors than components|
|`config`|A validated `SliceConfig`, with defaults listed in [the format reference](formats.md#slice-settings)|
|`seed`|Nonnegative integer for splitting, initialization, resampling and stochastic selection|
|`model_name` and `dataset_name`|Nonempty labels used in exports|

`audit.membership(raw_batch)` applies the fitted temperature automatically and returns an `n × k` matrix. `audit.confirmation` is already scaled. For direct access to the low-level rule, use `rule.membership(audit.confirmation.embeddings, audit.confirmation.probabilities)`. Neither labels nor descriptions enter transfer. `audit.raw_confirmation` retains the unscaled reference.

`SliceEvidence` contains the component ID, sample count, errors, rate, Wilson interval, cohort error, complement error, contrast and its bootstrap interval, raw and Holm-adjusted p-values and status. Empty arms produce undefined values. `.confirmed` is a property derived from `status`. JSON stores the status string. Inspect `rule.diagnostics()` for EM convergence, the objective history and fallback flags. A confirmed association is conditional on this frozen partition and the validation assumptions.

## Live models

Pass `Auditor(model=adapter, dataset=dataset, ...)` for automatic extraction and splitting. For external roles, call `adapter.extract(dataset)` separately and use `from_partitions`. The built-in adapters use the caller's live model object. Custom adapters must return a Batch preserving all input IDs in order and exactly the same labels or unlabeled status. No files containing executable model code are deserialized by the app.

- `Dataset(ids, inputs, labels=None, metadata=None)` expects aligned, sliceable inputs. Include ground truth for evaluation roles. For string inputs adapters retain the text in `metadata["input"]` by default. Replace it with redacted text before import when necessary.
- `CallbackAdapter(predict, batch_size=64)` calls `predict(items)` on each contiguous chunk. Return a mapping with `embeddings` and either `logits` or `probabilities`. Preserve row order. See the [complete text classifier](../examples/text.py).
- `TorchAdapter(model, layer, batch_size=32, collate=None, pooling="flatten")` registers a temporary output hook on a module from `dict(model.named_modules())`. The module must return a batched tensor once per forward pass. The classifier must return tensor logits or expose `.logits`. `spatial_mean` averages dimensions after the channel axis. A collator may produce a tensor or mapping of keyword inputs. Place model and inputs on the same device and apply the model's original transforms. The adapter uses inference mode and restores training flags on exit. Do not concurrently mutate or train the same model. [Executed CPU example](../examples/torch_features.py).
- `PipelineAdapter(pipeline, embed, batch_size=16)` expects a Hugging Face single-label text classifier accepting `top_k=None` with a continuous `label2id` mapping. The `embed(list_of_strings)` callback returns an aligned dense feature matrix. The implementation requests truncation and reorders scores by ID. A [local BERT integration test](../tests/test_adapters.py) checks it against actual pipeline outputs. Supply your own reviewed, locally loaded tokenizer, classifier and embedding function.

```python
from blindspot import Auditor
from blindspot.adapters import Dataset, PipelineAdapter

def audit_pipeline(classifier, encoder, ids, texts, labels):
    adapter = PipelineAdapter(classifier, lambda rows: encoder.encode(rows))
    data = Dataset(ids, texts, labels=labels)
    return Auditor(model=adapter, dataset=data, task="text_classification").run()
```

## Request labels and refit

`audit.recommend_samples(pool, budget, *, strategy="failure", anchors=None, weights=...)` accepts a raw unlabeled `Batch` or a `Dataset` for the supplied adapter. Anchors should represent the original training features. Their IDs may occur in the original training set. Once supplied, they are excluded from later pools, refit validation and evaluation. An ID previously seen in a pool cannot become an anchor in that audit. Without anchors, coverage is constant and core-set selection reduces to farthest-first diversity. `blindspot.active_learning.Weights` accepts nonnegative coefficients for uncertainty, failure, diversity and coverage. See [the score derivation](algorithms.md#label-acquisition). A budget of zero in Python creates an empty queue. A positive budget cannot exceed the pool size.

Each result row contains rank, ID, strategy-specific score at selection, component, membership, predicted class, confidence, entropy and metadata. Scores are incomparable across strategies. A new recommendation replaces the current queue. Archive the raw ID order before requesting another. The refit method accepts labels **only for the latest selection**. For repeated rounds explicitly remove observed rows and manage the new training set and evaluation plan outside the audit.

```python
from blindspot import Audit, Batch
from blindspot.training import LinearHead

def improve(audit: Audit, train: Batch, pool: Batch, test: Batch, annotate, groups):
    queue = audit.recommend_samples(pool, 16, strategy="failure", anchors=train)
    labels = annotate([row["id"] for row in queue])  # dict[str, int], queried IDs only
    fit = audit.refit_head(train, labels, weighting="erm")
    report = fit.evaluate(test, groups=groups)
    fit.head.save("candidate.npz")
    restored = LinearHead.load("candidate.npz")
    return report, restored, fit.temperature
```

`refit_head(training, labels=None, *, weighting="erm", strength=3.0, l2=0.001, initial=None, validation=None, patience=8)` fits a softmax head on normalized features. `training` needs positive support for all classes after combining any labels. Omit `labels` for training-only comparisons. `class` balances class frequencies and `slice` upweights discounted risk. `initial` can be a compatible `LinearHead` for a warm start. A separate labeled `validation` batch selects the best iterate by unweighted log loss. `patience` counts non-improving callbacks. The returned `Refit` includes a head, fitted temperature and training diagnostics. `head.save` stores coefficients and solver settings only. Keep the temperature, feature extractor, preprocessing, class order and study metadata alongside the file.

`Refit.evaluate(test, groups=None)` needs new labeled observations with **original** model outputs. The audit remembers the roles of the IDs it has seen. Across all refits from the same audit, test IDs may recur for paired evaluation. They cannot later enter training, validation, anchors or a candidate pool, and those roles likewise cannot become test data. A new audit starts a new history. Keep a record of splits across experiments, reserve an untouched final set, and avoid tuning on reported test outcomes. It compares both heads in the reference partition, returning accuracy, calibration, group outcomes, corrections and regressions. `groups` accepts aligned integer, Boolean or string group values for descriptive evaluation. See the [executable simulated round](../examples/label_and_refit.py). The optional group tags never enter the acquisition objective.

## Compare models

`audit.snapshot()` completes confirmation if needed. The JSON-compatible result contains model settings, role counts, calibration, sample-level data, all candidates and any latest queue. `audit.export_report(path)` writes a standalone `.html` summary or a complete `.json` document and returns the path. Use a private output directory.

`compare(reference.snapshot(), current.snapshot())` aligns identical confirmation IDs, requires identical labels and ordered class names, and scores both runs within the **reference** partition. Both worst-slice summaries use the same eligible reference groups, even when the new model discovers other groups or uses different thresholds. Timings accumulate the completed preparation, discovery and confirmation stages, excluding time between calls. Process peak memory may include earlier work. A component number has no cross-run meaning on its own. If you chose the new model by inspecting these rows, this comparison is exploratory. Reevaluate on a fresh holdout before relying on the change.

## Errors and scope

Invalid shapes, probabilities, support settings and overlapping IDs raise `ValueError`. A missing fit can raise `RuntimeError`. Check `converged_`, `status_`, `iterations_` and `early_stopped_` on fitted heads before accepting them. See [limits](limitations.md), [security](../SECURITY.md) and [troubleshooting](troubleshooting.md).
