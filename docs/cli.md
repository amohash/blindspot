# Command-line guide

`blindspot` and `python -m blindspot` use the same entry point. Put flags after the subcommand. `--help` at either level lists accepted arguments. Successful commands return 0. Invalid operations, missing dependencies and data validation failures return 1. Argument syntax errors return 2.

## First run and stages

```sh
blindspot init study --seed 17
blindspot audit --config study/config.yaml --stage prepared --run-id first
blindspot discover --run-id first
blindspot validate --run-id first
blindspot runs --json
blindspot recommend --run-id first --strategy failure --budget 16 --output study/queue.csv
blindspot report --run-id first --output study/summary.html
blindspot report --run-id first --output study/audit.json
blindspot report --run-id first --redact --output study/audit-redacted.json
```

`init [directory]` creates synthetic `config.yaml` and `predictions.npz` without replacing existing files. See [input formats](formats.md) to use your predictions. `audit --config FILE` normally runs every step. `--stage prepared` extracts the split and temperature, `--stage discovered` adds the candidate fit and `--stage validated` adds independent decisions and a snapshot. `--run-id` overrides the configuration.

Each stored input is copied and hashed. `discover` and `validate` replay from the stored input using the fixed settings and seed. Intermediate stages do not checkpoint fitted Python objects. Completed reports never move back to an earlier stage. ID reuse is rejected at import. Use a new ID for changed data, settings or package versions. `runs` lists the newest registrations first.

## Common options

|Option|Behavior|
|---|---|
|`--home PATH`|Run registry and private copies. Defaults to `BLINDSPOT_HOME` or `.blindspot` in the current directory. Use the same location across invocations|
|`--json`|Structured success output on stdout, operation errors on stderr. The argument parser's help and syntax errors remain plain text. A running dashboard uses server logging|
|`--upload-mib N`|Compressed import cap, default 64 MiB|
|`--max-rows N`|Per-partition cap, default 50,000|

Use a writable, private home. If you increase import limits, repeat them for later operations that reopen an input file. `init` and `benchmark` write to their explicit directories and do not create registry records. Ordinary commands log audit stages to stderr. `--json` suppresses ordinary stage logging. Benchmark workers write progress to stderr.

## Recommendations and exports

`recommend --budget N [--run-id ID] [--strategy NAME] [--output FILE]` requires a validated run with a disjoint unlabeled pool. Omit the run ID only if exactly one eligible run exists. Select at most the pool size. The stored queue is replaced on each successful request. Preserve exported files when comparing strategies.

|Strategy|What determines order|
|---|---|
|`random`|Seeded uniform permutation without replacement|
|`entropy`|Descending entropy divided by log class count|
|`margin`|Smallest top-two probability gap first|
|`diversity`|Greedy distance from the current batch, starting with the first available row|
|`coreset`|Greedy distance from training anchors and the selected batch|
|`badge`|Factored pseudo-label last-layer gradient distances with D² sampling|
|`hybrid`|Entropy, batch diversity and training coverage|
|`failure` (default)|Hybrid plus membership-weighted confirmed excess error|

Without anchors, coverage adds the same constant to each row. The queue destination must end in `.csv` and defaults to `queue.csv`. `report --run-id ID --output FILE` writes HTML (default `report.html`) or JSON as chosen by the suffix. These exports replace regular files after a successful write and refuse symbolic link destinations. Write to a new path for every export you need to retain. The registry and the output directory are separate. If writing an export fails, the latest computed queue may already be in the registry. JSON includes sample observations and the latest queue. HTML emphasizes evidence and configuration. Neither format contains a fitted executable model. Use the [SDK](api.md#request-labels-and-refit) for refitting.

### Export without sample-level data

Add `--redact` to a JSON or HTML `report` export to remove sample records, per-slice example IDs and metadata associations, the labeling queue, and stored-run provenance from the copy. Aggregate metrics and calibration remain. The stored run is unchanged. Review the exported file before sharing: model, dataset and class names are still included, and redaction does not make the file anonymous.

### Compare two labeling strategies

Reusing the validated synthetic demo run (`first`) from **First run and stages**, export two queues with the same budget and different output filenames:

```sh
blindspot recommend --run-id first --strategy random --budget 16 --output study/queue-random.csv
blindspot recommend --run-id first --strategy failure --budget 16 --output study/queue-failure.csv
```

Each `recommend` call replaces the latest queue stored in the registry, so the registry now holds the `failure` queue. Both CSV files stay on disk because each export uses its own path.

Compare the ordered `id` column and check for overlap (overlap is possible because both strategies draw from the same unlabeled pool):

```sh
python -c '
import csv

def load_ids(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [row["id"] for row in csv.DictReader(f)]

random_ids = load_ids("study/queue-random.csv")
failure_ids = load_ids("study/queue-failure.csv")
print("random:", random_ids)
print("failure:", failure_ids)
print("overlap:", sorted(set(random_ids) & set(failure_ids)))
'
```

On the seed `17` demo above, the two strategies return different rankings and share `pool-0434`. Each CSV also includes `rank`, `group`, `prediction`, `confidence`, `entropy`, `membership` and `score` if you want to inspect why a sample moved up or down.

## Demo, comparison and dashboard

```sh
blindspot demo --home .blindspot-demo
blindspot compare --reference sensor-original --current sensor-cropped --json --home .blindspot-demo
blindspot dashboard --home .blindspot-demo --port 8765
```

`demo` generates two synthetic runs with matched IDs and labels. `dashboard --demo` loads them before starting the app. `compare` accepts other validated runs with identical confirmation IDs, labels and ordered class names. It freezes the first run's groups for both sides. A negative delta is a regression for that slice.

`dashboard` requires the `app` extra, listens on `127.0.0.1` and accepts ports 1–65535. Visit [the local address](http://127.0.0.1:8765). Stop with Ctrl+C. Never expose the service through a tunnel or proxy. See [HTTP endpoints](http.md).

## Reproduce a study

```sh
blindspot benchmark --dataset waterbirds --data .local/data --output .local/cli-study --json
```

The command requires a prepared cache. Use `--prepare --device cpu` to explicitly fetch public research inputs and encode them after reviewing [their terms](../THIRD_PARTY.md). The supported dataset names are `waterbirds`, `cifar10` and `clinc150`. Device choices for preparation are `cpu`, `mps` and `cuda` subject to hardware and PyTorch support. CUDA has no local verification claim.

The command runs the baseline study and matched acquisition, writing under `OUTPUT/DATASET`. For ablations, null trials, bootstrap sensitivity and semantic tests, use the [full reproduction script](benchmarks.md). Keep generated results separate from the checked-in reference records.
