"""Command-line access to the same SDK and local run registry as the dashboard."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sqlite3
import sys
from dataclasses import asdict, replace
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import yaml

from .active_learning import STRATEGIES
from .artifacts import Limits, write_batches
from .config import Settings, read_config
from .core import SliceConfig
from .demo import demo_batches
from .files import atomic_output
from .reporting import export_report, queue_csv
from .sdk import compare
from .storage import STAGES, Store

DEMO = Settings(
    model_name="Axis detector",
    dataset_name="Sensor frames · synthetic demo",
    class_names=("Vertical", "Horizontal"),
    seed=17,
    slices=SliceConfig(k=5),
)


def initialize(directory: Path, seed: int) -> dict[str, str]:
    """Write an offline example without replacing user files."""
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / "config.yaml"
    data = directory / "predictions.npz"
    if path.exists() or data.exists() or path.is_symlink() or data.is_symlink():
        raise ValueError("config.yaml or predictions.npz already exists, choose a new folder")
    settings = replace(DEMO, seed=seed)
    write_batches(data, demo_batches(seed))
    payload = {"project": "sensor-demo", "run_id": "demo", "data": data.name, **asdict(settings)}
    with atomic_output(path) as output:
        output.write(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True).encode("utf-8"))
    return {"config": str(path), "data": str(data)}


def seed_demo(store: Store) -> list[str]:
    """Load two deterministic classifiers on identical synthetic sensor images."""
    project = "sensor-demo"
    store.create_project(project, "Sensor study · synthetic demo", exist_ok=True)
    ids = ["sensor-original", "sensor-cropped"]
    with TemporaryDirectory() as temp:
        for i, run in enumerate(ids):
            try:
                info = store.get(run)
            except KeyError:
                path = Path(temp) / "data.npz"
                write_batches(path, demo_batches(DEMO.seed, corrected=bool(i)))
                cfg = replace(DEMO, model_name="Center crop" if i else DEMO.model_name)
                info = store.register(project, run, path, cfg)
            if info["project"] != project or info["settings"]["dataset_name"] != DEMO.dataset_name:
                raise ValueError("demo ID is already used by another run")
            if info["stage"] != "validated":
                store.process(run)
    return ids


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(
        prog="blindspot",
        description="Local discovery and independent confirmation of classification failures.",
    )
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument(
        "--home",
        type=Path,
        default=Path(os.environ.get("BLINDSPOT_HOME", ".blindspot")),
        help="private run directory (default .blindspot)",
    )
    shared.add_argument("--json", action="store_true", help="emit machine-readable JSON on stdout")
    shared.add_argument("--upload-mib", type=int, default=64, help="compressed input cap in MiB")
    shared.add_argument(
        "--max-rows", type=int, default=50_000, help="maximum rows per imported partition"
    )
    subs = top.add_subparsers(dest="command", required=True)

    def sub(name: str, help_text: str) -> argparse.ArgumentParser:
        return subs.add_parser(name, help=help_text, description=help_text, parents=[shared])

    init = sub("init", "Write a local example configuration and synthetic prediction file")
    init.add_argument("directory", nargs="?", default=Path("."), type=Path)
    init.add_argument("--seed", type=int, default=17)
    sub("demo", "Audit two synthetic image classifiers for the local dashboard")
    audit = sub("audit", "Import and run through independent confirmation by default")
    audit.add_argument("--config", required=True, type=Path)
    audit.add_argument("--stage", choices=STAGES[1:], default="validated")
    audit.add_argument("--run-id", help="override configuration run ID")
    for name, help_text in {
        "discover": "Fit frozen slices on discovery rows",
        "validate": "Confirm every frozen candidate on independent rows",
        "recommend": "Prioritize unlabeled samples and write a CSV queue",
        "report": "Export an offline HTML or JSON diagnostic report",
    }.items():
        stage = sub(name, help_text)
        stage.add_argument("--run-id", required=name != "recommend")
        if name == "recommend":
            stage.add_argument("--budget", required=True, type=int)
            stage.add_argument("--strategy", choices=STRATEGIES, default="failure")
            stage.add_argument(
                "--output", type=Path, default=Path("queue.csv"), help="destination .csv file"
            )
        elif name == "report":
            stage.add_argument("--output", type=Path, default=Path("report.html"))
            stage.add_argument(
                "--redact",
                action="store_true",
                help="remove sample IDs, row metadata, metadata associations, "
                "the labeling queue and stored-run provenance; model, dataset "
                "and class names remain",
            )
    sub("runs", "List stored runs and their stages")
    comparison = sub("compare", "Compare confirmation results using reference slice membership")
    comparison.add_argument("--reference", required=True)
    comparison.add_argument("--current", required=True)
    bench = sub("benchmark", "Run public data experiments with the benchmark extras")
    bench.add_argument(
        "--dataset", choices=["waterbirds", "cifar10", "clinc150"], default="waterbirds"
    )
    bench.add_argument("--data", type=Path, default=Path(".local/data"))
    bench.add_argument("--output", type=Path, default=Path("results/local"))
    bench.add_argument(
        "--prepare",
        action="store_true",
        help="download pinned public data and models and extract features",
    )
    bench.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    dashboard = sub("dashboard", "Serve the dashboard on the loopback interface")
    dashboard.add_argument("--port", type=int, default=8765)
    dashboard.add_argument(
        "--demo", action="store_true", help="add two clearly labeled synthetic examples"
    )
    return top


def _benchmark(args: argparse.Namespace) -> dict[str, str]:
    from contextlib import redirect_stdout

    installed = Path(__file__).parent / "benchmarks"
    root = Path(__file__).resolve().parents[2]
    if installed.is_dir():
        package = "blindspot.benchmarks."
        cfg = installed / "configs" / (args.dataset + ".json")
    else:
        package = "benchmarks."
        cfg = root / "experiments" / (args.dataset + ".json")
        sys.path.insert(0, str(root))
    if not cfg.is_file():
        raise ValueError("benchmark configuration is missing from this installation")
    settings = json.loads(cfg.read_text())
    out = args.output / args.dataset
    with redirect_stdout(sys.stderr):
        if args.prepare:
            module = import_module(package + "prepare_" + args.dataset)
            if args.dataset == "waterbirds":
                module.encode(args.data, out, args.device, 32, True)
            else:
                module.encode(args.data, out, args.device, 32)
        for name in ("study", "intervention"):
            import_module(package + name).run(settings, args.data, out)
    return {"output": str(out)}


def _run(args: argparse.Namespace) -> Any:
    cmd = args.command
    if cmd == "init":
        return initialize(args.directory, args.seed)
    if cmd == "benchmark":
        return _benchmark(args)
    store = Store(args.home, Limits(upload_mib=args.upload_mib, max_rows=args.max_rows))
    if cmd == "demo":
        return {"runs": seed_demo(store)}
    if cmd == "runs":
        return store.list_runs()
    if cmd == "audit":
        project, run, path, cfg = read_config(args.config)
        run = args.run_id or run
        store.create_project(project, project, exist_ok=True)
        store.register(project, run, path, cfg)
        return store.process(run, args.stage)
    if cmd in {"discover", "validate"}:
        return store.process(args.run_id, "discovered" if cmd == "discover" else "validated")
    if cmd == "recommend":
        run = args.run_id
        if not run:
            eligible = [
                r for r in store.list_runs() if r["pool_size"] and r["stage"] == "validated"
            ]
            if len(eligible) != 1:
                raise ValueError("choose --run-id from blindspot runs")
            run = eligible[0]["run_id"]
        if args.output.suffix.lower() != ".csv":
            raise ValueError("use .csv for queue export")
        with atomic_output(args.output) as output:
            selected = store.recommend(run, args.budget, args.strategy)
            output.write(queue_csv(selected).encode("utf-8"))
        return {
            "selected": len(selected),
            "run_id": run,
            "strategy": args.strategy,
            "queue": str(args.output),
        }
    if cmd == "report":
        return {
            "report": str(
                export_report(store.snapshot(args.run_id), args.output, redact=args.redact)
            )
        }
    if cmd == "compare":
        return compare(store.snapshot(args.reference), store.snapshot(args.current))
    if cmd == "dashboard":
        if not 1 <= args.port <= 65535:
            raise ValueError("port must be in 1..65535")
        import uvicorn

        from .api import create_app

        if args.demo:
            seed_demo(store)
        uvicorn.run(
            create_app(store),
            host="127.0.0.1",
            port=args.port,
            access_log=False,
            proxy_headers=False,
        )
        return {"stopped": True}
    raise ValueError("unknown command")


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if not args.json:
        logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        result = _run(args)
        if args.json:
            print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        elif isinstance(result, dict) and "stage" in result:
            print(f"{result['run_id']} · {result['stage']}")
            if result["summary"]:
                print(json.dumps(result["summary"], indent=2))
        else:
            print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    except (
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        ArithmeticError,
        ImportError,
        sqlite3.Error,
    ) as exc:
        message = str(exc)
        if isinstance(exc, ImportError):
            message += ". Install the app or benchmark extras described in the installation guide."
        print(
            json.dumps({"error": message}) if args.json else f"blindspot error · {message}",
            file=sys.stderr,
        )
        return 1
