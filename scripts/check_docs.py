"""Check local documentation links and optionally exercise trusted walkthroughs in isolation."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
FENCE = re.compile(r"^```(\w*)\n(.*?)^```\s*$", re.M | re.S)
LINK = re.compile(r"\[[^\]\n]*\]\(([^)\s]+)\)")


def headings(path):
    content = FENCE.sub("", path.read_text(encoding="utf-8"))
    return {
        re.sub(r"[^\w\s-]", "", h.lower()).strip().replace(" ", "-")
        for h in re.findall(r"^#+ (.+)$", content, re.M)
    }


def links():
    files = list(ROOT.glob("*.md"))
    for d in ("docs", "research", "portfolio", "examples", "results"):
        files.extend((ROOT / d).rglob("*.md"))
    broken, count = [], 0
    for path in files:
        content = FENCE.sub("", path.read_text(encoding="utf-8"))
        for link in LINK.findall(content):
            dest = urlsplit(link)
            if dest.scheme in ("http", "https", "mailto"):
                continue
            count += 1
            target = (path.parent / unquote(dest.path)).resolve() if dest.path else path
            if (
                not target.is_relative_to(ROOT)
                or not target.exists()
                or (
                    dest.fragment
                    and target.suffix == ".md"
                    and unquote(dest.fragment) not in headings(target)
                )
            ):
                broken.append(f"{path.relative_to(ROOT)} → {link}")
    if broken:
        raise ValueError("Missing local links\n" + "\n".join(broken))
    print(f"{count} local links checked in {len(files)} documents")


def blocks(path, language):
    return [
        body
        for lang, body in FENCE.findall((ROOT / path).read_text(encoding="utf-8"))
        if lang == language
    ]


def run(root, *argv):
    env = {**os.environ, "NO_PROXY": "127.0.0.1,localhost", "HF_HUB_OFFLINE": "1"}
    env.pop("BLINDSPOT_HOME", None)
    return subprocess.run(
        argv, cwd=root, env=env, text=True, check=True, stdout=subprocess.PIPE, timeout=90
    ).stdout


def console(root, *args):
    return run(root, sys.executable, "-m", "blindspot", *args)


def cli_block(root, block):
    for line in block.strip().splitlines():
        words = shlex.split(line)
        if not words:
            continue
        if words[0] != "blindspot" or words[1] in ("benchmark", "dashboard"):
            raise ValueError(f"unexpected program {words[:2]}")
        console(root, *words[1:])


def http_example(root):
    from blindspot.cli import seed_demo
    from blindspot.storage import Store
    from scripts.loopback import server

    store = Store(root / "http-home")
    seed_demo(store)
    console(root, "init", "http-demo")
    requests = []
    with server(store) as url:
        for block in blocks("docs/http.md", "sh"):
            for line in block.replace("\\\n", " ").strip().splitlines():
                args = shlex.split(line.replace("http://127.0.0.1:8765", url))
                if args[0] != "curl" or not args[-1].startswith(url + "/api/"):
                    raise ValueError("only documented local HTTP calls are expected")
                requests.append(run(root, "curl", "--disable", "--noproxy", "*", *args[1:]))
        job = json.loads(requests[-1])["id"]
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            result = json.loads(
                run(root, "curl", "--disable", "--noproxy", "*", "-fsS", f"{url}/api/jobs/{job}")
            )
            if result["state"] in ("failed", "succeeded"):
                break
            time.sleep(0.05)
        assert result["state"] == "succeeded", result
        assert store.snapshot("model-01")["counts"]["errors"] == 62
    with (root / "queue.csv").open(newline="") as rows:
        assert len(list(csv.DictReader(rows))) == 16
    print(f"{len(requests)} HTTP commands and background job checked")


def walkthroughs():
    with TemporaryDirectory() as d:
        root = Path(d)
        # Only the records example needs access to repository data and is read-only.
        count = 0
        for page in (
            "README.md",
            "docs/quickstart.md",
            "docs/api.md",
            "docs/formats.md",
            "results/README.md",
        ):
            for block in blocks(page, "python"):
                run(ROOT if page.startswith("results/") else root, sys.executable, "-c", block)
                count += 1
        console(root, "audit", "--config", "mine.yaml")
        assert json.loads(console(root, "runs", "--json"))[0]["summary"]["confirmation"] == 320
        for page, report in (
            ("docs/cli.md", "study/summary.html"),
            ("docs/quickstart.md", "sensor/audit.html"),
        ):
            examples = [
                block
                for block in blocks(page, "sh")
                if block.lstrip().startswith("blindspot init ")
            ]
            if len(examples) != 1:
                raise ValueError(
                    f"{page}: expected one shell walkthrough starting with 'blindspot init'"
                )
            work = root / Path(page).stem
            work.mkdir()
            cli_block(work, examples[0])
            assert "Axis detector" in (work / report).read_text(encoding="utf-8")
        print(f"{count} Python blocks and two CLI walkthroughs passed")
        http_example(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--walkthroughs", action="store_true", help="run trusted code and localhost curl snippets"
    )
    parser.add_argument("--skip-links", action="store_true", help="only exercise examples")
    args = parser.parse_args()
    if not args.skip_links:
        links()
    if args.walkthroughs:
        walkthroughs()
