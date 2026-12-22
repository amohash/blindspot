"""Serializable evidence, standalone reports and spreadsheet-safe local queues."""

from __future__ import annotations

import csv
import html
import io
import json
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .core import Batch, Int
from .embeddings import PCA, unit_rows
from .files import atomic_output
from .uncertainty import metrics, reliability, uncertainty

if TYPE_CHECKING:
    from .sdk import Audit

Doc = dict[str, Any]


def _descriptions(batch: Batch, groups: Int, k: int, names: list[str]) -> list[Doc]:
    """Describe categorical associations on discovery rows only, never causal claims."""
    attributes = sorted(
        {key for row in batch.metadata for key in row} - {"id", "image", "input", "label", "path"}
    )
    attrs: dict[str, list[str | None]] = {}
    for field in attributes[:50]:
        values = [None if m.get(field) is None else str(m[field]) for m in batch.metadata]
        distinct = {v for v in values if v is not None}
        if 2 <= len(distinct) <= 20 and all(len(v) <= 80 for v in distinct):
            attrs[field] = values
    attrs["predicted"] = [names[i] for i in batch.predictions]
    descriptions = []
    for group in range(k):
        idx = np.flatnonzero(groups == group)
        candidates: list[Doc] = []
        for key, vals in attrs.items():
            all_rows = Counter(vals)
            subset = Counter(vals[i] for i in idx)
            for value, count in subset.items():
                if value is None or count < 5:
                    continue
                share = count / len(idx)
                baseline = all_rows[value] / len(vals)
                if share > baseline + 0.05:
                    candidates.append(
                        {
                            "field": key,
                            "value": value,
                            "share": share,
                            "baseline": baseline,
                            "difference": share - baseline,
                        }
                    )
        candidates.sort(key=lambda x: (-x["difference"], x["field"], x["value"]))
        name = " · ".join(
            f"{v['field'].replace('_', ' ').capitalize()} {v['value']}" for v in candidates[:2]
        )
        descriptions.append(
            {
                "description": name or f"Feature cluster {group + 1:02d}",
                "associations": candidates[:3],
                "discovery_n": len(idx),
            }
        )
    return descriptions


def build_snapshot(audit: Audit) -> Doc:
    """Produce a JSON-compatible document. All sample-level metrics use confirmation."""
    v, d, raw = audit.confirmation, audit.discovery, audit.raw_confirmation
    y = v.labeled()
    p = v.probabilities
    model = audit.discover_slices()
    membership = model.membership(v.embeddings, p)
    group = membership.argmax(1)
    desc = _descriptions(
        d,
        model.membership(d.embeddings, d.probabilities).argmax(1),
        audit.owner.config.k,
        audit.class_names,
    )
    axes = model.pca_
    if axes is None or axes.dimensions < 2:
        axes = PCA(min(2, d.embeddings.shape[1], len(d) - 1)).fit(unit_rows(d.embeddings))
    projection = axes.transform(unit_rows(v.embeddings))[:, :2]
    if projection.shape[1] == 1:
        projection = np.column_stack((projection, np.zeros(len(v))))
    u = uncertainty(p)
    errors = v.errors
    losses = v.losses
    samples = [
        {
            "id": sid,
            "label": int(y[i]),
            "prediction": int(v.predictions[i]),
            "correct": not bool(errors[i]),
            "confidence": float(p[i].max()),
            "probabilities": p[i].tolist(),
            "entropy": float(u["entropy"][i]),
            "margin": float(u["margin"][i]),
            "loss": float(losses[i]),
            "group": int(group[i]),
            "membership": float(membership[i].max()),
            "x": float(projection[i, 0]),
            "y": float(projection[i, 1]),
            "metadata": dict(v.metadata[i]),
        }
        for i, sid in enumerate(v.ids)
    ]
    slices = []
    for r in audit.evidence:
        idx = np.flatnonzero(group == r.group)
        order = sorted(idx, key=lambda i: (not errors[i], -membership[i, r.group], i))
        slices.append(
            {
                **asdict(r),
                **desc[r.group],
                "examples": [v.ids[i] for i in order[:6]],
                "vs_overall": None if r.error_rate is None else r.error_rate - r.baseline,
            }
        )
    before = metrics(raw.probabilities, y)
    after = metrics(p, y)
    observed = [s for s in slices if s["n"]]
    adequate = [s for s in observed if s["status"] != "insufficient"]
    worst = min((1 - s["error_rate"] for s in adequate), default=None)
    owner = audit.owner
    return {
        "schema": 1,
        "model_name": owner.model_name,
        "dataset_name": owner.dataset_name,
        "task": owner.task,
        "class_names": audit.class_names.copy(),
        "seed": owner.seed,
        "config": asdict(owner.config),
        "counts": {
            "calibration": 0 if audit.calibration is None else len(audit.calibration),
            "discovery": len(d),
            "confirmation": len(v),
            "confirmed": sum(r.confirmed for r in audit.evidence),
            "candidates": len(slices),
            "errors": int(errors.sum()),
        },
        "metrics": {**after, "worst_supported_slice": worst},
        "resources": {"audit_seconds": audit.elapsed_seconds, "process_peak_mib": audit.peak_mib},
        "diagnostics": model.diagnostics(),
        "calibration": {
            "temperature": audit.temperature,
            "fitted": audit.calibration is not None,
            "before": before,
            "after": after,
            "reliability_before": reliability(raw.probabilities, y),
            "reliability_after": reliability(p, y),
        },
        "samples": samples,
        "slices": slices,
        "queue": deepcopy(audit.queue),
        "queue_info": deepcopy(audit.queue_info),
    }


def _cell(value: Any) -> Any:
    if isinstance(value, str) and (
        value.lstrip().startswith(("=", "+", "-", "@")) or value.startswith(("\t", "\r", "\n"))
    ):
        return "'" + value
    return value


def queue_csv(rows: list[Doc]) -> str:
    """No metadata or labels in CSV. Escape text that might be treated as a formula."""
    stream = io.StringIO(newline="")
    fields = ["rank", "id", "group", "prediction", "confidence", "entropy", "membership", "score"]
    writer = csv.writer(stream)
    writer.writerow(fields)
    for row in rows:
        writer.writerow([_cell(row[field]) for field in fields])
    return stream.getvalue()


def _esc(v: Any) -> str:
    return html.escape(str(v), quote=True)


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{100 * value:.1f}%"


def _interval(ci: list[float] | None) -> str:
    return "—" if ci is None else " to ".join(_pct(v) for v in ci)


def _diagram(cal: Doc) -> str:
    lines = [
        '<svg role="img" aria-label="Reliability, confidence horizontally and accuracy vertically" viewBox="0 0 360 260">'
    ]
    for tick in range(5):
        pos = tick * 50
        lines.append(
            f'<path d="M55 {219 - pos}H335" stroke="#dce4e8"/><text x="46" y="{223 - pos}" text-anchor="end">{tick / 4:g}</text>'
        )
        lines.append(f'<text x="{55 + 70 * tick}" y="236" text-anchor="middle">{tick / 4:g}</text>')
    lines.append(
        '<path d="M55 219L335 19" stroke="#83919f" stroke-dasharray="5 5"/><text x="194" y="255" text-anchor="middle">Confidence</text><text transform="translate(13,125) rotate(-90)" text-anchor="middle">Accuracy</text>'
    )
    for field, color in [("before", "#b16c14"), ("after", "#12668d")]:
        points = [
            (55 + 280 * b["confidence"], 219 - 200 * b["accuracy"], b["n"])
            for b in cal["reliability_" + field]
            if b["n"]
        ]
        coords = " ".join(f"{x:.2f},{y:.2f}" for x, y, _ in points)
        lines.append(
            f'<polyline points="{coords}" stroke="{color}" stroke-width="1.6" fill="none"/>'
        )
        for x, y, n in points:
            lines.append(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.5" fill="{color}"><title>{field} · n={n}</title></circle>'
            )
    return "".join(lines) + "</svg>"


def _barplot(rows: list[Doc]) -> str:
    chart = [
        f'<svg viewBox="0 0 370 {len(rows) * 24 + 20}" role="img" aria-label="Confirmation error rate and Wilson intervals">'
    ]
    for i, r in enumerate(rows):
        y = 15 + 24 * i
        color = "#ad4829" if r["status"] == "confirmed" else "#56869a"
        chart.append(f'<text x="3" y="{y + 4}">S{r["group"] + 1:02d}</text>')
        if r["n"]:
            lower, upper = r["ci"]
            chart.append(
                f'<rect x="35" y="{y - 6}" width="{270 * r["error_rate"]:.2f}" height="12" fill="{color}"/><path d="M{35 + 270 * lower} {y}H{35 + 270 * upper}" stroke="#122737" stroke-width="2"/>'
            )
        chart.append(f'<text x="315" y="{y + 4}">{_pct(r["error_rate"])}</text>')
    return "".join(chart) + "</svg>"


def redact_snapshot(doc: Doc) -> Doc:
    """Copy of a snapshot with the sample-level fields removed.

    Removed: the raw sample records and the labeling queue (both carry
    sample IDs and row-level metadata, including input previews), per-slice
    example IDs and metadata associations, and stored-run provenance
    (``run_id``, ``project`` and ``input_sha256``) when present. Slice
    descriptions fall back to the generic cluster name because they are
    built from association values.

    Kept unchanged: aggregate slice metrics, intervals, p-values,
    calibration, configuration and counts — and the model, dataset and
    class names, which can contain user-supplied text, so check those
    before sharing a redacted report. The input document is not mutated.
    """
    redacted = deepcopy(doc)
    redacted["samples"] = []
    redacted["queue"] = []
    for field in ("run_id", "project", "input_sha256"):
        redacted.pop(field, None)
    for row in redacted["slices"]:
        row["examples"] = []
        row["associations"] = []
        row["description"] = f"Feature cluster {row['group'] + 1:02d}"
    redacted["redacted"] = True
    return redacted


def render_html(doc: Doc, redact: bool = False) -> str:
    """Render only escaped input fields. No network, script or remote asset dependencies.

    With ``redact=True`` the report keeps aggregate metrics, intervals,
    calibration and figures but omits sample IDs, metadata associations and
    raw sample records (see :func:`redact_snapshot`).
    """
    if redact:
        doc = redact_snapshot(doc)
    m, c, cal, cfg = doc["metrics"], doc["counts"], doc["calibration"], doc["config"]
    ordered = sorted(doc["slices"], key=lambda r: -(r["error_rate"] or 0))
    records = []
    for r in ordered:
        cells = (
            f"S{r['group'] + 1:02d} · {r['description']}",
            f"{r['errors']}/{r['n']}",
            _pct(r["error_rate"]),
            _interval(r["ci"]),
            _pct(r["difference"]),
            _interval(r["difference_ci"]),
            f"{r['adjusted_p']:.3g}",
            r["status"],
        )
        records.append("<tr>" + "".join(f"<td>{_esc(cell)}</td>" for cell in cells) + "</tr>")
    metadata = {
        k: doc[k]
        for k in (
            "schema",
            "task",
            "seed",
            "config",
            "counts",
            "resources",
            "class_names",
            "queue_info",
        )
    }
    meta = _esc(json.dumps(metadata, indent=2, ensure_ascii=False))
    state = (
        "Fitted on separate labeled data" if cal["fitted"] else "No calibration partition supplied"
    )
    scored = "".join(
        f"<tr><td>{key.upper()}</td><td>{cal['before'][key]:.5f}</td><td>{cal['after'][key]:.5f}</td></tr>"
        for key in ("ece", "brier", "nll")
    )
    warning = (
        "The mixture stopped at its iteration limit."
        if doc["diagnostics"]["converged"] is False
        else ""
    )
    examples = "".join(
        f"<li>S{r['group'] + 1:02d} · {_esc(', '.join(r['examples']))}</li>"
        for r in ordered
        if r["examples"]
    )
    if redact:
        examples_section = (
            "<h2>Example IDs to review</h2><p>Redacted export: sample IDs, metadata "
            "associations and raw sample records are omitted. Aggregate slice "
            "metrics, intervals and calibration are unchanged.</p>\n"
        )
    else:
        examples_section = (
            "<h2>Example IDs to review</h2><p>Errors first, then highest membership. "
            f"Inspect source records locally.</p><ul>{examples}</ul>\n"
        )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Blindspot · {_esc(doc["model_name"])}</title>
<style>
*{{box-sizing:border-box}}body{{margin:40px auto;padding:0 24px 56px;max-width:1120px;color:#183143;font:15px/1.55 system-ui,sans-serif}}header{{border-top:4px solid #12668d;padding-top:20px}}h1{{font-size:34px;line-height:1.14;margin:12px 0}}h2{{font-size:21px;margin:32px 0 12px}}h3{{font-size:15px}}p{{max-width:85ch}}small,header b{{letter-spacing:.08em;text-transform:uppercase;color:#346378}}.figures,.stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,290px),1fr));gap:24px}}.stats{{grid-template-columns:repeat(auto-fit,minmax(165px,1fr));border-block:1px solid #c9d7de;padding:18px 0}}strong{{display:block;font:600 28px system-ui}}svg{{width:100%;max-height:320px;font:11px system-ui;fill:#183143}}table{{font-variant-numeric:tabular-nums;width:100%;border-collapse:collapse;font-size:13px}}th,td{{text-align:left;border-bottom:1px solid #d7e1e5;padding:10px 6px}}th{{background:#eef4f5}}pre{{font-size:12px;white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f7f8;padding:16px}}.scroll{{overflow:auto}}li{{overflow-wrap:anywhere}}@media print{{body{{margin:0;font-size:11px}}table{{font-size:10px}}tr,svg,.figures{{break-inside:avoid}}h2{{break-after:avoid}}.scroll{{overflow:visible}}}}
</style></head><body><header><b>Blindspot / Classification audit</b>
<h1>{_esc(doc["model_name"])}</h1><p>{_esc(doc["dataset_name"])} · {_esc(doc["task"].replace("_", " "))} · seed {doc["seed"]}</p></header>
<div class="stats"><div>Confirmation rows<strong>{c["confirmation"]:,}</strong></div><div>Accuracy<strong>{_pct(m["accuracy"])}</strong></div><div>Worst supported slice<strong>{_pct(m["worst_supported_slice"])}</strong></div><div>Confirmed slices<strong>{c["confirmed"]} of {c["candidates"]}</strong></div></div>
<h2>Which failures transferred?</h2><p>All {c["candidates"]} candidate slices were frozen on {c["discovery"]:,} discovery rows. The table uses {c["confirmation"]:,} separate confirmation rows with {c["errors"]} errors. Descriptions summarize overrepresented values on discovery rows. {warning}</p>
<div class="scroll"><table><thead><tr><th>Slice association</th><th>Errors / n</th><th>Error</th><th>95% Wilson</th><th>Excess vs rest</th><th>95% bootstrap</th><th>Holm p</th><th>Decision</th></tr></thead><tbody>{"".join(records)}</tbody></table></div>
<div class="figures"><section><h2>Error by slice</h2>{_barplot(ordered)}<p>Orange shows confirmed groups. Lines give marginal Wilson intervals.</p></section><section><h2>Reliability</h2>{_diagram(cal)}<p>Orange before scaling, blue afterward. The diagonal indicates perfect calibration. Empty bins are omitted.</p></section></div>
<h2>Probability quality</h2><p>{state}. Temperature {cal["temperature"]:.4g} with {c["calibration"]} calibration rows. These scores use confirmation labels.</p>
<table><thead><tr><th>Metric</th><th>Before</th><th>After</th></tr></thead><tbody>{scored}</tbody></table>
<h2>How to interpret this audit</h2><p>Method {_esc(doc["diagnostics"]["method"])} uses {_esc(doc["diagnostics"]["dimensions"])} embedding coordinates. Each candidate is compared to its disjoint complement by a one-sided Fisher test with Holm correction at α = {cfg["alpha"]}. Both sides require {cfg["min_support"]} samples. Unsupported candidates count as p = 1. The error contrast uses {cfg["bootstrap"]:,} within-arm bootstrap draws.</p>
<p>Intervals are marginal. Repeated searches, duplicate examples, clustered observations or shifted populations can invalidate inference. The lowest supported slice is a descriptive minimum. A confirmed association does not establish causation, fairness, safety or future improvement.</p>
{examples_section}<h2>Reproduction settings</h2><pre>{meta}</pre></body></html>"""


def export_report(doc: Doc, path: Path, redact: bool = False) -> Path:
    """Write an HTML or JSON report; ``redact=True`` strips sample-level data."""
    if path.suffix == ".html":
        text = render_html(doc, redact=redact)
    elif path.suffix == ".json":
        if redact:
            doc = redact_snapshot(doc)
        text = json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False)
    else:
        raise ValueError("use .html or .json for report export")
    with atomic_output(path) as output:
        output.write(text.encode("utf-8"))
    return path
