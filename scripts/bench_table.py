"""The cells of the fixed benchmark and the table of their results (bench_suite.py)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

CELLS = Path(__file__).resolve().parent / "bench_cells.tsv"
SHOWN = {
    "fscore_0.05mm_visible": "F.05v", "fscore_0.1mm_visible": "F.1v", "relief_corr": "relief",
    "fine_corr": "fine", "fine_corr_aligned": "fine", "psnr_aligned": "PSNRa",
    "lpips_aligned": "LPIPSa", "lpips_vgg": "LPIPSvgg", "psnr": "PSNR", "ssim": "SSIM",
    "lpips": "LPIPS", "albedo_psnr_scaled": "albedo", "dtu_standard_mm": "DTU mm",
    "tnt_fscore": "F", "roughness_mae": "rough",
}  # fmt: skip


def cell_dir(runs: Path, cell: dict) -> Path:
    return runs / cell["test"] / cell["scene"] / f"{cell['method']}-s{cell['seed']}"


def read_cells(path: Path = CELLS) -> list[dict]:
    with path.open(newline="") as f:
        rows = (line for line in f if not line.startswith("#"))
        return list(csv.DictReader(rows, delimiter="\t"))


def selected(cell: dict, only: list[str] | None) -> bool:
    """Whether CELL matches one of ONLY, each `test[/scene[/method[/seed]]]` with `*` for any;
    without ONLY, whether it belongs to the core stage."""
    if not only:
        return cell["state"] == "core"
    keys = (cell["test"], cell["scene"], cell["method"], cell["seed"])
    return any(
        all(p in ("*", k) for p, k in zip(spec.split("/"), keys, strict=False)) for spec in only
    )


def read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def scores(run: Path) -> dict:
    """The table's numbers from whatever scorer wrote under RUN; the full ones stay in its files."""
    out: dict = {}
    for path in sorted(run.glob("**/score/*.json")):
        data = json.loads(path.read_text())
        if path.name == "metrics.json":
            for section in ("geometry", "images", "materials"):
                out |= {k: v for k, v in (data.get(section) or {}).items() if k in SHOWN}
        elif path.name == "scores.json":
            # DTU (dtu_score.py) keeps one object per protocol, the T&T hook flat numbers.
            if "standard" in data:
                out["dtu_standard_mm"] = data["standard"]["overall"]
            if "fscore" in data:
                out["tnt_fscore"] = data["fscore"]
    return out


def summary(cells: list[dict], runs: Path) -> str:
    """The image and options each method's cells used, a Markdown table of every cell with
    status, headline scores, exported size, GPU minutes and memory, then the failures."""
    records = [read_json(cell_dir(runs, cell) / "cell.json") for cell in cells]
    used: dict[str, set[str]] = {}
    for cell, record in zip(cells, records, strict=True):
        if record:
            column = f"{record.get('image') or 'this machine'}, `{record.get('options', '')}`"
            used.setdefault(cell["method"], set()).add(column)
    lines = [f"- {method}: {'; '.join(sorted(used[method]))}" for method in used]
    head = ("test", "scene", "method", "seed", "status", "MB", "min", "GiB", "scores")
    failures = []
    lines += ["", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for cell, record in zip(cells, records, strict=True):
        values = record.get("scores", {})
        row = [cell["test"], cell["scene"], cell["method"], cell["seed"]]
        row += [
            record.get("status", cell["state"]),
            f"{record['export_bytes'] / 1e6:.1f}" if record.get("export_bytes") else "",
            f"{record['seconds'] / 60:.1f}" if "seconds" in record else "",
            f"{record['peak_mib'] / 1024:.1f}" if record.get("peak_mib") else "",
            " ".join(f"{SHOWN[k]} {values[k]:.3f}" for k in SHOWN if values.get(k) is not None),
        ]
        lines.append("| " + " | ".join(row) + " |")
        if record.get("status") == "failed":
            failures.append(f"- {'/'.join(row[:4])}: {record.get('error', '')}")
    ran = sum(bool(record) for record in records)
    lines += ["", f"Failures: {len(failures)} of {ran} cells run.", *failures]
    return "\n".join(lines) + "\n"
