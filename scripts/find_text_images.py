"""Find text-heavy images in a folder using OCR.

Scans every JPEG under the given root (recursively), runs RapidOCR on a
downscaled copy of each image, and appends one JSON line per image to the
results file. The scan is resumable: images already recorded in the results
file are skipped on a later run.

Usage:
    uv run python scripts/find_text_images.py
    uv run python scripts/find_text_images.py --root /some/folder --out /tmp/scan.jsonl
    uv run python scripts/find_text_images.py --limit 40 --workers 4   # quick test

The results file is a JSONL stream; each line describes one image with the
recognized text lines and confidences so candidates can be ranked afterwards.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = Path("/home/aabl/Nextcloud/Asger/InstantUpload/Camera")
DEFAULT_OUT = PROJECT_ROOT / "benchmarks" / "text_scan.jsonl"

MAX_SIDE = 1280
IMAGE_SUFFIXES = {".jpg", ".jpeg"}

_engine = None


def get_engine():
    global _engine
    if _engine is None:
        from rapidocr_onnxruntime import RapidOCR

        _engine = RapidOCR()
    return _engine


def scan_one(path_str: str) -> dict:
    path = Path(path_str)
    record: dict = {"path": str(path)}
    started = time.perf_counter()
    try:
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
        record["width"], record["height"] = image.size

        import numpy as np

        rgb = np.asarray(image)
        result, _ = get_engine()(rgb[:, :, ::-1])

        lines = []
        if result:
            for item in result:
                lines.append({"text": str(item[1]), "conf": round(float(item[2]), 3)})

        chars = sum(len(line["text"]) for line in lines)
        confs = [line["conf"] for line in lines]
        record.update(
            {
                "lines": lines,
                "n_lines": len(lines),
                "chars": chars,
                "mean_conf": round(sum(confs) / len(confs), 3) if confs else 0.0,
                "max_conf": round(max(confs), 3) if confs else 0.0,
            }
        )
    except Exception as exc:  # noqa: BLE001 - keep the scan alive on bad files
        record["error"] = f"{type(exc).__name__}: {exc}"

    record["elapsed_ms"] = round((time.perf_counter() - started) * 1000)
    return record


def already_scanned(out_path: Path) -> set[str]:
    done: set[str] = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                done.add(json.loads(line)["path"])
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def collect_images(root: Path) -> list[Path]:
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="scan at most N images (0 = all)")
    args = parser.parse_args()

    images = collect_images(args.root)
    done = already_scanned(args.out)
    pending = [path for path in images if str(path) not in done]
    if args.limit:
        pending = pending[: args.limit]

    print(f"{len(images)} images under {args.root}; {len(pending)} to scan ({len(done)} already done)")
    if not pending:
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    completed = 0
    with args.out.open("a") as sink, ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(scan_one, str(path)): path for path in pending}
        for future in as_completed(futures):
            record = future.result()
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
            sink.flush()
            completed += 1
            if completed % 50 == 0 or completed == len(pending):
                rate = completed / max(time.perf_counter() - started, 1e-9)
                eta_min = (len(pending) - completed) / rate / 60 if rate else 0
                print(f"  {completed}/{len(pending)} scanned ({rate:.1f} img/s, ETA {eta_min:.0f} min)")

    # Print the most text-rich images found in this scan.
    records = [json.loads(line) for line in args.out.read_text().splitlines() if line.strip()]
    with_text = [r for r in records if r.get("n_lines", 0) > 0 and "error" not in r]
    with_text.sort(key=lambda r: (r["n_lines"], r["mean_conf"]), reverse=True)
    print(f"\n{len(with_text)} of {len(records)} scanned images contain recognized text. Top 25:")
    for record in with_text[:25]:
        texts = " | ".join(line["text"] for line in record["lines"][:4])
        print(
            f"  {record['path']}  lines={record['n_lines']} chars={record['chars']} "
            f"conf={record['mean_conf']:.2f}  {texts[:80]}"
        )


if __name__ == "__main__":
    main()
