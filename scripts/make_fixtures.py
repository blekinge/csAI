"""Create the camera-image benchmark fixtures used by scripts/benchmark.py.

Copies the selected full-resolution originals into the project and creates a
small, basic downscaled copy of each. The selected images are reviewed by a
human before anything is committed; the fixture directory is gitignored.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CAMERA_ROOT = Path("/home/aabl/Nextcloud/Asger/InstantUpload/Camera")
FIXTURE_ROOT = PROJECT_ROOT / "tests" / "fixtures" / "camera"

# (slug, source path relative to the camera root, description)
SELECTED = [
    ("2026-11-14_150855", "2026/11/IMG20261114150855.jpg", "brick hall interior"),
    ("2026-11-14_144428", "2026/11/IMG20261114144428.jpg", "architectural model with text panel"),
    ("2026-11-14_140201", "2026/11/IMG20261114140201.jpg", "botanical porcelain plates"),
    ("2026-10-30_200958", "2026/10/IMG20261030200958.jpg", "night storefront with signs"),
    ("2026-10-15_113327", "2026/10/IMG20261015113327.jpg", "miniature figures on shelves"),
    ("2026-11-07_112247", "2026/11/IMG20261107112247.jpg", "plastic parts on a desk"),
]

SMALL_LONG_EDGE = 160
SMALL_JPEG_QUALITY = 75


def make_small(source: Image.Image) -> Image.Image:
    image = ImageOps.exif_transpose(source).convert("RGB")
    image.thumbnail((SMALL_LONG_EDGE, SMALL_LONG_EDGE), Image.Resampling.LANCZOS)
    return image


def main() -> None:
    for slug, relative, description in SELECTED:
        source_path = CAMERA_ROOT / relative
        if not source_path.exists():
            raise SystemExit(f"Missing source image: {source_path}")

        target_dir = FIXTURE_ROOT / slug
        target_dir.mkdir(parents=True, exist_ok=True)

        # Keep the full-resolution original byte-for-byte.
        shutil.copyfile(source_path, target_dir / "original.jpg")

        with Image.open(source_path) as source:
            small = make_small(source)
            small.save(target_dir / "small.jpg", format="JPEG", quality=SMALL_JPEG_QUALITY)
            print(f"{slug}: original {source.size} -> small {small.size}  ({description})")

    print(f"Fixtures written to {FIXTURE_ROOT}")


if __name__ == "__main__":
    main()