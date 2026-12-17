"""Create the benchmark fixtures used by scripts/benchmark.py.

Two fixture sources live under tests/fixtures/ (both gitignored):

* ``camera/`` — selected personal photos copied from the camera folder, each
  with a small downscaled copy. Reviewed by a human before anything is
  committed.
* ``online/`` — text-rich test images downloaded from Wikimedia Commons
  (license plates, signs, traffic-camera footage). Downloads are cached: an
  existing ``original.jpg`` is never re-fetched, and every source's
  title/URL/license/artist is recorded in ``online/sources.json`` for
  attribution. Video sources are fetched in full, and a middle frame is
  extracted with ffmpeg as the reference image.

Each fixture directory contains ``original.jpg`` (full resolution) and
``small.jpg`` (long edge downscaled, JPEG-compressed) so the benchmark can
compare an enhanced small copy against the original.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CAMERA_ROOT = Path("/home/aabl/Nextcloud/Asger/InstantUpload/Camera")
FIXTURE_ROOT = PROJECT_ROOT / "tests" / "fixtures"
CAMERA_FIXTURES = FIXTURE_ROOT / "camera"
ONLINE_FIXTURES = FIXTURE_ROOT / "online"

# (slug, source path relative to the camera root, description)
SELECTED = [
    ("2026-11-14_150855", "2026/11/IMG20261114150855.jpg", "brick hall interior"),
    ("2026-11-14_144428", "2026/11/IMG20261114144428.jpg", "architectural model with text panel"),
    ("2026-11-14_140201", "2026/11/IMG20261114140201.jpg", "botanical porcelain plates"),
    ("2026-10-30_200958", "2026/10/IMG20261030200958.jpg", "night storefront with signs"),
    ("2026-10-15_113327", "2026/10/IMG20261015113327.jpg", "miniature figures on shelves"),
    ("2026-11-07_112247", "2026/11/IMG20261107112247.jpg", "plastic parts on a desk"),
]

# (slug, Wikimedia Commons file title, description)
ONLINE_SOURCES = [
    (
        "uk-plate-di5nty-scene",
        "15 DI5NTY by Andrew Kirkpatrick (15460387655).jpg",
        "UK plate 'DI5NTY' small in a dashcam-style scene",
    ),
    (
        "is-plate-endurskodun",
        "Iceland license plate Endurskoðun.jpg",
        "Icelandic plate close-up with inspection sticker",
    ),
    (
        "us-plate-north-carolina-1928",
        "1928 North Carolina passenger license plate.jpg",
        "Vintage 1928 North Carolina plate",
    ),
    (
        "us-plate-nevada-1931",
        "1931 Nevada passenger license plate.jpg",
        "Rusted 1931 Nevada plate with high-contrast text",
    ),
    (
        "id-plate-ertiga",
        "New Indonesian License Plate for Cars.jpg",
        "Indonesian plate with chrome ERTIGA lettering",
    ),
    (
        "plate-wall",
        "Number plates from around the world (14881799370).jpg",
        "Wall of vintage number plates, dense small text",
    ),
    (
        "sign-quadrilingual",
        "Quadrilingual traffic sign.jpg",
        "Traffic sign with text in four languages",
    ),
    (
        "sign-monmouth-street",
        "Street sign, Monmouth Street, Covent Garden 01.jpg",
        "London street sign photographed in a scene",
    ),
    # Traffic camera *views* — frames captured by enforcement/monitoring
    # cameras (the CSI material), not photos of camera devices.
    (
        "footage-ardot-tornado",
        "Trumann, Arkansa EF3 tornado on ARDOT highway camera.png",
        "Live highway camera view (tornado screenshot)",
    ),
    (
        "footage-ama-tornado",
        "Traffic camera still of an EF2 tornado near Rocky Mountain House on July 18, 2026.png",
        "Traffic camera still (AMA, Alberta)",
    ),
    (
        "footage-manhole-theft",
        "Traffic cameras capture the entire process of manhole cover theft.webm",
        "Street CCTV frame: manhole cover theft (frame extracted with ffmpeg)",
    ),
]

SMALL_LONG_EDGE = 160
SMALL_JPEG_QUALITY = 75
# Download Commons thumbnails instead of full originals: plenty for a
# benchmark reference and far more polite to Wikimedia's rate limits.
# Wikimedia rejects non-standard thumbnail widths (w.wiki/GHai); the
# standard steps are 20, 40, 60, 120, 250, 330, 500, 960, 1280, 1920, 3840.
THUMB_WIDTH = 1280

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "csAI-fixtures/0.1 (local benchmark fixtures, inbound downloads only)"


def make_small(source: Image.Image) -> Image.Image:
    image = ImageOps.exif_transpose(source).convert("RGB")
    image.thumbnail((SMALL_LONG_EDGE, SMALL_LONG_EDGE), Image.Resampling.LANCZOS)
    return image


def fetch(url: str, timeout: int = 60, retries: int = 4) -> bytes:
    """GET with retry/backoff; Wikimedia rate-limits rapid bursts."""
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 503) and attempt < retries - 1:
                wait = 60 * (attempt + 1)
                print(f"    HTTP {exc.code}, retrying in {wait}s…")
                time.sleep(wait)
                continue
            raise
    raise RuntimeError(f"unreachable: {url}")


def resolve_commons_file(title: str) -> dict:
    """Return download info (url, mime, license, artist) for a Commons file.

    Images prefer a 2048px-wide thumbnail URL over the full original; videos
    are returned as the full original file.
    """
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "titles": f"File:{title}",
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata",
            "iiurlwidth": THUMB_WIDTH,
            "format": "json",
        }
    )
    data = json.loads(fetch(f"{COMMONS_API}?{params}", timeout=30))
    pages = data["query"]["pages"]
    page = next(iter(pages.values()))
    info = (page.get("imageinfo") or [None])[0]
    if not info:
        raise SystemExit(f"Commons has no such file: File:{title}")
    meta = info.get("extmetadata", {})
    mime = info.get("mime", "")
    # Video thumbnails on Commons are just poster frames; videos must be
    # fetched in full so a frame can be extracted locally with ffmpeg.
    if mime.startswith("image/") and info.get("thumburl"):
        url = info["thumburl"]
        width = info.get("thumbwidth") or info.get("width")
        height = info.get("thumbheight") or info.get("height")
    else:
        url = info["url"]
        width = info.get("width")
        height = info.get("height")
    return {
        "title": f"File:{title}",
        "url": url,
        "mime": mime,
        "license": meta.get("LicenseShortName", {}).get("value", "unknown"),
        "artist": meta.get("Artist", {}).get("value", "unknown"),
        "size": f"{width}x{height}",
    }


def build_camera_fixture(slug: str, relative: str, description: str) -> None:
    source_path = CAMERA_ROOT / relative
    if not source_path.exists():
        raise SystemExit(f"Missing source image: {source_path}")

    target_dir = CAMERA_FIXTURES / slug
    target_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_path, target_dir / "original.jpg")

    with Image.open(source_path) as source:
        small = make_small(source)
        small.save(target_dir / "small.jpg", format="JPEG", quality=SMALL_JPEG_QUALITY)
        print(f"camera/{slug}: original {source.size} -> small {small.size}  ({description})")


def extract_video_frame(video_path: Path, target: Path) -> None:
    """Extract the middle frame of a video into ``target`` (lossless PNG path)."""
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    duration = float(probe.stdout.strip())
    png_path = target.with_suffix(".png")
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{duration / 2:.3f}",
            "-i", str(video_path),
            "-frames:v", "1",
            str(png_path),
        ],
        check=True,
    )
    with Image.open(png_path) as frame:
        frame.convert("RGB").save(target, format="JPEG", quality=95)
    png_path.unlink()


def build_online_fixture(slug: str, title: str, description: str) -> dict:
    target_dir = ONLINE_FIXTURES / slug
    original_path = target_dir / "original.jpg"

    if original_path.exists() and original_path.stat().st_size > 0:
        with Image.open(original_path) as source:
            size = source.size
        print(f"online/{slug}: cached original {size}  ({description})")
    else:
        info = resolve_commons_file(title)
        target_dir.mkdir(parents=True, exist_ok=True)
        if info["mime"].startswith("video/"):
            suffix = Path(urllib.parse.urlparse(info["url"]).path).suffix or ".bin"
            video_path = target_dir / f"source{suffix}"
            video_path.write_bytes(fetch(info["url"], timeout=300))
            time.sleep(20)  # be polite to Wikimedia between downloads
            extract_video_frame(video_path, original_path)
            print(f"online/{slug}: downloaded {video_path.name}, extracted middle frame  ({description})")
        else:
            original_path.write_bytes(fetch(info["url"]))
            time.sleep(20)  # be polite to Wikimedia between downloads
            print(f"online/{slug}: downloaded {info['size']}  ({description})")

        with Image.open(original_path) as source:
            small = make_small(source)
            small.save(target_dir / "small.jpg", format="JPEG", quality=SMALL_JPEG_QUALITY)
        info["slug"] = slug
        info["description"] = description
        return info

    # Refresh the small copy even when the original was cached.
    with Image.open(original_path) as source:
        small = make_small(source)
        small.save(target_dir / "small.jpg", format="JPEG", quality=SMALL_JPEG_QUALITY)
    return {}


def main() -> None:
    CAMERA_FIXTURES.mkdir(parents=True, exist_ok=True)
    ONLINE_FIXTURES.mkdir(parents=True, exist_ok=True)

    for slug, relative, description in SELECTED:
        build_camera_fixture(slug, relative, description)

    sources = []
    for slug, title, description in ONLINE_SOURCES:
        info = build_online_fixture(slug, title, description)
        if info:
            sources.append(info)

    if sources:
        sources_path = ONLINE_FIXTURES / "sources.json"
        existing = []
        if sources_path.exists():
            existing = json.loads(sources_path.read_text())
        by_slug = {entry["slug"]: entry for entry in existing}
        for entry in sources:
            by_slug[entry["slug"]] = entry
        sources_path.write_text(
            json.dumps([by_slug[s] for s, _, _ in ONLINE_SOURCES if s in by_slug], indent=2) + "\n"
        )

    print(f"Fixtures written to {FIXTURE_ROOT}")


if __name__ == "__main__":
    main()
