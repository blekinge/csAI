"""Create the traffic-camera fixtures used to validate the pipeline.

Fixtures live under ``tests/fixtures/online/`` — mostly gitignored, except
three public-domain frames (no people, no readable plates) whose directories
ship to the repo — and are traffic-camera footage frames: stills captured by
highway/street CCTV and enforcement cameras (the CSI material), not photos
of camera devices, plus a few weather-genre traffic photos kept as
degradation controls. Downloads are cached: an existing ``original.jpg`` is
never re-fetched, and every source's title/URL/license/artist is recorded in
a per-directory ``source.json``, so attribution travels with the image and
cached rebuilds can reuse it without hitting the API. Video sources are
fetched in full, and a middle frame is extracted with ffmpeg as the
reference image.
Sources outside Commons (personal blogs, Flickr) live in
``EXTERNAL_SOURCES``; their licenses are recorded verbatim — some unknown —
so they stay local test material and are never redistributed.

Each fixture directory contains ``original.jpg`` (full resolution) and
``small.jpg`` (long edge downscaled, JPEG-compressed) — the small copy is
what gets uploaded, so an enhanced result can be compared against the
original.
"""

from __future__ import annotations

import html
import json
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_ROOT = PROJECT_ROOT / "tests" / "fixtures"
ONLINE_FIXTURES = FIXTURE_ROOT / "online"

# (slug, Wikimedia Commons file title, description) — traffic camera views.
ONLINE_SOURCES = [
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
    (
        "footage-flood-ridot",
        "July 10, 2023 Rhode Island flooding traffic camera.png",
        "Flooded underpass from a RIDOT traffic camera (rain on the lens)",
    ),
    (
        "footage-night-intersection",
        "Mackenzie Shirilla car.png",
        "Night intersection from an ODOT road camera (timestamp overlay)",
    ),
    (
        "footage-cosplayers-cctv",
        "Deadlock cosplayers outside Valve.webm",
        "City of Bellevue security camera: pedestrians at an intersection (middle frame via ffmpeg)",
    ),
    (
        "footage-birmingham-tornado",
        "2011 Birmingham tornado Traffic Camera still.jpg",
        "Heavily degraded highway storm still (Birmingham, April 2011)",
    ),
    (
        "footage-melbourne-peak",
        "Peak hour traffic in melbourne.jpg",
        "Peak-hour freeway congestion with roadworks, Melbourne (Commons photo, not a camera frame)",
    ),
    (
        "footage-anawrahta-traffic",
        "Anawrahta road traffic.jpg",
        "Elevated view of dense Anawrahta Road traffic, Yangon (Commons photo, not a camera frame)",
    ),
    (
        "footage-intersection-aerial",
        "Intersection 4way overview.jpg",
        "Overhead view of a four-way intersection with buses and pedestrians (Commons photo, not a camera frame)",
    ),
]

# (slug, direct image URL, description, license, artist) — sources outside
# Commons whose license cannot be resolved through the Commons API.
# Provenance is recorded verbatim in each fixture's source.json;
# unknown-license entries are local test material only and must never be
# redistributed.
EXTERNAL_SOURCES = [
    (
        "footage-winter-traffic",
        "https://external-content.duckduckgo.com/iu/?u=https%3A%2F%2F2.bp.blogspot.com%2F-KSjG99TpWLQ%2FUryNiu7Y5QI%2FAAAAAAAAApI%2FRv1WIt10CrQ%2Fs1600%2FWinter%2BTraffic.jpg&f=1&nofb=1",
        "Winter traffic in heavy snow (original: blogspot -KSjG99TpWLQ; direct blogspot access "
        "blocked from this network, fetched via DDG image proxy; camera origin unverified)",
        "unknown (personal blog; local test use only)",
        "unknown (blogspot -KSjG99TpWLQ)",
    ),
    (
        "footage-rainy-freeway-i5",
        "https://live.staticflickr.com/8222/28249043333_3c0e256a00_b.jpg",
        "Rainy I-5 traffic near Seattle (Flickr photo, not a camera frame)",
        "CC BY-SA 2.0",
        "SounderBruce (https://www.flickr.com/photos/sounderbruce/28249043333/)",
    ),
    (
        "footage-city-traffic-pdp",
        "https://www.publicdomainpictures.net/pictures/10000/velka/2178-1267098985cGp5.jpg",
        "City Traffic: dense multi-lane urban arterial with taxis (publicdomainpictures.net photo, "
        "not a camera frame; viewing page is Cloudflare-walled, image CDN is not)",
        "CC0 1.0 (publicdomainpictures.net)",
        "Scott Meltzer (https://www.publicdomainpictures.net/en/view-image.php?image=5605&picture=city-traffic)",
    ),
]

SMALL_LONG_EDGE = 160
SMALL_JPEG_QUALITY = 75
# Download Commons thumbnails instead of full originals: plenty for a
# comparison reference and far more polite to Wikimedia's rate limits.
# Wikimedia rejects non-standard thumbnail widths (w.wiki/GHai); the
# standard steps are 20, 40, 60, 120, 250, 330, 500, 960, 1280, 1920, 3840.
THUMB_WIDTH = 1280

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "csAI-fixtures/0.1 (local test fixtures, inbound downloads only)"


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


def _plain_text(value: str) -> str:
    """Collapse HTML-laden metadata; Commons Artist fields often carry tables."""
    text = re.sub(r"<[^>]+>", " ", html.unescape(value))
    return re.sub(r"\s+", " ", text).strip() or "unknown"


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
        "artist": _plain_text(meta.get("Artist", {}).get("value", "unknown")),
        "size": f"{width}x{height}",
    }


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


def build_external_fixture(
    slug: str, url: str, description: str, license_: str, artist: str
) -> dict:
    """Fetch a direct-URL image and record its provenance verbatim."""
    target_dir = ONLINE_FIXTURES / slug
    original_path = target_dir / "original.jpg"

    if original_path.exists() and original_path.stat().st_size > 0:
        print(f"online/{slug}: cached original  ({description})")
    else:
        target_dir.mkdir(parents=True, exist_ok=True)
        original_path.write_bytes(fetch(url, timeout=120))
        print(f"online/{slug}: downloaded  ({description})")

    with Image.open(original_path) as source:
        width, height = source.size
        small = make_small(source)
        small.save(target_dir / "small.jpg", format="JPEG", quality=SMALL_JPEG_QUALITY)
    return {
        "title": Path(urllib.parse.urlparse(url).path).name,
        "url": url,
        "mime": "image/jpeg",
        "license": license_,
        "artist": artist,
        "size": f"{width}x{height}",
        "slug": slug,
        "description": description,
    }


def write_source_record(target_dir: Path, record: dict) -> None:
    """Drop the attribution record next to the images it describes."""
    (target_dir / "source.json").write_text(json.dumps(record, indent=2) + "\n")


def read_source_record(target_dir: Path) -> dict | None:
    """The fixture's own attribution record, for cached rebuilds."""
    path = target_dir / "source.json"
    if path.exists():
        return json.loads(path.read_text())
    return None


def main() -> None:
    ONLINE_FIXTURES.mkdir(parents=True, exist_ok=True)

    for slug, title, description in ONLINE_SOURCES:
        target_dir = ONLINE_FIXTURES / slug
        info = build_online_fixture(slug, title, description)
        # Cached builds return no fresh record; reuse the fixture's own.
        record = info or read_source_record(target_dir)
        if record:
            write_source_record(target_dir, record)
    for slug, url, description, license_, artist in EXTERNAL_SOURCES:
        target_dir = ONLINE_FIXTURES / slug
        record = build_external_fixture(slug, url, description, license_, artist)
        write_source_record(target_dir, record)

    print(f"Fixtures written to {FIXTURE_ROOT}")


if __name__ == "__main__":
    main()
