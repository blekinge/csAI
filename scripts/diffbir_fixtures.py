"""Create synthetic plate fixtures for the DiffBIR experiment.

Unlike ``make_fixtures.py`` (real traffic-camera frames, personal and
gitignored), these are drawn in code: nothing leaves the machine and nothing
here is personal. They exercise the pipeline shapes csAI cares about:

* ``tiny``    — a 96x24 plate crop degraded to 48x12, the extreme case where
  a distant camera leaves almost nothing; fed to DiffBIR as a 4x SR task.
* ``plate``   — a 400x100 plate degraded to 100x25, the realistic case;
  ``diffbir_stage1.py`` re-upscales it with Real-ESRGAN before DiffBIR
  refines it (the two-stage shape csAI integrates).

Outputs live under ``benchmarks/results/diffbir/`` (gitignored).
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_ROOT = PROJECT_ROOT / "benchmarks" / "results" / "diffbir"


def _font(size: int) -> ImageFont.ImageFont:
    """A real bold face at a usable size; PIL's default font is ~11 px and
    would leave the plate blank, which makes every experiment meaningless."""
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def _plate(width: int, height: int, text: str = "YZ 78 901") -> Image.Image:
    plate = Image.new("RGB", (width, height), (235, 235, 230))
    draw = ImageDraw.Draw(plate)
    draw.rectangle([4, 4, width - 5, height - 5], outline=(30, 30, 35), width=4)
    font = _font(int(height * 0.55))
    box = draw.textbbox((0, 0), text, font=font)
    draw.text(
        ((width - (box[2] - box[0])) // 2, (height - (box[3] - box[1])) // 2 - box[1]),
        text,
        fill=(15, 15, 20),
        font=font,
    )
    return plate


def main() -> None:
    tiny_dir = FIXTURE_ROOT / "tiny"
    plate_dir = FIXTURE_ROOT / "plate"
    tiny_dir.mkdir(parents=True, exist_ok=True)
    plate_dir.mkdir(parents=True, exist_ok=True)

    tiny = _plate(96, 24)
    tiny.save(tiny_dir / "clean.png")
    deg = tiny.filter(ImageFilter.GaussianBlur(0.6)).resize(
        (48, 12), Image.Resampling.BICUBIC
    )
    deg.save(tiny_dir / "degraded.jpg", quality=45)

    big = _plate(400, 100)
    big.save(plate_dir / "clean.png")
    deg2 = big.filter(ImageFilter.GaussianBlur(1.2)).resize(
        (100, 25), Image.Resampling.BICUBIC
    )
    deg2.save(plate_dir / "degraded.jpg", quality=40)

    print(f"tiny:    {tiny_dir} (degraded {deg.size})")
    print(f"plate:   {plate_dir} (degraded {deg2.size}, clean {big.size})")


if __name__ == "__main__":
    main()
