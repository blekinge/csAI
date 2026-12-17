"""Set up the external DiffBIR install that csAI's enhancement pipeline needs.

Everything DiffBIR-specific lives outside the csAI repo (see the README
postscript): the clone, its venv, two small patches for modern torch and
~6.4 GiB of weights. This script does all of it in one idempotent run:

    uv run python scripts/setup_diffbir.py

The target directory resolves like src/csai/diffbir.py does: --diffbir-dir,
else $CSAI_DIFFBIR, else ~/.local/share/csai/diffbir.

Steps (each one skips when already done):

  1. clone    XPixelGroup/DiffBIR, checked out at the v2.1.0 release (the
              recorded SHA, so a moved tag cannot change what you get);
              an existing checkout that drifted from the pin is fetched
              and moved back in place
  2. venv     uv when available (Python 3.12, as proven), else python -m venv
  3. deps     the slim torch stack the worker imports — captioner=none means
              no llava/transformers, and there is no gradio UI or training
              tooling, so upstream's full requirements.txt is not needed
  4. patches  torch.Tuple annotation -> tuple; weights_only=False on the
              SD checkpoint load (both required by torch >= 2.6)
  5. weights  DiffBIR_v2.1.pt, the Real-ESRGAN-degradation SwinIR cleaner
              and the SD2.1 zsnr base — checksum-verified, re-run resumes
  6. verify   import check under the venv python; DiffBIR's known import
              notices (optional captioner deps, absent by design) are
              labelled as expected instead of reading like failures

GPU: when nvidia-smi is present the CUDA 12.8 torch wheels are installed;
without it the CPU wheels are (smaller, but generative passes then take
hours instead of seconds — the worker still runs, just slowly).
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from csai.diffbir import diffbir_dir

REPO_URL = "https://github.com/XPixelGroup/DiffBIR.git"
# The v2.1.0 release — the one the DiffBIR_v2.1 weights below belong to.
# Checkouts use the recorded SHA rather than the tag name, so a moved or
# deleted tag cannot change what a fresh install gets; the idempotency check
# and the patch guards all compare against this SHA. (The two patches were
# originally verified against 5c2d6c1, main's HEAD at the time, six commits
# ahead of the tag — that delta is README/training/tooling only, and both
# patched files are byte-identical at the two revisions.) A newer DiffBIR
# may work, but the patches check for exact context and will refuse to
# guess on drift.
PINNED_TAG = "v2.1.0"
PINNED_COMMIT = "c084fc51611fc26ab1b187dd58267b92c5286e86"

PYTHON_VERSION = "3.12"
TORCH = "2.11.0+cu128"
TORCHVISION = "0.26.0+cu128"
TORCH_CPU = "2.11.0+cpu"
TORCHVISION_CPU = "0.26.0+cpu"
CUDA_INDEX = "https://download.pytorch.org/whl/cu128"
CPU_INDEX = "https://download.pytorch.org/whl/cpu"

# Everything the worker's `from diffbir.inference import BIDInferenceLoop`
# path needs, mirroring the known-good venv (transitives resolve themselves).
DEPENDENCIES = [
    "numpy",
    "opencv-python",
    "scipy",
    "omegaconf",
    "accelerate",
    "einops",
    "timm",
    "torchsde",
    "facexlib",
    "pyyaml",
    "tqdm",
    "pillow",
    "ftfy",
    "regex",
    # diffbir/inference/__init__.py imports every loop eagerly; loop.py and
    # unaligned_bfr_loop.py need pandas even though the BID path never uses it.
    "pandas",
]
IMPORT_CHECK = (
    "import torch, torchvision, cv2, scipy, omegaconf, accelerate, einops, "
    "timm, torchsde, facexlib, yaml, tqdm, PIL, ftfy, regex, pandas"
)

# (url, sha256, size in bytes) — URLs from the repo's own
# diffbir/inference/pretrained_models.py; checksums measured on the
# known-good install.
WEIGHTS = {
    "DiffBIR_v2.1.pt": (
        "https://huggingface.co/lxq007/DiffBIR-v2/resolve/main/DiffBIR_v2.1.pt",
        "49477de737be9028ac2d9352cf45633324a0090afde57a7aa358321dd6a1de53",
        1_452_744_042,
    ),
    "realesrgan_s4_swinir_100k.pth": (
        "https://huggingface.co/lxq007/DiffBIR-v2/resolve/main/realesrgan_s4_swinir_100k.pth",
        "577b8f84815d324e5ee17ef3c85d8bc9b7ebd05b20a6d61a5452b66e7e24dcaf",
        90_208_287,
    ),
    "sd2.1-base-zsnr-laionaes5.ckpt": (
        "https://huggingface.co/lxq007/DiffBIR-v2/resolve/main/sd2.1-base-zsnr-laionaes5.ckpt",
        "30bdda1968c2dae28ff23b2b44b0f2a87058d76eea5fc4eadfa3448e40e85cf9",
        5_160_249_169,
    ),
}

# (file, old text, new text) — applied verbatim; a file that contains
# neither variant means the clone drifted and the patches would be guesses.
PATCHES = [
    (
        "diffbir/sampler/edm_sampler.py",
        "x_size: torch.Tuple[int],",
        "x_size: tuple[int, ...],",
    ),
    (
        "diffbir/utils/common.py",
        'sd = torch.load(sd_path, map_location="cpu")',
        'sd = torch.load(sd_path, map_location="cpu", weights_only=False)',
    ),
]

CHUNK = 4 * 1024 * 1024
PROGRESS_EVERY = 200 * 1024 * 1024


def run(cmd: list[str], cwd: Path | None = None) -> None:
    """Run a setup command with its output visible; exit politely on failure."""
    printable = " ".join(str(c) for c in cmd)
    try:
        subprocess.run(cmd, cwd=cwd, check=True)
    except FileNotFoundError:
        sys.exit(f"setup failed: command not found: {printable}")
    except subprocess.CalledProcessError as exc:
        sys.exit(f"setup failed: {printable}\n(exit {exc.returncode})")


def venv_python(repo: Path) -> Path:
    return repo / ".venv" / "bin" / "python"


def has_gpu() -> bool:
    return shutil.which("nvidia-smi") is not None


def _head_commit(repo: Path) -> str:
    """The checkout's commit; "" when the repo cannot answer (unborn HEAD, damage)."""
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def _repair_clone(repo: Path) -> None:
    """Move an existing checkout onto the pinned commit, in place.

    Both patched files are identical at the pin and at the revisions
    people actually have lying around (the old pin was six commits of
    README/tooling ahead), so patches applied to a drifted checkout carry
    across the move; the patch step re-verifies that right after.
    Anything git refuses to move past is reported, never guessed at.
    """
    head = _head_commit(repo)
    where = f"{head[:7]}" if head else "an unusable state"
    print(f"[clone] checkout is at {where}, not the pinned {PINNED_COMMIT[:7]} "
          f"({PINNED_TAG}) — repairing in place")
    run(["git", "fetch", "--tags", "origin"], cwd=repo)
    reachable = subprocess.run(
        ["git", "cat-file", "-e", PINNED_COMMIT + "^{commit}"],
        cwd=repo, capture_output=True,
    ).returncode == 0
    if not reachable:
        sys.exit(f"setup failed: {PINNED_COMMIT[:7]} is not in this clone even after "
                 f"fetching; remove {repo} and re-run for a fresh install")
    try:
        subprocess.run(["git", "checkout", "--detach", PINNED_COMMIT], cwd=repo, check=True)
    except subprocess.CalledProcessError:
        sys.exit(f"setup failed: could not check out {PINNED_COMMIT[:7]} — local "
                 f"changes probably conflict with it. Remove {repo} and re-run for a "
                 "fresh install, or resolve the changes by hand.")
    print(f"[clone] repaired: now at {PINNED_COMMIT[:7]} ({PINNED_TAG})")


def step_clone(repo: Path) -> None:
    if (repo / ".git").exists():
        if _head_commit(repo) == PINNED_COMMIT:
            print(f"[clone] already at {PINNED_COMMIT[:7]} ({PINNED_TAG})")
            return
        _repair_clone(repo)
        return
    if (repo / "diffbir").is_dir():
        print("[clone] a DiffBIR tree is already here but is not a git clone; leaving it alone")
        return
    if repo.is_dir() and any(repo.iterdir()):
        sys.exit(f"setup failed: {repo} exists but is neither a git clone nor a "
                 "DiffBIR tree — remove it (or point --diffbir-dir elsewhere) and re-run")
    if shutil.which("git") is None:
        sys.exit("setup failed: git is required to clone DiffBIR")
    print(f"[clone] {REPO_URL} @ {PINNED_TAG} ({PINNED_COMMIT[:7]}) -> {repo}")
    repo.parent.mkdir(parents=True, exist_ok=True)
    run(["git", "clone", REPO_URL, str(repo)])
    run(["git", "checkout", "--detach", PINNED_COMMIT], cwd=repo)


def step_venv(repo: Path) -> None:
    if venv_python(repo).exists():
        print("[venv] already present")
        return
    print(f"[venv] creating .venv (Python {PYTHON_VERSION})")
    if shutil.which("uv") is not None:
        try:
            run(["uv", "venv", "--python", PYTHON_VERSION, ".venv"], cwd=repo)
            return
        except SystemExit:
            print("[venv] uv venv failed; falling back to python -m venv")
    run([sys.executable, "-m", "venv", ".venv"], cwd=repo)


def step_deps(repo: Path) -> None:
    python = venv_python(repo)
    probe = subprocess.run([str(python), "-c", IMPORT_CHECK], cwd=repo, capture_output=True)
    if probe.returncode == 0:
        print("[deps] the torch stack already imports cleanly; skipping install")
        return
    gpu = has_gpu()
    torch_version = TORCH if gpu else TORCH_CPU
    torchvision_version = TORCHVISION if gpu else TORCHVISION_CPU
    index = CUDA_INDEX if gpu else CPU_INDEX
    if not gpu:
        print("[deps] warning: no nvidia-smi; installing CPU torch wheels "
              "(generative passes will be very slow without a GPU)")
    print(f"[deps] installing torch {torch_version} from {index}")
    installer = ["uv", "pip", "install", "--python", str(python)] if shutil.which("uv") else [str(python), "-m", "pip", "install"]
    run([*installer, f"torch=={torch_version}", f"torchvision=={torchvision_version}",
         "--extra-index-url", index], cwd=repo)
    print(f"[deps] installing {len(DEPENDENCIES)} support packages")
    run([*installer, *DEPENDENCIES], cwd=repo)


def step_patches(repo: Path) -> None:
    for relpath, old, new in PATCHES:
        path = repo / relpath
        if not path.exists():
            sys.exit(f"patch failed: {relpath} does not exist — the clone drifted from {PINNED_COMMIT[:7]}")
        text = path.read_text()
        if new in text:
            print(f"[patch] {relpath}: already applied")
            continue
        if old not in text:
            sys.exit(f"patch failed: {relpath} contains neither the patched nor the original "
                     f"text — the clone drifted from {PINNED_COMMIT[:7]}")
        path.write_text(text.replace(old, new, 1))
        print(f"[patch] {relpath}: applied")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, destination: Path, total_bytes: int) -> None:
    temporary = destination.with_suffix(destination.suffix + ".download")
    downloaded = 0
    last_report = 0.0
    started = time.monotonic()
    with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as out:
        while chunk := response.read(CHUNK):
            out.write(chunk)
            downloaded += len(chunk)
            now = time.monotonic()
            if now - last_report >= 2.0:
                last_report = now
                percent = downloaded / total_bytes * 100 if total_bytes else 0.0
                rate = downloaded / (now - started) / 1024 / 1024
                print(f"\r    {downloaded / 1024 / 1024:7.1f} / {total_bytes / 1024 / 1024:7.1f} MB "
                      f"({percent:4.1f}%, {rate:5.1f} MB/s)", end="", flush=True)
    print()
    temporary.replace(destination)


def step_weights(repo: Path, skip: bool) -> None:
    if skip:
        print("[weights] skipped — enhancement will fail until they are present")
        return
    weights_dir = repo / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    total = sum(size for _, _, size in WEIGHTS.values())
    free = shutil.disk_usage(weights_dir).free
    if free < total * 1.05:
        sys.exit(f"setup failed: {free / 1024**3:.1f} GiB free at {weights_dir}, "
                 f"but the weights need ~{total / 1024**3:.1f} GiB")
    for name, (url, sha256, size) in WEIGHTS.items():
        destination = weights_dir / name
        if destination.exists():
            if _sha256(destination) == sha256:
                print(f"[weights] {name}: present and verified")
                continue
            print(f"[weights] {name}: checksum mismatch — downloading again")
        else:
            print(f"[weights] downloading {name} ({size / 1024 / 1024:.0f} MB)")
        _download(url, destination, size)
        digest = _sha256(destination)
        if digest != sha256:
            destination.unlink(missing_ok=True)
            sys.exit(f"setup failed: {name} checksum mismatch after download "
                     f"(expected {sha256}, got {digest})")
        print(f"[weights] {name}: downloaded and verified")


# DiffBIR prints a fixed set of notices while `diffbir.inference` imports:
# an attention-mode line from model/config.py and, with the slim stack, the
# optional captioner deps' import failures from utils/caption.py (llava/ram
# need transformers, which captioner=none deliberately omits — the BID path
# never captions; caption.py catches the failure and degrades on its own).
# These are expected, not failures. Anything else the import prints is worth
# showing raw.
_EXPECTED_IMPORT_NOTICES = (
    "use sdp attention",
    "use xformers attention",
    "both sdp attention",
    "keep default attention",
    "set attention mode",
    "failed to import llava",
    "failed to import ram",
)


def step_verify(repo: Path) -> None:
    python = venv_python(repo)
    probe = subprocess.run(
        [str(python), "-c",
         "import torch; from diffbir.inference import BIDInferenceLoop; "
         "print(f'torch {torch.__version__}, cuda available: {torch.cuda.is_available()}')"],
        cwd=repo, capture_output=True, text=True,
    )
    if probe.returncode != 0:
        sys.exit(f"verify failed: {probe.stderr.strip()[-2000:]}")
    notices: list[str] = []
    for line in probe.stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(_EXPECTED_IMPORT_NOTICES):
            notices.append(stripped)
        else:
            print(f"[verify] {stripped}")
    if notices:
        print("[verify] DiffBIR's import notices, all expected — none is a failure "
              "(the slim stack omits the optional llava/ram captioner deps, which "
              "need transformers; the attention-mode lines are informational):")
        for line in notices:
            print(f"[verify]   · {line}")
    missing = [name for name in WEIGHTS if not (repo / "weights" / name).exists()]
    if missing:
        print(f"[verify] warning: weights missing: {', '.join(missing)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--diffbir-dir", type=str, default="",
                        help="target directory (default: $CSAI_DIFFBIR or ~/.local/share/csai/diffbir)")
    parser.add_argument("--no-weights", action="store_true",
                        help="skip the ~6.4 GiB weight download (clone/venv/patches only)")
    args = parser.parse_args()

    repo = Path(args.diffbir_dir).expanduser() if args.diffbir_dir else diffbir_dir()
    print(f"setting up DiffBIR at {repo}")
    step_clone(repo)
    step_venv(repo)
    step_deps(repo)
    step_patches(repo)
    step_weights(repo, skip=args.no_weights)
    step_verify(repo)
    print(f"\nDiffBIR is ready at {repo}. The csAI server spawns the worker on the "
          "first generative request; see the README postscript.")


if __name__ == "__main__":
    main()