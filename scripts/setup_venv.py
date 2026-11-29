"""Create .venv with the newest CUDA PyTorch supported by the local NVIDIA driver, then run pytest.

Usage:
    py -3.13 scripts/setup_venv.py
    py -3.13 scripts/setup_venv.py --cpu
    py -3.13 scripts/setup_venv.py --no-tests
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"
INDEX = "https://download.pytorch.org/whl/{}"
CUDA_INDEXES = [("cu130", (13, 0)), ("cu128", (12, 8)), ("cu126", (12, 6))]


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def driver_cuda() -> tuple[int, int] | None:
    try:
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    m = re.search(r"CUDA (?:UMD )?Version:\s*(\d+)\.(\d+)", out)
    return (int(m.group(1)), int(m.group(2))) if m else None


def newest_torch(tag: str) -> str:
    out = subprocess.run(
        [sys.executable, "-m", "pip", "index", "versions", "torch", "--index-url", INDEX.format(tag)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    m = re.search(r"torch \(([^)]+)\)", out)
    if not m:
        sys.exit(f"could not read torch versions from {tag} index:\n{out}")
    return m.group(1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cpu", action="store_true", help="install CPU-only torch")
    ap.add_argument("--no-tests", action="store_true", help="skip pytest")
    args = ap.parse_args(argv)

    if args.cpu:
        tag = "cpu"
    else:
        cuda = driver_cuda()
        if cuda is None:
            sys.exit("nvidia-smi unavailable; pass --cpu for a CPU venv")
        tag = next((t for t, need in CUDA_INDEXES if cuda >= need), None)
        if tag is None:
            sys.exit(f"driver CUDA {cuda[0]}.{cuda[1]} is older than supported indexes")
        print(f"driver CUDA {cuda[0]}.{cuda[1]} -> index {tag}")

    version = newest_torch(tag)
    print(f"newest torch on {tag}: {version}")

    if not VENV_PY.exists():
        run([sys.executable, "-m", "venv", ".venv"])
    run([str(VENV_PY), "-m", "pip", "install", "-q", "--upgrade", "pip"])
    run([str(VENV_PY), "-m", "pip", "install", "-q", f"torch=={version}", "--index-url", INDEX.format(tag)])
    run([str(VENV_PY), "-m", "pip", "install", "-q", "-e", ".[dev,train]"])
    run([
        str(VENV_PY),
        "-c",
        "import torch; ok = torch.cuda.is_available(); "
        "print(torch.__version__, 'cuda=', ok, torch.cuda.get_device_name(0) if ok else '-')",
    ])
    if not args.no_tests:
        run([str(VENV_PY), "-m", "pytest", "-q"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
