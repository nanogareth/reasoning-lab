"""Single CLI entrypoint for Explore and Confirm runs (wire up after Session 1 ideation)."""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="reasoning-lab unified experiment runner")
    ap.add_argument("--mode", choices=("explore", "confirm"), default="explore")
    ap.add_argument("--config", type=str, default=None, help="Path to YAML config")
    args = ap.parse_args(argv)
    print(f"reasoning-lab runner ready (mode={args.mode}, config={args.config}). Wire tasks after Session 1 ideation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
