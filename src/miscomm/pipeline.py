"""Command-line entry point: `miscomm ingest | eda | all`.

ingest  raw snapshot -> ~/dsa210-private/processed/turns.parquet (+ fingerprint index)
eda     turns.parquet -> reports/figures/*.png + reports/tables/*.csv (aggregates only)
"""
from __future__ import annotations

import argparse
import sys
import time

import pandas as pd

from . import config
from .ingest import ADAPTERS
from .privacy import write_fingerprints
from .turns import build_turn_table

TURNS_PATH = config.PROCESSED_DIR / "turns.parquet"


def ingest(platforms: list[str] | None = None) -> pd.DataFrame:
    raw = config.RAW_SNAPSHOT
    if not raw.exists():
        sys.exit(f"Raw snapshot not found: {raw} (set DSA210_RAW_SNAPSHOT)")
    turns = []
    for name, load in ADAPTERS.items():
        if platforms and name not in platforms:
            continue
        t0 = time.time()
        got = load(raw)
        print(f"  {name:<12} {len(got):>6} human turns  ({time.time() - t0:.1f}s)")
        turns.extend(got)
    df = build_turn_table(turns)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    config.PROCESSED_DIR.chmod(0o700)
    df.to_parquet(TURNS_PATH, index=False)
    n = write_fingerprints(df.text.tolist())
    print(f"wrote {len(df)} turns -> {TURNS_PATH}")
    print(f"wrote {n} prompt fingerprints -> {config.FINGERPRINT_FILE}")
    return df


def load_turns() -> pd.DataFrame:
    return pd.read_parquet(TURNS_PATH)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="miscomm")
    ap.add_argument("command", choices=["ingest", "eda", "all"])
    ap.add_argument("--platforms", nargs="*", help="subset of platforms to ingest")
    args = ap.parse_args(argv)
    if args.command in ("ingest", "all"):
        ingest(args.platforms)
    if args.command in ("eda", "all"):
        from .eda import run_eda

        run_eda(load_turns())


if __name__ == "__main__":
    main()
