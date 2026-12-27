"""Command-line entry point: `miscomm ingest | eda | all | gold-sample | label | annotate | agreement | hypotheses | predict | cost | website | figures`.

ingest  raw snapshot -> ~/dsa210-private/processed/turns.parquet (+ fingerprint index)
eda     turns.parquet -> reports/figures/*.png + reports/tables/*.csv (aggregates only)
gold-sample  draw and freeze the 400-item gold sample (once)
label   open the local labelling tool; --round 2 re-labels the retest items,
        --round 3 the development items under the clarified codebook
annotate     LLM annotation through the vendors' CLIs; a dry run unless --send is given
agreement    Cohen's kappa of each annotator and the panel against the hand labels
hypotheses   registered tests H1-H4 with robustness checks -> reports/tables/*.csv
predict      H5, prediction before the AI answers; cost: what repair episodes cost (RQ5)
website      export the numbers behind the page in web/
figures      result figures from the published tables (needs no private data)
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
    ap.add_argument("command", choices=["ingest", "eda", "all", "gold-sample", "label", "annotate", "agreement", "hypotheses", "predict", "cost", "website", "figures"])
    ap.add_argument("--platforms", nargs="*", help="subset of platforms to ingest")
    ap.add_argument("--round", type=int, choices=[1, 2, 3], default=1,
                    help="labelling round: 1 first, 2 retest, 3 development items again (label, agreement)")
    ap.add_argument("--port", type=int, default=8210, help="local port (label)")
    ap.add_argument("--task", choices=["repair", "prompt"], default="repair", help="what to annotate (annotate)")
    ap.add_argument("--scope", choices=["dev", "all"], default="dev", help="100 dev items or every item (annotate)")
    ap.add_argument("--vendors", nargs="*", help="subset of the panel (annotate)")
    ap.add_argument("--max-batches", type=int, help="calls per model in this run (annotate)")
    ap.add_argument("--split", choices=["dev", "test"], default="dev",
                    help="gold split; use test once, after the annotator prompt is frozen (agreement)")
    ap.add_argument("--send", action="store_true", help="really send redacted text to the providers (annotate)")
    args = ap.parse_args(argv)
    if args.command in ("ingest", "all"):
        ingest(args.platforms)
    if args.command in ("eda", "all"):
        from .eda import run_eda

        run_eda(load_turns())
    if args.command == "gold-sample":
        from . import gold

        try:
            sample = gold.create_sample(load_turns())
        except FileExistsError as err:
            sys.exit(str(err))
        print(pd.crosstab(sample.platform, sample.split, margins=True))
        print(f"frozen -> {gold.SAMPLE_PATH}")
    if args.command == "label":
        from . import gold, label_app

        if not gold.SAMPLE_PATH.exists():
            sys.exit("No gold sample yet: run `miscomm gold-sample` first.")
        label_app.run(load_turns(), args.round, args.port)
    if args.command == "annotate":
        from . import annotate

        annotate.run(load_turns(), args.task, args.scope, args.vendors, args.max_batches, args.send)
    if args.command == "agreement":
        from . import agreement

        print(agreement.report(load_turns(), args.split, args.round).round(3).to_string(index=False))
    if args.command == "hypotheses":
        from . import results

        columns = ["estimate", "ci_low", "ci_high", "p", "p_fdr", "n", "robust", "verdict"]
        print(results.run(load_turns())[columns].to_string())
    if args.command == "predict":
        from . import predict

        out = predict.run(load_turns())
        print(out["table"].round(3).to_string(index=False))
        print(f"best model {out['model']}, best baseline {out['baseline']}: {out['difference']}")
        print(f"site model: {out['site_difference']}\nH5 supported: {out['supported']}")
    if args.command == "cost":
        from . import cost

        for table in cost.run(load_turns()):
            print(table.round(3).to_string(index=False), end="\n\n")
    if args.command == "website":
        from . import website

        out = website.run(load_turns())
        print(pd.DataFrame(out["rates"]).T, out["text"], sep="\n")
    if args.command == "figures":
        from . import figures

        figures.run()


if __name__ == "__main__":
    main()
