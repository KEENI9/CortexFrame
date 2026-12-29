"""Reproduce the unchanged V3 pipeline for each participant independently."""

import argparse
import contextlib
import json
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .fetch import fetch

SUBJECTS = [f"sub-{n:02d}" for n in range(1, 11)]


def analyze(subject):
    from . import analyse, compare

    work = Path("cache") / subject
    out = Path("results/cohort") / subject
    work.mkdir(parents=True, exist_ok=True)
    with (work / "run.log").open("w") as stream, contextlib.redirect_stdout(stream):
        try:
            analyse.process(subject, out, work)
            compare.process(subject, out, work)
            return subject, "complete"
        except Exception as exc:
            traceback.print_exc(file=stream)
            return subject, str(exc)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--subjects", nargs="+", choices=SUBJECTS, default=SUBJECTS)
    args = parser.parse_args()
    fetch("fusion/cohort_sources.json", args.subjects)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        result = {}
        for k, v in pool.map(analyze, args.subjects):
            result[k] = v
            print(k, v, flush=True)
    Path("cache/run_status.json").write_text(json.dumps(result, indent=2))
    if any(v != "complete" for v in result.values()):
        raise SystemExit("See per-subject logs in cache")


if __name__ == "__main__":
    main()
