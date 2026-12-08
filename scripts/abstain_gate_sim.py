"""How often an abstain threshold exceeds its 5 % budget, by resampling a decision's scores.

Each draw splits the pool's in-scope rows into calibration and held-out rows, fits the
calibration with litetune's own `calibration.fit` (the certified rule) and with the rule it
replaced (kept below as `_point_threshold`), and measures each threshold on every pool row
outside calibration, which stands in for the population: "above budget" means its error on
those rows exceeds 5 %. MEASUREMENTS ("The abstain threshold, certified") reports this
script's output.

For a decision without a none_option (every pool MEASUREMENTS reports): it calls `fit` with
`none_index=None` and counts no row as sent to one.

Input: JSON lines with "scores" (one per option) and "target" (an option id), and the option
ids in order, from the --meta file's "options". Pass several files to pool them (E5 wrote
calibration and test files).

    python scripts/abstain_gate_sim.py --meta emotion.calib.jsonl.meta.json \\
        emotion.calib.jsonl emotion.test.jsonl --draws 2000 --calibration 500 --heldout 1000
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import sys
from pathlib import Path

from litetune import calibration as C


def _rows(paths: list[Path], options: list[str]) -> tuple[list[list[float]], list[int], int]:
    """(scores, targets, rows left out): a row whose target is not an option is out of scope."""
    scores, targets, left_out = [], [], 0
    for path in paths:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as fh:
            for number, line in enumerate(fh, 1):
                row = json.loads(line)
                if len(row["scores"]) != len(options):
                    raise SystemExit(
                        f"{path}:{number} has {len(row['scores'])} scores for "
                        f"{len(options)} options"
                    )
                if row["target"] not in options:
                    left_out += 1
                    continue
                scores.append([float(x) for x in row["scores"]])
                targets.append(options.index(row["target"]))
    return scores, targets, left_out


def _point_threshold(top: list[float], correct: list[bool]) -> float | None:
    """The replaced rule: the lowest top probability whose answered rows err at most 5 %."""
    rows = sorted(zip(top, correct, strict=True), key=lambda r: -r[0])
    errors, found = 0, None
    for size, (value, ok) in enumerate(rows, 1):
        errors += not ok
        last = size == len(rows) or rows[size][0] != value
        if last and errors / size <= C.ERROR_BUDGET:
            found = value
    return found


def _error(scores, targets, rows, temperature, threshold) -> tuple[int, int]:
    """(answered, wrong) at the threshold, on `rows`."""
    answered = wrong = 0
    for i in rows:
        if max(C.softmax(scores[i], temperature)) >= threshold:
            answered += 1
            wrong += C.argmax(scores[i]) != targets[i]
    return answered, wrong


def _wilson(k: int, n: int) -> tuple[float, float]:
    z = 1.959964
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--meta", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--calibration", type=int, default=500)
    ap.add_argument("--heldout", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    options = json.loads(args.meta.read_text(encoding="utf-8"))["options"]
    scores, targets, left_out = _rows(args.files, options)
    rng = random.Random(args.seed)
    tally = {
        rule: {"none": 0, "above": 0, "covered": 0.0, "held_fail": 0, "refused": 0}
        for rule in ("before", "certified")
    }
    for _ in range(args.draws):
        order = list(range(len(targets)))
        rng.shuffle(order)
        cal = order[: args.calibration]
        held = order[args.calibration : args.calibration + args.heldout]
        rest = order[args.calibration :]
        cal_scores = [scores[i] for i in cal]
        cal_targets = [targets[i] for i in cal]
        fits: dict[str, tuple[float, float | None]] = {}
        try:
            fit = C.fit("choice", cal_scores, cal_targets, none_index=None)
            fits["certified"] = (fit.temperature, fit.abstain_below)
        except C.NoCertifiedThreshold as exc:
            fits["certified"] = (exc.fit.temperature, None)
        except C.CalibrationError:
            tally["certified"]["refused"] += 1
        try:
            t = C.fit_temperature(cal_scores, cal_targets)
            top = [max(C.softmax(s, t)) for s in cal_scores]
            correct = [C.argmax(s) == y for s, y in zip(cal_scores, cal_targets, strict=True)]
            fits["before"] = (t, _point_threshold(top, correct))
        except C.CalibrationError:
            tally["before"]["refused"] += 1
        for rule, (t, threshold) in fits.items():
            d = tally[rule]
            if threshold is None:
                d["none"] += 1
                continue
            n, w = _error(scores, targets, held, t, threshold)
            d["covered"] += n / len(held)
            d["held_fail"] += n > 0 and C.lower_bound(w, n) > C.ERROR_BUDGET
            n, w = _error(scores, targets, rest, t, threshold)
            d["above"] += n > 0 and w / n > C.ERROR_BUDGET
    accuracy = sum(C.argmax(s) == y for s, y in zip(scores, targets, strict=True)) / len(targets)
    print(
        f"{len(targets)} in-scope rows ({left_out} left out, their target not an option), "
        f"accuracy {accuracy:.3f}; {args.draws} draws of {args.calibration} calibration / "
        f"{args.heldout} held-out rows, seed {args.seed}. Held-out answered is the mean over "
        "draws with a threshold; every other share is of all draws, and a draw with no "
        "threshold neither fails the held-out check nor is above budget"
    )
    columns = [
        "rule",
        "no threshold",
        "held-out answered (draws with a threshold)",
        "held-out check fails",
    ]
    print("| " + " | ".join([*columns, "above budget [95 % MC]"]) + " |")
    print("|---|---|---|---|---|")
    for rule, d in tally.items():
        with_one = args.draws - d["none"] - d["refused"]
        lo, hi = _wilson(d["above"], args.draws)
        covered = f"{d['covered'] / with_one:.3f}" if with_one else "-"
        print(
            f"| {rule} | {d['none'] / args.draws:.3f} | {covered} | "
            f"{d['held_fail'] / args.draws:.3f} | "
            f"{d['above'] / args.draws:.3f} [{lo:.3f}, {hi:.3f}] |"
        )
        if d["refused"]:
            print(f"  ({d['refused']} draws refused a temperature)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
