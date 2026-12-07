"""Parity of a base plus a LoRA file against the merged model, through the runtime.

Scores every option of the same held-out decision rows on two bundles, with
litetune's own runtime scoring script (`decision_scripts.ENGINE_SCRIPT`) in
`envs.RUNTIME`:

  merged   a checkpoint without slots (`convert litertlm --lora-slots 0`, the converter
           the base came through), no LoRA file;
  adapter  the base with slots (`convert litertlm --lora-slots R`) and the file
           (`convert litertlm --for-base`) attached to every session.

and reports, per token and per row, how far the two are apart and whether
their top options agree. In float32 they compute the same function, so the
difference is the runtime's arithmetic; on a quantised recipe they differ by
construction (merged quantises W + BA, the base quantises W and adds a float32
BA), and this script reports that difference rather than judging it.

Not a test: it runs LiteRT-LM on real bundles. Run it with the litetune it
ships with, from the repository:

    python scripts/lora_parity.py --merged M.litertlm --base B.litertlm \\
        --lora-file A.lora.tflite --reference tuned/model --data heldout.jsonl \\
        --rows 200 --out parity.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

from litetune import devices, envs, lora, lora_export
from litetune.decision_scripts import ENGINE_SCRIPT
from litetune.decision_verify import _lora_unbound, read_decision_rows, run_script
from litetune.decisions import decision_from
from litetune.events import EventStream


def spread(n_rows: int, n: int) -> list[int]:
    """`n` row indices spread through `n_rows`, as verify picks its runtime rows."""
    if n >= n_rows:
        return list(range(n_rows))
    return sorted({round(i * (n_rows - 1) / (n - 1)) for i in range(n)})


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--merged", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--lora-file", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True, help="the tune output's model/")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--rows", type=int, default=200, help="0: every row")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    record = json.loads((args.reference / "litetune.json").read_text("utf-8"))
    decision = decision_from(record["decision"], "litetune.json")
    rows = read_decision_rows(args.data, decision)
    picked = spread(len(rows.prompts), args.rows) if args.rows else list(range(len(rows.prompts)))
    base = lora_export.read_base_section(args.base)
    if base is None:
        print(f"{args.base} carries no {lora.BASE_SECTION_NAME} section", file=sys.stderr)
        return 4
    problems = lora.check_adapter_file(lora.read_adapter(args.lora_file), base)
    if problems:
        print("; ".join(problems), file=sys.stderr)
        return 4
    events = EventStream()
    threads = devices.runtime_cpu_threads(args.threads).used
    common = {
        "rows": [{"index": j, "prompt": rows.prompts[i]} for j, i in enumerate(picked)],
        "options": list(decision.ids),
        "terminator": record["turn_terminator"]["text"],
        "threads": threads,
        "targets": "full",
        "mode": "auto",
        "method": "rewind",
        "backend": "cpu",
    }
    runs = {}
    for label, extra in (
        ("merged", {"model": str(args.merged.absolute())}),
        (
            "adapter",
            {
                "model": str(args.base.absolute()),
                "lora_file": str(args.lora_file.absolute()),
                "lora_rank": int(base["rank"]),
            },
        ),
    ):
        runs[label] = run_script(
            envs.RUNTIME,
            ENGINE_SCRIPT,
            {**common, **extra},
            timeout=7200,
            auto_provision=True,
            events=events,
        )
        if runs[label].failure:
            print(f"{label}: {runs[label].failure}", file=sys.stderr)
            return 4
    # A file the runtime did not bind leaves the bare base, and a parity row
    # measured on it would describe the base, not the adapter: verify's own test.
    if unbound := _lora_unbound(runs["adapter"].report, "the adapter run"):
        print(unbound, file=sys.stderr)
        return 4

    token_diffs, row_max, agree, totals = [], [], 0, {"merged": [], "adapter": []}
    correct = {"merged": 0, "adapter": 0}
    for j in range(len(picked)):
        m, a = runs["merged"].scores[j], runs["adapter"].scores[j]
        diffs = [
            abs(x - y) for om, oa in zip(m, a, strict=True) for x, y in zip(om, oa, strict=True)
        ]
        token_diffs += diffs
        row_max.append(max(diffs))
        sm, sa = [sum(o) for o in m], [sum(o) for o in a]
        agree += sm.index(max(sm)) == sa.index(max(sa))
        target = rows.targets[picked[j]]
        correct["merged"] += sm.index(max(sm)) == target
        correct["adapter"] += sa.index(max(sa)) == target
        totals["merged"].append(sm)
        totals["adapter"].append(sa)
    out = {
        "rows": len(picked),
        "options": len(decision.ids),
        "tokens_compared": len(token_diffs),
        "max_token_nats": max(token_diffs),
        "mean_token_nats": statistics.fmean(token_diffs),
        "median_row_max_nats": statistics.median(row_max),
        "top_option_agreement": agree / len(picked),
        # The top option against the row's label: no temperature, no abstention.
        "top_option_accuracy": {k: v / len(picked) for k, v in correct.items()},
        "base": {"artifact": str(args.base), "recipe": base["recipe"], "rank": base["rank"]},
        "merged": str(args.merged),
        "lora_file": str(args.lora_file),
        "lora_effect_nats": runs["adapter"].report.get("lora", {}).get("effect_nats"),
        "lora_repeat_nats": runs["adapter"].report.get("lora", {}).get("repeat_nats"),
        "runtime": runs["adapter"].report.get("runtime"),
        "init_seconds": {k: r.report.get("init_seconds") for k, r in runs.items()},
        "ms_per_row_median": {k: statistics.median(r.ms.values()) for k, r in runs.items()},
        "picked": picked,
        "totals": totals,
    }
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k not in ("picked", "totals")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
