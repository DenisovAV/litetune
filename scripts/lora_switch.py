"""Load and switch time of LoRA files on one base, and the memory each one keeps.

Run with the Python of litetune's `runtime` environment (litert-lm 0.20.0),
not with litetune's own: it imports `litert_lm` and nothing of litetune.

    <env>/bin/python scripts/lora_switch.py --base B.litertlm --rank 16 \\
        --lora A.lora.tflite --lora B.lora.tflite --rounds 3 --out switch.json

One Engine on the CPU, then for each round and each file in turn a session
with that file, a prefill of one fixed prompt and the score of one target: the
first round is each file's first use (LiteRT-LM maps it, reads it and builds its
buffers), the later rounds are switches between files already loaded (the
engine keeps each one until it is deleted, `ResourceManager` at v0.20.0). A
session with no file is timed the same way, for the base alone. Peak resident
memory is read after each step (`ru_maxrss`: a high-water mark, never lower).

Every session with a file must score the target differently from the base-only
session of the same round, by more than `MIN_EFFECT_NATS` on some token;
otherwise the file was not applied, the timings describe the base alone, and
the script exits 1 without writing a summary.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time

import litert_lm as L

PROMPT = (
    "<start_of_turn>user\nWhich emotion does the text express? i finally got the job"
    "<end_of_turn>\n<start_of_turn>model\n"
)
TARGET = "joy<end_of_turn>"
# A chosen floor, as `decision_verify.LORA_EFFECT_MIN_NATS`: an applied adapter
# moves the target's per-token scores by more than this.
MIN_EFFECT_NATS = 1e-3


def peak_mib() -> float:
    """Peak resident memory in MiB; NaN on Windows, which has no `resource` module."""
    try:
        import resource
    except ImportError:
        return float("nan")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024


def timed_session(engine, lora: str | None) -> tuple[float, float, list[float]]:
    kw = {"lora_config": L.LoraConfig(lora_path=lora)} if lora else {}
    t0 = time.perf_counter()
    with engine.create_session(apply_prompt_template=False, **kw) as s:
        opened = time.perf_counter() - t0
        s.run_prefill([PROMPT])
        r = s.run_text_scoring([TARGET], store_token_lengths=True)
        scores = [float(x) for x in r.token_scores[0]]
    return opened * 1000, (time.perf_counter() - t0) * 1000, scores


def unapplied(steps: list[dict]) -> list[str]:
    """Each session with a file that scored the target as its round's base-only session did."""
    base = {s["round"]: s["scores"] for s in steps if not s["lora"]}
    problems = []
    for step in steps:
        if not step["lora"]:
            continue
        alone = base[step["round"]]
        if len(alone) != len(step["scores"]) or not alone:
            problems.append(
                f"round {step['round']}, {step['lora']}: {len(step['scores'])} target tokens "
                f"scored, the base alone {len(alone)}"
            )
            continue
        effect = max(abs(a - b) for a, b in zip(step["scores"], alone, strict=True))
        if not effect > MIN_EFFECT_NATS:
            problems.append(
                f"round {step['round']}, {step['lora']}: largest per-token difference from the "
                f"base alone {effect} nats, not above {MIN_EFFECT_NATS}"
            )
    return problems


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--lora", action="append", required=True)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    out: dict = {"base": args.base, "rank": args.rank, "loras": args.lora, "steps": []}
    out["threads"] = args.threads
    out["peak_mib_before_engine"] = peak_mib()
    t0 = time.perf_counter()
    engine = L.Engine(
        args.base,
        backend=L.Backend.CPU(thread_count=args.threads),
        cache_dir=":nocache",
        lora_rank_config=L.LoraRankConfig(lora_rank=args.rank),
    )
    out["engine_load_ms"] = (time.perf_counter() - t0) * 1000
    out["peak_mib_after_engine"] = peak_mib()
    with engine:
        for round_ in range(args.rounds):
            for lora in [None, *args.lora]:
                opened, total, scores = timed_session(engine, lora)
                out["steps"].append(
                    {
                        "round": round_,
                        "lora": lora,
                        "session_open_ms": opened,
                        "session_total_ms": total,
                        "peak_mib": peak_mib(),
                        "scores": scores,
                    }
                )
    if problems := unapplied(out["steps"]):
        print("a LoRA file was not applied: " + "; ".join(problems), file=sys.stderr)
        return 1
    first = [s for s in out["steps"] if s["round"] == 0 and s["lora"]]
    later = [s for s in out["steps"] if s["round"] > 0 and s["lora"]]
    none = [s for s in out["steps"] if s["round"] > 0 and not s["lora"]]
    out["summary"] = {
        "engine_load_ms": out["engine_load_ms"],
        "first_use_session_ms_median": statistics.median(s["session_total_ms"] for s in first),
        "switch_session_ms_median": statistics.median(s["session_total_ms"] for s in later)
        if later
        else None,
        "base_only_session_ms_median": statistics.median(s["session_total_ms"] for s in none)
        if none
        else None,
        "peak_mib_after_engine": out["peak_mib_after_engine"],
        "peak_mib_end": out["steps"][-1]["peak_mib"],
        # The first round's base-only session runs first: what its prefill
        # allocates is the model's, and only the rise after it the files'.
        "first_prefill_mib": out["steps"][0]["peak_mib"] - out["peak_mib_after_engine"],
        "per_adapter_mib": (out["steps"][-1]["peak_mib"] - out["steps"][0]["peak_mib"])
        / len(args.lora),
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out["summary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
