"""Benchmark harness — records real timings into BENCHMARKS.md / CSV.

Two modes, because they have different credential requirements:

  --parse-only   Times only `read_invoice()` across the fixtures. Needs no
                 API keys and no database. Covers the pdf / png / docx
                 branches, i.e. the Tesseract OCR cost that dominates
                 non-LLM time.

  --full         Runs the whole LangGraph pipeline per fixture. Requires
                 GROQ_API_KEY and SUPABASE_DB_URL (graph.py refuses to import
                 without the latter, since it constructs a PostgresSaver at
                 module scope).

Every run writes raw per-call records to a JSONL sink and a flattened CSV, so
numbers quoted in BENCHMARKS.md can be traced back to individual calls.

Usage:
    .venv/bin/python scripts/benchmark.py --parse-only --label baseline
    .venv/bin/python scripts/benchmark.py --full --label baseline
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

try:  # load .env so GROQ_API_KEY is available without exporting it
    from dotenv import load_dotenv
    load_dotenv(REPO / ".env")
except Exception:
    pass

INBOX = REPO / "inbox"
RESULTS_DIR = REPO / "benchmarks"
SOURCE_EXTS = (".pdf", ".png", ".jpg", ".jpeg", ".docx")


def fixtures() -> list[Path]:
    return sorted(p for p in INBOX.iterdir()
                  if p.suffix.lower() in SOURCE_EXTS and p.is_file())


# ---------------------------------------------------------------------------
# Environment capture — a number without its hardware and date is not a result
# ---------------------------------------------------------------------------

def _tesseract_version() -> str:
    try:
        out = subprocess.run(["tesseract", "--version"], capture_output=True,
                             text=True, timeout=10)
        return (out.stdout or out.stderr).splitlines()[0].strip()
    except Exception:
        return "not installed"


def _cpu_model() -> str:
    try:
        if platform.system() == "Darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True,
                                  timeout=10).stdout.strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def environment() -> dict:
    try:
        cores = str(os.cpu_count())
    except Exception:
        cores = "unknown"
    try:
        git_sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                 cwd=REPO, capture_output=True, text=True,
                                 timeout=10).stdout.strip()
    except Exception:
        git_sha = "unknown"
    return {
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "git_sha": git_sha,
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "cpu": _cpu_model(),
        "cores": cores,
        "python": platform.python_version(),
        "tesseract": _tesseract_version(),
        "groq_model": os.environ.get("GROQ_REASON_MODEL", "llama-3.3-70b-versatile"),
    }


# ---------------------------------------------------------------------------
# Runners
# ---------------------------------------------------------------------------

def run_parse_only(files: list[Path]) -> None:
    from graph_utils import instrumentation
    from graph_utils.readcontent import read_invoice

    for f in files:
        with instrumentation.invoice_scope(f.stem):
            text = read_invoice(str(f))
        status = "ok" if not str(text).startswith(("Error:", "Error occurred:")) else "FAIL"
        print(f"  {f.name:<32} {status:<5} {len(text or '')} chars")


def run_agents_only(files: list[Path], concurrency: int = 1) -> None:
    """Run the per-invoice agent stages directly, bypassing the graph.

    `graph.py` builds a PostgresSaver at import, and `reporting.reporting()`
    upserts to Supabase, so a full graph run needs a database that may not be
    provisioned. This mode drives the same agent functions in the same order
    with only GROQ_API_KEY, which covers every LLM stage in the per-invoice
    pipeline. What it does NOT cover: checkpointing, the HITL interrupt, the
    saver, and vector indexing — none of which make LLM calls.
    """
    from agents.extractor_agent import _structure_content
    from agents.reporting_agent import (decide_recommendation,
                                        generate_human_readable_report)
    from agents.translator import translate
    from agents.validation import validation
    from graph_utils import instrumentation
    from graph_utils.fetch_rules import fetch_rules
    from graph_utils.readcontent import read_invoice

    rules = fetch_rules("config/rules.yaml")

    def one(f: Path):
        stem = f.stem
        t0 = time.perf_counter()
        with instrumentation.invoice_scope(stem):
            try:
                text = read_invoice(str(f))
                state = {"file_name": stem, "file_path": str(f),
                         "invoice_json": _structure_content(text),
                         "rules": rules}
                translate(state)
                validation(state)
                system = decide_recommendation(state["invoice_json"], rules)
                generate_human_readable_report(state["invoice_json"], system)
                hdr = (state["invoice_json"].get("header") or {})
                return (f"  {f.name:<28} {time.perf_counter() - t0:6.2f}s  "
                        f"vendor={hdr.get('vendor_id','')!r} "
                        f"rec={system.get('recommendation')}")
            except Exception as e:
                return (f"  {f.name:<28} FAILED after "
                        f"{time.perf_counter() - t0:.2f}s: {type(e).__name__}: {e}")

    if concurrency <= 1:
        for f in files:
            print(one(f), flush=True)
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            for line in pool.map(one, files):
                print(line, flush=True)


def run_full(files: list[Path]) -> None:
    from graph_utils import instrumentation
    from graph import app as graph_app

    for f in files:
        stem = f.stem
        print(f"  {f.name} ...", flush=True)
        t0 = time.perf_counter()
        with instrumentation.invoice_scope(stem):
            try:
                graph_app.invoke(
                    {"file_path": f"inbox/{f.name}", "metadata_path":
                     f"inbox/{stem}.meta.json" if (INBOX / f"{stem}.meta.json").exists() else "",
                     "file_name": stem},
                    config={"configurable": {"thread_id": f"bench-{stem}-{int(time.time())}"}},
                )
                print(f"    done in {time.perf_counter() - t0:.2f}s")
            except Exception as e:
                print(f"    FAILED after {time.perf_counter() - t0:.2f}s: "
                      f"{type(e).__name__}: {e}")


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    idx = min(int(round(q * (len(s) - 1))), len(s) - 1)
    return s[idx]


def write_outputs(label: str, records: list[dict], env: dict, mode: str) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    slug = label.lower().replace(" ", "-")

    jsonl = RESULTS_DIR / f"{slug}.jsonl"
    with jsonl.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")

    csv_path = RESULTS_DIR / f"{slug}.csv"
    cols = ["kind", "invoice", "stage", "branch", "model", "temperature",
            "wall_s", "compute_s", "backoff_s", "attempts", "prompt_tokens",
            "completion_tokens", "total_tokens", "bytes_in", "chars_out",
            "ok", "error"]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in records:
            w.writerow(r)

    meta = RESULTS_DIR / f"{slug}.env.json"
    meta.write_text(json.dumps({"label": label, "mode": mode, **env}, indent=2))
    print(f"\nRaw records : {jsonl.relative_to(REPO)}  ({len(records)} rows)")
    print(f"CSV         : {csv_path.relative_to(REPO)}")
    print(f"Environment : {meta.relative_to(REPO)}")
    return csv_path


def print_summary(records: list[dict]) -> None:
    from graph_utils.instrumentation import summarize
    s = summarize(records)

    parse = [r for r in records if r.get("kind") == "parse"]
    if parse:
        print("\n--- parse (read_invoice) by branch ---")
        by_branch: dict[str, list[float]] = {}
        for r in parse:
            by_branch.setdefault(r["branch"], []).append(r["wall_s"])
        print(f"{'branch':<8} {'n':>3} {'mean_s':>9} {'min_s':>9} {'max_s':>9}")
        for b, vals in sorted(by_branch.items()):
            print(f"{b:<8} {len(vals):>3} {statistics.mean(vals):>9.4f} "
                  f"{min(vals):>9.4f} {max(vals):>9.4f}")

    llm = [r for r in records if r.get("kind") == "llm"]
    if llm:
        print("\n--- LLM by stage ---")
        print(f"{'stage':<26} {'n':>3} {'wall_s':>9} {'compute_s':>10} "
              f"{'backoff_s':>10} {'rt':>4} {'tokens':>8}")
        for stage, v in sorted(s["by_stage"].items()):
            if stage.startswith("parse."):
                continue
            print(f"{stage:<26} {v['n']:>3} {v['wall_s']:>9.3f} "
                  f"{v['compute_s']:>10.3f} {v['backoff_s']:>10.3f} "
                  f"{v['round_trips']:>4} {v['total_tokens']:>8}")

        print("\n--- per invoice ---")
        print(f"{'invoice':<26} {'parse_s':>8} {'llm_wall':>9} {'compute':>9} "
              f"{'backoff':>9} {'calls':>6} {'rt':>4} {'tokens':>8}")
        for inv, v in sorted(s["by_invoice"].items()):
            print(f"{inv:<26} {v['parse_s']:>8.3f} {v['llm_wall_s']:>9.3f} "
                  f"{v['llm_compute_s']:>9.3f} {v['llm_backoff_s']:>9.3f} "
                  f"{v['llm_calls']:>6} {v['round_trips']:>4} "
                  f"{v['total_tokens']:>8}")

        walls = [v["llm_wall_s"] + v["parse_s"] for v in s["by_invoice"].values()]
        if walls:
            print(f"\nend-to-end per invoice: mean {statistics.mean(walls):.2f}s  "
                  f"p50 {_pct(walls, 0.5):.2f}s  p95 {_pct(walls, 0.95):.2f}s  "
                  f"(n={len(walls)} — p95 on this few samples is noise, not a percentile)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parse-only", action="store_true")
    ap.add_argument("--agents-only", action="store_true",
                    help="LLM stages without graph/Supabase; needs only GROQ_API_KEY")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--label", default="baseline")
    ap.add_argument("--concurrency", type=int, default=1,
                    help="invoices processed in parallel (agents-only mode)")
    args = ap.parse_args()

    if not (args.parse_only or args.agents_only or args.full):
        ap.error("pick --parse-only, --agents-only or --full")

    mode = "full" if args.full else ("agents-only" if args.agents_only else "parse-only")
    files = fixtures()
    env = environment()

    print(f"=== benchmark: {args.label} ({mode}) ===")
    for k, v in env.items():
        print(f"  {k:<12} {v}")
    print(f"  fixtures     {len(files)}")
    print(f"  concurrency  {args.concurrency}")
    print(f"  cache        {'on' if os.environ.get('CACHE_ENABLED','1') not in {'0','false','no'} else 'off'}")
    print(f"  groq_rpm     {os.environ.get('GROQ_RPM_LIMIT','0')}\n")

    required = {"full": ("GROQ_API_KEY", "SUPABASE_DB_URL"),
                "agents-only": ("GROQ_API_KEY",), "parse-only": ()}[mode]
    if required:
        missing = [k for k in required if not os.environ.get(k)]
        if missing:
            print(f"ERROR: --{mode} needs {', '.join(missing)} in the environment.")
            print("       Copy .env.example to .env and fill it in.")
            return 2

    from graph_utils.instrumentation import COLLECTOR
    COLLECTOR.reset()

    t0 = time.perf_counter()
    if args.full:
        run_full(files)
    elif args.agents_only:
        run_agents_only(files, concurrency=args.concurrency)
    else:
        run_parse_only(files)
    total = time.perf_counter() - t0

    records = COLLECTOR.records()
    print_summary(records)
    print(f"\ntotal wall clock: {total:.2f}s")
    write_outputs(args.label, records, env, mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
