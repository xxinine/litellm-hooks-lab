"""Summarise logs/decision_router.jsonl: tier mix, decision overhead, switches, fallbacks.

    .venv/bin/python scripts/decision_router_report.py [path] [--since 2026-11-26T00:00:00]
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def pct(values: list[float], q: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q * (len(values) - 1))))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", default=str(ROOT / "logs" / "decision_router.jsonl"))
    ap.add_argument("--since", default="")
    args = ap.parse_args()
    rows = []
    for line in Path(args.path).read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("ts", "") >= args.since:
            rows.append(row)
    if not rows:
        print("no routing records")
        return

    turns = [r for r in rows if r.get("new_user_turn")]
    called = [r for r in rows if r.get("decision_called") and not r.get("decision_cached")]
    print(f"requests routed: {len(rows)}  (new user turns: {len(turns)}, tool-loop continuations: {len(rows) - len(turns)})")
    print(f"sessions: {len({r.get('session') for r in rows})}")
    print(f"decision calls: {len(called)} ({len(called) / len(rows):.0%} of requests)")
    if called:
        lat = [r["decision_ms"] for r in called if r.get("decision_ms") is not None]
        print(f"decision latency ms: p50={statistics.median(lat):.0f} p90={pct(lat, 0.9):.0f} max={max(lat):.0f}")
    overhead = [r.get("router_overhead_ms") or 0 for r in rows]
    print(f"router overhead ms (all requests): mean={statistics.mean(overhead):.1f} p50={statistics.median(overhead):.1f}")
    print()
    print("tier (all requests):   ", dict(Counter(r.get("tier") for r in rows).most_common()))
    print("model (all requests):  ", dict(Counter(r.get("model") for r in rows).most_common()))
    print("tier (user turns):     ", dict(Counter(r.get("tier") for r in turns).most_common()))
    print("reason:                ", dict(Counter(r.get("reason") for r in rows).most_common()))
    print("intent (follow-ups):   ", dict(Counter(r.get("intent") for r in rows if r.get("intent")).most_common()))
    print("preference:            ", dict(Counter(r.get("preference") for r in rows).most_common()))
    switches = [r for r in rows if r.get("switched")]
    print(f"model switches: {len(switches)}", dict(Counter(f"{r.get('previous_model')}->{r.get('model')}" for r in switches).most_common(8)))
    errors = Counter(r.get("skip") for r in rows if r.get("skip") in ("decision_error", "circuit_open"))
    if errors:
        print("decision unavailable:  ", dict(errors))
    notes = Counter(n for r in rows for n in (r.get("notes") or []) if "unavailable" in n or "no healthy" in n)
    if notes:
        print("load/health shifts:    ", dict(notes.most_common(8)))


if __name__ == "__main__":
    main()
