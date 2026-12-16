"""Fundamental 12: Evaluation.

Agents are non-deterministic, so you measure them. This runs scripted cases against the
LIVE model and reports tool-selection accuracy and answer checks.
Usage:  python evals/run_evals.py [--model qwen2.5:7b]
"""
import argparse
import sys
import tempfile
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.core import AgentOptions  # noqa: E402
from agent.factory import build_agent  # noqa: E402
from agent.observability import setup_observability, span  # noqa: E402
from config import settings  # noqa: E402


def run_case(case, model):
    bundle = build_agent(model=model, options=AgentOptions(planning=False, reflection=False), enable_web=False)
    tools, answer, error = [], "", None
    t0 = time.perf_counter()
    gen = bundle.agent.run(case["prompt"])
    for ev in gen:
        if ev.type == "tool_call":
            tools.append(ev.data["name"])
        elif ev.type == "approval_required":
            gen = None
            for ev2 in bundle.agent.resume(False):  # evals never approve risky actions
                if ev2.type == "answer":
                    answer = ev2.data["text"]
            break
        elif ev.type == "answer":
            answer = ev.data["text"]
        elif ev.type == "error":
            error = ev.data["message"]
    secs = time.perf_counter() - t0

    expected = case.get("expect_tool")
    tool_ok = (not tools) if expected is None else (expected in tools)
    low = answer.lower()
    any_ok = not case.get("expect_any") or any(s.lower() in low for s in case["expect_any"])
    not_ok = not any(s.lower() in low for s in case.get("expect_not_any", []))
    return {"name": case["name"], "pass": tool_ok and any_ok and not_ok and not error, "tool_ok": tool_ok,
            "tools": tools, "answer": answer, "error": error, "secs": secs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=settings.chat_model)
    args = ap.parse_args()
    setup_observability("atlas-evals")

    tmp = Path(tempfile.mkdtemp())
    settings.db_path, settings.traces_dir = tmp / "eval.db", tmp / "traces"  # isolated memory, no pollution

    cases = yaml.safe_load((ROOT / "evals" / "cases.yaml").read_text(encoding="utf-8"))
    print(f"Running {len(cases)} eval cases on {args.model}\n")
    results = []
    for case in cases:
        with span(f"eval {case['name']}", **{"eval.case": case["name"], "eval.model": args.model}) as sp:
            r = run_case(case, args.model)
            if sp is not None:
                sp.set_attribute("eval.pass", r["pass"])
                sp.set_attribute("eval.tool_ok", r["tool_ok"])
                sp.set_attribute("eval.tools", r["tools"])
                sp.set_attribute("eval.latency_s", round(r["secs"], 3))
        results.append(r)
        mark = "PASS" if r["pass"] else "FAIL"
        print(f"[{mark}] {r['name']}  ({r['secs']:.1f}s)  tools={r['tools']}")
        if not r["pass"]:
            print(f"        answer: {(r['error'] or r['answer'])[:200]!r}")
    n = len(results)
    print(f"\nPassed {sum(r['pass'] for r in results)}/{n} - tool-selection accuracy "
          f"{sum(r['tool_ok'] for r in results) / n:.0%}")
    sys.exit(0 if all(r["pass"] for r in results) else 1)


if __name__ == "__main__":
    main()
