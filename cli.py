"""Minimal terminal client, handy for debugging the agent without the UI.  python cli.py"""
import json
import sys

from agent.factory import build_agent
from agent.observability import setup_observability


def consume(agent, gen):
    for ev in gen:
        t, d = ev.type, ev.data
        if t == "token":
            print(d["text"], end="", flush=True)
        elif t == "tool_call":
            print(f"\n  -> {d['name']}({json.dumps(d['arguments'])})")
        elif t == "tool_result":
            print(f"  <- {d['output'][:300]}")
        elif t == "plan":
            print("\n  plan: " + " | ".join(d["steps"]))
        elif t in ("guardrail", "memory", "reflection", "summarized", "step_start"):
            print(f"\n  [{t}] {d}")
        elif t == "approval_required":
            ok = input(f"\n  Allow {d['name']} {json.dumps(d['arguments'])[:200]}? [y/N] ").strip().lower() == "y"
            return consume(agent, agent.resume(ok))
        elif t == "answer":
            print(f"\n\nAtlas: {d['text']}\n")
        elif t == "error":
            print(f"\n[error] {d['message']}\n")


def main():
    setup_observability("atlas-cli")
    bundle = build_agent()
    print(f"Atlas ({bundle.llm.model}). Type 'exit' to quit.\n")
    while True:
        try:
            msg = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            sys.exit(0)
        if msg.lower() in ("exit", "quit"):
            break
        if msg:
            consume(bundle.agent, bundle.agent.run(msg))


if __name__ == "__main__":
    main()
