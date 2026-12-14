"""Command-line runner. Handles the clarification pause in the terminal.

    python run.py --role "Data Analyst" --location "Bangalore" --currency INR --save samples/clear_request
    python run.py --role "Engineer" --location "Texas" --save samples/ambiguous_request
"""
import argparse
import json
import logging
import uuid
from pathlib import Path

from langgraph.types import Command

from agent.graph import graph
from agent.state import initial_state


def main():
    ap = argparse.ArgumentParser(description="Talent Market Scout Agent")
    ap.add_argument("--role", required=True)
    ap.add_argument("--location", required=True)
    ap.add_argument("--seniority")
    ap.add_argument("--work-mode")
    ap.add_argument("--currency")
    ap.add_argument("--notes")
    ap.add_argument("--answers", help="Pre-supplied answers separated by '|' (non-interactive)")
    ap.add_argument("--save", help="Path prefix: writes <prefix>.json, <prefix>.md and <prefix>_transcript.json")
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    request = {k: v for k, v in {"role": a.role, "location": a.location, "seniority": a.seniority,
                                 "work_mode": a.work_mode, "currency": a.currency, "notes": a.notes}.items() if v}
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    transcript = {"request": request, "thread_id": config["configurable"]["thread_id"], "pauses": []}
    preset = a.answers.split("|") if a.answers else None

    out = graph.invoke(initial_state(request), config)
    while "__interrupt__" in out:                       # paused at clarify(): ask, then resume same thread
        questions = out["__interrupt__"][0].value["questions"]
        print("\nThe agent needs more information:")
        answers = []
        for i, q in enumerate(questions):
            if preset is None:
                ans = input(f"  {i + 1}. {q}\n     > ")
            else:  # non-interactive: use supplied answers, blank once they run out (agent then assumes)
                ans = preset.pop(0).strip() if preset else ""
            if preset is not None:
                print(f"  {i + 1}. {q}\n     > {ans}")
            answers.append(ans)
        transcript["pauses"].append({"questions": questions, "answers": answers})
        out = graph.invoke(Command(resume=answers), config)

    print("\n" + out["brief_markdown"])
    if a.save:
        p = Path(a.save)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.with_suffix(".json").write_text(json.dumps(out["brief"], indent=2, ensure_ascii=False), encoding="utf-8")
        p.with_suffix(".md").write_text(out["brief_markdown"], encoding="utf-8")
        Path(f"{a.save}_transcript.json").write_text(json.dumps(transcript, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved {p.with_suffix('.json')}, {p.with_suffix('.md')}, {a.save}_transcript.json")


if __name__ == "__main__":
    main()
