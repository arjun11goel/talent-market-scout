# Command-line runner.
#   python main.py "Data Analyst, Bangalore"
#   python main.py "Engineer, Texas" --review-plan
#   python main.py "Data Analyst, Bangalore" --save-sample samples/01_clear_data_analyst_bangalore
#   python main.py --graph            (writes the graph diagram to docs/graph.mmd)

import argparse
import os
import shutil
import sys
import uuid

from langgraph.types import Command

from src.config import MAX_CONCURRENCY
from src.graph import build_graph, get_pending_interrupt
from src.llm import check_models, fallback_used, models_used

# Windows terminals: make sure symbols like "–" print correctly
try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass


def ask_clarifying_questions(pending):
    print(f"\n🤔 The agent needs more detail (round {pending['round']}):")
    answers = []
    for question in pending["questions"]:
        answers.append(input(f"  {question}\n  > ").strip())
    return answers


def review_search_plan(pending):
    plan = pending["plan"]
    print("\n📋 Proposed search plan:")
    print(f"  Titles      : {', '.join(plan['title_variants'])}")
    print(f"  Location    : {plan['location'] or '(whole country)'}  [{plan['country_code']}]")
    print(f"  Date range  : last {plan['max_days_old']} days")
    print(f"  Target      : {plan['target_postings']} postings")
    choice = input("Approve? [Enter = approve / e = edit] ").strip().lower()
    if choice != "e":
        return {"action": "approve"}

    edits = {}
    titles = input("  Titles (comma separated, Enter = keep): ").strip()
    if titles:
        edits["title_variants"] = [t.strip() for t in titles.split(",") if t.strip()]
    location = input("  Location (Enter = keep, '-' = whole country): ").strip()
    if location:
        edits["location"] = "" if location == "-" else location
    days = input("  Max days old (Enter = keep): ").strip()
    if days.isdigit():
        edits["max_days_old"] = int(days)
    target = input("  Target postings (Enter = keep, max 300): ").strip()
    if target.isdigit():
        edits["target_postings"] = int(target)
    return {"action": "edit", "plan": edits}


def save_sample(output_dir, sample_dir):
    os.makedirs(sample_dir, exist_ok=True)
    for name in ("brief.json", "brief.md", "run_log.md"):
        shutil.copy(os.path.join(output_dir, name), os.path.join(sample_dir, name))
    print(f"📁 Sample saved to {sample_dir}")


def write_graph_diagram(app):
    os.makedirs("docs", exist_ok=True)
    with open("docs/graph.mmd", "w", encoding="utf-8") as f:
        f.write(app.get_graph().draw_mermaid())
    print("Wrote docs/graph.mmd")
    try:
        png = app.get_graph().draw_mermaid_png()   # uses mermaid.ink (needs internet)
        with open("docs/graph.png", "wb") as f:
            f.write(png)
        print("Wrote docs/graph.png")
    except Exception as error:
        print(f"(PNG not created: {type(error).__name__}. The .mmd file renders on GitHub.)")


def main():
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent")
    parser.add_argument("request", nargs="?", help='Hiring request, e.g. "Data Analyst, Bangalore"')
    parser.add_argument("--review-plan", action="store_true", help="Pause to approve/edit the search plan")
    parser.add_argument("--save-sample", help="Copy the brief + run log into this folder")
    parser.add_argument("--user", default="default", help="User id for long-term memory (preferences)")
    parser.add_argument("--graph", action="store_true", help="Only write the graph diagram and exit")
    parser.add_argument("--check", action="store_true", help="Check that every model name works and exit")
    args = parser.parse_args()

    if args.check:
        names = models_used()
        for name, result in check_models().items():
            print(f"{name:9} {names[name]:40} {result}")
        return

    app = build_graph()
    if args.graph:
        write_graph_diagram(app)
        return

    request = args.request or input("Hiring request (e.g. 'Data Analyst, Bangalore'): ").strip()
    run_config = {"configurable": {"thread_id": str(uuid.uuid4()), "user_id": args.user},
                  "max_concurrency": MAX_CONCURRENCY}

    print(f"\n🔎 Running Talent Market Scout for: {request}")
    app.invoke({"raw_request": request, "review_plan_enabled": args.review_plan}, run_config)

    # Keep resuming the SAME thread until the graph is no longer paused
    pending = get_pending_interrupt(app, run_config)
    while pending:
        if pending["type"] == "clarify":
            resume_value = ask_clarifying_questions(pending)
        else:
            resume_value = review_search_plan(pending)
        app.invoke(Command(resume=resume_value), run_config)
        pending = get_pending_interrupt(app, run_config)

    state = app.get_state(run_config).values
    print("\n" + "=" * 70)
    print(state["brief_markdown"])
    print("=" * 70)
    print("\nSteps taken:")
    for i, step in enumerate(state.get("trace", []), 1):
        print(f"  {i}. {step}")
    print(f"\n✅ Brief saved to {state['output_dir']} (brief.json, brief.md, run_log.md)")
    if fallback_used(state.get("trace", [])):
        print("⚠️  Some LLM steps failed and used a fallback (see the steps above). "
              "Run `python main.py --check` to test the model names.")

    if args.save_sample:
        save_sample(state["output_dir"], args.save_sample)


if __name__ == "__main__":
    main()
