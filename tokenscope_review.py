"""
Code-aware token advice. Run on the machine that has your source and the
tracker database:  python tokenscope_review.py <project_folder> [app_name]

Nothing leaves your machine. Detection is by text patterns in the file that
made the call, so "already in place" means the pattern exists, not that it
is well tuned.
"""
import ast
import re
import sys
from collections import defaultdict
from pathlib import Path

from sqlalchemy import select

from tracker.analytics import _eligible_condition
from tracker.db import Span, engine

# name: (applies(stats), pattern meaning already done, advice)
CHECKS = {
    "Trim history": (lambda s: s["history"] >= 200,
        r"trim_messages|RemoveMessage|summar\w*\(|messages\[-\d+:\]",
        "Summarise old turns or keep only recent messages."),
    "Cache repeated instructions": (lambda s: s["system"] >= 1000 and not s["cache_read"],
        r"cache_control|prompt_cache",
        "Keep the system prompt stable and first. Lowers cost, not token count."),
    "Cap output": (lambda s: s["output"] >= 300,
        r"max_tokens|max_completion_tokens|max_output_tokens",
        "Ask for brief bullet points and set max_tokens."),
    "Lower reasoning effort": (lambda s: s["reasoning"] >= 300,
        r"reasoning_effort|thinking_budget",
        "If this is an easy task, test a lower effort."),
    "Try a smaller model": (lambda s: 0 < s["output"] <= 100 and not s["reasoning"],
        r"mini|haiku|flash|8b|instant",
        "Short answers: test a smaller model for sorting or extraction."),
}

# Found in the code: advise on that line.
SMELLS = {
    "Use compact data": (r"json\.dumps\([^\n]*indent\s*=",
        "If this goes into a prompt, use tokenscope.compact()."),
    "Send only what is needed": (r"\.read\(\)|read_text\(",
        "If a whole file goes into the prompt, send the relevant lines."),
    "Shorten the prompt": (r"(?i)\b(please|kindly|i would like you to)\b",
        "State the rule directly."),
}


def function_source(source, name):
    """Code of the function that made the call, or None."""
    try:
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
                return ast.get_source_segment(source, node)
    except SyntaxError:
        pass
    return None


def review_source(source, stats, function=None):
    suggest, done = [], []
    for name, (applies, present, advice) in CHECKS.items():
        if applies(stats):
            body = function_source(source, function) if function else None
            if re.search(present, body or source):
                done.append(name)
            elif body and re.search(present, source):
                suggest.append(f"{name}: found elsewhere in this file. "
                               "Confirm it runs for this call.")
            else:
                suggest.append(f"{name}: {advice}")
    for number, line in enumerate(source.splitlines(), 1):
        if line.lstrip().startswith("#"):
            continue
        for name, (pattern, advice) in SMELLS.items():
            if re.search(pattern, line):
                suggest.append(f"{name} (line {number}): {advice}")
    return suggest, done


def main(folder, app=None):
    query = select(Span).where(_eligible_condition())
    if app:
        query = query.where(Span.app == app)
    tasks = defaultdict(list)
    with engine.connect() as connection:
        for row in connection.execute(query).mappings():
            tasks[(row["app"], row["task"], row["model"])].append(row)

    for (app_name, task, model), rows in tasks.items():
        stats = {key: sum(r[column] or 0 for r in rows) / len(rows)
                 for key, column in {
                     "history": "history_tokens_est", "system": "system_tokens_est",
                     "output": "output", "reasoning": "reasoning",
                     "cache_read": "cache_read", "input": "input_total"}.items()}
        print(f"\n{app_name} / {task} / {model}: {stats['input']:.0f} in, "
              f"{stats['output']:.0f} out per call ({len(rows)} calls)")
        sites = {tuple((r["call_site"] + ":").split(":")[:2])
                 for r in rows if r["call_site"]}
        found = False
        for name, function in sorted(sites):
            matches = [p for p in Path(folder).rglob(Path(name).name)
                       if p.as_posix().endswith(name.replace("\\", "/"))]
            if len(matches) != 1:
                continue
            found = True
            suggest, done = review_source(
                matches[0].read_text(encoding="utf-8", errors="ignore"), stats, function)
            print(f"  {name}:{function}")
            for item in suggest:
                print(f"    - {item}")
            if done:
                print(f"    Already in place: {', '.join(done)}")
            if not suggest:
                print("    No change suggested.")
        if not found:
            print("  Source not found, so no advice.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(*sys.argv[1:3])
