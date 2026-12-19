"""Live before/after test for the ONE prompt change (v1 -> v2).

v1 gives the model the caption patterns as data. v2 is identical except it adds
explicit numeric style targets computed by pandas (hashtag count, caption length,
question yes/no) and a rule to follow them.

This calls the real Groq API, so it needs GROQ_API_KEY (in .env or the environment).
Each prompt is run RUNS times with NO retries and NO fixing, and the first reply is
scored on:
  json_ok      reply parsed and contained exactly 5 usable ideas
  best_time_ok every idea's best_time matched the pandas slot
  hashtags_ok  every caption used the target number of hashtags (+/- 1)
  length_ok    every caption length was inside the target range
  no_copy_ok   no caption copied an existing post word for word

Usage:  python tests/compare_prompts.py [runs]
Writes: prompt-comparison.md  (paste the table into the README "Improvement" section)
"""
import os
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

import analyzer as az  # noqa: E402
import ideas as ai  # noqa: E402

load_dotenv(ROOT / ".env")

PROMPTS = ["ideas_prompt_v1.txt", "ideas_prompt_v2.txt"]
METRICS = ["json_ok", "best_time_ok", "hashtags_ok", "length_ok", "no_copy_ok"]


def build_inputs():
    posts, _ = az.validate(az.read_csv(ROOT / "data" / "social_posts.csv"))
    posts = az.add_features(posts)
    slot = az.best_time_slot(posts)
    top = az.top_posts(posts, 10)
    patterns = az.caption_patterns(top, posts)
    return {
        "best_time": slot["label"],
        "patterns": patterns,
        "targets": az.style_targets(patterns),
        "top_posts": top[["platform", "post_type", "caption", "engagement"]].to_dict("records"),
        "platforms": sorted(posts["platform"].unique()),
        "post_types": sorted(posts["post_type"].unique()),
        "existing_captions": {ai._norm_caption(c) for c in posts["caption"]},
    }


def score(result, inputs):
    """Score ONE raw (first-attempt) reply."""
    targets = inputs["targets"]
    json_ok = result.ideas is not None and len(result.ideas) == ai.N_IDEAS and not any(
        i.kind in {"count", "structure", "platform", "post_type"} for i in result.issues
    )
    ideas = result.ideas or []
    hashtags = [len(ai.HASHTAG_RE.findall(i["caption"])) for i in ideas]
    lengths = [len(i["caption"]) for i in ideas]
    return {
        "json_ok": json_ok,
        "best_time_ok": json_ok and not any(i.kind == "best_time" for i in result.issues),
        "hashtags_ok": bool(ideas) and all(abs(h - targets["hashtags"]) <= 1 for h in hashtags),
        "length_ok": bool(ideas) and all(targets["chars_min"] <= n <= targets["chars_max"] for n in lengths),
        "no_copy_ok": result.ideas is not None and not any(i.kind == "copy" for i in result.issues),
    }


def main():
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        sys.exit("GROQ_API_KEY not found. Put it in .env (see .env.example) and run again.")
    model = os.getenv("GROQ_MODEL", ai.DEFAULT_MODEL)
    inputs = build_inputs()
    print(f"Model: {model} | runs per prompt: {runs} | targets: {inputs['targets']}")

    totals = {p: {m: 0 for m in METRICS} for p in PROMPTS}
    for prompt in PROMPTS:
        for n in range(1, runs + 1):
            try:
                result = ai.run_once(api_key, model, inputs, prompt_file=prompt)
            except ai.IdeaError as err:
                sys.exit(f"API problem, stopping: {err}")
            s = score(result, inputs)
            for m in METRICS:
                totals[prompt][m] += int(s[m])
            print(f"{prompt} run {n}: " + " ".join(f"{m}={'Y' if s[m] else 'N'}" for m in METRICS))

    lines = [
        f"# Prompt comparison ({date.today().isoformat()})",
        "",
        f"Model: `{model}`. Each prompt run {runs} times, first reply only (no retry, no auto-fix). "
        "Numbers are runs that passed, out of " + str(runs) + ".",
        "",
        "| Check | v1 (patterns only) | v2 (patterns + style targets) |",
        "|---|---|---|",
    ]
    for m in METRICS:
        lines.append(f"| {m} | {totals[PROMPTS[0]][m]}/{runs} | {totals[PROMPTS[1]][m]}/{runs} |")
    better = sum(totals[PROMPTS[1]][m] - totals[PROMPTS[0]][m] for m in METRICS)
    verdict = "helped" if better > 0 else ("made no difference" if better == 0 else "did NOT help")
    lines += ["", f"Overall, adding the style targets **{verdict}** (net {better:+d} passed checks across all metrics)."]
    out = ROOT / "prompt-comparison.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
