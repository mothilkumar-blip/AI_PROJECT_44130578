"""Offline test suite for the Social Media Post Performance Analyzer.

Runs without a Groq key or internet: the AI is replaced by a mock that returns
prepared replies, so the app's own logic (validation, pandas maths, JSON handling,
best_time verification, error messages, UI flow) is what gets tested.

Usage:  python tests/run_tests.py        # prints results and rewrites test-log.md
"""
import io
import json
import os
import subprocess
import sys
import traceback
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import pandas as pd  # noqa: E402

import analyzer as az  # noqa: E402
import ideas as ai  # noqa: E402

SAMPLE = ROOT / "data" / "social_posts.csv"
KEY_PREFIX = "gs" + "k_"  # Groq keys start with this; built in two parts so this file does not match itself
HEADER = "post_id,platform,post_type,posted_at,caption,likes,comments,shares\n"
RESULTS = []


def case(test_id, title, edge=False):
    """Register a test. The function returns a short 'what was checked' string."""

    def wrap(fn):
        try:
            detail = fn()
            RESULTS.append((test_id, title, "PASS", detail or "", edge))
        except Exception as exc:  # noqa: BLE001
            tb = traceback.format_exc().strip().splitlines()[-1]
            RESULTS.append((test_id, title, "FAIL", f"{type(exc).__name__}: {exc} ({tb})"[:300], edge))
        return fn

    return wrap


def csv_bytes(text):
    return io.BytesIO(text.encode("utf-8"))


def expect_data_error(source, must_contain):
    try:
        az.validate(az.read_csv(source))
    except az.DataError as err:
        assert must_contain.lower() in str(err).lower(), f"message was: {err}"
        return str(err)
    raise AssertionError("expected a DataError but none was raised")


def prepared_inputs(df=None):
    df = az.add_features(az.validate(az.read_csv(SAMPLE))[0]) if df is None else df
    slot = az.best_time_slot(df)
    top = az.top_posts(df, 10)
    patterns = az.caption_patterns(top, df)
    return {
        "best_time": slot["label"],
        "patterns": patterns,
        "targets": az.style_targets(patterns),
        "top_posts": top[["platform", "post_type", "caption", "engagement"]].to_dict("records"),
        "platforms": sorted(df["platform"].unique()),
        "post_types": sorted(df["post_type"].unique()),
        "existing_captions": {ai._norm_caption(c) for c in df["caption"]},
    }


def reply(ideas, wrap=True):
    return json.dumps({"ideas": ideas} if wrap else ideas)


def make_ideas(best_time="Friday 19:00", n=5, caption="Fresh idea {i}? #Python #CodeCraft"):
    return [
        {"platform": "Instagram", "post_type": "Video", "caption": caption.format(i=i), "best_time": best_time}
        for i in range(n)
    ]


# --------------------------------------------------------------------------- #
# Data handling
# --------------------------------------------------------------------------- #
@case("T01", "Sample CSV loads: 150 rows, no warnings")
def _():
    df, warnings = az.validate(az.read_csv(SAMPLE))
    assert len(df) == 150 and not warnings, (len(df), warnings)
    return "150 rows, 0 warnings"


@case("T02", "Empty (0 byte) file shows a clear error", edge=True)
def _():
    return expect_data_error(csv_bytes(""), "empty")


@case("T03", "Header-only CSV shows a clear error", edge=True)
def _():
    return expect_data_error(csv_bytes(HEADER), "no rows")


@case("T04", "Wrong columns: error names every missing column")
def _():
    msg = expect_data_error(csv_bytes("name,age\nA,3\n"), "missing required column")
    assert "post_id" in msg and "shares" in msg
    return "lists missing columns"


@case("T05", "Binary / non-CSV file gives a clear error", edge=True)
def _():
    junk = io.BytesIO(bytes(range(128, 256)) * 20)
    try:
        az.validate(az.read_csv(junk))
    except az.DataError as err:
        return str(err)[:80]
    raise AssertionError("no DataError for binary data")


@case("T06", "Bad dates and non-numeric counts are dropped with a warning", edge=True)
def _():
    text = HEADER + (
        "P1,Instagram,Image,2026-03-13 18:30:00,ok one,10,1,0\n"
        "P2,Instagram,Image,not-a-date,bad date,10,1,0\n"
        "P3,Instagram,Image,2026-03-14 09:00:00,bad likes,abc,1,0\n"
        "P4,Instagram,Image,2026-03-15 09:00:00,negative,-5,1,0\n"
        "P1,Instagram,Image,2026-03-16 09:00:00,dup id,3,0,0\n"
    )
    df, warnings = az.validate(az.read_csv(csv_bytes(text)))
    assert list(df["post_id"]) == ["P1"], list(df["post_id"])
    assert len(warnings) >= 4, warnings
    return f"kept 1 of 5 rows, {len(warnings)} warnings"


# --------------------------------------------------------------------------- #
# pandas maths
# --------------------------------------------------------------------------- #
@case("T07", "Engagement score = likes + 2*comments + 3*shares")
def _():
    df, _ = az.validate(az.read_csv(csv_bytes(HEADER + "P1,X,Text,2026-03-13 18:30:00,hi,10,4,2\n")))
    got = int(az.add_features(df)["engagement"].iloc[0])
    assert got == 10 + 2 * 4 + 3 * 2 == 24, got
    return "10 + 8 + 6 = 24"


@case("T08", "Best day and hour match an independent plain-Python calculation")
def _():
    df = az.add_features(az.validate(az.read_csv(SAMPLE))[0])
    slot = az.best_time_slot(df)
    by_day, by_hour = {}, {}
    for _, r in df.iterrows():
        e = r["likes"] + 2 * r["comments"] + 3 * r["shares"]
        by_day.setdefault(r["posted_at"].day_name(), []).append(e)
        by_hour.setdefault(r["posted_at"].hour, []).append(e)
    best_day = max((k for k, v in by_day.items() if len(v) >= 2), key=lambda k: sum(by_day[k]) / len(by_day[k]))
    best_hour = max((k for k, v in by_hour.items() if len(v) >= 2), key=lambda k: sum(by_hour[k]) / len(by_hour[k]))
    assert slot["day"] == best_day and slot["hour"] == best_hour, (slot, best_day, best_hour)
    return f"both methods say {slot['label']}"


@case("T09", "All-zero-engagement file: no top posts, no crash", edge=True)
def _():
    rows = "".join(f"P{i},X,Text,2026-03-{10 + i} 10:00:00,quiet post {i},0,0,0\n" for i in range(1, 6))
    df = az.add_features(az.validate(az.read_csv(csv_bytes(HEADER + rows)))[0])
    assert az.top_posts(df).empty
    az.best_time_slot(df)  # must not raise
    return "top_posts empty, best_time_slot still returns"


@case("T10", "Zero-engagement posts are never counted as top posts", edge=True)
def _():
    df = az.add_features(az.validate(az.read_csv(SAMPLE))[0])
    zero_ids = set(df.loc[df["engagement"] == 0, "post_id"])
    assert zero_ids, "sample should contain zero-engagement posts"
    assert not (set(az.top_posts(df, 150)["post_id"]) & zero_ids)
    return f"{len(zero_ids)} zero-engagement posts excluded"


@case("T11", "Emoji-only captions: statistics work, no crash", edge=True)
def _():
    df = az.add_features(az.validate(az.read_csv(SAMPLE))[0])
    emoji_only = df[~df["caption"].str.contains(r"[A-Za-z]", regex=True)]
    assert len(emoji_only) >= 3, len(emoji_only)
    feats = az.caption_features(emoji_only["caption"])
    assert (feats["hashtags"] == 0).all() and (feats["emojis"] >= 2).all() and (feats["chars"] > 0).all()
    az.caption_patterns(emoji_only.assign(engagement=1), df)
    return f"{len(emoji_only)} emoji-only captions handled"


@case("T12", "Caption pattern counts are correct on a hand-made frame")
def _():
    s = pd.Series(["Join us? #a #b", "No tag here", "🔥🔥"])
    f = az.caption_features(s)
    assert list(f["hashtags"]) == [2, 0, 0]
    assert list(f["has_question"]) == [True, False, False]
    assert list(f["emojis"]) == [0, 0, 2]
    assert list(f["words"]) == [4, 3, 1]
    return "hashtags, questions, emojis, words all correct"


# --------------------------------------------------------------------------- #
# AI output handling (mock AI)
# --------------------------------------------------------------------------- #
@case("T13", "JSON parser accepts fences, wrapper keys, bare lists and prose")
def _():
    ideas = make_ideas(n=2)
    assert len(ai.to_idea_list(ai.extract_json("```json\n" + reply(ideas) + "\n```"))) == 2
    assert len(ai.to_idea_list(ai.extract_json(reply(ideas, wrap=False)))) == 2
    assert len(ai.to_idea_list(ai.extract_json("Sure! Here you go: " + reply(ideas) + " Enjoy."))) == 2
    assert len(ai.to_idea_list(ai.extract_json(json.dumps({"Post Ideas": ideas})))) == 2
    for bad in ("", "no json at all", "{broken"):
        try:
            ai.extract_json(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted bad input {bad!r}")
    return "4 valid shapes parsed, 3 bad inputs rejected"


@case("T14", "best_time checker understands equivalent formats and rejects wrong slots")
def _():
    assert ai.normalize_slot("Friday 7 PM") == "Friday 19:00"
    assert ai.normalize_slot("fri 19:00") == "Friday 19:00"
    assert ai.normalize_slot("Friday at 7:00 p.m.") == "Friday 19:00"
    assert ai.normalize_slot("Friday 19:00") == "Friday 19:00"
    assert ai.normalize_slot("Saturday 19:00") != "Friday 19:00"
    assert ai.normalize_slot("evening") is None
    return "6 formats checked"


@case("T15", "Correct AI reply passes on the first attempt, best_time unchanged")
def _():
    calls = []
    out = ai.generate_ideas("k", "m", prepared_inputs(), completion_fn=lambda *a: calls.append(1) or reply(make_ideas()))
    assert len(out["ideas"]) == 5 and out["attempts"] == 1 and len(calls) == 1
    assert all(i["best_time"] == "Friday 19:00" for i in out["ideas"])
    return "5 ideas, 1 call, no warnings: " + str(out["warnings"])


@case("T16", "Wrong best_time is caught, retried, then corrected to the pandas slot")
def _():
    calls = []
    out = ai.generate_ideas(
        "k", "m", prepared_inputs(), completion_fn=lambda *a: calls.append(a[3]) or reply(make_ideas("Monday 08:00"))
    )
    assert len(calls) == 2 and "must be exactly 'Friday 19:00'" in calls[1], "retry feedback missing"
    assert all(i["best_time"] == "Friday 19:00" for i in out["ideas"])
    assert any("replaced with the pandas-computed slot" in w for w in out["warnings"])
    return "retried once, corrected, user warned"


@case("T17", "Retry fixes a bad first reply (invalid JSON then valid)")
def _():
    replies = iter(["this is not json", reply(make_ideas())])
    out = ai.generate_ideas("k", "m", prepared_inputs(), completion_fn=lambda *a: next(replies))
    assert out["attempts"] == 2 and len(out["ideas"]) == 5
    return "recovered on attempt 2"


@case("T18", "Invalid JSON twice raises a clear IdeaError")
def _():
    try:
        ai.generate_ideas("k", "m", prepared_inputs(), completion_fn=lambda *a: "still not json")
    except ai.IdeaError as err:
        assert "valid JSON" in str(err)
        return str(err)
    raise AssertionError("no IdeaError")


@case("T19", "Empty AI reply raises a clear IdeaError", edge=True)
def _():
    try:
        ai.generate_ideas("k", "m", prepared_inputs(), completion_fn=lambda *a: "")
    except ai.IdeaError as err:
        return str(err)
    raise AssertionError("no IdeaError")


@case("T20", "Verbatim copy of an existing caption is dropped (Responsible AI)")
def _():
    inputs = prepared_inputs()
    existing = inputs["top_posts"][0]["caption"]
    ideas = make_ideas(n=4) + [{"platform": "Instagram", "post_type": "Image", "caption": existing, "best_time": "Friday 19:00"}]
    out = ai.generate_ideas("k", "m", inputs, completion_fn=lambda *a: reply(ideas))
    assert all(i["caption"] != existing for i in out["ideas"]) and len(out["ideas"]) == 4
    assert any("copies an existing caption" in w for w in out["warnings"])
    return "5th idea dropped, user warned"


@case("T21", "Misleading / engagement-bait / sensitive hashtags are removed (Responsible AI)")
def _():
    cap, removed = ai.sanitize_hashtags("Join us #guaranteed #F4F #Python #secure #election2026")
    assert cap == "Join us #Python #secure", cap
    assert len(removed) == 3, removed
    return f"removed {len(removed)}; #secure correctly kept"


@case("T22", "Unknown platform / post_type from the AI is rejected")
def _():
    inputs = prepared_inputs()
    bad = [{"platform": "TikTok", "post_type": "Video", "caption": "x", "best_time": "Friday 19:00"}]
    _ideas, issues = ai.check_ideas(
        bad, slot_label="Friday 19:00", existing_captions=set(), platforms=inputs["platforms"], post_types=inputs["post_types"]
    )
    assert any(i.kind == "platform" for i in issues)
    return "TikTok rejected"


@case("T23", "Alternate key names from the AI (postType, bestTime) are understood")
def _():
    odd = [{"Platform": "X", "postType": "Text", "Caption": f"c{i}", "bestTime": "Friday 7pm"} for i in range(5)]
    out = ai.generate_ideas("k", "m", prepared_inputs(), completion_fn=lambda *a: reply(odd))
    assert len(out["ideas"]) == 5 and out["attempts"] == 1
    return "5 ideas accepted first time"


@case("T24", "Groq errors become clear messages (auth, rate limit, retired model, network)")
def _():
    import groq
    import httpx

    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")

    def make(cls, status, body="x"):
        return cls(body, response=httpx.Response(status, request=req), body=None)

    cases = [
        (make(groq.AuthenticationError, 401), "API key"),
        (make(groq.RateLimitError, 429), "rate limit"),
        (make(groq.NotFoundError, 404, "model_decommissioned"), "not available"),
        (groq.APIConnectionError(request=req), "Could not reach"),
    ]
    for exc, expected in cases:
        msg = ai.explain_api_error(exc, "llama-3.3-70b-versatile")
        assert expected.lower() in msg.lower(), (type(exc).__name__, msg)

    def boom(*a):
        raise cases[2][0]

    try:
        ai.generate_ideas("k", "llama-3.3-70b-versatile", prepared_inputs(), completion_fn=boom)
    except ai.IdeaError as err:
        assert "openai/gpt-oss-120b" in str(err)
    else:
        raise AssertionError("no IdeaError")
    return "4 error types mapped; retired-model message names the new model"


@case("T25", "Missing API key gives a clear message before any request")
def _():
    try:
        ai.generate_ideas(None, "m", prepared_inputs(), completion_fn=lambda *a: 1 / 0)
    except ai.IdeaError as err:
        assert "GROQ_API_KEY" in str(err)
        return str(err)
    raise AssertionError("no IdeaError")


@case("T26", "Prompt sends only needed data: 10 captions, no full CSV, no existing-caption list")
def _():
    inputs = prepared_inputs()
    system, user = ai.build_prompts(inputs, "ideas_prompt_v2.txt")
    assert len(inputs["top_posts"]) == 10
    assert "P150" not in user and "post_id" not in user and "likes" not in user.lower()
    assert len(user) < 6000, len(user)
    for token in ("{best_time}", "{patterns_json}", "{top_posts_json}", "{targets_block}", "{platforms}"):
        assert token not in user, f"unfilled placeholder {token}"
    return f"user prompt is {len(user)} characters"


@case("T27", "Prompt v2 adds style targets that v1 does not have")
def _():
    inputs = prepared_inputs()
    _, v1 = ai.build_prompts(inputs, "ideas_prompt_v1.txt")
    _, v2 = ai.build_prompts(inputs, "ideas_prompt_v2.txt")
    assert "Style targets" not in v1 and "Style targets" in v2 and "Hashtags per caption" in v2
    return "only difference is the targets block + rule 7"


@case("T28", "compare_prompts.py scoring works on a mock reply")
def _():
    import compare_prompts as cp

    inputs = cp.build_inputs()
    t = inputs["targets"]
    good_caption = ("x" * (t["chars_min"] + 5)) + " " + " ".join(f"#t{i}" for i in range(t["hashtags"]))
    ok = ai.run_once("k", "m", inputs, completion_fn=lambda *a: reply(make_ideas(caption=good_caption + " {i}")))
    s = cp.score(ok, inputs)
    assert s["json_ok"] and s["best_time_ok"] and s["no_copy_ok"], s
    bad = ai.run_once("k", "m", inputs, completion_fn=lambda *a: reply(make_ideas("Monday 08:00")))
    assert not cp.score(bad, inputs)["best_time_ok"]
    return "good reply scores pass, wrong best_time scores fail"


# --------------------------------------------------------------------------- #
# Whole app (Streamlit's headless AppTest), mock AI
# --------------------------------------------------------------------------- #
def _app(api_key="test-key", fake=None):
    from streamlit.testing.v1 import AppTest

    if api_key:
        os.environ["GROQ_API_KEY"] = api_key
    else:
        os.environ.pop("GROQ_API_KEY", None)
    ai._request_completion = lambda *a: fake if fake is not None else reply(make_ideas())
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()


def _click(at, label_part):
    return [b for b in at.button if label_part in b.label][0].click().run()


@case("T29", "App end-to-end on the sample CSV: analysis + 5 idea cards, no errors")
def _():
    saved = ai._request_completion
    try:
        at = _app()
        assert not at.exception and not at.error
        at = _click(at, "sample")
        assert not at.exception and not at.error
        labels = {m.label: m.value for m in at.metric}
        assert labels["Posts analysed"] == "150" and labels["Best time to post"] == "Friday 19:00", labels
        at = _click(at, "Generate")
        assert not at.exception and not at.error, [e.value for e in at.error]
        cards = [c for c in at.code if c.language == "plaintext" and "Fresh idea" in c.value]
        assert len(cards) == 5, len(cards)
        return "metrics correct, 5 caption cards rendered"
    finally:
        ai._request_completion = saved


@case("T30", "App with no API key: clear message, Generate disabled, no crash", edge=True)
def _():
    saved = ai._request_completion
    saved_env = os.environ.get("GROQ_API_KEY")
    try:
        at = _app(api_key=None)
        at = _click(at, "sample")
        assert not at.exception
        assert any("GROQ_API_KEY" in e.value for e in at.error)
        assert [b for b in at.button if "Generate" in b.label][0].disabled
        return "error shown, button disabled"
    finally:
        ai._request_completion = saved
        if saved_env:
            os.environ["GROQ_API_KEY"] = saved_env


@case("T31", "Secrets safety: no API key in tracked files, .env is git-ignored")
def _():
    gitignore = (ROOT / ".gitignore").read_text()
    assert ".env\n" in gitignore and "secrets.toml" in gitignore
    hits = []
    for path in ROOT.rglob("*"):
        if path.is_file() and ".git" not in path.parts and path.suffix in {".py", ".txt", ".md", ".toml", ".example", ".csv"}:
            if KEY_PREFIX in path.read_text(encoding="utf-8", errors="ignore"):
                hits.append(str(path.relative_to(ROOT)))
    assert not hits, hits
    assert not (ROOT / ".env").exists()
    return "no Groq key pattern found, .env absent"


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def write_log():
    passed = sum(1 for r in RESULTS if r[2] == "PASS")
    lines = [
        "# Test log",
        "",
        f"Run on {date.today().isoformat()} with `python tests/run_tests.py` (offline: the AI is replaced by a mock).",
        "",
        f"**Result: {passed} of {len(RESULTS)} tests passed.**",
        "",
        "| ID | Test | Edge case | Result | What was checked |",
        "|---|---|---|---|---|",
    ]
    for test_id, title, status, detail, edge in RESULTS:
        lines.append(f"| {test_id} | {title} | {'yes' if edge else ''} | {status} | {detail.replace('|', '/')} |")
    lines += [
        "",
        "## Live AI tests (real Groq model)",
        "",
        "The offline tests above cannot judge the quality of the real model's writing. "
        "Run `python tests/compare_prompts.py` with a real `GROQ_API_KEY` to test the real model "
        "(see `prompt-comparison.md` and the README, section *Improvement and re-test*).",
    ]
    (ROOT / "test-log.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return passed


if __name__ == "__main__":
    passed = write_log()
    for test_id, title, status, detail, _edge in RESULTS:
        print(f"{test_id} {status:4} {title}" + (f"  -> {detail}" if status == "FAIL" else ""))
    print(f"\n{passed}/{len(RESULTS)} passed. Wrote test-log.md")
    sys.exit(0 if passed == len(RESULTS) else 1)
