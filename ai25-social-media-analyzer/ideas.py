"""Groq-powered post idea generation with strict checks on the AI output.

Flow: build a compact prompt from pandas results -> call Groq -> parse JSON ->
verify every idea (fields, platform, post_type, best_time, no verbatim copies) ->
retry once with feedback -> fix or drop whatever still fails and tell the user.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

PROMPT_DIR = Path(__file__).parent / "prompts"
DEFAULT_MODEL = "openai/gpt-oss-120b"
DEFAULT_PROMPT = "ideas_prompt_v2.txt"
SYSTEM_PROMPT_FILE = "system_prompt.txt"
N_IDEAS = 5
MAX_ATTEMPTS = 2
IDEA_KEYS = ["platform", "post_type", "caption", "best_time"]

DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


class IdeaError(Exception):
    """Raised with a message that is safe to show to the user."""


# --------------------------------------------------------------------------- #
# Hashtag safety check (Responsible AI)
# --------------------------------------------------------------------------- #
# A tag is flagged if it equals or starts with one of these terms (after '#',
# lower-case). Prefix matching avoids false alarms such as #secure for "cure".
# This is a simple keyword screen, not a complete moderation system.
BLOCKED_HASHTAG_TERMS = {
    "misleading": [
        "guaranteed", "100percent", "miracle", "cure", "getrich", "riskfree",
        "nosideeffect", "instantresult", "overnightsuccess", "sureshot",
    ],
    "engagement bait": [
        "f4f", "l4l", "s4s", "followforfollow", "followback", "likeforlike",
        "like4like", "follow4follow", "sub4sub", "spam4spam",
    ],
    "sensitive": [
        "election", "vote4", "politic", "religion", "caste", "hindu", "muslim",
        "christian", "sikh", "jihad", "racist", "nsfw", "18plus", "suicide",
        "selfharm", "drugs",
    ],
}
HASHTAG_RE = re.compile(r"#\w+")


def flag_hashtag(tag: str) -> str | None:
    """Return the reason a hashtag is flagged, or None if it looks fine."""
    word = tag.lstrip("#").lower()
    for reason, terms in BLOCKED_HASHTAG_TERMS.items():
        if any(word == t or word.startswith(t) for t in terms):
            return reason
    return None


def sanitize_hashtags(caption: str) -> tuple[str, list[str]]:
    """Remove flagged hashtags from a caption. Returns (caption, removed_tags)."""
    removed: list[str] = []

    def _check(match: re.Match) -> str:
        reason = flag_hashtag(match.group(0))
        if reason:
            removed.append(f"{match.group(0)} ({reason})")
            return ""
        return match.group(0)

    cleaned = HASHTAG_RE.sub(_check, caption)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip(), removed


# --------------------------------------------------------------------------- #
# Parsing the AI reply
# --------------------------------------------------------------------------- #
def extract_json(text: str):
    """Parse JSON from a model reply, tolerating code fences and surrounding prose."""
    if not text or not text.strip():
        raise ValueError("The AI returned an empty reply.")
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    openers = [
        (cleaned.find(o), o, c) for o, c in (("{", "}"), ("[", "]")) if cleaned.find(o) != -1
    ]
    for start, _open, close in sorted(openers):
        end = cleaned.rfind(close)
        if end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError("The AI reply did not contain valid JSON.")


_KEY_ALIASES = {
    "platform": "platform",
    "posttype": "post_type",
    "type": "post_type",
    "caption": "caption",
    "text": "caption",
    "besttime": "best_time",
    "postingtime": "best_time",
    "time": "best_time",
}


def _squash(key: object) -> str:
    return re.sub(r"[\s_\-]", "", str(key)).lower()


def _normalize_keys(item: dict) -> dict:
    out = {}
    for key, value in item.items():
        out[_KEY_ALIASES.get(_squash(key), str(key))] = value
    return out


def to_idea_list(data) -> list:
    """Accept {"ideas": [...]}, another wrapper key, or a bare list."""
    if isinstance(data, dict):
        lowered = {_squash(k): v for k, v in data.items()}
        for key in ("ideas", "postideas", "posts", "results"):
            if isinstance(lowered.get(key), list):
                return lowered[key]
        lists = [v for v in data.values() if isinstance(v, list)]
        if len(lists) == 1:
            return lists[0]
        if "caption" in lowered:
            return [data]
        raise ValueError('The JSON has no "ideas" list.')
    if isinstance(data, list):
        return data
    raise ValueError("The JSON is not a list of ideas.")


# --------------------------------------------------------------------------- #
# best_time verification
# --------------------------------------------------------------------------- #
_DAY_RE = re.compile(
    r"\b(monday|mon|tuesday|tues|tue|wednesday|wed|thursday|thurs|thur|thu|"
    r"friday|fri|saturday|sat|sunday|sun)\b",
    re.I,
)
_TIME_12H_RE = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*([ap])\.?m\b\.?", re.I)
_TIME_24H_RE = re.compile(r"\b(\d{1,2}):(\d{2})\b")


def normalize_slot(text: object) -> str | None:
    """Turn 'Friday 7 PM', 'fri 19:00' etc. into 'Friday 19:00'. None if unreadable."""
    s = str(text)
    day_match = _DAY_RE.search(s)
    if not day_match:
        return None
    day = next(d for d in DAY_NAMES if d.lower().startswith(day_match.group(1).lower()[:3]))
    m12 = _TIME_12H_RE.search(s)
    if m12:
        hour = int(m12.group(1)) % 12 + (12 if m12.group(3).lower() == "p" else 0)
        minute = int(m12.group(2) or 0)
    else:
        m24 = _TIME_24H_RE.search(s)
        if not m24:
            return None
        hour, minute = int(m24.group(1)), int(m24.group(2))
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    return f"{day} {hour:02d}:{minute:02d}"


def _norm_caption(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


# --------------------------------------------------------------------------- #
# Checking ideas
# --------------------------------------------------------------------------- #
@dataclass
class Issue:
    kind: str  # structure | platform | post_type | copy | best_time | count
    message: str
    index: int | None = None


@dataclass
class RunResult:
    ideas: list | None
    issues: list = field(default_factory=list)
    error: str | None = None
    raw: str = ""


def check_ideas(
    raw_ideas: list,
    *,
    slot_label: str,
    existing_captions: set[str],
    platforms: list[str],
    post_types: list[str],
) -> tuple[list[dict], list[Issue]]:
    """Normalise each idea and list every problem found. Pure function (easy to test)."""
    ideas: list[dict] = []
    issues: list[Issue] = []
    platform_map = {p.lower(): p for p in platforms}
    type_map = {t.lower(): t for t in post_types}

    if len(raw_ideas) != N_IDEAS:
        issues.append(Issue("count", f"Expected exactly {N_IDEAS} ideas but got {len(raw_ideas)}."))

    for i, item in enumerate(raw_ideas, start=1):
        if not isinstance(item, dict):
            issues.append(Issue("structure", f"Idea {i} is not a JSON object.", i))
            continue
        item = _normalize_keys(item)
        missing = [k for k in IDEA_KEYS if not str(item.get(k, "")).strip()]
        if missing:
            issues.append(Issue("structure", f"Idea {i} is missing: {', '.join(missing)}.", i))
            continue

        idea = {k: str(item[k]).strip() for k in IDEA_KEYS}
        platform = platform_map.get(idea["platform"].lower())
        if platform is None:
            issues.append(
                Issue("platform", f"Idea {i} platform '{idea['platform']}' must be one of: {', '.join(platforms)}.", i)
            )
            continue
        post_type = type_map.get(idea["post_type"].lower())
        if post_type is None:
            issues.append(
                Issue("post_type", f"Idea {i} post_type '{idea['post_type']}' must be one of: {', '.join(post_types)}.", i)
            )
            continue
        idea["platform"], idea["post_type"] = platform, post_type

        if _norm_caption(idea["caption"]) in existing_captions:
            issues.append(Issue("copy", f"Idea {i} copies an existing caption word for word. Write a new caption.", i))
            continue

        if normalize_slot(idea["best_time"]) != slot_label:
            issues.append(
                Issue("best_time", f"Idea {i} best_time '{idea['best_time']}' must be exactly '{slot_label}'.", i)
            )
        ideas.append(idea)
    return ideas, issues


# --------------------------------------------------------------------------- #
# Prompt building and the Groq call
# --------------------------------------------------------------------------- #
def targets_block(targets: dict) -> str:
    question = (
        f"end with a question ({targets['question_share_pct']}% of the top posts do)"
        if targets["use_question"]
        else f"a question is optional (only {targets['question_share_pct']}% of the top posts have one)"
    )
    return "\n".join(
        [
            f"- Hashtags per caption: exactly {targets['hashtags']}",
            f"- Caption length: {targets['chars_min']} to {targets['chars_max']} characters including hashtags",
            f"- Question: {question}",
        ]
    )


def build_prompts(inputs: dict, prompt_file: str, feedback: str | None = None) -> tuple[str, str]:
    """Return (system_prompt, user_prompt). Only the data the prompt needs is sent."""
    system = (PROMPT_DIR / SYSTEM_PROMPT_FILE).read_text(encoding="utf-8").strip()
    user = (PROMPT_DIR / prompt_file).read_text(encoding="utf-8")
    values = {
        "n_ideas": str(N_IDEAS),
        "best_time": inputs["best_time"],
        "patterns_json": json.dumps(inputs["patterns"], ensure_ascii=False, indent=2),
        "top_posts_json": json.dumps(inputs["top_posts"], ensure_ascii=False, indent=2),
        "platforms": ", ".join(inputs["platforms"]),
        "post_types": ", ".join(inputs["post_types"]),
        "targets_block": targets_block(inputs["targets"]),
    }
    for key, value in values.items():
        user = user.replace("{" + key + "}", value)
    if feedback:
        user += "\n\nYour previous reply had these problems. Fix all of them and reply with the full JSON again:\n" + feedback
    return system, user.strip()


def _request_completion(api_key: str, model: str, system: str, user: str) -> str:
    """Call the Groq chat API and return the reply text."""
    import groq

    client = groq.Groq(api_key=api_key, timeout=60.0, max_retries=1)
    kwargs = dict(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0.7,
        max_completion_tokens=4000,
    )
    try:
        resp = client.chat.completions.create(**kwargs, response_format={"type": "json_object"})
    except groq.BadRequestError as exc:
        # Some models reject response_format; retry once without it.
        if "response_format" in str(exc).lower():
            resp = client.chat.completions.create(**kwargs)
        else:
            raise
    return resp.choices[0].message.content or ""


def explain_api_error(exc: Exception, model: str) -> str:
    """Turn a Groq/network exception into a clear message for the UI."""
    name = type(exc).__name__
    text = str(exc).lower()
    if name in {"AuthenticationError", "PermissionDeniedError"}:
        return "Groq rejected the API key. Check GROQ_API_KEY in your Secrets or .env file."
    if name == "NotFoundError" or (
        name == "BadRequestError" and any(w in text for w in ("decommission", "does not exist", "not found", "model"))
    ):
        return (
            f"The model '{model}' is not available on Groq (it may have been shut down). "
            f"Set GROQ_MODEL to a current model such as {DEFAULT_MODEL}."
        )
    if name == "RateLimitError":
        return "Groq rate limit reached. Wait a minute and try again."
    if name in {"APIConnectionError", "APITimeoutError"}:
        return "Could not reach the Groq API. Check your internet connection and try again."
    if name == "InternalServerError":
        return "Groq is having problems right now. Try again in a moment."
    return f"Groq API error ({name}): {str(exc)[:200]}"


def run_once(
    api_key: str,
    model: str,
    inputs: dict,
    *,
    prompt_file: str = DEFAULT_PROMPT,
    feedback: str | None = None,
    completion_fn=None,
) -> RunResult:
    """One request to the AI and a full check of its reply. No retry, no fixing."""
    fn = completion_fn or _request_completion
    system, user = build_prompts(inputs, prompt_file, feedback)
    try:
        raw = fn(api_key, model, system, user)
    except Exception as exc:  # noqa: BLE001 - mapped to a friendly message
        raise IdeaError(explain_api_error(exc, model)) from exc

    try:
        raw_ideas = to_idea_list(extract_json(raw))
    except ValueError as exc:
        return RunResult(None, [Issue("structure", str(exc))], error=str(exc), raw=raw)

    ideas, issues = check_ideas(
        raw_ideas,
        slot_label=inputs["best_time"],
        existing_captions=inputs["existing_captions"],
        platforms=inputs["platforms"],
        post_types=inputs["post_types"],
    )
    return RunResult(ideas, issues, raw=raw)


def generate_ideas(
    api_key: str | None,
    model: str,
    inputs: dict,
    *,
    prompt_file: str = DEFAULT_PROMPT,
    completion_fn=None,
) -> dict:
    """Generate and verify ideas. Returns {"ideas": [...], "warnings": [...], "attempts": n}."""
    if not api_key:
        raise IdeaError("GROQ_API_KEY is missing. Add it to Streamlit Secrets or a .env file.")

    feedback = None
    result = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        result = run_once(
            api_key, model, inputs, prompt_file=prompt_file, feedback=feedback, completion_fn=completion_fn
        )
        if not result.issues:
            break
        feedback = "\n".join(f"- {issue.message}" for issue in result.issues)

    assert result is not None
    if result.ideas is None:
        raise IdeaError(
            "The AI did not return valid JSON, even after a retry. Please click Generate again."
        )

    warnings: list[str] = []
    if attempt > 1:
        warnings.append("The first AI reply failed verification, so the app asked once more.")

    final: list[dict] = []
    dropped_kinds = {"structure", "platform", "post_type", "copy"}
    dropped_indexes = {i.index for i in result.issues if i.kind in dropped_kinds and i.index}
    for issue in result.issues:
        if issue.kind in dropped_kinds and issue.index:
            warnings.append(f"Dropped: {issue.message}")
        elif issue.kind == "count":
            warnings.append(issue.message)

    for idea in result.ideas[:N_IDEAS]:
        slot = normalize_slot(idea["best_time"])
        if slot != inputs["best_time"]:
            warnings.append(
                f"The AI suggested '{idea['best_time']}'; replaced with the pandas-computed slot "
                f"'{inputs['best_time']}'."
            )
            idea["best_time"] = inputs["best_time"]
        else:
            idea["best_time"] = inputs["best_time"]
        idea["caption"], removed = sanitize_hashtags(idea["caption"])
        if removed:
            warnings.append(f"Removed flagged hashtag(s): {', '.join(removed)}.")
        final.append(idea)

    if not final:
        raise IdeaError("None of the AI ideas passed the checks. Please click Generate again.")
    if len(final) < N_IDEAS:
        warnings.append(f"Only {len(final)} of {N_IDEAS} ideas passed the checks.")
    return {"ideas": final, "warnings": warnings, "attempts": attempt, "dropped": len(dropped_indexes)}
