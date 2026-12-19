"""Pandas analytics for the Social Media Post Performance Analyzer (AI-25).

Every number the app shows or sends to the AI (engagement score, totals,
averages, best posting day/hour, caption statistics) is computed here with
pandas. The LLM never counts, averages or filters anything.
"""
from __future__ import annotations

import re

import pandas as pd

REQUIRED_COLUMNS = [
    "post_id",
    "platform",
    "post_type",
    "posted_at",
    "caption",
    "likes",
    "comments",
    "shares",
]
NUMERIC_COLUMNS = ["likes", "comments", "shares"]

# Engagement score = likes + 2 x comments + 3 x shares
# (comments and shares take more effort than a like, so they weigh more).
WEIGHTS = {"likes": 1, "comments": 2, "shares": 3}

DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
KNOWN_PLATFORMS = {"instagram": "Instagram", "linkedin": "LinkedIn", "x": "X", "twitter": "X"}
KNOWN_POST_TYPES = {"image", "video", "carousel", "text"}

# Groups (a day or an hour) with fewer posts than this are ignored when picking
# the "best" slot, so one lucky post cannot win. Falls back to all groups.
MIN_POSTS_PER_GROUP = 2

HASHTAG_PATTERN = r"#\w+"
EMOJI_PATTERN = "[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F]"


class DataError(ValueError):
    """Raised with a user-friendly message when the uploaded data is unusable."""


# --------------------------------------------------------------------------- #
# Loading and validation
# --------------------------------------------------------------------------- #
def read_csv(source) -> pd.DataFrame:
    """Read a CSV from a path or file-like object with clear error messages."""
    try:
        return pd.read_csv(source)
    except pd.errors.EmptyDataError:
        raise DataError(
            "The file is empty. Upload a CSV with a header row and at least one post."
        ) from None
    except (pd.errors.ParserError, UnicodeDecodeError):
        raise DataError(
            "Could not read this file as a CSV. Upload a comma-separated .csv file saved as UTF-8."
        ) from None


def validate(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Check columns, clean types and drop unusable rows.

    Returns (clean_dataframe, warnings). Raises DataError for a wrong or empty file.
    """
    warnings: list[str] = []
    df = raw.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataError(
            f"Missing required column(s): {', '.join(missing)}. "
            f"The CSV must contain: {', '.join(REQUIRED_COLUMNS)}."
        )
    if df.empty:
        raise DataError("The file has the right columns but no rows. Add at least one post.")

    df = df[REQUIRED_COLUMNS].copy()
    df["post_id"] = df["post_id"].astype(str).str.strip()
    df["platform"] = df["platform"].astype(str).str.strip()
    df["post_type"] = df["post_type"].astype(str).str.strip().str.title()
    df["caption"] = df["caption"].fillna("").astype(str)

    # Normalise platform names (e.g. "instagram" -> "Instagram", "Twitter" -> "X")
    df["platform"] = df["platform"].map(lambda p: KNOWN_PLATFORMS.get(p.lower(), p))

    df["posted_at"] = pd.to_datetime(df["posted_at"], errors="coerce", format="mixed")
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    bad_date = df["posted_at"].isna()
    bad_number = df[NUMERIC_COLUMNS].isna().any(axis=1)
    negative = (df[NUMERIC_COLUMNS].fillna(0) < 0).any(axis=1)
    duplicate = df.duplicated("post_id", keep="first")

    for mask, message in [
        (bad_date, "row(s) dropped: posted_at is not a valid date/time"),
        (bad_number & ~bad_date, "row(s) dropped: likes, comments or shares is not a number"),
        (negative & ~bad_date & ~bad_number, "row(s) dropped: negative likes, comments or shares"),
        (duplicate & ~bad_date & ~bad_number & ~negative, "row(s) dropped: duplicate post_id"),
    ]:
        if mask.any():
            warnings.append(f"{int(mask.sum())} {message}.")

    df = df[~(bad_date | bad_number | negative | duplicate)].copy()
    if df.empty:
        raise DataError(
            "No usable rows left after cleaning. Check the date format in posted_at "
            "(for example 2026-03-13 18:30:00) and that likes, comments and shares are numbers."
        )

    for col in NUMERIC_COLUMNS:
        df[col] = df[col].astype(int)

    unknown_platforms = sorted(set(df["platform"]) - set(KNOWN_PLATFORMS.values()))
    if unknown_platforms:
        warnings.append(
            f"Unexpected platform value(s) kept as they are: {', '.join(unknown_platforms)}."
        )
    unknown_types = sorted({t for t in df["post_type"] if t.lower() not in KNOWN_POST_TYPES})
    if unknown_types:
        warnings.append(f"Unexpected post_type value(s) kept as they are: {', '.join(unknown_types)}.")
    if len(df) < 30:
        warnings.append(
            f"Only {len(df)} usable posts. Results are more reliable with 100 or more."
        )
    return df.reset_index(drop=True), warnings


# --------------------------------------------------------------------------- #
# Engagement and best time
# --------------------------------------------------------------------------- #
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engagement score, weekday name and hour columns."""
    out = df.copy()
    out["engagement"] = sum(out[col] * weight for col, weight in WEIGHTS.items())
    out["day"] = out["posted_at"].dt.day_name()
    out["hour"] = out["posted_at"].dt.hour
    return out


def engagement_by(df: pd.DataFrame, column: str, order: list | None = None) -> pd.DataFrame:
    """Average and total engagement and post count per value of `column`."""
    grouped = df.groupby(column)["engagement"].agg(
        avg_engagement="mean", total_engagement="sum", posts="count"
    )
    if order is not None:
        grouped = grouped.reindex(order)
    grouped = grouped.fillna(0)
    grouped["avg_engagement"] = grouped["avg_engagement"].round(1)
    grouped["total_engagement"] = grouped["total_engagement"].astype(int)
    grouped["posts"] = grouped["posts"].astype(int)
    return grouped


def _best_group(df: pd.DataFrame, column: str) -> tuple[object, float]:
    stats = df.groupby(column)["engagement"].agg(mean="mean", count="count")
    eligible = stats[stats["count"] >= MIN_POSTS_PER_GROUP]
    if eligible.empty:
        eligible = stats
    # Stable sort: highest mean, then most posts; remaining ties keep label order.
    eligible = eligible.sort_values(["mean", "count"], ascending=[False, False], kind="mergesort")
    return eligible.index[0], float(eligible.iloc[0]["mean"])


def best_time_slot(df: pd.DataFrame) -> dict:
    """Best posting day and hour by average engagement, e.g. 'Friday 19:00'."""
    day, day_mean = _best_group(df, "day")
    hour, hour_mean = _best_group(df, "hour")
    hour = int(hour)
    return {
        "day": str(day),
        "hour": hour,
        "label": f"{day} {hour:02d}:00",
        "day_avg_engagement": round(day_mean, 1),
        "hour_avg_engagement": round(hour_mean, 1),
    }


# --------------------------------------------------------------------------- #
# Top posts and caption patterns
# --------------------------------------------------------------------------- #
def top_posts(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Top n posts by engagement. Posts with zero engagement are never 'top' posts."""
    pool = df[df["engagement"] > 0]
    return pool.sort_values(["engagement", "post_id"], ascending=[False, True]).head(n)


def caption_features(captions: pd.Series) -> pd.DataFrame:
    """Per-caption length, hashtag, question and emoji statistics."""
    s = captions.fillna("").astype(str)
    return pd.DataFrame(
        {
            "chars": s.str.len(),
            "words": s.str.split().str.len(),
            "hashtags": s.str.count(HASHTAG_PATTERN),
            "has_question": s.str.contains(r"\?", regex=True),
            "emojis": s.str.count(EMOJI_PATTERN),
        }
    )


def _summarise(features: pd.DataFrame) -> dict:
    return {
        "avg_chars": round(float(features["chars"].mean()), 1),
        "avg_words": round(float(features["words"].mean()), 1),
        "avg_hashtags": round(float(features["hashtags"].mean()), 1),
        "pct_with_question": round(float(features["has_question"].mean() * 100)),
        "avg_emojis": round(float(features["emojis"].mean()), 1),
    }


def caption_patterns(top: pd.DataFrame, everything: pd.DataFrame) -> dict:
    """Compare caption style of the top posts with all posts (all computed in pandas)."""
    top_features = caption_features(top["caption"])
    tags = (
        top["caption"].str.findall(HASHTAG_PATTERN).explode().dropna().str.lower().value_counts()
    )
    return {
        "top_posts_analysed": int(len(top)),
        "top_posts": _summarise(top_features),
        "all_posts": _summarise(caption_features(everything["caption"])),
        "most_common_hashtags_in_top_posts": [f"{tag} ({n}x)" for tag, n in tags.head(5).items()],
    }


def style_targets(patterns: dict) -> dict:
    """Numeric style targets for new captions, derived from the top-post patterns."""
    top = patterns["top_posts"]
    return {
        "hashtags": int(round(top["avg_hashtags"])),
        "chars_min": int(top["avg_chars"] * 0.75),
        "chars_max": int(top["avg_chars"] * 1.25),
        "question_share_pct": top["pct_with_question"],
        "use_question": top["pct_with_question"] >= 50,
    }
