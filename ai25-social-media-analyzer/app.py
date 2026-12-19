"""Social Media Post Performance Analyzer (T.I.M.E. Generative AI, mini-project AI-25).

Upload a post history CSV -> pandas finds what performs best -> Groq writes 5 new
post ideas in the same style, with best_time checked against the pandas result.
"""
import json
import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import analyzer as az
import ideas as ai

load_dotenv()

SAMPLE_PATH = Path(__file__).parent / "data" / "social_posts.csv"

st.set_page_config(page_title="Social Media Post Performance Analyzer", page_icon="📈", layout="wide")


def get_secret(name: str, default: str | None = None) -> str | None:
    """Read a setting from Streamlit secrets first, then from the environment / .env."""
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:  # no secrets file configured
        pass
    return os.getenv(name, default)


def bar_chart(data: pd.DataFrame, x: str, order: list | None, title: str, x_type: str = "N") -> None:
    chart = (
        alt.Chart(data.reset_index())
        .mark_bar()
        .encode(
            x=alt.X(f"{x}:{x_type}", sort=order, title=title),
            y=alt.Y("avg_engagement:Q", title="Average engagement score"),
            tooltip=[x, "avg_engagement", "posts"],
        )
    )
    st.altair_chart(chart, width="stretch")


api_key = get_secret("GROQ_API_KEY")
model = get_secret("GROQ_MODEL", ai.DEFAULT_MODEL)

# ----------------------------------------------------------------------------
# Header and sidebar
# ----------------------------------------------------------------------------
st.title("📈 Social Media Post Performance Analyzer")
st.caption(
    "Upload your post history, see which posts perform best, and get 5 data-backed "
    "post ideas written in your page's own style."
)

with st.sidebar:
    st.header("About")
    st.markdown(f"**Model:** `{model}`")
    st.markdown("**Groq API key:** " + ("✅ found" if api_key else "❌ missing"))
    st.markdown("**Engagement score**")
    st.code("likes + 2 × comments + 3 × shares", language=None)
    st.markdown("**Required CSV columns**")
    st.code("\n".join(az.REQUIRED_COLUMNS), language=None)
    st.caption("All numbers are computed with pandas. The AI only writes the ideas.")

# ----------------------------------------------------------------------------
# 1. Upload and validate
# ----------------------------------------------------------------------------
st.header("1. Upload your post history")
uploaded = st.file_uploader("Upload a CSV file (for example social_posts.csv)", type=["csv"])
if st.button("Or try the sample dataset (data/social_posts.csv)"):
    st.session_state["use_sample"] = True

if uploaded is not None:
    source, source_name = uploaded, uploaded.name
    uploaded.seek(0)
elif st.session_state.get("use_sample"):
    source, source_name = SAMPLE_PATH, "sample dataset (data/social_posts.csv)"
else:
    st.info("Upload a CSV, or click the sample dataset button to see the app working.")
    st.stop()

try:
    raw = az.read_csv(source)
    posts, warnings = az.validate(raw)
except az.DataError as err:
    st.error(f"❌ {err}")
    st.stop()

st.success(f"Loaded {len(posts)} posts from {source_name}.")
for message in warnings:
    st.warning(message)

posts = az.add_features(posts)
st.subheader("Data preview")
st.dataframe(
    posts[["post_id", "platform", "post_type", "posted_at", "caption", "likes", "comments", "shares", "engagement"]],
    width="stretch",
    height=260,
)

# ----------------------------------------------------------------------------
# 2. Analysis (pandas only)
# ----------------------------------------------------------------------------
st.header("2. What performs best")
slot = az.best_time_slot(posts)
by_type = az.engagement_by(posts, "post_type")
by_platform = az.engagement_by(posts, "platform")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Posts analysed", len(posts))
m2.metric("Average engagement", f"{posts['engagement'].mean():.1f}")
m3.metric("Best post type", by_type["avg_engagement"].idxmax())
m4.metric("Best time to post", slot["label"])

c1, c2, c3 = st.columns(3)
with c1:
    bar_chart(by_type, "post_type", None, "Post type")
with c2:
    bar_chart(az.engagement_by(posts, "day", az.DAY_ORDER), "day", az.DAY_ORDER, "Day of week")
with c3:
    bar_chart(az.engagement_by(posts, "hour", list(range(24))), "hour", None, "Hour of day", x_type="O")

with st.expander("Engagement by platform"):
    st.dataframe(by_platform, width="stretch")

top = az.top_posts(posts, 10)
st.subheader("Top 10 posts")
if top.empty:
    st.warning("Every post has zero engagement, so there are no top posts to learn from.")
else:
    st.dataframe(
        top[["post_id", "platform", "post_type", "posted_at", "caption", "engagement"]],
        width="stretch",
    )
    patterns = az.caption_patterns(top, posts)
    st.subheader("Caption patterns in the top posts")
    comparison = pd.DataFrame(
        {"Top posts": patterns["top_posts"], "All posts": patterns["all_posts"]}
    ).rename(
        index={
            "avg_chars": "Average length (characters)",
            "avg_words": "Average words",
            "avg_hashtags": "Average hashtags",
            "pct_with_question": "Posts with a question (%)",
            "avg_emojis": "Average emojis",
        }
    )
    st.dataframe(comparison, width="stretch")
    st.caption("Most common hashtags in top posts: " + (", ".join(patterns["most_common_hashtags_in_top_posts"]) or "none"))

# ----------------------------------------------------------------------------
# 3. AI post ideas
# ----------------------------------------------------------------------------
st.header("3. Generate new post ideas")
if top.empty:
    st.stop()
if not api_key:
    st.error(
        "❌ GROQ_API_KEY not found. Add it under App → Settings → Secrets (Streamlit Cloud) "
        "or in a local .env file (see .env.example)."
    )

data_key = (len(posts), int(posts["engagement"].sum()), slot["label"], source_name)
if st.button("✨ Generate 5 post ideas", type="primary", disabled=not api_key):
    # Send only what the prompt needs: 10 top captions and the computed statistics.
    inputs = {
        "best_time": slot["label"],
        "patterns": patterns,
        "targets": az.style_targets(patterns),
        "top_posts": top[["platform", "post_type", "caption", "engagement"]].to_dict("records"),
        "platforms": sorted(posts["platform"].unique()),
        "post_types": sorted(posts["post_type"].unique()),
        "existing_captions": {ai._norm_caption(c) for c in posts["caption"]},  # checked locally only
    }
    with st.spinner(f"Asking {model} for ideas..."):
        try:
            st.session_state["result"] = {"key": data_key, **ai.generate_ideas(api_key, model, inputs)}
        except ai.IdeaError as err:
            st.session_state.pop("result", None)
            st.error(f"❌ {err}")

result = st.session_state.get("result")
if result and result["key"] == data_key:
    for message in result["warnings"]:
        st.warning(message)
    cols = st.columns(2)
    for n, idea in enumerate(result["ideas"], start=1):
        with cols[(n - 1) % 2]:
            with st.container(border=True):
                st.markdown(f"**Idea {n}** · {idea['platform']} · {idea['post_type']}")
                st.caption(f"🕒 Best time to post: {idea['best_time']}")
                st.code(idea["caption"], language=None, wrap_lines=True)  # copy button at top right
    ideas_json = json.dumps(result["ideas"], indent=2, ensure_ascii=False)
    with st.expander("View ideas as JSON"):
        st.code(ideas_json, language="json")
    st.download_button("Download ideas (JSON)", ideas_json, "post_ideas.json", "application/json")
