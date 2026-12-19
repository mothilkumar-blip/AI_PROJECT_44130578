"""Generate data/social_posts.csv: a synthetic post history for a FICTIONAL college
coding club ("CodeCraft Club"). No real people, accounts or personal data.

Run:  python scripts/generate_sample_data.py
"""
import csv
import random
from datetime import datetime, timedelta
from pathlib import Path

random.seed(25)

N_POSTS = 150
START = datetime(2026, 1, 5)
END = datetime(2026, 6, 28)

PLATFORM_TYPES = {
    "Instagram": ["Image", "Video", "Carousel"],
    "LinkedIn": ["Text", "Image", "Carousel"],
    "X": ["Text", "Image", "Video"],
}
PLATFORM_WEIGHTS = {"Instagram": 0.50, "LinkedIn": 0.25, "X": 0.25}
PLATFORM_MULT = {"Instagram": 1.2, "LinkedIn": 0.8, "X": 0.6}
TYPE_MULT = {"Video": 1.6, "Carousel": 1.4, "Image": 1.0, "Text": 0.7}
# Monday=0 ... Sunday=6
DAY_MULT = {0: 0.8, 1: 0.9, 2: 1.2, 3: 1.0, 4: 1.5, 5: 1.0, 6: 1.1}
HOURS = list(range(9, 23))
HOUR_WEIGHT = {h: 1.0 for h in HOURS}
HOUR_WEIGHT.update({12: 1.4, 17: 1.4, 18: 2.0, 19: 2.0, 20: 1.6})
HOUR_MULT = {h: 0.9 for h in HOURS}
HOUR_MULT.update({12: 1.1, 18: 1.5, 19: 1.6, 20: 1.4})

TOPICS = [
    ("hackathon", "Our 24-hour hackathon is back with {n} team slots"),
    ("workshop", "Hands-on Python workshop this week, {n} seats left"),
    ("alumni", "Alumni talk: how a senior landed a {n}-round tech interview loop"),
    ("internship", "{n} internship tips from members who just got offers"),
    ("opensource", "First open-source pull request? Join our {n}-person contribution sprint"),
    ("showcase", "Project showcase: {n} student builds you have to see"),
    ("meetup", "Weekly meetup recap: {n} demos, zero slides"),
    ("quiz", "Tech quiz night with {n} rounds and snacks"),
    ("resume", "Resume clinic: we reviewed {n} resumes so you do not have to guess"),
    ("gamejam", "Game jam kickoff: {n} hours to build something playable"),
]
OPENERS = ["🚀", "💻", "🔥", "✨", "📣", "🎯", "🧠", "🙌"]
QUESTIONS = [
    "Which one are you joining?",
    "Who is coming with us?",
    "What should we build next?",
    "Ready to level up?",
    "Which session did you enjoy most?",
]
CLOSERS = ["See you there.", "Link in bio.", "Bring a friend.", "Save the date.", "Tag your team."]
HASHTAG_POOL = [
    "#CodeCraft", "#Coding", "#Python", "#Hackathon", "#StudentDevs",
    "#TechClub", "#LearnToCode", "#OpenSource", "#CampusLife", "#BuildInPublic",
]
EMOJI_ONLY = ["🔥🔥🔥", "🎉🚀", "💻✨", "🙌🙌", "🧠💡", "🚀🚀🚀"]


def make_caption(question: bool, n_tags: int) -> str:
    _, template = random.choice(TOPICS)
    parts = [random.choice(OPENERS), template.format(n=random.randint(3, 40)) + "."]
    if question:
        parts.append(random.choice(QUESTIONS))
    else:
        parts.append(random.choice(CLOSERS))
    parts.extend(random.sample(HASHTAG_POOL, n_tags))
    return " ".join(parts)


def random_when() -> datetime:
    day = START + timedelta(days=random.randint(0, (END - START).days))
    hour = random.choices(HOURS, weights=[HOUR_WEIGHT[h] for h in HOURS])[0]
    return day.replace(hour=hour, minute=random.randint(0, 59), second=0)


def main() -> None:
    rows = []
    platforms = list(PLATFORM_WEIGHTS)
    for _ in range(N_POSTS):
        platform = random.choices(platforms, weights=list(PLATFORM_WEIGHTS.values()))[0]
        post_type = random.choice(PLATFORM_TYPES[platform])
        when = random_when()
        question = random.random() < 0.45
        n_tags = random.choice([0, 1, 2, 2, 3, 3, 4])
        caption = make_caption(question, n_tags)

        base = random.lognormvariate(4.2, 0.5)
        mult = (
            PLATFORM_MULT[platform]
            * TYPE_MULT[post_type]
            * DAY_MULT[when.weekday()]
            * HOUR_MULT[when.hour]
            * (1.25 if question else 1.0)
            * (1.15 if 2 <= n_tags <= 3 else 1.0)
        )
        likes = int(base * mult)
        comments = int(likes * random.uniform(0.04, 0.12))
        shares = int(likes * random.uniform(0.02, 0.08))
        rows.append(
            {
                "posted_at": when,
                "platform": platform,
                "post_type": post_type,
                "caption": caption,
                "likes": likes,
                "comments": comments,
                "shares": shares,
            }
        )

    rows.sort(key=lambda r: r["posted_at"])

    # Deliberate edge cases the app must handle
    for i in (6, 40, 87, 133):  # zero engagement posts
        rows[i]["likes"] = rows[i]["comments"] = rows[i]["shares"] = 0
    for i, emojis in zip((18, 62, 119), random.sample(EMOJI_ONLY, 3)):  # emoji-only captions
        rows[i]["caption"] = emojis

    out = Path(__file__).resolve().parent.parent / "data" / "social_posts.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["post_id", "platform", "post_type", "posted_at", "caption", "likes", "comments", "shares"])
        for n, r in enumerate(rows, start=1):
            w.writerow(
                [
                    f"P{n:03d}",
                    r["platform"],
                    r["post_type"],
                    r["posted_at"].strftime("%Y-%m-%d %H:%M:%S"),
                    r["caption"],
                    r["likes"],
                    r["comments"],
                    r["shares"],
                ]
            )
    print(f"Wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
