"""
feedback.py

Turns the deployed scorer's output into feedback a learner can act on.

The scorer is a linear model, so each feature's contribution to the score
(coefficient x standardized value) is exact. Related features are grouped into
"lessons" (e.g. reusing the OP's words, avoiding absolute language); a lesson
whose features pull the score down becomes a suggestion, one that pushes it
up becomes a strength. Each lesson compares the reply with the median reply
that actually earned a delta, so the advice is grounded in real outcomes.

The raw score is also converted to a percentile against real CMV replies in
held-out test threads, which is easier to read than a class-weighted score.

Usage:
    python src/feedback.py      # build models/feedback_reference.json

Requires the outputs of features.py and train.py.
"""

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import LEXICON_RES, STOP_WORDS, tokenize  # noqa: E402
from predict import load_scorer, score  # noqa: E402

PROCESSED_DIR = os.path.join("data", "processed")
MODELS_DIR = "models"
REFERENCE_PATH = os.path.join(MODELS_DIR, "feedback_reference.json")
DEPLOYED_MODEL = "TF-IDF + text features (LR)"

# Lessons: feature groups a learner can act on, with what to say either way.
LESSONS = [
    {
        "id": "op_language",
        "features": ["op_jaccard_content", "op_content_coverage", "op_jaccard_all",
                     "op_jaccard_stop", "reply_content_novelty"],
        "needs_op": True,
        "improve": "Speak the OP's language",
        "strength": "You engage with the OP's own words",
        "advice": "Replies that earned a delta reuse more of the OP's key terms. Pick up "
                  "their words and respond to them directly, instead of reframing the "
                  "debate in your own vocabulary.",
    },
    {
        "id": "development",
        "features": ["log_word_count", "log_sentence_count", "avg_sentence_length",
                     "paragraph_count", "arg_n_chunks"],
        "improve": "Develop your argument further",
        "strength": "Your argument is well developed",
        "advice": "Length is the model's strongest text signal: winning replies explain "
                  "their reasoning instead of asserting a conclusion. Add the 'because' "
                  "behind your main claim.",
    },
    {
        "id": "certainty",
        "features": ["certainty_rate"],
        "improve": "Ease off absolute language",
        "strength": "You avoid overclaiming",
        "advice": "Words like 'obviously', 'clearly' and 'always' make replies less likely "
                  "to change a mind on CMV. They tell the reader they're wrong before "
                  "showing them why.",
    },
    {
        "id": "hedging",
        "features": ["hedge_rate"],
        "improve": "Qualify your strongest claims",
        "strength": "You qualify your claims",
        "advice": "A little hedging ('I think', 'often', 'probably') is mildly associated "
                  "with earning deltas: it signals you're reasoning, not lecturing.",
    },
    {
        "id": "evidence",
        "features": ["arg_share_evidence", "arg_n_evidence", "example_rate", "evidence_rate",
                     "arg_effectiveness_mean", "arg_effectiveness_max", "number_rate", "link_count"],
        "improve": "Back it up with an example or evidence",
        "strength": "You support your points with evidence",
        "advice": "Replies built around a concrete example, number or source tend to do "
                  "better than ones that only state a position.",
    },
    {
        "id": "address",
        "features": ["second_person_rate", "question_rate", "first_plural_rate"],
        "improve": "Talk to the OP directly",
        "strength": "You address the OP directly",
        "advice": "Addressing the reader ('you', a genuine question about their view) is "
                  "associated with persuasion: it reads as a conversation, not a lecture.",
    },
    {
        "id": "quoting",
        "features": ["quote_line_count", "quote_fraction"],
        "improve": "Quote less, respond more",
        "strength": "You respond in your own words",
        "advice": "Heavy line-by-line quoting of the OP is mildly negative. Quote the one "
                  "line that matters, then answer it.",
    },
]
IMPACT_THRESHOLD = 0.08  # minimum |contribution to the logit| worth mentioning


# --- Reference statistics ---------------------------------------------------------

def build_reference() -> dict:
    """Score-percentile table and delta-winner medians, saved for the app."""
    preds = pd.read_parquet(os.path.join(MODELS_DIR, "test_predictions_comment_level.parquet"))
    scores = preds[DEPLOYED_MODEL].values
    quantiles = np.quantile(scores, np.linspace(0, 1, 201))
    winner_pct = float(np.mean([np.mean(scores <= s) for s in scores[preds["delta_awarded"] == 1]]))

    comments = pd.read_parquet(os.path.join(PROCESSED_DIR, "comments.parquet"),
                               columns=["comment_id", "split", "delta_awarded", "reply_text"])
    feats = pd.read_parquet(os.path.join(PROCESSED_DIR, "features.parquet"))
    df = comments.merge(feats, on="comment_id")
    winners = df[(df["split"] == "train") & (df["delta_awarded"] == 1)]
    winners = winners.assign(word_count=winners["reply_text"].map(lambda t: len(tokenize(t))))

    stats = ["word_count", "op_content_coverage", "certainty_rate", "hedge_rate",
             "second_person_rate", "quote_fraction", "arg_share_evidence"]
    return {
        "score_quantiles": quantiles.tolist(),
        "winner_median_percentile": round(100 * winner_pct, 1),
        "n_reference_replies": int(len(scores)),
        "winner_medians": {s: float(winners[s].median()) for s in stats},
    }


def load_reference(path=REFERENCE_PATH) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run `python src/feedback.py` first.")
    with open(path) as f:
        return json.load(f)


def percentile(raw_score: float, reference: dict) -> float:
    """Share of real CMV test replies (0-100) that this score beats."""
    q = np.asarray(reference["score_quantiles"])
    return float(np.interp(raw_score, q, np.linspace(0, 100, len(q))))


# --- Feedback ---------------------------------------------------------------------

def _detail(lesson_id, feats, reply_text, med):
    """One concrete sentence comparing this reply with the median delta-winner."""
    if lesson_id == "op_language":
        return (f"You reused {feats['op_content_coverage']:.0%} of the OP's key words; "
                f"the median delta-winning reply reused {med['op_content_coverage']:.0%}.")
    if lesson_id == "development":
        return (f"Your reply is {len(tokenize(reply_text))} words; "
                f"the median delta-winning reply is {med['word_count']:.0f}.")
    if lesson_id == "certainty":
        found = sorted(set(LEXICON_RES["certainty"].findall(reply_text.lower())))
        return (f"Absolute words found: {', '.join(found)}." if found
                else "No absolute words like 'obviously' or 'always' found.")
    if lesson_id == "hedging":
        found = sorted(set(LEXICON_RES["hedge"].findall(reply_text.lower())))
        return (f"Qualifiers found: {', '.join(found)}." if found
                else "No qualifiers like 'I think', 'often' or 'probably' found.")
    if lesson_id == "evidence":
        return (f"About {feats['arg_share_evidence']:.0%} of your reply reads as evidence or "
                f"examples; for the median delta-winning reply it's {med['arg_share_evidence']:.0%}.")
    if lesson_id == "address":
        return f"You used 'you/your' {feats['second_person_rate']:.1f} times per 100 words."
    if lesson_id == "quoting":
        return f"{feats['quote_fraction']:.0%} of your reply is quoted text."
    return ""


def analyze(scorer, reference, op_text: str, reply_text: str) -> dict:
    """Score a reply and explain it as lessons, strengths and highlighted words."""
    result = score(scorer, op_text, reply_text, top=12)
    feats, contrib = result["features"], result["contributions"]
    has_op = bool(op_text.strip())
    med = reference["winner_medians"]

    lessons = []
    for lesson in LESSONS:
        if lesson.get("needs_op") and not has_op:
            continue
        impact = float(sum(contrib.get(f, 0.0) for f in lesson["features"]))
        if abs(impact) < IMPACT_THRESHOLD:
            continue
        improve = impact < 0
        lessons.append({
            "id": lesson["id"],
            "kind": "improve" if improve else "strength",
            "title": lesson["improve"] if improve else lesson["strength"],
            "impact": round(impact, 3),
            "detail": _detail(lesson["id"], feats, reply_text, med),
            "advice": lesson["advice"] if improve else "",
        })
    lessons.sort(key=lambda x: abs(x["impact"]), reverse=True)

    pct = percentile(result["score"], reference)
    return {
        "score": result["score"],
        "percentile": round(pct, 1),
        "winner_median_percentile": reference["winner_median_percentile"],
        "word_count": len(tokenize(reply_text)),
        "has_op": has_op,
        "improve": [x for x in lessons if x["kind"] == "improve"],
        "strengths": [x for x in lessons if x["kind"] == "strength"],
        "highlights": highlights(op_text, reply_text),
    }


def highlights(op_text: str, reply_text: str) -> dict:
    """Words in the reply tied to the lessons, for the UI to mark up."""
    lower = reply_text.lower()
    op_content = set(tokenize(op_text)) - STOP_WORDS
    reused = sorted({w for w in tokenize(reply_text) if w in op_content and len(w) > 2})
    return {
        "reused": reused,
        "certainty": sorted(set(LEXICON_RES["certainty"].findall(lower))),
        "hedges": sorted(set(LEXICON_RES["hedge"].findall(lower))),
    }


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    ref = build_reference()
    with open(REFERENCE_PATH, "w") as f:
        json.dump(ref, f, indent=1)
    print(f"Saved {REFERENCE_PATH}")
    print(f"Median delta-winning reply percentile: {ref['winner_median_percentile']:.0f}")
    print("Delta-winner medians:", {k: round(v, 3) for k, v in ref["winner_medians"].items()})

    demo = analyze(load_scorer(), ref,
                   "CMV: Public transit should be free. Fares are a regressive tax on poor riders.",
                   "This is obviously wrong. Nothing is free, someone always pays.")
    print(json.dumps(demo, indent=1)[:1500])


if __name__ == "__main__":
    main()
