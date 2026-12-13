import re
import joblib
import numpy as np
from scipy.special import softmax
from sentence_transformers import SentenceTransformer, CrossEncoder, util

from retriever import search_fact_checks, search_news, search_web

TRUSTED = {"reuters", "associated press", "apnews", "bbc", "thehindu", "the hindu", "pti",
           "ndtv", "indianexpress", "indian express", "hindustantimes", "hindustan times",
           "aljazeera", "al jazeera", "theguardian", "the guardian", "timesofindia"}

style_model = joblib.load("style_model.joblib")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
nli = CrossEncoder("cross-encoder/nli-deberta-v3-base")
# output order for this NLI model: contradiction, entailment, neutral

FALSE_WORDS = ["false", "fake", "misleading", "incorrect", "pants on fire", "hoax",
               "unproven", "satire", "no evidence", "unsubstantiated", "not true", "mostly false"]
TRUE_WORDS = ["true", "correct", "accurate", "mostly true"]


def clean_claim(text):
    """Remove sensational filler so only the factual part is verified."""
    text = re.sub(r"!{2,}", ".", text)
    text = re.sub(r"(?i)\b(shocking( truth)?|breaking|share before (it'?s|they) (deleted?|delete this)|"
                  r"wake up people|forward to \d+ friends|doctors hate this|"
                  r"they don'?t want you to know)\b[,.! ]*", "", text)
    return re.sub(r"\s+", " ", text).strip(" .,!")


def style_score(claim):
    """Probability that the wording looks like fake news (a hint only)."""
    return float(style_model.predict_proba([claim])[0][1])


def rate_fact_checks(checks):
    """+1 for true-sounding ratings, -1 for false-sounding. Returns the average or None."""
    votes = []
    for c in checks:
        r = c["rating"].lower()
        if any(w in r for w in FALSE_WORDS):   # false words are checked first
            votes.append(-1)
        elif any(w in r for w in TRUE_WORDS):
            votes.append(1)
    return (sum(votes) / len(votes)) if votes else None


def analyze_evidence(claim, articles):
    # remove duplicate headlines (syndicated copies of one story)
    seen, unique = set(), []
    for a in articles:
        key = a["title"].lower()[:60]
        if key not in seen:
            seen.add(key)
            unique.append(a)
    articles = unique
    if not articles:
        return [], 0.0

    claim_emb = embedder.encode(claim, convert_to_tensor=True)
    art_emb = embedder.encode([a["text"] for a in articles], convert_to_tensor=True)
    sims = util.cos_sim(claim_emb, art_emb)[0].tolist()

    used, net_scores, weights = [], [], []
    for a, sim in zip(articles, sims):
        if sim < 0.25:                      # not relevant, skip
            continue
        probs = softmax(nli.predict([(a["text"], claim)])[0])
        contradiction, entailment, neutral = probs
        src = a["source"].lower()
        weight = 2.0 if any(t in src for t in TRUSTED) else 1.0
        a.update(similarity=round(sim, 2), supports=round(float(entailment), 2),
                 contradicts=round(float(contradiction), 2))
        used.append(a)
        net_scores.append(float(entailment - contradiction))
        weights.append(weight)

    if not used:
        return [], 0.0
    return used, float(np.average(net_scores, weights=weights))


def build_why(verdict, checks, used):
    """2-3 plain-language lines explaining the verdict, built only from real evidence."""
    lines = []

    # Line from professional fact-checks
    if checks:
        c = checks[0]
        rating = c["rating"].strip().rstrip(".")[:110]
        pubs = list(dict.fromkeys(x["publisher"] for x in checks if x["publisher"]))
        if len(checks) > 1:
            lines.append(f"{len(checks)} fact-checks from {', '.join(pubs[:3])} cover nearly the same claim. "
                         f"For example, {c['publisher']} says: \"{rating}\".")
        else:
            lines.append(f"{c['publisher']} fact-checked a nearly identical claim and says: \"{rating}\".")

    # Line from live news
    if used:
        sup = [a for a in used if a["supports"] > a["contradicts"] and a["supports"] > 0.3]
        con = [a for a in used if a["contradicts"] > a["supports"] and a["contradicts"] > 0.3]
        names = lambda lst: ", ".join(list(dict.fromkeys(a["source"] for a in lst))[:3])
        if sup:
            lines.append(f"{len(sup)} live news article(s) from {names(sup)} back up this claim.")
        if con:
            lines.append(f"{len(con)} live news article(s) from {names(con)} contradict this claim.")
        if not sup and not con:
            lines.append(f"{len(used)} related article(s) were found, but they only mention the topic "
                         "without clearly confirming or denying the claim.")

    if not checks and not used:
        lines.append("No professional fact-check or live news article matched this claim.")

    # Closing line based on the verdict
    if verdict == "Likely TRUE":
        closing = ("Conclusion: credible sources report this, so it is marked REAL. "
                   "Open the links below to confirm.")
    elif verdict == "Likely FALSE":
        closing = "Conclusion: the available evidence points against this claim, so it is marked FAKE."
    else:
        closing = ("Conclusion: there is not enough clear evidence either way, so it is marked UNVERIFIED "
                   "instead of guessing. Very recent news often lands here.")

    return lines[:2] + [closing]


def verify(claim):
    fs = style_score(claim)                # style uses the original wording
    claim = clean_claim(claim) or claim    # fact-checking uses the cleaned claim

    # Fact-checks: keep only ones that are nearly the same claim (0.8 = strict)
    checks = search_fact_checks(claim)
    claim_emb = embedder.encode(claim, convert_to_tensor=True)
    checks = [c for c in checks
              if util.cos_sim(claim_emb, embedder.encode(c["claim"], convert_to_tensor=True)).item() > 0.8]
    fc_rating = rate_fact_checks(checks)

    # Live news evidence
    articles = search_news(claim) + search_web(claim)
    used, net = analyze_evidence(claim, articles)

    evidence_says_true = len(used) >= 2 and net > 0.2

    if fc_rating is not None and not (fc_rating < 0 and evidence_says_true):
        verdict = "Likely TRUE" if fc_rating > 0 else "Likely FALSE"
        confidence = min(0.5 + 0.1 * len(checks), 0.9)
        reason = "Matched an existing professional fact-check."
    elif len(used) >= 2:
        if net > 0.1:
            verdict, reason = "Likely TRUE", "Multiple live news sources support this claim."
        elif net < -0.1:
            verdict, reason = "Likely FALSE", "Live news sources contradict this claim."
        else:
            verdict, reason = "UNVERIFIED", "Sources found, but they neither clearly support nor contradict it."
        confidence = min(0.5 + abs(net) * 0.5, 0.95)
    else:
        verdict, confidence = "UNVERIFIED", 0.3
        reason = "Not enough live evidence found yet. This is common for very fresh news."

    why = build_why(verdict, checks, used)

    return {"verdict": verdict, "confidence": confidence, "reason": reason, "why": why, "style_fake_prob": fs, "fact_checks": checks, "evidence": used, "checked_claim": claim}