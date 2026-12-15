import re
from datetime import datetime

import joblib
import numpy as np
from scipy.special import softmax
from sentence_transformers import SentenceTransformer, CrossEncoder, util

from retriever import search_fact_checks, search_news, search_web

# True  = a claim that no credible source reports gets marked FAKE (fewer UNVERIFIED)
#         (never applied to "today / breaking / this year" claims, which may be too fresh)
# False = such claims stay UNVERIFIED
NO_SOURCE_MEANS_FAKE = True

TRUSTED = {"reuters", "associated press", "apnews", "bbc", "thehindu", "the hindu", "pti",
           "ndtv", "indianexpress", "indian express", "hindustantimes", "hindustan times",
           "aljazeera", "al jazeera", "theguardian", "the guardian", "timesofindia",
           "pib.gov.in", "economictimes", "livemint", "deccanherald",
           "outlookindia", "icc-cricket", "espn", "firstpost", "news18", "indiatoday",
           "cricbuzz", "gulfnews"}

# sites that publish fact-checks
FACT_DOMAINS = ("factly", "newschecker", "boomlive", "altnews", "factcheck", "vishvasnews",
                "pib.gov.in", "thequint", "logically", "fullfact", "snopes", "politifact",
                "digitaleye", "fact-check", "newsmeter", "thip.media")

# words that make a headline a debunk ("fake notice", "army debunks ...", "PIB warns ...")
DEBUNK = re.compile(
    r"\b(fake|hoax|false|debunk\w*|misleading|fact[- ]?check\w*|no truth|baseless|rumou?rs?|"
    r"scams?|fraud\w*|not true|doctored|fabricated|fact\s?check|warns? (?:against|job seekers))\b",
    re.I)
NEGATION = re.compile(r"\b(not|no|never|cannot|without|denied|denies)\b|n't", re.I)

# ---- entity matching ---------------------------------------------------------------------
# Names that mean the same thing. Add more groups here whenever you see a miss.
ALIAS_GROUPS = [
    {"csk", "chennai super kings", "chennai"},
    {"mi", "mumbai indians", "mumbai"},
    {"rcb", "royal challengers bengaluru", "royal challengers bangalore", "bengaluru", "bangalore"},
    {"kkr", "kolkata knight riders", "kolkata"},
    {"dc", "delhi capitals", "delhi"},
    {"pbks", "punjab kings", "kxip", "kings xi punjab", "punjab"},
    {"rr", "rajasthan royals", "rajasthan"},
    {"srh", "sunrisers hyderabad", "sunrisers", "hyderabad"},
    {"gt", "gujarat titans", "gujarat"},
    {"lsg", "lucknow super giants", "lucknow"},
    {"ipl", "indian premier league"},
    {"bjp", "bharatiya janata party"},
    {"inc", "indian national congress", "congress"},
    {"rbi", "reserve bank of india"},
    {"isro", "indian space research organisation", "indian space research organization"},
    {"bcci", "board of control for cricket in india"},
    {"icc", "international cricket council"},
]
_ALIAS = {name: group for group in ALIAS_GROUPS for name in group}

# capitalised words that start a sentence but are not names
CAP_STOP = {"the", "a", "an", "in", "on", "at", "is", "was", "were", "are", "has", "have", "had",
            "will", "this", "that", "it", "he", "she", "they", "we", "breaking", "report",
            "reports", "reportedly", "according", "after", "before", "as", "by", "for", "of",
            "to", "and", "but", "or", "if", "when", "why", "how", "what", "who", "new"}

style_model = joblib.load("style_model.joblib")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
nli = CrossEncoder("cross-encoder/nli-deberta-v3-base")
# output order for this NLI model: contradiction, entailment, neutral

FALSE_WORDS = ["false", "fake", "misleading", "incorrect", "pants on fire", "hoax",
               "unproven", "satire", "no evidence", "unsubstantiated", "not true", "mostly false"]
TRUE_WORDS = ["true", "correct", "accurate", "mostly true"]


def is_trusted(source):
    s = source.lower()
    return any(t in s for t in TRUSTED)


def is_factchecker(source):
    s = source.lower()
    return any(d in s for d in FACT_DOMAINS)


def looks_fresh(claim):
    pattern = (r"\b(today|tonight|yesterday|this (?:week|month|morning|evening)|breaking|just now|"
               + str(datetime.now().year) + r")\b")
    return bool(re.search(pattern, claim, re.I))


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


def key_terms(text):
    """Names in the claim: runs of capitalised words (Hardik Pandya, CSK, IPL, ...)."""
    terms = []
    for m in re.finditer(r"\b[A-Z][A-Za-z]*(?:\s+[A-Z][A-Za-z]*)*\b", text):
        words = m.group(0).split()
        while words and words[0].lower() in CAP_STOP:   # drop "The", "After", ...
            words.pop(0)
        if words:
            terms.append(" ".join(words).lower())
    return list(dict.fromkeys(terms))


def term_present(term, text_low):
    """Is this name (or an alias of it) in the text?"""
    options = _ALIAS.get(term, {term})
    for o in options:
        if re.search(r"\b" + re.escape(o) + r"\b", text_low):
            return True
    # multi-word names (people): accept the last word, e.g. "Pandya" for "Hardik Pandya"
    if term not in _ALIAS and " " in term:
        last = term.split()[-1]
        return len(last) >= 4 and re.search(r"\b" + re.escape(last) + r"\b", text_low) is not None
    return False


def term_coverage(terms, evidence_text):
    """Fraction of the claim's names found in the evidence text, plus the missing ones."""
    if not terms:
        return 1.0, []
    low = evidence_text.lower()
    missing = [t for t in terms if not term_present(t, low)]
    return 1 - len(missing) / len(terms), missing


def _sentences(text):
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if len(p.strip()) > 25][:12]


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

    year_pat = r"\b(?:19|20)\d{2}\b"
    claim_years = set(re.findall(year_pat, claim))
    claim_terms = key_terms(claim)
    claim_says_fake = bool(DEBUNK.search(claim) or NEGATION.search(claim))

    claim_emb = embedder.encode(claim, convert_to_tensor=True)
    art_emb = embedder.encode([a["text"] for a in articles], convert_to_tensor=True)
    title_emb = embedder.encode([a["title"] for a in articles], convert_to_tensor=True)
    sims = util.cos_sim(claim_emb, art_emb)[0].tolist()
    t_sims = util.cos_sim(claim_emb, title_emb)[0].tolist()

    # keep the 8 most relevant articles (by body or by headline)
    ranked = sorted(zip(articles, sims, t_sims), key=lambda x: max(x[1], x[2]), reverse=True)
    ranked = [(a, s, ts) for a, s, ts in ranked if max(s, ts) >= 0.25][:8]

    used, net_scores, weights = [], [], []
    for a, sim, tsim in ranked:
        # support: the 2 article sentences closest to the claim, plus the headline
        # contradiction: judged on the headline only (body sentences are often misread)
        sents = _sentences(a["text"]) or [a["text"]]
        s_emb = embedder.encode(sents, convert_to_tensor=True)
        s_sims = util.cos_sim(claim_emb, s_emb)[0]
        top = s_sims.argsort(descending=True)[:2].tolist()
        pairs = [(sents[i], claim) for i in top]
        has_title = bool(a["title"].strip())
        if has_title:
            pairs.append((a["title"], claim))
        probs = softmax(nli.predict(pairs), axis=1)
        body = probs[:-1] if has_title else probs
        ent = float(body[:, 1].max())
        if has_title:
            ent = max(ent, float(probs[-1, 1]))
            con = float(probs[-1, 0])
        else:
            con = float(body[:, 0].max())

        # entity awareness: the NLI model is easily fooled when one name is swapped
        # ("traded to Punjab" vs "traded to CSK"). If the text we judged leaves out
        # names the claim mentions, its support is cut down sharply.
        evidence_text = a["title"] + " " + " ".join(sents[i] for i in top)
        coverage, missing = term_coverage(claim_terms, evidence_text)
        a.pop("missing_terms", None)           # reset in case this article dict is reused
        if missing:
            ent *= coverage ** 4
            a["missing_terms"] = missing

        # year awareness: only compare articles about the same year as the claim
        if claim_years:
            title_years = set(re.findall(year_pat, a["title"]))
            all_years = title_years | set(re.findall(year_pat, a["text"]))
            if all_years and not (claim_years & all_years):
                ent, con = 0.0, 0.0            # article is about a different year
                a["other_year"] = True
            elif not (claim_years & title_years):
                con = 0.0                      # a contradiction must name the same year

        # debunk awareness: a headline that calls the story fake counts against the claim
        if (not claim_says_fake and has_title and DEBUNK.search(a["title"])
                and max(sim, tsim) >= 0.5):
            con = max(con, ent, 0.8)
            ent = 0.0
            a["debunk"] = True

        a.update(similarity=round(max(sim, tsim), 2), title_sim=round(tsim, 2),
                 supports=round(ent, 2), contradicts=round(con, 2))
        used.append(a)
        net_scores.append(ent - con)
        weights.append(2.0 if is_trusted(a["source"]) else 1.0)

    if not used:
        return [], 0.0
    return used, float(np.average(net_scores, weights=weights))


def build_why(verdict, checks, used, note=None):
    """2-3 plain-language lines explaining the verdict, built only from real evidence."""
    lines = []

    if checks:
        c = checks[0]
        rating = c["rating"].strip().rstrip(".")[:110]
        pubs = list(dict.fromkeys(x["publisher"] for x in checks if x["publisher"]))
        if len(checks) > 1:
            lines.append(f"{len(checks)} fact-checks from {', '.join(pubs[:3])} cover nearly the same claim. "
                         f"For example, {c['publisher']} says: \"{rating}\".")
        else:
            lines.append(f"{c['publisher']} fact-checked a nearly identical claim and says: \"{rating}\".")

    if used:
        sup = [a for a in used if a["supports"] > a["contradicts"] and a["supports"] > 0.3]
        con = [a for a in used if a["contradicts"] > a["supports"] and a["contradicts"] > 0.3]
        names = lambda lst: ", ".join(list(dict.fromkeys(a["source"] for a in lst))[:3])
        if sup:
            lines.append(f"{len(sup)} live news article(s) from {names(sup)} back up this claim.")
        if con:
            lines.append(f"{len(con)} live news article(s) from {names(con)} contradict or debunk this claim.")
        if not sup and not con:
            lines.append(f"{len(used)} related article(s) were found, but they only mention the topic "
                         "without clearly confirming or denying the claim.")

    if not checks and not used:
        lines.append("No professional fact-check or live news article matched this claim.")

    if note:
        closing = note
    elif verdict == "Likely TRUE":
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

    # Fact-checks: keep only ones that are close to the claim (0.7)
    checks = search_fact_checks(claim)
    claim_emb = embedder.encode(claim, convert_to_tensor=True)
    checks = [c for c in checks
              if util.cos_sim(claim_emb, embedder.encode(c["claim"], convert_to_tensor=True)).item() > 0.7]
    fc_rating = rate_fact_checks(checks)

    # Live news evidence
    articles = search_news(claim) + search_web(claim)
    used, net = analyze_evidence(claim, articles)

    def is_live_page(a):
        return bool(re.search(r"live (score|updates|blog|stream)|\blive:", a["title"], re.I))

    claim_says_fake = bool(DEBUNK.search(claim) or NEGATION.search(claim))
    best_sup = max((a["supports"] for a in used), default=0.0)
    evidence_says_true = len(used) >= 2 and net > 0.2
    # articles that leave out names from the claim (wrong team, wrong person...) never count
    # as "strong" or "same story" matches
    strong = [a for a in used if a["similarity"] >= 0.6 and not a.get("missing_terms")]
    trusted_strong = [a for a in strong if is_trusted(a["source"])]
    same_story = {a["source"].lower() for a in used
                  if a.get("title_sim", 0) >= 0.85 and not a.get("missing_terms")}

    # outlets whose headline debunks the story, and fact-checking sites among them
    debunkers = {a["source"].lower() for a in used
                 if a.get("debunk") and not is_live_page(a)}
    fc_debunkers = {s for s in debunkers if is_factchecker(s)}

    # different outlets whose HEADLINE contradicts the claim (live blogs never count)
    con_sources = {a["source"].lower() for a in used
                   if a["contradicts"] >= 0.6 and a["contradicts"] > a["supports"]
                   and not is_live_page(a)}
    n_con = len(con_sources)

    min_net = 0.08 if len(used) >= 2 else 0.3
    note = None

    if fc_rating is not None and not (fc_rating < 0 and evidence_says_true):
        # 1. professional fact-check
        verdict = "Likely TRUE" if fc_rating > 0 else "Likely FALSE"
        confidence = min(0.5 + 0.1 * len(checks), 0.9)
        reason = "Matched an existing professional fact-check."

    elif not claim_says_fake and (len(debunkers) >= 2 or fc_debunkers):
        # 1b. headlines (or a fact-checking site) call this story fake or debunked
        verdict = "Likely FALSE"
        confidence = min(0.55 + 0.1 * len(debunkers) + (0.1 if fc_debunkers else 0), 0.9)
        reason = "Fact-checkers and news outlets describe this claim as fake or debunked."
        note = ("Conclusion: several sources, including fact-checkers or official warnings, describe "
                "this as fake or debunked, so it is marked FAKE.")

    elif n_con >= 2 and best_sup < 0.3:
        # 2. at least two different outlets contradict the claim and nothing supports it
        verdict, reason = "Likely FALSE", "Several live news sources contradict this claim."
        confidence = min(0.5 + 0.1 * n_con, 0.85)

    elif used and best_sup >= 0.6 and n_con == 0:
        # 3. a source clearly supports the claim and none contradict it
        verdict, reason = "Likely TRUE", "A live news source clearly supports this claim."
        confidence = min(0.5 + 0.4 * best_sup, 0.9)
        if len(used) == 1:
            confidence = min(confidence, 0.75)

    elif used and best_sup >= 0.6 and n_con == 1:
        # 3b. clear support, one source disagrees: still REAL, with lower confidence
        verdict, confidence = "Likely TRUE", 0.6
        reason = "A live news source clearly supports this claim, though one source disagrees."
        note = ("Conclusion: a clear source supports this claim and only one headline disagrees, so it "
                "is marked REAL with lower confidence. Open the links to check.")

    elif used and best_sup >= 0.5 and n_con >= 2:
        # 3c. real disagreement between sources: do not guess
        verdict, confidence = "UNVERIFIED", 0.4
        reason = "Sources disagree: some support this claim and several contradict it."
        note = ("Conclusion: live sources disagree about this claim, so it is marked UNVERIFIED "
                "instead of guessing. Open the links to read the sources yourself.")

    elif used and net > min_net and n_con < 2:
        # 4. live news leans towards supporting the claim
        verdict, reason = "Likely TRUE", "Live news sources support this claim."
        confidence = min(0.5 + abs(net) * 0.5, 0.95)
        if len(used) == 1:
            confidence = min(confidence, 0.65)

    elif len(trusted_strong) >= 2 and n_con == 0 and best_sup >= 0.2:
        # 5. several credible outlets closely match the claim and none contradict it
        verdict, confidence = "Likely TRUE", 0.6
        reason = "Several credible outlets report this story and none contradict it."
        note = ("Conclusion: several credible outlets report this and none contradict it, so it is "
                "marked REAL. This is based on coverage, so open the links to confirm.")

    elif len(same_story) >= 2 and n_con == 0:
        # 5b. several different outlets published a headline matching the claim
        verdict, confidence = "Likely TRUE", 0.7
        reason = "Several outlets published a headline matching this claim."
        note = ("Conclusion: several news outlets published a headline matching this claim and none "
                "contradict it, so it is marked REAL. This is based on coverage, so open the links "
                "to confirm.")

    elif used:
        # 6. sources found but mixed or weak
        verdict, confidence = "UNVERIFIED", 0.5
        reason = "Sources found, but they neither clearly support nor contradict it."

    elif articles and NO_SOURCE_MEANS_FAKE and not looks_fresh(claim):
        # 7. searches worked, but nothing credible matches an older claim
        verdict, confidence = "Likely FALSE", 0.55
        reason = "No fact-checker or credible news source reports this claim."
        note = ("Conclusion: no fact-checker or credible outlet reports this, so it is marked FAKE. "
                "If it is breaking news, check again later.")

    else:
        # 8. nothing found at all, or the claim is too fresh to judge
        verdict, confidence = "UNVERIFIED", 0.3
        reason = "Not enough live evidence found yet. This is common for very fresh news."

    why = build_why(verdict, checks, used, note)

    return {"verdict": verdict, "confidence": confidence, "reason": reason, "why": why,
            "style_fake_prob": fs, "fact_checks": checks, "evidence": used,
            "checked_claim": claim}