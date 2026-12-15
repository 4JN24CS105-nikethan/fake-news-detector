import os
import re
import requests
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse
from dotenv import load_dotenv

load_dotenv()
GOOGLE_KEY = os.getenv("GOOGLE_KEY")
GNEWS_KEY = os.getenv("GNEWS_KEY")
TAVILY_KEY = os.getenv("TAVILY_KEY")

STOP = {"the", "a", "an", "is", "are", "was", "were", "on", "in", "of", "to", "and",
        "that", "this", "for", "with", "by", "from", "has", "have", "had", "it", "its",
        "as", "at", "be", "been", "will", "would", "can", "could", "says", "said",
        "all", "also", "which", "their", "his", "her", "into", "over", "about"}

BLOCKED = {"youtube.com", "facebook.com", "linkedin.com", "instagram.com",
           "tiktok.com", "x.com", "twitter.com", "reddit.com", "pinterest.com"}


def _allowed(url):
    host = urlparse(url).netloc.lower().replace("www.", "")
    return not any(host == b or host.endswith("." + b) for b in BLOCKED)


def keywords(claim, n=7):
    """Pick the most search-worthy words: names, numbers and long words first."""
    words = re.findall(r"[A-Za-z0-9]+", claim)
    cand = [w for w in words if w.lower() not in STOP and len(w) > 2]

    def score(w):
        if w[0].isupper() or any(ch.isdigit() for ch in w):
            return 2
        return 1 if len(w) > 6 else 0

    best = sorted(range(len(cand)), key=lambda i: (-score(cand[i]), i))[:n]
    return " ".join(cand[i] for i in sorted(best))


def search_fact_checks(claim):
    """Existing professional fact-checks (Google Fact Check Tools API)."""
    url = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
    try:
        r = requests.get(url, params={"query": claim, "key": GOOGLE_KEY,
                                      "pageSize": 5, "languageCode": "en"}, timeout=15)
        claims = r.json().get("claims", [])
    except Exception:
        return []
    results = []
    for c in claims:
        for rev in c.get("claimReview", []):
            results.append({
                "claim": c.get("text", ""),
                "publisher": rev.get("publisher", {}).get("name", ""),
                "rating": rev.get("textualRating", ""),
                "url": rev.get("url", ""),
            })
    return results


def search_news(claim):
    """Recent news from GNews (free tier has a 12-hour delay)."""
    url = "https://gnews.io/api/v4/search"
    data = []
    try:
        for q in (keywords(claim), claim[:100]):
            r = requests.get(url, params={"q": q, "lang": "en", "max": 10,
                                          "apikey": GNEWS_KEY}, timeout=15)
            data = r.json().get("articles", [])
            if data:
                break
    except Exception:
        return []
    articles = []
    for a in data:
        articles.append({
            "title": a["title"],
            "text": f'{a["title"]}. {a.get("description") or ""}',
            "source": a["source"]["name"],
            "url": a["url"],
            "published": a.get("publishedAt", ""),
        })
    return [a for a in articles if _allowed(a["url"])]


def _tavily(query, topic):
    try:
        r = requests.post(
            "https://api.tavily.com/search",
            headers={"Authorization": f"Bearer {TAVILY_KEY}"},
            json={"query": query[:300], "topic": topic, "max_results": 10},
            timeout=20,
        )
        return r.json().get("results", [])
    except Exception:
        return []


def search_web(claim):
    """Live web search with no delay (Tavily): news first, general web as a fallback."""
    if not TAVILY_KEY:
        return []
    queries = [(claim, "news"), (keywords(claim), "news")]
    with ThreadPoolExecutor(max_workers=2) as ex:
        batches = list(ex.map(lambda q: _tavily(*q), queries))
    results = [x for b in batches for x in b]
    if len(results) < 3:                      # older story: search the general web too
        results += _tavily(claim, "general")

    articles, seen = [], set()
    for x in results:
        link = x.get("url", "")
        if not link or link in seen or not _allowed(link):
            continue
        seen.add(link)
        articles.append({
            "title": x.get("title", ""),
            "text": f'{x.get("title", "")}. {x.get("content", "")[:1200]}',
            "source": urlparse(link).netloc.replace("www.", ""),
            "url": link,
            "published": x.get("published_date", ""),
        })
    return articles


# ---------------- Browse fact-checks ----------------
def _fc_query(topic, n, days):
    url = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
    params = {"query": topic, "key": GOOGLE_KEY, "pageSize": n, "languageCode": "en"}
    if days:
        params["maxAgeDays"] = days
    try:
        r = requests.get(url, params=params, timeout=15)
        if r.status_code != 200:
            return []
        return r.json().get("claims", [])
    except Exception:
        return []


def browse_fact_checks(topics, n=15, days=120, min_results=12):
    """Professional fact-checks for one topic or a list of topics."""
    if isinstance(topics, str):
        topics = [topics]

    def run(d):
        with ThreadPoolExecutor(max_workers=8) as ex:
            return list(ex.map(lambda t: _fc_query(t, n, d), topics))

    results, seen = [], set()

    def add(batches):
        for claims in batches:
            for c in claims:
                for rev in c.get("claimReview", []):
                    link = rev.get("url", "")
                    if not link or link in seen or not rev.get("textualRating"):
                        continue
                    seen.add(link)
                    results.append({
                        "claim": c.get("text", ""),
                        "claimant": c.get("claimant", ""),
                        "date": (c.get("claimDate") or rev.get("reviewDate") or "")[:10],
                        "publisher": rev.get("publisher", {}).get("name", ""),
                        "rating": rev.get("textualRating", ""),
                        "url": link,
                    })

    add(run(days))
    if len(results) < min_results:
        add(run(None))
    results.sort(key=lambda x: x["date"], reverse=True)
    return results[:60]


if __name__ == "__main__":
    q = "vaccine"
    print(search_fact_checks(q))
    print(search_news(q))
    print(search_web(q))