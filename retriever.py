import os
import requests
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv

load_dotenv()
GOOGLE_KEY = os.getenv("GOOGLE_KEY")
GNEWS_KEY = os.getenv("GNEWS_KEY")

def search_fact_checks(claim):
    """Existing fact-checks from Snopes, PolitiFact, etc."""
    url = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
    r = requests.get(url, params={"query": claim, "key": GOOGLE_KEY, "pageSize": 5, "languageCode": "en"}, timeout=15)   
    results = []
    for c in r.json().get("claims", []):
        for rev in c.get("claimReview", []):
            results.append({
                "claim": c.get("text", ""),
                "publisher": rev.get("publisher", {}).get("name", ""),
                "rating": rev.get("textualRating", ""),
                "url": rev.get("url", ""),
            })
    return results

import re

STOP = {"the", "a", "an", "is", "are", "was", "were", "on", "in", "of", "to", "and",
        "that", "this", "for", "with", "by", "from", "has", "have", "had", "it", "its",
        "as", "at", "be", "been", "will", "would", "can", "could", "says", "said"}
BLOCKED = {"youtube.com", "facebook.com", "linkedin.com", "instagram.com",
           "tiktok.com", "x.com", "twitter.com", "reddit.com", "pinterest.com"}


def _allowed(url):
    host = urlparse(url).netloc.lower().replace("www.", "")
    return not any(host == b or host.endswith("." + b) for b in BLOCKED)

def keywords(claim, n=6):
    words = re.findall(r"[A-Za-z0-9]+", claim)
    words = [w for w in words if w.lower() not in STOP and len(w) > 2]
    return " ".join(words[:n])

def search_news(claim):
    """Live news articles right now (tries keywords first, then the full claim)."""
    url = "https://gnews.io/api/v4/search"
    for q in (keywords(claim), claim[:100]):
        r = requests.get(url, params={"q": q, "lang": "en", "max": 10, "apikey": GNEWS_KEY}, timeout=15)
        data = r.json().get("articles", [])
        if data:
            break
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
from urllib.parse import urlparse

TAVILY_KEY = os.getenv("TAVILY_KEY")

def search_web(claim):
    """Live web search (no delay)."""
    try:
        r = requests.post(
            "https://api.tavily.com/search",
            headers={"Authorization": f"Bearer {TAVILY_KEY}"},
            json={"query": claim[:300], "topic": "news", "max_results": 12},
            timeout=20,
        )
        results = r.json().get("results", [])
    except Exception:
        return []
    articles = []
    for x in results:
        articles.append({
            "title": x.get("title", ""),
            "text": f'{x.get("title", "")}. {x.get("content", "")[:400]}',
            "source": urlparse(x.get("url", "")).netloc.replace("www.", ""),
            "url": x.get("url", ""),
            "published": x.get("published_date", ""),
        })
    return [a for a in articles if _allowed(a["url"])]
def _fc_query(topic, n, days):
    url = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
    params = {"query": topic, "key": GOOGLE_KEY, "pageSize": n, "languageCode": "en"}
    if days:
        params["maxAgeDays"] = days
    try:
        r = requests.get(url, params=params, timeout=15)
        return r.json().get("claims", [])
    except Exception:
        return []


def browse_fact_checks(topics, n=8, days=90):
    """Recent professional fact-checks for one topic or a list of topics."""
    if isinstance(topics, str):
        topics = [topics]

    def run(d):
        with ThreadPoolExecutor(max_workers=4) as ex:
            return list(ex.map(lambda t: _fc_query(t, n, d), topics))

    batches = run(days)
    if sum(len(b) for b in batches) < 3:      # nothing recent: widen to all dates
        batches = run(None)

    results, seen = [], set()
    for claims in batches:
        for c in claims:
            for rev in c.get("claimReview", []):
                link = rev.get("url", "")
                if not link or link in seen:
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
    results.sort(key=lambda x: x["date"], reverse=True)
    return results[:30]