import json
import os
from datetime import datetime

FILE = "rumors.json"


def load_rumors():
    if not os.path.exists(FILE):
        return []
    try:
        with open(FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def save_rumor(claim, category, label, res):
    """Save a checked rumor. If the same claim exists, update it instead of duplicating."""
    rumors = load_rumors()
    rumors = [r for r in rumors if r["claim"].strip().lower() != claim.strip().lower()]
    rumors.insert(0, {
        "claim": claim.strip(),
        "category": category,
        "verdict": label,                       # REAL / FAKE / UNVERIFIED
        "confidence": int(res["confidence"] * 100),
        "why": res.get("why", []),
        "fact_checks": len(res["fact_checks"]),
        "news_sources": len(res["evidence"]),
        "link": (res["fact_checks"][0]["url"] if res["fact_checks"]
                 else (res["evidence"][0]["url"] if res["evidence"] else "")),
        "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
    })
    with open(FILE, "w", encoding="utf-8") as f:
        json.dump(rumors[:500], f, ensure_ascii=False, indent=2)