import os
import requests
from dotenv import load_dotenv

load_dotenv()
g = os.getenv("GOOGLE_KEY")
n = os.getenv("GNEWS_KEY")
print("Google key loaded:", bool(g), "| GNews key loaded:", bool(n))

r = requests.get(
    "https://factchecktools.googleapis.com/v1alpha1/claims:search",
    params={"query": "vaccine", "key": g, "pageSize": 3},
    timeout=15,
)
print("\nGOOGLE status:", r.status_code)
print(r.text[:500])

r = requests.get(
    "https://gnews.io/api/v4/search",
    params={"q": "india", "lang": "en", "max": 3, "apikey": n},
    timeout=15,
)
print("\nGNEWS status:", r.status_code)
print(r.text[:500])