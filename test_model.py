import joblib

model = joblib.load("style_model.joblib")

tests = [
    "SHOCKING!!! You won't believe what the government is hiding from you. Share before they delete this!",
    "The finance ministry said on Tuesday that the quarterly GDP growth figures will be released next week, according to an official statement.",
    "Doctors HATE this miracle cure, big pharma is trying to silence the truth!!!",
    "The central bank kept interest rates unchanged on Wednesday, citing steady inflation.",
]

for t in tests:
    p = model.predict_proba([t.lower()])[0][1]   # probability of "fake-like"
    label = "FAKE-like" if p > 0.5 else "REAL-like"
    print(f"{label} ({p:.0%} fake)  |  {t[:70]}...")