import csv
from verifier import verify

# (claim, what YOU verified manually: "TRUE", "FALSE")
tests = [
    ("Covid-19 vaccine causes turbo cancer", "FALSE"),
    ("RFK Jr. blames measles outbreak on Anthony Fauci", "TRUE"),
    # add 20-30 more: recent true news, known hoaxes, and a few fake claims
]

rows, correct, answered = [], 0, 0
for claim, truth in tests:
    r = verify(claim)
    pred = {"Likely TRUE": "TRUE", "Likely FALSE": "FALSE"}.get(r["verdict"], "UNVERIFIED")
    if pred != "UNVERIFIED":
        answered += 1
        correct += (pred == truth)
    rows.append([claim, truth, pred, f"{r['confidence']:.0%}", len(r["fact_checks"]), len(r["evidence"])])
    print(f"{pred:11} (truth: {truth:5}) | {claim[:60]}")

with open("live_results.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["claim", "truth", "prediction", "confidence", "fact_checks", "news_used"])
    w.writerows(rows)

print(f"\nTotal: {len(tests)} | Answered: {answered} | Unverified: {len(tests)-answered}")
if answered:
    print(f"Accuracy on answered claims: {correct/answered:.0%}")
print(f"Coverage (answered/total): {answered/len(tests):.0%}")