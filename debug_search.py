from retriever import search_news, search_fact_checks

claim = input("Claim: ")
arts = search_news(claim)
print("\nNews articles found:", len(arts))
for a in arts:
    print("-", a["source"], "|", a["title"][:80])
print("Fact-checks found:", len(search_fact_checks(claim)))