from retriever import search_news, search_web
from verifier import clean_claim, analyze_evidence

claim = input("Claim: ")
c = clean_claim(claim)
print("Text sent to search:", c)

n = search_news(c)
w = search_web(c)
print("GNews returned:", len(n), "| Tavily returned:", len(w))

used, net = analyze_evidence(c, n + w)
print("Kept after relevance filter:", len(used), "| net score:", round(net, 2))
for a in used:
    print(f'{a["source"][:22]:22} sim={a["similarity"]} title_sim={a.get("title_sim")} '
          f'supports={a["supports"]} contradicts={a["contradicts"]} | {a["title"][:50]}')