import html
import pandas as pd
import streamlit as st
from retriever import browse_fact_checks
from rumors import load_rumors, save_rumor
from verifier import verify

CATEGORIES = {
    "🏛️ Politics": ["election", "minister", "government", "parliament"],
    "🎬 Entertainment": ["actor", "movie", "celebrity", "singer"],
    "🩺 Health": ["vaccine", "cancer", "covid", "doctor"],
    "🔬 Science & Tech": ["AI", "technology", "NASA", "scientist"],
    "🏏 Sports": ["cricket", "football", "olympics", "player"],
    "📱 Viral / Social Media": ["viral video", "viral post", "WhatsApp", "social media"],
    "🇮🇳 India": ["India", "Modi", "Indian government"],
}
RUMOR_CATS = ["Politics", "Entertainment", "Health", "Science & Tech", "Sports",
              "Viral / Social Media", "India", "Other"]


def rating_pill(rating):
    r = rating.lower()
    if any(w in r for w in ["false", "fake", "misleading", "no evidence", "unsubstantiated",
                            "hoax", "incorrect", "pants on fire", "satire", "scam"]):
        return "bad"
    if any(w in r for w in ["true", "correct", "accurate", "legit"]):
        return "good"
    return "mid"


def verdict_style(verdict):
    """color, background, glow, label, icon"""
    if verdict == "Likely TRUE":
        return "#22c55e", "rgba(34,197,94,0.10)", "rgba(34,197,94,0.45)", "REAL", "✅"
    if verdict == "Likely FALSE":
        return "#ef4444", "rgba(239,68,68,0.10)", "rgba(239,68,68,0.45)", "FAKE", "❌"
    return "#f59e0b", "rgba(245,158,11,0.10)", "rgba(245,158,11,0.45)", "UNVERIFIED", "⚠️"


@st.cache_data(ttl=3600, show_spinner=False)
def _get_items(topics):
    return browse_fact_checks(list(topics))


# ====================== BROWSE ======================
def render_browse():
    st.markdown("#### 📂 Recent claims reviewed by professional fact-checkers")

    choice = st.pills("Section", list(CATEGORIES), default=list(CATEGORIES)[0],
                      selection_mode="single", key="browse_cat", label_visibility="collapsed")
    choice = choice or list(CATEGORIES)[0]
    custom = st.text_input("🔎 Or search any topic", key="browse_q",
                           placeholder="e.g. election, flood, cricket, AI")
    rating_filter = st.radio("Show", ["All", "False / Misleading", "True", "Mixed / Other"],
                             horizontal=True, key="browse_f")

    topics = (custom.strip(),) if custom.strip() else tuple(CATEGORIES[choice])
    with st.spinner("Loading fact-checks..."):
        items = _get_items(topics)

    if rating_filter != "All":
        want = {"False / Misleading": "bad", "True": "good", "Mixed / Other": "mid"}[rating_filter]
        items = [i for i in items if rating_pill(i["rating"]) == want]

    n_bad = sum(1 for i in items if rating_pill(i["rating"]) == "bad")
    st.markdown(
        f'<div class="tiles">'
        f'<div class="tile"><div class="num">{len(items)}</div><div class="txt">Fact-checks</div></div>'
        f'<div class="tile"><div class="num">{n_bad}</div><div class="txt">False / misleading</div></div>'
        f'<div class="tile"><div class="num">{len({i["publisher"] for i in items})}</div>'
        f'<div class="txt">Fact-checkers</div></div></div>', unsafe_allow_html=True)

    if not items:
        st.info("Nothing found for this selection right now. Try another section, "
                "a different filter, or search your own topic.")

    for i, it in enumerate(items):
        pill = rating_pill(it["rating"])
        who = f" &nbsp;|&nbsp; Claimed by: {html.escape(it['claimant'][:60])}" if it["claimant"] else ""
        when = f" &nbsp;|&nbsp; {html.escape(it['date'])}" if it["date"] else ""
        st.markdown(f"""
        <div class="card" style="animation-delay:{min(i, 10) * 0.06}s">
          <span class="pill {pill}">{html.escape(it['rating'][:45])}</span>
          <div class="ctitle">{html.escape(it['claim'][:220])}</div>
          <div class="meta">Fact-checked by <b>{html.escape(it['publisher'])}</b>{when}{who}</div>
          <div class="meta"><a href="{html.escape(it['url'])}" target="_blank">Read the full fact-check →</a></div>
        </div>
        """, unsafe_allow_html=True)

    st.caption("Results come from the Google Fact Check Tools API. Each card links to the original publisher.")


# ====================== SUBMIT ======================
def render_submit():
    st.markdown("#### 📮 Heard something doubtful? Submit it. We check it and add it to the Rumor Board.")

    with st.form("rumor_form", clear_on_submit=True):
        claim = st.text_area("What is the rumor?", height=100,
                             placeholder="e.g. Drinking hot water every hour kills the coronavirus")
        category = st.selectbox("Category", RUMOR_CATS)
        submitted = st.form_submit_button("📮 Submit and check", use_container_width=True)

    if submitted:
        if len(claim.strip()) < 8:
            st.warning("Please describe the rumor in at least a few words.")
        else:
            with st.spinner("Checking live sources and fact-checkers..."):
                res = verify(claim.strip())
            color, bg, glow, label, icon = verdict_style(res["verdict"])
            save_rumor(claim, category, label, res)
            conf = int(res["confidence"] * 100)

            st.markdown(f"""
            <div class="verdict" style="--c:{color}; --bg:{bg}; --glow:{glow}; --w:{conf}%;">
              <div class="stampbox"><span class="vstamp">{icon} {label}</span></div>
              <p class="reason">{html.escape(res['reason'])}</p>
              <div class="bar-wrap"><div class="bar"></div></div>
              <div class="bar-text">Evidence strength: <b>{conf}%</b></div>
            </div>
            """, unsafe_allow_html=True)

            why_html = "".join(f"<li>{html.escape(w)}</li>" for w in res.get("why", []))
            if why_html:
                st.markdown(f"""
                <div class="why" style="--c:{color};">
                  <div class="why-title">💡 Why this result?</div><ul>{why_html}</ul>
                </div>
                """, unsafe_allow_html=True)
            st.success("Saved to the Rumor Board below.")

    # ---------- Rumor board ----------
    st.markdown("---")
    st.markdown("#### 📋 Rumor Board")
    rumors = load_rumors()

    if not rumors:
        st.info("No rumors submitted yet. Be the first!")
        return

    f1, f2 = st.columns(2)
    cat_f = f1.selectbox("Category", ["All"] + RUMOR_CATS, key="board_cat")
    ver_f = f2.selectbox("Verdict", ["All", "FAKE", "REAL", "UNVERIFIED"], key="board_ver")

    shown = [r for r in rumors
             if (cat_f == "All" or r["category"] == cat_f)
             and (ver_f == "All" or r["verdict"] == ver_f)]
    st.caption(f"Showing {len(shown)} of {len(rumors)} rumor(s)")

    for i, r in enumerate(shown[:30]):
        pill = {"FAKE": "bad", "REAL": "good"}.get(r["verdict"], "mid")
        why = html.escape(r["why"][-1]) if r.get("why") else ""
        link = (f'<div class="meta"><a href="{html.escape(r["link"])}" target="_blank">'
                f'See the evidence →</a></div>') if r.get("link") else ""
        st.markdown(f"""
        <div class="card" style="animation-delay:{min(i, 10) * 0.05}s">
          <span class="pill {pill}">{r['verdict']}</span>
          <span class="pill cat">{html.escape(r['category'])}</span>
          <div class="ctitle">{html.escape(r['claim'][:220])}</div>
          <div class="meta">{why}</div>
          <div class="meta">{r['fact_checks']} fact-check(s) &nbsp;|&nbsp; {r['news_sources']} news source(s)
            &nbsp;|&nbsp; {html.escape(r['time'])}</div>
          {link}
        </div>
        """, unsafe_allow_html=True)

    df = pd.DataFrame(rumors)[["time", "category", "claim", "verdict", "confidence"]]
    st.download_button("⬇️ Download all as CSV", df.to_csv(index=False).encode("utf-8"),
                       "rumors.csv", "text/csv")
    st.caption("Verdicts are automatic and not reviewed by a human. Always check the linked sources.")