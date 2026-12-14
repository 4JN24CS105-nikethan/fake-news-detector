import html
import random
import streamlit as st
import trafilatura
from verifier import verify
from sections import render_browse, render_submit, verdict_style

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered",
                   initial_sidebar_state="collapsed")

# ---------------- Animated background ----------------
HEADLINES = [
    "SHARE BEFORE IT'S DELETED!!!", "HOAX", "You won't believe what they hid",
    "FAKE", "BREAKING: miracle cure found", "Doctors HATE this trick",
    "MISLEADING", "Anonymous source claims...", "UNVERIFIED", "Forward to 10 friends",
    "FACT CHECK", "100% TRUE (not clickbait)", "FALSE", "Experts are SHOCKED",
    "Viral post spreads panic", "SATIRE", "Leaked report 'proves' everything",
]
random.seed(7)
items = ""
for h in HEADLINES:
    cls = "stamp" if (h.isupper() and len(h) < 14) else "hl"
    items += (f'<span class="{cls}" style="left:{random.randint(0, 85)}%;'
              f'animation-duration:{random.randint(20, 38)}s;'
              f'animation-delay:-{random.randint(0, 35)}s;'
              f'font-size:{random.choice([0.8, 0.9, 1.0, 1.15])}rem">{html.escape(h)}</span>')

st.markdown(f'<div class="bg"><div class="grid"></div><div class="scan"></div>{items}</div>',
            unsafe_allow_html=True)

# ---------------- Styling ----------------
st.markdown("""
<style>
@property --num {syntax: '<integer>'; inherits: false; initial-value: 0;}

.stApp {background: radial-gradient(circle at 20% 0%, #1e1b4b 0%, #0b0f1a 55%, #05070d 100%);}
header[data-testid="stHeader"] {background: transparent;}
#MainMenu, footer {visibility: hidden;}
[data-testid="stSidebar"], [data-testid="stSidebarNav"], [data-testid="collapsedControl"],
[data-testid="stSidebarCollapsedControl"] {display: none !important;}
.block-container {max-width: 880px; padding-top: 2rem; position: relative; z-index: 2;}

/* ----- background layer ----- */
.bg {position: fixed; inset: 0; overflow: hidden; z-index: 0; pointer-events: none;}
.grid {
    position: absolute; inset: -50px;
    background-image: linear-gradient(rgba(99,102,241,0.10) 1px, transparent 1px),
                      linear-gradient(90deg, rgba(99,102,241,0.10) 1px, transparent 1px);
    background-size: 50px 50px; animation: gridmove 12s linear infinite;
}
@keyframes gridmove {to {transform: translate(50px, 50px);}}
.scan {
    position: absolute; left: 0; right: 0; height: 140px;
    background: linear-gradient(to bottom, transparent, rgba(124,58,237,0.18), transparent);
    animation: scan 7s linear infinite;
}
@keyframes scan {from {top: -150px;} to {top: 100%;}}
.hl, .stamp {position: absolute; top: 0; white-space: nowrap; animation: floatup linear infinite;}
.hl {
    color: rgba(165,180,252,0.55); font-family: monospace;
    border: 1px dashed rgba(165,180,252,0.3); padding: 0.25rem 0.6rem; border-radius: 6px;
}
.stamp {
    color: rgba(248,113,113,0.65); border: 3px solid rgba(248,113,113,0.5);
    padding: 0.1rem 0.7rem; border-radius: 6px; font-weight: 900; letter-spacing: 3px;
}
@keyframes floatup {
    0%   {transform: translateY(105vh) rotate(-4deg); opacity: 0;}
    10%  {opacity: 1;}
    90%  {opacity: 1;}
    100% {transform: translateY(-15vh) rotate(5deg); opacity: 0;}
}

/* ----- hero with glitch title ----- */
.hero {
    text-align: center; padding: 2rem 1rem 1.2rem 1rem; margin-bottom: 1rem;
    border-radius: 22px; background: rgba(15,20,40,0.55); backdrop-filter: blur(8px);
    border: 1px solid rgba(129,140,248,0.35); box-shadow: 0 0 40px rgba(99,102,241,0.25);
}
.glitch {
    position: relative; font-size: 2.3rem; font-weight: 900; margin: 0; color: #fff;
    letter-spacing: 1px;
}
.glitch::before, .glitch::after {
    content: attr(data-text); position: absolute; left: 0; right: 0; top: 0; overflow: hidden;
}
.glitch::before {color: #22d3ee; transform: translateX(-2px); animation: gl1 3s infinite steps(1);}
.glitch::after  {color: #f43f5e; transform: translateX(2px);  animation: gl2 3s infinite steps(1);}
@keyframes gl1 {0%,90%,100% {clip-path: inset(0 0 100% 0);} 92% {clip-path: inset(10% 0 55% 0);} 96% {clip-path: inset(60% 0 10% 0);}}
@keyframes gl2 {0%,88%,100% {clip-path: inset(0 0 100% 0);} 90% {clip-path: inset(50% 0 20% 0);} 95% {clip-path: inset(5% 0 70% 0);}}
.hero p {margin: 0.6rem 0 0 0; color: #c7d2fe; opacity: 0.9;}

/* ----- top navigation tabs ----- */
div[data-baseweb="tab-list"] {
    gap: 8px; background: rgba(15,20,40,0.7); padding: 6px; border-radius: 18px;
    border: 1px solid rgba(129,140,248,0.35); box-shadow: 0 0 25px rgba(99,102,241,0.2);
    margin-bottom: 1rem;
}
button[data-baseweb="tab"] {
    flex: 1; justify-content: center; border-radius: 12px; font-weight: 800;
    color: #c7d2fe; padding: 0.7rem 0.6rem; background: transparent;
    transition: transform .2s ease, background .2s ease, box-shadow .2s ease;
}
button[data-baseweb="tab"]:hover {background: rgba(99,102,241,0.25); color: #fff; transform: translateY(-2px);}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #fff; background: linear-gradient(110deg, #4f46e5, #7c3aed, #db2777);
    box-shadow: 0 0 22px rgba(124,58,237,0.55);
}
div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] {display: none;}

/* ----- inputs ----- */
.stTextArea textarea, .stTextInput input {
    background: rgba(15,20,40,0.7) !important; color: #f1f5f9 !important;
    border: 1px solid rgba(129,140,248,0.4) !important; border-radius: 14px !important;
    transition: all .25s ease;
}
.stTextArea textarea:focus, .stTextInput input:focus {
    border-color: #a78bfa !important;
    box-shadow: 0 0 0 3px rgba(167,139,250,0.35), 0 0 25px rgba(167,139,250,0.35) !important;
}
div[data-baseweb="select"] > div {
    background: rgba(15,20,40,0.7) !important; border: 1px solid rgba(129,140,248,0.4) !important;
    border-radius: 14px !important;
}

/* ----- buttons ----- */
div.stButton > button, div[data-testid="stFormSubmitButton"] > button, div.stDownloadButton > button {
    border-radius: 14px; font-weight: 700; color: #e0e7ff;
    background: rgba(30,35,70,0.75); border: 1px solid rgba(129,140,248,0.4);
    transition: transform .2s ease, box-shadow .2s ease, background .2s ease;
}
div.stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover,
div.stDownloadButton > button:hover {
    transform: translateY(-4px) scale(1.02); border-color: #a78bfa; color: #fff;
    box-shadow: 0 8px 25px rgba(124,58,237,0.5); background: rgba(67,56,202,0.55);
}
div.stButton > button:active {transform: translateY(0) scale(0.97);}
div.stButton > button[kind="primary"], button[data-testid="stBaseButton-primary"] {
    color: #fff; border: none; padding: 0.7rem 1rem; font-size: 1.1rem;
    background: linear-gradient(110deg, #4f46e5, #7c3aed, #db2777, #7c3aed, #4f46e5);
    background-size: 300% 100%; animation: shimmer 4s linear infinite;
    box-shadow: 0 0 25px rgba(124,58,237,0.55);
}
@keyframes shimmer {to {background-position: -300% 0;}}

/* category pills (st.pills) */
button[data-testid="stBaseButton-pills"], button[data-testid="stBaseButton-pillsActive"] {
    border-radius: 999px !important; font-weight: 700;
    background: rgba(30,35,70,0.75); border: 1px solid rgba(129,140,248,0.4); color: #e0e7ff;
    transition: transform .2s ease, box-shadow .2s ease;
}
button[data-testid="stBaseButton-pills"]:hover {transform: translateY(-3px); box-shadow: 0 6px 18px rgba(124,58,237,0.45);}
button[data-testid="stBaseButton-pillsActive"] {
    background: linear-gradient(110deg, #4f46e5, #7c3aed, #db2777) !important;
    color: #fff !important; border-color: transparent !important;
    box-shadow: 0 0 18px rgba(124,58,237,0.55);
}

/* ----- scanner while loading ----- */
.scanner {
    text-align: center; padding: 1.8rem; border-radius: 18px; margin: 1rem 0;
    background: rgba(15,20,40,0.65); border: 1px solid rgba(34,211,238,0.4);
}
.ring {
    width: 70px; height: 70px; margin: 0 auto 1rem auto; border-radius: 50%;
    border: 4px solid rgba(34,211,238,0.2); border-top-color: #22d3ee;
    animation: spin 0.9s linear infinite; box-shadow: 0 0 25px rgba(34,211,238,0.5);
}
@keyframes spin {to {transform: rotate(360deg);}}
.steps {position: relative; height: 1.6rem; color: #67e8f9; font-family: monospace;}
.steps span {position: absolute; left: 0; right: 0; opacity: 0; animation: stepfade 8s infinite;}
.steps span:nth-child(2) {animation-delay: 2s;}
.steps span:nth-child(3) {animation-delay: 4s;}
.steps span:nth-child(4) {animation-delay: 6s;}
@keyframes stepfade {0% {opacity: 0;} 5%,22% {opacity: 1;} 27%,100% {opacity: 0;}}

/* ----- verdict ----- */
.verdict {
    position: relative; border-radius: 20px; padding: 1.6rem; margin: 1.2rem 0 1rem 0;
    background: var(--bg); border: 2px solid var(--c);
    box-shadow: 0 0 35px var(--glow); animation: popin .5s ease both;
}
@keyframes popin {from {opacity: 0; transform: translateY(25px) scale(0.96);}}
.stampbox {text-align: center; margin: 0.2rem 0 0.8rem 0;}
.vstamp {
    display: inline-block; font-size: 2.4rem; font-weight: 900; letter-spacing: 4px;
    color: var(--c); border: 6px solid var(--c); border-radius: 12px; padding: 0.1rem 1.2rem;
    transform: rotate(-6deg); animation: slam .6s cubic-bezier(.2,1.6,.4,1) both; animation-delay: .25s;
    text-shadow: 0 0 18px var(--glow);
}
@keyframes slam {from {opacity: 0; transform: rotate(-6deg) scale(3.2);} 60% {opacity: 1;}}
.reason {text-align: center; color: #e2e8f0; margin: 0.3rem 0 1rem 0;}
.bar-wrap {background: rgba(148,163,184,0.25); border-radius: 999px; height: 14px; overflow: hidden;}
.bar {height: 14px; border-radius: 999px; background: var(--c); width: var(--w);
      box-shadow: 0 0 14px var(--c); animation: grow 1.4s ease-out both;}
@keyframes grow {from {width: 0;}}
.bar-text {text-align: center; margin-top: 0.5rem; color: #cbd5e1;}
.count {display: inline-block; font-weight: 800; counter-reset: num var(--num);
        animation: cnt 1.4s ease-out both;}
.count::after {content: counter(num) "%";}
@keyframes cnt {from {--num: 0;}}

/* ----- why box ----- */
.why {
    background: rgba(15,20,40,0.65); border-left: 5px solid var(--c);
    border-radius: 14px; padding: 1rem 1.2rem; margin: 0.5rem 0 1rem 0;
    color: #e2e8f0; animation: slidein .6s ease both; animation-delay: .5s;
}
.why-title {font-weight: 800; color: var(--c); margin-bottom: 0.4rem; font-size: 1.05rem;}
.why ul {margin: 0; padding-left: 1.2rem;}
.why li {margin: 0.35rem 0; line-height: 1.5;}

/* ----- tiles and cards ----- */
.tiles {display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.8rem; margin: 1rem 0;}
.tile {
    background: rgba(15,20,40,0.65); border: 1px solid rgba(129,140,248,0.3);
    border-radius: 16px; padding: 1rem; text-align: center; color: #e2e8f0;
    transition: transform .25s ease, box-shadow .25s ease; animation: popin .5s ease both;
}
.tile:hover {transform: translateY(-5px); box-shadow: 0 10px 25px rgba(99,102,241,0.4);}
.tile .num {font-size: 1.9rem; font-weight: 800; color: #a5b4fc;}
.tile .txt {font-size: 0.85rem; opacity: 0.8;}
.badge {display: inline-block; padding: 0.35rem 0.9rem; border-radius: 999px; font-size: 0.85rem;
        background: rgba(99,102,241,0.2); border: 1px solid rgba(129,140,248,0.4);
        color: #c7d2fe; margin-bottom: 1rem;}
.card {
    background: rgba(15,20,40,0.65); border: 1px solid rgba(129,140,248,0.3);
    border-radius: 14px; padding: 0.9rem 1rem; margin-bottom: 0.7rem; color: #e2e8f0;
    transition: transform .2s ease, border-color .2s ease, box-shadow .2s ease;
    animation: slidein .5s ease both;
}
.card:hover {transform: translateX(6px); border-color: #a78bfa; box-shadow: 0 6px 20px rgba(124,58,237,0.35);}
@keyframes slidein {from {opacity: 0; transform: translateX(-30px);}}
.card a {text-decoration: none; font-weight: 600; color: #93c5fd;}
.card .meta {font-size: 0.85rem; opacity: 0.85; margin-top: 0.35rem;}
.card .ctitle {font-size: 1.02rem; font-weight: 600; margin: 0.45rem 0 0.2rem 0;}
.pill {display: inline-block; padding: 0.1rem 0.6rem; border-radius: 999px; font-size: 0.78rem;
       font-weight: 700; margin-right: 0.4rem;}
.pill.bad {background: rgba(239,68,68,0.2); color: #f87171;}
.pill.good {background: rgba(34,197,94,0.2); color: #4ade80;}
.pill.mid {background: rgba(245,158,11,0.2); color: #fbbf24;}
.pill.cat {background: rgba(99,102,241,0.25); color: #c7d2fe;}

h2, h3, h4, .stApp label, .stApp .stCaption, .stApp [data-testid="stCaptionContainer"] {color: #c7d2fe !important;}

@media (prefers-reduced-motion: reduce) {* {animation: none !important; transition: none !important;}}
/* ----- larger fonts ----- */
html {font-size: 19px;}                       /* default is 16px; raise for bigger */
.block-container {max-width: 960px;}          /* a little wider so bigger text fits */

.stApp, .stMarkdown p, .stMarkdown li, .stCaption, label,
[data-testid="stCaptionContainer"] {font-size: 1.1rem !important;}

.stTextArea textarea, .stTextInput input {font-size: 1.15rem !important;}
div.stButton > button, div[data-testid="stFormSubmitButton"] > button,
div.stDownloadButton > button {font-size: 1.1rem !important;}
button[data-baseweb="tab"] {font-size: 1.15rem !important;}

.glitch {font-size: 2.8rem;}
.vstamp {font-size: 2.8rem;}
.reason {font-size: 1.15rem;}
.why li, .card, .card .meta {font-size: 1.1rem;}
.card .ctitle {font-size: 1.2rem;}
.tile .num {font-size: 2.3rem;}
.tile .txt, .badge, .pill {font-size: 1rem;}
/* ----- hide Streamlit toolbar (Fork, GitHub, menu) ----- */
[data-testid="stToolbar"],
[data-testid="stAppToolbar"],
[data-testid="stToolbarActions"],
[data-testid="stAppDeployButton"],
[data-testid="stDecoration"],
.stAppDeployButton,
.stDeployButton,
[class*="viewerBadge"],
[class*="ToolbarActions"] {
    display: none !important;
    visibility: hidden !important;
}
/* ----- hide bottom-right viewer badge (avatar + Hosted with Streamlit) ----- */
[class*="viewerBadge"],
[class*="_profileContainer_"],
[class*="_profilePreview_"],
[class*="_viewerBadge_"],
[data-testid="appCreatorAvatar"],
[data-testid="stBottomBlockContainer"] a[href*="streamlit.io"] {
    display: none !important;
    visibility: hidden !important;
}
</style>
""", unsafe_allow_html=True)

# ---------------- Header ----------------
st.markdown("""
<div class="hero">
  <h1 class="glitch" data-text="📰 Real-Time Fake News Detector">📰 Real-Time Fake News Detector</h1>
  <p>Check a claim, browse professional fact-checks, or submit a rumor.</p>
</div>
""", unsafe_allow_html=True)

# ---------------- State ----------------
if "claim_text" not in st.session_state:
    st.session_state.claim_text = ""
if "history" not in st.session_state:
    st.session_state.history = []


def set_example(text):
    st.session_state.claim_text = text


def rerun_claim(text):
    st.session_state.claim_text = text
    st.session_state.auto = True


def clear_all():
    st.session_state.claim_text = ""


# ---------------- Result display ----------------
def show_result(claim):
    scanner = st.empty()
    scanner.markdown("""
    <div class="scanner">
      <div class="ring"></div>
      <div class="steps">
        <span>▸ Reading the claim...</span>
        <span>▸ Asking professional fact-checkers...</span>
        <span>▸ Scanning live news sources...</span>
        <span>▸ Running AI verification...</span>
      </div>
    </div>
    """, unsafe_allow_html=True)
    res = verify(claim)
    scanner.empty()

    color, bg, glow, label, icon = verdict_style(res["verdict"])
    st.caption(f"Claim checked: {res.get('checked_claim', claim)}")
    st.session_state.history = [(claim, label)] + [h for h in st.session_state.history if h[0] != claim]
    st.session_state.history = st.session_state.history[:5]

    conf = int(res["confidence"] * 100)
    st.markdown(f"""
    <div class="verdict" style="--c:{color}; --bg:{bg}; --glow:{glow}; --w:{conf}%;">
      <div class="stampbox"><span class="vstamp">{icon} {label}</span></div>
      <p class="reason">{html.escape(res['reason'])}</p>
      <div class="bar-wrap"><div class="bar"></div></div>
      <div class="bar-text">Evidence strength: <span class="count" style="--num:{conf}"></span></div>
    </div>
    """, unsafe_allow_html=True)

    why_lines = res.get("why", [])
    if why_lines:
        why_html = "".join(f"<li>{html.escape(w)}</li>" for w in why_lines)
        st.markdown(f"""
        <div class="why" style="--c:{color};">
          <div class="why-title">💡 Why this result?</div>
          <ul>{why_html}</ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="tiles">
      <div class="tile"><div class="num">{len(res['fact_checks'])}</div><div class="txt">Fact-checks matched</div></div>
      <div class="tile" style="animation-delay:.1s"><div class="num">{len(res['evidence'])}</div><div class="txt">News sources used</div></div>
      <div class="tile" style="animation-delay:.2s"><div class="num">{res['style_fake_prob']:.0%}</div><div class="txt">Sensational-style score</div></div>
    </div>
    """, unsafe_allow_html=True)

    if res["style_fake_prob"] > 0.85:
        st.markdown('<span class="badge">⚠️ Writing style: strongly sensational wording</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="badge">✍️ Writing style: no strong sensational wording</span>', unsafe_allow_html=True)

    if res["fact_checks"]:
        st.subheader("📋 Professional fact-checks")
        for i, c in enumerate(res["fact_checks"]):
            r = c["rating"].lower()
            if any(w in r for w in ["false", "fake", "misleading", "no evidence", "unsubstantiated", "hoax"]):
                pill = "bad"
            elif "true" in r or "correct" in r:
                pill = "good"
            else:
                pill = "mid"
            st.markdown(f"""
            <div class="card" style="animation-delay:{i * 0.12}s">
              <span class="pill {pill}">{html.escape(c['rating'][:40])}</span>
              <b>{html.escape(c['publisher'])}</b>
              <div class="meta">Claim reviewed: {html.escape(c['claim'][:150])}</div>
              <div class="meta"><a href="{html.escape(c['url'])}" target="_blank">Read full fact-check →</a></div>
            </div>
            """, unsafe_allow_html=True)

    if res["evidence"]:
        st.subheader("📰 Live news evidence")
        for i, a in enumerate(res["evidence"]):
            st.markdown(f"""
            <div class="card" style="animation-delay:{i * 0.12}s">
              <a href="{html.escape(a['url'])}" target="_blank">{html.escape(a['title'])}</a>
              <div class="meta">{html.escape(a['source'])} &nbsp;|&nbsp;
                <span class="pill good">supports {a['supports']:.0%}</span>
                <span class="pill bad">contradicts {a['contradicts']:.0%}</span>
              </div>
            </div>
            """, unsafe_allow_html=True)

    st.caption("This tool estimates credibility from live evidence. It can be wrong, "
               "especially for very fresh news. Always check the linked sources.")


# ---------------- Tabs ----------------
tab_check, tab_browse, tab_submit = st.tabs(
    ["🔍 Check a Claim", "📂 Browse Fact-Checks", "📮 Submit a Rumor"])

with tab_check:
    st.text_area("Enter news / claim / URL", key="claim_text", height=110,
                 placeholder="e.g. Vaccines cause autism")

    st.caption("Try an example:")
    e1, e2, e3 = st.columns(3)
    e1.button("💉 Vaccines cause autism", on_click=set_example,
              args=("Vaccines cause autism",), use_container_width=True)
    e2.button("📡 5G spreads coronavirus", on_click=set_example,
              args=("5G towers spread the coronavirus",), use_container_width=True)
    e3.button("👽 Aliens in Bengaluru", on_click=set_example,
              args=("Aliens landed in Bengaluru today",), use_container_width=True)

    b1, b2 = st.columns([4, 1])
    check = b1.button("🔍 Scan this claim", type="primary", use_container_width=True)
    b2.button("🗑️ Clear", on_click=clear_all, use_container_width=True)

    auto = st.session_state.pop("auto", False)

    if check or auto:
        user_input = st.session_state.claim_text.strip()
        claim = None
        if not user_input:
            st.warning("Please enter something first.")
        elif user_input.startswith("http"):
            with st.spinner("Reading the article..."):
                downloaded = trafilatura.fetch_url(user_input)
                text = trafilatura.extract(downloaded) if downloaded else None
            if not text:
                st.error("Couldn't read that link. Paste the headline instead.")
            else:
                claim = ". ".join(text.split(". ")[:2])
                st.info(f"Claim extracted from the link: {claim}")
        else:
            claim = user_input

        if claim:
            show_result(claim)

    if st.session_state.history:
        st.markdown("---")
        st.caption("🕘 Recent checks (click to scan again)")
        for i, (h_claim, h_label) in enumerate(st.session_state.history):
            hicon = {"REAL": "✅", "FAKE": "❌"}.get(h_label, "⚠️")
            st.button(f"{hicon} {h_claim[:70]}", key=f"hist{i}", on_click=rerun_claim,
                      args=(h_claim,), use_container_width=True)

with tab_browse:
    render_browse()

with tab_submit:
    render_submit()
import streamlit.components.v1 as components

components.html("""
<script>
(function () {
  function hideBadge() {
    var docs = [];
    try { docs.push(window.parent.document); } catch (e) {}
    try { docs.push(window.parent.parent.document); } catch (e) {}
    docs.forEach(function (d) {
      var sel = '[class*="_profilePreview_"], [class*="_profileImage_"], [class*="_viewerBadge_"]';
      d.querySelectorAll(sel).forEach(function (el) {
        var node = el;
        // climb to the fixed-position box that holds the badge and hide that whole box
        for (var i = 0; i < 6 && node && node !== d.body; i++) {
          if (window.getComputedStyle(node).position === 'fixed') break;
          node = node.parentElement;
        }
        if (node && node !== d.body) { node.style.display = 'none'; }
        else { el.style.display = 'none'; }
      });
    });
  }
  hideBadge();
  setInterval(hideBadge, 1000);
})();
</script>
""", height=0)