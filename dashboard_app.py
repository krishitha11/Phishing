"""
SpamShield - WhatsApp-style message checker (redesigned dashboard)

Run:  streamlit run dashboard_app.py

MODEL HOOK: replace `predict_spam_probability` and `explain_words` below with
your RoBERTa + LIME code from app.py. Everything else (layout, cards, chat,
analysis panel) keeps working as long as those two functions keep the same
inputs/outputs.
"""

import html
import math
import re
from datetime import datetime
from urllib.parse import urlparse

import streamlit as st

st.set_page_config(
    page_title="SpamShield | Message checker",
    page_icon="🛡️",
    layout="wide",
)

# --------------------------------------------------------------------------
# Demo inbox
# --------------------------------------------------------------------------
INBOX = [
    ("Maya", "Hey! Are we still meeting at the library after class?", "9:14 AM"),
    ("Campus Updates", "Reminder: the robotics club meets in Lab 204 at 4 PM today.", "9:18 AM"),
    ("Unknown number", "URGENT: Your bank account will be blocked today. Verify now at http://secure-bank-login.example.net", "9:22 AM"),
    ("Riya", "Lunch at 1? I'll save you a seat near the window.", "9:31 AM"),
    ("Unknown number", "Congratulations! You won a Rs 50,000 lottery prize. Claim now: bit.ly/claim-prize-now", "9:40 AM"),
    ("Mom", "Call me when you are free, nothing urgent.", "9:52 AM"),
    ("Delivery Desk", "Your parcel is held. Pay Rs 25 customs fee and confirm your KYC at http://parcel-track-verify.top/login", "10:05 AM"),
    ("Arjun", "Did you push the code for the review? I need to check the repo.", "10:12 AM"),
]

# --------------------------------------------------------------------------
# MODEL HOOK  (swap these two functions for your real model)
# --------------------------------------------------------------------------
SUSPICIOUS_WORDS = {
    "urgent": 0.22, "verify": 0.20, "blocked": 0.20, "suspended": 0.20,
    "click": 0.12, "claim": 0.15, "winner": 0.20, "won": 0.12, "prize": 0.20,
    "lottery": 0.25, "otp": 0.20, "password": 0.15, "kyc": 0.20, "free": 0.10,
    "bank": 0.08, "account": 0.08, "login": 0.12, "confirm": 0.10,
    "fee": 0.10, "congratulations": 0.12, "held": 0.08, "pay": 0.08,
}
URL_RE = re.compile(r"(https?://\S+|www\.\S+|\b(?:bit\.ly|tinyurl\.com)/\S+)", re.I)
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "cutt.ly"}
RISKY_TLDS = {".top", ".xyz", ".click", ".link", ".work"}
BRAND_WORDS = ("bank", "secure", "login", "verify", "kyc", "pay", "track")


def analyse_links(text):
    """Return a list of (link, [reasons]) for every link found in the text."""
    results = []
    for raw in URL_RE.findall(text):
        link = raw.rstrip(".,)")
        parsed = urlparse(link if "//" in link else "http://" + link)
        host = (parsed.hostname or "").lower()
        reasons = []
        if link.lower().startswith("http://"):
            reasons.append("Not encrypted (http, not https)")
        if host in SHORTENERS:
            reasons.append("URL shortener hides the real destination")
        if host.count("-") >= 1 and any(b in host for b in BRAND_WORDS):
            reasons.append("Trust words stuffed into a hyphenated domain")
        if any(host.endswith(t) for t in RISKY_TLDS):
            reasons.append("Domain ending is often used in scams")
        if host.endswith(".example.net") or host.endswith(".example.com"):
            reasons.append("Not a recognised bank or company domain")
        results.append((link, reasons))
    return results


def explain_words(text):
    """Return [(word, weight)] for the words pushing the score up.
    >>> Replace with your LIME explanation output. <<<"""
    seen, out = set(), []
    for w in re.findall(r"[A-Za-z']+", text):
        lw = w.lower()
        if lw in SUSPICIOUS_WORDS and lw not in seen:
            seen.add(lw)
            out.append((lw, SUSPICIOUS_WORDS[lw]))
    return sorted(out, key=lambda x: -x[1])


def predict_spam_probability(text):
    """Return a spam probability between 0 and 1.
    >>> Replace with your RoBERTa prediction. <<<"""
    word_sum = sum(wt for _, wt in explain_words(text))
    link_flags = sum(len(r) for _, r in analyse_links(text))
    z = -3.2 + 7.0 * word_sum + 1.0 * link_flags
    return 1 / (1 + math.exp(-z))


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def verdict(prob, threshold):
    if prob >= threshold:
        return "spam"
    if prob >= max(threshold - 0.30, 0.10):
        return "unsure"
    return "safe"


def pct(prob):
    return int(min(max(round(prob * 100), 1), 99))


def flat(s):
    """Strip indentation so Streamlit's markdown never treats HTML as code."""
    return "".join(line.strip() for line in s.splitlines())


def highlight(text):
    """Escape the message and mark suspicious words and links."""
    safe = html.escape(text)
    safe = URL_RE.sub(lambda m: f'<span class="lnk">{m.group(0)}</span>', safe)

    def mark(m):
        w = m.group(0)
        return f"<mark>{w}</mark>" if w.lower() in SUSPICIOUS_WORDS else w

    parts = re.split(r'(<span class="lnk">.*?</span>)', safe)
    parts = [p if p.startswith('<span class="lnk">') else re.sub(r"[A-Za-z']+", mark, p) for p in parts]
    return "".join(parts)


# --------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------
st.markdown(
    flat(
        """
<style>
.stApp {background: linear-gradient(160deg,#f3efe6 0%,#e8f1ed 55%,#dfeee8 100%);}
.block-container {padding-top: 1.6rem; max-width: 1250px;}
header[data-testid="stHeader"] {background: transparent;}
.hero {background: linear-gradient(120deg,#1f5c52 0%,#2f8a73 60%,#4cb08f 100%);
 margin-bottom: 18px; border-radius: 22px; padding: 26px 30px; color: #fff; display:flex;
 justify-content: space-between; align-items:center; box-shadow:0 10px 30px rgba(31,92,82,.28);}
.hero h1 {margin:0; font-size: 2rem; letter-spacing:.2px; color:#fff;}
.hero p {margin:6px 0 0; opacity:.92; font-size:1rem;}
.pill {background: rgba(255,255,255,.18); padding: 8px 16px; border-radius: 999px;
 font-weight:600; display:inline-flex; align-items:center; gap:8px; backdrop-filter: blur(4px);}
.dot {width:10px; height:10px; border-radius:50%; background:#8dffb0; display:inline-block;
 animation: pulse 1.6s infinite;}
.dot.off {background:#ffb4a8; animation:none;}
@keyframes pulse {0%{box-shadow:0 0 0 0 rgba(141,255,176,.7)}70%{box-shadow:0 0 0 10px rgba(141,255,176,0)}100%{box-shadow:0 0 0 0 rgba(141,255,176,0)}}
.cards {display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin:18px 0 10px;}
.card {background:#fff; border-radius:18px; padding:16px 18px; box-shadow:0 4px 14px rgba(0,0,0,.06);
 border-top: 5px solid #ccc; transition: transform .15s;}
.card:hover {transform: translateY(-3px);}
.card .lbl {font-size:.85rem; color:#667; font-weight:600; letter-spacing:.3px;}
.card .num {font-size:2.3rem; font-weight:700; line-height:1.15;}
.card.scan {border-color:#2f6fd6;} .card.scan .num {color:#2f6fd6;}
.card.safe {border-color:#2e9d5b;} .card.safe .num {color:#2e9d5b;}
.card.spam {border-color:#d1432f;} .card.spam .num {color:#d1432f;}
.card.unsure {border-color:#e0a21a;} .card.unsure .num {color:#c68a0a;}
.chat-head {background:#235a52; color:#fff; padding:14px 20px; border-radius:18px 18px 0 0;
 display:flex; justify-content:space-between; font-weight:700; font-size:1.1rem;}
.chat-wrap {background:#ece7df; border-radius:0 0 18px 18px; padding:16px; height:470px;
 overflow-y:auto; display:flex; flex-direction:column-reverse; gap:12px;
 box-shadow:0 4px 14px rgba(0,0,0,.06);}
.msg {background:#fff; border-radius:14px; padding:10px 14px 8px; max-width:88%;
 border-left:6px solid #2e9d5b; box-shadow:0 2px 6px rgba(0,0,0,.07);
 animation: slide .35s ease-out;}
.msg.spam {background:#fbeceA; border-color:#d1432f;}
.msg.unsure {background:#fff6e0; border-color:#e0a21a;}
@keyframes slide {from{opacity:0; transform: translateY(10px)} to{opacity:1; transform:none}}
.msg .who {font-weight:700; color:#235a52; font-size:.9rem;}
.msg .txt {font-size:1rem; margin:3px 0 6px; color:#1d1d1d; word-break: break-word;}
.msg .meta {display:flex; justify-content:space-between; align-items:center; font-size:.82rem; gap:14px;}
.tag {font-weight:700;} .tag.safe{color:#1f7a45;} .tag.spam{color:#b3321f;} .tag.unsure{color:#a87500;}
.time {color:#777;}
.bar {height:6px; background:#0000001a; border-radius:6px; margin-top:6px; overflow:hidden;}
.bar i {display:block; height:100%; border-radius:6px;}
.bar i.safe{background:#2e9d5b;} .bar i.spam{background:#d1432f;} .bar i.unsure{background:#e0a21a;}
.panel {background:#fff; border-radius:18px; padding:20px; box-shadow:0 4px 14px rgba(0,0,0,.06);}
.panel h3 {margin:0 0 10px; color:#235a52; font-size:1.15rem;}
.gauge {width:150px; height:150px; border-radius:50%; margin:6px auto 10px; display:flex;
 align-items:center; justify-content:center;}
.gauge div {width:112px; height:112px; border-radius:50%; background:#fff; display:flex;
 flex-direction:column; align-items:center; justify-content:center;}
.gauge b {font-size:2rem; line-height:1;} .gauge span {font-size:.75rem; color:#777;}
.verdict {text-align:center; font-weight:700; font-size:1.05rem; margin-bottom:12px;}
.quote {background:#f6f4ef; border-radius:12px; padding:10px 12px; font-size:.95rem; margin-bottom:12px;}
mark {background:#ffd9d2; color:#a52a18; padding:0 3px; border-radius:4px; font-weight:600;}
.lnk {background:#e7ecff; color:#2748b8; padding:0 3px; border-radius:4px; font-weight:600;}
.sec {font-weight:700; color:#235a52; margin:12px 0 6px; font-size:.95rem;}
.wrow {display:flex; align-items:center; gap:8px; margin:4px 0; font-size:.9rem;}
.wrow .w {width:96px; font-weight:600;} .wrow .b {flex:1; height:8px; background:#eee; border-radius:6px; overflow:hidden;}
.wrow .b i {display:block; height:100%; background:#d1432f; border-radius:6px;}
.flag {font-size:.88rem; color:#a52a18; margin:2px 0 2px 4px;}
.okline {font-size:.9rem; color:#1f7a45;}
.foot {font-size:.8rem; color:#6b6b6b; margin-top:14px; text-align:center;}
</style>
"""
    ),
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# State and sidebar
# --------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = [dict(sender=s, text=t, time=tm) for s, t, tm in INBOX[:3]]
    st.session_state.cursor = 3

with st.sidebar:
    st.markdown("### 🛡️ SpamShield")
    detection_on = st.toggle("Detection on", value=True)
    sensitivity = st.slider("Sensitivity", 1, 10, 5, help="Higher flags more messages as spam.")
    st.caption("Messages scoring above the cut-off are marked as spam. A band just below it is marked 'Not sure'.")
    st.divider()
    st.markdown("**How it works**")
    st.caption("Each message is scored by the model, the words that pushed the score up are highlighted, and any link is checked for warning signs.")
    st.caption("Prototype only. Trained on phishing emails, so WhatsApp accuracy has not been measured. Never rely on it as the only check.")

threshold = 0.90 - 0.05 * sensitivity  # slider 5 -> 0.65

# --------------------------------------------------------------------------
# Hero
# --------------------------------------------------------------------------
dot_cls = "dot" if detection_on else "dot off"
state_txt = "Detection on" if detection_on else "Detection off"
st.markdown(
    flat(
        f"""
<div class="hero"><div>
<h1>🛡️ SpamShield</h1>
<p>Paste or receive a message and see instantly whether it is safe, and why.</p>
</div><div class="pill"><span class="{dot_cls}"></span>{state_txt}</div></div>
"""
    ),
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# Actions
# --------------------------------------------------------------------------
c1, c2, _ = st.columns([1.2, 1, 3])
if c1.button("📩 Receive next message", use_container_width=True):
    s, t, _tm = INBOX[st.session_state.cursor % len(INBOX)]
    st.session_state.cursor += 1
    st.session_state.messages.append(dict(sender=s, text=t, time=datetime.now().strftime("%I:%M %p").lstrip("0")))
if c2.button("🔄 Reset chat", use_container_width=True):
    st.session_state.messages = [dict(sender=s, text=t, time=tm) for s, t, tm in INBOX[:3]]
    st.session_state.cursor = 3

pasted = st.chat_input("Paste a message to check it")
if pasted:
    st.session_state.messages.append(
        dict(sender="Pasted message", text=pasted, time=datetime.now().strftime("%I:%M %p").lstrip("0"))
    )

# --------------------------------------------------------------------------
# Score everything
# --------------------------------------------------------------------------
msgs = st.session_state.messages
for m in msgs:
    m["prob"] = predict_spam_probability(m["text"])
    m["verdict"] = verdict(m["prob"], threshold) if detection_on else "off"

counts = {k: sum(1 for m in msgs if m["verdict"] == k) for k in ("safe", "spam", "unsure")}
st.markdown(
    flat(
        f"""
<div class="cards">
<div class="card scan"><div class="lbl">📨 SCANNED</div><div class="num">{len(msgs) if detection_on else 0}</div></div>
<div class="card safe"><div class="lbl">✅ SAFE</div><div class="num">{counts['safe']}</div></div>
<div class="card spam"><div class="lbl">🚫 SPAM</div><div class="num">{counts['spam']}</div></div>
<div class="card unsure"><div class="lbl">❓ NOT SURE</div><div class="num">{counts['unsure']}</div></div>
</div>
"""
    ),
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# Chat + analysis
# --------------------------------------------------------------------------
left, right = st.columns([3, 2], gap="large")

with left:
    bubbles = []
    for m in reversed(msgs):  # column-reverse puts the newest at the bottom
        v = m["verdict"]
        if v == "off":
            meta = f'<span class="tag" style="color:#777">Detection off</span><span class="time">{m["time"]}</span>'
            cls, bar = "msg", ""
        else:
            label = {"safe": "✓ Looks safe", "spam": "⚠ Spam warning", "unsure": "? Not sure"}[v]
            meta = f'<span class="tag {v}">{label} · {pct(m["prob"])}% spam score</span><span class="time">{m["time"]}</span>'
            cls = f"msg {v}" if v != "safe" else "msg"
            bar = f'<div class="bar"><i class="{v}" style="width:{pct(m["prob"])}%"></i></div>'
        bubbles.append(
            flat(
                f"""
<div class="{cls}"><div class="who">{html.escape(m['sender'])}</div>
<div class="txt">{html.escape(m['text'])}</div>
<div class="meta">{meta}</div>{bar}</div>
"""
            )
        )
    st.markdown(
        '<div class="chat-head"><span>💬 Campus &amp; friends</span>'
        f'<span>{state_txt}</span></div><div class="chat-wrap">{"".join(bubbles)}</div>',
        unsafe_allow_html=True,
    )

with right:
    st.markdown("#### 🔎 Message analysis")
    options = list(range(len(msgs)))
    pick = st.selectbox(
        "Choose a message to inspect",
        options,
        index=len(msgs) - 1,
        format_func=lambda i: f"{msgs[i]['sender']} · {msgs[i]['text'][:34]}…",
        label_visibility="collapsed",
    )
    m = msgs[pick]
    v = m["verdict"]
    if v == "off":
        st.info("Turn detection on in the sidebar to analyse messages.")
    else:
        color = {"safe": "#2e9d5b", "spam": "#d1432f", "unsure": "#e0a21a"}[v]
        title = {"safe": "Looks safe", "spam": "Likely spam or phishing", "unsure": "Not sure, be careful"}[v]
        p = pct(m["prob"])
        words = explain_words(m["text"])
        links = analyse_links(m["text"])

        word_rows = "".join(
            f'<div class="wrow"><span class="w">{html.escape(w)}</span><span class="b"><i style="width:{min(int(wt*320),100)}%"></i></span></div>'
            for w, wt in words[:5]
        ) or '<div class="okline">No suspicious words found.</div>'

        if links:
            link_rows = ""
            for link, reasons in links:
                link_rows += f'<div><span class="lnk">{html.escape(link)}</span></div>'
                link_rows += "".join(f'<div class="flag">⚠ {html.escape(r)}</div>' for r in reasons) or '<div class="okline">No warning signs found.</div>'
        else:
            link_rows = '<div class="okline">No links in this message.</div>'

        st.markdown(
            flat(
                f"""
<div class="panel">
<div class="gauge" style="background:conic-gradient({color} {p*3.6}deg,#eee 0deg)"><div><b style="color:{color}">{p}%</b><span>spam score</span></div></div>
<div class="verdict" style="color:{color}">{title}</div>
<div class="quote">{highlight(m['text'])}</div>
<div class="sec">Why it was flagged</div>{word_rows}
<div class="sec">Link check</div>{link_rows}
<div class="foot">Tip: never tap links from unknown senders. Banks never ask you to verify through a message link.</div>
</div>
"""
            ),
            unsafe_allow_html=True,
        )
