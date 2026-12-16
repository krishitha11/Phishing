"""ChatSafe — WhatsApp-inspired message safety checker.

Run with: streamlit run chatsafe_app.py
Uses the existing RoBERTa checkpoint and LIME explanation code from app.py.
"""
from pathlib import Path
import os
import streamlit as st

st.set_page_config(page_title="ChatSafe", page_icon="💬", layout="wide")

MODEL_DIR = Path(__file__).parent / "models" / "roberta-phishing"
MODEL_ARCHIVE_URL = (
    "https://github.com/krishitha11/Phishing/releases/download/v0.1.0/"
    "roberta-phishing-model.zip"
)
REQUIRED = {"config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"}

def download_checkpoint(target):
    import shutil, tempfile, zipfile
    from pathlib import PurePosixPath
    from urllib.request import Request, urlopen
    if target.exists():
        import shutil
        shutil.rmtree(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="chatsafe-model-") as tmp:
        archive_path = Path(tmp) / "model.zip"
        staging = Path(tmp) / "checkpoint"
        request = Request(MODEL_ARCHIVE_URL, headers={"User-Agent": "ChatSafe"})
        with urlopen(request, timeout=90) as response, archive_path.open("wb") as out:
            shutil.copyfileobj(response, out)
        staging.mkdir()
        with zipfile.ZipFile(archive_path) as archive:
            for item in archive.infolist():
                rel = PurePosixPath(item.filename)
                if rel.is_absolute() or ".." in rel.parts:
                    raise ValueError("Unsafe path found in model archive.")
                dest = staging.joinpath(*rel.parts)
                if item.is_dir():
                    dest.mkdir(parents=True, exist_ok=True)
                else:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(item) as src, dest.open("wb") as out:
                        shutil.copyfileobj(src, out)
        # Some model exports place the checkpoint inside a single nested directory.
        checkpoint_root = staging
        if not REQUIRED.issubset({p.name for p in checkpoint_root.iterdir() if p.is_file()}):
            candidates = [p for p in staging.rglob("config.json")
                          if REQUIRED.issubset({x.name for x in p.parent.iterdir() if x.is_file()})]
            if candidates:
                checkpoint_root = candidates[0].parent
        missing = REQUIRED - {p.name for p in checkpoint_root.iterdir() if p.is_file()}
        if missing:
            raise ValueError("Downloaded model archive is missing: " + ", ".join(sorted(missing)))
        shutil.copytree(checkpoint_root, target)

@st.cache_resource(show_spinner="Loading ChatSafe AI…")
def load_model(model_dir):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    path = Path(model_dir).expanduser()
    if not path.is_dir():
        if path.resolve() == MODEL_DIR.resolve():
            download_checkpoint(path)
        else:
            raise FileNotFoundError("Model folder not found: " + str(path))
    missing = REQUIRED - {p.name for p in path.iterdir() if p.is_file()}
    if missing:
        raise FileNotFoundError("Checkpoint is missing: " + ", ".join(sorted(missing)))
    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(path), local_files_only=True)
    model.eval()
    return tokenizer, model, torch

def probabilities(texts, tokenizer, model, torch):
    import numpy as np
    output = []
    device = next(model.parameters()).device
    for start in range(0, len(texts), 16):
        batch = [str(x) for x in texts[start:start + 16]]
        encoded = tokenizer(batch, truncation=True, max_length=256, padding=True,
                            return_tensors="pt").to(device)
        with torch.inference_mode():
            probs = torch.softmax(model(**encoded).logits, dim=-1).cpu().numpy()
        if probs.shape[1] != 2:
            raise ValueError("ChatSafe expects a binary classification model.")
        output.extend(probs)
    return np.asarray(output)

def scan_message(text, tokenizer, model, torch):
    scores = probabilities([text], tokenizer, model, torch)[0]
    spam_score = float(scores[1])
    verdict = "spam" if spam_score >= 0.5 else "safe"
    explanation = []
    try:
        from lime.lime_text import LimeTextExplainer
        explainer = LimeTextExplainer(class_names=["Safe", "Spam"])
        exp = explainer.explain_instance(
            text,
            lambda samples: probabilities(samples, tokenizer, model, torch),
            labels=(1 if verdict == "spam" else 0,),
            num_features=10,
            num_samples=250,
        )
        explanation = exp.as_list(label=1 if verdict == "spam" else 0)
    except Exception:
        explanation = []
    return {"score": spam_score, "verdict": verdict, "explanation": explanation}

# WhatsApp-like sample conversation for the demonstration.
SAMPLES = [
    {"sender": "Maya", "text": "Hey! Are we still meeting at the library after class?", "time": "9:14 AM"},
    {"sender": "Campus Updates", "text": "Reminder: the robotics club meets in Lab 204 at 4 PM today.", "time": "9:18 AM"},
    {"sender": "Unknown number", "text": "URGENT: Your bank account will be blocked. Verify now at http://secure-bank-login.example.net", "time": "9:22 AM"},
    {"sender": "Riya", "text": "Lunch at 1? I'll save you a seat near the window.", "time": "9:31 AM"},
    {"sender": "Unknown number", "text": "Congratulations! You won a lottery prize. Claim now: bit.ly/claim-prize-now", "time": "9:40 AM"},
]

# WhatsApp-inspired styling: keep the interface focused on the conversation.
st.markdown("""
<style>
.stApp {background:#f4f1e9;}
.block-container {max-width:1180px;padding-top:1.2rem;padding-bottom:2rem;}
header[data-testid="stHeader"] {background:transparent;}
.topbar {background:linear-gradient(120deg,#075e54,#128c7e);color:white;border-radius:20px;padding:23px 28px;
 display:flex;justify-content:space-between;align-items:center;box-shadow:0 10px 28px #075e542b;margin-bottom:16px;}
.brand {font-size:2rem;font-weight:850;letter-spacing:-.8px;}
.tagline {font-size:.92rem;color:#d5eee8;margin-top:5px;}
.online {background:#ffffff20;border:1px solid #ffffff55;border-radius:30px;padding:9px 15px;font-size:.84rem;font-weight:700;}
.toolbar {background:#fff;border:1px solid #e6e9e4;border-radius:16px;padding:12px 15px;margin:12px 0 16px;box-shadow:0 4px 16px #183c320c;}
div[data-testid="stHorizontalBlock"] {align-items:center;}
div[data-testid="stMetric"] {background:#fff;border:1px solid #e7e4dc;border-radius:16px;padding:12px 15px;}
div[data-testid="stSelectbox"] label {font-weight:700;color:#52635c;}
div.stButton>button:focus {border-color:#128c7e;box-shadow:0 0 0 2px #128c7e22;}
.chatbody {position:relative;}
.chatbody:before {content:"";display:block;text-align:center;color:#728078;font-size:.75rem;margin:0 auto 14px;}
.bubble {transition:transform .15s ease,box-shadow .15s ease;}
.bubble:hover {transform:translateY(-1px);box-shadow:0 6px 16px #00000012;}
.sender {display:flex;align-items:center;gap:7px;}
.result {border-top:4px solid #128c7e;}

.chatbody {background-color:#e9e3d8;background-image:radial-gradient(#d8d0c3 0.7px,transparent .7px);
 background-size:14px 14px;padding:20px;border-radius:0 0 17px 17px;min-height:500px;}
.bubble {background:#fff;border-radius:5px 16px 16px 16px;padding:13px 15px;margin:0 0 15px;
 max-width:92%;box-shadow:0 3px 9px #00000012;border-left:4px solid #25a56a;}
.bubble.spam {background:#fff0ed;border-left-color:#d94b42;box-shadow:0 3px 12px #d94b4217;}
.result {background:white;border:1px solid #e7e4dc;border-radius:18px;padding:20px;margin-top:14px;box-shadow:0 5px 18px #183c320b;}
.stat {background:white;border:1px solid #e7e4dc;border-radius:16px;padding:16px 19px;box-shadow:0 4px 15px #183c320c;}
div.stButton>button {border-radius:12px;border:1px solid #d5e1dc;min-height:44px;font-weight:650;}
div.stButton>button[kind="primary"] {background:#128c7e;border-color:#128c7e;color:white;}
div.stButton>button[kind="primary"]:hover {background:#075e54;border-color:#075e54;}
div[data-testid="stChatInput"] {background:white;border-radius:14px;box-shadow:0 3px 12px #183c3210;}
.stats {display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:18px 0;}
.stat {background:white;border:1px solid #e7e4dc;border-radius:13px;padding:13px 17px;box-shadow:0 3px 12px #183c3210;}
.stat small {color:#718078;font-weight:700;letter-spacing:.5px;}
.stat strong {display:block;font-size:1.8rem;margin-top:2px;color:#253b35;}
.chathead {background:#075e54;color:white;padding:13px 17px;font-weight:700;border-radius:14px 14px 0 0;}
.chatbody {background-color:#e9e3d8;background-image:radial-gradient(#d8d0c3 0.7px,transparent .7px);
 background-size:14px 14px;padding:18px;border-radius:0 0 14px 14px;min-height:390px;}
.bubble {background:#fff;border-radius:4px 14px 14px 14px;padding:10px 13px;margin:0 0 13px;
 max-width:88%;box-shadow:0 2px 4px #00000012;border-left:4px solid #25a56a;}
.bubble.spam {background:#fff4f1;border-left-color:#d94b42;}
.sender {font-size:.82rem;font-weight:800;color:#087568;margin-bottom:4px;}
.message {font-size:.98rem;line-height:1.45;color:#26332f;overflow-wrap:anywhere;}
.meta {display:flex;justify-content:space-between;gap:12px;align-items:center;margin-top:8px;font-size:.78rem;color:#718078;}
.safe {color:#16834b;font-weight:800;}
.danger {color:#c43d35;font-weight:800;}
.result {background:white;border:1px solid #e7e4dc;border-radius:15px;padding:18px;margin-top:14px;}
.result h3 {margin:0 0 8px;color:#075e54;}
.helper {color:#718078;font-size:.82rem;}
div.stButton>button {border-radius:10px;border:1px solid #d5e1dc;}
div.stButton>button[kind="primary"] {background:#128c7e;border-color:#128c7e;}
div.stButton>button[kind="primary"]:hover {background:#075e54;border-color:#075e54;}
div[data-testid="stChatInput"] {background:white;border-radius:14px;}
</style>
""", unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = [dict(x) for x in SAMPLES[:3]]
if "scanned" not in st.session_state:
    st.session_state.scanned = {}
if "detection_enabled" not in st.session_state:
    st.session_state.detection_enabled = True

st.markdown("""
<div class="topbar">
 <div><div class="brand">💬 ChatSafe</div><div class="tagline">A safer way to read your messages</div></div>
 <div class="online">● WhatsApp-style protection</div>
</div>
""", unsafe_allow_html=True)

# Main controls: detection can be switched on/off independently of scanning.
toggle_col, scan_col, receive_col, clear_col = st.columns([1.05, 1.25, 1.15, 1])
with toggle_col:
    detection_enabled = st.toggle("Detection", key="detection_enabled")
with scan_col:
    scan_all = st.button("🛡️ Scan messages", type="primary", use_container_width=True,
                         disabled=not st.session_state.detection_enabled)
with receive_col:
    add_sample = st.button("＋ Receive message", use_container_width=True)
with clear_col:
    clear_chat = st.button("↻ Reset", use_container_width=True)
 
if clear_chat:
    st.session_state.messages = []
    st.session_state.scanned = {}
    st.rerun()

if add_sample:
    next_index = len(st.session_state.messages) % len(SAMPLES)
    new_message = dict(SAMPLES[next_index])
    new_message["time"] = "Just now"
    st.session_state.messages.append(new_message)
    st.rerun()

incoming = st.chat_input("Message ChatSafe… paste or type a message here")
if incoming:
    st.session_state.messages.append({"sender":"You added", "text":incoming, "time":"Just now"})
    st.rerun()

if not st.session_state.detection_enabled:
    st.session_state.scanned = {}

if scan_all and st.session_state.messages and st.session_state.detection_enabled:
    try:
        tokenizer, model, torch = load_model(os.environ.get("PHISHING_MODEL_DIR", str(MODEL_DIR)))
        progress = st.progress(0, text="Checking messages…")
        for i, item in enumerate(st.session_state.messages):
            st.session_state.scanned[str(i)] = scan_message(item["text"], tokenizer, model, torch)
            progress.progress((i + 1) / len(st.session_state.messages), text="Checking messages…")
        progress.empty()
        st.success("Chat scan complete.")
    except Exception as exc:
        st.error("ChatSafe could not load or run the model: " + str(exc))
        st.info("The scan button is working, but the model could not start. The error above tells us what to fix.")

results = [st.session_state.scanned.get(str(i)) for i in range(len(st.session_state.messages))]
safe_count = sum(1 for r in results if r and r["verdict"] == "safe")
spam_count = sum(1 for r in results if r and r["verdict"] == "spam")
scanned_count = sum(1 for r in results if r)

st.markdown(
    '<div class="stats">'
    '<div class="stat"><small>MESSAGES SCANNED</small><strong>' + str(scanned_count) + '</strong></div>'
    '<div class="stat"><small>LOOKS SAFE</small><strong style="color:#16834b">' + str(safe_count) + '</strong></div>'
    '<div class="stat"><small>SPAM WARNINGS</small><strong style="color:#c43d35">' + str(spam_count) + '</strong></div>'
    '</div>', unsafe_allow_html=True
)

left, right = st.columns([1.65, 1], gap="large")
with left:
    st.markdown('<div class="chathead">👥 Campus & friends <span style="float:right;font-weight:400;font-size:.8rem">Chat preview</span></div>', unsafe_allow_html=True)
    bubbles = []
    for i, item in enumerate(st.session_state.messages):
        result = st.session_state.scanned.get(str(i))
        cls = "bubble spam" if result and result["verdict"] == "spam" else "bubble"
        if result:
            badge = ('<span class="danger">⚠ SPAM WARNING</span>' if result["verdict"] == "spam"
                     else '<span class="safe">✓ LOOKS SAFE</span>')
            badge += " · " + str(round(result["score"] * 100)) + "% spam score"
        else:
            badge = '<span class="helper">Not scanned yet</span>'
        bubbles.append(
            '<div class="' + cls + '"><div class="sender">' + __import__("html").escape(item["sender"]) +
            '</div><div class="message">' + __import__("html").escape(item["text"]) +
            '</div><div class="meta">' + badge + '<span>' + __import__("html").escape(item["time"]) +
            '</span></div></div>'
        )
    st.markdown('<div class="chatbody">' + ("".join(bubbles) if bubbles else '<div class="helper">Your chat is empty. Add a message to begin.</div>') + '</div>', unsafe_allow_html=True)

with right:
    st.markdown("### 🔎 Message safety")
    if st.session_state.messages:
        selected = st.selectbox(
            "Choose a message",
            range(len(st.session_state.messages)),
            format_func=lambda i: st.session_state.messages[i]["sender"] + " · " + st.session_state.messages[i]["text"][:27],
        )
        item = st.session_state.messages[selected]
        result = st.session_state.scanned.get(str(selected))
        if st.button("🛡️ Scan this message", type="primary", use_container_width=True,
                     disabled=not st.session_state.detection_enabled):
            try:
                tokenizer, model, torch = load_model(os.environ.get("PHISHING_MODEL_DIR", str(MODEL_DIR)))
                with st.spinner("ChatSafe is checking this message…"):
                    st.session_state.scanned[str(selected)] = scan_message(item["text"], tokenizer, model, torch)
                st.rerun()
            except Exception as exc:
                st.error("Scan could not run: " + str(exc))
                st.info("Check that torch, transformers and lime are installed, and that the model checkpoint can be downloaded.")
        result = st.session_state.scanned.get(str(selected))
        st.markdown('<div class="result">', unsafe_allow_html=True)
        if result:
            is_spam = result["verdict"] == "spam"
            colour = "#c43d35" if is_spam else "#16834b"
            title = "Potential spam detected" if is_spam else "This message looks safe"
            st.markdown('<h3 style="color:' + colour + '">' + title + '</h3>', unsafe_allow_html=True)
            st.metric("Model spam score", str(round(result["score"] * 100)) + "%")
            st.progress(min(max(result["score"], 0.0), 1.0))
            st.caption("LIME explanation — words influencing this prediction")
            if result["explanation"]:
                for word, weight in result["explanation"]:
                    st.write(("🔴 " if weight > 0 else "🟢 ") + str(word) + "  (" + ("+" if weight > 0 else "") + str(round(weight, 3)) + ")")
            else:
                st.caption("No explanation was returned for this message.")
        else:
            st.info("Select **Scan chat** to analyse this message with the RoBERTa model.")
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.info("Add a message to see its safety details here.")

st.markdown(
    '<p class="helper" style="text-align:center;margin-top:20px">'
    'Research prototype · The current RoBERTa checkpoint was trained on phishing-email data; '
    'WhatsApp-specific accuracy has not yet been measured. A safe result is not a guarantee. '
    'Links are analysed as message text and are not opened or reputation-checked.</p>',
    unsafe_allow_html=True
)
