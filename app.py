"""ChatSafe: a WhatsApp-style demo of the fine-tuned RoBERTa phishing classifier."""
from datetime import datetime, timedelta, timezone
from html import escape
from pathlib import Path
import os
import shutil
import tempfile
import zipfile
from pathlib import PurePosixPath
from urllib.request import Request, urlopen

import numpy as np
import streamlit as st


DEFAULT_MODEL_DIR = Path(__file__).parent / "models" / "roberta-phishing"
MODEL_ARCHIVE_URL = (
    "https://github.com/krishitha11/Phishing/releases/download/v0.1.0/"
    "roberta-phishing-model.zip"
)
REQUIRED_MODEL_FILES = {"config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"}


def download_checkpoint(target: Path) -> None:
    """Download and safely unpack the published checkpoint on first use."""
    if target.exists():
        raise FileNotFoundError(
            f"Checkpoint folder exists but is incomplete: {target}. "
            "Choose a complete checkpoint folder or remove the incomplete folder first."
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="whatsapp-spam-model-") as temp_dir:
        temp_path = Path(temp_dir)
        archive_path = temp_path / "model.zip"
        staging_path = temp_path / "checkpoint"
        request = Request(MODEL_ARCHIVE_URL, headers={"User-Agent": "WhatsApp-Spam-Demo"})
        with urlopen(request, timeout=90) as response, archive_path.open("wb") as out:
            shutil.copyfileobj(response, out)

        staging_path.mkdir()
        with zipfile.ZipFile(archive_path) as archive:
            for item in archive.infolist():
                relative = PurePosixPath(item.filename)
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(f"Unsafe model archive path: {item.filename}")
                destination = staging_path.joinpath(*relative.parts)
                if item.is_dir():
                    destination.mkdir(parents=True, exist_ok=True)
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(item) as source, destination.open("wb") as out:
                    shutil.copyfileobj(source, out)

        missing = REQUIRED_MODEL_FILES - {p.name for p in staging_path.iterdir() if p.is_file()}
        if missing:
            raise ValueError(f"Model archive is missing required files: {', '.join(sorted(missing))}")
        shutil.copytree(staging_path, target)


@st.cache_resource(show_spinner="Loading the model… the first run downloads about 450 MB.")
def load_model(model_dir: str):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    path = Path(model_dir).expanduser()
    if not path.is_dir():
        if path.resolve() == DEFAULT_MODEL_DIR.resolve():
            download_checkpoint(path)
        else:
            raise FileNotFoundError(f"Model folder not found: {path}")
    missing = REQUIRED_MODEL_FILES - {p.name for p in path.iterdir() if p.is_file()}
    if missing:
        raise FileNotFoundError(f"Checkpoint is missing files: {', '.join(sorted(missing))}")
    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(path), local_files_only=True)
    model.eval()
    return tokenizer, model, torch


def probability_fn(texts, tokenizer, model, torch, max_length: int):
    """Return [legitimate, phishing] probabilities for LIME."""
    results = []
    device = next(model.parameters()).device
    for start in range(0, len(texts), 16):
        batch = [str(text) for text in texts[start : start + 16]]
        encoded = tokenizer(batch, truncation=True, max_length=max_length,
                            padding=True, return_tensors="pt").to(device)
        with torch.inference_mode():
            probs = torch.softmax(model(**encoded).logits, dim=-1).cpu().numpy()
        if probs.shape[1] != 2:
            raise ValueError(f"Expected a binary classifier; checkpoint has {probs.shape[1]} output labels.")
        results.extend(probs)
    return np.asarray(results)


MAX_LENGTH = 256
IST = timezone(timedelta(hours=5, minutes=30))
# Scores between these two limits are shown as "Not sure" instead of safe or spam.
SAFE_BELOW = 0.35
SPAM_FROM = 0.65

# (sender, text, time) shown when the app opens.
STARTING_MESSAGES = [
    ("Maya", "Hey! Are we still meeting at the library after class?", "9:14 AM"),
    ("Campus Updates", "Reminder: the robotics club meets in Lab 204 at 4 PM today.", "9:18 AM"),
    ("Unknown number", "URGENT: Your bank account will be blocked today. Verify now at "
     "http://secure-bank-login.example.net", "9:22 AM"),
    ("Arjun", "Can you send me the notes from yesterday's DBMS lecture?", "9:31 AM"),
    ("Unknown number", "Congratulations! You have won Rs 25,00,000 in the lucky draw. "
     "Send your bank details to claim your prize now.", "9:40 AM"),
]
# Arrive one at a time when "Receive next message" is pressed.
LATER_MESSAGES = [
    ("Priya", "Please submit the assignment on the college portal by Friday."),
    ("Unknown number", "Your parcel is on hold. Pay the delivery fee at http://parcel-pay.example.com"),
    ("Maya", "Happy birthday!! Have a great year"),
    ("Unknown number", "Earn Rs 5000 daily from home. No experience needed. Message us now!"),
]

CSS = """
<style>
.chat {background:#efeae2; border-radius:14px; overflow:hidden; border:1px solid #d9d3c8;}
.bar {background:#075e54; color:#fff; padding:12px 16px; font-weight:600;
      display:flex; justify-content:space-between; gap:8px;}
.msgs {padding:14px; display:flex; flex-direction:column; gap:10px;}
.msg {align-self:flex-start; max-width:85%; background:#fff; color:#111b21;
      border-radius:0 10px 10px 10px; padding:8px 12px; border-left:5px solid;
      box-shadow:0 1px 1px rgba(0,0,0,.12); overflow-wrap:anywhere;}
.msg.safe {border-color:#1f9d55;}
.msg.spam {border-color:#d93025; background:#fdecea;}
.msg.unsure {border-color:#c98a00; background:#fff8e5;}
.msg.off {border-color:#b0b7bb;}
.off .tag {color:#667781;}
.who {font-size:.8rem; font-weight:700; color:#075e54;}
.text {white-space:pre-wrap;}
.meta {display:flex; justify-content:space-between; align-items:center; gap:16px;
       margin-top:6px; font-size:.75rem; color:#667781;}
.tag {font-weight:700;}
.safe .tag {color:#146c3a;}
.spam .tag {color:#b3261e;}
.unsure .tag {color:#8a5d00;}
</style>
"""


def verdict(score: float) -> tuple[str, str]:
    """Map a phishing probability to a CSS class and a label."""
    if score >= SPAM_FROM:
        return "spam", "⚠ Spam warning"
    if score < SAFE_BELOW:
        return "safe", "✓ Looks safe"
    return "unsure", "? Not sure, check carefully"


def bubble(message: dict, checking: bool = True) -> str:
    if message["score"] is None or not checking:
        kind, label, shown = "off", "Not checked", "Not checked (detection is off)"
    else:
        kind, label = verdict(message["score"])
        shown = f'{label} · {message["score"]:.0%} spam score'
    # Escape user text so it is displayed, never run as HTML. Links stay unclickable.
    return (
        f'<div class="msg {kind}"><div class="who">{escape(message["sender"])}</div>'
        f'<div class="text">{escape(message["text"])}</div>'
        f'<div class="meta"><span class="tag">{shown}</span>'
        f'<span>{escape(message["time"])}</span></div></div>'
    )


st.set_page_config(page_title="ChatSafe · Fake WhatsApp Message Detection", page_icon="💬")
st.title("ChatSafe")
st.caption("Fake WhatsApp Message Detection · College project")

model_dir = os.environ.get("PHISHING_MODEL_DIR", str(DEFAULT_MODEL_DIR))
try:
    tokenizer, model, torch = load_model(model_dir)
except (ImportError, OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
    st.error(f"Detection is off because the model could not be loaded: {exc}")
    st.info("Check your internet connection and reload the page.")
    st.stop()


def score_texts(texts):
    return probability_fn(texts, tokenizer, model, torch, MAX_LENGTH)


def add_message(sender: str, text: str, time: str = "") -> None:
    st.session_state.messages.append({
        "sender": sender,
        "text": text,
        "time": time or datetime.now(IST).strftime("%I:%M %p").lstrip("0"),
        # Messages that arrive while detection is off are kept unchecked.
        "score": float(score_texts([text])[0][1]) if st.session_state.get("detection", True) else None,
    })


# Common scam tricks, in plain English: (pattern in the message, explanation).
SCAM_SIGNS = [
    (r"\b(urgent|immediately|right now|asap|last chance|final notice|expires?|within \d+ (hours?|minutes?))\b|\btoday\b",
     "It pushes you to hurry. Scammers create pressure so you act before you think."),
    (r"\b(blocked|suspended|locked|deactivated|terminated|closed)\b",
     "It threatens to take something away, like blocking your account. A real bank "
     "would not warn you like this in a chat message."),
    (r"\b(verify|confirm|update|login|log in|click|claim)\b",
     "It tells you to verify, update or claim something. That is how scammers get you onto a fake page."),
    (r"https?://|www\.|\b\w+\.(com|net|org|in|xyz|info)\b|bit\.ly",
     "It contains a link. Scam links look real but lead to fake websites, so do not open links from unknown senders."),
    (r"\b(won|winner|prize|lottery|lucky draw|congratulations|reward|free gift|gift card|earn)\b|rs\.? ?\d|₹ ?\d",
     "It promises money or a prize you never asked for. If you did not enter anything, you did not win."),
    (r"\b(otp|password|pin|cvv|card number|bank details|account number|aadhaar|kyc)\b",
     "It asks for private or bank details. Real banks never ask for these in a chat."),
    (r"\b(parcel|courier|delivery fee|customs)\b",
     "It pretends to be a delivery company and asks for a small fee. This is a common trick."),
]
STOP_WORDS = {"the", "a", "an", "is", "are", "to", "of", "and", "or", "in", "on", "at", "your", "you",
              "now", "for", "it", "be", "will", "can", "by", "this", "that", "com", "net", "http", "https"}


def scam_signs(sender: str, text: str) -> list[str]:
    import re

    signs = [explanation for pattern, explanation in SCAM_SIGNS if re.search(pattern, text, re.I)]
    if sender.lower().startswith("unknown"):
        signs.insert(0, "It comes from a number that is not saved in your contacts.")
    return signs


def suspicious_words(text: str) -> list[str]:
    """Words the model leaned on most when calling the message spam (via LIME)."""
    from lime.lime_text import LimeTextExplainer

    explainer = LimeTextExplainer(class_names=["Legitimate", "Phishing"], random_state=42)
    explanation = explainer.explain_instance(text, score_texts, labels=(1,), num_features=12, num_samples=300)
    ranked = [(w, x) for w, x in explanation.as_list(label=1) if x > 0 and w.lower() not in STOP_WORDS]
    return [w for w, _ in ranked[:5]]


detection_on = st.toggle("Detection", value=True, key="detection",
                         help="Turn off to show messages without checking them.")
if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.next_sample = 0
    for sample in STARTING_MESSAGES:
        add_message(*sample)

if detection_on:
    # Check any messages that arrived while detection was off.
    for waiting in st.session_state.messages:
        if waiting["score"] is None:
            waiting["score"] = float(score_texts([waiting["text"]])[0][1])

typed = st.chat_input("Paste a message to check it")
if typed and typed.strip():
    add_message("Test sender", typed.strip())

left, right = st.columns(2)
remaining = st.session_state.next_sample < len(LATER_MESSAGES)
if left.button("Receive next message", disabled=not remaining, use_container_width=True):
    add_message(*LATER_MESSAGES[st.session_state.next_sample])
    st.session_state.next_sample += 1
    st.rerun()
if right.button("Reset chat", use_container_width=True):
    del st.session_state["messages"]
    st.rerun()

messages = st.session_state.messages
kinds = [verdict(m["score"])[0] if detection_on and m["score"] is not None else "off" for m in messages]
columns = [("Safe", "safe"), ("Spam", "spam"), ("Not sure", "unsure")]
if "off" in kinds:
    columns.append(("Not checked", "off"))
for column, (name, kind) in zip(st.columns(len(columns)), columns):
    column.metric(name, kinds.count(kind))

st.html(
    CSS + '<div class="chat"><div class="bar"><span>Campus &amp; friends</span>'
    '<span>● Detection ' + ("on" if detection_on else "off") + '</span></div><div class="msgs">'
    + "".join(bubble(m, detection_on) for m in messages) + "</div></div>"
)

with st.expander("Why was a message marked this way?"):
    choice = st.selectbox(
        "Message", range(len(messages)), index=len(messages) - 1,
        format_func=lambda i: f'{messages[i]["sender"]}: {messages[i]["text"][:60]}',
    )
    if st.button("Explain this message"):
        picked = messages[choice]
        kind = verdict(picked["score"])[0] if detection_on and picked["score"] is not None else "off"
        if kind == "off":
            st.info("This message has not been checked. Turn Detection on to check it.")
        elif kind == "safe":
            st.success(
                "This looks like a normal message. It has no scary deadline, no threat, "
                "no link to click, and no request for money or private details."
            )
        else:
            (st.error if kind == "spam" else st.warning)(
                "This message looks like a scam." if kind == "spam"
                else "Not sure about this one. Check it carefully before replying."
            )
            signs = scam_signs(picked["sender"], picked["text"])
            if signs:
                st.markdown("**What looks suspicious:**")
                for sign in signs:
                    st.markdown(f"- {sign}")
            else:
                st.markdown(
                    "No single obvious trick stands out, but the overall wording is "
                    "similar to scam messages the model learned from."
                )
            with st.spinner("Finding the words the model reacted to…"):
                words = suspicious_words(picked["text"])
            if words:
                st.markdown("**Words that made the model suspicious:** " + ", ".join(f"`{w}`" for w in words))
            st.caption("When unsure, do not click links or share details. Contact the person or company directly using a number you already trust.")

st.caption(
    "Demo with sample messages; it is not connected to WhatsApp. The model was trained on "
    "email data and its accuracy on WhatsApp messages has not been measured. Short messages "
    "are especially unreliable. Links are read as text, never opened or checked."
)
