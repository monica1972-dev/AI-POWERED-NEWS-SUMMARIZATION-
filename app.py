# app.py
import streamlit as st
import requests
from newspaper import Article
from bs4 import BeautifulSoup
from urllib.parse import urlparse
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from playwright.sync_api import sync_playwright
import trafilatura
import torch
import re
import sqlite3
from typing import Optional
from readability import Document
from gtts import gTTS
import os
import time
from pathlib import Path

# ---------------------------
# Page config & styles
# ---------------------------
st.set_page_config(page_title=" AI News Summarizer", layout="centered")

page_bg_img = """
<style>
[data-testid="stAppViewContainer"] {
    background-image: url("https://images.unsplash.com/photo-1504711434969-e33886168f5c?auto=format&fit=crop&w=1600&q=80");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
    background-repeat: no-repeat;
    position: relative;
}

/* translucent overlay so blocks appear readable */
[data-testid="stAppViewContainer"]::before {
    content: "";
    position: absolute;
    inset: 0;
    background: rgba(255,255,255,0.55);
    backdrop-filter: blur(6px);
    -webkit-backdrop-filter: blur(6px);
    z-index: 0;
}

.block-container {
    position: relative;
    z-index: 1;
    background: transparent !important;
}

/* header transparency */
[data-testid="stHeader"] {
    background: rgba(0,0,0,0);
}

/* title + subtitle */
.main-title {
    font-size: 2.25rem;
    font-weight: 800;
    text-align: center;
    margin: 0.2rem 0 0;
    color: #111827;
}
.sub-title {
    text-align: center;
    font-weight: 600;
    margin-bottom: 0.8rem;
    color: #374151;
}

/* summary box */
.summary-box {
    background: rgba(255,255,255,0.92);
    padding: 1rem;
    border-radius: 10px;
    box-shadow: 0 6px 20px rgba(0,0,0,0.06);
    font-size: 1.02rem;
    line-height: 1.6;
    color: #0f172a;
    border-left: 5px solid #2563eb;
    margin-top: 0.6rem;
}
</style>

<h1 class="main-title">AI News Summarizer</h1>
<p class="sub-title">Enter an article URL → get an AI summary + listen to it</p>
"""
st.markdown(page_bg_img, unsafe_allow_html=True)


# Database (SQLite)
DB_PATH = "summaries.db"

def init_db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS summaries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            url TEXT UNIQUE,
            summary TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()

def save_summary(url: str, summary: str):
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    c = conn.cursor()
    try:
        # Use INSERT OR REPLACE to update existing URL summary
        c.execute("INSERT OR REPLACE INTO summaries (url, summary, timestamp) VALUES (?, ?, CURRENT_TIMESTAMP)",
                  (url, summary))
        conn.commit()
    except Exception as e:
        st.warning(f"Database error while saving: {e}")
    finally:
        conn.close()

def load_history():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    c = conn.cursor()
    c.execute("SELECT url, summary, timestamp FROM summaries ORDER BY timestamp DESC")
    rows = c.fetchall()
    conn.close()
    return rows

init_db()

# Ensure audio folder exists
AUDIO_DIR = Path("tts_audio")
AUDIO_DIR.mkdir(parents=True, exist_ok=True)


# Model loading

@st.cache_resource
def load_model_and_tokenizer(model_path: str = "./bart_summarizer_final"):
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
        return tokenizer, model
    except Exception as e:
        st.error(f"Failed to load model from {model_path}: {e}")
        raise

tokenizer, model = load_model_and_tokenizer()


# Helper functions: cleaning + validation
BLACKLIST_PHRASES = [
    "cnn.com will feature iReporter photos",
    "click here to see more travel photos",
    "advertisement",
    "read more",
    "© cnn",
    "sign up for newsletters",
    "share this article",
    "subscribe"
]

def clean_text(text: Optional[str]) -> str:
    if not text:
        return ""
    text = re.sub(r"http\S+", "", text)  # remove URLs
    text = re.sub(r"\s+", " ", text)     # collapse whitespace
    # remove possible ad sections
    text = re.sub(r"(Click here.*|Read more.*|Advertisement.*|© CNN.*)", "", text, flags=re.I)
    return text.strip()

def is_valid(text: Optional[str]) -> bool:
    if not text:
        return False
    word_count = len(text.split())
    if word_count < 80:  # require at least ~80 words to summarize reliably
        return False
    lowered = text.lower()
    for phrase in BLACKLIST_PHRASES:
        if phrase in lowered:
            return False
    return True


# Article extraction (robust multi-step)
def extract_article(url: str, debug: bool = False):
    image_url = None
    article_text = None
    domain = urlparse(url).netloc.lower()

    # Strategy 1: Newspaper3k
    try:
        art = Article(url)
        art.download()
        art.parse()
        if art.top_image:
            image_url = art.top_image
        if is_valid(art.text):
            article_text = clean_text(art.text)
            if debug:
                st.info("Used Newspaper3k")
            return article_text, image_url
    except Exception:
        # continue to other strategies
        pass

    # Strategy 2: requests + BeautifulSoup (OG tags + paragraphs)
    try:
        res = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        soup = BeautifulSoup(res.text, "html.parser")
        og_image = soup.find("meta", property="og:image")
        if og_image and og_image.get("content"):
            image_url = og_image["content"]
        paragraphs = [p.get_text(separator=" ", strip=True) for p in soup.find_all("p")]
        long_paras = [p for p in paragraphs if len(p.split()) > 6]
        combined = " ".join(long_paras)
        if is_valid(combined):
            article_text = clean_text(combined)
            if debug:
                st.info("Used BeautifulSoup paragraphs")
            return article_text, image_url
    except Exception:
        pass

    # Strategy 3: Playwright for dynamic content + trafilatura/readability fallback
    try:
        # Only attempt Playwright for domains commonly dynamic, but it's safe to attempt generally
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto(url, timeout=60000)
            # try to emulate user scroll to trigger lazy content
            page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            page.wait_for_timeout(1500)
            html = page.content()
            browser.close()

        # Try trafilatura on rendered HTML
        extracted = trafilatura.extract(html)
        if extracted and is_valid(extracted):
            article_text = clean_text(extracted)
            if debug:
                st.info("Used Playwright + Trafilatura")
            return article_text, image_url

        # Readability fallback
        doc = Document(html)
        summary_html = doc.summary()
        fallback_text = BeautifulSoup(summary_html, "html.parser").get_text(separator=" ", strip=True)
        if fallback_text and is_valid(fallback_text):
            article_text = clean_text(fallback_text)
            if debug:
                st.info("Used Readability fallback")
            return article_text, image_url
    except Exception as e:
        # keep going to last fallback
        if debug:
            st.warning(f"Playwright extraction failed: {e}")

    # Strategy 4: Trafilatura via fetch_url
    try:
        downloaded = trafilatura.fetch_url(url)
        extracted = trafilatura.extract(downloaded)
        if extracted and is_valid(extracted):
            article_text = clean_text(extracted)
            if debug:
                st.info("Used Trafilatura fetch_url")
            return article_text, image_url
    except Exception:
        pass

    return None, image_url


# Summarization function
def summarize_text(text: str, max_length: int = 150, min_length: int = 35) -> str:
    # Tokenize and generate summary. We handle truncation gracefully.
    inputs = tokenizer([text], max_length=1024, truncation=True, return_tensors="pt")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
        gen = model.generate(
            input_ids,
            attention_mask=attention_mask,
            max_length=max_length,
            min_length=min_length,
            num_beams=4,
            length_penalty=2.0,
            no_repeat_ngram_size=3,
            early_stopping=True
        )
    else:
        gen = model.generate(
            input_ids,
            max_length=max_length,
            min_length=min_length,
            num_beams=4,
            length_penalty=2.0,
            no_repeat_ngram_size=3,
            early_stopping=True
        )
    summary = tokenizer.decode(gen[0], skip_special_tokens=True)
    return summary.strip()

# Text-to-speech helper
AUDIO_DIR = Path("audio")
AUDIO_DIR.mkdir(exist_ok=True)

def summary_to_speech(summary_text: Optional[str] = None, url: Optional[str] = None) -> Optional[str]:
    """
    Converts a text summary into speech and saves it as an MP3 file.

    Args:
        summary_text (Optional[str]): The summary text to convert to speech.
        url (Optional[str]): The article URL (used for unique filename).

    Returns:
        Optional[str]: The file path of the generated audio, or None if generation fails.
    """
    if not summary_text:
        st.warning(" No summary text provided for text-to-speech.")
        return None

    # Create a stable, safe filename using timestamp + optional URL hash
    safe_ts = int(time.time() * 1000)
    base_name = f"summary_{safe_ts}"
    if url:
        base_name += f"_{abs(hash(url)) % (10**8)}"

    audio_path = AUDIO_DIR / f"{base_name}.mp3"

    try:
        tts = gTTS(text=summary_text, lang="en")
        tts.save(str(audio_path))
        return str(audio_path)
    except Exception as e:
        st.warning(f" Text-to-speech generation failed: {e}")
        return None

# Streamlit UI
st.sidebar.header(" Navigation")
page = st.sidebar.radio("Choose View", ["Summarizer", "History"])

if page == "Summarizer":
    st.write("")  # spacing
    url = st.text_input(" Enter a news article URL:", placeholder="https://example.com/news/...")
    debug_mode = st.checkbox("🛠 Show Debug Info (developer)", value=False)

    if st.button("Summarize Article"):
        if not url or not url.strip():
            st.warning(" Please enter a valid URL.")
        else:
            with st.spinner("🕵️ Extracting full article..."):
                article_text, image_url = extract_article(url.strip(), debug=debug_mode)

            if not article_text or not is_valid(article_text):
                st.error("Could not extract a valid article. Try another link.")
            else:
                st.success("Article successfully extracted!")

                with st.expander("Original Article Text"):
                    st.write(article_text)

                with st.spinner(" Generating summary..."):
                    try:
                        summary = summarize_text(article_text)
                    except Exception as e:
                        st.error(f"Summarization failed: {e}")
                        summary = None

                if summary:
                    st.markdown("---")
                    st.subheader("Summary")

                    if image_url:
                        try:
                            st.image(image_url, caption=" Article Image", use_column_width=True)
                        except Exception:
                            # ignore image display errors
                            pass

                    st.markdown(f"<div class='summary-box'>{summary}</div>", unsafe_allow_html=True)

                    # Save to DB
                    save_summary(url.strip(), summary)
                    st.success(" Summary saved to history!")

                    # TTS: create audio and expose player + download link
                    with st.spinner("Generating audio..."):
                        audio_file = summary_to_speech(summary, url=url)
                        if audio_file:
                            try:
                                # show audio player
                                st.audio(audio_file, format="audio/mp3")
                                # show download link
                                fname = os.path.basename(audio_file)
                                with open(audio_file, "rb") as f:
                                    audio_bytes = f.read()
                                st.download_button(
                                    label="⬇️ Download audio (MP3)",
                                    data=audio_bytes,
                                    file_name=fname,
                                    mime="audio/mpeg"
                                )
                            except Exception as e:
                                st.warning(f"Unable to display audio player: {e}")
                else:
                    st.error("No summary generated.")

elif page == "History":
    st.subheader(" Summary History")
    history = load_history()
    if not history:
        st.info("No history yet. Summarize an article first.")
    else:
        # optionally provide a simple search box to filter history by domain or keywords
        search_q = st.text_input("Filter history by keyword or domain (optional):")
        filtered = []
        for url, summary, timestamp in history:
            if search_q:
                if search_q.lower() in url.lower() or search_q.lower() in summary.lower():
                    filtered.append((url, summary, timestamp))
            else:
                filtered.append((url, summary, timestamp))

        for url, summary, timestamp in filtered:
            with st.expander(f" {url} — {timestamp}"):
                st.write(summary)
                # TTS for history entries (generate on demand to save space)
                if st.button("Listen to this summary", key=f"listen_{abs(hash(url))}"):
                    with st.spinner(" Generating audio..."):
                        audio_path = summary_to_speech(summary, url=url)
                        if audio_path:
                            st.audio(audio_path, format="audio/mp3")
                            # allow download
                            try:
                                with open(audio_path, "rb") as af:
                                    st.download_button(
                                        label="⬇️ Download (MP3)",
                                        data=af.read(),
                                        file_name=os.path.basename(audio_path),
                                        mime="audio/mpeg"
                                    )
                            except Exception as e:
                                st.warning(f"Download failed: {e}")

# footer
st.markdown("---")
st.caption("")
    