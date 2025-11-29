# AI News Summarizer

An AI-powered web app built with **Streamlit**, **Hugging Face Transformers**, and **Google Text-to-Speech (gTTS)** that extracts full news articles from URLs, summarizes them using a fine-tuned BART model, and lets users **listen to the summary** in audio form.  

It also stores your summarized articles in a **SQLite database** for quick access later through the **History** page.

---

##  Features

**Automatic Article Extraction**
- Extracts text and main images from any news URL  
- Supports multiple extraction methods (Newspaper3k, BeautifulSoup, Trafilatura, Playwright)

**AI Summarization**
- Summarizes long news articles using a fine-tuned **BART model** (`bart_summarizer_final`)  
- Works offline once the model is downloaded locally

**Text-to-Speech (TTS)**
- Converts summaries into natural-sounding speech using **Google Text-to-Speech (gTTS)**  
- Users can **listen** to the summary or **download** it as an MP3

**History Page**
- Stores all summaries (URL + summary + timestamp) in a **SQLite database**  
- Allows filtering by keyword or domain  
- Regenerate audio for saved summaries anytime

**Modern, Light-Themed UI**
- Built with Streamlit + custom CSS  
- Futuristic translucent background and simple layout

---

##  Tech Stack

| Component | Technology |
|------------|-------------|
| **Frontend** | Streamlit |
| **Model** | Hugging Face Transformers (BART) |
| **Backend** | Python |
| **Database** | SQLite |
| **Speech** | gTTS (Google Text-to-Speech) |
| **Web Extraction** | Newspaper3k, BeautifulSoup, Playwright, Trafilatura, Readability |
| **Deployment** | Streamlit Cloud / Localhost |

---

##  Installation Guide

###  Clone the repository
```bash
# git clone https://github.com/yourusername/ai-news-summarizer.git
# cd ai-news-summarizer
