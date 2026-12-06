# ============================================================
# KAUTILYA — AI-Powered Data Analysis Agent
# Built by: Devesh Shukla
# Tech: Groq + Streamlit + Voice + Auto Analysis
# ============================================================

import os
import re
import io
import time
import base64
import random
import asyncio
import tempfile

import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from concurrent.futures import ThreadPoolExecutor
from groq import Groq, NotFoundError
from gtts import gTTS

# edge-tts = natural neural voices (primary). gTTS = backup if it fails.
try:
    import edge_tts
    EDGE_AVAILABLE = True
except ImportError:
    EDGE_AVAILABLE = False

# Voice INPUT is optional (needs a microphone on the machine running the app)
try:
    import speech_recognition as sr
    VOICE_AVAILABLE = True
except ImportError:
    VOICE_AVAILABLE = False

# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="KAUTILYA — AI Data Analysis Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CUSTOM CSS
# ============================================================
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a1a2e, #16213e, #0f3460);
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        margin-bottom: 2rem;
        border: 1px solid #e94560;
    }
    .main-header h1 {
        color: #e94560;
        font-size: 3rem;
        font-weight: 800;
        margin: 0;
        text-shadow: 0 0 20px rgba(233,69,96,0.5);
    }
    .main-header p {
        color: #a8b2d8;
        font-size: 1.1rem;
        margin-top: 0.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border: 1px solid #e94560;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .insight-box {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border: 1px solid #00d4ff;
        border-radius: 10px;
        padding: 1.5rem;
        margin: 1rem 0;
    }
    .stButton > button {
        background: linear-gradient(135deg, #e94560, #c62a47);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        font-weight: 600;
        width: 100%;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #c62a47, #a01f38);
        transform: translateY(-2px);
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# GROQ CLIENT SETUP
# ============================================================
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def get_api_key():
    """Streamlit Cloud -> st.secrets. Local -> .env / environment."""
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.getenv("GROQ_API_KEY")


GROQ_API_KEY = get_api_key()
if not GROQ_API_KEY:
    st.error(
        "GROQ_API_KEY not found. On Streamlit Cloud add it in "
        "Manage app > Settings > Secrets. Locally, put it in a .env file."
    )
    st.stop()

client = Groq(api_key=GROQ_API_KEY)

# Models are tried in this order. If Groq retires one (404),
# the app automatically moves to the next. Optional: set GROQ_MODEL
# in secrets/.env to force one model first.
MODEL_CANDIDATES = [
    m for m in [
        os.getenv("GROQ_MODEL"),
        "openai/gpt-oss-120b",
        "qwen/qwen3.6-27b",
        "openai/gpt-oss-20b",
    ] if m
]

# ============================================================
# SESSION STATE INITIALIZATION
# ============================================================
defaults = {
    "messages": [],
    "df": None,
    "data_summary": None,
    "file_name": None,
    "last_audio": None,
    "voice_error": None,
    "replay_audio": None,
    "last_briefing_audio": None,
    "voice_enabled": False,
    "question_count": 0,
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# VOICE FUNCTIONS
# ============================================================
# ------------------------------------------------------------
# VOICE LINES — edit these sentences to change what KAUTILYA says
# ------------------------------------------------------------
WELCOME_LINE = (
    "Namaste! Welcome to KAUTILYA, your own personal data analyst. "
    "Load a dataset, ask me anything, and I'll turn your numbers into clear decisions."
)
VOICE_ON_LINE = (
    "Voice briefing is on. I'm KAUTILYA. Ask your question, and I'll talk you "
    "through the key insights while the full report writes itself."
)
CLOSING_LINES = [
    "That's the quick version. The full detailed report is on your screen, "
    "and if anything is unclear, just ask me. I'm right here.",
    "The complete breakdown is ready for you to read. If you want me to dig "
    "deeper into anything, just say the word.",
    "You'll find the detailed report on screen. Got a doubt, or want a closer "
    "look at something? Ask me anytime.",
]

# Typing speed (characters per second) when the voice briefing is ON
TYPING_CPS_WAITING = 60    # while the voice is still being prepared
TYPING_CPS_FAST = 300      # if the voice fails, finish typing quickly

# Public-deployment protection: limit questions per visitor session
MAX_QUESTIONS_PER_SESSION = 30

# KAUTILYA's voice: a deep, calm Indian-English male voice.
# Other male options: "en-GB-RyanNeural" (British), "en-US-GuyNeural" (American)
KAUTILYA_VOICE = "en-IN-PrabhatNeural"
KAUTILYA_PITCH = "-8Hz"    # lower = deeper voice (try -12Hz for deeper)
KAUTILYA_RATE = "-4%"      # slower = more serious and authoritative


async def _edge_tts_bytes(text, voice):
    communicate = edge_tts.Communicate(
        text, voice, rate=KAUTILYA_RATE, pitch=KAUTILYA_PITCH
    )
    audio = bytearray()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio.extend(chunk["data"])
    return bytes(audio)


def text_to_audio_bytes(text, voice="en-IN-NeerjaNeural"):
    """Convert text to MP3 bytes. Played in the user's browser via st.audio,
    so it works on Streamlit Cloud (no pygame / server speakers needed).
    Tries natural neural voice first, then falls back to gTTS."""
    clean_text = re.sub(r'[#*`_>|]', '', text).strip()[:1500]
    if not clean_text:
        return None

    if EDGE_AVAILABLE:
        try:
            loop = asyncio.new_event_loop()
            try:
                data = loop.run_until_complete(_edge_tts_bytes(clean_text, voice))
            finally:
                loop.close()
            if data:
                return data
        except Exception as e:
            print(f"edge-tts failed, using gTTS: {e}")

    try:
        buffer = io.BytesIO()
        gTTS(text=clean_text, lang='en', tld='co.in', slow=False).write_to_fp(buffer)
        return buffer.getvalue()
    except Exception as e:
        print(f"Voice output error: {e}")
        return None


@st.cache_data(show_spinner=False)
def cached_tts(text, voice):
    """Fixed sentences (welcome etc.) are generated once and reused."""
    data = text_to_audio_bytes(text, voice)
    if not data:
        raise RuntimeError("tts failed")  # errors are not cached
    return data


def safe_cached_tts(text, voice):
    try:
        return cached_tts(text, voice)
    except Exception:
        return None


def current_voice():
    return KAUTILYA_VOICE


def show_voice_button(audio_bytes, autoplay=True):
    """A simple glowing button instead of the audio bar.
    Glows while speaking, stops glowing when the briefing ends.
    Tap to pause / resume / listen again."""
    b64 = base64.b64encode(audio_bytes).decode()
    auto = "true" if autoplay else "false"
    html = """
<style>
  body { margin: 0; background: transparent; font-family: "Source Sans Pro", sans-serif; }
  #vb {
    background: linear-gradient(135deg, #e94560, #c62a47);
    color: #fff; border: none; border-radius: 10px;
    padding: 11px 26px; font-size: 15px; font-weight: 600;
    cursor: pointer; transition: all .2s;
  }
  #vb.idle { background: #1a1a2e; border: 1px solid #e94560; color: #e94560; }
  #vb.glow { animation: pulse 1.3s infinite; }
  @keyframes pulse {
    0%   { box-shadow: 0 0 0 0 rgba(233,69,96,.75), 0 0 10px rgba(233,69,96,.6); }
    70%  { box-shadow: 0 0 0 16px rgba(233,69,96,0), 0 0 22px rgba(233,69,96,.9); }
    100% { box-shadow: 0 0 0 0 rgba(233,69,96,0), 0 0 10px rgba(233,69,96,.6); }
  }
</style>
<button id="vb" class="idle">Tap to listen</button>
<audio id="a" preload="auto" src="data:audio/mp3;base64,__B64__"></audio>
<script>
  const a = document.getElementById("a"), b = document.getElementById("vb");
  function ui(text, glow) {
    b.textContent = text;
    b.className = glow ? "glow" : "idle";
  }
  a.addEventListener("playing", () => ui("KAUTILYA is speaking... (tap to pause)", true));
  a.addEventListener("pause",   () => { if (!a.ended) ui("Paused (tap to resume)", false); });
  a.addEventListener("ended",   () => ui("Listen again", false));
  b.addEventListener("click", () => {
    if (a.ended) { a.currentTime = 0; }
    if (a.paused) { a.play().catch(() => {}); } else { a.pause(); }
  });
  if (__AUTO__) { a.play().catch(() => ui("Tap to listen", false)); }
</script>
""".replace("__B64__", b64).replace("__AUTO__", auto)
    if hasattr(st, "iframe"):
        st.iframe(html, height=62)            # newer Streamlit
    else:
        components.html(html, height=62)      # older Streamlit


def listen():
    """Capture voice input from the microphone of the machine running the app.
    Works locally only. Returns (text, error)."""
    if not VOICE_AVAILABLE:
        return None, "Voice input is not installed on this server."

    recognizer = sr.Recognizer()
    try:
        with sr.Microphone() as source:
            st.info("Listening... Speak now! (Hindi or English)")
            recognizer.adjust_for_ambient_noise(source, duration=1)
            audio = recognizer.listen(source, timeout=10, phrase_time_limit=15)
    except sr.WaitTimeoutError:
        return None, "No speech detected. Please try again."
    except Exception:
        return None, ("Microphone not available here. Voice input works only "
                      "when the app runs on your own computer.")

    st.info("Processing your voice...")
    for lang in ("hi-IN", "en-IN"):
        try:
            return recognizer.recognize_google(audio, language=lang), None
        except sr.UnknownValueError:
            continue
        except Exception as e:
            return None, f"Speech service error: {e}"
    return None, "Could not understand audio. Please try again."


# ============================================================
# DATA LOADING FUNCTIONS
# ============================================================
def load_data(file_path):
    """Load CSV or Excel file into DataFrame"""
    try:
        if file_path.lower().endswith('.csv'):
            for encoding in ['utf-8', 'latin-1', 'cp1252']:
                try:
                    return pd.read_csv(file_path, encoding=encoding)
                except UnicodeDecodeError:
                    continue
            st.error("Could not read this CSV with any known encoding.")
            return None
        elif file_path.lower().endswith(('.xlsx', '.xls')):
            return pd.read_excel(file_path)
        else:
            st.error("Unsupported file type.")
            return None
    except Exception as e:
        st.error(f"Error loading file: {e}")
        return None


def get_data_summary(df):
    """Generate data summary for AI context"""
    summary = f"""
    DATASET OVERVIEW:
    - Total Rows: {df.shape[0]}
    - Total Columns: {df.shape[1]}
    - Column Names: {list(df.columns)}
    - Data Types: {df.dtypes.astype(str).to_dict()}

    STATISTICAL SUMMARY:
    {df.describe().to_string()}

    MISSING VALUES:
    {df.isnull().sum().to_dict()}

    SAMPLE DATA (First 3 rows):
    {df.head(3).to_string()}
    """
    return summary[:8000]  # keep the prompt small for wide datasets


# ============================================================
# AI ANALYSIS FUNCTION
# ============================================================
SYSTEM_PROMPT = """You are KAUTILYA, an expert AI Data Analysis Agent.
You are named after the ancient Indian strategist Chanakya (Kautilya).

Your capabilities:
- Expert data analyst with deep knowledge of statistics
- Business intelligence specialist
- You provide actionable insights, not just numbers
- You explain complex findings in simple language
- You suggest visualizations when relevant
- You are precise, professional, and insightful

When analyzing data:
1. Always provide key findings first
2. Explain what the numbers mean for business
3. Highlight anomalies or interesting patterns
4. Give actionable recommendations
5. Keep responses clear and structured

Response format:
- Use bullet points for clarity
- Bold important numbers
- Keep responses concise but complete
"""


def build_messages(question, data_summary=None):
    """system prompt + last 6 chat messages (in order) + new question"""
    if data_summary:
        user_message = f"""
        Dataset Information:
        {data_summary}

        User Question: {question}

        Please analyze and provide detailed insights.
        """
    else:
        user_message = question

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[-6:]
    ]
    messages.append({"role": "user", "content": user_message})
    return messages


NO_MODEL_MSG = (
    "None of the configured models are available on Groq. "
    "Check console.groq.com/docs/models and update MODEL_CANDIDATES."
)


def call_groq(messages, temperature=0.7, max_tokens=3000,
              models=None, reasoning_effort=None):
    """Normal (non-streaming) call. Tries each model until one gives text."""
    last_error = None
    for model in (models or MODEL_CANDIDATES):
        kwargs = dict(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens
        )
        # lower "thinking" = faster answer (only for gpt-oss models)
        if reasoning_effort and model.startswith("openai/gpt-oss"):
            kwargs["reasoning_effort"] = reasoning_effort
        try:
            try:
                response = client.chat.completions.create(**kwargs)
            except NotFoundError:
                raise
            except Exception:
                if "reasoning_effort" not in kwargs:
                    raise
                kwargs.pop("reasoning_effort")   # retry without it
                response = client.chat.completions.create(**kwargs)
            text = (response.choices[0].message.content or "").strip()
            if text:
                return text
            last_error = f"{model} returned empty text"
        except NotFoundError:
            last_error = f"{model} not available"
            continue
    raise RuntimeError(last_error or NO_MODEL_MSG)


def stream_groq(messages, on_first_token=None, temperature=0.7, max_tokens=3000):
    """Streaming call: yields the answer piece by piece (typing effect)."""
    for model in MODEL_CANDIDATES:
        try:
            stream = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True
            )
        except NotFoundError:
            continue  # model retired, try the next one
        except Exception as e:
            yield f"AI request failed: {e}"
            return

        first = True
        try:
            for chunk in stream:
                if not chunk.choices:
                    continue
                piece = chunk.choices[0].delta.content
                if piece:
                    if first:
                        first = False
                        if on_first_token:
                            on_first_token()
                    yield piece
        except Exception as e:
            yield f"\n\nAI request failed: {e}"
        return

    yield NO_MODEL_MSG


SPOKEN_PROMPT = """You are KAUTILYA, a sharp data analyst talking to a colleague on a call.
Turn the written analysis below into a short spoken briefing.

Rules:
- Sound like a real person talking, not reading. Use contractions, short sentences, and simple everyday words.
- Start with the single most important finding, straight away. No greeting, no "here is a summary".
- Then give 2 or 3 insights that matter most and say WHY each one matters for the business.
- End with one clear action to take next.
- Round numbers the way people say them: "about 12 thousand", "nearly a third", "roughly 8 percent". Never read out decimals or long numbers.
- Do not read column names, tables or lists. Explain the meaning instead.
- Plain spoken text only: no markdown, no bullets, no symbols, no emojis.
- Do NOT add a goodbye or sign-off line. One is added automatically.
- Length: 70 to 100 words.
"""


def clean_for_speech(text, max_words=170):
    """Remove markdown and hard-limit the length so it never becomes a long reading."""
    text = re.sub(r'(?m)^\s*([-•]|\d+[.)])\s+', '', text)
    text = re.sub(r'[#*`_>|]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    words = text.split()
    if len(words) <= max_words:
        return text
    cut = " ".join(words[:max_words])
    last_stop = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
    return cut[:last_stop + 1] if last_stop > 200 else cut


def make_spoken_script(question, material, from_data=False):
    """Make a short natural spoken briefing. Returns (script, error).
    from_data=True: built from the dataset summary (can run in parallel with
    the written answer). from_data=False: built from a finished written answer."""
    if from_data:
        content = (
            f"User asked: {question[:300]}\n\n"
            f"Dataset information (use ONLY facts from here, never invent numbers):\n"
            f"{material[:4000]}"
        )
    else:
        content = (
            f"User asked: {question[:300]}\n\n"
            f"Written analysis:\n{material[:4000]}"
        )
    try:
        script = call_groq(
            [
                {"role": "system", "content": SPOKEN_PROMPT},
                {"role": "user", "content": content},
            ],
            temperature=0.8,
            max_tokens=3000,
            models=["openai/gpt-oss-20b"] + MODEL_CANDIDATES,
            reasoning_effort="low"
        )
        return clean_for_speech(script, 120), None
    except Exception as e:
        return None, str(e)


def voice_job(question, material, voice, from_data):
    """Background job (no Streamlit calls here): spoken script -> audio.
    Returns (audio_bytes, script, error)."""
    t0 = time.time()
    script, err = make_spoken_script(question, material, from_data=from_data)
    if not script:
        return None, None, err or "empty summary"
    t1 = time.time()
    script = script + " " + random.choice(CLOSING_LINES)
    data = text_to_audio_bytes(script, voice)
    print(f"[voice] script {t1 - t0:.1f}s, audio {time.time() - t1:.1f}s")
    if not data:
        return None, script, "audio could not be generated"
    return data, script, None


def run_turn(question, display_text=None):
    """One chat turn. Voice OFF: the answer types out fast. Voice ON: the
    spoken briefing is prepared in the background while the answer already
    types slowly; when the voice is ready it starts speaking (glowing button)
    and the typing speed adjusts so both finish around the same time."""
    shown = display_text or question
    st.session_state.voice_error = None
    st.session_state.last_briefing_audio = None

    with st.chat_message("user"):
        st.markdown(shown)

    if st.session_state.question_count >= MAX_QUESTIONS_PER_SESSION:
        with st.chat_message("assistant"):
            st.warning(
                "You have reached the question limit for this session. "
                "Please refresh the page to start a new one."
            )
        return
    st.session_state.question_count += 1

    voice_on = st.session_state.get("voice_enabled", False)
    messages = build_messages(question, st.session_state.data_summary)

    assistant_box = st.chat_message("assistant")
    audio_slot = st.empty()          # the glowing voice button appears here

    # ---------------- Voice OFF: normal fast typing ----------------
    if not voice_on:
        with assistant_box:
            thinking = st.empty()
            thinking.caption("KAUTILYA is thinking...")

            def plain_gen():
                first = True
                for piece in stream_groq(messages):
                    if first:
                        thinking.empty()
                        first = False
                    yield piece
                    time.sleep(0.008)

            response = st.write_stream(plain_gen())
            thinking.empty()
        if not isinstance(response, str):
            response = "".join(str(r) for r in response)
        st.session_state.messages.append({"role": "user", "content": shown})
        st.session_state.messages.append({"role": "assistant", "content": response})
        return

    # ---------------- Voice ON ----------------
    executor = ThreadPoolExecutor(max_workers=2)
    buf = {"text": "", "done": False}

    def collect():
        """Background: receive the written answer as fast as Groq sends it."""
        try:
            for piece in stream_groq(messages):
                buf["text"] += piece
        finally:
            buf["done"] = True

    executor.submit(collect)
    vfut = executor.submit(
        voice_job, question, st.session_state.data_summary,
        current_voice(), True
    )

    vs = {"played": False}
    speed = {"cps": TYPING_CPS_WAITING}
    typed = {"n": 0}

    def play_result(result):
        vs["played"] = True
        data, script, err = result
        if data:
            st.session_state.last_briefing_audio = data
            with audio_slot.container():
                show_voice_button(data, autoplay=True)
            # estimated length of the audio (48 kbps mp3 = 6000 bytes/second)
            secs = max(len(data) / 6000.0, 5.0)
            remaining = max(len(buf["text"]) - typed["n"], 1)
            speed["cps"] = min(max(remaining / (secs * 0.92), 25.0), 250.0)
        else:
            st.session_state.voice_error = f"Voice briefing failed ({err})."
            speed["cps"] = TYPING_CPS_FAST

    def try_play():
        if not vs["played"] and vfut.done():
            try:
                result = vfut.result()
            except Exception as e:
                result = (None, None, str(e))
            play_result(result)

    with assistant_box:
        thinking = st.empty()
        thinking.caption("KAUTILYA is thinking...")

        def paced_gen():
            first = True
            last = time.time()
            carry = 0.0
            while True:
                try_play()
                done = buf["done"]               # read BEFORE the length
                avail = len(buf["text"]) - typed["n"]
                now = time.time()
                if avail <= 0:
                    if done:
                        break
                    carry = 0.0
                    last = now
                    time.sleep(0.03)
                    continue
                carry += (now - last) * speed["cps"]
                last = now
                n = int(carry)
                if n >= 1:
                    n = min(n, avail)
                    piece = buf["text"][typed["n"]: typed["n"] + n]
                    typed["n"] += n
                    carry -= n
                    if first:
                        thinking.empty()
                        first = False
                    yield piece
                time.sleep(0.03)

        response = st.write_stream(paced_gen())
        thinking.empty()

    if not isinstance(response, str):
        response = "".join(str(r) for r in response)

    st.session_state.messages.append({"role": "user", "content": shown})
    st.session_state.messages.append({"role": "assistant", "content": response})

    failed = response.startswith(("AI request failed", "None of the configured"))
    if not failed and not vs["played"]:
        # typing finished before the voice was ready: wait for it
        with st.spinner("Preparing voice briefing..."):
            try:
                result = vfut.result(timeout=40)
            except Exception as e:
                result = (None, None, str(e))
        play_result(result)

    executor.shutdown(wait=False)


# ============================================================
# AUTO VISUALIZATION FUNCTION
# ============================================================
def auto_visualize(df, viz_type):
    """Generate automatic visualizations based on data"""
    fig = None

    try:
        if viz_type == "Distribution":
            numeric_cols = df.select_dtypes(include=['number']).columns[:4]
            if len(numeric_cols) == 0:
                return None
            fig, axes = plt.subplots(1, len(numeric_cols), figsize=(15, 4))
            if len(numeric_cols) == 1:
                axes = [axes]
            for i, col in enumerate(numeric_cols):
                axes[i].hist(
                    df[col].dropna(),
                    bins=30,
                    color='#e94560',
                    edgecolor='white',
                    alpha=0.8
                )
                axes[i].set_title(f'{col}', color='white')
                axes[i].set_facecolor('#1a1a2e')
                axes[i].tick_params(colors='white')
            plt.suptitle('Distribution Analysis', color='white', fontsize=14)
            fig.patch.set_facecolor('#1a1a2e')

        elif viz_type == "Correlation Heatmap":
            numeric_df = df.select_dtypes(include=['number'])
            if len(numeric_df.columns) > 1:
                fig, ax = plt.subplots(figsize=(10, 8))
                sns.heatmap(
                    numeric_df.corr(),
                    annot=True,
                    fmt='.2f',
                    cmap='RdYlGn',
                    ax=ax,
                    linewidths=0.5
                )
                ax.set_title('Correlation Heatmap', color='white', fontsize=14)
                fig.patch.set_facecolor('#1a1a2e')
                ax.set_facecolor('#1a1a2e')

        elif viz_type == "Top Categories":
            cat_cols = df.select_dtypes(include=['object']).columns
            if len(cat_cols) > 0:
                col = cat_cols[0]
                top_cats = df[col].value_counts().head(10)
                fig = px.bar(
                    x=top_cats.index,
                    y=top_cats.values,
                    title=f'Top Categories — {col}',
                    color=top_cats.values,
                    color_continuous_scale='Reds'
                )
                fig.update_layout(
                    plot_bgcolor='#1a1a2e',
                    paper_bgcolor='#1a1a2e',
                    font_color='white'
                )

        elif viz_type == "Missing Values":
            missing = df.isnull().sum()
            missing = missing[missing > 0]
            if len(missing) > 0:
                fig = px.bar(
                    x=missing.index,
                    y=missing.values,
                    title='Missing Values per Column',
                    color=missing.values,
                    color_continuous_scale='Reds'
                )
                fig.update_layout(
                    plot_bgcolor='#1a1a2e',
                    paper_bgcolor='#1a1a2e',
                    font_color='white'
                )
            else:
                st.success("No missing values found in dataset!")

    except Exception as e:
        st.error(f"Visualization error: {e}")

    return fig


# ============================================================
# SAMPLE DATA PATHS (CSV files must be in the repo root)
# ============================================================
SAMPLE_DATASETS = {
    "E-Commerce Order Details": "Order Details.csv",
    "Superstore Sales Data": "Sample - Superstore.csv"
}

# ============================================================
# MAIN UI — HEADER
# ============================================================
st.markdown("""
<div class="main-header">
    <h1>KAUTILYA</h1>
    <p>AI-Powered Data Analysis Agent |
    Named after Ancient Indian Strategist Chanakya</p>
    <p>Upload your data • Ask questions • Get insights •
    Voice enabled</p>
</div>
""", unsafe_allow_html=True)

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("## Control Panel")
    st.markdown("---")

    # Data Source Selection
    st.markdown("### Data Source")
    st.caption(
        "Your data is sent to Groq's AI for analysis. "
        "Do not upload confidential or personal data."
    )
    data_source = st.radio(
        "Choose data source:",
        ["Upload Your File", "Use Sample Dataset"]
    )

    if data_source == "Upload Your File":
        uploaded_file = st.file_uploader(
            "Upload CSV or Excel file",
            type=['csv', 'xlsx', 'xls'],
            help="Upload any CSV or Excel file for analysis"
        )

        # Load only when a NEW file is uploaded (not on every rerun)
        if uploaded_file is not None and st.session_state.file_name != uploaded_file.name:
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=os.path.splitext(uploaded_file.name)[1]
            ) as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name

            df_new = load_data(tmp_path)
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

            if df_new is not None:
                st.session_state.df = df_new
                st.session_state.file_name = uploaded_file.name
                st.session_state.data_summary = get_data_summary(df_new)
                st.session_state.messages = []
                st.success(f"Loaded: {uploaded_file.name}")

    else:
        selected_dataset = st.selectbox(
            "Choose sample dataset:",
            list(SAMPLE_DATASETS.keys())
        )

        if st.button("Load Dataset"):
            file_path = SAMPLE_DATASETS[selected_dataset]
            df_new = load_data(file_path)
            if df_new is not None:
                st.session_state.df = df_new
                st.session_state.file_name = selected_dataset
                st.session_state.data_summary = get_data_summary(df_new)
                st.session_state.messages = []
                st.success(f"Loaded: {selected_dataset}")
                st.rerun()

    st.markdown("---")

    # Quick Questions
    st.markdown("### Quick Questions")
    quick_questions = [
        "Give me a complete overview of this dataset",
        "What are the top trends in this data?",
        "Find anomalies or outliers in the data",
        "What are the key business insights?",
        "Which columns have missing values?",
        "What is the correlation between variables?"
    ]

    for i, q in enumerate(quick_questions):
        if st.button(q, key=f"quick_{i}"):
            if st.session_state.df is not None:
                st.session_state.pending_question = (q, None)
                st.session_state.view = "Chat with KAUTILYA"
                st.rerun()
            else:
                st.warning("Please load a dataset first!")

# ============================================================
# MAIN CONTENT AREA
# ============================================================
if st.session_state.df is not None:
    df = st.session_state.df

    # Dataset Metrics
    st.markdown("### Dataset Overview")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Rows", f"{df.shape[0]:,}")
    with col2:
        st.metric("Total Columns", df.shape[1])
    with col3:
        st.metric("Missing Values", f"{df.isnull().sum().sum():,}")
    with col4:
        numeric_cols_count = len(df.select_dtypes(include=['number']).columns)
        st.metric("Numeric Columns", numeric_cols_count)

    st.markdown("---")

    # View switcher (replaces st.tabs so the chat box can stay pinned
    # at the bottom of the screen)
    view = st.radio(
        "View",
        ["Chat with KAUTILYA", "Auto Visualizations", "Data Explorer"],
        horizontal=True,
        label_visibility="collapsed",
        key="view"
    )

    # --------------------------------------------------------
    # VIEW 1 — CHAT
    # --------------------------------------------------------
    if view == "Chat with KAUTILYA":
        st.markdown("### Ask KAUTILYA Anything")

        # Toolbar: Auto Analyze | Voice ON/OFF | Listen Again | Clear (| Speak)
        cols = st.columns(5 if VOICE_AVAILABLE else 4)
        with cols[0]:
            auto_btn = st.button("Auto Analyze Dataset")
        with cols[1]:
            voice_toggle_btn = st.button(
                "Voice: ON" if st.session_state.voice_enabled else "Voice: OFF",
                key="voice_toggle_btn"
            )
        with cols[2]:
            replay_btn = st.button("Listen Again")
        with cols[3]:
            clear_btn = st.button("Clear Chat")
        voice_btn = False
        if VOICE_AVAILABLE:
            with cols[4]:
                voice_btn = st.button("Speak")

        if clear_btn:
            st.session_state.messages = []
            st.session_state.last_briefing_audio = None
            st.rerun()

        if voice_toggle_btn:
            st.session_state.voice_enabled = not st.session_state.voice_enabled
            if st.session_state.voice_enabled:
                st.session_state.replay_audio = safe_cached_tts(
                    VOICE_ON_LINE, current_voice()
                )
            st.rerun()

        if replay_btn:
            audio = st.session_state.last_briefing_audio
            msgs = st.session_state.messages
            if audio is None and len(msgs) >= 2:
                # no saved briefing (voice was OFF): make one from the last answer
                with st.spinner("Preparing voice briefing..."):
                    audio, _, err = voice_job(
                        msgs[-2]["content"], msgs[-1]["content"],
                        current_voice(), False
                    )
                if audio:
                    st.session_state.last_briefing_audio = audio
                else:
                    st.error(f"Voice briefing failed ({err}).")
            if audio:
                st.session_state.replay_audio = audio
                st.rerun()
            elif len(msgs) < 2:
                st.info("Ask a question first, then I can read out a briefing.")

        if auto_btn:
            auto_question = """
            Please perform a complete analysis of this dataset:
            1. Overview and key statistics
            2. Most important patterns and trends
            3. Data quality issues if any
            4. Top 5 business insights
            5. Recommendations based on the data
            """
            st.session_state.pending_question = (
                auto_question, "Perform complete auto analysis"
            )
            st.rerun()

        if voice_btn:
            voice_text, voice_error = listen()
            if voice_error:
                st.error(voice_error)
            else:
                st.session_state.pending_question = (voice_text, None)
                st.rerun()

        # Plays once after "Voice: ON" greeting or "Listen Again"
        if st.session_state.replay_audio:
            show_voice_button(st.session_state.replay_audio, autoplay=True)
            st.session_state.replay_audio = None

        # Chat history
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # Chat box: pinned at the bottom, press Enter to send
        prompt = st.chat_input("Ask KAUTILYA about your data...")
        pending = st.session_state.pop("pending_question", None)
        if prompt:
            pending = (prompt, None)
        if pending:
            run_turn(*pending)   # streams the answer like typing

        if st.session_state.get("voice_error"):
            st.warning(st.session_state.voice_error)
            st.session_state.voice_error = None

    # --------------------------------------------------------
    # VIEW 2 — VISUALIZATIONS
    # --------------------------------------------------------
    elif view == "Auto Visualizations":
        st.markdown("### Auto Visualizations")

        viz_type = st.selectbox(
            "Select Visualization Type:",
            [
                "Distribution",
                "Correlation Heatmap",
                "Top Categories",
                "Missing Values"
            ]
        )

        if st.button("Generate Visualization"):
            with st.spinner("Generating..."):
                fig = auto_visualize(df, viz_type)
                if fig is not None:
                    if hasattr(fig, 'data'):
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.pyplot(fig)
                        plt.close(fig)
                elif viz_type != "Missing Values":
                    st.info(
                        "This visualization is not available for the "
                        "current dataset. Try another type!"
                    )

    # --------------------------------------------------------
    # TAB 3 — DATA EXPLORER
    # --------------------------------------------------------
    elif view == "Data Explorer":
        st.markdown("### Data Explorer")

        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown("#### Dataset Preview")
            rows_to_show = st.slider("Number of rows:", 5, 50, 10)
            st.dataframe(df.head(rows_to_show), use_container_width=True)

        with col_b:
            st.markdown("#### Statistical Summary")
            st.dataframe(df.describe(), use_container_width=True)

        st.markdown("#### Column Information")
        col_info = pd.DataFrame({
            'Column': df.columns,
            'Data Type': df.dtypes.astype(str).values,
            'Non-Null Count': df.count().values,
            'Null Count': df.isnull().sum().values,
            'Unique Values': df.nunique().values
        })
        st.dataframe(col_info, use_container_width=True)

else:
    # --------------------------------------------------------
    # WELCOME SCREEN
    # --------------------------------------------------------
    st.markdown("""
    <div class="insight-box" style="text-align: center;
    padding: 3rem;">
        <h2 style="color: #e94560;">
         Welcome to KAUTILYA</h2>
        <p style="color: #a8b2d8; font-size: 1.1rem;">
        Your AI-Powered Data Analysis Agent</p>
        <br>
        <p style="color: #a8b2d8;">
         Load a dataset from the sidebar to get started<br><br>
         Ask questions in text or voice<br><br>
         Get automatic visualizations<br><br>
         Explore your data with AI insights
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Browsers block sound on page load, so the welcome voice starts on a click
    _, mid, _ = st.columns([1, 1, 1])
    with mid:
        if st.button("Hear welcome message"):
            welcome_audio = safe_cached_tts(WELCOME_LINE, current_voice())
            if welcome_audio:
                show_voice_button(welcome_audio, autoplay=True)
            else:
                st.info("Voice is not available right now.")

    # Feature Cards
    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3></h3>
            <h4 style="color:#e94560">Smart Upload</h4>
            <p style="color:#a8b2d8">CSV & Excel support with auto encoding detection</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3></h3>
            <h4 style="color:#e94560">Voice Enabled</h4>
            <p style="color:#a8b2d8">Spoken answers in the browser. Voice input on local runs</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
            <h3></h3>
            <h4 style="color:#e94560">AI Powered</h4>
            <p style="color:#a8b2d8">Groq — fast open-model inference</p>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown("""
        <div class="metric-card">
            <h3></h3>
            <h4 style="color:#e94560">Auto Insights</h4>
            <p style="color:#a8b2d8">Automatic visualizations & business insights</p>
        </div>
        """, unsafe_allow_html=True)

# ============================================================
# FOOTER
# ============================================================
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #a8b2d8; padding: 1rem;">
    <p> <strong>KAUTILYA</strong> — AI Data Analysis Agent |
    Built by <strong>Devesh Shukla</strong> |
    Powered by <strong>Groq</strong></p>
</div>
""", unsafe_allow_html=True)
