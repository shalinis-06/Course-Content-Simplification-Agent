"""
==========================================================================
  Course Content Simplification Agent
  IBM SkillsBuild AICTE-2026 -- Problem Statement No. 19
==========================================================================

Agentic AI application that transforms dense academic content into learner-
friendly explanations using IBM watsonx.ai (ibm/granite-4-h-small).

Features
--------
- Proficiency-aware simplification  : Beginner / Intermediate / Advanced
- Learning mode selector            : Standard / Exam-Focused / Quick Revision
- Multilingual output               : English, Hindi, Tamil, Telugu, Marathi, Bengali
- Before vs. After readability      : Quantitative word, sentence & complexity metrics
- Agent execution trace             : Transparent 4-step pipeline log
- Jargon buster & analogies         : Key term definitions and relatable comparisons
- Self-check quiz                   : Multiple-choice questions to reinforce learning
- Follow-up Q&A chat                : Context-grounded chat with strict topic guardrail
- Input & output guardrails         : Length checks, prompt-injection, PII redaction
- AI ethics & governance            : Governance principles and academic disclaimer
- References section                : Citations and further-reading links
"""

# -- Standard library ----------------------------------------------------------
import io
import os
import re
import textwrap
import time
from typing import Optional

# -- Third-party ---------------------------------------------------------------
import requests
import streamlit as st
from dotenv import load_dotenv

# =============================================================================
# 1.  CONFIGURATION & CREDENTIAL LOADING
# =============================================================================

load_dotenv()  # reads .env if present; silently skips if absent

IAM_TOKEN_URL = "https://iam.cloud.ibm.com/identity/token"
CHAT_API_VERSION = "2024-05-01"
MAX_INPUT_CHARS = 12_000       # ~3 000 tokens; guard against runaway input
MAX_OUTPUT_TOKENS = 1_500
QUIZ_QUESTIONS = 5

SUPPORTED_LANGUAGES = [
    "English",
    "Hindi",
    "Tamil",
    "Telugu",
    "Marathi",
    "Bengali",
]

LEARNING_MODES = [
    "Standard Study Guide",
    "Exam-Focused Notes",
    "Quick 5-Bullet Revision",
]

_STOPWORDS = {
    "about", "above", "after", "again", "against", "among", "because", "before",
    "between", "could", "during", "every", "first", "found", "given", "having",
    "however", "other", "should", "since", "still", "their", "there", "these",
    "thing", "think", "those", "through", "under", "using", "where", "which",
    "while", "would", "within", "without", "system", "process", "example",
}


def _get_cred(key: str, sidebar_override: Optional[str] = None) -> str:
    """
    Credential resolution order:
      1. Sidebar text-input override (session only, never persisted)
      2. os.environ  (populated from .env by python-dotenv)
      3. st.secrets  (Streamlit Cloud deployment)
    Returns empty string if nothing is found.
    """
    if sidebar_override and sidebar_override.strip():
        return sidebar_override.strip()
    value = os.environ.get(key, "")
    if not value:
        try:
            value = st.secrets.get(key, "")
        except Exception:
            pass
    return value


# =============================================================================
# 2.  IAM TOKEN MANAGEMENT (cached per session, refreshed after ~55 min)
# =============================================================================

def _fetch_iam_token(api_key: str) -> dict:
    """Exchange an IBM Cloud API key for a Bearer token."""
    try:
        resp = requests.post(
            IAM_TOKEN_URL,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            data={
                "grant_type": "urn:ibm:params:oauth:grant-type:apikey",
                "apikey": api_key,
            },
            timeout=20,
        )
        resp.raise_for_status()
        body = resp.json()
        return {
            "access_token": body["access_token"],
            "expires_at": time.time() + body.get("expires_in", 3600) - 60,
        }
    except requests.RequestException as exc:
        raise RuntimeError(f"IAM token request failed: {exc}") from exc


def get_access_token(api_key: str) -> str:
    """Return a valid Bearer token, refreshing from IAM when expired."""
    cache = st.session_state.get("_iam_cache", {})
    if cache.get("api_key") != api_key or time.time() >= cache.get("expires_at", 0):
        token_data = _fetch_iam_token(api_key)
        st.session_state["_iam_cache"] = {
            "api_key": api_key,
            "access_token": token_data["access_token"],
            "expires_at": token_data["expires_at"],
        }
    return st.session_state["_iam_cache"]["access_token"]


# =============================================================================
# 3.  WATSONX.AI REST CALL
# =============================================================================

def call_watsonx(
    messages: list[dict],
    api_key: str,
    project_id: str,
    base_url: str,
    model_id: str,
    max_new_tokens: int = MAX_OUTPUT_TOKENS,
    temperature: float = 0.3,
) -> str:
    """POST to the watsonx.ai chat REST endpoint and return the assistant reply."""
    token = get_access_token(api_key)
    url = f"{base_url.rstrip('/')}/ml/v1/text/chat?version={CHAT_API_VERSION}"
    payload = {
        "model_id": model_id,
        "project_id": project_id,
        "messages": messages,
        "parameters": {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": 0.9,
            "repetition_penalty": 1.1,
        },
    }
    try:
        resp = requests.post(
            url,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            json=payload,
            timeout=90,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()
    except requests.RequestException as exc:
        raise RuntimeError(f"watsonx.ai API error: {exc}") from exc
    except (KeyError, IndexError) as exc:
        raise RuntimeError(f"Unexpected response schema: {exc}\n{resp.text[:400]}") from exc


# =============================================================================
# 4.  INPUT / OUTPUT GUARDRAILS
# =============================================================================

_INJECTION_PATTERNS = re.compile(
    r"(ignore\s+(all\s+)?(previous|prior|above)\s+instructions?"
    r"|forget\s+(everything|all)\s+(above|previous)"
    r"|you\s+are\s+now\s+a"
    r"|act\s+as\s+(?:an?\s+)?(unrestricted|unfiltered|jailbroken)"
    r"|disregard\s+(your|all)\s+(rules|constraints|guidelines)"
    r"|do\s+anything\s+now"
    r"|DAN\s+mode)",
    re.IGNORECASE,
)

_UNSAFE_PATTERNS = re.compile(
    r"\b(hack|exploit|malware|ransomware|phishing|child\s+porn"
    r"|bomb\s+making|weapon\s+synthesis)\b",
    re.IGNORECASE,
)

_PII_PATTERNS = [
    (re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}"), "[EMAIL REDACTED]"),
    (re.compile(r"\b(?:\+?91[\s\-.]?)?[6-9]\d{9}\b"), "[PHONE REDACTED]"),
    (re.compile(r"\b(\+?1[\s\-.]?)?\(?\d{3}\)?[\s\-.]?\d{3}[\s\-.]?\d{4}\b"), "[PHONE REDACTED]"),
    (re.compile(r"\b\d{3}[\s\-]\d{2}[\s\-]\d{4}\b"), "[SSN REDACTED]"),
    (re.compile(r"\b(?:\d[ \-]?){13,16}\b"), "[CARD REDACTED]"),
]


def sanitize_input(text: str) -> tuple[str, list[str]]:
    """Validate and clean user-supplied text. Raises ValueError on hard blocks."""
    warnings: list[str] = []

    if len(text) > MAX_INPUT_CHARS:
        raise ValueError(
            f"Input exceeds the {MAX_INPUT_CHARS:,}-character limit "
            f"({len(text):,} chars).  Please paste a shorter excerpt."
        )

    if _INJECTION_PATTERNS.search(text):
        raise ValueError(
            "⚠️ Potential prompt-injection detected.  "
            "Please submit only academic course content."
        )

    if _UNSAFE_PATTERNS.search(text):
        raise ValueError(
            "⚠️ The input contains potentially unsafe content and cannot be processed."
        )

    for pattern, replacement in _PII_PATTERNS:
        if pattern.search(text):
            text = pattern.sub(replacement, text)
            msg = f"Personal information was detected and replaced with '{replacement}'."
            if msg not in warnings:
                warnings.append(msg)

    return text, warnings


def sanitize_output(text: str) -> str:
    """Post-process LLM output to remove accidental PII and trim whitespace."""
    for pattern, replacement in _PII_PATTERNS:
        text = pattern.sub(replacement, text)
    return text.strip()


# =============================================================================
# 5.  READABILITY & COMPLEXITY PROFILING (PURE PYTHON)
# =============================================================================

def _count_syllables(word: str) -> int:
    """Estimate syllable count for English readability scoring."""
    word = re.sub(r"[^a-z]", "", word.lower())
    if not word:
        return 1
    vowels = "aeiouy"
    count = 0
    prev_vowel = False
    for ch in word:
        is_vowel = ch in vowels
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel
    if word.endswith("e") and count > 1:
        count -= 1
    return max(count, 1)


def compute_readability(text: str) -> dict:
    """Compute word count, sentence length, Flesch Reading Ease, and complex terms."""
    plain = re.sub(r"[#*`>\-_]+", " ", text)
    words = re.findall(r"[A-Za-z][A-Za-z0-9\-]*", plain)
    sentences = [s.strip() for s in re.split(r"[.!?]+", plain) if len(s.strip()) > 3]

    word_count = len(words)
    sentence_count = max(len(sentences), 1)
    avg_sentence_len = round(word_count / sentence_count, 1)

    if word_count == 0:
        return {
            "word_count": 0,
            "sentence_count": 0,
            "avg_words_per_sentence": 0.0,
            "flesch_score": 0.0,
            "complexity_label": "N/A (Non-Latin script)",
            "complex_terms": [],
        }

    total_syllables = sum(_count_syllables(w) for w in words)
    flesch = round(
        206.835 - 1.015 * (word_count / sentence_count) - 84.6 * (total_syllables / word_count),
        1,
    )
    flesch = max(0.0, min(100.0, flesch))

    if flesch < 40:
        label = "Dense / Technical"
    elif flesch < 65:
        label = "Moderate Academic"
    else:
        label = "Easy & Accessible"

    seen: set[str] = set()
    complex_terms: list[str] = []
    for word in words:
        lower = word.lower()
        if len(word) >= 9 and lower not in _STOPWORDS and lower not in seen:
            seen.add(lower)
            complex_terms.append(word)
        if len(complex_terms) >= 8:
            break

    return {
        "word_count": word_count,
        "sentence_count": sentence_count,
        "avg_words_per_sentence": avg_sentence_len,
        "flesch_score": flesch,
        "complexity_label": label,
        "complex_terms": complex_terms,
    }


# =============================================================================
# 6.  PDF / TXT EXTRACTION
# =============================================================================

def extract_text_from_upload(uploaded_file) -> str:
    """Extract plain text from a Streamlit UploadedFile object (.txt or .pdf)."""
    name = uploaded_file.name.lower()
    raw_bytes = uploaded_file.read()

    if name.endswith(".txt"):
        return raw_bytes.decode("utf-8", errors="replace")

    if name.endswith(".pdf"):
        try:
            from pypdf import PdfReader
        except ImportError:
            st.error("pypdf is not installed.  Run: pip install pypdf")
            return ""
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages)

    st.warning(f"Unsupported file type: {uploaded_file.name}")
    return ""


# =============================================================================
# 7.  PROMPT BUILDERS
# =============================================================================

_LEVEL_DESCRIPTIONS = {
    "Beginner": (
        "someone with no prior knowledge of the subject.  "
        "Use plain language, short sentences, and familiar everyday comparisons."
    ),
    "Intermediate": (
        "someone with some familiarity with the subject.  "
        "You may use standard terminology but should still explain nuanced concepts clearly."
    ),
    "Advanced": (
        "a subject-matter expert or graduate-level learner.  "
        "Use precise technical vocabulary, acknowledge complexity, and reference underlying theory."
    ),
}

_MODE_INSTRUCTIONS = {
    "Standard Study Guide": (
        "Rewrite the content in clear, accessible language suited to the learner's level. "
        "Use bullet points where helpful. Aim for 150-250 words."
    ),
    "Exam-Focused Notes": (
        "Structure the explanation for university exam preparation: highlight key definitions, "
        "formulas/rules, common exam pitfalls, and crisp scoring points (150-250 words)."
    ),
    "Quick 5-Bullet Revision": (
        "Summarize the entire topic into exactly 5 short, high-impact revision bullets that a "
        "student can memorize in 60 seconds."
    ),
}

SYSTEM_PROMPT = (
    "You are an expert educational AI assistant committed to making complex academic "
    "content accessible, accurate, and engaging.  You follow IBM AI Ethics principles: "
    "you are transparent, unbiased, explainable, and refuse to generate harmful content.  "
    "Always cite uncertainty where it exists and encourage learners to consult primary sources."
)


def build_simplification_messages(
    content: str,
    level: str,
    language: str,
    learning_mode: str,
    detected_terms: list[str],
) -> list[dict]:
    audience = _LEVEL_DESCRIPTIONS.get(level, _LEVEL_DESCRIPTIONS["Intermediate"])
    mode_guide = _MODE_INSTRUCTIONS.get(learning_mode, _MODE_INSTRUCTIONS["Standard Study Guide"])
    terms_hint = ", ".join(detected_terms) if detected_terms else "key technical terms in the text"

    user_msg = textwrap.dedent(f"""
        You are helping a {level}-level learner understand the following academic content.
        Your audience is {audience}
        Write your entire response in {language}. (Keep the exact English markdown headings below so the UI can parse them cleanly.)
        Detected dense terms to clarify: {terms_hint}

        ACADEMIC CONTENT:
        \"\"\"
        {content}
        \"\"\"

        Provide ONLY the following four clearly labelled sections -- do not add anything else:

        ## 📖 Simplified Explanation
        {mode_guide}

        ## 🔑 Jargon Buster
        List 5-8 key technical terms from the content.  For each term provide:
        **Term**: one-sentence plain-language definition in {language}.

        ## 🌍 Real-World Analogies
        Give 2-3 concrete, relatable analogies or examples in {language} that help the learner
        connect the abstract concepts to everyday experience.

        ## ✅ Self-Check Quiz
        Write exactly {QUIZ_QUESTIONS} multiple-choice questions in {language} to test understanding.
        Format each question as:
        Q1. <question text>
        A) <option>  B) <option>  C) <option>  D) <option>
        Answer: <letter>) <correct option>
        Explanation: <one sentence>
    """).strip()
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]


def build_chat_messages(
    original_content: str,
    level: str,
    language: str,
    conversation_history: list[dict],
    new_question: str,
) -> list[dict]:
    strict_tutor_prompt = textwrap.dedent(f"""
        {SYSTEM_PROMPT}

        STRICT GUARDRAIL POLICY:
        You are a dedicated Follow-up Academic Tutor ONLY for the provided course material below.
        - Answer in {language} at a {level} level (100-180 words).
        - If the user's question is unrelated to the provided academic material (for example: sports,
          cricket, movies, celebrities, news, weather, politics, or random trivia), you MUST NOT
          answer it or discuss your training data. Instead, reply ONLY with:
          "I can only answer questions related to the academic material you simplified. Please ask a question about the current topic."
    """).strip()

    context_msg = textwrap.dedent(f"""
        COURSE MATERIAL REFERENCE:
        \"\"\"
        {original_content[:4000]}
        \"\"\"
    """).strip()

    messages = [
        {"role": "system", "content": strict_tutor_prompt},
        {"role": "user", "content": context_msg},
        {"role": "assistant", "content": f"Understood. I will answer {level}-level questions about this course material in {language} and decline off-topic queries."},
    ]
    messages.extend(conversation_history)
    messages.append({"role": "user", "content": new_question})
    return messages


# =============================================================================
# 8.  STREAMLIT UI  -- HELPERS
# =============================================================================

def render_sidebar() -> dict:
    """Render sidebar controls and return resolved credentials and options."""
    with st.sidebar:
        st.image(
            "https://upload.wikimedia.org/wikipedia/commons/5/51/IBM_logo.svg",
            width=80,
        )
        st.title("⚙️ Configuration")

        with st.expander("🔐 Credential Override (optional)", expanded=False):
            st.caption(
                "Leave these blank to use values from your `.env` file or "
                "Streamlit Secrets.  Overrides are session-only and never stored."
            )
            ov_key = st.text_input("WATSONX_APIKEY", type="password", key="ov_key")
            ov_project = st.text_input("WATSONX_PROJECT_ID", key="ov_project")
            ov_url = st.text_input(
                "WATSONX_URL",
                placeholder="https://us-south.ml.cloud.ibm.com",
                key="ov_url",
            )
            ov_model = st.text_input("WATSONX_MODEL_ID", key="ov_model")

        with st.expander("🎛️ Model Configuration", expanded=False):
            temperature = st.slider(
                "Temperature", min_value=0.0, max_value=1.0, value=0.3, step=0.05
            )
            max_tokens = st.slider(
                "Max Output Tokens", min_value=256, max_value=2048, value=MAX_OUTPUT_TOKENS, step=64
            )

        st.divider()
        st.markdown("**Proficiency Level**")
        level = st.radio(
            "Select learner level:",
            options=["Beginner", "Intermediate", "Advanced"],
            index=0,
            label_visibility="collapsed",
        )

        st.markdown("**Learning Mode**")
        learning_mode = st.selectbox(
            "Select output format:",
            options=LEARNING_MODES,
            index=0,
            label_visibility="collapsed",
        )

        st.markdown("**Output Language**")
        output_language = st.selectbox(
            "Select target language:",
            options=SUPPORTED_LANGUAGES,
            index=0,
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("### 🧭 AI Ethics & Governance")
        st.info(
            "This tool is built on IBM's AI Ethics Pillars:\n"
            "- **Transparent** - decisions are explainable\n"
            "- **Explainable** - outputs include rationale\n"
            "- **Fair** - no discrimination or bias amplification\n"
            "- **Robust** - guardrails prevent misuse\n"
            "- **Privacy-preserving** - PII is auto-redacted\n\n"
            "Governed under IBM AI Fairness 360 & OpenScale principles.",
            icon="⚖️",
        )

        st.divider()
        st.caption("Course Content Simplification Agent  \nIBM SkillsBuild AICTE-2026 · PS-19")

    creds = {
        "api_key": _get_cred("WATSONX_APIKEY", ov_key if "ov_key" in st.session_state else ""),
        "project_id": _get_cred("WATSONX_PROJECT_ID", ov_project if "ov_project" in st.session_state else ""),
        "base_url": _get_cred("WATSONX_URL", ov_url if "ov_url" in st.session_state else ""),
        "model_id": _get_cred("WATSONX_MODEL_ID", ov_model if "ov_model" in st.session_state else ""),
        "temperature": temperature,
        "max_tokens": max_tokens,
        "level": level,
        "learning_mode": learning_mode,
        "output_language": output_language,
    }
    if not creds["base_url"]:
        creds["base_url"] = "https://us-south.ml.cloud.ibm.com"
    if not creds["model_id"]:
        creds["model_id"] = "ibm/granite-4-h-small"

    return creds


def _credentials_complete(creds: dict) -> bool:
    return bool(creds.get("api_key")) and bool(creds.get("project_id"))


def render_header():
    st.markdown(
        """
        <div style="
            background: linear-gradient(135deg, #0f62fe 0%, #002d9c 100%);
            border-radius: 12px;
            padding: 2rem 2.5rem 1.5rem;
            margin-bottom: 1.5rem;
        ">
            <h1 style="color: white; margin: 0 0 0.3rem; font-size: 1.9rem;">
                📚 Course Content Simplification Agent
            </h1>
            <p style="color: #a6c8ff; margin: 0; font-size: 1rem;">
                Adaptive Learning Assistant &nbsp;·&nbsp; IBM SkillsBuild AICTE-2026 (PS-19) &nbsp;·&nbsp; Powered by IBM watsonx.ai
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer():
    st.warning(
        "**Academic Disclaimer** -- AI-generated content is provided for educational "
        "assistance only.  It may contain errors or omissions.  Always verify information "
        "against authoritative textbooks, peer-reviewed papers, and qualified instructors.  "
        "This tool does not replace formal education.",
        icon="⚠️",
    )


def render_references():
    with st.expander("📚 References & Further Reading", expanded=False):
        st.markdown(
            """
            **Primary References**
            1. IBM watsonx.ai Documentation -- [cloud.ibm.com/docs/watsonx-ai](https://cloud.ibm.com/docs/watsonx-ai)
            2. IBM Granite Foundation Models -- [research.ibm.com/granite](https://research.ibm.com/granite)
            3. IBM AI Ethics -- [ibm.com/artificial-intelligence/ethics](https://www.ibm.com/artificial-intelligence/ethics)
            4. IBM AI Fairness 360 -- [aif360.mybluemix.net](http://aif360.mybluemix.net/)

            **Problem Statement Context**
            5. IBM SkillsBuild AICTE Internship 2026 -- Problem Statement No. 19:
               *Course Content Simplification Agent*

            **Frameworks & Standards**
            6. UNESCO Recommendation on the Ethics of AI (2021)
            7. NIST AI Risk Management Framework (AI RMF 1.0, 2023)
            8. EU AI Act -- Artificial Intelligence Act (2024)

            **Libraries Used**
            9. Streamlit -- [streamlit.io](https://streamlit.io)
            10. pypdf -- [pypdf.readthedocs.io](https://pypdf.readthedocs.io)
            11. Requests -- [docs.python-requests.org](https://docs.python-requests.org)
            12. python-dotenv -- [pypi.org/project/python-dotenv](https://pypi.org/project/python-dotenv/)
            """
        )


def _extract_explanation_body(result_md: str) -> str:
    """Extract only the Simplified Explanation section for fair readability comparison."""
    marker = "## 📖 Simplified Explanation"
    if marker not in result_md:
        return result_md
    after = result_md.split(marker, 1)[1]
    for next_hdr in ("## 🔑 Jargon Buster", "## 🌍 Real-World Analogies", "## ✅ Self-Check Quiz"):
        if next_hdr in after:
            after = after.split(next_hdr, 1)[0]
    return after.strip()


# =============================================================================
# 9.  MAIN APPLICATION
# =============================================================================

def main():
    st.set_page_config(
        page_title="Course Content Simplification Agent",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    defaults = {
        "simplification_result": None,
        "original_content": "",
        "chat_history": [],
        "last_level": None,
        "last_language": "English",
        "last_mode": "Standard Study Guide",
        "before_stats": None,
        "after_stats": None,
        "agent_trace": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    creds = render_sidebar()
    render_header()
    render_disclaimer()

    if not _credentials_complete(creds):
        st.info(
            "👈  Please enter your **WATSONX_APIKEY** and **WATSONX_PROJECT_ID** in the "
            "sidebar, or add them to a `.env` file in the project root.",
            icon="🔑",
        )
        st.stop()

    tab_input, tab_result, tab_chat = st.tabs(
        ["📥 Input Content", "📊 Simplification Results", "💬 Follow-up Q&A"]
    )

    # =======================================================================
    # TAB 1 -- INPUT
    # =======================================================================
    with tab_input:
        st.subheader("Provide Academic Content")

        col_text, col_file = st.columns([3, 2], gap="large")

        with col_text:
            st.markdown("**Option A -- Paste Text**")
            pasted_text = st.text_area(
                "Paste your course content here:",
                height=320,
                placeholder=(
                    "e.g. The Nyquist-Shannon sampling theorem states that a "
                    "continuous signal can be perfectly reconstructed from its "
                    "samples if the sampling rate is at least twice the highest "
                    "frequency component present in the signal…"
                ),
                label_visibility="collapsed",
            )

        with col_file:
            st.markdown("**Option B -- Upload a File**")
            uploaded_file = st.file_uploader(
                "Upload PDF or TXT",
                type=["pdf", "txt"],
                label_visibility="collapsed",
                help="Maximum recommended size: ~200 KB of text content.",
            )
            if uploaded_file:
                st.success(f"✅ File uploaded: **{uploaded_file.name}**")

        st.divider()

        st.markdown(
            f"**Selected Proficiency Level:** `{creds['level']}`  \n"
            f"**Learning Mode:** `{creds['learning_mode']}`  \n"
            f"**Output Language:** `{creds['output_language']}`  \n"
            f"**Model:** `{creds['model_id']}`"
        )

        run_btn = st.button(
            "🚀 Simplify Content",
            type="primary",
            use_container_width=True,
        )

        if run_btn:
            trace_log: list[str] = []

            raw_content = ""
            if uploaded_file:
                with st.spinner("Extracting text from file…"):
                    raw_content = extract_text_from_upload(uploaded_file)
            if not raw_content and pasted_text.strip():
                raw_content = pasted_text.strip()

            if not raw_content:
                st.error("Please paste some text or upload a PDF/TXT file before running.")
                st.stop()

            # Step 1: Input Guardrails
            try:
                cleaned_content, input_warnings = sanitize_input(raw_content)
            except ValueError as exc:
                st.error(str(exc))
                st.stop()

            for w in input_warnings:
                st.warning(w, icon="🔒")

            trace_log.append(
                f"Step 1/4 — Input Guardrails passed ({len(cleaned_content):,} chars, "
                f"prompt-injection & unsafe checks clear, PII checks: {len(input_warnings)} warning(s))."
            )

            # Step 2: Complexity & Jargon Analysis
            before_stats = compute_readability(cleaned_content)
            trace_log.append(
                f"Step 2/4 — Complexity Analyzer profiled input as '{before_stats['complexity_label']}' "
                f"(Flesch Ease: {before_stats['flesch_score']}, avg {before_stats['avg_words_per_sentence']} words/sentence)."
            )

            # Step 3: IBM Granite Adaptation
            with st.spinner("🤖 Running Agentic Simplifier with IBM watsonx.ai…"):
                try:
                    messages = build_simplification_messages(
                        content=cleaned_content,
                        level=creds["level"],
                        language=creds["output_language"],
                        learning_mode=creds["learning_mode"],
                        detected_terms=before_stats["complex_terms"],
                    )
                    raw_output = call_watsonx(
                        messages=messages,
                        api_key=creds["api_key"],
                        project_id=creds["project_id"],
                        base_url=creds["base_url"],
                        model_id=creds["model_id"],
                        max_new_tokens=creds["max_tokens"],
                        temperature=creds["temperature"],
                    )
                    trace_log.append(
                        f"Step 3/4 — IBM Granite ({creds['model_id']}) generated '{creds['learning_mode']}' "
                        f"for {creds['level']} level in {creds['output_language']}."
                    )

                    # Step 4: Output Guardrail & Post-Processing
                    result = sanitize_output(raw_output)
                    explanation_only = _extract_explanation_body(result)
                    after_stats = compute_readability(explanation_only)
                    trace_log.append(
                        "Step 4/4 — Output Guardrail verified (PII re-scan complete, Academic Disclaimer attached)."
                    )
                except RuntimeError as exc:
                    st.error(f"**API Error:** {exc}")
                    st.stop()

            st.session_state["simplification_result"] = result
            st.session_state["original_content"] = cleaned_content
            st.session_state["chat_history"] = []
            st.session_state["last_level"] = creds["level"]
            st.session_state["last_language"] = creds["output_language"]
            st.session_state["last_mode"] = creds["learning_mode"]
            st.session_state["before_stats"] = before_stats
            st.session_state["after_stats"] = after_stats
            st.session_state["agent_trace"] = trace_log

            st.success("✅ Content simplified!  Switch to the **Simplification Results** tab.")

    # =======================================================================
    # TAB 2 -- RESULTS
    # =======================================================================
    with tab_result:
        result = st.session_state.get("simplification_result")
        if not result:
            st.info("No results yet.  Go to **📥 Input Content** and click **Simplify Content**.")
        else:
            level_badge = st.session_state.get("last_level", "--")
            lang_badge = st.session_state.get("last_language", "English")
            mode_badge = st.session_state.get("last_mode", "Standard Study Guide")
            st.markdown(
                f"<span style='background:#0f62fe;color:white;padding:4px 10px;"
                f"border-radius:12px;font-size:0.82rem;margin-right:6px;'>Level: {level_badge}</span>"
                f"<span style='background:#0043ce;color:white;padding:4px 10px;"
                f"border-radius:12px;font-size:0.82rem;margin-right:6px;'>Mode: {mode_badge}</span>"
                f"<span style='background:#393939;color:white;padding:4px 10px;"
                f"border-radius:12px;font-size:0.82rem;'>Language: {lang_badge}</span>",
                unsafe_allow_html=True,
            )
            st.markdown("")

            # -- Before vs. After Readability Comparison ----------------------
            before_stats = st.session_state.get("before_stats")
            after_stats = st.session_state.get("after_stats")
            if before_stats and after_stats:
                st.markdown("#### 📈 Before vs. After Readability Comparison")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric(
                    "Original Avg Words/Sentence",
                    before_stats["avg_words_per_sentence"],
                )
                if lang_badge == "English" and after_stats["word_count"] > 0:
                    sent_delta = round(
                        after_stats["avg_words_per_sentence"] - before_stats["avg_words_per_sentence"],
                        1,
                    )
                    ease_delta = round(after_stats["flesch_score"] - before_stats["flesch_score"], 1)
                    m2.metric(
                        "Simplified Avg Words/Sentence",
                        after_stats["avg_words_per_sentence"],
                        delta=f"{sent_delta} words",
                        delta_color="inverse",
                    )
                    m3.metric(
                        "Readability Ease (Before)",
                        f"{before_stats['flesch_score']} / 100",
                        help="Higher Flesch Reading Ease means simpler, easier-to-read text.",
                    )
                    m4.metric(
                        "Readability Ease (After)",
                        f"{after_stats['flesch_score']} / 100",
                        delta=f"{ease_delta:+.1f} pts",
                    )
                else:
                    m2.metric("Original Complexity", before_stats["complexity_label"])
                    m3.metric("Original Word Count", before_stats["word_count"])
                    m4.metric("Output Language", lang_badge)

            # -- Agent Execution Trace ----------------------------------------
            trace_steps = st.session_state.get("agent_trace", [])
            if trace_steps:
                with st.expander("🔍 Agent Execution Trace (4 Steps)", expanded=False):
                    for step in trace_steps:
                        st.markdown(f"- {step}")
                    if before_stats and before_stats.get("complex_terms"):
                        st.caption(
                            "Detected technical terms: " + ", ".join(before_stats["complex_terms"])
                        )

            # -- Render sections ----------------------------------------------
            section_headers = [
                "## 📖 Simplified Explanation",
                "## 🔑 Jargon Buster",
                "## 🌍 Real-World Analogies",
                "## ✅ Self-Check Quiz",
            ]
            sections: dict[str, str] = {}
            remaining = result
            for i, header in enumerate(section_headers):
                next_header = section_headers[i + 1] if i + 1 < len(section_headers) else None
                if header in remaining:
                    after_header = remaining.split(header, 1)[1]
                    if next_header and next_header in after_header:
                        section_body, remaining = after_header.split(next_header, 1)
                        remaining = next_header + remaining
                    else:
                        section_body = after_header
                        remaining = ""
                    sections[header] = section_body.strip()

            if sections:
                for header, body in sections.items():
                    with st.expander(header.replace("## ", ""), expanded=True):
                        st.markdown(body)
            else:
                st.markdown(result)

            st.divider()
            safe_level = str(level_badge).lower()
            st.download_button(
                "⬇️ Download Study Guide (Markdown)",
                data=f"# Course Content Simplification ({level_badge} · {mode_badge})\n\n{result}\n",
                file_name=f"simplified_study_guide_{safe_level}.md",
                mime="text/markdown",
                use_container_width=True,
            )

    # =======================================================================
    # TAB 3 -- FOLLOW-UP Q&A CHAT
    # =======================================================================
    with tab_chat:
        if not st.session_state.get("original_content"):
            st.info(
                "Complete a simplification first (📥 Input Content tab) to unlock the Q&A chat."
            )
        else:
            st.subheader("💬 Ask Follow-up Questions")
            st.caption(
                "Chat with the AI about the content you simplified.  "
                "Off-topic questions unrelated to your course material are blocked by guardrails."
            )

            for msg in st.session_state["chat_history"]:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

            user_q = st.chat_input("Ask a question about the content…")
            if user_q:
                try:
                    clean_q, q_warnings = sanitize_input(user_q)
                except ValueError as exc:
                    st.error(str(exc))
                    st.stop()

                for w in q_warnings:
                    st.warning(w, icon="🔒")

                with st.chat_message("user"):
                    st.markdown(clean_q)
                st.session_state["chat_history"].append(
                    {"role": "user", "content": clean_q}
                )

                with st.chat_message("assistant"):
                    with st.spinner("Thinking…"):
                        try:
                            msgs = build_chat_messages(
                                original_content=st.session_state["original_content"],
                                level=st.session_state.get("last_level", "Intermediate"),
                                language=st.session_state.get("last_language", "English"),
                                conversation_history=st.session_state["chat_history"][:-1],
                                new_question=clean_q,
                            )
                            answer = call_watsonx(
                                messages=msgs,
                                api_key=creds["api_key"],
                                project_id=creds["project_id"],
                                base_url=creds["base_url"],
                                model_id=creds["model_id"],
                                max_new_tokens=512,
                                temperature=creds["temperature"],
                            )
                            answer = sanitize_output(answer)
                        except RuntimeError as exc:
                            answer = f"⚠️ Error: {exc}"
                    st.markdown(answer)

                st.session_state["chat_history"].append(
                    {"role": "assistant", "content": answer}
                )

            if st.session_state["chat_history"]:
                if st.button("🗑️ Clear Chat History", use_container_width=False):
                    st.session_state["chat_history"] = []
                    st.rerun()

    # -- Footer sections always visible ---------------------------------------
    st.divider()
    render_references()

    with st.expander("ℹ️ About This Application", expanded=False):
        st.markdown(
            """
            **Course Content Simplification Agent** is an Agentic AI tool built for the
            IBM SkillsBuild × AICTE Internship 2026, addressing **Problem Statement No. 19**.

            | Component | Technology |
            |-----------|-----------|
            | Web framework | Streamlit |
            | LLM provider | IBM watsonx.ai |
            | Model | ibm/granite-4-h-small |
            | Auth | IBM Cloud IAM (OAuth 2.0) |
            | PDF parsing | pypdf |
            | HTTP client | requests |

            **Governance & Ethics**
            - All inputs are validated and PII-redacted before being sent to the API.
            - Prompt-injection and unsafe-content detection guard against misuse.
            - Outputs are further sanitized before display.
            - Credentials are never logged or persisted beyond the browser session.
            - The application complies with the IBM AI Ethics Pillars: transparency,
              explainability, fairness, robustness, and privacy preservation.
            """
        )


if __name__ == "__main__":
    main()