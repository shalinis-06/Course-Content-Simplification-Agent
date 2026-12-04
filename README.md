# 📚 Course Content Simplification Agent

> **IBM SkillsBuild × AICTE Internship 2026 — Problem Statement No. 19**

An Agentic AI web application that transforms dense academic content into
clear, proficiency-tailored explanations using **IBM watsonx.ai** (Granite 4).

---

## ✨ Features

| Feature | Description |
|---|---|
| **Proficiency Levels** | Beginner · Intermediate · Advanced — rewrites adapt tone, vocabulary, and depth |
| **Jargon Buster** | Automatically extracts and defines 5–8 key technical terms |
| **Real-World Analogies** | 2–3 concrete, everyday comparisons for abstract concepts |
| **Self-Check Quiz** | 5 multiple-choice questions with answers and explanations |
| **Follow-up Q&A Chat** | Persistent session chat grounded in the submitted content |
| **Multi-format Input** | Paste text directly **or** upload a PDF / TXT file |
| **Input Guardrails** | Length validation, prompt-injection blocking, PII auto-redaction, unsafe-content detection |
| **Output Guardrails** | PII scrubbed from all LLM responses before display |
| **AI Ethics Panel** | IBM AI Ethics pillars displayed in the sidebar |
| **Academic Disclaimer** | Always-visible notice reminding users to verify AI output |
| **Download Results** | Export simplified content as Markdown |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   Streamlit Frontend                    │
│  ┌────────────┐  ┌───────────────┐  ┌────────────────┐ │
│  │  Input tab │  │  Results tab  │  │  Q&A Chat tab  │ │
│  └─────┬──────┘  └───────┬───────┘  └───────┬────────┘ │
│        │                 │                  │           │
│  ┌─────▼─────────────────▼──────────────────▼────────┐  │
│  │              Guardrails Layer                      │  │
│  │  (length · injection · unsafe content · PII)       │  │
│  └───────────────────────┬────────────────────────────┘  │
└──────────────────────────┼─────────────────────────────┘
                           │
           ┌───────────────▼──────────────────┐
           │      IBM Cloud IAM Token API     │
           │  iam.cloud.ibm.com/identity/token│
           └───────────────┬──────────────────┘
                           │  Bearer Token
           ┌───────────────▼──────────────────┐
           │      IBM watsonx.ai REST API     │
           │  {WATSONX_URL}/ml/v1/text/chat   │
           │  Model: ibm/granite-4-h-small    │
           └──────────────────────────────────┘
```

---

## 🚀 Quick Start

### 1 — Prerequisites

- Python 3.10 or later
- An [IBM Cloud account](https://cloud.ibm.com/registration) with watsonx.ai enabled
- A watsonx.ai project (note the **Project ID** from the project settings)
- An IBM Cloud **API key** ([create here](https://cloud.ibm.com/iam/apikeys))

### 2 — Clone & Install

```bash
git clone <your-repo-url>
cd "course simplifier agent"

# Create and activate a virtual environment (recommended)
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3 — Configure Credentials

```bash
# Copy the template
cp .env.example .env
```

Open `.env` and fill in your values:

```dotenv
WATSONX_APIKEY=your_ibm_cloud_api_key_here
WATSONX_PROJECT_ID=your_project_id_here
WATSONX_URL=https://us-south.ml.cloud.ibm.com
WATSONX_MODEL_ID=ibm/granite-4-h-small
```

> **Regional URLs**
> | Region | URL |
> |--------|-----|
> | US South | `https://us-south.ml.cloud.ibm.com` |
> | EU Frankfurt | `https://eu-de.ml.cloud.ibm.com` |
> | Tokyo | `https://jp-tok.ml.cloud.ibm.com` |
> | London | `https://eu-gb.ml.cloud.ibm.com` |

### 4 — Run the Application

```bash
streamlit run app.py
```

The app opens automatically at `http://localhost:8501`.

---

## ☁️ Streamlit Cloud Deployment

1. Push your repository to GitHub (**make sure `.env` is in `.gitignore` — it already is**).
2. Create a new app at [share.streamlit.io](https://share.streamlit.io).
3. Add your secrets under **Settings → Secrets**:

```toml
WATSONX_APIKEY      = "your_api_key"
WATSONX_PROJECT_ID  = "your_project_id"
WATSONX_URL         = "https://us-south.ml.cloud.ibm.com"
WATSONX_MODEL_ID    = "ibm/granite-4-h-small"
```

The application reads `st.secrets` automatically as a fallback when `.env` is not present.

---

## 📂 Project Structure

```
course simplifier agent/
├── app.py               # Main Streamlit application
├── requirements.txt     # Python dependencies
├── .env.example         # Credential template (safe to commit)
├── .env                 # Your actual credentials (git-ignored)
├── .gitignore           # Excludes .env and other sensitive files
└── README.md            # This file
```

---

## 🔒 Security & Guardrails

### Input Guardrails
| Check | Behaviour |
|---|---|
| **Length** | Rejects input > 12 000 characters with a clear error |
| **Prompt Injection** | Blocks patterns like "ignore all previous instructions" |
| **Unsafe Content** | Blocks inputs containing harmful or dangerous keywords |
| **PII Redaction** | Auto-replaces emails, phone numbers, SSNs, and card numbers before sending to the API |

### Output Guardrails
- PII patterns are re-scanned on every LLM response before it reaches the UI.

### Credential Security
- Credentials are **never** logged, printed, or stored in session state beyond the browser session.
- The sidebar override fields use `type="password"` for the API key.
- `.env` is excluded from git via `.gitignore`.

---

## ⚖️ AI Ethics & Governance

This application is built on IBM's five AI Ethics Pillars:

1. **Transparent** — users always know they are reading AI-generated content.
2. **Explainable** — the simplification, jargon buster, analogies, and quiz explain *why* things are the way they are.
3. **Fair** — no discrimination by subject, background, or demographic.
4. **Robust** — input/output guardrails prevent misuse and injection attacks.
5. **Privacy-preserving** — PII is redacted before any data leaves the browser.

Governance frameworks referenced:
- IBM AI Fairness 360
- IBM OpenScale / Watson OpenScale principles
- UNESCO Recommendation on the Ethics of AI (2021)
- NIST AI RMF 1.0 (2023)

---

## 🛠️ Dependencies

```
streamlit       — web application framework
requests        — HTTP client for IAM + watsonx.ai REST calls
python-dotenv   — reads .env files for local development
pypdf           — PDF text extraction
```

No `pandas`, no `ibm-watsonx-ai` SDK — all IBM API calls are made directly
via `requests` to the IAM token endpoint and the watsonx.ai chat REST API.

---

## 📋 Usage Walkthrough

1. **Start the app** and open it in your browser.
2. **Confirm credentials** are loaded (green status or sidebar shows no warnings).
3. **Select a proficiency level** (Beginner / Intermediate / Advanced) in the sidebar.
4. Navigate to **📥 Input Content**:
   - Paste academic text, **or**
   - Upload a `.pdf` or `.txt` file.
5. Click **🚀 Simplify Content** and wait for the LLM to respond (~10–30 s).
6. Switch to **📊 Simplification Results** to view:
   - Simplified explanation
   - Jargon buster
   - Real-world analogies
   - Self-check quiz
7. Use the **⬇️ Download Results** button to save the output as Markdown.
8. Navigate to **💬 Follow-up Q&A** to ask further questions about the content.

---

## 🐛 Troubleshooting

| Symptom | Likely Cause | Fix |
|---|---|---|
| `IAM token request failed` | Invalid or expired API key | Re-generate key at cloud.ibm.com/iam/apikeys |
| `401 Unauthorized` from watsonx | Wrong project ID or API key | Double-check `.env` values |
| `404 Not Found` | Wrong WATSONX_URL region | Use the correct regional endpoint |
| `Input exceeds … character limit` | Content too long | Paste a shorter excerpt (< 12 000 chars) |
| PDF shows blank text | Scanned/image-only PDF | Use a text-layer PDF or paste the text manually |
| Streamlit Secrets not found | Deploying to Streamlit Cloud without secrets configured | Add secrets in the Streamlit Cloud dashboard |

---

## 📜 License

This project was developed for the IBM SkillsBuild × AICTE Internship 2026.
Refer to your internship agreement for usage and redistribution terms.

---

## 🙏 Acknowledgements

- IBM SkillsBuild & AICTE for the problem statement
- IBM Research for the Granite foundation models
- The Streamlit team for the rapid-prototyping framework
