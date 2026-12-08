# 🧭 OpenSource Copilot

**Understand GitHub issues. Find where to start. Contribute with confidence.**

OpenSource Copilot is a lightweight, locally running AI assistant that helps beginner developers understand public GitHub issues using **FastAPI**, **Streamlit**, and a local **Ollama** model (`qwen3.5:4b`). No paid APIs, cloud LLMs, or heavy infrastructure required.

---

## Features

- **Beginner-Friendly Issue Explanation**: Translates issue descriptions and comments into plain English, separating what is happening from what should happen.
- **Skills & Difficulty Rating**: Identifies required languages/concepts and rates difficulty (`Beginner`, `Intermediate`, or `Advanced`) with a short reason.
- **Verified File Suggestions**: Fetches the repository's real file tree from GitHub and validates all AI-suggested file paths against it so no filenames are fabricated.
- **Suggested Test Cases**: Recommends concrete tests, inputs, expected results, and edge cases to check.
- **Issue-Specific Debugging Checklist**: Generates a practical, ordered step-by-step checklist tailored to the issue.
- **100% Local AI Inference**: Powered by your locally installed Ollama model (`qwen3.5:4b`).

---

## Project Structure

```text
OpenSource Copilot/
├── backend/
│   ├── __init__.py
│   ├── config.py           # Environment configuration (.env)
│   ├── github_client.py    # GitHub URL validation & REST API client
│   ├── issue_analyzer.py   # Prompting, JSON retry, & file-path validation
│   ├── main.py             # FastAPI endpoints (/health, /api/models, /api/analyze)
│   ├── ollama_client.py    # Local Ollama HTTP client
│   ├── prompts.py          # System & user prompts with untrusted-input guards
│   ├── requirements.txt    # Backend-only Python dependencies
│   └── schemas.py          # Pydantic request/response & AI output schemas
├── frontend/
│   └── dashboard.py        # Streamlit developer dashboard
├── tests/
│   ├── test_api.py
│   ├── test_github_client.py
│   ├── test_issue_analyzer.py
│   └── test_schemas.py
├── .env.example            # Example environment variables
├── .gitignore
├── README.md
└── requirements.txt        # Full project dependencies (backend + frontend + tests)
```

---

## Prerequisites

1. **Python 3.11+** (tested with Python 3.13 on Windows).
2. **Ollama** installed on your Windows machine: [https://ollama.com/download](https://ollama.com/download)
3. Pull the default local model (`qwen3.5:4b`):

```powershell
ollama pull qwen3.5:4b
```

---

## Installation & Setup (Windows PowerShell)

1. Open PowerShell in the project root folder (`OpenSource Copilot`):

```powershell
python -m venv .venv
```

2. Activate the virtual environment:

```powershell
.venv\Scripts\Activate.ps1
```

3. Install dependencies:

```powershell
pip install -r requirements.txt
```

4. *(Optional)* Create a `.env` file from `.env.example` if you want to customize settings or add a GitHub token for higher API rate limits:

```powershell
Copy-Item .env.example .env
```

---

## Running the Application

Make sure **Ollama** is running in the background, then open **two** PowerShell terminals in the project root (with `.venv` activated in both):

### Terminal 1 — Start the FastAPI Backend

```powershell
.venv\Scripts\Activate.ps1
uvicorn backend.main:app --reload --port 8000
```

The API will be available at `http://127.0.0.1:8000` (interactive docs at `http://127.0.0.1:8000/docs`).

### Terminal 2 — Start the Streamlit Frontend

```powershell
.venv\Scripts\Activate.ps1
streamlit run frontend/dashboard.py
```

Open the local URL printed by Streamlit (usually `http://localhost:8501`) in your browser, paste a public GitHub issue URL such as `https://github.com/ollama/ollama-python/issues/686`, and click **Analyze Issue**.

---

## Running Tests

The automated test suite uses mocked GitHub and Ollama responses, so it runs offline without needing Ollama or internet access:

```powershell
.venv\Scripts\Activate.ps1
pytest
```

---

## Troubleshooting

- **Ollama is not reachable**: Ensure the Ollama desktop app or `ollama serve` is running on `http://localhost:11434`.
- **Model `qwen3.5:4b` is missing**: Run `ollama pull qwen3.5:4b` in PowerShell.
- **GitHub API rate limit reached (60 requests/hour unauthenticated)**: Add an optional personal access token (`GITHUB_TOKEN=...`) to your `.env` file to raise the limit to 5,000 requests/hour.
- **Slow AI response on CPU**: On a 16 GB RAM laptop without a dedicated GPU, `qwen3.5:4b` inference typically takes 20–90 seconds. If it times out, increase `OLLAMA_TIMEOUT_SECONDS` in `.env` (for example, `180`).



SO WHAT ARE YOU WAITING FOR ?? JUST TEST IT ON YOUR PC.