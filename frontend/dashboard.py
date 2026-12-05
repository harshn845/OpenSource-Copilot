"""Streamlit developer dashboard for OpenSource Copilot."""

import os
import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
EXAMPLE_ISSUE_URL = "https://github.com/ollama/ollama-python/issues/686"

st.set_page_config(
    page_title="OpenSource Copilot",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main .block-container {
            max-width: 1080px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        .copilot-header {
            padding: 1.25rem 1.5rem;
            border-radius: 12px;
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            color: #f8fafc;
            margin-bottom: 1.5rem;
            border: 1px solid #334155;
        }
        .copilot-title {
            font-size: 2rem;
            font-weight: 700;
            margin: 0;
            letter-spacing: -0.02em;
        }
        .copilot-tagline {
            font-size: 1.05rem;
            color: #cbd5e1;
            margin-top: 0.35rem;
            margin-bottom: 0;
        }
        .badge {
            display: inline-block;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 600;
            margin-right: 0.4rem;
            margin-bottom: 0.3rem;
        }
        .badge-beginner { background-color: #dcfce7; color: #166534; }
        .badge-intermediate { background-color: #fef3c7; color: #92400e; }
        .badge-advanced { background-color: #fee2e2; color: #991b1b; }
        .badge-skill {
            background-color: #e0f2fe;
            color: #075985;
            border: 1px solid #bae6fd;
        }
        .badge-label {
            background-color: #f1f5f9;
            color: #334155;
            border: 1px solid #cbd5e1;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def fetch_backend_health() -> dict | None:
    """Query the FastAPI /health endpoint once without raising uncaught exceptions."""
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{BACKEND_URL}/health")
            if resp.status_code == 200:
                return resp.json()
    except httpx.RequestError:
        return None
    return None


def request_issue_analysis(issue_url: str) -> tuple[dict | None, str | None]:
    """Call POST /api/analyze and return (data, friendly_error_message)."""
    try:
        with httpx.Client(timeout=150.0) as client:
            resp = client.post(
                f"{BACKEND_URL}/api/analyze",
                json={"issue_url": issue_url.strip()},
            )
    except httpx.ConnectError:
        return None, (
            f"Could not connect to the FastAPI backend at `{BACKEND_URL}`. "
            "Make sure you started it with: `uvicorn backend.main:app --reload --port 8000`"
        )
    except httpx.TimeoutException:
        return None, (
            "The analysis request timed out. Local CPU inference can take up to a couple of minutes "
            "for longer issues. Please try again."
        )
    except httpx.RequestError:
        return None, "A network error occurred while contacting the local backend."

    if resp.status_code == 200:
        return resp.json(), None

    try:
        detail = resp.json().get("detail")
    except ValueError:
        detail = None

    return None, detail or f"Backend returned an error (HTTP {resp.status_code})."


def reset_analysis() -> None:
    """Clear previous analysis results so the user can analyze another issue."""
    st.session_state["analysis_result"] = None
    st.session_state["analysis_error"] = None
    st.session_state["issue_url_input"] = ""


def use_example_url() -> None:
    """Populate the URL input with the example GitHub issue URL."""
    st.session_state["issue_url_input"] = EXAMPLE_ISSUE_URL


if "analysis_result" not in st.session_state:
    st.session_state["analysis_result"] = None
if "analysis_error" not in st.session_state:
    st.session_state["analysis_error"] = None
if "issue_url_input" not in st.session_state:
    st.session_state["issue_url_input"] = ""

# Sidebar: System Status
with st.sidebar:
    st.subheader("System Status")
    health = fetch_backend_health()
    if health is None:
        st.error("Backend: Offline")
        st.caption(
            "Start the backend in a terminal:\n"
            "`uvicorn backend.main:app --reload --port 8000`"
        )
    else:
        st.success("Backend: Running")
        if health.get("ollama_reachable"):
            if health.get("model_available"):
                st.success(f"Ollama: Ready ({health.get('configured_model')})")
            else:
                st.warning(f"Ollama: Running, model '{health.get('configured_model')}' missing")
                st.caption(f"Run: `ollama pull {health.get('configured_model')}`")
        else:
            st.error("Ollama: Not reachable")
            st.caption("Start Ollama on your machine before analyzing an issue.")

    if st.button("Refresh Status", use_container_width=True):
        st.rerun()

    st.divider()
    st.subheader("How it works")
    st.markdown(
        "1. Paste a **public GitHub issue URL**.\n"
        "2. The backend fetches issue details and real repository file paths.\n"
        "3. Your local **Ollama** model (`qwen3.5:4b`) explains the issue, files, tests, and steps."
    )

# Header
st.markdown(
    """
    <div class="copilot-header">
        <p class="copilot-title">🧭 OpenSource Copilot</p>
        <p class="copilot-tagline">Understand GitHub issues. Find where to start. Contribute with confidence.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Main Input Section
with st.container(border=True):
    st.subheader("Analyze a Public GitHub Issue")
    issue_url = st.text_input(
        "GitHub Issue URL",
        key="issue_url_input",
        placeholder=EXAMPLE_ISSUE_URL,
        help="Paste a public GitHub issue URL (pull request URLs are not supported).",
    )

    col_analyze, col_example, col_reset = st.columns([2, 2, 2])
    with col_analyze:
        analyze_clicked = st.button("Analyze Issue", type="primary", use_container_width=True)
    with col_example:
        st.button("Use Example Issue", on_click=use_example_url, use_container_width=True)
    with col_reset:
        st.button("Analyze Another Issue", on_click=reset_analysis, use_container_width=True)

    st.caption(f"Example: `{EXAMPLE_ISSUE_URL}`")

if analyze_clicked:
    if not issue_url.strip():
        st.session_state["analysis_error"] = "Please enter a GitHub issue URL before clicking Analyze Issue."
        st.session_state["analysis_result"] = None
    else:
        st.session_state["analysis_error"] = None
        with st.spinner("Fetching GitHub issue and analyzing with local Ollama model... This may take 20-90 seconds on CPU."):
            data, error_msg = request_issue_analysis(issue_url)
        if error_msg:
            st.session_state["analysis_error"] = error_msg
            st.session_state["analysis_result"] = None
        else:
            st.session_state["analysis_result"] = data

if st.session_state["analysis_error"]:
    st.error(st.session_state["analysis_error"])

result = st.session_state["analysis_result"]
if result:
    issue = result["issue"]
    analysis = result["analysis"]
    warnings = result.get("warnings", [])

    if warnings:
        for warning in warnings:
            st.warning(warning)

    st.divider()

    # 1. Issue Overview
    with st.expander("1. Issue Overview", expanded=True):
        st.markdown(f"### [{issue['repo_full_name']} #{issue['issue_number']}]({issue['html_url']}): {issue['title']}")
        meta_cols = st.columns(3)
        meta_cols[0].markdown(f"**State:** `{issue['state']}`")
        meta_cols[1].markdown(f"**Default Branch:** `{issue.get('default_branch') or 'Unknown'}`")
        meta_cols[2].markdown(f"**Model:** `{result.get('model', 'qwen3.5:4b')}`")

        if issue.get("labels"):
            label_html = " ".join(
                f"<span class='badge badge-label'>{label}</span>" for label in issue["labels"]
            )
            st.markdown(f"**Labels:** {label_html}", unsafe_allow_html=True)

        st.markdown("**Simple Summary**")
        st.write(analysis["issue_summary"])
        st.caption(f"Confidence: {analysis['confidence']}")

        if analysis.get("assumptions"):
            with st.expander("Assumptions & Context Notes", expanded=False):
                for item in analysis["assumptions"]:
                    st.markdown(f"- {item}")

    # 2. Understand the Problem
    with st.expander("2. Understand the Problem", expanded=True):
        st.markdown("**Explanation**")
        st.write(analysis["problem_explanation"])

        col_actual, col_expected = st.columns(2)
        with col_actual:
            st.markdown("**What is currently happening**")
            st.info(analysis["actual_problem"])
        with col_expected:
            st.markdown("**What should happen instead**")
            st.success(analysis["expected_behavior"])

    # 3. Skills Required & 4. Difficulty Level
    col_skills, col_diff = st.columns([3, 2])
    with col_skills:
        with st.expander("3. Skills Required", expanded=True):
            skills = analysis.get("required_skills", [])
            if skills:
                skills_html = " ".join(
                    f"<span class='badge badge-skill'>{skill}</span>" for skill in skills
                )
                st.markdown(skills_html, unsafe_allow_html=True)
            else:
                st.write("No specific skills were listed.")

    with col_diff:
        with st.expander("4. Difficulty Level", expanded=True):
            diff = analysis["difficulty"]
            badge_class = {
                "Beginner": "badge-beginner",
                "Intermediate": "badge-intermediate",
                "Advanced": "badge-advanced",
            }.get(diff, "badge-label")
            st.markdown(f"<span class='badge {badge_class}'>{diff}</span>", unsafe_allow_html=True)
            st.write(analysis["difficulty_reason"])

    # 5. Files to Investigate
    with st.expander("5. Files to Investigate", expanded=True):
        files = analysis.get("files_to_investigate", [])
        if files:
            for item in files:
                with st.container(border=True):
                    st.markdown(f"**`{item['file_path']}`**")
                    st.markdown(f"- **Why it's relevant:** {item['reason']}")
                    st.markdown(f"- **What to check:** {item['what_to_check']}")
        else:
            st.info(
                "No specific repository files could be verified from the available file tree for this issue."
            )

    # 6. Suggested Test Cases
    with st.expander("6. Suggested Test Cases", expanded=True):
        tests = analysis.get("suggested_tests", [])
        if tests:
            for test in tests:
                with st.container(border=True):
                    st.markdown(f"**{test['test_name']}**")
                    st.markdown(f"- **What to test:** {test['test_description']}")
                    st.markdown(f"- **Expected result:** {test['expected_result']}")
        else:
            st.info("No test cases were suggested for this issue.")

    # 7. Debugging Checklist
    with st.expander("7. Debugging Checklist", expanded=True):
        checklist = analysis.get("debugging_checklist", [])
        if checklist:
            for idx, step in enumerate(checklist, start=1):
                st.checkbox(f"{idx}. {step}", key=f"checklist_{issue['issue_number']}_{idx}")
        else:
            st.info("No debugging steps were generated.")
