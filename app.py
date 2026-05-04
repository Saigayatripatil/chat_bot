import streamlit as st
import pandas as pd
import os
from dotenv import load_dotenv

from db_utils import load_csv_to_sqlite, get_schema_info, get_table_name
from agent import run_agent
from viz import auto_chart

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI SQL Data Analyst",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_dotenv()

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap');

    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    h1, h2, h3 { font-family: 'Space Mono', monospace; }

    .main { background: #0f0f13; }
    .stApp { background: linear-gradient(135deg, #0f0f13 0%, #1a1a2e 100%); }

    .hero-title {
        font-family: 'Space Mono', monospace;
        font-size: 2.4rem;
        font-weight: 700;
        background: linear-gradient(90deg, #a78bfa, #60a5fa, #34d399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1.2;
    }
    .hero-sub {
        color: #94a3b8;
        font-size: 1.05rem;
        margin-top: 0.3rem;
    }
    .step-badge {
        background: #1e1e2e;
        border: 1px solid #2d2d42;
        border-radius: 8px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.6rem;
        color: #e2e8f0;
    }
    .step-badge .num {
        color: #a78bfa;
        font-family: 'Space Mono', monospace;
        font-weight: 700;
        margin-right: 0.5rem;
    }
    .result-box {
        background: #1e1e2e;
        border-left: 3px solid #a78bfa;
        padding: 1rem 1.2rem;
        border-radius: 0 8px 8px 0;
        color: #e2e8f0;
        font-size: 1rem;
        line-height: 1.6;
        margin-bottom: 1rem;
    }
    .sql-box {
        background: #13131f;
        border: 1px solid #2d2d42;
        border-radius: 8px;
        padding: 1rem;
        font-family: 'Space Mono', monospace;
        font-size: 0.82rem;
        color: #7dd3fc;
        overflow-x: auto;
        white-space: pre-wrap;
    }
    .schema-box {
        background: #13131f;
        border: 1px solid #2d2d42;
        border-radius: 8px;
        padding: 0.9rem;
        font-family: 'Space Mono', monospace;
        font-size: 0.75rem;
        color: #94a3b8;
        max-height: 220px;
        overflow-y: auto;
    }
    .stButton > button {
        background: linear-gradient(90deg, #7c3aed, #2563eb);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.55rem 1.5rem;
        font-family: 'DM Sans', sans-serif;
        font-weight: 600;
        font-size: 0.95rem;
        transition: opacity 0.2s;
    }
    .stButton > button:hover { opacity: 0.88; }
    .stTextInput > div > input, .stTextArea > div > textarea {
        background: #1e1e2e !important;
        color: #e2e8f0 !important;
        border: 1px solid #2d2d42 !important;
        border-radius: 8px !important;
    }
    .stSelectbox > div { background: #1e1e2e; border-radius: 8px; }
    .sidebar .sidebar-content { background: #13131f; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Session state ──────────────────────────────────────────────────────────────
if "engine" not in st.session_state:
    st.session_state.engine = None
if "df" not in st.session_state:
    st.session_state.df = None
if "history" not in st.session_state:
    st.session_state.history = []

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🔑 API Configuration")

    groq_key_env = os.getenv("GROQ_API_KEY", "")
    groq_api_key = st.text_input(
        "Groq API Key",
        value=groq_key_env,
        type="password",
        placeholder="gsk_...",
        help="Get a free key at https://console.groq.com",
    )

    model_name = st.selectbox(
        "LLM Model",
        options=["llama3-70b-8192", "llama3-8b-8192", "mixtral-8x7b-32768"],
        index=0,
        help="llama3-70b gives best SQL quality",
    )

    st.markdown("---")
    st.markdown("### 📁 Upload CSV")
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file:
        try:
            df = pd.read_csv(uploaded_file)
            st.session_state.df = df
            st.session_state.engine = load_csv_to_sqlite(df)
            st.success(f"✅ Loaded {len(df):,} rows × {len(df.columns)} cols")
        except Exception as e:
            st.error(f"Error reading CSV: {e}")

    st.markdown("---")
    st.markdown("### 💡 Example Questions")
    examples = [
        "How many orders per region?",
        "Total revenue by category?",
        "Top 5 products by revenue",
        "Which orders are Processing?",
        "Average order value?",
        "Show monthly revenue trend",
    ]
    for ex in examples:
        if st.button(ex, key=f"ex_{ex}"):
            st.session_state["prefill_question"] = ex

    if st.session_state.engine:
        st.markdown("---")
        st.markdown("### 🗂 Schema")
        table = get_table_name(st.session_state.engine)
        schema = get_schema_info(st.session_state.engine, table)
        st.markdown(f'<div class="schema-box">{schema}</div>', unsafe_allow_html=True)

# ── Main area ──────────────────────────────────────────────────────────────────
st.markdown(
    '<p class="hero-title">🧠 AI SQL Data Analyst</p>'
    '<p class="hero-sub">Upload any CSV · Ask in plain English · Get SQL + answers + charts</p>',
    unsafe_allow_html=True,
)
st.markdown("---")

if not groq_api_key:
    st.info("👈 Enter your **Groq API key** in the sidebar to get started. Free key at https://console.groq.com")
elif st.session_state.engine is None:
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="step-badge"><span class="num">01</span> Upload a CSV in the sidebar</div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="step-badge"><span class="num">02</span> Type your question below</div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="step-badge"><span class="num">03</span> Get SQL + answer + chart</div>', unsafe_allow_html=True)

    st.info("👈 Upload a CSV file in the sidebar to begin.")
else:
    # ── Question input ────────────────────────────────────────────────────────
    prefill = st.session_state.pop("prefill_question", "")
    question = st.text_input(
        "Ask a question about your data",
        value=prefill,
        placeholder="e.g. What is the total revenue by category?",
    )

    col_run, col_clear = st.columns([1, 5])
    with col_run:
        run_clicked = st.button("▶ Run", use_container_width=True)
    with col_clear:
        if st.button("🗑 Clear History"):
            st.session_state.history = []
            st.rerun()

    if run_clicked and question.strip():
        with st.spinner("🤖 Agent thinking..."):
            answer, sql_query, result_df = run_agent(
                st.session_state.engine,
                question,
                groq_api_key,
                model_name,
            )

        st.session_state.history.insert(0, {
            "question": question,
            "answer": answer,
            "sql": sql_query,
            "df": result_df,
        })

    # ── Results history ───────────────────────────────────────────────────────
    for i, item in enumerate(st.session_state.history):
        with st.expander(f"❓ {item['question']}", expanded=(i == 0)):
            tab1, tab2, tab3 = st.tabs(["💬 Answer", "🔢 SQL Query", "📊 Chart"])

            with tab1:
                st.markdown(f'<div class="result-box">{item["answer"]}</div>', unsafe_allow_html=True)
                if item["df"] is not None and not item["df"].empty:
                    st.markdown("**Result Table**")
                    st.dataframe(item["df"], use_container_width=True)

            with tab2:
                if item["sql"]:
                    st.markdown(f'<div class="sql-box">{item["sql"]}</div>', unsafe_allow_html=True)
                    st.download_button(
                        "⬇ Download SQL",
                        data=item["sql"],
                        file_name=f"query_{i+1}.sql",
                        mime="text/plain",
                        key=f"dl_sql_{i}",
                    )
                else:
                    st.info("No SQL query was extracted from this response.")

            with tab3:
                if item["df"] is not None and not item["df"].empty:
                    fig = auto_chart(item["df"], item["question"])
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.info("Single value result — no chart needed.")
                else:
                    st.info("No tabular data available to chart.")
