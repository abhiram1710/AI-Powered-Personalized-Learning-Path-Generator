"""Authenticated Streamlit dashboard for the personalized learning platform."""

from pathlib import Path
import os
import pickle
import sys

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = ROOT.parent
for import_path in (REPOSITORY_ROOT, ROOT):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

import auth_db
from educational_path_recommendations import (
    SUPPORTED_DOMAINS,
    build_learning_path,
    domain_topic_ids,
    load_recommendation_data,
)


RAG_DIR = ROOT / "Dataset" / "Processed" / "RAG"
configured_rag_dir = os.getenv("RAG_ASSET_DIR")
if configured_rag_dir:
    RAG_DIR = Path(configured_rag_dir).expanduser()
    if not RAG_DIR.is_absolute():
        RAG_DIR = REPOSITORY_ROOT / RAG_DIR
PROFILE_PATH = RAG_DIR / "student_profile_agent_output.csv"
FINAL_PATH = RAG_DIR / "final_personalized_learning_path.csv"
GAPS_PATH = RAG_DIR / "skill_gap_agent_output.csv"
COURSES_PATH = RAG_DIR / "course_recommendation_agent_output.csv"
RANKED_PATH = RAG_DIR / "ranked_courses.csv"
INDEX_PATH = RAG_DIR / "faiss_index.index"
CHUNKS_PATH = RAG_DIR / "knowledge_chunks.pkl"

QUESTIONS = {
    "Python": [("Which keyword defines a function?", ["func", "def", "lambda", "method"], "def")],
    "Sql": [("Which clause filters rows?", ["WHERE", "ORDER BY", "JOIN", "GROUP BY"], "WHERE")],
    "JavaScript": [("Which keyword declares a block-scoped variable?", ["let", "var", "define", "dim"], "let")],
    "Machine Learning": [("Which task predicts a continuous value?", ["Regression", "Classification", "Clustering", "Sorting"], "Regression")],
    "Aws": [("Which AWS service provides object storage?", ["S3", "EC2", "IAM", "RDS"], "S3")],
}

CONCEPT_MATERIALS = {
    "Python Variables and data types": ("Python data structures", "https://docs.python.org/3/tutorial/introduction.html"),
    "Python Collections": ("Python data structures", "https://docs.python.org/3/tutorial/datastructures.html"),
    "Python Dictionaries": ("Python dictionaries", "https://docs.python.org/3/tutorial/datastructures.html#dictionaries"),
    "Python Functions": ("Python functions", "https://docs.python.org/3/tutorial/controlflow.html#defining-functions"),
    "Python Exception handling": ("Python exceptions", "https://docs.python.org/3/tutorial/errors.html"),
    "Python Iteration": ("Python control flow", "https://docs.python.org/3/tutorial/controlflow.html"),
    "Python Object-oriented programming": ("Python classes", "https://docs.python.org/3/tutorial/classes.html"),
    "Python Modules": ("Python modules", "https://docs.python.org/3/tutorial/modules.html"),
    "Python Built-in functions": ("Python built-in functions", "https://docs.python.org/3/library/functions.html"),
    "Python Special values": ("Python built-in constants", "https://docs.python.org/3/library/constants.html"),
    "Python Comments": ("Python introduction", "https://docs.python.org/3/tutorial/introduction.html"),
    "Pandas Series and DataFrame": ("Pandas intro to data structures", "https://pandas.pydata.org/docs/user_guide/dsintro.html"),
    "Pandas Indexing": ("Pandas indexing", "https://pandas.pydata.org/docs/user_guide/indexing.html"),
    "Pandas Filtering": ("Pandas indexing and selecting data", "https://pandas.pydata.org/docs/user_guide/indexing.html"),
    "Pandas GroupBy": ("Pandas GroupBy", "https://pandas.pydata.org/docs/user_guide/groupby.html"),
    "Pandas Merge and join": ("Pandas merge", "https://pandas.pydata.org/docs/user_guide/merging.html"),
    "Pandas Missing values": ("Pandas missing data", "https://pandas.pydata.org/docs/user_guide/missing_data.html"),
    "Pandas Sorting": ("Pandas sorting", "https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.sort_values.html"),
    "Pandas Pivot tables": ("Pandas pivot tables", "https://pandas.pydata.org/docs/user_guide/reshaping.html"),
    "Pandas Apply and map": ("Pandas function application", "https://pandas.pydata.org/docs/user_guide/basics.html#function-application"),
    "Pandas Reading CSV": ("Pandas read_csv", "https://pandas.pydata.org/docs/reference/api/pandas.read_csv.html"),
    "Sql WHERE filtering": ("SQL WHERE", "https://www.postgresql.org/docs/current/tutorial-select.html"),
    "Sql SELECT": ("SQL SELECT", "https://www.postgresql.org/docs/current/tutorial-select.html"),
    "Sql JOINs": ("SQL joins", "https://www.postgresql.org/docs/current/tutorial-join.html"),
    "Sql Aggregate functions": ("SQL aggregate functions", "https://www.postgresql.org/docs/current/functions-aggregate.html"),
    "Sql AVG function": ("PostgreSQL aggregate functions", "https://www.postgresql.org/docs/current/functions-aggregate.html"),
    "Sql GROUP BY": ("SQL GROUP BY", "https://www.postgresql.org/docs/current/tutorial-agg.html"),
    "Sql HAVING": ("SQL HAVING", "https://www.postgresql.org/docs/current/tutorial-agg.html"),
    "Sql Primary keys": ("PostgreSQL constraints", "https://www.postgresql.org/docs/current/ddl-constraints.html"),
    "Sql INSERT": ("SQL INSERT", "https://www.postgresql.org/docs/current/dml-insert.html"),
    "Sql Subqueries": ("SQL subqueries", "https://www.postgresql.org/docs/current/functions-subquery.html"),
    "Machine Learning Supervised learning": ("Scikit-learn supervised learning", "https://scikit-learn.org/stable/supervised_learning.html"),
    "Machine Learning Regression": ("Scikit-learn linear models", "https://scikit-learn.org/stable/modules/linear_model.html"),
    "Machine Learning Classification": ("Scikit-learn classification", "https://scikit-learn.org/stable/supervised_learning.html"),
    "Machine Learning Train/test split": ("Scikit-learn model selection", "https://scikit-learn.org/stable/model_selection.html"),
    "Machine Learning Overfitting": ("Scikit-learn learning curves", "https://scikit-learn.org/stable/modules/learning_curve.html"),
    "Machine Learning Evaluation metrics": ("Scikit-learn metrics", "https://scikit-learn.org/stable/modules/model_evaluation.html"),
    "Machine Learning Features": ("Scikit-learn preprocessing", "https://scikit-learn.org/stable/modules/preprocessing.html"),
    "Machine Learning Clustering": ("Scikit-learn clustering", "https://scikit-learn.org/stable/modules/clustering.html"),
    "Machine Learning Feature scaling": ("Scikit-learn scaling", "https://scikit-learn.org/stable/modules/preprocessing.html"),
    "Machine Learning Predictions": ("Scikit-learn model evaluation", "https://scikit-learn.org/stable/modules/model_evaluation.html"),
}

CONCEPT_EXPLANATIONS = {
    "Variables and data types": "Variables refer to values, and data types describe what operations are valid for those values.",
    "Collections": "Lists are ordered and mutable, while dictionaries map keys to values; choosing the right collection affects access and updates.",
    "Dictionaries": "A dictionary stores key-value pairs and is useful when values should be retrieved by a meaningful key.",
    "Functions": "Functions package reusable behavior behind a name and can receive arguments and return values.",
    "Exception handling": "try/except catches expected runtime errors so a program can respond instead of stopping unexpectedly.",
    "Iteration": "A for loop visits items in an iterable one at a time, making repeated work explicit and readable.",
    "Object-oriented programming": "A class is a blueprint for objects that combines related data and behavior.",
    "Modules": "import loads code from a module so related functionality can be reused without copying it.",
    "Built-in functions": "Built-in functions such as len() are available without importing a module and provide common operations.",
    "Special values": "None represents the absence of a value and is distinct from numeric zero or an empty collection.",
    "Comments": "The # marker begins a Python comment, which documents code and is ignored by the interpreter.",
    "Series and DataFrame": "A Series is one-dimensional; a DataFrame is a two-dimensional labeled table made from aligned Series.",
    "Indexing": "loc selects by labels, while iloc selects by integer positions.",
    "Filtering": "Boolean indexing keeps only rows whose condition evaluates to True.",
    "GroupBy": "groupby divides rows into groups and lets you apply aggregations such as sum, mean, or count.",
    "Merge and join": "merge combines DataFrames using matching keys; it is different from grouping rows for aggregation.",
    "Missing values": "fillna replaces missing values using a chosen value or strategy, while dropna removes affected rows or columns.",
    "Sorting": "sort_values orders rows by one or more columns without changing the meaning of the values.",
    "Pivot tables": "pivot_table summarizes data across row and column dimensions using an aggregation function.",
    "Apply and map": "map applies a function element-wise to a Series, while apply supports broader row, column, or element operations.",
    "Reading CSV": "read_csv parses a CSV file into a DataFrame so its columns can be inspected and transformed.",
    "WHERE filtering": "WHERE filters individual rows before grouping or aggregation.",
    "SELECT": "SELECT specifies the columns and expressions returned from a query.",
    "JOINs": "A JOIN combines rows from related tables using a matching relationship or key.",
    "Aggregate functions": "COUNT, SUM, and AVG summarize multiple rows into a calculated result.",
    "AVG function": "AVG calculates the arithmetic mean of non-null input values in a SQL query.",
    "GROUP BY": "GROUP BY forms groups so aggregate functions can calculate one result per group.",
    "HAVING": "HAVING filters grouped results after aggregation, unlike WHERE which filters rows first.",
    "Primary keys": "A primary key uniquely identifies each row and prevents duplicate identity values.",
    "INSERT": "INSERT adds new rows to a table and supplies values for its columns.",
    "Subqueries": "A subquery is a query nested inside another query and can provide values or rows for the outer query.",
    "Supervised learning": "Supervised learning learns a mapping from labeled examples to predict labels or numeric targets.",
    "Regression": "Regression predicts continuous numeric values, such as a price or temperature.",
    "Classification": "Classification predicts a discrete class, such as spam or not spam.",
    "Train/test split": "A train/test split evaluates a model on held-out examples rather than only on data it saw during training.",
    "Overfitting": "Overfitting happens when a model memorizes training detail and performs poorly on unseen data.",
    "Evaluation metrics": "Metrics quantify model performance; the right metric depends on the task and its costs.",
    "Features": "Features are input variables used by a model to produce a prediction.",
    "Clustering": "Clustering groups similar unlabeled observations without requiring predefined target labels.",
    "Feature scaling": "Scaling puts numeric features on comparable ranges so magnitude does not dominate some algorithms.",
    "Predictions": "A prediction is the model output produced from input features after learning from training data.",
}


def review_details(skill, concept, question, user_answer, correct_answer):
    material_key = f"{skill} {concept}"
    material = next(
        (value for key, value in CONCEPT_MATERIALS.items()
         if "".join(character.lower() for character in key if character.isalnum())
         == "".join(character.lower() for character in material_key if character.isalnum())),
        None,
    )
    explanation = CONCEPT_EXPLANATIONS.get(concept)
    if material is None:
        material = (f"{skill} official learning material", {
            "Python": "https://docs.python.org/3/tutorial/",
            "Pandas": "https://pandas.pydata.org/docs/user_guide/",
            "Sql": "https://www.postgresql.org/docs/current/tutorial-sql.html",
            "Machine Learning": "https://developers.google.com/machine-learning/crash-course",
        }.get(skill, "https://www.khanacademy.org/"))
    if not explanation:
        explanation = f"Review the core {skill} concept and apply it in a small practical exercise."
    material_title, material_url = material
    return explanation, material_title, material_url


def enrich_quiz_rows(skill, quiz_rows):
    """Attach and validate review metadata before a quiz can be displayed."""
    enriched = []
    legacy_concept = " ".join(("Core", "concept"))
    for row in quiz_rows:
        concept = str(row.get("concept", "")).strip()
        if not concept or concept.casefold() in {legacy_concept.casefold(), "unassigned"}:
            raise ValueError(f"Quiz data error: missing explicit concept for {skill}.")
        explanation, material_title, material_url = review_details(
            skill, concept, row["question"], "", row["correct_answer"]
        )
        if not explanation or not material_url:
            raise ValueError(f"Quiz data error: incomplete metadata for {skill} / {concept}.")
        enriched_row = dict(row)
        enriched_row.update({
            "explanation": explanation,
            "material_title": material_title,
            "material_url": material_url,
        })
        enriched.append(enriched_row)
    return enriched

st.set_page_config(page_title="AI-Powered Personalised Learning", page_icon="LP", layout="wide")

if not st.session_state.get("database_initialized"):
    auth_db.init_db()
    st.session_state.database_initialized = True


def apply_ui_theme():
    st.markdown("""
    <style>
        :root {
            --canvas: #0B1120;
            --sidebar: #111827;
            --panel: #172033;
            --panel-raised: #1B2940;
            --line: #29364B;
            --text: #F8FAFC;
            --muted: #94A3B8;
            --accent: #6366F1;
            --accent-soft: #38BDF8;
            --success: #10B981;
        }
        html, body, [class*="css"] { font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
        .stApp, [data-testid="stAppViewContainer"] { background: var(--canvas); color: var(--text); }
        header[data-testid="stHeader"] { background: rgba(11,17,32,.92); }
        header[data-testid="stHeader"] button { color: var(--text) !important; }
        .block-container { max-width: 1440px; padding: 2rem 2.5rem 3.5rem; }
        h1, h2, h3, h4 { color: var(--text); letter-spacing: -.025em; }
        h1 { font-size: clamp(2rem, 3vw, 2.7rem); font-weight: 720; line-height: 1.12; }
        h2 { font-size: 1.45rem; font-weight: 680; }
        h3 { font-size: 1.08rem; font-weight: 650; }
        p, li, label, [data-testid="stMarkdownContainer"] { color: var(--text); }
        [data-testid="stCaptionContainer"] p, .muted, small { color: var(--muted) !important; }
        [data-testid="stSidebar"] { background: var(--sidebar); border-right: 1px solid var(--line); }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 { color: var(--text); font-size: 1.15rem; }
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: var(--muted) !important; }
        [data-testid="stSidebar"] .stRadio label { border: 1px solid transparent; border-radius: 10px; padding: .46rem .7rem; transition: background .15s ease, border-color .15s ease; }
        [data-testid="stSidebar"] .stRadio label:hover { background: #1B2940; }
        [data-testid="stSidebar"] .stRadio label:has(input:checked) { background: rgba(99,102,241,.18); border-color: rgba(129,140,248,.42); }
        [data-testid="stSidebar"] .stRadio label:has(input:checked) p, [data-testid="stSidebar"] .stRadio label:has(input:checked) span { color: #C7D2FE !important; font-weight: 650; }
        [data-testid="stSidebar"] [data-testid="stRadio"] [role="radio"] { display: none; }
        input, textarea, [data-baseweb="select"] > div { color: var(--text) !important; background: var(--panel) !important; border-color: var(--line) !important; }
        [data-baseweb="select"] *, [data-baseweb="select"] span { color: var(--text) !important; }
        [role="listbox"], [role="option"], [data-baseweb="menu"] { color: var(--text) !important; background: var(--panel-raised) !important; border-color: var(--line) !important; }
        [role="option"]:hover, [role="option"][aria-selected="true"] { background: #29364B !important; }
        input:focus, textarea:focus { border-color: var(--accent) !important; box-shadow: 0 0 0 1px var(--accent) !important; }
        .stButton button,
        [data-testid="stFormSubmitButton"] button,
        [data-testid="stLinkButton"] a {
            color: #FFFFFF !important;
            -webkit-text-fill-color: #FFFFFF !important;
            opacity: 1 !important;
            border-radius: 10px;
            font-weight: 700 !important;
            transition: background .15s ease, border-color .15s ease;
        }
        .stButton button *,
        [data-testid="stFormSubmitButton"] button *,
        [data-testid="stLinkButton"] a * {
            color: #FFFFFF !important;
            -webkit-text-fill-color: #FFFFFF !important;
            opacity: 1 !important;
            font-weight: 700 !important;
        }
        .stButton button,
        [data-testid="stLinkButton"] a {
            background: var(--panel-raised) !important;
            border: 1px solid var(--line) !important;
        }
        .stButton button[kind="primary"],
        [data-testid="stFormSubmitButton"] button {
            background: #5E62EF !important;
            border: 1px solid #5E62EF !important;
        }
        .stButton button:not([kind="primary"]):not(:disabled):hover,
        [data-testid="stLinkButton"] a:hover {
            border-color: #64748B !important;
            background: #233149 !important;
        }
        .stButton button[kind="primary"]:not(:disabled):hover,
        [data-testid="stFormSubmitButton"] button:not(:disabled):hover {
            background: #5558E8 !important;
            border-color: #5558E8 !important;
        }
        .stButton button:not(:disabled):active,
        [data-testid="stFormSubmitButton"] button:not(:disabled):active,
        [data-testid="stLinkButton"] a:active {
            border-color: #A5B4FC !important;
        }
        .stButton button:focus-visible,
        [data-testid="stFormSubmitButton"] button:focus-visible,
        [data-testid="stLinkButton"] a:focus-visible {
            outline: 3px solid #A5B4FC !important;
            outline-offset: 2px;
            box-shadow: 0 0 0 2px var(--canvas) !important;
        }
        .stButton button:disabled,
        [data-testid="stFormSubmitButton"] button:disabled {
            color: #CBD5E1 !important;
            -webkit-text-fill-color: #CBD5E1 !important;
            opacity: 1 !important;
            background: #263248 !important;
            border: 1px solid #3B4A61 !important;
            cursor: not-allowed;
        }
        .stButton button:disabled *,
        [data-testid="stFormSubmitButton"] button:disabled * {
            color: #CBD5E1 !important;
            -webkit-text-fill-color: #CBD5E1 !important;
            opacity: 1 !important;
        }
        [data-testid="stVerticalBlockBorderWrapper"] { background: var(--panel); border-color: var(--line) !important; border-radius: 16px !important; }
        [data-testid="stMetric"] { min-height: 116px; padding: 1rem 1.1rem; background: var(--panel); border: 1px solid var(--line); border-radius: 16px; box-shadow: 0 10px 28px rgba(0,0,0,.12); }
        [data-testid="stMetricLabel"] p { color: var(--muted) !important; font-size: .82rem; font-weight: 560; }
        [data-testid="stMetricValue"] { color: var(--text) !important; font-weight: 720; }
        [data-testid="stMetricDelta"] { color: var(--success) !important; }
        [data-testid="stProgressBar"] > div { background: #263248 !important; border-radius: 99px; }
        [data-testid="stProgressBar"] > div > div { background: linear-gradient(90deg, var(--accent), var(--accent-soft)) !important; border-radius: 99px; }
        [data-testid="stDataFrame"], [data-testid="stTable"] { border: 1px solid var(--line); border-radius: 12px; overflow: hidden; }
        [data-testid="stTabs"] button,
        [data-testid="stTabs"] button * {
            color: #DCE7F5 !important;
            -webkit-text-fill-color: #DCE7F5 !important;
            opacity: 1 !important;
            font-weight: 600 !important;
        }
        [data-testid="stTabs"] button[aria-selected="true"],
        [data-testid="stTabs"] button[aria-selected="true"] * {
            color: #FFFFFF !important;
            -webkit-text-fill-color: #FFFFFF !important;
        }
        [data-testid="stTabs"] button:focus-visible {
            outline: 3px solid #A5B4FC !important;
            outline-offset: 2px;
        }
        [data-testid="stAlert"] { border-radius: 12px; }
        .page-kicker { color: #A5B4FC; font-size: .72rem; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; margin-bottom: .45rem; }
        .page-kicker.workspace-heading {
            color: #EAF2FF !important;
            -webkit-text-fill-color: #EAF2FF !important;
            opacity: 1 !important;
            font-size: .82rem;
            font-weight: 700;
            background: none !important;
            background-clip: border-box !important;
            -webkit-background-clip: border-box !important;
            text-shadow: none !important;
            text-decoration: none !important;
            border: 0 !important;
            animation: none !important;
        }
        .page-kicker.workspace-heading::before,
        .page-kicker.workspace-heading::after {
            content: none !important;
            display: none !important;
        }
        .page-subtitle { color: var(--muted) !important; max-width: 780px; line-height: 1.65; margin-top: -.25rem; }
        .hero-panel { background: linear-gradient(115deg, #172033 0%, #1B2940 64%, #1D3150 100%); border: 1px solid #2B3A54; border-radius: 20px; padding: 1.65rem 1.8rem; margin: .4rem 0 1.35rem; box-shadow: 0 18px 40px rgba(0,0,0,.18); }
        .hero-panel p { color: #CBD5E1 !important; max-width: 720px; margin-bottom: .2rem; }
        .section-label { color: #A5B4FC; font-size: .72rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; margin: .5rem 0 .55rem; }
        .topic-card { border: 1px solid var(--line); border-radius: 15px; background: var(--panel); padding: 1rem 1.1rem; margin: .45rem 0; }
        .topic-card.target { border-left: 3px solid var(--accent); }
        .topic-card.prerequisite { border-left: 3px solid var(--accent-soft); }
        .topic-meta { color: var(--muted); font-size: .84rem; line-height: 1.6; }
        .status-chip { display: inline-block; border: 1px solid #3B4A61; background: #202D42; color: #CBD5E1; border-radius: 99px; padding: .18rem .55rem; font-size: .72rem; font-weight: 650; }
        .status-chip.known, .status-chip.complete { color: #6EE7B7; border-color: #17684F; background: rgba(16,185,129,.12); }
        .status-chip.current { color: #BAE6FD; border-color: #165B78; background: rgba(56,189,248,.12); }
        .status-chip.limited { color: #FCD34D; border-color: #775B1A; background: rgba(245,158,11,.10); }
        .course-title { color: var(--text); font-size: 1rem; font-weight: 660; line-height: 1.4; }
        .course-meta { color: var(--muted); font-size: .82rem; line-height: 1.6; }
        .auth-hero { background: linear-gradient(125deg, #172033, #1B2940); border: 1px solid #2B3A54; border-radius: 18px; padding: 1.5rem 1.7rem; margin-bottom: 1.2rem; }
        .auth-hero h1 { color: var(--text) !important; }
        .auth-hero p { color: #CBD5E1 !important; }
        .profile-mini { background: var(--panel); border: 1px solid var(--line); border-radius: 13px; padding: .8rem; margin-top: 1rem; }
        .avatar { display: inline-flex; align-items: center; justify-content: center; width: 32px; height: 32px; border-radius: 50%; background: var(--accent); color: #fff !important; font-weight: 700; margin-right: .5rem; }
        @media (max-width: 800px) { .block-container { padding: 1.4rem 1rem 2.4rem; } .hero-panel { padding: 1.2rem; } }
        @media (max-width: 520px) { .block-container { padding: 1rem .7rem 2rem; } h1 { font-size: 1.8rem; } [data-testid="stMetric"] { min-height: 96px; padding: .75rem; } }
    </style>
    """, unsafe_allow_html=True)


apply_ui_theme()


@st.cache_data
def read_csv(path):
    if not Path(path).exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_resource
def rag_index_and_chunks():
    import faiss
    index = faiss.read_index(str(INDEX_PATH))
    with CHUNKS_PATH.open("rb") as handle:
        chunks = pickle.load(handle)
    return index, chunks


@st.cache_resource
def rag_embedding_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2")


def rag_search(query, user):
    try:
        index, chunks = rag_index_and_chunks()
        model = rag_embedding_model()
        context = f"Career goal: {user['career_goal']}. Current skills: {user['current_skills']}. Interests: {user['interests']}. Question: {query}"
        vector = model.encode([context], convert_to_numpy=True).astype("float32")
        distances, indices = index.search(vector, 4)
        results = [{"score": float(score), "content": chunks[index]["content"], "source": chunks[index].get("source", "knowledge base")} for score, index in zip(distances[0], indices[0]) if 0 <= index < len(chunks) and str(chunks[index].get("content", "")).strip()]
        return results
    except Exception as error:
        return [{"error": f"RAG assets are unavailable: {error}"}]


def grounded_answer(question, results, path, user):
    """Generate only from retrieved context and the current user's path."""
    if not results:
        return "I couldn't find relevant information in the knowledge base for this question."
    if "error" in results[0]:
        return results[0]["error"]
    remaining = path[path["progress_status"] != "Completed"] if not path.empty and "progress_status" in path else path
    path_context = remaining[[column for column in ("sequence", "skill", "skill_category", "course_name", "course_status", "progress_status") if column in remaining]].to_dict("records") if not remaining.empty else []
    retrieved_context = "\n\n".join(result["content"] for result in results)
    prompt = f"""User Question:\n{question}\n\nRetrieved Context:\n{retrieved_context}\n\nUser Learning Path:\n{path_context}\n\nInstructions:\n- Answer using the retrieved context and the user's learning path.\n- Do not invent information.\n- Keep the answer relevant and concise.\n- If the retrieved context does not contain the answer, say that the information was not found.\n- For learning-order questions, use the first incomplete path step and its prerequisite order, not unrelated skills."""
    try:
        secret_config = st.secrets.get("rag", {})
        api_key = secret_config.get("api_key", "")
        model_name = secret_config.get("model", "gpt-4o-mini")
    except Exception:
        api_key, model_name = "", "gpt-4o-mini"
    if api_key:
        try:
            from openai import OpenAI
            response = OpenAI(api_key=api_key, timeout=15.0, max_retries=0).chat.completions.create(model=model_name, messages=[{"role": "user", "content": prompt}], temperature=0.1)
            return response.choices[0].message.content.strip()
        except Exception as error:
            return f"The grounded language model could not answer this question: {error}"
    is_learning_path_question = any(keyword in question.casefold() for keyword in ("learn", "learning", "skill", "course", "path", "next", "start", "career"))
    if path_context and is_learning_path_question:
        next_step = path_context[0]
        return f"Your next incomplete learning step is **{next_step['skill']}**. The knowledge base context supports this path position, but no language-model API key is configured for a synthesized explanation."
    return "I couldn't find relevant information in the knowledge base for this question."

def auth_page():
    st.markdown('<div class="auth-hero"><div class="eyebrow">AI LEARNING PATH</div><h1>AI-Powered Personalised Learning</h1><p>Build your personalised learning journey with AI-powered skill analysis, courses, quizzes and guidance.</p></div>', unsafe_allow_html=True)

    # Get reset token from email link
    url_reset_token = st.query_params.get("reset_token", "")

    # ---------------------------------------------------------
    # PASSWORD RESET PAGE
    # ---------------------------------------------------------
    if url_reset_token:
        st.subheader("Reset your password")
        st.info("Create a new password for your account.")

        new_password = st.text_input(
            "New password",
            type="password",
            key="reset_password"
        )

        confirm_reset = st.text_input(
            "Confirm new password",
            type="password",
            key="reset_password_confirm"
        )

        if st.button(
            "Reset password",
            type="primary",
            key="reset_password_button"
        ):
            if not new_password:
                st.error("Please enter a new password.")

            elif len(new_password) < 8:
                st.error("Password must be at least 8 characters.")

            elif new_password != confirm_reset:
                st.error("Passwords do not match.")

            else:
                try:
                    auth_db.reset_password(
                        url_reset_token,
                        new_password
                    )

                    st.query_params.clear()

                    st.success(
                        "Password reset successfully. You can now log in."
                    )

                except ValueError:
                    st.error(
                        "The reset link is invalid or has expired."
                    )

        return

    # ---------------------------------------------------------
    # LOGIN / CREATE ACCOUNT
    # ---------------------------------------------------------
    login_tab, register_tab = st.tabs(
        ["Login", "Create account"]
    )

    # =========================================================
    # LOGIN TAB
    # =========================================================
    with login_tab:

        identifier = st.text_input(
            "Username or email",
            key="login_identifier"
        )

        password = st.text_input(
            "Password",
            type="password",
            key="login_password"
        )

        if st.button("Login", type="primary", key="login_button"):

            user = auth_db.authenticate(
                identifier,
                password
            )

            if user:
                st.session_state.user_id = user["id"]
                st.session_state.user_record = dict(user)
                st.rerun()

            else:
                st.error(
                    "Invalid username/email or password."
                )

        # -----------------------------------------------------
        # FORGOT PASSWORD
        # -----------------------------------------------------
        with st.expander("Forgot Password?"):

            reset_identifier = st.text_input(
                "Username or email",
                key="reset_identifier"
            )

            if st.button(
                "Send reset email",
                key="generate_reset"
            ):

                try:
                    auth_db.request_password_reset(
                        reset_identifier
                    )

                    st.success(
                        "If the account exists, password reset "
                        "instructions have been sent to the "
                        "registered email address."
                    )

                except (ValueError, RuntimeError) as exc:
                    st.error(str(exc))

    # =========================================================
    # CREATE ACCOUNT TAB
    # =========================================================
    with register_tab:

        with st.form("register_form"):

            full_name = st.text_input(
                "Full name"
            )

            username = st.text_input(
                "Username"
            )

            email = st.text_input(
                "Email"
            )

            password = st.text_input(
                "Password",
                type="password"
            )

            confirm = st.text_input(
                "Confirm password",
                type="password"
            )

            career = st.text_input(
                "Career goal",
                placeholder="Data Scientist"
            )

            interests = st.text_input(
                "Areas of interest",
                placeholder="Python, SQL, Machine Learning"
            )

            skills = st.text_input(
                "Current skills",
                placeholder="Python"
            )

            level = st.selectbox(
                "Preferred learning level",
                [
                    "Beginner",
                    "Intermediate",
                    "Advanced"
                ]
            )

            preferred_domain = st.selectbox(
                "Preferred learning domain",
                SUPPORTED_DOMAINS,
                index=None,
                placeholder="Choose your learning domain",
            )

            submitted = st.form_submit_button(
                "Create account",
                type="primary"
            )

        if submitted:

            if not full_name:
                st.error("Please enter your full name.")

            elif not username:
                st.error("Please enter a username.")

            elif not email:
                st.error("Please enter your email.")

            elif not password:
                st.error("Please enter a password.")

            elif len(password) < 8:
                st.error(
                    "Password must be at least 8 characters."
                )

            elif password != confirm:
                st.error(
                    "Passwords do not match."
                )

            else:

                try:

                    user_id = auth_db.register_user(
                        full_name,
                        username,
                        email,
                        password,
                        career,
                        interests,
                        skills,
                        level,
                        preferred_domain,
                    )

                    new_user = auth_db.get_user(user_id)

                    ranked = read_csv(RANKED_PATH)

                    auth_db.save_personalization(
                        user_id,
                        new_user,
                        ranked,
                        auth_db.build_user_path(
                            new_user,
                            ranked
                        )
                    )

                    st.success(
                        "Account created successfully. "
                        "You can now log in."
                    )

                except ValueError as error:
                    st.error(str(error))

def sample_dashboard():
    profile = read_csv(PROFILE_PATH)
    path = read_csv(FINAL_PATH)
    gaps = read_csv(GAPS_PATH)
    courses = read_csv(COURSES_PATH)
    return profile.iloc[0].to_dict(), path, gaps, courses


def user_dashboard(user):
    data_key = f"user_data:{user['id']}"
    data = st.session_state.get(data_key)
    if data is None:
        data = auth_db.user_data(user["id"])
        st.session_state[data_key] = data
    path = pd.DataFrame(data["learning_path"])
    gaps = pd.DataFrame(data["skill_gaps"])
    courses = pd.DataFrame(data["course_recommendations"])
    completed_skills = path.loc[path.get("progress_status", pd.Series(dtype=str)) == "Completed", "skill"].tolist() if not path.empty else []
    completed_count = int((path["progress_status"] == "Completed").sum()) if "progress_status" in path else 0
    profile = {"Student ID": user["username"], "Student": user["full_name"], "Career Goal": user["career_goal"], "Interests": user["interests"], "Current Skills": user["current_skills"], "Completed Skills": ", ".join(completed_skills) or "None yet", "Learning Progress": f"{completed_count}/{len(path)}"}
    return profile, path, gaps, courses, data


def invalidate_user_data(user_id):
    st.session_state.pop(f"user_data:{user_id}", None)


def card_value(value, fallback="Not specified"):
    text = str(value).strip() if value is not None else ""
    return text if text and text.casefold() not in {"nan", "none"} else fallback


def format_course_rating(value):
    rating = pd.to_numeric(value, errors="coerce")
    return f"{rating:.1f}" if pd.notna(rating) else card_value(value, "")


def format_review_count(value):
    review_count = pd.to_numeric(value, errors="coerce")
    return f"{int(review_count):,}" if pd.notna(review_count) else card_value(value, "")


def format_course_name(value):
    title = card_value(value, "Course").title()
    for source, display in (
        ("Aws", "AWS"),
        ("Ai ", "AI "),
        ("Ml", "ML"),
        ("Nlp", "NLP"),
        ("Sql", "SQL"),
        ("Api", "API"),
        ("Tensorflow", "TensorFlow"),
        ("Pytorch", "PyTorch"),
        ("Javascript", "JavaScript"),
        ("Mysql", "MySQL"),
    ):
        title = title.replace(source, display)
    return title


def valid_course_url(value):
    url = str(value or "").strip()
    return url if url.startswith(("https://", "http://")) else ""


def related_resources(skill):
    normalized_skill = str(skill).strip().casefold()
    resources = []
    for course in getattr(auth_db, "CURATED_COURSES", []):
        if str(course[2]).strip().casefold() == normalized_skill and valid_course_url(course[8]):
            resources.append({"title": course[1], "provider": course[3], "url": course[8], "description": course[9]})
    return resources


def render_card(title, body, meta="", status="", card_class="info-card"):
    status_class = " priority" if str(status).casefold() in {"high", "gap", "recommended"} else " progress" if "progress" in str(status).casefold() else ""
    status_html = f'<span class="status-pill{status_class}">{status}</span>' if status else ""
    meta_html = f'<div class="card-meta">{meta}</div>' if meta else ""
    st.markdown(
        f'<div class="{card_class}"><div class="card-title">{title}</div>{status_html}{meta_html}{body}</div>',
        unsafe_allow_html=True,
    )


@st.cache_resource
def educational_recommendation_data():
    return load_recommendation_data(REPOSITORY_ROOT / "data")


def education_state_key(user, suffix):
    return f"educational_{suffix}:{user['id']}"


def format_target_domain(value):
    acronyms = {"ai": "AI", "ml": "ML"}
    lowercase_words = {"and", "for", "of"}
    return " ".join(
        acronyms.get(
            word.casefold(),
            word.casefold() if word.casefold() in lowercase_words else word.capitalize(),
        )
        for word in str(value).split()
    )


def render_educational_profile_form(user):
    data = educational_recommendation_data()
    target_domain = str(user.get("preferred_domain") or "").strip()
    try:
        domain_topics = set(domain_topic_ids(target_domain, data))
    except ValueError:
        st.error(
            "This account does not have a registered learning domain. "
            "The domain could not be migrated from its existing career goal."
        )
        return
    topic_options = {
        f"{topic['topic_name']} ({topic['topic_id']})": str(topic["topic_id"])
        for topic in data.topics
    }
    domain_topic_options = {
        label: topic_id
        for label, topic_id in topic_options.items()
        if topic_id in domain_topics
    }
    branches = sorted(data.branches, key=lambda row: row["academic_branch"])
    levels = sorted({str(profile["current_level"]) for profile in data.profiles})
    modes = sorted({str(profile["preferred_learning_mode"]) for profile in data.profiles})
    career_goal = str(user.get("career_goal") or "").strip()
    preferred_level = str(user.get("preferred_level") or "").strip().casefold()
    level_index = next(
        (index for index, value in enumerate(levels) if value.casefold() == preferred_level),
        None,
    )

    st.markdown("### Configure your learning profile")
    st.caption("Your profile and graph-path progress are kept in this Streamlit session. Existing account progress remains stored in the account database.")

    with st.form(education_state_key(user, "profile_form")):
        profile_columns = st.columns(2)
        with profile_columns[0]:
            st.markdown('<div class="section-label">Academic background</div>', unsafe_allow_html=True)
            branch_name = st.selectbox(
                "Academic branch",
                [row["academic_branch"] for row in branches],
                index=None,
                placeholder="Choose an academic branch",
            )
            st.info(f"Registered domain: {format_target_domain(target_domain)}")
            current_level = st.selectbox(
                "Current learning level",
                levels,
                index=level_index,
                placeholder="Choose your current level",
            )
            st.markdown('<div class="section-label">Technical skills</div>', unsafe_allow_html=True)
            known_topic_labels = st.multiselect("Topics you already know", list(topic_options))
            target_topic_labels = st.multiselect(
                "Topics you want to learn in your registered domain",
                list(domain_topic_options),
            )
        with profile_columns[1]:
            st.markdown('<div class="section-label">Learning preferences</div>', unsafe_allow_html=True)
            learning_goal = st.text_input(
                "Learning goal",
                value=career_goal,
                placeholder="Prepare for a data analyst role",
            )
            learning_interests = st.text_input(
                "Interests",
                value=str(user.get("interests") or "").strip(),
                placeholder="Data visualization, practical projects",
            )
            learning_mode = st.selectbox(
                "Preferred learning mode",
                modes,
                index=None,
                placeholder="Choose a learning mode",
            )
            weekly_hours = st.slider("Study hours available each week", min_value=1, max_value=40, value=5)
        submitted = st.form_submit_button("Generate learning path", type="primary")

    if submitted:
        if not all((branch_name, current_level, learning_mode)):
            st.error("Choose an academic branch, learning level, and learning mode.")
            return
        branch = next(row for row in branches if row["academic_branch"] == branch_name)
        learner = {
            "learner_id": "streamlit_learner",
            "academic_branch": branch_name,
            "branch_id": branch["branch_id"],
            "target_domain": target_domain,
            "current_level": current_level,
            "known_skills": [
                skill.strip()
                for skill in str(user.get("current_skills") or "").split(",")
                if skill.strip()
            ],
            "known_topic_ids": [topic_options[label] for label in known_topic_labels],
            "target_topic_ids": [
                domain_topic_options[label] for label in target_topic_labels
            ],
            "learning_goal": learning_goal.strip(),
            "learning_interests": learning_interests.strip(),
            "preferred_learning_mode": learning_mode,
            "available_hours_per_week": weekly_hours,
            "data_type": "user-provided",
        }
        try:
            recommendation = build_learning_path(learner, data)
        except ValueError as error:
            st.error(str(error))
        else:
            st.session_state[education_state_key(user, "profile")] = learner
            st.session_state[education_state_key(user, "result")] = recommendation
            st.session_state.setdefault(education_state_key(user, "topic_progress"), {})
            st.success("Your learning profile is ready. Open Learning Path to review your topic journey.")


def render_educational_learning_path(user):
    data = educational_recommendation_data()
    topic_by_id = {str(topic["topic_id"]): topic for topic in data.topics}
    learner = st.session_state.get(education_state_key(user, "profile"))
    recommendation = st.session_state.get(education_state_key(user, "result"))
    if learner is None or recommendation is None:
        st.info("Complete your learning profile to generate a Knowledge Graph learning path.")
        return

    progress_key = education_state_key(user, "topic_progress")
    topic_progress = st.session_state.setdefault(progress_key, {})
    for step in recommendation["recommendations"]:
        widget_key = f"education_status_{user['id']}_{step['topic_id']}"
        if widget_key in st.session_state:
            topic_progress[step["topic_id"]] = st.session_state[widget_key]
    known_topics = set(recommendation["known_topic_ids"])
    target_topics = set(recommendation["target_topic_ids"])
    positions = {
        step["topic_id"]: step["sequence"]
        for step in recommendation["recommendations"]
    }
    completed_count = sum(
        topic_progress.get(topic["topic_id"], "Not started") == "Completed"
        for topic in recommendation["recommendations"]
    )
    remaining_hours = sum(
        topic["estimated_hours"]
        for topic in recommendation["recommendations"]
        if topic_progress.get(topic["topic_id"], "Not started") != "Completed"
    )
    course_count = sum(len(topic["courses"]) for topic in recommendation["recommendations"])
    duration = (
        f"{remaining_hours / learner['available_hours_per_week']:.1f} weeks"
        if learner["available_hours_per_week"] > 0
        else "Not estimated"
    )
    metric_columns = st.columns(4)
    metric_columns[0].metric("Topics to complete", len(recommendation["recommendations"]))
    metric_columns[1].metric("Mapped course options", course_count)
    metric_columns[2].metric("Hours remaining", f"{remaining_hours:.1f}")
    metric_columns[3].metric("Estimated time remaining", duration)
    st.progress(
        completed_count / len(recommendation["recommendations"])
        if recommendation["recommendations"] else 1.0,
        text=f"{completed_count} of {len(recommendation['recommendations'])} topics completed",
    )

    st.markdown("#### Learner context")
    st.caption(
        f"{learner['academic_branch']} · {format_target_domain(learner['target_domain'])} · "
        f"{learner['current_level']} · {learner['available_hours_per_week']} hours/week"
    )
    st.caption(
        f"Goal: {learner['learning_goal'] or 'Not specified'} · "
        f"Mode: {learner['preferred_learning_mode']}"
    )
    if known_topics:
        st.markdown("#### Topics already known")
        st.write(", ".join(
            f"{topic_by_id[topic_id]['topic_name']} ({topic_id})"
            for topic_id in recommendation["known_topic_ids"]
        ))

    st.markdown("#### Your learning journey")
    st.caption("Prerequisites appear before target topics. Completion statuses are recorded only when you change them.")
    if recommendation["unmapped_target_skills"]:
        st.warning(
            "Some requested target skills are not in the existing career-topic mapping: "
            + ", ".join(recommendation["unmapped_target_skills"])
        )
    if not recommendation["recommendations"]:
        st.success("All selected target topics are already known.")
    for topic in recommendation["recommendations"]:
        prerequisites = []
        for prerequisite_id in topic["prerequisite_topic_ids"]:
            prerequisite_name = topic_by_id[prerequisite_id]["topic_name"]
            if prerequisite_id in known_topics:
                state = "already known"
            elif prerequisite_id in positions:
                state = f"step {positions[prerequisite_id]}"
            else:
                state = "satisfied"
            prerequisites.append(f"{prerequisite_name} ({state})")
        topic_id = topic["topic_id"]
        current_status = topic_progress.get(topic_id, "Not started")
        topic_kind = "Target topic" if topic_id in target_topics else "Prerequisite"
        course_total = len(topic["courses"])
        availability = "No courses" if not course_total else "Limited courses" if course_total == 1 else f"{course_total} courses"
        with st.container(border=True):
            heading_columns = st.columns([0.76, 0.24])
            with heading_columns[0]:
                st.markdown(f"**{topic['sequence']:02d} · {topic['topic_name']}**")
                st.caption(
                    f"{topic_id} · {topic_kind} · {topic['difficulty']} · "
                    f"{topic['estimated_hours']:g} hours · {availability}"
                )
                st.write(
                    "Prerequisites: " + (", ".join(prerequisites) if prerequisites else "None")
                )
            with heading_columns[1]:
                status_index = ["Not started", "In progress", "Completed"].index(current_status)
                selected_status = st.selectbox(
                    "Completion status",
                    ["Not started", "In progress", "Completed"],
                    index=status_index,
                    key=f"education_status_{user['id']}_{topic_id}",
                )
                if selected_status != current_status:
                    topic_progress[topic_id] = selected_status
            if not topic["courses"]:
                st.info("No mapped course is available. This topic remains in the prerequisite-ordered path.")
            elif course_total <= 1:
                st.markdown('<span class="status-chip limited">Limited mapped options</span>', unsafe_allow_html=True)
            with st.expander(f"Course options · {course_total}"):
                for rank, course in enumerate(topic["courses"], start=1):
                    st.markdown(f"**{rank}. {format_course_name(course['name'])}**")
                    details = [
                        str(course.get("provider", "")).strip(),
                        str(course.get("institution", "")).strip(),
                    ]
                    details = list(dict.fromkeys(value for value in details if value))
                    rating = format_course_rating(course.get("average_rating"))
                    reviews = format_review_count(course.get("review_count"))
                    if rating:
                        details.append(f"Rating {rating}")
                    if reviews:
                        details.append(f"{reviews} reviews")
                    details.extend(
                        value
                        for value in (
                            f"Difficulty: {course['difficulty']}"
                            if course.get("difficulty") else "",
                            f"Duration: {course['estimated_duration']}"
                            if course.get("estimated_duration") else "",
                            f"Cost: {course['cost']}"
                            if course.get("cost") else "",
                            f"Skills: {course['skills_covered']}"
                            if course.get("skills_covered") else "",
                            course.get("mapping_method", ""),
                            course.get("provenance", ""),
                        )
                        if value and value != course.get("course_url", "")
                    )
                    st.caption(" · ".join(details))
                    course_url = valid_course_url(course.get("course_url"))
                    if course_url:
                        st.link_button(
                            f"Open course · {topic_id} · {rank}",
                            course_url,
                        )


def render_page_header(section, title, description):
    st.markdown(f'<div class="page-kicker">{section}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<p class="page-subtitle">{description}</p>', unsafe_allow_html=True)


def render_overview(user, profile, path, courses, data, dynamic):
    render_page_header(
        "Learning workspace",
        "A clearer path to your next skill",
        "Your learning activity, recommendations, and next steps in one place.",
    )
    education_profile = st.session_state.get(education_state_key(user, "profile"), {})
    target_domain = (
        education_profile.get("target_domain")
        or profile.get("Career Goal")
        or user.get("career_goal")
    )
    learning_goal = education_profile.get("learning_goal") or user.get("career_goal")
    with st.container(border=True):
        st.markdown('<div class="page-kicker workspace-heading">YOUR LEARNING WORKSPACE</div>', unsafe_allow_html=True)
        st.subheader(f"Welcome back, {user['full_name']}")
        st.write(f"Your current target is **{format_target_domain(card_value(target_domain))}**.")
        st.caption(f"Learning goal: {card_value(learning_goal)}")

    education_result = st.session_state.get(education_state_key(user, "result"))
    graph_data = educational_recommendation_data()
    topic_total = len(graph_data.topics)
    if education_result:
        recommended_course_count = sum(
            len(item["courses"]) for item in education_result["recommendations"]
        )
        total_hours = f"{education_result['total_learning_hours']:.1f}"
        progress_state = st.session_state.setdefault(
            education_state_key(user, "topic_progress"), {}
        )
        completed_topics = sum(
            progress_state.get(item["topic_id"], "Not started") == "Completed"
            for item in education_result["recommendations"]
        )
        path_completion = (
            f"{completed_topics / len(education_result['recommendations']) * 100:.0f}%"
            if education_result["recommendations"] else "100%"
        )
    else:
        recommended_course_count = (
            int(courses["course_id"].nunique())
            if not courses.empty and "course_id" in courses
            else len(courses)
        )
        total_hours = "--"
        completed_topics = 0
        path_completion = (
            f"{int((path['progress_status'] == 'Completed').sum()) / len(path) * 100:.0f}%"
            if dynamic and not path.empty and "progress_status" in path else "--"
        )
    metrics = st.columns(4)
    metrics[0].metric("Knowledge Graph topics", topic_total)
    metrics[1].metric("Recommended courses", recommended_course_count)
    metrics[2].metric("Estimated learning hours", total_hours)
    metrics[3].metric("Learning path completion", path_completion)

    summary_columns = st.columns([1, 1.4])
    with summary_columns[0]:
        st.markdown("#### Your profile")
        st.write(f"**Target domain**  \n{format_target_domain(card_value(target_domain))}")
        st.write(f"**Learning goal**  \n{card_value(learning_goal)}")
        st.write(
            f"**Weekly availability**  \n"
            f"{education_profile.get('available_hours_per_week', 'Not set')} hours"
            if education_profile else "**Weekly availability**  \nSet this in My Learning Profile"
        )
    with summary_columns[1]:
        st.markdown("#### Next in your learning path")
        if education_result and education_result["recommendations"]:
            for topic in education_result["recommendations"][:4]:
                st.write(
                    f"{topic['sequence']:02d} · **{topic['topic_name']}** — "
                    f"{topic['difficulty']}, {topic['estimated_hours']:g} hours"
                )
        elif dynamic and not path.empty:
            for _, step in path.head(4).iterrows():
                st.write(f"{int(step['sequence']):02d} · **{step['skill']}**")
        else:
            st.info("Configure your profile to generate a personalized learning path.")
    if dynamic and not path.empty and "progress_status" in path:
        complete = int((path["progress_status"] == "Completed").sum())
        st.progress(complete / len(path), text=f"{complete} of {len(path)} account learning steps complete")


def render_profile_page(user, profile):
    render_page_header(
        "Learner profile",
        "My Learning Profile",
        "Review your account profile and configure the inputs for the Knowledge Graph learning path.",
    )
    profile_columns = st.columns([1, 1.2])
    with profile_columns[0]:
        st.markdown("#### Account details")
        st.write(f"**Name:** {card_value(user.get('full_name'))}")
        st.write(f"**Email:** {card_value(user.get('email'))}")
        st.write(f"**Career goal:** {card_value(user.get('career_goal'))}")
        registered_domain = user.get("preferred_domain")
        st.write(
            "**Registered learning domain:** "
            + (
                format_target_domain(registered_domain)
                if registered_domain else "Not set"
            )
        )
        st.write(f"**Current skills:** {card_value(user.get('current_skills'))}")
        st.write(f"**Interests:** {card_value(user.get('interests'))}")
        st.write(f"**Preferred level:** {card_value(user.get('preferred_level'))}")
        intelligence = [
            column for column in (
                "Linguistic", "Musical", "Bodily", "Logical Mathematical",
                "Spatial Visualization", "Interpersonal", "Intrapersonal", "Naturalist",
            ) if column in profile
        ]
        if intelligence:
            st.markdown("#### Learning strengths")
            st.bar_chart(
                pd.DataFrame({
                    "Learning strength": intelligence,
                    "Score": [profile[column] for column in intelligence],
                }).set_index("Learning strength"),
                horizontal=True,
            )
    with profile_columns[1]:
        with st.container(border=True):
            render_educational_profile_form(user)


def render_account_learning_path(user, path, dynamic):
    if dynamic and not path.empty:
        st.caption("This account learning path retains its existing database-backed progress.")
        for _, step in path.iterrows():
            status_options = ["Not Started", "In Progress", "Completed"]
            current_status = step.get("progress_status", "Not Started")
            with st.container(border=True):
                st.markdown(f"**{int(step['sequence']):02d} · {step['skill']}**")
                st.caption(
                    f"{card_value(step.get('stage', step.get('skill_category', 'Learning stage')))}"
                    f" · Priority: {card_value(step.get('priority', 'Recommended'))}"
                )
                linked_course = str(step.get("course_name", "") or "").strip()
                st.write(f"Recommended course: {linked_course}" if linked_course else "No course linked")
                course_url = valid_course_url(step.get("course_url"))
                if course_url:
                    st.link_button("Open course", course_url)
                status = st.selectbox(
                    "Completion status",
                    status_options,
                    index=status_options.index(current_status) if current_status in status_options else 0,
                    key=f"account_path_status_{user['id']}_{step['id']}",
                )
            if status != step["progress_status"]:
                auth_db.update_progress(user["id"], step["id"], status)
                invalidate_user_data(user["id"])
                st.rerun()
    elif not path.empty:
        st.dataframe(path, width="stretch", hide_index=True)
    else:
        st.info("No account learning path is available yet.")


def render_course_cards(rows, user_id, key_prefix, limit=6):
    if not rows:
        st.info("No course records match these filters.")
        return
    columns = st.columns(2)
    for index, course in enumerate(rows[:limit]):
        with columns[index % 2]:
            with st.container(border=True):
                st.markdown(
                    f"**{format_course_name(course.get('name', course.get('course_name', 'Course')))}**"
                )
                metadata = [
                    course.get("institution", course.get("provider", "")),
                    course.get("topic_name", course.get("topic", course.get("skill", ""))),
                ]
                rating = format_course_rating(
                    course.get("average_rating", course.get("rating"))
                )
                reviews = format_review_count(course.get("review_count"))
                difficulty = card_value(course.get("difficulty", course.get("level")), "")
                hours = card_value(course.get("estimated_hours"), "")
                if rating:
                    metadata.append(f"Rating {rating}")
                if reviews:
                    metadata.append(f"{reviews} reviews")
                if difficulty:
                    metadata.append(difficulty)
                if hours:
                    metadata.append(f"{hours} hours")
                st.caption(" · ".join(value for value in metadata if value))
                provenance = course.get("provenance", "")
                mapping_method = course.get("mapping_method", "")
                if provenance or mapping_method:
                    st.caption("Mapping: " + " · ".join(value for value in (mapping_method, provenance) if value))
                description = course.get("description", "")
                if description:
                    st.write(description)
                course_url = valid_course_url(course.get("course_url"))
                if course_url:
                    st.link_button(
                        f"Open course · {key_prefix} · {index + 1}",
                        course_url,
                    )


def render_educational_courses(user):
    data = educational_recommendation_data()
    recommendation = st.session_state.get(education_state_key(user, "result"))
    if recommendation:
        rows = [
            {**course, "topic_name": topic["topic_name"]}
            for topic in recommendation["recommendations"]
            for course in topic["courses"]
        ]
        st.caption("Course options for your generated path, sourced from the expanded educational mapping.")
    else:
        rows = list(data.mapped_courses)
        st.caption("Browse the expanded educational course-topic mapping. No course URLs are available in this export.")
    courses = pd.DataFrame(rows)
    if courses.empty:
        st.info("Generate a learning path or inspect the course mapping after choosing a topic.")
        return
    filter_columns = st.columns([1.2, 1, 1])
    topic_values = ["All topics"] + sorted(courses["topic_name"].dropna().unique().tolist())
    with filter_columns[0]:
        selected_topic = st.selectbox("Topic", topic_values, key=f"course_topic_{user['id']}")
    with filter_columns[1]:
        sort_by = st.selectbox("Sort courses by", ["Rating", "Review count", "Course name"], key=f"course_sort_{user['id']}")
    with filter_columns[2]:
        minimum_rating = st.slider("Minimum rating", 0.0, 5.0, 0.0, 0.1, key=f"course_rating_{user['id']}")
    if selected_topic != "All topics":
        courses = courses[courses["topic_name"] == selected_topic]
    ratings = pd.to_numeric(courses.get("average_rating", pd.Series(dtype=float)), errors="coerce")
    if minimum_rating:
        courses = courses.loc[ratings >= minimum_rating]
    if sort_by == "Rating":
        courses = courses.assign(_sort_rating=pd.to_numeric(courses["average_rating"], errors="coerce")).sort_values(
            ["_sort_rating", "review_count"], ascending=[False, False], na_position="last"
        )
    elif sort_by == "Review count":
        courses = courses.assign(_sort_reviews=pd.to_numeric(courses["review_count"], errors="coerce")).sort_values(
            "_sort_reviews", ascending=False, na_position="last"
        )
    else:
        courses = courses.sort_values("name", key=lambda values: values.str.casefold())
    st.caption(f"{len(courses)} mapped course-topic records")
    render_course_cards(courses.head(6).to_dict("records"), user["id"], "mapped_course")
    with st.expander("View all filtered course records"):
        display_columns = [
            column for column in (
                "name", "institution", "topic_id", "topic_name", "average_rating",
                "review_count", "difficulty", "estimated_hours", "provenance",
            ) if column in courses
        ]
        st.dataframe(courses[display_columns], width="stretch", hide_index=True)


def render_legacy_courses(user, courses, path, dynamic):
    if courses.empty:
        st.info("No existing account course recommendations are available.")
        return
    available = courses.copy()
    if "course_url" in available:
        available["display_url"] = available["course_url"].map(valid_course_url)
    columns = st.columns(2)
    for index, (_, course) in enumerate(available.head(8).iterrows()):
        with columns[index % 2]:
            with st.container(border=True):
                st.markdown(f"**{card_value(course.get('course_name'), 'Recommended course')}**")
                st.caption(
                    " · ".join(value for value in (
                        card_value(course.get("provider"), ""),
                        card_value(course.get("institution"), ""),
                        card_value(course.get("skill", course.get("topic")), ""),
                    ) if value)
                )
                details = []
                for label, field in (("Rating", "rating"), ("Reviews", "review_count"), ("Level", "level"), ("Duration", "duration")):
                    value = (
                        format_review_count(course.get(field))
                        if field == "review_count"
                        else card_value(course.get(field), "")
                    )
                    if value:
                        details.append(f"{label}: {value}")
                if details:
                    st.caption(" · ".join(details))
                url = course.get("display_url", "")
                if url:
                    st.link_button(f"Open course · {index + 1}", url)
                if dynamic and str(course.get("course_status", "")) != "Completed" and "course_id" in path:
                    matching = path[path["course_id"] == course.get("course_id")]
                    if not matching.empty and st.button("Mark completed", key=f"legacy_complete_{user['id']}_{index}"):
                        auth_db.update_progress(user["id"], matching.iloc[0]["id"], "Completed")
                        invalidate_user_data(user["id"])
                        st.rerun()


def render_career_insights(user, gaps, path):
    render_page_header(
        "Career insights",
        "Evidence and skill gaps",
        "Review your existing skill analysis and query the platform's retrieved career knowledge.",
    )
    skills_tab, knowledge_tab = st.tabs(["Skill analysis", "Career knowledge"])
    with skills_tab:
        if gaps.empty:
            st.info("No skill-gap analysis is available for this account yet.")
        else:
            if "gap" in gaps:
                gap_count = int((gaps["gap"] == "Gap").sum())
                st.metric("Skills identified for development", gap_count)
            for _, skill in gaps.iterrows():
                with st.container(border=True):
                    st.markdown(f"**{card_value(skill.get('skill', skill.get('Skill', 'Skill')))}**")
                    st.caption(
                        f"Current: {card_value(skill.get('current_level', skill.get('proficiency')))} · "
                        f"Target: {card_value(skill.get('target_level') or skill.get('required_level') or skill.get('target'))} · "
                        f"Priority: {card_value(skill.get('priority'))}"
                    )
                    st.write(card_value(skill.get("recommendation", skill.get("suggestion", "No additional detail is available."))))
    with knowledge_tab:
        st.info("The career RAG corpus has limited technical coverage. Retrieved passages and generated guidance are not verified career recommendations.")
        question = st.text_input(
            "Ask about career or learning context",
            placeholder="What does the knowledge base say about this learning goal?",
            key="career_insights_question",
        )
        if st.button("Search career knowledge", type="primary", key="career_insights_search"):
            if not question.strip():
                st.warning("Enter a question to search the existing corpus.")
            else:
                results = rag_search(question.strip(), user)
                st.session_state.career_insights_results = results
                st.session_state.career_insights_answer = grounded_answer(question.strip(), results, path, user)
        answer = st.session_state.get("career_insights_answer")
        results = st.session_state.get("career_insights_results", [])
        if answer:
            with st.container(border=True):
                st.markdown("#### Generated response")
                st.write(answer)
            if results:
                with st.expander("Retrieved information and sources"):
                    for result in results:
                        if "error" in result:
                            st.error(result["error"])
                        else:
                            st.caption(
                                f"{result.get('source', 'Knowledge base')} · "
                                f"retrieval score {result.get('score', 0):.3f}"
                            )
                            st.write(result["content"])


def render_progress_tracking(user, path, dynamic):
    render_page_header(
        "Progress tracking",
        "Progress you have recorded",
        "Completion reflects explicit status changes. Weekly hours are self-reported; no activity history is inferred.",
    )
    education_result = st.session_state.get(education_state_key(user, "result"))
    education_profile = st.session_state.get(education_state_key(user, "profile"), {})
    graph_progress = st.session_state.setdefault(education_state_key(user, "topic_progress"), {})
    graph_rows = education_result["recommendations"] if education_result else []
    graph_completed = sum(
        graph_progress.get(row["topic_id"], "Not started") == "Completed"
        for row in graph_rows
    )
    account_completed = int((path["progress_status"] == "Completed").sum()) if dynamic and not path.empty and "progress_status" in path else 0
    account_total = len(path) if dynamic else 0
    metrics = st.columns(4)
    metrics[0].metric("Completed graph topics", f"{graph_completed}/{len(graph_rows)}" if graph_rows else "--")
    metrics[1].metric("Completed account steps", f"{account_completed}/{account_total}" if account_total else "--")
    metrics[2].metric(
        "Estimated graph hours remaining",
        f"{sum(row['estimated_hours'] for row in graph_rows if graph_progress.get(row['topic_id'], 'Not started') != 'Completed'):.1f}"
        if graph_rows else "--",
    )
    weekly_goal = education_profile.get("available_hours_per_week")
    logged_key = education_state_key(user, "weekly_hours_logged")
    hours_logged = st.session_state.get(logged_key, 0.0)
    weekly_hours_metric = metrics[3].empty()
    weekly_hours_metric.metric("Study hours logged this week", f"{hours_logged:g}")

    if graph_rows:
        statuses = ["Completed", "In progress", "Not started"]
        counts = [
            sum(graph_progress.get(row["topic_id"], "Not started") == status for row in graph_rows)
            for status in statuses
        ]
        st.markdown("#### Knowledge Graph path")
        st.bar_chart(
            pd.DataFrame({"Topics": counts}, index=statuses),
            horizontal=True,
        )
        completed_topics = [
            row["topic_name"] for row in graph_rows
            if graph_progress.get(row["topic_id"], "Not started") == "Completed"
        ]
        st.write("**Completed topics:** " + (", ".join(completed_topics) if completed_topics else "None recorded yet"))
        remaining_topics = [
            row["topic_name"] for row in graph_rows
            if graph_progress.get(row["topic_id"], "Not started") != "Completed"
        ]
        st.write("**Remaining topics:** " + (", ".join(remaining_topics) if remaining_topics else "None"))
    elif not dynamic or path.empty:
        st.info("No completion data is recorded yet. Set up a profile and mark topics complete to begin.")

    if weekly_goal:
        with st.form(education_state_key(user, "weekly_hours_form")):
            entered_hours = st.number_input(
                "Hours studied this week (self-reported)",
                min_value=0.0,
                max_value=100.0,
                value=float(hours_logged),
                step=0.5,
            )
            submitted = st.form_submit_button("Save this week's hours")
        if submitted:
            st.session_state[logged_key] = entered_hours
            hours_logged = entered_hours
            weekly_hours_metric.metric("Study hours logged this week", f"{hours_logged:g}")
            st.success("Weekly study hours updated for this session.")
        st.caption(f"Planned availability: {weekly_goal} hours per week. Weekly history is not stored.")
        st.progress(
            min(float(hours_logged) / float(weekly_goal), 1.0),
            text=f"{hours_logged:g} of {weekly_goal} planned weekly hours logged",
        )
    else:
        st.info("Set weekly availability in My Learning Profile to compare against your self-reported study hours.")


def render_about_project():
    render_page_header(
        "About this project",
        "A learning platform with explicit data boundaries",
        "The existing authenticated dashboard is extended with an exported-data Knowledge Graph recommender.",
    )
    columns = st.columns(2)
    with columns[0]:
        st.markdown("#### Educational recommendation layer")
        st.write("Registration stores the learner's preferred domain. The Educational Path reuses it after login, ranks verified resources using learner preferences, and orders topics using the exported prerequisite graph.")
        st.markdown("#### Knowledge Graph")
        st.write("The graph export contains 33 topic nodes and 47 prerequisite edges. Its course-topic mapping includes the verified resource catalogue.")
    with columns[1]:
        st.markdown("#### Existing platform")
        st.write("The authenticated dashboard continues to provide skill analysis, account learning plans, quizzes, course recommendations, and progress updates.")
        st.markdown("#### RAG boundary")
        st.write("The existing career RAG assistant retrieves from its current corpus. Its coverage is limited and its output is not presented as verified career advice.")
    st.markdown("#### Recommendation workflow")
    st.write("Registered domain + learner profile → domain-scoped target topics → unmet prerequisite closure → stable topological order → preference-ranked mapped and verified resources → estimated topic hours and completion time.")


def dashboard(user):
    if user.get("id") == 0:
        profile, path, gaps, courses = sample_dashboard()
        data = {}
        dynamic = False
    else:
        profile, path, gaps, courses, data = user_dashboard(user)
        dynamic = True
    quiz_results = data.get("quiz_results", [])
    nav_items = [
        "⌂  Overview",
        "◎  My Learning Profile",
        "↗  Learning Path",
        "▣  Course Recommendations",
        "◈  Career Insights",
        "◴  Progress Tracking",
        "ⓘ  About Project",
        "✓  Quizzes",
    ]
    with st.sidebar:
        st.markdown("## Learning Studio")
        st.caption("Personalized learning workspace")
        selected_view = st.radio("Navigate", nav_items, key="selected_view")
        st.divider()
        st.markdown(f"**{user['full_name']}**")
        st.caption(card_value(user.get("career_goal"), "Learner"))
        if st.button("Log out", width="stretch"):
            st.session_state.clear()
            st.rerun()
    selected_view = selected_view.split("  ", 1)[-1]
    if selected_view == "Overview":
        render_overview(user, profile, path, courses, data, dynamic)
    elif selected_view == "My Learning Profile":
        render_profile_page(user, profile)
    elif selected_view == "Learning Path":
        render_page_header(
            "Personalized roadmap",
            "Your learning path",
            "Follow topic prerequisites in order and update completion as you make progress.",
        )
        graph_tab, account_tab = st.tabs(["Knowledge Graph journey", "Account learning plan"])
        with graph_tab:
            render_educational_learning_path(user)
        with account_tab:
            render_account_learning_path(user, path, dynamic)
    elif selected_view == "Course Recommendations":
        render_page_header(
            "Curated learning resources",
            "Course recommendations",
            "Explore mapped courses and the recommendations already attached to your account.",
        )
        mapped_tab, account_tab = st.tabs(["Knowledge Graph courses", "Account recommendations"])
        with mapped_tab:
            render_educational_courses(user)
        with account_tab:
            render_legacy_courses(user, courses, path, dynamic)
    elif selected_view == "Career Insights":
        render_career_insights(user, gaps, path)
    elif selected_view == "Progress Tracking":
        render_progress_tracking(user, path, dynamic)
    elif selected_view == "About Project":
        render_about_project()
    elif selected_view == "Quizzes":
        render_page_header(
            "Practice and review",
            "Quizzes",
            "Your existing account-based quizzes and results.",
        )
    if selected_view == "Quizzes":
        if path.empty: st.info("No learning steps available.")
        else:
            skill_column = "skill" if dynamic else "Skill"
            selected_skill = st.selectbox("Select learning skill", path[skill_column].tolist())
            step = path[path[skill_column] == selected_skill].iloc[0]
            stage = step.get("stage", step.get("Stage", ""))
            priority = step.get("priority", step.get("Priority", ""))
            st.write(f"**Quiz: {selected_skill}** · {stage} · {priority} priority")
            if not dynamic:
                st.info("Log in with a registered account to start a personalized quiz attempt.")
            else:
                quiz_key = f"{user['id']}:{selected_skill}"
                if st.session_state.get("active_quiz_skill") != quiz_key:
                    st.session_state.active_quiz_skill = quiz_key
                    st.session_state.quiz_used_questions = st.session_state.get("quiz_used_questions", {})
                    st.session_state.quiz_used_questions.setdefault(quiz_key, set())
                    st.session_state.quiz_attempt = enrich_quiz_rows(selected_skill, auth_db.create_quiz_attempt(user["id"], selected_skill, stage, user["preferred_level"], st.session_state.quiz_used_questions[quiz_key]))
                    st.session_state.quiz_index = 0
                    st.session_state.quiz_answers = {}
                    st.session_state.quiz_result = None
                    st.session_state.quiz_submitted = False
                submitted_for_skill = (
                    st.session_state.get("quiz_submitted", False)
                    and st.session_state.get("active_quiz_skill") == quiz_key
                    and bool(st.session_state.get("submitted_quiz"))
                    and bool(st.session_state.get("quiz_result"))
                )
                quiz_rows = st.session_state.get("submitted_quiz", st.session_state.quiz_attempt) if submitted_for_skill else st.session_state.quiz_attempt
                total_questions = len(quiz_rows)
                if not quiz_rows:
                    st.warning("No quiz questions are available for this skill.")
                    st.stop()
                question_index = max(0, min(st.session_state.get("quiz_index", 0), total_questions - 1))
                st.session_state.quiz_index = question_index
                if not submitted_for_skill:
                    st.markdown(f'<div class="eyebrow">Knowledge check</div><h3>Question {question_index + 1} of {total_questions}</h3>', unsafe_allow_html=True)
                    st.progress((question_index + 1) / total_questions, text=f"Question {question_index + 1} / {total_questions}")
                    question_row = quiz_rows[question_index]
                    options = [question_row["option_a"], question_row["option_b"], question_row["option_c"], question_row["option_d"]]
                    answer_key = str(question_row["id"])
                    with st.container(border=True):
                        st.markdown(f"**{question_row['question']}**")
                        chosen = st.radio("Answer options", options, index=options.index(st.session_state.quiz_answers[answer_key]) if answer_key in st.session_state.quiz_answers and st.session_state.quiz_answers[answer_key] in options else None, key=f"question_{quiz_key}_{question_row['id']}", label_visibility="collapsed")
                    if chosen is not None:
                        st.session_state.quiz_answers[answer_key] = chosen
                    navigation = st.columns(3)
                    with navigation[0]:
                        if st.button("Previous", disabled=question_index == 0):
                            st.session_state.quiz_index -= 1
                            st.rerun()
                    with navigation[1]:
                        if st.button("Next", disabled=question_index >= total_questions - 1):
                            st.session_state.quiz_index += 1
                            st.rerun()
                    with navigation[2]:
                        if st.button("Submit Quiz", disabled=len(st.session_state.quiz_answers) != total_questions, type="primary"):
                            submitted_answers = dict(st.session_state.quiz_answers)
                            submitted_quiz = [dict(row) for row in quiz_rows]
                            quiz_result = auth_db.submit_quiz_attempt(user["id"], submitted_quiz, submitted_answers)
                            auth_db.record_quiz_progress(user["id"], selected_skill, quiz_result[2])
                            invalidate_user_data(user["id"])
                            st.session_state.submitted_quiz = submitted_quiz
                            st.session_state.submitted_answers = submitted_answers
                            st.session_state.quiz_result = quiz_result
                            st.session_state.quiz_submitted = True
                            st.session_state.quiz_index = total_questions - 1
                            st.rerun()
                if st.session_state.get("quiz_submitted", False) and st.session_state.get("quiz_result"):
                    score, total, percentage = st.session_state.quiz_result
                    quiz_rows = st.session_state.get("submitted_quiz", quiz_rows)
                    submitted_answers = st.session_state.get("submitted_answers", st.session_state.quiz_answers)
                    st.subheader("Quiz Result")
                    st.caption(f"{selected_skill} · {score} correct out of {total}")
                    result_columns = st.columns(4)
                    for column, (label, value) in zip(result_columns, [("Score", f"{score}/{total}"), ("Correct", score), ("Incorrect", total - score), ("Percentage", f"{percentage:.1f}%")]):
                        with column:
                            st.metric(label, value)
                    result_class = "status-pill" if percentage >= 70 else "status-pill priority"
                    st.markdown(f'<span class="{result_class}">{"PASSED" if percentage >= 70 else "NEEDS REVIEW"}</span>', unsafe_allow_html=True)
                    feedback = "Excellent! Strong understanding." if percentage >= 90 else "Good job! Review the incorrect concepts." if percentage >= 70 else "Needs improvement. Practice this skill again." if percentage >= 50 else "Review the learning material and retry."
                    st.success(f"Score: {score} / {total}\n\nPercentage: {percentage:.1f}%\n\nCorrect Answers: {score}\n\nIncorrect Answers: {total - score}\n\n{feedback}")
                    incorrect_rows = [row for row in quiz_rows if str(submitted_answers.get(str(row["id"]), "")).strip().casefold() != str(row["correct_answer"]).strip().casefold()]
                    if incorrect_rows:
                        st.subheader("Topics to Review")
                        for row in incorrect_rows:
                            concept = row["concept"]
                            title, url = row["material_title"], row["material_url"]
                            st.markdown(f"- **{concept}** · [Learn Topic]({url})")
                    st.subheader("Answer Review")
                    for number, row in enumerate(quiz_rows, 1):
                        answer = submitted_answers.get(str(row["id"]), "Not answered")
                        correct = row["correct_answer"]
                        is_correct = str(answer).strip().casefold() == str(correct).strip().casefold()
                        concept = row["concept"]
                        invalid_concept = " ".join(("Core", "concept"))
                        if not str(concept).strip() or str(concept).strip().casefold() in {invalid_concept.casefold(), "unassigned"}:
                            st.error(f"Quiz data error: missing explicit concept for question {number}.")
                            st.stop()
                        explanation, title, url = row["explanation"], row["material_title"], row["material_url"]
                        with st.expander(f"{'✅' if is_correct else '❌'} Question {number} · {concept}"):
                            st.write("**Question:**", row["question"])
                            st.write("**Your Answer:**", answer)
                            st.write("**Correct Answer:**", correct)
                            st.write("**Result:**", "✅ Correct" if is_correct else "❌ Incorrect")
                            st.write("**Explanation:**", explanation)
                            if not is_correct:
                                st.write("**Why your answer is incorrect:** Your selected option does not match the concept tested.")
                                st.write("**Why the correct answer is correct:**", explanation)
                            st.write("**Topic:**", concept)
                            st.markdown(f"**Study Material:** [{title}]({url})")
                    resources = related_resources(selected_skill)
                    if resources:
                        st.subheader("Recommended Learning Resources")
                        resource_columns = st.columns(min(2, len(resources)))
                        for index, resource in enumerate(resources):
                            with resource_columns[index % len(resource_columns)]:
                                render_card(resource["title"], f'<div class="card-meta">{resource["description"]}<br><strong>Provider:</strong> {resource["provider"]}</div>', status="Recommended", card_class="course-card")
                                st.link_button("Open Resource", resource["url"], width="stretch")
                    if st.button("Retry quiz"):
                        st.session_state.quiz_used_questions[quiz_key].update(row["question"] for row in quiz_rows)
                        st.session_state.quiz_attempt = enrich_quiz_rows(selected_skill, auth_db.create_quiz_attempt(user["id"], selected_skill, stage, user["preferred_level"], st.session_state.quiz_used_questions[quiz_key]))
                        st.session_state.quiz_index = 0
                        st.session_state.quiz_answers = {}
                        st.session_state.quiz_result = None
                        st.session_state.quiz_submitted = False
                        st.rerun()
            quiz_results = data.get("quiz_results", [])
            active_quiz = st.session_state.get("active_quiz_skill") == f"{user['id']}:{selected_skill}" if dynamic else False
            if quiz_results and not active_quiz:
                st.subheader("Quiz Results")
                results = pd.DataFrame(quiz_results)
                results["pass_fail"] = results["percentage"].map(lambda value: "Pass" if value >= 70 else "Fail")
                path_keys = path.get("skill_key", path.get("skill", pd.Series(dtype=str)))
                result_keys = results.get("skill_key", results.get("skill", pd.Series(dtype=str)))
                results["learning_path_status"] = result_keys.map(dict(zip(path_keys, path["progress_status"])))
                st.dataframe(results[["skill", "score", "total_questions", "percentage", "pass_fail", "submitted_at", "learning_path_status"]], width="stretch", hide_index=True)
            elif not active_quiz:
                st.info("No quiz attempts yet.")
if "user_id" not in st.session_state:
    auth_page()
else:
    user = st.session_state.get("user_record")
    if user is None:
        user = auth_db.get_user(st.session_state.user_id)
        if user is not None:
            st.session_state.user_record = user
    if user is None:
        st.session_state.pop("user_id")
        st.rerun()
    dashboard(user)
