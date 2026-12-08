
import os
import requests
import streamlit as st

from pathlib import Path
from dotenv import load_dotenv


# ==========================================
# 1. CONFIGURATION
# ==========================================

load_dotenv(Path(__file__).resolve().parent / ".env")

API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

st.set_page_config(
    page_title="Audit Copilot",
    page_icon="🛡️",
    layout="wide"
)


# ==========================================
# 2. STYLE
# ==========================================

st.markdown("""
<style>
.block-container {
    max-width: 1250px;
    padding-top: 2rem;
}

[data-testid="stMetric"] {
    border: 1px solid #80808040;
    border-radius: 12px;
    padding: 16px;
}

[data-testid="stChatMessage"] {
    border: 1px solid #80808025;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. API FUNCTIONS
# ==========================================

@st.cache_data(ttl=60)
def get_stats():

    response = requests.get(
        f"{API_URL}/stats",
        timeout=20
    )

    response.raise_for_status()

    return response.json()


@st.cache_data(ttl=60)
def get_companies():

    response = requests.get(
        f"{API_URL}/companies",
        timeout=20
    )

    response.raise_for_status()

    return response.json()["companies"]


def ask_api(question, company, top_k):

    response = requests.post(
        f"{API_URL}/ask",
        json={
            "question": question,
            "company": company,
            "top_k": top_k
        },
        timeout=120
    )

    response.raise_for_status()

    return response.json()


# ==========================================
# 4. HEADER AND STATISTICS
# ==========================================

st.title("🛡️ Audit Copilot")

st.caption(
    "Financial & ESG Intelligence | "
    "Azure OpenAI + Azure AI Search"
)

try:

    stats = get_stats()
    companies = get_companies()

except requests.RequestException:

    st.error(
        "Impossible de joindre le backend. "
        "Verifiez que FastAPI est demarre."
    )

    st.stop()


col1, col2, col3, col4 = st.columns(4)

col1.metric("Entreprises", len(companies))

col2.metric(
    "Chunks indexes",
    f"{stats['total_chunks']:,}".replace(",", " ")
)

col3.metric(
    "Dimensions",
    stats["embedding_dimensions"]
)

col4.metric("Retrieval", "Hybrid")

st.divider()


# ==========================================
# 5. SIDEBAR
# ==========================================

with st.sidebar:

    st.header("Configuration")

    selected_company = st.selectbox(
        "Entreprise",
        ["Toutes"] + companies
    )

    company = (
        None
        if selected_company == "Toutes"
        else selected_company
    )

    top_k = st.slider(
        "Nombre de passages (Top-K)",
        min_value=1,
        max_value=15,
        value=5
    )

    st.divider()

    st.subheader("Architecture")

    st.markdown("""
    - Azure Data Lake Gen2
    - Azure OpenAI
    - Azure AI Search
    - FastAPI
    - Streamlit
    """)

    st.caption(
        f"Modele : {stats['generation_model']}"
    )

    st.caption(
        f"Index : {stats['active_index']}"
    )

    if st.button("Nouvelle conversation"):
        st.session_state.messages = []
        st.rerun()

    if st.button("Actualiser les statistiques"):
        st.cache_data.clear()
        st.rerun()


# ==========================================
# 6. CHAT HISTORY
# ==========================================

if "messages" not in st.session_state:

    st.session_state.messages = []


def display_answer(result):

    st.markdown(result["answer"])

    sources = result.get("sources", [])

    if sources:

        with st.expander(
            f"Sources documentaires ({len(sources)})"
        ):

            for source in sources:

                st.markdown(
                    f"**[{source['source_id']}] "
                    f"{source['company']}**"
                )

                st.caption(
                    f"Document : {source['document']}"
                )

                st.write(
                    f"Page PDF : {source['page']}"
                )

                if source.get("section"):
                    st.caption(source["section"])

                st.divider()

    if result.get("invalid_citations"):

        st.warning(
            "Certaines citations generees sont invalides."
        )

    usage = result.get("usage") or {}

    latency = result.get("latency_seconds", 0)

    st.caption(
        f"Latence : {latency} s | "
        f"Tokens LLM : {usage.get('total_tokens', 0)}"
    )


for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        if message["role"] == "user":

            st.write(message["content"])

        else:

            display_answer(message["result"])


# ==========================================
# 7. EXAMPLE QUESTIONS
# ==========================================

if not st.session_state.messages:

    st.subheader("Explorez les rapports annuels")

    st.markdown("""
    Interrogez les documents financiers et ESG
    de nos entreprises avec des reponses traceables.

    **Exemples de questions :**

    - Quel est le chiffre d'affaires du groupe Orange en 2025 ?
    - Quels sont les principaux risques de TotalEnergies ?
    - Quels sont les engagements climatiques de Schneider Electric ?
    """)


# ==========================================
# 8. USER QUESTION
# ==========================================

question = st.chat_input(
    "Posez votre question sur les rapports annuels..."
)

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.write(question)

    with st.chat_message("assistant"):

        with st.spinner(
            "Recherche et analyse des documents..."
        ):

            try:

                result = ask_api(
                    question,
                    company,
                    top_k
                )

                display_answer(result)

                st.session_state.messages.append({
                    "role": "assistant",
                    "result": result
                })

            except requests.RequestException:

                st.error(
                    "Une erreur est survenue. "
                    "Verifiez le backend et reessayez."
                )

# ==========================================
# 9. GOLD BUSINESS INDICATORS
# ==========================================

import pandas as pd


@st.cache_data(ttl=60)
def get_gold_kpis():

    response = requests.get(
        f"{API_URL}/kpis",
        timeout=30
    )

    response.raise_for_status()

    return response.json()["records"]


with st.expander("Gold - Indicateurs financiers et ESG"):

    try:

        records = get_gold_kpis()

        df = pd.DataFrame(records)

        st.caption(
            "Indicateurs extraits automatiquement "
            "depuis les rapports annuels 2025."
        )

        col_a, col_b, col_c = st.columns(3)

        col_a.metric(
            "Indicateurs",
            len(df)
        )

        col_b.metric(
            "Extraits",
            int((df["status"] == "extracted").sum())
        )

        col_c.metric(
            "Entreprises",
            df["company"].nunique()
        )

        selected_category = st.selectbox(
            "Categorie",
            ["Toutes", "Finance", "ESG"]
        )

        filtered = df.copy()

        if company:
            filtered = filtered[
                filtered["company"] == company
            ]

        if selected_category != "Toutes":
            filtered = filtered[
                filtered["category"] == selected_category
            ]

        st.dataframe(
            filtered[[
                "company",
                "year",
                "kpi",
                "value",
                "unit",
                "scope",
                "page",
                "status",
                "human_verified"
            ]],
            hide_index=True,
            use_container_width=True
        )

        st.download_button(
            label="Exporter les KPI en CSV",
            data=filtered.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="audit_kpis_2025.csv",
            mime="text/csv"
        )

       
    except requests.RequestException:

        st.error(
            "Impossible de recuperer les KPI Gold."
        )
