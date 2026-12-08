
import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from azure.identity import AzureCliCredential
from azure.search.documents import SearchClient

from config import (
    SEARCH_ENDPOINT,
    INDEX_NAME,
    TOP_K,
    LLM_MODEL,
    EMBEDDING_MODEL,
    DIMENSIONS
)

from rag import ask


# ==========================================
# 1. APPLICATION CONFIGURATION
# ==========================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("audit-copilot")

app = FastAPI(
    title="Audit Copilot API",
    description=(
        "AI-powered financial and ESG document "
        "analysis using Azure and RAG."
    ),
    version="1.0.0"
)

credential = AzureCliCredential()


# ==========================================
# 2. REQUEST VALIDATION
# ==========================================

class QuestionRequest(BaseModel):

    question: str = Field(
        min_length=3,
        max_length=2000
    )

    company: str | None = None

    top_k: int = Field(
        default=TOP_K,
        ge=1,
        le=20
    )


# ==========================================
# 3. ROOT ENDPOINT
# ==========================================

@app.get("/")
def root():

    return {
        "application": "Audit Copilot",
        "version": "1.0.0",
        "description": "Financial and ESG RAG API",
        "documentation": "/docs"
    }


# ==========================================
# 4. HEALTH CHECK
# ==========================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "service": "audit-copilot-api"
    }


# ==========================================
# 5. AVAILABLE COMPANIES
# ==========================================

@app.get("/companies")
def companies():

    try:

        client = SearchClient(
            endpoint=SEARCH_ENDPOINT,
            index_name=INDEX_NAME,
            credential=credential
        )

        results = client.search(
            search_text="*",
            facets=["company,count:20"],
            top=0
        )

        facets = results.get_facets() or {}

        return {
            "companies": [
                item["value"]
                for item in facets.get("company", [])
            ]
        }

    except Exception:

        logger.exception("Company retrieval failed")

        raise HTTPException(
            status_code=503,
            detail="Unable to retrieve companies"
        )


# ==========================================
# 6. INDEX STATISTICS
# ==========================================

@app.get("/stats")
def stats():

    try:

        indexes = {}

        for name in ["audit-fixed", "audit-section"]:

            client = SearchClient(
                endpoint=SEARCH_ENDPOINT,
                index_name=name,
                credential=credential
            )

            indexes[name] = client.get_document_count()

        return {
            "indexes": indexes,
            "total_chunks": sum(indexes.values()),
            "active_index": INDEX_NAME,
            "embedding_model": EMBEDDING_MODEL,
            "embedding_dimensions": DIMENSIONS,
            "generation_model": LLM_MODEL,
            "retrieval_method": "hybrid"
        }

    except Exception:

        logger.exception("Statistics retrieval failed")

        raise HTTPException(
            status_code=503,
            detail="Unable to retrieve index statistics"
        )


# ==========================================
# 7. RAG ENDPOINT
# ==========================================

@app.post("/ask")
def ask_question(request: QuestionRequest):

    if not request.question.strip():

        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    try:

        result = ask(
            question=request.question,
            company=request.company,
            top_k=request.top_k
        )

        return result

    except Exception:

        logger.exception("RAG request failed")

        raise HTTPException(
            status_code=503,
            detail="Unable to process the question"
        )

# ==========================================
# 8. GOLD KPI ENDPOINT
# ==========================================

import json
from azure.storage.blob import BlobServiceClient
from config import STORAGE_ACCOUNT


@app.get("/kpis")
def get_kpis(company: str | None = None):

    try:

        # Connect to Azure Data Lake
        storage_client = BlobServiceClient(
            account_url=(
                f"https://{STORAGE_ACCOUNT}"
                ".blob.core.windows.net"
            ),
            credential=credential
        )

        # Read the Gold JSON file
        blob = storage_client.get_blob_client(
            container="gold",
            blob="financial_esg_kpis.json"
        )

        content = blob.download_blob().readall()

        records = json.loads(content)

        # Optional company filter
        if company:
            records = [
                record for record in records
                if record["company"] == company
            ]

        return {
            "total": len(records),
            "records": records
        }

    except Exception:

        logger.exception("Gold KPI retrieval failed")

        raise HTTPException(
            status_code=503,
            detail="Unable to retrieve Gold KPIs"
        )
