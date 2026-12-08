
import argparse

from openai import OpenAI
from azure.identity import (
    AzureCliCredential,
    get_bearer_token_provider
)
from azure.search.documents import SearchClient
from azure.search.documents.models import VectorizedQuery

from config import (
    OPENAI_ENDPOINT,
    SEARCH_ENDPOINT,
    EMBEDDING_MODEL,
    DIMENSIONS,
    INDEX_NAME,
    TOP_K,
    VECTOR_K
)


# ==========================================
# 1. AZURE AUTHENTICATION
# ==========================================

credential = AzureCliCredential()

token_provider = get_bearer_token_provider(
    credential,
    "https://cognitiveservices.azure.com/.default"
)

openai_client = OpenAI(
    base_url=OPENAI_ENDPOINT,
    api_key=token_provider
)

search_client = SearchClient(
    endpoint=SEARCH_ENDPOINT,
    index_name=INDEX_NAME,
    credential=credential
)


# ==========================================
# 2. QUESTION EMBEDDING
# ==========================================

def embed_question(question):

    response = openai_client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=question,
        dimensions=DIMENSIONS
    )

    return response.data[0].embedding


# ==========================================
# 3. HYBRID RETRIEVAL
# ==========================================

def retrieve(question, top_k=TOP_K, company=None):

    if not question.strip():
        raise ValueError("Question vide")

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    # Convert the question into a vector
    vector = embed_question(question)

    # Configure vector search
    vector_query = VectorizedQuery(
        vector=vector,
        k_nearest_neighbors=VECTOR_K,
        fields="embedding",
        exhaustive=False
    )

    # Optional metadata filter
    filter_expression = None

    if company:
        safe_company = company.replace("'", "''")
        filter_expression = f"company eq '{safe_company}'"

    # Hybrid search: BM25 + HNSW + RRF
    results = search_client.search(
        search_text=question,
        search_fields=["text", "section"],
        vector_queries=[vector_query],
        filter=filter_expression,
        top=top_k,
        select=[
            "id",
            "text",
            "company",
            "year",
            "document",
            "page",
            "section"
        ]
    )

    return [dict(result) for result in results]


# ==========================================
# 4. COMMAND LINE TEST
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("question")
    parser.add_argument("--company", default=None)
    parser.add_argument("--top-k", type=int, default=TOP_K)

    args = parser.parse_args()

    results = retrieve(
        question=args.question,
        company=args.company,
        top_k=args.top_k
    )

    print(f"\nRetrieved chunks: {len(results)}")

    for i, result in enumerate(results, 1):

        print(f"\n--- RESULT {i} ---")
        print("Company:", result["company"])
        print("Page:", result["page"])
        print("Document:", result["document"])
        print("Score:", result["@search.score"])
        print("Text:", result["text"][:700])
