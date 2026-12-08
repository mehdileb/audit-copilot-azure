
import json
import time
import sqlite3
import hashlib
import argparse
from pathlib import Path

from openai import OpenAI
from azure.identity import (
    AzureCliCredential,
    get_bearer_token_provider
)
from azure.search.documents import SearchClient


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent
CHUNKS_DIR = ROOT / "data" / "silver" / "chunks"

CACHE_PATH = ROOT / "data" / "silver" / "embeddings.db"

OPENAI_ENDPOINT = (
    "https://openai-audit-copilot"
    ".openai.azure.com/openai/v1/"
)

SEARCH_ENDPOINT = (
    "https://search-audit-copilot2026"
    ".search.windows.net"
)

DEPLOYMENT = "text-embedding-3-small"
DIMENSIONS = 512
BATCH_SIZE = 64

credential = AzureCliCredential()

token_provider = get_bearer_token_provider(
    credential,
    "https://cognitiveservices.azure.com/.default"
)

openai_client = OpenAI(
    base_url=OPENAI_ENDPOINT,
    api_key=token_provider,
    max_retries=8,
    timeout=120.0
)


# ==========================================
# 2. PERSISTENT EMBEDDING CACHE
# ==========================================

db = sqlite3.connect(CACHE_PATH)

db.execute("""
    CREATE TABLE IF NOT EXISTS embeddings (
        cache_key TEXT PRIMARY KEY,
        vector TEXT NOT NULL
    )
""")

db.commit()


def cache_key(text):

    value = (
        f"{OPENAI_ENDPOINT}|"
        f"{DEPLOYMENT}|{DIMENSIONS}|{text}"
    )

    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


def get_cached_embedding(key):

    result = db.execute(
        "SELECT vector FROM embeddings WHERE cache_key = ?",
        (key,)
    ).fetchone()

    if result:
        return json.loads(result[0])

    return None


# ==========================================
# 3. EMBEDDING GENERATION
# ==========================================

def embed_batch(records):

    vectors = {}
    missing = {}

    # Check if embeddings already exist
    for record in records:

        text = record["text"]
        key = cache_key(text)

        if key in vectors or key in missing:
            continue

        cached = get_cached_embedding(key)

        if cached is not None:
            vectors[key] = cached
        else:
            missing[key] = text

    consumed_tokens = 0

    # Generate only missing embeddings
    if missing:

        keys = list(missing.keys())
        texts = list(missing.values())

        response = openai_client.embeddings.create(
            model=DEPLOYMENT,
            input=texts,
            dimensions=DIMENSIONS
        )

        consumed_tokens = response.usage.total_tokens

        if len(response.data) != len(keys):
            raise ValueError("Unexpected embedding count")

        for item in response.data:

            key = keys[item.index]
            vector = item.embedding

            if len(vector) != DIMENSIONS:
                raise ValueError("Invalid vector dimensions")

            vectors[key] = vector

            db.execute(
                """
                INSERT OR REPLACE INTO embeddings
                (cache_key, vector)
                VALUES (?, ?)
                """,
                (key, json.dumps(vector))
            )

        # Save progress before uploading to Search
        db.commit()

    # Build Azure Search documents
    documents = []

    for record in records:

        document = dict(record)

        document["embedding"] = vectors[
            cache_key(record["text"])
        ]

        documents.append(document)

    return documents, consumed_tokens


# ==========================================
# 4. UPLOAD TO AZURE AI SEARCH
# ==========================================

def upload_batch(search_client, documents):

    results = search_client.upload_documents(
        documents=documents
    )

    # Check individual indexing results
    failed = [
        result for result in results
        if not result.succeeded
    ]

    if failed:

        for result in failed:
            print(
                "[FAILED]",
                result.key,
                result.error_message
            )

        raise RuntimeError(
            f"{len(failed)} documents failed to index"
        )


# ==========================================
# 5. PROCESS ONE CHUNKING STRATEGY
# ==========================================

def process_strategy(strategy, limit=None):

    input_file = (
        CHUNKS_DIR /
        f"chunks_{strategy}_clean.json"
    )

    index_name = f"audit-{strategy}"

    records = json.loads(
        input_file.read_text(encoding="utf-8")
    )

    if limit is not None:
        records = records[:limit]

    search_client = SearchClient(
        endpoint=SEARCH_ENDPOINT,
        index_name=index_name,
        credential=credential
    )

    total = len(records)
    total_tokens = 0
    start = time.perf_counter()

    print(f"\n[STRATEGY] {strategy}")
    print(f"[INDEX] {index_name}")
    print(f"[DOCUMENTS] {total}")

    for offset in range(0, total, BATCH_SIZE):

        batch = records[
            offset:offset + BATCH_SIZE
        ]

        # Generate or retrieve cached embeddings
        documents, tokens = embed_batch(batch)

        # Upload documents to Azure
        upload_batch(search_client, documents)

        total_tokens += tokens

        processed = offset + len(batch)

        elapsed = time.perf_counter() - start

        speed = processed / max(elapsed, 0.001)

        remaining = total - processed
        eta = remaining / speed

        print(
            f"[OK] {processed}/{total} "
            f"({processed/total*100:.1f}%) | "
            f"New tokens: {tokens} | "
            f"ETA: {eta/60:.1f} min",
            flush=True
        )

    print(f"\n[COMPLETED] {index_name}")
    print(f"Processed documents: {total}")
    print(f"New embedding tokens: {total_tokens}")
    print(f"Time: {(time.perf_counter()-start)/60:.2f} min")


# ==========================================
# 6. MAIN
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    parser.add_argument(
        "--strategy",
        choices=["fixed", "section", "both"],
        default="both"
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    strategies = (
        ["fixed", "section"]
        if args.strategy == "both"
        else [args.strategy]
    )

    start = time.perf_counter()

    try:

        for strategy in strategies:
            process_strategy(strategy, args.limit)

        print("\nIndexing completed successfully!")
        print(
            f"Total time: "
            f"{(time.perf_counter()-start)/60:.2f} min"
        )

    finally:
        db.close()


if __name__ == "__main__":
    main()
