
import json
import re
import hashlib
import time
from pathlib import Path

import tiktoken
from llama_index.core.node_parser import SentenceSplitter


# ==========================================
# 1. CONFIGURATION
# ==========================================

CHUNK_SIZE = 512
CHUNK_OVERLAP = 128

ROOT = Path(__file__).resolve().parent.parent
SILVER_DIR = ROOT / "data" / "silver"
OUTPUT_DIR = SILVER_DIR / "chunks"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Shared tokenizer for both strategies
encoder = tiktoken.get_encoding("cl100k_base")


def encode(text):
    return encoder.encode(text, disallowed_special=())


# LlamaIndex splitter for long sections
sentence_splitter = SentenceSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    tokenizer=encode
)


# ==========================================
# 2. FIXED-SIZE CHUNKING
# ==========================================

def fixed_chunking(text):

    tokens = encode(text)
    chunks = []

    step = CHUNK_SIZE - CHUNK_OVERLAP

    for start in range(0, len(tokens), step):

        window = tokens[start:start + CHUNK_SIZE]

        chunk = encoder.decode(window).strip()

        if chunk:
            chunks.append({
                "text": chunk,
                "section": None
            })

        # Stop when the end of the page is reached
        if start + CHUNK_SIZE >= len(tokens):
            break

    return chunks


# ==========================================
# 3. SECTION-BASED CHUNKING
# ==========================================

def section_chunking(text):

    # Split the Markdown text at heading boundaries
    sections = re.split(
        r"(?m)(?=^#{1,6}[ \t]+)",
        text
    )

    chunks = []

    for section in sections:

        section = section.strip()

        if not section:
            continue

        # Identify the section title
        heading = re.match(
            r"^#{1,6}[ \t]+(.+)",
            section
        )

        title = heading.group(1) if heading else None

        # Split long sections while preserving sentences
        parts = sentence_splitter.split_text(section)

        for part in parts:

            if part.strip():

                chunks.append({
                    "text": part,
                    "section": title
                })

    return chunks


# ==========================================
# 4. METADATA AND UNIQUE CHUNK ID
# ==========================================

def create_record(page, chunk, index, strategy):

    # Generate a deterministic identifier
    identifier = (
        f"{page['document']}|"
        f"{page['page']}|"
        f"{strategy}|"
        f"{CHUNK_SIZE}|"
        f"{CHUNK_OVERLAP}|"
        f"{index}"
    )

    chunk_id = hashlib.sha256(
        identifier.encode("utf-8")
    ).hexdigest()

    return {
        "id": chunk_id,
        "company": page["company"],
        "year": page["year"],
        "document": page["document"],
        "page": page["page"],
        "section": chunk["section"],
        "strategy": strategy,
        "chunk_index": index,
        "token_count": len(encode(chunk["text"])),
        "text": chunk["text"]
    }


# ==========================================
# 5. MAIN PIPELINE
# ==========================================

def main():

    pipeline_start = time.perf_counter()

    files = sorted(SILVER_DIR.glob("*.json"))

    if not files:
        raise SystemExit("ERROR: No Silver documents found")

    strategies = {
        "fixed": fixed_chunking,
        "section": section_chunking
    }

    summary = []

    for strategy, chunker in strategies.items():

        start = time.perf_counter()

        records = []
        page_count = 0
        source_tokens = 0

        print(f"\n[STRATEGY] {strategy}")

        for file in files:

            pages = json.loads(
                file.read_text(encoding="utf-8")
            )

            page_count += len(pages)
            previous_count = len(records)

            for page in pages:

                text = page["text"]
                source_tokens += len(encode(text))

                chunks = chunker(text)

                for index, chunk in enumerate(chunks):

                    record = create_record(
                        page,
                        chunk,
                        index,
                        strategy
                    )

                    records.append(record)

            count = len(records) - previous_count

            print(f"[OK] {file.name}: {count} chunks")

        # Save generated chunks
        output = OUTPUT_DIR / f"chunks_{strategy}.json"

        output.write_text(
            json.dumps(
                records,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

        # Compute statistics
        counts = [r["token_count"] for r in records]

        total_tokens = sum(counts)
        elapsed = time.perf_counter() - start

        stats = {
            "strategy": strategy,
            "source_pages": page_count,
            "total_chunks": len(records),
            "source_tokens": source_tokens,
            "total_chunk_tokens": total_tokens,
            "average_tokens": (
                round(total_tokens / len(records), 2)
                if records else 0
            ),
            "min_tokens": min(counts) if counts else 0,
            "max_tokens": max(counts) if counts else 0,
            "chunks_over_limit": sum(
                count > CHUNK_SIZE for count in counts
            ),
            "execution_seconds": round(elapsed, 2)
        }

        summary.append(stats)

        print("\n--- STATISTICS ---")

        for key, value in stats.items():
            print(f"{key}: {value}")

        print(f"[SAVED] {output.name}")

    # Save statistics for our future benchmark
    stats_file = OUTPUT_DIR / "chunking_stats.json"

    stats_file.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\n--- PIPELINE SUMMARY ---")
    print(f"Total time: {time.perf_counter() - pipeline_start:.2f}s")
    print("Chunking completed successfully!")


if __name__ == "__main__":
    main()
