
import json
import re
from pathlib import Path

import tiktoken

ROOT = Path(__file__).resolve().parent.parent
CHUNKS_DIR = ROOT / "data" / "silver" / "chunks"

encoder = tiktoken.get_encoding("cl100k_base")


def clean_chunks(strategy):

    source = CHUNKS_DIR / f"chunks_{strategy}.json"

    records = json.loads(
        source.read_text(encoding="utf-8")
    )

    cleaned = []
    removed = 0
    seen = set()

    for record in records:

        text = record["text"].strip()

        # Remove empty chunks
        if not text:
            removed += 1
            continue

        # Remove isolated Markdown headings
        if re.fullmatch(r"#{1,6}[ \t]+[^\n]+", text):
            removed += 1
            continue

        # Remove isolated page numbers
        if re.fullmatch(r"\d+", text):
            removed += 1
            continue

        # Remove exact duplicates on the same page
        key = (
            record["document"],
            record["page"],
            text
        )

        if key in seen:
            removed += 1
            continue

        seen.add(key)

        record["text"] = text
        record["token_count"] = len(
            encoder.encode(text, disallowed_special=())
        )

        cleaned.append(record)

    output = CHUNKS_DIR / f"chunks_{strategy}_clean.json"

    output.write_text(
        json.dumps(cleaned, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print(f"\n[STRATEGY] {strategy}")
    print(f"Original chunks: {len(records)}")
    print(f"Removed chunks: {removed}")
    print(f"Remaining chunks: {len(cleaned)}")
    print(f"Total tokens: {sum(r['token_count'] for r in cleaned)}")
    print(f"[SAVED] {output.name}")


if __name__ == "__main__":
    clean_chunks("fixed")
    clean_chunks("section")
    print("\nCleaning completed!")
