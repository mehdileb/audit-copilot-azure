
import json
import time
from pathlib import Path

import pymupdf
import pymupdf4llm
from azure.identity import AzureCliCredential
from azure.storage.blob import BlobServiceClient
from azure.storage.blob import ContentSettings

# Azure connection
ACCOUNT_URL = "https://stauditcopilot2026.blob.core.windows.net"

client = BlobServiceClient(
    account_url=ACCOUNT_URL,
    credential=AzureCliCredential()
)

bronze = client.get_container_client("bronze")
silver = client.get_container_client("silver")

# Local output directory
ROOT = Path(__file__).resolve().parent.parent
SILVER_DIR = ROOT / "data" / "silver"
SILVER_DIR.mkdir(parents=True, exist_ok=True)

# Metadata for our three reports
DOCUMENTS = {
    "2025-document-enregistrement-universel.pdf":
        ("Schneider Electric", 2025, "schneider_2025"),

    "523986-yvts1td99t-75.pdf":
        ("Orange", 2025, "orange_2025"),

    "totalenergies_document-enregistrement-universel-2025_2026_fr.pdf":
        ("TotalEnergies", 2025, "totalenergies_2025")
}

total_pages = 0
total_documents = 0
pipeline_start = time.perf_counter()

# Process each PDF stored in Bronze
for blob in bronze.list_blobs():

    if blob.name not in DOCUMENTS:
        continue

    company, year, output_name = DOCUMENTS[blob.name]

    print(f"\n[PROCESSING] {company}")
    start = time.perf_counter()

    # Extract: download PDF from Azure
    pdf_bytes = bronze.download_blob(blob.name).readall()

    # Transform: extract Markdown page by page
    with pymupdf.open(
        stream=pdf_bytes,
        filetype="pdf"
    ) as document:

        expected_pages = len(document)

        pages = pymupdf4llm.to_markdown(
            document,
            page_chunks=True,
            show_progress=True,
            use_ocr=False
        )

    # Validate page count before assigning page numbers
    if len(pages) != expected_pages:
        raise ValueError("Unexpected page count")

    records = []
    empty_pages = 0

    for page_number, page in enumerate(pages, start=1):

        text = page["text"].strip()

        if not text:
            empty_pages += 1
            continue

        records.append({
            "company": company,
            "year": year,
            "document": blob.name,
            "page": page_number,
            "format": "markdown",
            "text": text
        })

    if not records:
        raise ValueError(f"No text extracted: {blob.name}")

    # Serialize records as JSON
    json_data = json.dumps(
        records,
        ensure_ascii=False,
        indent=2
    )

    filename = f"{output_name}.json"

    # Save a local copy
    (SILVER_DIR / filename).write_text(
        json_data,
        encoding="utf-8"
    )

    # Load: upload transformed data to Azure
    silver.upload_blob(
        name=filename,
        data=json_data.encode("utf-8"),
        overwrite=True,
        content_settings=ContentSettings(
            content_type="application/json"
        )
    )

    elapsed = time.perf_counter() - start

    total_pages += len(records)
    total_documents += 1

    print(f"[OK] Extracted pages: {len(records)}")
    print(f"[INFO] Empty pages: {empty_pages}")
    print(f"[TIME] {elapsed:.2f} seconds")
    print(f"[UPLOADED] silver/{filename}")

# Pipeline summary
print("\n--- PIPELINE SUMMARY ---")
print(f"Documents: {total_documents}")
print(f"Pages: {total_pages}")
print(f"Total time: {time.perf_counter() - pipeline_start:.2f}s")
print("Bronze to Silver completed!")
