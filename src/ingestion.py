
from pathlib import Path
from azure.identity import AzureCliCredential
from azure.storage.blob import BlobServiceClient
from azure.core.exceptions import ResourceExistsError

# Azure Storage configuration
ACCOUNT_URL = "https://stauditcopilot2026.blob.core.windows.net"

# Local PDF directory
ROOT = Path(__file__).resolve().parent.parent
BRONZE_DIR = ROOT / "data" / "bronze"

# Authenticate using our Azure CLI session
credential = AzureCliCredential()

# Connect to Azure Storage
client = BlobServiceClient(
    account_url=ACCOUNT_URL,
    credential=credential
)

# Select the Bronze container
container = client.get_container_client("bronze")

# Find all local PDF files
pdf_files = sorted(BRONZE_DIR.glob("*.pdf"))

if not pdf_files:
    raise SystemExit("ERROR: No PDF files found")

print(f"Documents found: {len(pdf_files)}")

# Upload each PDF
for pdf in pdf_files:
    try:
        with pdf.open("rb") as file:
            container.upload_blob(
                name=pdf.name,
                data=file,
                overwrite=False
            )

        print(f"[UPLOADED] {pdf.name}")

    except ResourceExistsError:
        print(f"[SKIPPED] {pdf.name}: already exists")

print("Ingestion completed successfully!")
