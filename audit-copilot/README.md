# Audit Copilot — starter project
Azure RAG portfolio for annual reports. Stage 1: local corpus preparation. Azure upload and RAG are not implemented yet.

## Windows CMD
Install Python 3.12 if needed. Extract this archive, open CMD in the audit-copilot directory, then run `setup.cmd`. The script creates a virtual environment, installs dependencies, downloads direct PDF links where available, and checks the corpus. No Azure resources are created or charged by this script.

For missing PDFs, open the corresponding official page in sources.json and save the full French universal registration document with the exact filename in data/bronze. Then run `.venv\Scripts\python.exe src\check_documents.py`.

The source URLs were identified online but downloads could not be tested from the packaging environment. Do not publish PDFs or secrets to Git. The SDK versions are resolved by pip on installation; use `pip freeze` later to record the installed versions.
