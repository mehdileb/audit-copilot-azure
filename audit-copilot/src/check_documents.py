"""Validate the expected corpus and report page counts."""
import json
from pathlib import Path
import pymupdf
ROOT = Path(__file__).resolve().parents[1]
expected = json.loads((ROOT / 'sources.json').read_text(encoding='utf-8'))
valid = pages = 0
for source in expected:
    path = ROOT / 'data' / 'bronze' / source['filename']
    if not path.exists():
        print('MISSING:', path.name)
        continue
    try:
        with pymupdf.open(path) as doc:
            if not doc.is_pdf or not len(doc) or doc.needs_pass:
                raise ValueError('Invalid or encrypted PDF')
            pages += len(doc)
            valid += 1
            print(f'OK: {path.name} | {len(doc)} pages | {path.stat().st_size / 1024**2:.2f} MB')
    except Exception as exc:
        print('INVALID:', path.name, exc)
print(f'Valid documents: {valid}/{len(expected)} | Total pages: {pages}')
raise SystemExit(0 if valid == len(expected) else 1)
