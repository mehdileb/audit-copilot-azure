"""Download available direct PDF URLs; never save HTML as a PDF."""
import json
from pathlib import Path
import requests
import pymupdf
ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'data' / 'bronze'
DEST.mkdir(parents=True, exist_ok=True)
for source in json.loads((ROOT / 'sources.json').read_text(encoding='utf-8')):
    target = DEST / source['filename']
    if target.exists():
        print('Already present:', target.name)
        continue
    if not source.get('url'):
        print('Manual download:', target.name, source['page'])
        continue
    temp = target.with_suffix('.part')
    try:
        with requests.get(source['url'], stream=True, timeout=(15, 90), headers={'User-Agent':'Mozilla/5.0'}) as response:
            response.raise_for_status()
            with temp.open('wb') as out:
                for chunk in response.iter_content(1024 * 1024):
                    out.write(chunk)
        with temp.open('rb') as f:
            if f.read(5) != b'%PDF-':
                raise ValueError('Not a PDF')
        with pymupdf.open(temp, filetype='pdf') as doc:
            if not len(doc):
                raise ValueError('Empty PDF')
        temp.replace(target)
        print('Downloaded:', target.name)
    except Exception as exc:
        print('Download failed:', target.name, exc)
        print('Source:', source.get('page', source['url']))
    finally:
        temp.unlink(missing_ok=True)
