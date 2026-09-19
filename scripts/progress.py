"""Print downloaded model bytes without double-counting assembly files."""
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
models = json.loads((ROOT/'outputs/model-sizes.json').read_text(encoding='utf-8-sig'))
downloaded = 0
for model in models:
    name = model['name']
    found = list((ROOT/'runtime/ComfyUI/models').rglob(name))
    if found:
        amount = min(found[0].stat().st_size, model['size'])
    else:
        parts = list((ROOT/'runtime/ComfyUI/models').rglob(name.replace('.safetensors','.partial.parts')))
        amount = sum(p.stat().st_size for folder in parts for p in folder.iterdir() if p.is_file())
    downloaded += amount
total = sum(m['size'] for m in models)
print(json.dumps({'time': datetime.now().isoformat(timespec='seconds'), 'downloaded_gb': round(downloaded/1e9,2), 'total_gb': round(total/1e9,2), 'percent': round(downloaded/total*100,1)}))
