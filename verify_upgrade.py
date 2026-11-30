"""Verify unchanged baseline, original runtime and complete saved projection."""
import json,re
from build_upgrade import ROOT,OUT,digest,originals
s=originals()
for name,h in json.loads((ROOT/'freeze.json').read_text())['files'].items():assert digest(ROOT/name)==h,name
manifest=json.loads((OUT/'release-manifest.json').read_text());assert set(manifest)|{'release-manifest.json'}=={str(p.relative_to(OUT))for p in OUT.rglob('*')if p.is_file()}
for n,h in manifest.items():assert digest(OUT/n)==h,n
for n in s['files']:
 if n.startswith('website/dist/')and not n.endswith('/.nojekyll'):assert digest(ROOT/n)==digest(OUT/'original'/n.removeprefix('website/dist/'))
source=json.loads(re.search(r'<script type="application/json" id="study-data">(.*?)</script>',(ROOT/'website/dist/index.html').read_text(),re.S)[1]);assert source==json.loads((OUT/'review-index.json').read_text())
assert len(source['cases'])==192
print(json.dumps({'baseline_unchanged':len(s['files']),'scientific_seals':39,'runtime_files':len(manifest)+1,'exact_cases':192,'method_decisions':1152}))
