#!/bin/bash
# Zenodo kaydının (DOI 10.5281/zenodo.21162781) üst verisini ve dosya listesini okur. Veri indirmez.
#SBATCH -p cpu2dq
#SBATCH -A pkykt
#SBATCH -J inme_zenodo
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --time=00:10:00
#SBATCH -o /ari/users/okaynar/inme3/loglar/%x-%j.out
K=/ari/users/okaynar/inme3
curl -sL -m 60 https://zenodo.org/api/records/21162781 -o /dev/shm/zenodo.json
apptainer exec $K/inme_uhem.sif python - <<'EOF'
import json, re, html
d = json.load(open('/dev/shm/zenodo.json'))
if 'metadata' not in d: print('YANIT:', json.dumps(d)[:800]); raise SystemExit
m = d['metadata']
print('BAŞLIK:', m.get('title')); print('DOI:', d.get('doi')); print('TARİH:', m.get('publication_date'))
print('YAZARLAR:', '; '.join(f"{c.get('name')} ({c.get('affiliation','')})" for c in m.get('creators', [])))
print('LİSANS:', (m.get('license') or {}).get('id'), '| ERİŞİM:', m.get('access_right'))
print('SÜRÜM:', m.get('version'), '| İLGİLİ:', [r.get('identifier') for r in m.get('related_identifiers', [])][:5])
print('ANAHTAR KELİMELER:', m.get('keywords'))
print('AÇIKLAMA:\n', re.sub(r'\s+', ' ', html.unescape(re.sub('<[^>]+>', ' ', m.get('description', ''))))[:4000])
print('DOSYALAR:')
for f in d.get('files', []): print(f"  {f.get('key')}  {f.get('size', 0)/1e6:.1f} MB")
EOF
rm -f /dev/shm/zenodo.json
