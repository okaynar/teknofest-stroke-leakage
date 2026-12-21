#!/bin/bash
# AISD (github.com/GriffinLiang/AISD; ticari olmayan kullanım): Google Drive'dan indir, aç ve yapısını incele.
# Önbellek ya da eğitim yapmaz. gdown kurulmaz: tekerlekleri indirilip $K/pyek_gdown/site altına açılır
# (konteyner içinde "pip install" çalışmıyor; Kaggle aracında olduğu gibi).
#SBATCH -p cpu2dq
#SBATCH -A pkykt
#SBATCH -J inme_aisd
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --time=02:00:00
#SBATCH -o /ari/users/okaynar/inme3/loglar/%x-%j.out
set -u
K=/ari/users/okaynar/inme3; SIF=$K/inme_uhem.sif
H=$K/veri/dis/aisd; mkdir -p $H; cd $H
echo "dugum $(hostname) $(date)"
P=$K/pyek_gdown
if [ ! -f $P/site/gdown/__init__.py ]; then
  rm -rf $P; mkdir -p $P/w $P/site
  apptainer exec --bind $K $SIF pip download --no-cache-dir -q gdown -d $P/w 2>&1 | tail -2
  for f in $P/w/*.whl; do apptainer exec --bind $K $SIF python -m zipfile -e $f $P/site; done; rm -rf $P/w
fi
export APPTAINERENV_PYTHONPATH=$P/site
gd() { apptainer exec --bind $K $SIF python -m gdown --quiet "$1" -O "$2"; }
declare -A ID=( [image.zip]=157f9aE3ZhRSdIuIbP2PRG8ub9JJWvMGk [mask.zip]=1d08fFpEvK4D6YTKfRlNuv_OlIxigZxl6
  [dicom-0.tar.gz]=1WZdjvq0ZFPnNpbhfxadIYPcbWpdjgM-n [dicom-1.tar.gz]=1CBVHFq8m3-FjG3-aCRfkUMzgHsfheTLd
  [dicom-2.tar.gz]=1ZBK93GfTwpfJTv5DlD2vhZnbO5JXpwrz [dicom-3.tar.gz]=1mRKPp9hvMCGb5QVUuCG-ELL-zBiHLxun )
for f in "${!ID[@]}"; do
  [ -s $f ] || gd "${ID[$f]}" $f || echo "INDIRME_HATASI $f"
done
ls -l; sha256sum *.zip *.tar.gz > sha256.txt; cat sha256.txt
mkdir -p acik && for f in *.zip; do unzip -qo $f -d acik/; done && for f in *.tar.gz; do tar -xzf $f -C acik/; done
du -sh acik; rm -f *.zip *.tar.gz
apptainer exec --bind $K $SIF python - <<'EOF' | tee inceleme.txt
import os, collections
kok = "acik"
D = [os.path.join(r, f) for r, _, fs in os.walk(kok) for f in fs]
print("dosya sayısı:", len(D))
print("uzantılar:", collections.Counter(os.path.splitext(f)[1].lower() for f in D).most_common(8))
k = collections.Counter(os.path.relpath(os.path.dirname(f), kok).split(os.sep)[0] for f in D); print("üst klasörler:", dict(k))
for ust in k:
    alt = sorted({os.path.relpath(os.path.dirname(f), kok) for f in D if os.path.relpath(f, kok).startswith(ust + os.sep)})
    print(f"[{ust}] alt klasör sayısı {len(alt)}; ilk 5: {alt[:5]}")
    ornek = sorted(f for f in D if os.path.relpath(f, kok).startswith(ust + os.sep))[:6]
    for f in ornek: print("   ", os.path.relpath(f, kok))
from PIL import Image
import numpy as np, pydicom
for f in sorted(D)[:: max(1, len(D) // 10)][:10]:
    u = os.path.splitext(f)[1].lower()
    try:
        if u in (".png", ".jpg"):
            a = np.asarray(Image.open(f)); print("GÖRÜNTÜ", os.path.relpath(f, kok), a.shape, a.dtype, "değerler", np.unique(a)[:8])
        else:
            d = pydicom.dcmread(f, stop_before_pixels=True)
            print("DICOM", os.path.relpath(f, kok), d.get("Rows"), d.get("Columns"), d.get("SliceThickness"),
                  d.get("InstanceNumber"), d.get("ImagePositionPatient"), d.get("RescaleIntercept"))
    except Exception as e: print("OKUNAMADI", os.path.relpath(f, kok), str(e)[:100])
EOF
echo "bitti $(date)"
