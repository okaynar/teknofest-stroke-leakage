#!/bin/bash
# León NCCT veri seti (Zenodo 10.5281/zenodo.21162781, CC BY 4.0): indir, aç ve yapısını incele.
# Önbellek ya da eğitim yapmaz. Çıktı: veri/dis/leon/{NCCT Images.zip açılmış hâli, inceleme.txt}
#SBATCH -p cpu2dq
#SBATCH -A pkykt
#SBATCH -J inme_leon
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --time=01:00:00
#SBATCH -o /ari/users/okaynar/inme3/loglar/%x-%j.out
set -u
K=/ari/users/okaynar/inme3
H=$K/veri/dis/leon; mkdir -p $H; cd $H
echo "dugum $(hostname) $(date)"
URL="https://zenodo.org/records/21162781/files/NCCT%20Images.zip?download=1"
[ -f leon.zip ] || curl -sSL --retry 3 -m 3600 -o leon.zip "$URL" || { echo INDIRME_HATASI; exit 2; }
ls -l leon.zip; sha256sum leon.zip
unzip -tq leon.zip | tail -1
unzip -qo leon.zip -d acik && rm -f leon.zip
du -sh acik
apptainer exec --bind $K $K/inme_uhem.sif python - <<'EOF' | tee inceleme.txt
import os, collections, re
kok = "acik"
dosyalar = [os.path.join(r, f) for r, _, fs in os.walk(kok) for f in fs]
print("dosya sayısı:", len(dosyalar))
print("uzantılar:", collections.Counter(os.path.splitext(f)[1].lower() for f in dosyalar).most_common(8))
klas = collections.Counter(os.path.relpath(os.path.dirname(f), kok) for f in dosyalar)
print("klasör sayısı:", len(klas)); [print(f"  {k}: {v}") for k, v in sorted(klas.items())[:40]]
print("örnek dosya adları:"); [print("  ", os.path.relpath(f, kok)) for f in sorted(dosyalar)[:15]]
# örnek görüntüler: biçim, boyut, bit derinliği / DICOM başlığı
ornek = sorted(dosyalar)[:: max(1, len(dosyalar) // 8)][:8]
for f in ornek:
    u = os.path.splitext(f)[1].lower()
    try:
        if u in (".dcm", "") :
            import pydicom; d = pydicom.dcmread(f, stop_before_pixels=True)
            print("DICOM", os.path.relpath(f, kok), d.get("Rows"), d.get("Columns"), d.get("BitsStored"),
                  d.get("RescaleIntercept"), d.get("PixelSpacing"), d.get("SliceThickness"), "PatientID" in d)
        else:
            from PIL import Image; im = Image.open(f)
            print("GÖRÜNTÜ", os.path.relpath(f, kok), im.format, im.size, im.mode)
    except Exception as e:
        print("OKUNAMADI", os.path.relpath(f, kok), e)
# CSV/XLSX etiket dosyası varsa başını göster
for f in dosyalar:
    if os.path.splitext(f)[1].lower() in (".csv", ".xlsx", ".txt", ".json"):
        print("ETİKET/BİLGİ DOSYASI:", os.path.relpath(f, kok))
        try:
            print(open(f, errors="ignore").read(1500) if not f.endswith(".xlsx") else "(xlsx)")
        except Exception as e: print(e)
EOF
echo "bitti $(date)"
