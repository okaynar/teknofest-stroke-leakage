#!/bin/bash
# A1d için RSNA kesit seçimini Kaggle'da çalıştırır ve yalnızca seçilen kesitleri Altay'a indirir.
#   1. Kaggle komut satırı aracını hazırlar ($K/pyek_kaggle/site) ve anahtarı sınar (yarışma dosya listesi).
#   2. kaggle_secim.py'yi özel (private) bir Kaggle defteri olarak gönderir; yarışma verisi deftere bağlanır.
#   3. Defter bitene kadar 3 dakikada bir durumunu sorar (Kaggle'ın CPU'sunda ~1–2 saat).
#   4. Çıktıyı (rsna_secim.tar, ~5–6 GB) indirir, veri/rsna_secim/ altına açar, arşivi siler.
# Kullanım: sbatch --export=ALL,KAGGLE_KULLANICI=<kaggle kullanıcı adı> kod/kaggle/kaggle_rsna.slurm
#SBATCH -p cpu2dq
#SBATCH -A pkykt
#SBATCH -J inme_kaggle_rsna
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --time=04:00:00
#SBATCH -o /ari/users/okaynar/inme3/loglar/%x-%j.out
#SBATCH -e /ari/users/okaynar/inme3/loglar/%x-%j.err
set -u
K=/ari/users/okaynar/inme3
SIF=$K/inme_uhem.sif
P=$K/pyek_kaggle
KD=$K/kod/kaggle
YARISMA=rsna-intracranial-hemorrhage-detection
: "${KAGGLE_KULLANICI:?KAGGLE_KULLANICI verilmedi}"
DEFTER=$KAGGLE_KULLANICI/inme-rsna-secim
echo "dugum $(hostname) $(date) | defter $DEFTER"

# "pip install" konteyner içinde [Errno 38] Function not implemented: 'INSTALLER' veriyor (BeeGFS'te de /dev/shm'de de).
# Bu yüzden kurulum yapılmaz: pip yalnızca tekerlekleri (wheel) indirir, onlar $P/site altına zip olarak açılır.
if [ ! -f $P/site/kaggle/cli.py ]; then
  rm -rf $P; mkdir -p $P/w $P/site
  apptainer exec --bind $K $SIF pip download --no-cache-dir -q "kaggle>=1.8" -d $P/w 2>&1 | tail -2
  for f in $P/w/*; do
    case $f in *.whl) apptainer exec --bind $K $SIF python -m zipfile -e $f $P/site ;;
                *) echo "TEKERLEK_DEGIL (atlandı): $f" ;; esac
  done
  rm -rf $P/w
fi
[ -f $P/site/kaggle/cli.py ] || { echo "KAGGLE_KURULAMADI"; exit 5; }
export APPTAINERENV_PYTHONPATH=$P/site
kg() { apptainer exec --bind $K $SIF python -c 'import sys; from kaggle.cli import main; sys.argv[0] = "kaggle"; main()' "$@"; }
kg --version

echo "--- 1. anahtar sınaması"
kg competitions files $YARISMA 2>&1 | head -5
kg competitions files $YARISMA >/dev/null 2>&1 || { echo "ANAHTAR_YA_DA_YARISMA_KATILIMI_HATASI"; exit 2; }

echo "--- 2. defteri gönder"
G=$K/veri/kaggle_defter; rm -rf $G; mkdir -p $G
cp $KD/kaggle_secim.py $G/
cat > $G/kernel-metadata.json <<EOF
{"id": "$DEFTER", "title": "inme-rsna-secim", "code_file": "kaggle_secim.py", "language": "python",
 "kernel_type": "script", "is_private": true, "enable_gpu": false, "enable_internet": false,
 "competition_sources": ["$YARISMA"], "dataset_sources": [], "kernel_sources": []}
EOF
kg kernels push -p $G || { echo "DEFTER_GONDERILEMEDI"; exit 3; }

echo "--- 3. bekle"
sleep 120
while true; do
  D=$(kg kernels status $DEFTER 2>&1 | tail -1); echo "$(date +%T) $D"
  case "$D" in *complete*|*COMPLETE*) break;; *error*|*ERROR*|*cancel*|*CANCEL*) echo DEFTER_HATASI; kg kernels output $DEFTER -p $G >/dev/null 2>&1; tail -30 $G/*.log 2>/dev/null; exit 4;; esac
  sleep 180
done

echo "--- 4. indir ve aç"
mkdir -p $K/veri/indirme_rsna
kg kernels output $DEFTER -p $K/veri/indirme_rsna
ls -lh $K/veri/indirme_rsna
tar -xf $K/veri/indirme_rsna/rsna_secim.tar -C $K/veri/ && rm -f $K/veri/indirme_rsna/rsna_secim.tar
tail -8 $K/veri/indirme_rsna/*.log 2>/dev/null
echo "dcm: $(ls $K/veri/rsna_secim/dcm | wc -l) dosya, $(du -sh $K/veri/rsna_secim | cut -f1)"
echo "bitti $(date)"
