# UHeM ayarları — uhem_kesif.sh çıktısına göre doldurun. gonder.py ve Slurm betikleri bu dosyayı okur.
# Not: UHeM bir işe kaç çekirdek kullanırsa kullansın düğümün tamamını ayırır. Bu yüzden tüm betikler
# --exclusive ile bütün düğümü ister ve düğümü dolduracak kadar eşzamanlı iş çalıştırır.

export INME_KOK="/ari/users/okaynar/inme3"     # Altay'da ayrı scratch yok (/ari BeeGFS, 219 TB boş)
export HESAP="pkykt"                          # sacctmgr: hesabınız
export KUYRUK_GPU="a100x4q"                   # 10 düğüm × 4 A100, 64 çekirdek; hesaptan 64 çekirdek-saat/saat düşer = GPU başına 16 (a100q/gpu2dq: 1 A100 için 64)
export KUYRUK_CPU="cpu2dq"                    # Altay: cpu2dq (2 gün, erken başlar) ya da defq
export GPU_BASINA="4"                         # a100x4q; a100q/gpu2dq için 1
export CEKIRDEK_GPU="64"                       # UHeM sbatch -n zorunlu; A100 düğümleri 64 çekirdek
export CEKIRDEK_CPU="128"                      # cpu2dq/defq düğümleri 128 çekirdek
export GOREV_BASI_GPU="0"                     # 0: GPU belleğine göre otomatik (≥70 GB: 4, ≥40 GB: 3)
export SURE_GPU="3-00:00:00"                  # a100x4q en fazla 10 gün; kısa süre kuyrukta daha erken başlar, iş kaldığı yerden sürer
export SURE_GPU_SMOKE="01:00:00"
export SURE_CPU="04:00:00"

# Yazılım: konteyner varsa SIF yolunu verin; yoksa INME_PY'yi bir conda ortamının python'una ayarlayın.
export SIF="$INME_KOK/inme_uhem.sif"
export INME_PY="apptainer exec --nv --bind $INME_KOK $SIF python"
# Apptainer yoksa: module load ANACONDA/Anaconda3-2024.06-1-python-3.12; conda create -p ~/envs/inme python=3.11
# export INME_PY="/ari/users/okaynar/envs/inme/bin/python"
export HF_HOME="$INME_KOK/hf_cache"
# konteyner_kur.slurm 2. yolu kullandıysa ek paketler konteyner dışında: konteynere PYTHONPATH ile ver
if [ -d "$INME_KOK/pyek/lib" ]; then export APPTAINERENV_PYTHONPATH="$(ls -d "$INME_KOK"/pyek/lib/python3*/site-packages | head -1)"; fi
export RSNA_RAW="$INME_KOK/veri/rsna"
