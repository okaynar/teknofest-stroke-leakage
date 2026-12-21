#!/bin/bash
# Tam düğüm eğitim işi: dugum.py görev listesini tüm GPU'larda eşzamanlı yuvalarla tüketir.
# Kuyruk, GPU sayısı, süre ve hesap gonder.py tarafından sbatch komut satırında verilir.
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --signal=B:USR1@900
# Kullanım: sbatch ... uhem_dugum.slurm <liste.txt> [gorev_basi_gpu]

# Slurm betiği kopyalayarak çalıştırdığı için kod klasörü gonder.py'den INME_KOD ile gelir
source "${INME_KOD:?INME_KOD tanımlı değil; işi gonder.py ile gönderin}/uhem_ayar.sh"
KOD="$INME_KOK/kod"
LISTE="$1"; K="${2:-0}"

# Slurm süre sınırını dakika olarak al (dugum.py yeni görev almayı buna göre keser)
SURE_DK=$(squeue -h -j "$SLURM_JOB_ID" -o %l | awk -F'[-:]' '{ if (NF==4) print $1*1440+$2*60+$3; else if (NF==3) print $1*60+$2; else print $1 }')
export DUGUM_SURE_DK="${SURE_DK:-1440}"
export HF_HOME TORCH_HOME="$HF_HOME/torch" PYTHONUNBUFFERED=1
echo "basladi: $(date) | $(hostname) | is $SLURM_JOB_ID | cekirdek $SLURM_CPUS_ON_NODE | sure ${DUGUM_SURE_DK} dk | $LISTE"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

python3 -u "$KOD/dugum.py" --liste "$LISTE" --sure-dk "$DUGUM_SURE_DK" --gorev-basi-gpu "$K" \
        --cekirdek "${SLURM_CPUS_ON_NODE:-$(nproc)}" --python "$INME_PY" &
PID=$!
trap 'echo "USR1: süre doluyor, dugum.py durduruluyor"; kill -USR1 $PID' USR1
trap 'kill -TERM $PID' TERM
while kill -0 $PID 2>/dev/null; do wait $PID; done
echo "bitti: $(date)"
