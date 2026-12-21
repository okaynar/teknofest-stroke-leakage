#!/bin/bash
# Tek komutluk tam düğüm işi (hazırlık, gruplama, değerlendirme). Komutun kendisi tüm çekirdekleri kullanır.
#SBATCH -N 1
#SBATCH --exclusive
# Kullanım: sbatch ... uhem_is.slurm <komut ve argümanları>
# UHeM'in sbatch sarmalayıcısı tırnaklı argümanı kelimelere böldüğü için komut "$*" ile yeniden birleştirilir.

# Slurm betiği kopyalayarak çalıştırdığı için kod klasörü gonder.py'den INME_KOD ile gelir
source "${INME_KOD:?INME_KOD tanımlı değil; işi gonder.py ile gönderin}/uhem_ayar.sh"
export HF_HOME TORCH_HOME="$HF_HOME/torch" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1        # süreç havuzu kullanılıyor; her süreç tek iş parçacığı
cd "$INME_KOK/kod"
echo "basladi: $(date) | $(hostname) | cekirdek ${SLURM_CPUS_ON_NODE:-$(nproc)} | $*"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null
# komuttaki "python" kelimesini INME_PY ile değiştir
KOMUT="$*"
KOMUT="${KOMUT//python /$INME_PY }"
bash -c "$KOMUT"; RC=$?
echo "bitti: $(date) | cikis $RC"
exit $RC
