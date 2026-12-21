#!/bin/bash
# XAI işi: 11 ana modeli düğümdeki GPU'lara dağıtır (GPU başına sırayla), her model kendi günlüğüne yazar.
#SBATCH -N 1
#SBATCH --exclusive
# Kullanım: sbatch ... xai_is.slurm [xai.py'ye ek argümanlar, ör. --smoke 4]
source "${INME_KOD:?INME_KOD tanımlı değil}/uhem_ayar.sh"
export HF_HOME TORCH_HOME="$HF_HOME/torch" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
cd "$INME_KOK/kod"
EK="$*"
MODELLER=(maxvit_t mambavision_t caformer_s18 convnextv2_t swin_t coatnet_0 effnetv2_s dinov2_s vit_s deit3_s resnet50)
NG=$(nvidia-smi -L 2>/dev/null | wc -l); [ "$NG" -ge 1 ] || NG=1
LOG="$INME_KOK/loglar/xai_${SLURM_JOB_ID}"; mkdir -p "$LOG"
echo "basladi: $(date) | $(hostname) | GPU $NG | ek: $EK"
for g in $(seq 0 $((NG - 1))); do
  (
    for k in "${!MODELLER[@]}"; do
      [ $((k % NG)) -eq "$g" ] || continue
      m=${MODELLER[$k]}
      CUDA_VISIBLE_DEVICES=$g $INME_PY -u xai.py --model "$m" $EK > "$LOG/$m.log" 2>&1
      echo "$(date +%H:%M:%S) GPU $g $m cikis $?"
    done
  ) &
done
wait
echo "bitti: $(date)"
grep -L "bitti (" "$LOG"/*.log | sed 's/^/TAMAMLANMADI: /'
