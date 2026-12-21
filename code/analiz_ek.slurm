#!/bin/bash
#SBATCH -p cpu2dq
#SBATCH -A pkykt
#SBATCH -J inme_analiz_ek
#SBATCH -N 1
#SBATCH -n 128
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH -o /ari/users/okaynar/inme3/loglar/%x-%j.out
#SBATCH -e /ari/users/okaynar/inme3/loglar/%x-%j.err
# Ek analizler (açık noktalar 54, 55, 56, 60): yalnız mevcut lojitleri, maskeleri ve DICOM başlıklarını okur.
# Eğitim yok, GPU yok; yeni dosyalar yalnız sonuclar/analiz/teknofest/G1_hu3_224_wce_ek/ altına yazılır.
export INME_KOK=/ari/users/okaynar/inme3
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
SIF=$INME_KOK/inme_uhem.sif
cd $INME_KOK/kod
echo "basladi: $(date) | $(hostname)"
apptainer exec --bind $INME_KOK $SIF python analiz_ek.py
echo "bitti: $(date) | cikis $?"
