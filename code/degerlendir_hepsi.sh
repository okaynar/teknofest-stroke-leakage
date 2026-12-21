#!/bin/bash
# Tüm deneyleri değerlendirir; deney sayısı kadar süreç aynı anda (düğümün tüm çekirdekleri).
# A1 karşılaştırmaları (G0/L/Gcihaz ↔ G1; RSNA: G0/G1 ↔ Ghasta) da yapılır.
cd "$INME_KOK/kod"
PY="${INME_PY:-python}"
P="${SLURM_CPUS_ON_NODE:-$(nproc)}"
{
  for d in "$INME_KOK"/sonuclar/teknofest/*/; do
    e=$(basename "$d"); [[ "$e" == *_smoke ]] && continue
    case "$e" in
      G0_*|L_*|Gcihaz_*) k="--karsilastir $e"; e2="G1_${e#*_}"; echo "--veri teknofest --deney $e2 $k" ;;
    esac
    echo "--veri teknofest --deney $e"
  done
  for d in "$INME_KOK"/sonuclar/rsna_sim/*/; do
    e=$(basename "$d"); [[ "$e" == *_smoke ]] && continue
    echo "--veri rsna_sim --deney $e"
    case "$e" in G0_*|G1_*) echo "--veri rsna_sim --deney Ghasta_${e#*_} --karsilastir $e" ;; esac
  done
} | sort -u | xargs -P "$P" -I{} bash -c "$PY degerlendir.py {} > \"$INME_KOK/loglar/degerlendir_\$(echo '{}' | tr ' /' '__').log\" 2>&1"
echo "degerlendirme bitti"
