#!/bin/bash
# UHeM'de bir kez çalıştırın (giriş düğümünde): kuyruklar, düğüm başına GPU/çekirdek/bellek, süre sınırları,
# hesap ve yazılım. Çıktıya göre uhem_ayar.sh'yi doldurun.
echo "=== Kuyruklar (bölüm | GPU kaynağı | düğüm başına çekirdek | bellek MB | süre sınırı | düğüm sayısı | durum)"
sinfo -o "%P|%G|%c|%m|%l|%D|%a" 2>/dev/null | column -t -s '|'
echo; echo "=== GPU türleri ve düğümler"
sinfo -N -o "%N %P %G %c %m %t" 2>/dev/null | sort -u -k2,3 | head -40
echo; echo "=== Hesaplarım (sacctmgr)"
sacctmgr -n show assoc user=$USER format=account%20,partition%15,qos%30 2>/dev/null
echo; echo "=== Hesap kullanımı / kota (varsa)"
(sshare -U 2>/dev/null; sreport -t hours cluster AccountUtilizationByUser user=$USER start=$(date -d '-30 days' +%F) 2>/dev/null) | head -20
echo; echo "=== Yazılım"
which apptainer singularity 2>/dev/null; module avail 2>&1 | grep -iE 'apptainer|singularity|cuda|python|conda|anaconda' | head -20
echo; echo "=== Disk"
df -h $HOME 2>/dev/null | tail -1; lfs quota -h -u $USER $HOME 2>/dev/null | head -5
echo; echo "=== Altay GPU kuyrukları ayrıntı"
for p in a100x4q a100q gpu2dq h200q cpu2dq; do echo "-- $p"; sinfo -p $p -N -o "%N %c %m %G" 2>/dev/null | sort -u -k2 | head -3; scontrol show partition $p 2>/dev/null | grep -oE "MaxTime=[^ ]+|OverSubscribe=[^ ]+|DefMemPerCPU=[^ ]+"; done
ls -ld /ari/scratch/$USER 2>/dev/null
echo; echo "Not: GPU düğümündeki GPU sayısını ve belleğini kesinleştirmek için kısa bir iş:"
echo "  srun -p <GPU_KUYRUGU> -N1 --exclusive --gres=gpu:1 -t 00:05:00 bash -c 'nvidia-smi; nproc; free -g'"
