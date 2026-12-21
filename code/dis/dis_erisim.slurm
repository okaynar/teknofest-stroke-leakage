#!/bin/bash
# Dış test veri setlerinin (CQ500, AISD) indirme adreslerini sınar. Hiçbir veri indirmez:
# yalnızca HTTP başlıklarını (durum kodu, boyut) ve AISD'nin GitHub sayfasındaki bağlantıları okur.
#SBATCH -p cpu2dq
#SBATCH -A pkykt
#SBATCH -J inme_dis_erisim
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --time=00:15:00
#SBATCH -o /ari/users/okaynar/inme3/loglar/%x-%j.out
echo "dugum $(hostname) $(date)"
bas() { printf "%-75s " "$1"; curl -sIL -m 30 "$1" | grep -iE "^HTTP|content-length" | tail -2 | tr -d '\r' | tr '\n' ' '; echo; }

echo "=== CQ500 (qure.ai S3)"
S3=https://s3.ap-south-1.amazonaws.com/qure.headct.study
bas $S3/reads.csv
for i in 0 1 100 490; do bas $S3/CQ500-CT-$i.zip; done

echo "=== AISD (GitHub sayfası ve içindeki indirme bağlantıları)"
bas https://github.com/GriffinLiang/AISD
curl -sL -m 30 https://raw.githubusercontent.com/GriffinLiang/AISD/master/README.md -o /dev/shm/aisd_readme.md
[ -s /dev/shm/aisd_readme.md ] || curl -sL -m 30 https://raw.githubusercontent.com/GriffinLiang/AISD/main/README.md -o /dev/shm/aisd_readme.md
echo "README satır sayısı: $(wc -l < /dev/shm/aisd_readme.md 2>/dev/null)"
grep -oiE 'https?://[^ )"]*(drive\.google|dropbox|onedrive|baidu|zenodo|figshare|kaggle)[^ )"]*' /dev/shm/aisd_readme.md | sort -u | head -20
grep -iE 'download|license|request|form|agreement' /dev/shm/aisd_readme.md | head -15
rm -f /dev/shm/aisd_readme.md
echo "bitti $(date)"
