#!/bin/bash
# Altay'da yazılım ortamını kurar (bir kez). Hesaplama düğümünde çalışır: giriş sunucusunun interneti kapalı.
# 1. yol: inme_uhem.def'ten --fakeroot ile derleme.
# 2. yol (subuid tanımlı değilse): hazır PyTorch imajını indir, ek paketleri konteyner dışında
#    $INME_KOK/pyek klasörüne kur; uhem_ayar.sh bunu PYTHONPATH ile konteynere verir.
#SBATCH -p cpu2dq
#SBATCH -A pkykt
#SBATCH -J inme_konteyner
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --time=02:00:00
#SBATCH -o /ari/users/okaynar/inme3/loglar/%x-%j.out
#SBATCH -e /ari/users/okaynar/inme3/loglar/%x-%j.err
set -u
K=/ari/users/okaynar/inme3
# Katmanlar düğümün bellek diskinde (/dev/shm) açılır: BeeGFS (/ari) sabit bağlantıya (hard link) izin vermiyor,
# ilk denemede derleme "unpriv.link: operation not permitted" ile düştü. UHeM işlerde /tmp kullanımını yasaklıyor.
export APPTAINER_CACHEDIR=$K/.apptainer_cache APPTAINER_TMPDIR=/dev/shm/apptainer_${SLURM_JOB_ID:-x}
trap 'rm -rf $APPTAINER_TMPDIR' EXIT
df -h /dev/shm | tail -1
mkdir -p $APPTAINER_CACHEDIR $APPTAINER_TMPDIR
cd $K
echo "dugum $(hostname) $(date)"

if apptainer build --fakeroot inme_uhem.sif kod/inme_uhem.def; then
  echo "YOL1_TAMAM: inme_uhem.sif"
else
  echo "YOL1_OLMADI -> yol 2"
  rm -f inme_uhem.sif
  apptainer pull inme_uhem.sif docker://pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime || { echo PULL_HATASI; exit 2; }
  E="apptainer exec inme_uhem.sif"
  P=$K/pyek; mkdir -p $P
  $E pip install --no-cache-dir --prefix=$P timm==1.0.30 "pandas<3" scikit-learn scipy pydicom pylibjpeg \
      pylibjpeg-libjpeg pylibjpeg-openjpeg requests "transformers<5" einops open_clip_torch
  export CAUSAL_CONV1D_SKIP_CUDA_BUILD=TRUE MAMBA_SKIP_CUDA_BUILD=TRUE
  $E pip install --no-cache-dir --prefix=$P --no-deps --no-build-isolation "causal-conv1d==1.5.0.post8" || echo CAUSAL_CONV1D_HATASI
  $E pip install --no-cache-dir --prefix=$P --no-deps --no-build-isolation "mamba-ssm==2.2.4" || echo MAMBA_HATASI
  $E pip install --no-cache-dir --prefix=$P --no-deps mambavision || echo MAMBAVISION_HATASI
  echo "YOL2_TAMAM"
fi

# Sınama (CPU): paketler ve modeller yükleniyor mu
PYV=$(apptainer exec inme_uhem.sif python -c "import sys;print(f'python{sys.version_info[0]}.{sys.version_info[1]}')")
export APPTAINERENV_PYTHONPATH=$K/pyek/lib/$PYV/site-packages
export HF_HOME=$K/hf_cache
apptainer exec --bind $K inme_uhem.sif python - <<'EOF'
import torch, timm, pydicom, sklearn, pandas, open_clip
print("torch", torch.__version__, "cuda", torch.version.cuda, "timm", timm.__version__, "pydicom", pydicom.__version__)
try:
    import mamba_ssm, causal_conv1d; print("mamba_ssm", mamba_ssm.__version__)
except Exception as e: print("MAMBA_IMPORT_HATASI", e)
EOF
echo "PYTHONPATH_ICIN: $K/pyek/lib/$PYV/site-packages"
which gcc; apptainer exec inme_uhem.sif which gcc || echo "KONTEYNERDE_GCC_YOK (MambaVision Triton çekirdekleri için gerekebilir)"
ls -lh inme_uhem.sif; du -sh pyek 2>/dev/null
rm -rf $APPTAINER_TMPDIR
echo "bitti $(date)"
