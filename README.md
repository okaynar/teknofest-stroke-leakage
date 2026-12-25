# teknofest-stroke-leakage

Code, tables and figures for the manuscript

> Kaynar O, Zontul M, Karateke S, Yüksek AG. *Protocol-induced leakage, calibration and external validity of deep learning for three-class stroke classification on the TEKNOFEST-2021 brain CT dataset.* Submitted to *Journal of Imaging* (MDPI).

The study re-examines three-class slice classification (no stroke, ischaemia, haemorrhage) on the public TEKNOFEST-2021 non-contrast CT data set with 11 CNN, hybrid and transformer models, five-fold grouped cross-validation with three seeds, inner-split model selection and temperature scaling. It measures how much of the accuracy reported in the literature comes from the evaluation protocol, and tests calibration, external validity (León NCCT, RSNA ICH, AISD) and attribution maps.

**No images are redistributed.** Obtain them from the original providers: TEKNOFEST-2021 (Turkish Ministry of Health open-data portal), León NCCT (Zenodo), RSNA ICH 2019 (Kaggle competition rules) and AISD (non-commercial licence).

## Repository layout

```
code/
  ayarlar.py              settings: paths, models, seeds, learning rates
  hazirla.py              DICOM -> HU windows (hu3) and grey-PNG caches, overlay masks
  bolme_ortak.py          near-duplicate grouping (DINOv2 embeddings), scanner signatures, folds
  gruplama.py             grouping levels G0 / G1 / G1old / Gdevice / L and fold files
  bolme.csv               slice ids, labels, exclusions, folds, groups, clean-test flag
  modeller.py             model constructors (timm / Hugging Face), radimagenet_resnet.py
  egitim.py               training: inner early stopping, temperature scaling, logits
  degerlendir.py          CV and official-test metrics, Nadeau-Bengio, Bayesian and Friedman tests
  rsna_simulasyon.py      RSNA ICH leakage simulation (G0 / G1 / patient-level)
  xai.py, xai_ornek.py    Grad-CAM, attention rollout, Chefer relevance; overlap, faithfulness, randomisation
  dis/                    external sets: download helpers, preparation, duplicate and preprocessing checks, evaluation
  kaggle/                 RSNA ICH subset selection
  analiz_ek.py            Test1 official binary scoring, 287-slice competition set, error analysis
  overlay_kontrol.py      check of test labels against overlay colours
  renksiz7.py             sensitivity analysis without seven uncoloured Test1 stroke slices
  make_tables_figures.py  rebuilds Tables 2-8, Tables S1-S16 and all figures from the logs
  *.slurm, *.sh, *.def    Slurm job scripts and Apptainer definition (PyTorch 2.6, timm 1.0.30, NVIDIA A100)
paper/
  main.tex, supplementary.tex, references.bib, tables/, figures/
```

Comments and variable names in the code are in Turkish; `code/README_cluster.md` describes how the jobs were run on the cluster.

## Reproducing the results

1. Download the images from the providers and set `INME_KOK` (see `code/ayarlar.py`).
2. Build the container (`code/inme_uhem.def`) or install PyTorch 2.6 and timm 1.0.30.
3. Prepare caches and folds: `python hazirla.py`, `python gruplama.py`.
4. Train and evaluate: `python egitim.py ...`, `python degerlendir.py ...` (the Slurm scripts show the exact calls).
5. Rebuild tables and figures from the logs released on Zenodo (https://doi.org/10.5281/zenodo.25516678):

```
mkdir zenodo && tar -xzf teknofest_stroke_leakage_data_v1.tar.gz -C zenodo
python code/make_tables_figures.py --zenodo zenodo --out paper
```

The script recomputes the attribution statistics (`paper/xai_summary/`) and rebuilds Tables 2-8, Supplementary Tables S1-S16 and Figures 1-7 and S1-S4; run on the Zenodo record, it reproduces every generated table byte for byte (Table 1, the literature table, and Table S17, the CLAIM checklist, are written by hand). Figure 8 shows CT slices, which are not redistributed; it is skipped unless an image file is passed with `--xai-npz`.

## Building the manuscript

Copy the `Definitions/` folder of the MDPI LaTeX template into `paper/`, then compile the supplement first, because the main text cross-references it with the `xr` package:

```
cd paper
pdflatex supplementary.tex
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

## Data on Zenodo (derived data only)

Fold assignments and group ids, labels and exclusions, logits for every model, fold and seed (out-of-fold, official test, external), fitted temperatures, all result tables used by `make_tables_figures.py`, and the external slice ids with empty-slice flags and harmonisation parameters.

The record also holds the trained weights (`en_iyi.pt`, PyTorch state dicts, about 16.6 GB) of the 165 grey-PNG models (11 architectures x 5 folds x 3 seeds) used for external validation and attribution analysis. Load them with `code/modeller.py` and `torch.load`. Weights of the HU-window runs were not stored; their logits reproduce every reported number.

Zenodo record: https://doi.org/10.5281/zenodo.25516678

## Licence

Code: MIT (see `LICENSE`). Tables and figures: CC BY 4.0.
