"""Bölme ve gruplama için ortak araçlar (TEKNOFEST ve RSNA simülasyonu aynı kodu kullanır)."""
import os
from multiprocessing import Pool
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
import ayarlar as A

RS = 2026
CEKIRDEK = int(os.environ.get("SLURM_CPUS_ON_NODE", os.cpu_count() or 4))


class UF:
    def __init__(self, n): self.p = np.arange(n)
    def f(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]; i = self.p[i]
        return i
    def u(self, i, j):
        a, b = self.f(i), self.f(j)
        if a != b: self.p[max(a, b)] = min(a, b)
    def etiket(self): return np.array([self.f(i) for i in range(len(self.p))])


def grup_ozeti(g, ad=""):
    s = pd.Series(g).value_counts()
    return dict(ad=ad, grup=len(s), tekil=int((s == 1).sum()), en_buyuk=int(s.max()), en_buyuk_oran=float(s.max() / len(g)))


# ------------------------------------------------------------------ yakın kopya
def gommeler(X, model="vit_small_patch14_reg4_dinov2.lvd142m", bs=256):
    """X: uint8 (N,3,S,S). DINOv2-S özellikleri, L2 normalize. GPU varsa GPU'da."""
    import torch, timm
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = timm.create_model(model, pretrained=True, num_classes=0, img_size=X.shape[-1]).to(dev).eval()
    cfg = timm.data.resolve_data_config({}, model=m)
    mu = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1); sd = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)
    out = []
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        for k in range(0, len(X), bs):
            x = (X[k:k + bs].to(dev).float() / 255 - mu) / sd
            out.append(torch.nn.functional.normalize(m(x).float(), dim=1).cpu())
    return torch.cat(out).numpy()


def komsular(E, k=15):
    from sklearn.neighbors import NearestNeighbors
    return NearestNeighbors(n_neighbors=k + 1, metric="cosine", n_jobs=CEKIRDEK).fit(E).kneighbors(E)


def yakin_kopya_gruplari(E, esik, k=15, nn=None):
    """Karşılıklı en yakın komşu (k) olan ve kosinüs benzerliği >= esik olan kesitler aynı gruba girer.
    nn: önceden hesaplanmış (dist, ind) — eşik taramasında tekrar hesaplamamak için."""
    n = len(E)
    dist, ind = nn if nn is not None else komsular(E, k)
    komsu = [set(ind[i, 1:]) for i in range(n)]
    uf = UF(n)
    for i in range(n):
        for d, j in zip(dist[i, 1:], ind[i, 1:]):
            if 1 - d >= esik and i in komsu[j]: uf.u(i, j)
    return uf.etiket()


# ------------------------------------------------------------------ katlar
def katlar(y, g=None):
    """5 dış kat + her dış kat için ~%14 iç doğrulama (7'de 1). g=None -> grupsuz (kesit düzeyi)."""
    n = len(y); dis = np.full(n, -1); ic = np.zeros((n, 5), dtype=int)
    sp = (StratifiedKFold(5, shuffle=True, random_state=RS).split(np.zeros(n), y) if g is None else
          StratifiedGroupKFold(5, shuffle=True, random_state=RS).split(np.zeros(n), y, g))
    for k, (_, te) in enumerate(sp): dis[te] = k
    for k in range(5):
        h = np.where(dis != k)[0]
        sp2 = (StratifiedKFold(7, shuffle=True, random_state=RS + k).split(h, y[h]) if g is None else
               StratifiedGroupKFold(7, shuffle=True, random_state=RS + k).split(h, y[h], g[h]))
        _, va = next(iter(sp2)); ic[h[va], k] = 1
    if g is not None:
        assert pd.DataFrame({"g": g, "k": dis}).groupby("g").k.nunique().max() == 1, "grup birden fazla dış katta"
    return dis, ic


def katlari_yaz(yol, ids, y, g, dis, ic):
    D = pd.DataFrame({"id": ids, "etiket": y, "grup": g if g is not None else np.arange(len(y)), "dis_kat": dis})
    for k in range(5): D[f"ic{k}"] = ic[:, k]
    D.to_csv(yol, index=False)
    return pd.crosstab(D.dis_kat, D.etiket)


# ------------------------------------------------------------------ DICOM
SABIT_ALANLAR = ["SliceThickness", "Rows", "Columns", "PixelSpacing", "KVP", "ConvolutionKernel", "Manufacturer",
                 "ManufacturerModelName", "WindowCenter", "WindowWidth", "RescaleIntercept", "RescaleSlope",
                 "BitsStored", "PixelRepresentation", "FilterType", "ReconstructionDiameter", "SpiralPitchFactor",
                 "GantryDetectorTilt", "StationName", "InstitutionName", "PatientID", "StudyInstanceUID",
                 "SeriesInstanceUID", "ImagePositionPatient"]


def _baslik(yol):
    import pydicom
    try:
        d = pydicom.dcmread(yol, stop_before_pixels=True)
    except Exception as e:
        return {"_hata": str(e)[:80]}
    r = {}
    for a in SABIT_ALANLAR:
        v = d.get(a, None)
        if v is None: continue
        if isinstance(v, pydicom.multival.MultiValue): v = "|".join(f"{float(x):.4g}" if _sayi(x) else str(x) for x in v)
        r[a] = str(v)
    return r


def _sayi(x):
    try: float(x); return True
    except Exception: return False


def basliklar(yollar):
    with Pool(CEKIRDEK) as p:
        return pd.DataFrame(p.map(_baslik, yollar, chunksize=64))


def hu3(yol, boyut, pencereler=A.PENCERELER):
    """DICOM -> HU -> üç pencere -> uint8 (3, boyut, boyut). RSNA'daki bilinen kayma hatası düzeltilir."""
    import pydicom
    from PIL import Image
    d = pydicom.dcmread(yol)
    a = d.pixel_array.astype(np.float32)
    ic, eg = float(d.get("RescaleIntercept", 0)), float(d.get("RescaleSlope", 1))
    if int(d.get("BitsStored", 16)) == 12 and int(d.get("PixelRepresentation", 0)) == 0 and ic > -100:
        a = a.copy(); a[a >= 2048] -= 4096; ic = -1024.0            # RSNA 12-bit hatalı başlık düzeltmesi
    h = a * eg + ic
    kan = [(np.clip((h - (c - w / 2)) / w, 0, 1) * 255).round().astype(np.uint8) for c, w in pencereler]
    im = Image.fromarray(np.stack(kan, -1))
    if im.size != (boyut, boyut): im = im.resize((boyut, boyut), Image.BICUBIC)
    return np.asarray(im).transpose(2, 0, 1).copy()
