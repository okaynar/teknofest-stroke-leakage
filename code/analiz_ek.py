"""Ek analizler (açık noktalar 54, 55, 56, 60). Yalnız okur; eğitim yapmaz, GPU kullanmaz.

Girdi : sonuclar/teknofest/G1_hu3_224_wce/<model>/t<tohum>/k<kat>/{lojit_dis.csv, lojit_test.csv, ozet.json}
        kod/bolme.csv, veri/raw/acik/Test1|Test2 (MASKS, DICOM, ASAMA1 cevap dosyası), veri/maskeler_train/<id>.png
Çıktı : sonuclar/analiz/teknofest/G1_hu3_224_wce_ek/*.csv ve rapor.txt

1) test1_ikili.csv      : Test1 resmî ikili anahtarla inme var/yok (p_inme = p_iskemi + p_kanama); 200 ve 192 (512x512) kesit.
                           Eşikler: 0,5 ve modelin kendi CV (dış kat) olasılıklarında Youden ile seçilen eşik (testten bağımsız).
2) test_287.csv         : Test1'in 8 standart dışı kesiti de çıkarılınca (yarışmayla aynı küme) üç sınıflı makro-F1.
3) hata_*.csv           : CV dış kat tahminlerinde karışıklık matrisi, lezyon alanı, kesit kalınlığı ve 512 olmayan kesitlere göre başarı;
                           resmî testte lezyon alanına göre duyarlılık.
4) test1_maske_kontrol.csv : Test1 maskelerindeki sınıf değerleri, bolme.csv etiketi ve resmî ikili anahtar (boş maskeli inmeli kesitler).
"""
import glob, json, os, re, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from PIL import Image
from sklearn.metrics import f1_score, roc_auc_score, roc_curve, confusion_matrix
import ayarlar as A

DENEY = "G1_hu3_224_wce"
KOK_SONUC = os.path.join(A.SONUC_DIR, "teknofest", DENEY)
CIKTI = os.path.join(A.SONUC_DIR, "analiz", "teknofest", DENEY + "_ek")
os.makedirs(CIKTI, exist_ok=True)
TEST2_DISLANAN = {"10965", "13347", "16961"}
RNG = np.random.default_rng(2026)
CEK = int(os.environ.get("SLURM_CPUS_ON_NODE", os.cpu_count() or 4))
rapor = open(os.path.join(CIKTI, "rapor.txt"), "w")


def yaz(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); rapor.write(s + "\n"); rapor.flush()


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def oku_kosu(model, tohum, kat):
    d = os.path.join(KOK_SONUC, model, f"t{tohum}", f"k{kat}")
    T = json.load(open(os.path.join(d, "ozet.json")))["sicaklik"]
    out = {}
    for ad in ["dis", "test"]:
        L = pd.read_csv(os.path.join(d, f"lojit_{ad}.csv"), dtype={"id": str})
        L[["p0", "p1", "p2"]] = softmax(L[["z0", "z1", "z2"]].values / T)
        out[ad] = L
    return out


# ------------------------------------------------------------------ bolme ve meta
B = pd.read_csv(A.BOLME_CSV, dtype={"id": str})
B["std512"] = B["std512"].astype(str).str.lower().eq("true")
modeller = sorted(m for m in os.listdir(KOK_SONUC) if os.path.isdir(os.path.join(KOK_SONUC, m)))
yaz("deney:", DENEY, "| modeller:", len(modeller), modeller)

# ------------------------------------------------------------------ ham dosyalar (Test1/Test2)
def dosyalar(kok):
    D = {}
    for yol in glob.glob(os.path.join(kok, "**", "*"), recursive=True):
        if not os.path.isfile(yol): continue
        ad, uz = os.path.splitext(os.path.basename(yol)); uz = uz.lower(); ust = yol.upper()
        tur = "maske" if "MASK" in ust else "overlay" if "OVERLAY" in ust else "dcm" if uz == ".dcm" else "png" if uz == ".png" else None
        if tur and re.fullmatch(r"\d+", ad): D.setdefault(ad, {})[tur] = yol
    return D

HAM = {}
for k in ["Test1", "Test2"]:
    HAM.update(dosyalar(os.path.join(A.RAW, k)))
yaz("test ham dosya:", len(HAM), "| maskeli:", sum("maske" in v for v in HAM.values()))
cevap = [p for p in glob.glob(os.path.join(A.RAW, "**", "*.txt"), recursive=True) if "cevap" in p.lower() or "ASAMA1" in p.upper()]
yedek = os.path.join(A.KOK, "kod", "ASAMA1_Cevaplar.txt")     # ham klasörde yoksa yüklenen kopya
if not cevap and os.path.exists(yedek): cevap = [yedek]
yaz("cevap dosyaları:", cevap)

# ------------------------------------------------------------------ 4) Test1 maske kontrolü
def maske_bilgi(yol):
    m = np.array(Image.open(yol))
    if m.ndim == 3: m = m[..., 0]
    u, c = np.unique(m, return_counts=True)
    return dict(degerler=";".join(f"{int(a)}:{int(b)}" for a, b in zip(u, c)), alan=float((m > 0).mean()))

anahtar = None
if cevap:
    S = pd.read_csv(cevap[0], sep=None, engine="python", dtype=str, encoding_errors="replace")
    S.columns = ["id", "inme_var"] + list(S.columns[2:])
    anahtar = dict(zip(S.id.str.strip(), S.inme_var.astype(int)))
    yaz("resmî ikili anahtar:", len(anahtar), "kesit; inme var:", sum(anahtar.values()))

test = B[B.split.isin(["test1", "test2"])].copy()
satir = []
for r in test.itertuples():
    h = HAM.get(r.id, {})
    mb = maske_bilgi(h["maske"]) if "maske" in h else dict(degerler="maske_yok", alan=np.nan)
    satir.append(dict(id=r.id, split=r.split, label3=r.label3, kullan=r.kullan, std512=r.std512,
                      resmi_ikili=(anahtar or {}).get(r.id, np.nan), **mb))
MK = pd.DataFrame(satir)
MK.to_csv(os.path.join(CIKTI, "test1_maske_kontrol.csv"), index=False)
t1 = MK[MK.split == "test1"]
yaz("\n== Test1 maske kontrolü")
yaz("maske değer kümeleri (ilk 10):", t1.degerler.str.replace(r":\d+", "", regex=True).value_counts().head(10).to_dict())
if anahtar:
    yaz("label3 x resmî ikili:\n", pd.crosstab(t1.label3, t1.resmi_ikili).to_string())
    bos = t1[(t1.resmi_ikili == 1) & ((t1.alan == 0) | t1.alan.isna())]
    yaz(f"resmî 'inme var' ama maskesi boş/yok: {len(bos)} kesit ->", bos[["id", "label3", "degerler"]].to_dict("records"))

# ------------------------------------------------------------------ tahminler
def topla(model):
    dis, tst = [], []
    for t in A.TOHUMLAR:
        ks = [oku_kosu(model, t, k) for k in range(5)]
        D = pd.concat([k["dis"] for k in ks]); D["tohum"] = t; dis.append(D)
        P = sum(k["test"][["p0", "p1", "p2"]].values for k in ks) / 5      # 5 kat modelinin T ölçekli olasılık ortalaması
        E = ks[0]["test"][["id", "y"]].copy(); E[["p0", "p1", "p2"]] = P; E["tohum"] = t; tst.append(E)
    return model, pd.concat(dis), pd.concat(tst)

with Pool(min(CEK, len(modeller))) as p:
    TAH = {m: (d, t) for m, d, t in p.map(topla, modeller)}

def youden(y, s):
    f, t, e = roc_curve(y, s); return float(e[np.argmax(t - f)])

# ------------------------------------------------------------------ 1) Test1 ikili
yaz("\n== 1) Test1 resmî ikili değerlendirme")
r1 = []
for m, (D, T) in TAH.items():
    for t in A.TOHUMLAR:
        Dt = D[D.tohum == t]; esik_cv = youden((Dt.y > 0).astype(int), Dt.p1 + Dt.p2)
        Tt = T[(T.tohum == t)].merge(B[["id", "split", "std512"]], on="id")
        Tt = Tt[Tt.split == "test1"].copy()
        Tt["y_bin"] = Tt.id.map(anahtar) if anahtar else (Tt.y > 0).astype(int)
        for alt, S in [("200", Tt), ("192_512", Tt[Tt.std512])]:
            yb, s = S.y_bin.values.astype(int), (S.p1 + S.p2).values
            auc = roc_auc_score(yb, s)
            bs = [roc_auc_score(yb[i], s[i]) for i in (RNG.integers(0, len(yb), len(yb)) for _ in range(2000)) if 0 < yb[i].sum() < len(i)]
            d = dict(model=m, tohum=t, alt_kume=alt, n=len(yb), n_inme=int(yb.sum()), auroc=auc,
                     auroc_alt=np.percentile(bs, 2.5), auroc_ust=np.percentile(bs, 97.5), esik_cv=esik_cv)
            for ad, e in [("05", 0.5), ("cv", esik_cv)]:
                yh = (s >= e).astype(int)
                d[f"duy_{ad}"] = (yh[yb == 1] == 1).mean(); d[f"ozg_{ad}"] = (yh[yb == 0] == 0).mean()
            r1.append(d)
R1 = pd.DataFrame(r1); R1.to_csv(os.path.join(CIKTI, "test1_ikili.csv"), index=False)
yaz(R1.groupby(["alt_kume", "model"])[["auroc", "duy_05", "ozg_05", "duy_cv", "ozg_cv"]].mean().round(3).to_string())

# ------------------------------------------------------------------ 2) 287 kesitlik yarışma kümesi
yaz("\n== 2) Test: 298 / 295 / 287 kesit üç sınıflı makro-F1 (tohum ortalaması)")
r2 = []
for m, (D, T) in TAH.items():
    for t in A.TOHUMLAR:
        Tt = T[T.tohum == t].merge(B[["id", "split", "std512"]], on="id")
        for alt, S in [("298", Tt), ("295", Tt[~Tt.id.isin(TEST2_DISLANAN)]),
                       ("287", Tt[~Tt.id.isin(TEST2_DISLANAN) & ~((Tt.split == "test1") & ~Tt.std512)])]:
            yh = S[["p0", "p1", "p2"]].values.argmax(1)
            r2.append(dict(model=m, tohum=t, alt_kume=alt, n=len(S), makro_f1=f1_score(S.y, yh, average="macro")))
R2 = pd.DataFrame(r2); R2.to_csv(os.path.join(CIKTI, "test_287.csv"), index=False)
yaz(R2.groupby(["model", "alt_kume"]).makro_f1.mean().unstack().round(3).to_string())

# ------------------------------------------------------------------ 3) hata analizi
yaz("\n== 3) Hata analizi")
# kesit kalınlığı ve lezyon alanı (train: overlay farkı maskesi; test: MASKS)
import pydicom
def kalinlik(yol):
    try: return float(pydicom.dcmread(yol, stop_before_pixels=True).get("SliceThickness", np.nan))
    except Exception: return np.nan
tr_dcm = {}
for yol in glob.glob(os.path.join(A.RAW, "**", "*.dcm"), recursive=True):
    u = yol.upper()
    if any(x in u for x in ["MASK", "OVERLAY", "TEST1", "TEST2"]): continue
    tr_dcm[os.path.splitext(os.path.basename(yol))[0]] = yol
ids = list(tr_dcm)
with Pool(CEK) as p:
    KAL = dict(zip(ids, p.map(kalinlik, [tr_dcm[i] for i in ids], chunksize=64)))
def tr_alan(i):
    y = os.path.join(A.VERI, "maskeler_train", i + ".png")
    return float((np.array(Image.open(y)) > 127).mean()) if os.path.exists(y) else np.nan
les = B[(B.split == "train") & B.label3.isin(["Iskemi", "Kanama"])].id.tolist()
with Pool(CEK) as p:
    ALAN = dict(zip(les, p.map(tr_alan, les, chunksize=64)))
yaz("kalınlık okunan:", sum(np.isfinite(v) for v in KAL.values()), "| train maske alanı:", sum(np.isfinite(v) for v in ALAN.values()))

def alan_dilim(a):
    return pd.cut(a, [-1e-9, 0.005, 0.02, 1.0], labels=["<0.5%", "0.5-2%", ">2%"])
def kal_dilim(k):
    return pd.cut(k, [0, 2.5, 4.9, 5.1, 100], labels=["<=2.5mm", "2.6-4.9mm", "5mm", ">5mm"])

cm_sat, al_sat, kl_sat, sd_sat, ta_sat = [], [], [], [], []
for m, (D, T) in TAH.items():
    D = D.merge(B[["id", "std512"]], on="id"); D["yh"] = D[["p0", "p1", "p2"]].values.argmax(1)
    D["alan"] = D.id.map(ALAN); D["kal"] = D.id.map(KAL)
    for t in A.TOHUMLAR:
        Dt = D[D.tohum == t]
        cm = confusion_matrix(Dt.y, Dt.yh, labels=[0, 1, 2])
        cm_sat.append(dict(model=m, tohum=t, **{f"g{i}_t{j}": int(cm[i, j]) for i in range(3) for j in range(3)}))
        L = Dt[Dt.y > 0].copy(); L["dilim"] = alan_dilim(L.alan)
        for (c, dl), S in L.groupby(["y", "dilim"], observed=True):
            al_sat.append(dict(model=m, tohum=t, sinif=int(c), dilim=str(dl), n=len(S), duyarlilik=(S.yh == c).mean(),
                               inme_yok_denen=(S.yh == 0).mean()))
        Dt = Dt.assign(dilim=kal_dilim(Dt.kal))
        for dl, S in Dt.groupby("dilim", observed=True):
            kl_sat.append(dict(model=m, tohum=t, dilim=str(dl), n=len(S), makro_f1=f1_score(S.y, S.yh, average="macro"),
                               iskemi_duy=(S[S.y == 1].yh == 1).mean() if (S.y == 1).any() else np.nan))
        for st, S in Dt.groupby("std512"):
            sd_sat.append(dict(model=m, tohum=t, std512=bool(st), n=len(S), makro_f1=f1_score(S.y, S.yh, average="macro")))
    # resmî testte lezyon alanı (295 kesit)
    T2 = T.merge(MK[["id", "alan"]], on="id"); T2 = T2[~T2.id.isin(TEST2_DISLANAN) & (T2.y > 0)]
    T2["yh"] = T2[["p0", "p1", "p2"]].values.argmax(1); T2["dilim"] = alan_dilim(T2.alan)
    for (t, c, dl), S in T2.groupby(["tohum", "y", "dilim"], observed=True):
        ta_sat.append(dict(model=m, tohum=t, sinif=int(c), dilim=str(dl), n=len(S), duyarlilik=(S.yh == c).mean()))

CM = pd.DataFrame(cm_sat); CM.to_csv(os.path.join(CIKTI, "hata_karisiklik_cv.csv"), index=False)
g = CM.drop(columns=["model", "tohum"]).sum().values.reshape(3, 3)
yaz("CV karışıklık (tüm model ve tohumlar, satır = gerçek, oran):\n", np.round(g / g.sum(1, keepdims=True), 3))
CM["isk_inme_yok"] = CM.g1_t0 / CM[["g1_t0", "g1_t1", "g1_t2"]].sum(axis=1)
yaz("iskemi -> inme yok oranı, model başına:", CM.groupby("model").isk_inme_yok.mean().round(3).to_dict())
for ad, X, anah in [("hata_alan_cv", al_sat, ["sinif", "dilim"]), ("hata_kalinlik_cv", kl_sat, ["dilim"]),
                    ("hata_512_cv", sd_sat, ["std512"]), ("hata_alan_test", ta_sat, ["sinif", "dilim"])]:
    X = pd.DataFrame(X)
    if X.empty: yaz(f"\n{ad}: veri yok"); continue
    X.to_csv(os.path.join(CIKTI, ad + ".csv"), index=False)
    yaz(f"\n{ad} (model ve tohum ortalaması; n = bir koşudaki kesit sayısı):")
    yaz(X.groupby(anah).agg(n=("n", "mean"), **{c: (c, "mean") for c in X.columns if c not in ["model", "tohum", "n"] + anah}).round(3).to_string())
yaz("\nbitti")
