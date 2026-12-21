"""
Dış test kümeleri için gri (png_gri) önbellekler — TEKNOFEST png_gri yolu ile aynı biçim:
{"id": [...], "x": uint8 (N, 3, 224, 224)}, tek gri kanal üç kez yinelenmiş.

1. Pencere kalibrasyonu: TEKNOFEST'in resmî PNG'leri hangi BT penceresiyle üretilmiş? Aynı kesitin DICOM'u (HU) ile
   PNG gri değeri arasındaki doğrusal ilişkiden merkez/genişlik kestirilir (veri/dis/pencere.json). DICOM'lu dış kümeler
   (RSNA dış test, AISD) bu pencereyle griye çevrilir; böylece TEKNOFEST png_gri ile aynı görünümü alırlar.
2. León (Zenodo 10.5281/zenodo.21162781): JPEG, önceden pencerelenmiş; kare olmadığı için siyahla kareye tamamlanır.
   Etiketler dis/leon_etiket.csv (CAULE-ANOM.xlsx'ten; eşleme: 3 InmeYok, 1/2/1.2 Iskemi, 4 Kanama, 2.4/1.4 dışarıda).
3. RSNA dış test: rsna_simulasyon.py'nin seçtiği 4.000 kesit (bolumler_v3/rsna_dis/ornek.csv).
4. AISD (github.com/GriffinLiang/AISD): CT DICOM'ları (dicom-*/<hasta>/CT/*.dcm) aynı pencereyle griye çevrilir.
   Kesit etiketleri mask/<hasta>/NNN.png'den: maske kesitleri image/<hasta>/NNN.png ile birebir hizalı; DICOM'lar
   InstanceNumber'a göre sıralanınca NNN = sıra no. Sıranın doğruluğu her hastada kesit sayısı ve image PNG ile
   korelasyonla denetlenir; tutmayan hasta dışarıda bırakılır. Maske kodları (README): 1 eski enfarkt, 2 net akut,
   3 bulanık akut, 4 BT'de görünmeyen akut, 5 enfarkt.  Kural (en az ESIK_PIKSEL piksel, 512x512'de):
     2/3/5 varsa -> Iskemi;  yalnız 4 varsa -> Gorunmez (ayrı raporlanır);  yalnız 1 ya da hiç yoksa -> InmeYok.

5. Uyumlaştırılmış kopyalar (önişleme kontrolü: León'da kafalar küçük, AISD'de büyük; AISD dokusu ~6 HU parlak):
     leon_u  : ölçek uyumu        aisd_u : ölçek uyumu        aisd_uy : ölçek + yoğunluk uyumu
   Ölçek: her kesitte kafa maskesi (gri > 30, açma ile ince masa yayları ayrılır, en büyük bileşen, delikler dolu);
   kafa boyutu = maske kutusunun büyük kenarı / görüntü kenarı. Hedef = TEKNOFEST kesitlerindeki kafa boyutunun %90'lık
   değeri (en geniş kesitler). Çarpan HASTA başına sabittir: hedef / hastanın kesitlerindeki %90'lık değer (kesit başına
   ölçekleme tepe kesitlerini aşırı büyütürdü). Kesit, kafa merkezinde kenarı (görüntü kenarı / çarpan) olan bir kareyle
   kırpılır (taşan yer siyah) ve 224'e indirilir. RSNA'nın kafa boyutu TEKNOFEST'le aynı olduğu için kopyası yok.
   Yoğunluk (yalnız aisd_uy): HU'dan, onisleme/ozet.csv'deki doku medyanı farkı (AISD − TEKNOFEST) HU'ya çevrilip çıkarılır.
   Kimlikler özgün kümeyle aynıdır; etiketler özgün kümenin etiket dosyasından gelir.

Kullanım: python dis/dis_hazirla.py [--kumeler leon rsna_dis aisd leon_u aisd_u aisd_uy] [--boyut 224]
"""
import argparse, glob, json, os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd, torch
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import ayarlar as A

DIS = os.path.join(A.VERI, "dis")
CEKIRDEK = int(os.environ.get("SLURM_CPUS_ON_NODE", os.cpu_count()))


def hu(yol):
    import pydicom
    d = pydicom.dcmread(yol)
    a = d.pixel_array.astype(np.float32)
    ic, eg = float(d.get("RescaleIntercept", 0)), float(d.get("RescaleSlope", 1))
    if int(d.get("BitsStored", 16)) == 12 and int(d.get("PixelRepresentation", 0)) == 0 and ic > -100:
        a = a.copy(); a[a >= 2048] -= 4096; ic = -1024.0            # RSNA 12-bit hatalı başlık düzeltmesi
    return a * eg + ic


def _kare(im):
    w, h = im.size
    if w == h: return im
    s = max(w, h); k = Image.new("L", (s, s), 0); k.paste(im, ((s - w) // 2, (s - h) // 2)); return k


def _gri3(im, boyut):
    im = _kare(im)
    if im.size != (boyut, boyut): im = im.resize((boyut, boyut), Image.BICUBIC)
    a = np.asarray(im); return np.repeat(a[None], 3, 0).copy()


def _dicom_gri(is_):
    yol, boyut, c, w = is_
    g = (np.clip((hu(yol) - (c - w / 2)) / w, 0, 1) * 255).round().astype(np.uint8)
    return _gri3(Image.fromarray(g), boyut)


def _jpeg_gri(is_):
    yol, boyut = is_
    return _gri3(Image.open(yol).convert("L"), boyut)


# ------------------------------------------------------------------ uyumlaştırma
def bas_kutusu(g):
    """g: uint8 2B gri. Kafa maskesinin kutusu: (merkez_y, merkez_x, büyük_kenar) piksel; bulunamazsa None."""
    from scipy import ndimage as ndi
    m = g > 30
    m = ndi.binary_opening(m, iterations=max(1, round(min(g.shape) / 170)))
    lab, n = ndi.label(m)
    if n == 0: return None
    k = 1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1))))
    ys, xs = np.nonzero(ndi.binary_fill_holes(lab == k))
    if len(ys) < 0.002 * g.size: return None
    return (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2, max(ys.max() - ys.min(), xs.max() - xs.min()) + 1


def _kirp_olcekle(g, kutu, carpan, boyut):
    """Kafa merkezli, kenarı (görüntü kenarı / çarpan) olan kare; taşan yer siyah; boyut'a indirgenir."""
    im = Image.fromarray(g); S = max(g.shape)
    if kutu is None or not np.isfinite(carpan): return _gri3(im, boyut)
    cy, cx, _ = kutu; k = S / carpan
    kutu_ = (int(round(cx - k / 2)), int(round(cy - k / 2)), int(round(cx + k / 2)), int(round(cy + k / 2)))
    return _gri3(im.crop(kutu_), boyut)


def _leon_gri(yol):
    return np.asarray(_kare(Image.open(yol).convert("L")))


def _aisd_gri(yol, c, w, kayma):
    return (np.clip((hu(yol) - kayma - (c - w / 2)) / w, 0, 1) * 255).round().astype(np.uint8)


def _olc_is(is_):
    tur, yol, c, w, kayma = is_
    g = _leon_gri(yol) if tur == "leon" else _aisd_gri(yol, c, w, kayma)
    b = bas_kutusu(g)
    return None if b is None else b[2] / max(g.shape)


def _uyum_is(is_):
    tur, yol, c, w, kayma, carpan, boyut = is_
    g = _leon_gri(yol) if tur == "leon" else _aisd_gri(yol, c, w, kayma)
    return _kirp_olcekle(g, bas_kutusu(g), carpan, boyut)


def teknofest_hedef(P):
    hedef = os.path.join(DIS, "uyum_hedef.json")
    if os.path.exists(hedef): return json.load(open(hedef))
    d = torch.load(os.path.join(A.ONBELLEK_DIR, "teknofest_png_gri_224.pt"), map_location="cpu")
    oran = [v for v in P.map(_teknofest_olc, [g.numpy() for g in d["x"][:, 0]], chunksize=64) if v is not None]
    s = dict(kafa_q90=float(np.quantile(oran, 0.9)), kafa_q50=float(np.median(oran)), n=len(oran))
    json.dump(s, open(hedef, "w"), indent=1); print("TEKNOFEST kafa boyutu hedefi:", s, flush=True)
    return s


def _teknofest_olc(g):
    b = bas_kutusu(g); return None if b is None else b[2] / max(g.shape)


def uyumlu_kume(P, ad, tur, E, yollar, c, w, kayma, hedef, boyut):
    """E: id, hasta sütunlu tablo; yollar: id -> kaynak dosya. Hasta başına çarpanla kırp-ölçekle."""
    oran = P.map(_olc_is, [(tur, yollar[i], c, w, kayma) for i in E.id], chunksize=8)
    E = E.assign(kafa=[np.nan if v is None else v for v in oran])
    q = E.groupby("hasta").kafa.quantile(0.9)
    E["carpan"] = E.hasta.map(hedef / q)
    x = np.stack(P.map(_uyum_is, [(tur, yollar[i], c, w, kayma, cp, boyut) for i, cp in zip(E.id, E.carpan)], chunksize=8))
    kaydet({"id": list(E.id), "x": torch.from_numpy(x)}, f"{ad}_png_gri_{boyut}.pt")
    E[["id", "hasta", "kafa", "carpan"]].to_csv(os.path.join(DIS, f"{ad}_uyum.csv"), index=False)
    print(f"{ad}: hasta çarpanı medyan {E.groupby('hasta').carpan.first().median():.3f} "
          f"(%10 {E.groupby('hasta').carpan.first().quantile(0.1):.3f}, %90 {E.groupby('hasta').carpan.first().quantile(0.9):.3f}); "
          f"kafa bulunamayan kesit {int(E.kafa.isna().sum())}", flush=True)


def _aisd_sirala(d):
    import pydicom
    dc = sorted(glob.glob(os.path.join(d, "*.dcm")))
    return sorted(dc, key=lambda f: int(pydicom.dcmread(f, stop_before_pixels=True).get("InstanceNumber", 0)))


def _cift(is_):
    """Kalibrasyon: bir kesitin (HU, PNG gri) piksel çiftlerinden doygun olmayanları döndür."""
    dcm, png = is_
    h = hu(dcm); p = np.asarray(Image.open(png).convert("L")).astype(np.float32)
    if p.shape != h.shape: return None
    m = (p > 5) & (p < 250)
    r = np.random.default_rng(0).choice(np.flatnonzero(m), min(2000, int(m.sum())), replace=False) if m.sum() > 100 else []
    return h.ravel()[r], p.ravel()[r]


def kalibrasyon():
    hedef = os.path.join(DIS, "pencere.json")
    if os.path.exists(hedef): return json.load(open(hedef))
    raw = os.path.join(A.VERI, "raw", "acik")
    dcm = {os.path.splitext(os.path.basename(f))[0]: f for f in glob.glob(os.path.join(raw, "**", "*.dcm"), recursive=True)}
    png = {os.path.splitext(os.path.basename(f))[0]: f
           for f in glob.glob(os.path.join(raw, "**", "*.png"), recursive=True) if "OVERLAY" not in f and "MASK" not in f}
    ort = sorted(set(dcm) & set(png)); r = np.random.default_rng(2026)
    sec = list(r.choice(ort, min(300, len(ort)), replace=False))
    with Pool(CEKIRDEK) as P: R = [v for v in P.map(_cift, [(dcm[i], png[i]) for i in sec]) if v is not None]
    H = np.concatenate([v[0] for v in R]); G = np.concatenate([v[1] for v in R])
    a, b = np.polyfit(H, G, 1)                     # G ≈ a*HU + b  →  pencere [lo, hi] = [-b/a, (255-b)/a]
    lo, hi = -b / a, (255 - b) / a
    art = G - (a * H + b)
    s = dict(merkez=float((lo + hi) / 2), genislik=float(hi - lo), n_kesit=len(R), n_piksel=int(len(H)),
             artik_ss=float(art.std()), r2=float(1 - art.var() / G.var()))
    os.makedirs(DIS, exist_ok=True); json.dump(s, open(hedef, "w"), indent=1)
    print("pencere kalibrasyonu:", s, flush=True)
    return s


ESIK_PIKSEL = 10


def _aisd_hasta(is_):
    """Bir AISD hastası: DICOM sırası ile image/mask PNG'lerini eşle, denetle, gri kesitleri ve etiketleri döndür."""
    import pydicom
    hid, dcm_dir, img_dir, msk_dir, boyut, c, w = is_
    try:
        dc = sorted(glob.glob(os.path.join(dcm_dir, "*.dcm")))
        dc = sorted(dc, key=lambda f: int(pydicom.dcmread(f, stop_before_pixels=True).get("InstanceNumber", 0)))
        im = sorted(glob.glob(os.path.join(img_dir, "*.png")))
        if len(dc) != len(im): return hid, None, f"kesit sayısı uyuşmuyor DICOM {len(dc)} / PNG {len(im)}"
        # sıra denetimi: üç kesitte pencereli DICOM ile image PNG korelasyonu
        r = []
        for j in sorted({len(dc) // 4, len(dc) // 2, 3 * len(dc) // 4}):
            p = np.asarray(Image.open(im[j]).convert("L"), np.float32)
            h = hu(dc[j])
            if h.shape != p.shape: return hid, None, f"boyut uyuşmuyor {h.shape} / {p.shape}"
            r.append(np.corrcoef(np.clip(h, -100, 200).ravel(), p.ravel())[0, 1])
        if min(r) < 0.8: return hid, None, f"sıra/korelasyon şüpheli {np.round(r, 2)}"
        X, S = [], []
        for j, f in enumerate(dc):
            g = (np.clip((hu(f) - (c - w / 2)) / w, 0, 1) * 255).round().astype(np.uint8)
            X.append(_gri3(Image.fromarray(g), boyut))
            m = np.asarray(Image.open(os.path.join(msk_dir, os.path.basename(im[j]))))
            n = {k: int((m == k).sum()) for k in range(1, 6)}
            akut = n[2] + n[3] + n[5]
            et = "Iskemi" if akut >= ESIK_PIKSEL else ("Gorunmez" if n[4] >= ESIK_PIKSEL else "InmeYok")
            S.append(dict(id=f"{hid}_{j:03d}", hasta=hid, kesit=j, etiket=et, akut_piksel=akut, eski_piksel=n[1],
                          gorunmez_piksel=n[4], kalinlik=float(pydicom.dcmread(f, stop_before_pixels=True).get("SliceThickness", 0))))
        return hid, (np.stack(X), S), f"tamam ({len(dc)} kesit, r={np.round(min(r), 2)})"
    except Exception as e:
        return hid, None, f"hata {type(e).__name__}: {str(e)[:120]}"


def kaydet(d, ad):
    yol = os.path.join(A.ONBELLEK_DIR, ad); tmp = yol + f".tmp{os.getpid()}"
    torch.save(d, tmp); os.replace(tmp, yol); print(f"{yol}: {tuple(d['x'].shape)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kumeler", nargs="+", default=["leon", "rsna_dis", "aisd"],
                    choices=["leon", "rsna_dis", "aisd", "leon_u", "aisd_u", "aisd_uy"])
    ap.add_argument("--boyut", type=int, default=224)
    a = ap.parse_args()
    os.makedirs(A.ONBELLEK_DIR, exist_ok=True)
    pen = kalibrasyon(); c, w = pen["merkez"], pen["genislik"]
    with Pool(CEKIRDEK) as P:
        if "leon" in a.kumeler:
            E = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "leon_etiket.csv"), dtype={"id": str, "hasta": str})
            E = E[E.etiket != "Disarida"].reset_index(drop=True)
            jd = os.path.join(DIS, "leon", "acik", "NCCT Images")
            E = E[[os.path.exists(os.path.join(jd, i + ".jpg")) for i in E.id]].reset_index(drop=True)
            x = np.stack(P.map(_jpeg_gri, [(os.path.join(jd, i + ".jpg"), a.boyut) for i in E.id], chunksize=16))
            kaydet({"id": list(E.id), "x": torch.from_numpy(x)}, f"leon_png_gri_{a.boyut}.pt")
            E.to_csv(os.path.join(DIS, "leon", "etiket.csv"), index=False)
            print("León:", E.etiket.value_counts().to_dict(), "hasta", E.hasta.nunique(), flush=True)
        if "rsna_dis" in a.kumeler:
            O = pd.read_csv(os.path.join(A.BOLUM_DIR, "rsna_dis", "ornek.csv"), dtype={"hasta": str})
            dd = os.path.join(A.VERI, "rsna_secim", "dcm")
            x = np.stack(P.map(_dicom_gri, [(os.path.join(dd, i + ".dcm"), a.boyut, c, w) for i in O.id], chunksize=16))
            kaydet({"id": list(O.id), "x": torch.from_numpy(x)}, f"rsna_dis_png_gri_{a.boyut}.pt")
            print("RSNA dış:", O.etiket.value_counts().to_dict(), "hasta", O.hasta.nunique(), flush=True)
        if "aisd" in a.kumeler:
            k = os.path.join(DIS, "aisd", "acik")
            hastalar = sorted(os.listdir(os.path.join(k, "image")))
            ct = {os.path.basename(os.path.dirname(d)): d for d in glob.glob(os.path.join(k, "dicom-*", "*", "CT"))}
            isler = [(h, ct.get(h, ""), os.path.join(k, "image", h), os.path.join(k, "mask", h), a.boyut, c, w)
                     for h in hastalar]
            R = P.map(_aisd_hasta, isler, chunksize=1)
            X, S, rap = [], [], []
            for hid, v, msg in R:
                rap.append(dict(hasta=hid, durum=msg))
                if v is not None: X.append(v[0]); S += v[1]
            pd.DataFrame(rap).to_csv(os.path.join(DIS, "aisd", "eslesme_raporu.csv"), index=False)
            print("AISD eşleşme:", sum(v is not None for _, v, _ in R), "/", len(R), "hasta tamam", flush=True)
            for r_ in rap:
                if not r_["durum"].startswith("tamam"): print("   dışarıda:", r_["hasta"], r_["durum"], flush=True)
            E = pd.DataFrame(S); E.to_csv(os.path.join(DIS, "aisd", "etiket.csv"), index=False)
            kaydet({"id": list(E.id), "x": torch.from_numpy(np.concatenate(X))}, f"aisd_png_gri_{a.boyut}.pt")
            print("AISD:", E.etiket.value_counts().to_dict(), "hasta", E.hasta.nunique(),
                  "| iskemili hasta", E[E.etiket == "Iskemi"].hasta.nunique(),
                  "| kalınlık", E.kalinlik.value_counts().head(4).to_dict(), flush=True)
        uyum = [k for k in a.kumeler if k in ("leon_u", "aisd_u", "aisd_uy")]
        if uyum:
            hedef = teknofest_hedef(P)["kafa_q90"]
        if "leon_u" in uyum:
            E = pd.read_csv(os.path.join(DIS, "leon", "etiket.csv"), dtype={"id": str, "hasta": str})
            jd = os.path.join(DIS, "leon", "acik", "NCCT Images")
            uyumlu_kume(P, "leon_u", "leon", E, {i: os.path.join(jd, i + ".jpg") for i in E.id}, c, w, 0.0, hedef, a.boyut)
        if "aisd_u" in uyum or "aisd_uy" in uyum:
            E = pd.read_csv(os.path.join(DIS, "aisd", "etiket.csv"), dtype={"id": str, "hasta": str})
            k = os.path.join(DIS, "aisd", "acik")
            ct = {os.path.basename(os.path.dirname(d)): d for d in glob.glob(os.path.join(k, "dicom-*", "*", "CT"))}
            yollar = {}                           # aisd adımındaki sırayla aynı: InstanceNumber (hasta başına paralel)
            hl = sorted(E.hasta.unique())
            for h, dc in zip(hl, P.map(_aisd_sirala, [ct[h] for h in hl], chunksize=1)):
                G = E[E.hasta == h]
                for i, j in zip(G.id, G.kesit.astype(int)): yollar[i] = dc[j]
            if "aisd_u" in uyum:
                uyumlu_kume(P, "aisd_u", "aisd", E, yollar, c, w, 0.0, hedef, a.boyut)
            if "aisd_uy" in uyum:
                O = pd.read_csv(os.path.join(DIS, "onisleme", "ozet.csv")).set_index("kume")
                kayma = float((O.loc["aisd", "doku_medyan_q50"] - O.loc["teknofest", "doku_medyan_q50"]) * w / 255)
                print(f"aisd_uy: yoğunluk kayması {kayma:.2f} HU çıkarılıyor", flush=True)
                json.dump(dict(kayma_hu=kayma), open(os.path.join(DIS, "aisd_uy_kayma.json"), "w"))
                uyumlu_kume(P, "aisd_uy", "aisd", E, yollar, c, w, kayma, hedef, a.boyut)


if __name__ == "__main__":
    main()
