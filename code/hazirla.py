"""
TEKNOFEST önbellekleri ve overlay maskeleri (çok çekirdekli; düğümün tüm çekirdeklerini kullanır).

  veri/onbellek_v3/teknofest_<girdi>_<boyut>.pt   {"id": [...], "x": uint8 [N,3,S,S]}  (bolme.csv, kullan=True sırası)
  veri/onbellek_v3/L_teknofest_<girdi>_<boyut>.pt overlay kopyaları (A1b literatür protokolü)
  veri/maskeler_train/<id>.png                     overlay − resmî PNG farkından lezyon maskesi (XAI)

hu3 görüntüleri doğrudan DICOM'dan üretilir (bolme_ortak.hu3); png_gri resmî PNG'den.
Kullanım: python hazirla.py --girdi hu3 png_gri --boyut 224 [384]
"""
import argparse, glob, os, time
from multiprocessing import Pool
import numpy as np, pandas as pd, torch
from PIL import Image
import ayarlar as A
import bolme_ortak as B


def oku_png(yol, boyut, rgb=True):
    im = Image.open(yol).convert("RGB" if rgb else "L")
    if im.size != (boyut, boyut): im = im.resize((boyut, boyut), Image.BICUBIC)
    a = np.asarray(im)
    if a.ndim == 2: a = np.repeat(a[..., None], 3, -1)
    return a.transpose(2, 0, 1).copy()


def dizin(kokler, uzanti, alt=None, haric=("MASKS", "OVERLAY")):
    m = {}
    for k in kokler:
        for f in glob.glob(os.path.join(k, "**", "*" + uzanti), recursive=True):
            p = f.replace("\\", "/").split("/")
            if any(h in p for h in haric) and alt not in p: continue
            if alt and alt not in p: continue
            m[os.path.basename(f)[:-len(uzanti)]] = f
    return m


def kaydet(d, yol):
    tmp = yol + f".tmp{os.getpid()}"; torch.save(d, tmp); os.replace(tmp, yol)


def _is(arg):
    tur, yol, boyut, ek = arg
    if tur == "hu3": return B.hu3(yol, boyut)
    if tur == "png": return oku_png(yol, boyut)
    if tur == "maske":
        ov, png, hedef = yol
        o = np.asarray(Image.open(ov).convert("RGB")).astype(int); p = np.asarray(Image.open(png).convert("RGB")).astype(int)
        if o.shape != p.shape: return None
        m = (np.abs(o - p).max(-1) > 30).astype(np.uint8)
        Image.fromarray(m * 255).save(hedef); return float(m.mean())
    if tur == "L_hu3":                      # hu3 görüntüsüne overlay rengini maske piksellerinde bas
        dcm, ov, maske = yol
        h = B.hu3(dcm, boyut); o = oku_png(ov, boyut)
        m = oku_png(maske, boyut, rgb=False)[0] > 127
        h[:, m] = o[:, m]; return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--girdi", nargs="+", default=["hu3", "png_gri"])
    ap.add_argument("--boyut", nargs="+", type=int, default=[224])
    a = ap.parse_args()
    os.makedirs(A.ONBELLEK_DIR, exist_ok=True)
    S = pd.read_csv(A.BOLME_CSV, dtype={"id": str}); S = S[S.kullan].reset_index(drop=True)
    kok = {k: os.path.join(A.RAW, k) for k in ["InmeYok_DICOM", "InmeYok_PNG", "Iskemi", "Kanama", "Test1", "Test2"]}
    dcm = {"train": dizin([kok["InmeYok_DICOM"], kok["Iskemi"], kok["Kanama"]], ".dcm"),
           "test1": dizin([kok["Test1"]], ".dcm"), "test2": dizin([kok["Test2"]], ".dcm")}
    png = {"train": {**dizin([kok["InmeYok_PNG"]], ".png"), **dizin([kok["Iskemi"], kok["Kanama"]], ".png", alt="PNG")},
           "test1": dizin([kok["Test1"]], ".png", alt="PNG"), "test2": dizin([kok["Test2"]], ".png", alt="PNG")}
    print(f"{B.CEKIRDEK} çekirdek", flush=True)
    with Pool(B.CEKIRDEK) as P:
        for g in a.girdi:
            for b in a.boyut:
                hedef = os.path.join(A.ONBELLEK_DIR, f"teknofest_{g}_{b}.pt")
                if os.path.exists(hedef): print("var:", hedef); continue
                t0 = time.time()
                if g == "hu3": isler = [("hu3", dcm[r.split][r.id], b, None) for r in S.itertuples()]
                else: isler = [("png", png[r.split][r.id], b, None) if r.id in png[r.split]
                               else ("hu3", dcm[r.split][r.id], b, None) for r in S.itertuples()]
                x = torch.from_numpy(np.stack(P.map(_is, isler, chunksize=32)))
                kaydet({"id": list(S.id), "x": x}, hedef)
                print(f"{hedef}: {tuple(x.shape)} {time.time()-t0:.0f} s", flush=True)

        ov = dizin([kok["Iskemi"], kok["Kanama"]], ".png", alt="OVERLAY")
        tr = S[(S.split == "train") & S.label3.isin(["Iskemi", "Kanama"])]
        mdir = os.path.join(A.VERI, "maskeler_train"); os.makedirs(mdir, exist_ok=True)
        isler = [("maske", (ov[i], png["train"][i], os.path.join(mdir, i + ".png")), 0, None)
                 for i in tr.id if i in ov and i in png["train"]]
        al = [v for v in P.map(_is, isler, chunksize=16) if v is not None]
        print(f"maske: {len(al)} kesit, alan oranı medyan {np.median(al):.4f}", flush=True)

        for g in a.girdi:
            for b in a.boyut:
                hedef = os.path.join(A.ONBELLEK_DIR, f"L_teknofest_{g}_{b}.pt")
                if os.path.exists(hedef): print("var:", hedef); continue
                ids = [i for i in tr.id if i in ov and os.path.exists(os.path.join(mdir, i + ".png"))]
                if g == "png_gri": isler = [("png", ov[i], b, None) for i in ids]
                else: isler = [("L_hu3", (dcm["train"][i], ov[i], os.path.join(mdir, i + ".png")), b, None) for i in ids]
                x = torch.from_numpy(np.stack(P.map(_is, isler, chunksize=16)))
                kaydet({"id": ids, "x": x}, hedef)
                print(f"{hedef}: {len(ids)} overlay kopyası", flush=True)


if __name__ == "__main__":
    main()
