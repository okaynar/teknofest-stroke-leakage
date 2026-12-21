"""
Kaggle defteri (betik türü): RSNA ICH 2019'dan A1d simülasyonu ve dış test için kesit seçimi.

Kaggle'da çalışır; yarışma verisi deftere bağlıdır, hiçbir şey indirilmez. Yaptığı:
  1. stage_2_train.csv'den kesit düzeyinde "any" (kanama) etiketlerini okur.
  2. Bütün eğitim DICOM'larının yalnızca başlıklarını okur (PatientID, SeriesInstanceUID, ImagePositionPatient).
  3. rsna_simulasyon.py'deki örneklemenin aynısını, aynı tohumla yapar:
       dış test havuzu 600 hasta / simülasyon 877 hasta (%35 kanamalı), hasta başına 2–14 bitişik olmayan kesit;
       dış test: havuzdaki hastalardan 2000 kanamalı + 2000 kanamasız kesit.
  4. Yalnızca seçilen DICOM'ları ve tabloları tek bir tar arşivine koyar: /kaggle/working/rsna_secim.tar
Arşivin içi:  rsna_secim/{ornek_sim.csv, ornek_dis.csv, basliklar.csv.gz, ayarlar.json, dcm/<ID>.dcm}
"""
import glob, json, os, shutil, tarfile, time
from multiprocessing import Pool
import numpy as np, pandas as pd, pydicom

AYAR = dict(hasta=877, pozitif_hasta=0.35, pozitif_kesit=0.6, dis_hasta=600, dis_kesit=4000, tohum=2026)
CIKTI = "/kaggle/working/rsna_secim"


def bul(ad):
    s = glob.glob(f"/kaggle/input/**/{ad}", recursive=True)
    if not s: raise SystemExit(f"{ad} bulunamadı; yarışma verisi deftere bağlı mı?")
    return s[0]


def baslik(yol):
    try:
        d = pydicom.dcmread(yol, stop_before_pixels=True,
                            specific_tags=["PatientID", "SeriesInstanceUID", "ImagePositionPatient"])
        ipp = d.get("ImagePositionPatient", None)
        return (str(d.get("PatientID", "")), str(d.get("SeriesInstanceUID", "")),
                float(ipp[2]) if ipp is not None and len(ipp) == 3 else np.nan)
    except Exception:
        return ("", "", np.nan)


def bitisik_olmayan(sirali_idx, m, rng, zorunlu=()):
    secim = set()
    for z in zorunlu:
        if len(secim) < m and all(abs(z - s) > 1 for s in secim): secim.add(z)
    for z in rng.permutation(sirali_idx):
        if len(secim) >= m: break
        if all(abs(z - s) > 1 for s in secim): secim.add(z)
    return sorted(secim)


def main():
    t0 = time.time(); a = AYAR; rng = np.random.default_rng(a["tohum"])
    csv = bul("stage_2_train.csv"); dcm_dir = os.path.join(os.path.dirname(csv), "stage_2_train")
    print("veri:", os.path.dirname(csv), flush=True)
    L = pd.read_csv(csv).drop_duplicates("ID")
    L = L[L.ID.str.endswith("_any")].assign(img=lambda d: d.ID.str.rsplit("_", n=1).str[0])
    L = L[["img", "Label"]].rename(columns={"Label": "kanama"})
    print(f"{len(L)} kesit etiketi", flush=True)

    with Pool(os.cpu_count()) as P:
        R = P.map(baslik, [os.path.join(dcm_dir, i + ".dcm") for i in L.img], chunksize=256)
    H = pd.DataFrame(R, columns=["PatientID", "SeriesInstanceUID", "z"]); H.insert(0, "img", L.img.values)
    os.makedirs(os.path.join(CIKTI, "dcm"), exist_ok=True)
    H.to_csv(os.path.join(CIKTI, "basliklar.csv.gz"), index=False)
    print(f"başlıklar: {time.time()-t0:.0f} s", flush=True)
    H = H.merge(L, on="img").replace("", np.nan).dropna(subset=["PatientID", "SeriesInstanceUID", "z"])
    print(f"RSNA: {len(H)} görüntü, {H.PatientID.nunique()} hasta, kanamalı kesit oranı {H.kanama.mean():.3f}", flush=True)

    hp = H.groupby("PatientID").kanama.max()
    hastalar = rng.permutation(hp.index.values)
    dis_h = set(hastalar[:a["dis_hasta"]]); sim_aday = hastalar[a["dis_hasta"]:]
    poz = [h for h in sim_aday if hp[h] == 1]; neg = [h for h in sim_aday if hp[h] == 0]
    n_poz = int(round(a["hasta"] * a["pozitif_hasta"]))
    sec_h = list(rng.choice(poz, n_poz, replace=False)) + list(rng.choice(neg, a["hasta"] - n_poz, replace=False))

    satir = []
    Hg = dict(tuple(H.groupby("PatientID")))
    for h in sec_h:
        G = Hg[h]
        seri = G.groupby("SeriesInstanceUID").size().idxmax()
        G = G[G.SeriesInstanceUID == seri].sort_values("z").reset_index(drop=True)
        m = int(rng.integers(2, 15)); zor = []
        if G.kanama.max() == 1:
            pi = np.where(G.kanama.values == 1)[0]
            zor = list(rng.choice(pi, min(len(pi), max(1, int(round(m * a["pozitif_kesit"])))), replace=False)) if len(pi) else []
        for i in bitisik_olmayan(np.arange(len(G)), m, rng, zorunlu=zor):
            satir.append(dict(id=G.img[i], hasta=h, seri=seri, z=G.z[i], etiket="Kanama" if G.kanama[i] else "KanamaYok"))
    O = pd.DataFrame(satir); O.to_csv(os.path.join(CIKTI, "ornek_sim.csv"), index=False)
    print(f"simülasyon: {O.hasta.nunique()} hasta, {len(O)} kesit, kanama oranı {(O.etiket == 'Kanama').mean():.3f}", flush=True)

    D = H[H.PatientID.isin(dis_h)]
    D = pd.concat([D[D.kanama == 1].sample(min(a["dis_kesit"] // 2, (D.kanama == 1).sum()), random_state=a["tohum"]),
                   D[D.kanama == 0].sample(min(a["dis_kesit"] // 2, (D.kanama == 0).sum()), random_state=a["tohum"])])
    D = D.assign(id=D.img, hasta=D.PatientID, etiket=np.where(D.kanama == 1, "Kanama", "KanamaYok"))[["id", "hasta", "etiket"]]
    assert not set(D.hasta) & set(O.hasta), "dış test ile simülasyon hastaları örtüşüyor"
    D.to_csv(os.path.join(CIKTI, "ornek_dis.csv"), index=False)
    print(f"dış test: {D.hasta.nunique()} hasta, {len(D)} kesit", flush=True)

    for i in sorted(set(O.id) | set(D.id)):
        shutil.copy(os.path.join(dcm_dir, i + ".dcm"), os.path.join(CIKTI, "dcm", i + ".dcm"))
    json.dump(a, open(os.path.join(CIKTI, "ayarlar.json"), "w"))
    with tarfile.open("/kaggle/working/rsna_secim.tar", "w") as t: t.add(CIKTI, arcname="rsna_secim")
    shutil.rmtree(CIKTI)          # çıktıda yalnızca tek arşiv kalsın
    print(f"rsna_secim.tar: {os.path.getsize('/kaggle/working/rsna_secim.tar')/1e9:.2f} GB, toplam {time.time()-t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
