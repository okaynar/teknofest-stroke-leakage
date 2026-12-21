"""
A1d — RSNA ICH 2019 üzerinde TEKNOFEST örneklemesinin simülasyonu ve RSNA dış test alt kümesi.

Amaç: hasta kimliği bilinen veride, TEKNOFEST'teki gibi örneklenmiş kesitlerle G0 (rastgele), G1 (TEKNOFEST'te
kullanılan yakın-kopya yöntemi ve eşiğiyle) ve Ghasta (gerçek hasta düzeyi) bölmelerini kurmak. Böylece G1'in
gerçek hasta sızıntısının ne kadarını giderdiği ölçülür.

Girdi (Kaggle "rsna-intracranial-hemorrhage-detection", kuralları araştırmacı kabul eder):
  $RSNA_RAW/stage_2_train.csv      (ID, Label; ID_<görüntü>_<alt tip|any>)
  $RSNA_RAW/stage_2_train/*.dcm

Örnekleme (TEKNOFEST'e benzetilmiş, önceden sabit):
  - hastalar ikiye ayrılır: dış test havuzu (--dis-hasta) ve simülasyon havuzu; ikisi örtüşmez
  - simülasyonda --hasta (877) hasta; kanamalı hasta oranı --pozitif-hasta
  - hasta başına kesit sayısı 2–14 arası düzgün (ortalama 8), aynı seride birbirine bitişik olmayan kesitler
  - kanamalı hastalarda kesitlerin --pozitif-kesit oranı kanamalı kesitlerden seçilir (en az 1)

Çıktılar:
  veri/onbellek_v3/rsna_sim_hu3_224.pt, rsna_dis_hu3_224.pt
  veri/bolumler_v3/rsna_sim/{katlar_G0,katlar_G1,katlar_Ghasta}.csv, ornek.csv, sizinti.csv, rapor.txt
  veri/bolumler_v3/rsna_dis/ornek.csv
Kullanım (GPU'lu düğüm; DICOM okuma tüm çekirdeklerde):
  python rsna_simulasyon.py [--baslik-orneklem 300000]

Disk kotası RSNA'nın tamamına (~450 GB) yetmediği için seçim Kaggle'da yapılabilir (kaggle/kaggle_secim.py,
aynı örnekleme ve tohum). O durumda veri/rsna_secim/{ornek_sim.csv, ornek_dis.csv, dcm/} varsa başlık okuma ve
örnekleme atlanır; yalnızca seçilmiş DICOM'lar kullanılır:
  python rsna_simulasyon.py --secim-dir veri/rsna_secim
"""
import argparse, json, os
from multiprocessing import Pool
import numpy as np, pandas as pd, torch
import ayarlar as A
import bolme_ortak as B

RAPOR = []
def yaz(*s):
    m = " ".join(str(x) for x in s); print(m, flush=True); RAPOR.append(m)


def _hu3(yol): return B.hu3(yol, 224)


def bitisik_olmayan(sirali_idx, m, rng, zorunlu=()):
    """Sıralı kesit indekslerinden en fazla m tane, ikisi bitişik olmayacak biçimde seç."""
    secim = set()
    for z in zorunlu:
        if len(secim) < m and all(abs(z - s) > 1 for s in secim): secim.add(z)
    for z in rng.permutation(sirali_idx):
        if len(secim) >= m: break
        if all(abs(z - s) > 1 for s in secim): secim.add(z)
    return sorted(secim)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hasta", type=int, default=877)
    ap.add_argument("--pozitif-hasta", type=float, default=0.35)
    ap.add_argument("--pozitif-kesit", type=float, default=0.6)
    ap.add_argument("--dis-hasta", type=int, default=600)
    ap.add_argument("--dis-kesit", type=int, default=4000)
    ap.add_argument("--baslik-orneklem", type=int, default=0, help="0: tüm görüntülerin başlığı okunur")
    ap.add_argument("--tohum", type=int, default=2026)
    ap.add_argument("--secim-dir", default=os.path.join(A.VERI, "rsna_secim"),
                    help="Kaggle'da yapılmış seçim (varsa örnekleme atlanır)")
    a = ap.parse_args()
    rng = np.random.default_rng(a.tohum)
    od = os.path.join(A.BOLUM_DIR, "rsna_sim"); os.makedirs(od, exist_ok=True)
    odd = os.path.join(A.BOLUM_DIR, "rsna_dis"); os.makedirs(odd, exist_ok=True)

    if os.path.exists(os.path.join(a.secim_dir, "ornek_sim.csv")):
        O = pd.read_csv(os.path.join(a.secim_dir, "ornek_sim.csv"), dtype={"hasta": str})
        D = pd.read_csv(os.path.join(a.secim_dir, "ornek_dis.csv"), dtype={"hasta": str})
        ky = json.load(open(os.path.join(a.secim_dir, "ayarlar.json")))
        yaz(f"Kaggle seçimi kullanılıyor ({a.secim_dir}); ayarlar: {ky}")
        assert not set(D.hasta) & set(O.hasta), "dış test ile simülasyon hastaları örtüşüyor"
        O.to_csv(os.path.join(od, "ornek.csv"), index=False); D.to_csv(os.path.join(odd, "ornek.csv"), index=False)
        dcm = lambda i: os.path.join(a.secim_dir, "dcm", i + ".dcm")
        yaz(f"simülasyon: {O.hasta.nunique()} hasta, {len(O)} kesit (hasta başına ort. {len(O)/O.hasta.nunique():.1f}), "
            f"kanama oranı {(O.etiket == 'Kanama').mean():.3f}")
        yaz(f"dış test: {D.hasta.nunique()} hasta, {len(D)} kesit, kanama oranı {(D.etiket == 'Kanama').mean():.3f}")
    else:
        O, D = ornekle(a, rng, od, odd)
        dcm = lambda i: os.path.join(A.RSNA_RAW, "stage_2_train", i + ".dcm")
    sonrasi(O, D, od, dcm)


def ornekle(a, rng, od, odd):
    # ---------------- etiketler ve başlıklar
    L = pd.read_csv(os.path.join(A.RSNA_RAW, "stage_2_train.csv")).drop_duplicates("ID")
    L = L[L.ID.str.endswith("_any")].assign(img=lambda d: d.ID.str.rsplit("_", n=1).str[0])
    L = L[["img", "Label"]].rename(columns={"Label": "kanama"})
    if a.baslik_orneklem: L = L.sample(min(a.baslik_orneklem, len(L)), random_state=a.tohum)
    hb = os.path.join(A.BOLUM_DIR, "rsna_basliklar.csv.gz")
    if os.path.exists(hb):
        H = pd.read_csv(hb)
    else:
        yollar = [os.path.join(A.RSNA_RAW, "stage_2_train", i + ".dcm") for i in L.img]
        H = B.basliklar(yollar); H.insert(0, "img", L.img.values); H.to_csv(hb, index=False)
    H = H.merge(L, on="img").dropna(subset=["PatientID", "SeriesInstanceUID", "ImagePositionPatient"])
    H["z"] = H.ImagePositionPatient.astype(str).str.split("|").str[2].astype(float)
    yaz(f"RSNA: {len(H)} görüntü, {H.PatientID.nunique()} hasta, kanamalı kesit oranı {H.kanama.mean():.3f}")

    # ---------------- hasta havuzları
    hp = H.groupby("PatientID").kanama.max()
    hastalar = rng.permutation(hp.index.values)
    dis_h = set(hastalar[:a.dis_hasta]); sim_aday = hastalar[a.dis_hasta:]
    poz = [h for h in sim_aday if hp[h] == 1]; neg = [h for h in sim_aday if hp[h] == 0]
    n_poz = int(round(a.hasta * a.pozitif_hasta))
    sec_h = list(rng.choice(poz, n_poz, replace=False)) + list(rng.choice(neg, a.hasta - n_poz, replace=False))

    # ---------------- simülasyon örneklemesi (hasta başına bir seri)
    satir = []
    for h in sec_h:
        G = H[H.PatientID == h]
        seri = G.groupby("SeriesInstanceUID").size().idxmax()
        G = G[G.SeriesInstanceUID == seri].sort_values("z").reset_index(drop=True)
        m = int(rng.integers(2, 15))
        zor = []
        if G.kanama.max() == 1:
            pi = np.where(G.kanama.values == 1)[0]
            zor = list(rng.choice(pi, min(len(pi), max(1, int(round(m * a.pozitif_kesit)))), replace=False)) if len(pi) else []
        for i in bitisik_olmayan(np.arange(len(G)), m, rng, zorunlu=zor):
            satir.append(dict(id=G.img[i], hasta=h, seri=seri, z=G.z[i], etiket="Kanama" if G.kanama[i] else "KanamaYok"))
    O = pd.DataFrame(satir); O.to_csv(os.path.join(od, "ornek.csv"), index=False)
    yaz(f"simülasyon: {O.hasta.nunique()} hasta, {len(O)} kesit (hasta başına ort. {len(O)/O.hasta.nunique():.1f}), "
        f"kanama oranı {(O.etiket == 'Kanama').mean():.3f}")

    # ---------------- dış test alt kümesi (simülasyonla örtüşmeyen hastalar)
    D = H[H.PatientID.isin(dis_h)]
    D = pd.concat([D[D.kanama == 1].sample(min(a.dis_kesit // 2, (D.kanama == 1).sum()), random_state=a.tohum),
                   D[D.kanama == 0].sample(min(a.dis_kesit // 2, (D.kanama == 0).sum()), random_state=a.tohum)])
    D = D.assign(id=D.img, hasta=D.PatientID, etiket=np.where(D.kanama == 1, "Kanama", "KanamaYok"))[["id", "hasta", "etiket"]]
    D.to_csv(os.path.join(odd, "ornek.csv"), index=False)
    assert not set(D.hasta) & set(O.hasta), "dış test ile simülasyon hastaları örtüşüyor"
    yaz(f"dış test: {D.hasta.nunique()} hasta, {len(D)} kesit, kanama oranı {(D.etiket == 'Kanama').mean():.3f}")
    return O, D


def sonrasi(O, D, od, dcm):
    # ---------------- önbellekler (tüm çekirdekler)
    with Pool(B.CEKIRDEK) as P:
        for ad, T in [("rsna_sim", O), ("rsna_dis", D)]:
            hedef = os.path.join(A.ONBELLEK_DIR, f"{ad}_hu3_224.pt")
            if os.path.exists(hedef): continue
            x = np.stack(P.map(_hu3, [dcm(i) for i in T.id], chunksize=16))
            torch.save({"id": list(T.id), "x": torch.from_numpy(x)}, hedef)
            yaz(f"{hedef}: {x.shape}")

    # ---------------- bölmeler: G0, G1 (TEKNOFEST'teki yöntem ve eşik), Ghasta
    es = json.load(open(os.path.join(A.BOLUM_DIR, "teknofest", "yakin_kopya_esik.json")))
    d = torch.load(os.path.join(A.ONBELLEK_DIR, "rsna_sim_hu3_224.pt"))
    E = B.gommeler(d["x"], es["gomme"])
    g1 = B.yakin_kopya_gruplari(E, es["esik"], k=es["k"])
    gh = pd.factorize(O.hasta)[0]
    yaz("G1:", B.grup_ozeti(g1), "| Ghasta:", B.grup_ozeti(gh))
    y = O.etiket.values; siz = []
    for ad, g in [("G0", None), ("G1", g1), ("Ghasta", gh)]:
        dis, ic = B.katlar(y, g)
        tab = B.katlari_yaz(os.path.join(od, f"katlar_{ad}.csv"), O.id.values, y, g, dis, ic)
        # sızıntı ölçüsü: dış kattaki kesitlerden, hastası aynı katın eğitim havuzunda da bulunanların oranı
        for k in range(5):
            te = O.hasta.values[dis == k]; tr_h = set(O.hasta.values[dis != k])
            siz.append(dict(bolme=ad, kat=k, hastasi_egitimde_olan=float(np.mean([h in tr_h for h in te]))))
        yaz(f"[{ad}]\n{tab.to_string()}")
    S = pd.DataFrame(siz); S.to_csv(os.path.join(od, "sizinti.csv"), index=False)
    yaz("hastası eğitimde de bulunan dış kat kesitlerinin oranı:\n", S.groupby("bolme").hastasi_egitimde_olan.mean().round(3).to_string())
    open(os.path.join(od, "rapor.txt"), "w").write("\n".join(map(str, RAPOR)))


if __name__ == "__main__":
    main()
