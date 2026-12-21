"""
TEKNOFEST bölme kademeleri (revize plan): G0, G1, Gcihaz (koşullu). L protokolünün katları eğitimde kurulur.

G0     : grup yok, kesit düzeyinde rastgele (sınıf katmanlı)
G1     : yakın-kopya grupları. Yöntem (RSNA simülasyonunda da aynen kullanılır): DINOv2-S gömmeleri,
         karşılıklı en yakın komşu (k=15) ve kosinüs >= eşik. Eşik, bolme.csv'deki önceki G1 gruplarıyla
         uyumu (düzeltilmiş Rand indeksi) en yüksek ve zincirlenmeyen (en büyük grup <= %3) değer seçilir.
         Önceki gruplar "G1eski" olarak ayrıca yazılır; uyum rapora girer.
Gcihaz : yalnız seri boyunca sabit kalan DICOM alanlarının birleşimi. Karar kuralı: en büyük grup <= %20 ve
         en az 25 grup -> katlar yazılır (A1c); aksi hâlde yalnız rapor.

Çıktılar: veri/bolumler_v3/teknofest/{katlar_G0,katlar_G1,katlar_G1eski,katlar_Gcihaz}.csv,
          gruplar.csv, dicom_alanlari.csv, yakin_kopya_esik.json, rapor.txt
Kullanım (GPU'lu düğümde; gömmeler GPU'da, DICOM okuma tüm çekirdeklerde):
  python gruplama.py [--esik 0.97]
"""
import argparse, glob, json, os
import numpy as np, pandas as pd, torch
from sklearn.metrics import adjusted_rand_score
import ayarlar as A
import bolme_ortak as B

RAPOR = []
def yaz(*s):
    m = " ".join(str(x) for x in s); print(m, flush=True); RAPOR.append(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--esik", type=float, default=None, help="verilmezse önceki G1'e en uyumlu eşik seçilir")
    a = ap.parse_args()
    od = os.path.join(A.BOLUM_DIR, "teknofest"); os.makedirs(od, exist_ok=True)
    S = pd.read_csv(A.BOLME_CSV, dtype={"id": str})
    T = S[(S.split == "train") & S.kullan].reset_index(drop=True)
    ids, y, n = T.id.values, T.label3.values, len(T)
    yaz(f"train kesit: {n}; sınıflar: {T.label3.value_counts().to_dict()}")

    # ---------------- G1: yakın kopya (tanımlı, tekrarlanabilir yöntem)
    d = torch.load(os.path.join(A.ONBELLEK_DIR, "teknofest_hu3_224.pt"))
    poz = {i: k for k, i in enumerate(d["id"])}
    E = B.gommeler(d["x"][[poz[i] for i in ids]])
    g_eski = T.grup.astype(int).values
    nn = B.komsular(E)
    tablo = []
    for t in np.round(np.arange(0.99, 0.93, -0.005), 3):
        g = B.yakin_kopya_gruplari(E, t, nn=nn); o = B.grup_ozeti(g, f"eşik {t}")
        o["ari_eski"] = adjusted_rand_score(g_eski, g); tablo.append((t, g, o)); yaz(o)
    uygun = [r for r in tablo if r[2]["en_buyuk_oran"] <= 0.03]
    t1, g1, o1 = (min(tablo, key=lambda r: abs(r[0] - a.esik)) if a.esik else max(uygun, key=lambda r: r[2]["ari_eski"]))
    json.dump(dict(esik=float(t1), k=15, gomme="vit_small_patch14_reg4_dinov2.lvd142m", ozet=o1),
              open(os.path.join(od, "yakin_kopya_esik.json"), "w"), indent=2, ensure_ascii=False)
    yaz(f"seçilen G1 eşiği {t1}: {o1} | önceki G1: {B.grup_ozeti(g_eski)}")

    # ---------------- Gcihaz
    yol = {}
    for f in glob.glob(os.path.join(A.RAW, "**", "*.dcm"), recursive=True):
        p = f.replace("\\", "/").split("/")
        if "MASKS" in p or "OVERLAY" in p or "Test1" in p or "Test2" in p: continue
        yol[os.path.basename(f)[:-4]] = f
    H = B.basliklar([yol[i] for i in ids]); H.insert(0, "id", ids)
    H.to_csv(os.path.join(od, "dicom_alanlari.csv"), index=False)
    dolu = {c: float(H[c].notna().mean()) for c in H.columns if c != "id"}
    yaz("DICOM alanlarının dolu oranı:", {k: round(v, 3) for k, v in sorted(dolu.items(), key=lambda x: -x[1])})
    haric = {"PatientID", "StudyInstanceUID", "SeriesInstanceUID", "ImagePositionPatient", "_hata"}
    alanlar = [c for c, v in dolu.items() if v >= 0.9 and c not in haric and H[c].nunique() > 1]
    yaz("cihaz izinde kullanılan alanlar:", alanlar)
    iz = H[alanlar].astype(str).agg("|".join, axis=1).values if alanlar else np.array(["tek"] * n)
    gc = pd.factorize(iz)[0]
    oc = B.grup_ozeti(gc, "Gcihaz"); yaz(oc)
    gcihaz_uygun = oc["en_buyuk_oran"] <= 0.20 and oc["grup"] >= 25
    yaz(f"Gcihaz karar kuralı (en büyük ≤ %20, en az 25 grup): {'UYGUN' if gcihaz_uygun else 'UYGUN DEĞİL — A1c yapılmaz'}")

    pd.DataFrame({"id": ids, "etiket": y, "g1": g1, "g1_eski": g_eski, "cihaz": iz}).to_csv(os.path.join(od, "gruplar.csv"), index=False)
    kumeler = [("G0", None), ("G1", g1), ("G1eski", g_eski)] + ([("Gcihaz", gc)] if gcihaz_uygun else [])
    for ad, g in kumeler:
        dis, ic = B.katlar(y, g)
        tab = B.katlari_yaz(os.path.join(od, f"katlar_{ad}.csv"), ids, y, g, dis, ic)
        yaz(f"[{ad}] dış kat sınıf sayıları:\n{tab.to_string()}\n[{ad}] iç doğrulama: {ic.sum(0).tolist()}")
    open(os.path.join(od, "rapor.txt"), "w").write("\n".join(map(str, RAPOR)))


if __name__ == "__main__":
    main()
