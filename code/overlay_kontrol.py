"""Test1/Test2 OVERLAY renk kontrolü (açık nokta 53/60). Yalnız okur.
Resmî MASKS dosyaları test kümelerinde boş (hepsi 0). Etiketin overlay renginden (mavi = iskemi, yeşil = kanama)
gelip gelmediğini ve renksiz overlay'li inmeli kesit olup olmadığını sınar.
Çıktı: sonuclar/analiz/teknofest/G1_hu3_224_wce_ek/test_overlay_renk.csv
"""
import glob, os
import numpy as np, pandas as pd
from PIL import Image
import ayarlar as A

B = pd.read_csv(A.BOLME_CSV, dtype={"id": str})
B = B[B.split.isin(["test1", "test2"])]
anahtar = {}
for p in glob.glob(os.path.join(A.RAW, "**", "ASAMA1_Cevaplar.txt"), recursive=True):
    S = pd.read_csv(p, sep=None, engine="python", dtype=str); anahtar = dict(zip(S.iloc[:, 0].str.strip(), S.iloc[:, 1].astype(int)))
satir = []
for r in B.itertuples():
    yol = glob.glob(os.path.join(A.RAW, "Test*", "*", "OVERLAY", r.id + ".png"))
    if not yol: satir.append(dict(id=r.id, split=r.split, label3=r.label3, overlay="yok")); continue
    x = np.array(Image.open(yol[0]).convert("RGB")).astype(int); R, G, Bc = x[..., 0], x[..., 1], x[..., 2]
    mavi = int(((Bc > 150) & (R < 100) & (G < 100)).sum()); yesil = int(((G > 150) & (R < 100) & (Bc < 100)).sum())
    renkli = int(((np.abs(R - G) > 40) | (np.abs(G - Bc) > 40) | (np.abs(R - Bc) > 40)).sum())
    satir.append(dict(id=r.id, split=r.split, label3=r.label3, resmi_ikili=anahtar.get(r.id), overlay="var",
                      mavi_piksel=mavi, yesil_piksel=yesil, renkli_piksel=renkli))
O = pd.DataFrame(satir)
O["renk_sinifi"] = np.select([(O.mavi_piksel > 0) & (O.yesil_piksel > 0), O.mavi_piksel > 0, O.yesil_piksel > 0],
                             ["Kanama+Iskemi", "Iskemi", "Kanama"], "renksiz")
cikti = os.path.join(A.SONUC_DIR, "analiz", "teknofest", "G1_hu3_224_wce_ek", "test_overlay_renk.csv")
O.to_csv(cikti, index=False)
for s in ["test1", "test2"]:
    print(f"\n== {s}: bolme.csv etiketi x overlay rengi\n", pd.crosstab(O[O.split == s].label3, O[O.split == s].renk_sinifi).to_string())
print("\nrenksiz ama etiketi inmeli:", O[(O.renk_sinifi == "renksiz") & (O.label3 != "InmeYok")][["id", "split", "label3", "resmi_ikili", "renkli_piksel"]].to_string())
print("\nyazıldı:", cikti)
