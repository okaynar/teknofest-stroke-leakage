"""Duyarlılık analizi: overlay'i renksiz 7 Test1 inmeli kesiti (iskemi etiketli) çıkarılınca resmî test sonuçları.
Yalnız okur. Çıktı: sonuclar/analiz/teknofest/G1_hu3_224_wce_ek/renksiz7.csv
"""
import json, os
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
import ayarlar as A

DENEY = "G1_hu3_224_wce"
KOK = os.path.join(A.SONUC_DIR, "teknofest", DENEY)
ANA = ["resnet50", "effnetv2_s", "convnextv2_t", "coatnet_0", "maxvit_t", "caformer_s18", "mambavision_t",
       "vit_s", "deit3_s", "swin_t", "dinov2_s"]
RENKSIZ = {"10958", "11669", "13087", "13729", "14183", "15562", "15876"}
TEST2_DISLANAN = {"10965", "13347", "16961"}
B = pd.read_csv(A.BOLME_CSV, dtype={"id": str}); B["std512"] = B.std512.astype(str).str.lower().eq("true")

def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

sat = []
for m in ANA:
    for t in A.TOHUMLAR:
        P = 0
        for k in range(5):
            d = os.path.join(KOK, m, f"t{t}", f"k{k}")
            T = json.load(open(os.path.join(d, "ozet.json")))["sicaklik"]
            L = pd.read_csv(os.path.join(d, "lojit_test.csv"), dtype={"id": str})
            P = P + softmax(L[["z0", "z1", "z2"]].values / T) / 5
        E = L[["id", "y"]].copy(); E["yh"] = P.argmax(1); E = E.merge(B[["id", "split", "std512"]], on="id")
        base = E[~E.id.isin(TEST2_DISLANAN)]
        k287 = base[~((base.split == "test1") & ~base.std512)]
        for ad, S in [("295", base), ("288_renksiz7_haric", base[~base.id.isin(RENKSIZ)]),
                      ("287", k287), ("280_renksiz7_haric", k287[~k287.id.isin(RENKSIZ)])]:
            f1 = f1_score(S.y, S.yh, average=None, labels=[0, 1, 2])
            sat.append(dict(model=m, tohum=t, kume=ad, n=len(S), makro_f1=f1.mean(), iskemi_f1=f1[1],
                            iskemi_duy=(S[S.y == 1].yh == 1).mean()))
        R7 = E[E.id.isin(RENKSIZ)]
        sat.append(dict(model=m, tohum=t, kume="yalniz_renksiz7", n=len(R7), iskemi_duy=(R7.yh == 1).mean(),
                        inme_yok_denen=(R7.yh == 0).mean(), kanama_denen=(R7.yh == 2).mean()))
R = pd.DataFrame(sat)
cikti = os.path.join(A.SONUC_DIR, "analiz", "teknofest", DENEY + "_ek", "renksiz7.csv"); R.to_csv(cikti, index=False)
g = R.groupby(["kume", "model"]).mean(numeric_only=True)
pd.set_option("display.width", 200)
print(g[["n", "makro_f1", "iskemi_f1", "iskemi_duy"]].round(3).to_string())
print("\nözet (model aralığı):")
print(g.groupby("kume")[["makro_f1", "iskemi_f1", "iskemi_duy", "inme_yok_denen", "kanama_denen"]].agg(["min", "max"]).round(3).to_string())
print("yazıldı:", cikti)
