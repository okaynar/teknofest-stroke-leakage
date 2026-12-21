"""
Örnek ısı haritası şekli için küçük bir paket çıkarır (görüntü, maske, hazır haritalar); hesap yapmaz.

Seçilen kesitler (yerelde, maske_*.csv'den kural ile): her sınıfta doğru tahminlerden ConvNeXtV2 Grad-CAM AUPRC'si
sınıf medyanına en yakın 2 kesit, yanlıştan 1 kesit (DINOv2 Chefer ile de aynı doğruluk durumunda); AISD'de doğru
tahminlerden medyana en yakın 2 kesit. Yani "en iyi" değil, tipik örnekler.

Çıktı: sonuclar/xai/<deney>/ornekler.npz
  id, kume, x (N,224,224 uint8 gri), maske (N,224,224 bool), <model>__<yontem> (N,64,64 uint8)
Kullanım: python xai_ornek.py
"""
import os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ayarlar as A
import xai as X

DENEY = "G1_png_gri_224_wce_dis2"
SECIM = [("teknofest", "12600"), ("teknofest", "13924"), ("teknofest", "10682"),
         ("teknofest", "16453"), ("teknofest", "11687"), ("teknofest", "14963"),
         ("aisd", "0538983_026"), ("aisd", "0091534_024")]
HARITA = [("convnextv2_t", "gradcam"), ("dinov2_s", "gradcam"), ("dinov2_s", "chefer"), ("dinov2_s", "rollout")]


def main():
    od = os.path.join(A.SONUC_DIR, "xai", DENEY)
    onb = {"teknofest": torch.load(os.path.join(A.ONBELLEK_DIR, "teknofest_png_gri_224.pt"), map_location="cpu"),
           "aisd": torch.load(os.path.join(A.ONBELLEK_DIR, "aisd_png_gri_224.pt"), map_location="cpu")}
    poz = {k: {i: j for j, i in enumerate(d["id"])} for k, d in onb.items()}
    xs, ms = [], []
    for kume, i in SECIM:
        xs.append(onb[kume]["x"][poz[kume][i], 0].numpy())
        if kume == "teknofest":
            ms.append(X.teknofest_maske(i))
        else:
            h, k = i.rsplit("_", 1); ms.append(X.aisd_maske(h, int(k)))
    out = dict(id=np.array([i for _, i in SECIM]), kume=np.array([k for k, _ in SECIM]), x=np.stack(xs), maske=np.stack(ms))
    for m, yn in HARITA:
        npz = {k: np.load(os.path.join(od, m, f"haritalar_{k}.npz")) for k in ("teknofest", "aisd")}
        ix = {k: {str(i): j for j, i in enumerate(v["id"])} for k, v in npz.items()}
        out[f"{m}__{yn}"] = np.stack([npz[k][yn][ix[k][i]] for k, i in SECIM])
    np.savez_compressed(os.path.join(od, "ornekler.npz"), **out)
    print("yazıldı:", os.path.join(od, "ornekler.npz"), {k: v.shape for k, v in out.items()}, flush=True)


if __name__ == "__main__":
    main()
