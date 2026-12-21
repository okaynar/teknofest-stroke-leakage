"""
Önişleme uyumu denetimi: dış kümelerin gri (png_gri 224) görüntüleri TEKNOFEST'inkine benziyor mu?

Dış testteki başarım düşüşü gerçek alan kaymasından mı, yoksa bizim önişlememizden mi (pencere kalibrasyonu
38,5/104; León'un hazır JPEG'i; kareye tamamlama) geliyor? Her kümede, her görüntü için:
  icerik      : gri > 30 olan piksel payı (kafa + masa)
  kafa_en     : içeriğin yatay genişliği / 224 (kafanın görüntüyü ne kadar doldurduğu)
  kemik       : gri ≥ 240 olan piksel payı (kafatası; pencere üst sınırında doygunluk)
  doku_medyan : kafanın orta bölgesinde (içerik kutusunun ortadaki %50'si) 40 < gri < 230 piksellerin medyanı
                (beyin dokusu; pencere doğruysa kümeler arasında yakın olmalı: ~30–40 HU ≈ gri 110–135)
  doku_iqr    : aynı piksellerin çeyrekler açıklığı (kontrast)
Çıktılar (veri/dis/onisleme/):
  goruntu_olcumleri.csv   her görüntü
  ozet.csv                küme başına çeyreklikler (boş kesitler hariç: icerik < 0,05)
  doku_histogram.csv      küme başına orta bölge gri değer histogramı (0–255, oran)
  ornekler.png            her kümeden 12 rastgele görüntü (satır başına bir küme: TEKNOFEST, León, RSNA, AISD)
Kullanım: python dis/onisleme_kontrol.py
"""
import os, sys
import numpy as np, pandas as pd, torch
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import ayarlar as A

KUMELER = ["teknofest", "leon", "rsna_dis", "aisd"]
CIKTI = os.path.join(A.VERI, "dis", "onisleme")


def olcumler(x):
    """x: uint8 (N,224,224) tek kanal."""
    N = len(x); sat = []; hist = np.zeros(256)
    for i in range(N):
        g = x[i].numpy(); m = g > 30
        icerik = m.mean()
        if icerik < 0.01:
            sat.append(dict(icerik=icerik, kafa_en=0, kemik=0, doku_medyan=np.nan, doku_iqr=np.nan)); continue
        sut = np.where(m.any(0))[0]; sat_ = np.where(m.any(1))[0]
        x0, x1, y0, y1 = sut[0], sut[-1], sat_[0], sat_[-1]
        w, h = x1 - x0, y1 - y0
        orta = g[y0 + h // 4: y1 - h // 4, x0 + w // 4: x1 - w // 4]
        d = orta[(orta > 40) & (orta < 230)]
        if len(d): hist += np.bincount(d, minlength=256)
        q = np.percentile(d, [25, 50, 75]) if len(d) > 50 else [np.nan] * 3
        sat.append(dict(icerik=icerik, kafa_en=(w + 1) / 224, kemik=(g >= 240).mean(), doku_medyan=q[1], doku_iqr=q[2] - q[0]))
    return pd.DataFrame(sat), hist / max(hist.sum(), 1)


def main():
    os.makedirs(CIKTI, exist_ok=True)
    rng = np.random.default_rng(2026); tum, ozet, H, ornek = [], [], {}, {}
    for k in KUMELER:
        d = torch.load(os.path.join(A.ONBELLEK_DIR, f"{k}_png_gri_224.pt"), map_location="cpu")
        x = d["x"][:, 0]
        O, H[k] = olcumler(x); O.insert(0, "id", list(d["id"])); O.insert(0, "kume", k); tum.append(O)
        D = O[O.icerik >= 0.05]
        s = dict(kume=k, n=len(O), n_bos=int((O.icerik < 0.05).sum()))
        for c in ["icerik", "kafa_en", "kemik", "doku_medyan", "doku_iqr"]:
            q = D[c].quantile([0.1, 0.5, 0.9]).values
            s.update({f"{c}_q10": q[0], f"{c}_q50": q[1], f"{c}_q90": q[2]})
        ozet.append(s); print(k, {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in s.items()}, flush=True)
        uygun = np.flatnonzero(O.icerik.values >= 0.05)
        ornek[k] = x[rng.choice(uygun, 12, replace=False)]
    pd.concat(tum).to_csv(os.path.join(CIKTI, "goruntu_olcumleri.csv"), index=False)
    pd.DataFrame(ozet).to_csv(os.path.join(CIKTI, "ozet.csv"), index=False)
    pd.DataFrame(H).rename_axis("gri").to_csv(os.path.join(CIKTI, "doku_histogram.csv"))
    s = 112; tuval = Image.new("L", (12 * s, 4 * s + 4 * 16), 255); ciz = ImageDraw.Draw(tuval)
    for r, k in enumerate(KUMELER):
        ciz.text((4, r * (s + 16) + 2), k, fill=0)
        for c in range(12):
            tuval.paste(Image.fromarray(ornek[k][c].numpy()).resize((s, s)), (c * s, r * (s + 16) + 16))
    tuval.save(os.path.join(CIKTI, "ornekler.png"))
    print("çıktılar:", CIKTI, flush=True)


if __name__ == "__main__":
    main()
