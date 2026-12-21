"""
Dış test kümelerinde TEKNOFEST kopyası var mı? (León, RSNA dış test, AISD  ↔  TEKNOFEST, tüm kesitler)

Bir dış görüntü TEKNOFEST'te de varsa (aynı hasta ya da yeniden paylaşılmış görüntü), dış test bağımsız olmaz.
İki ölçü, ikisi de png_gri 224 önbelleklerinden:
  1. Piksel özeti: 16×16'ya küçültülmüş gri görüntünün ortalama-özeti (256 bit); Hamming uzaklığı ≤ HAM_ESIK
     neredeyse aynı piksel içeriği demektir (yeniden kodlama, küçük parlaklık farkı).
  2. DINOv2-S (ön eğitimli, ince ayarsız; timm vit_small_patch14_reg4_dinov2) gömüsü: her dış kesit için
     TEKNOFEST'teki en yakın komşunun kosinüs benzerliği.
Eşik veriden: kopya olamayacak bir çift — León ↔ RSNA dış (İspanya ↔ ABD/Brezilya/Avustralya) — en yakın komşu
benzerliklerinin %99,9'luk değeri "kopya değil" tabanı sayılır. Bunun üstündekiler aday kopyadır; sayılar,
hasta düzeyinde özet ve en benzer 24 çiftin yan yana görüntüleri gözle denetim için yazılır.

Çıktılar (veri/dis/kopya/):
  enyakin_<küme>.csv    her dış kesit: id, en yakın TEKNOFEST id, kosinüs, Hamming
  ozet.json             küme başına dağılım, eşik, aday kesit/hasta sayıları
  cift_<küme>.png       en benzer 24 çift (sol dış, sağ TEKNOFEST)

Kullanım: python dis/kopya_denetimi.py   (GPU varsa kullanır; yoksa CPU, ~5–10 dk)
"""
import json, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import ayarlar as A

CIKTI = os.path.join(A.VERI, "dis", "kopya")
KUMELER = ["leon", "rsna_dis", "aisd"]
HAM_ESIK = 8                  # 256 bitten en çok 8'i farklı
HASTA = {  # dış kesit id -> hasta (hasta düzeyinde özet için)
    "leon": (os.path.join(A.VERI, "dis", "leon", "etiket.csv"), "hasta"),
    "rsna_dis": (os.path.join(A.BOLUM_DIR, "rsna_dis", "ornek.csv"), "hasta"),
    "aisd": (os.path.join(A.VERI, "dis", "aisd", "etiket.csv"), "hasta"),
}


def yukle(ad):
    return torch.load(os.path.join(A.ONBELLEK_DIR, f"{ad}_png_gri_224.pt"), map_location="cpu")


def ozet_bit(x):
    """x uint8 (N,3,224,224) -> (N,256) bool: 16×16 ortalama-özet."""
    g = F.adaptive_avg_pool2d(x[:, :1].float(), 16).flatten(1)
    return g > g.mean(1, keepdim=True)


@torch.no_grad()
def gomu(model, x, dev, mean, std, bs=256):
    Z = []
    for i in range(0, len(x), bs):
        b = x[i:i + bs].to(dev).float().div_(255)
        b = (b - mean) / std
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            Z.append(F.normalize(model(b).float(), dim=1).cpu())
    return torch.cat(Z)


def en_yakin(Q, R, Bq, Br, dev, bs=2048):
    """Q,R: normalize gömüler; Bq,Br: bit özetleri. Her Q için en yakın R (kosinüs) ve en küçük Hamming."""
    Rg = R.to(dev); Brg = Br.to(dev).float()
    cos, arg, ham = [], [], []
    for i in range(0, len(Q), bs):
        s = Q[i:i + bs].to(dev) @ Rg.T
        v, j = s.max(1); cos.append(v.cpu()); arg.append(j.cpu())
        q = Bq[i:i + bs].to(dev).float()
        h = q.shape[1] - (q @ Brg.T + (1 - q) @ (1 - Brg).T)      # Hamming uzaklığı
        ham.append(h.min(1).values.cpu())
    return torch.cat(cos).numpy(), torch.cat(arg).numpy(), torch.cat(ham).numpy().astype(int)


def cift_resmi(yol, dx, tx, sira, n=24):
    """En benzer n çift: her satırda dış | TEKNOFEST, 4 sütun çift."""
    s = 112; sut = 4; sat = (min(n, len(sira)) + sut - 1) // sut
    tuval = Image.new("L", (sut * 2 * s + (sut - 1) * 8, sat * s), 255)
    for k, (i, j) in enumerate(sira[:n]):
        r, c = divmod(k, sut); x0 = c * (2 * s + 8)
        for m, im in enumerate([dx[i, 0], tx[j, 0]]):
            tuval.paste(Image.fromarray(im.numpy()).resize((s, s)), (x0 + m * s, r * s))
    tuval.save(yol)


def main():
    t0 = time.time(); os.makedirs(CIKTI, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_ON_NODE", os.cpu_count())))
    import timm
    model = timm.create_model("vit_small_patch14_reg4_dinov2.lvd142m", pretrained=not os.environ.get("INME_ONEGITIMSIZ"), num_classes=0, img_size=224)
    model.eval().to(dev)
    cfg = timm.data.resolve_data_config({}, model=model)
    mean = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1); std = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)

    T = yukle("teknofest")
    ZT, BT = gomu(model, T["x"], dev, mean, std), ozet_bit(T["x"])
    print(f"TEKNOFEST {len(T['id'])} kesit gömüldü ({time.time()-t0:.0f} s, {dev})", flush=True)
    D, Z, B = {}, {}, {}
    for k in KUMELER:
        D[k] = yukle(k); Z[k] = gomu(model, D[k]["x"], dev, mean, std); B[k] = ozet_bit(D[k]["x"])
        print(f"{k} {len(D[k]['id'])} kesit gömüldü ({time.time()-t0:.0f} s)", flush=True)

    # taban: kopya olamayacak çift (León sorgu, RSNA dış referans)
    taban, _, taban_h = en_yakin(Z["leon"], Z["rsna_dis"], B["leon"], B["rsna_dis"], dev)
    esik = float(np.quantile(taban, 0.999))
    oz = dict(cihaz=str(dev), n_teknofest=len(T["id"]), ham_esik=HAM_ESIK,
              taban=dict(cift="leon->rsna_dis", q50=float(np.median(taban)), q99=float(np.quantile(taban, 0.99)),
                         q999=esik, maks=float(taban.max()), ham_min=int(taban_h.min())),
              kosinus_esik=esik, kumeler={})
    for k in KUMELER:
        c, j, h = en_yakin(Z[k], ZT, B[k], BT, dev)
        E = pd.DataFrame(dict(id=D[k]["id"], teknofest_id=np.asarray(T["id"])[j], kosinus=c.round(5), hamming=h))
        yol, sut = HASTA[k]
        if os.path.exists(yol):
            H = pd.read_csv(yol, dtype=str)[["id", sut]].rename(columns={sut: "hasta"})
            E = E.merge(H, on="id", how="left")
        E.to_csv(os.path.join(CIKTI, f"enyakin_{k}.csv"), index=False)
        aday = (E.kosinus > esik) | (E.hamming <= HAM_ESIK)
        oz["kumeler"][k] = dict(
            n=len(E), q50=float(E.kosinus.median()), q99=float(E.kosinus.quantile(0.99)), maks=float(E.kosinus.max()),
            ham_min=int(E.hamming.min()), aday_kosinus=int((E.kosinus > esik).sum()),
            aday_hamming=int((E.hamming <= HAM_ESIK).sum()), aday_kesit=int(aday.sum()),
            aday_hasta=int(E.loc[aday, "hasta"].nunique()) if "hasta" in E else None,
            n_hasta=int(E.hasta.nunique()) if "hasta" in E else None)
        sira = list(zip(np.argsort(-c)[:24], j[np.argsort(-c)[:24]]))
        cift_resmi(os.path.join(CIKTI, f"cift_{k}.png"), D[k]["x"], T["x"], sira)
        print(k, oz["kumeler"][k], flush=True)
    oz["sure_dk"] = (time.time() - t0) / 60
    json.dump(oz, open(os.path.join(CIKTI, "ozet.json"), "w"), indent=1, ensure_ascii=False)
    print("eşik (León↔RSNA %99,9):", round(esik, 4), "| bitti", round(oz["sure_dk"], 1), "dk", flush=True)


if __name__ == "__main__":
    main()
