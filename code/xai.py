"""
XAI: açıklama haritalarının nicel değerlendirmesi (dis2 koşusunun kayıtlı ağırlıklarıyla).

Kapsam (plan belgesi, "XAI değerlendirmesi"):
  - Modeller: 11 ana model; tohum 42'nin 5 kat modeli (G1, gri PNG, 224).
  - TEKNOFEST: her kat modeli yalnız KENDİ dış katındaki (eğitimde görmediği) lezyonlu kesitlerde; maske = overlay − resmî
    PNG farkı (veri/maskeler_train). Doğru ve yanlış sınıflanan iskemi ve kanama kesitleri birlikte; doğruluk kaydedilir.
  - AISD (dış): iskemi kesitleri (maske kodu 2/3/5) hastalara göre 5 parçaya bölünür, her parçayı bir kat modeli açıklar.
Yöntemler:
  gradcam  : Grad-CAM (Selvaraju 2017), bütün modellerde son uzamsal öznitelik katmanında; ViT ailesinde son bloğun
             norm1 çıktısı (CLS havuzlamada son çıktının yama jetonlarına gradyan akmaz).
  rollout  : dikkat rollout (Abnar ve Zuidema 2020), başlar ortalaması + özdeşlik; yalnız ViT ailesi (vit_s, deit3_s, dinov2_s).
  chefer   : Chefer 2021b (gradyan ağırlıklı dikkat, E_h[(∇A ⊙ A)+] ile R ← R + Ā R); yalnız ViT ailesi.
  rastgele : tekdüze rastgele harita (yalnız taban çizgisi).
  Hedef sınıf = gerçek sınıf (iskemi ya da kanama). Haritalar 224'e büyütülür, [0, 1]'e ölçeklenir.
Ölçütler:
  maske   : işaret oyunu (haritanın en yüksek pikseli 2 px genişletilmiş maskede mi), maske içi enerji oranı (taban:
            maske alan oranı), harita–maske AUPRC (taban: alan oranı); lezyon alanına göre çeyreklik kırılımı.
  sadakat : silme ve ekleme eğrileri (Petsiuk 2018), 20 adım (%5), hedef sınıf olasılığı (iç doğrulamada öğrenilen
            sıcaklıkla); iki dolgu: bulanık görüntü (Gauss σ = 8 px) ve beyin dokusu medyan grisi (108; önişleme
            kontrolündeki TEKNOFEST doku medyanı). Yalnız TEKNOFEST, kat başına en çok --n-egri kesit.
  akıl    : kademeli ağırlık rastgeleleştirme (Adebayo 2018): parametre tensörlerinin üstten %25 / %50 / %75 / %100'ü
            aynı ölçekli rastgele değerlerle değiştirilir; özgün harita ile Spearman ρ (|harita|, 56×56). Yalnız kat 0,
            --n-akil kesit. Harita rastgeleleşince değişmiyorsa yöntem işaretlenir.
Çıktılar (sonuclar/xai/<deney>/<model>/):
  maske_<kume>.csv   kesit × yöntem: dogru, alan, isaret, enerji, auprc, (ham ve taban)
  egri.csv           kesit × yöntem × dolgu: silme_auc, ekleme_auc
  akil.csv           kesit × yöntem × düzey: spearman
  haritalar_<kume>.npz  yöntem başına 64×64 uint8 haritalar + kimlikler (şekiller için)
  ornekler_<kume>.png   ilk 8 kesit: görüntü, maske, yöntem haritaları
Kullanım:
  python xai.py --model maxvit_t [--deney G1_png_gri_224_wce_dis2] [--tohum 42] [--smoke 4]
"""
import argparse, glob, json, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from PIL import Image
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ayarlar as A
import modeller as M
import egitim as E

VIT = {"vit_s", "deit3_s", "dinov2_s"}
SINIF = ["InmeYok", "Iskemi", "Kanama"]
DOKU_GRI = 108


# ------------------------------------------------------------------ hedef katman
def hedef_katman(model, ad):
    if ad == "resnet50": return model.layer4
    if ad == "effnetv2_s": return model.bn2
    if ad in ("convnextv2_t", "coatnet_0", "maxvit_t", "caformer_s18"): return model.stages[-1]
    if ad == "swin_t": return model.layers[-1]
    if ad in VIT: return model.blocks[-1].norm1
    if ad == "mambavision_t":
        if hasattr(model, "levels"): return model.levels[-1]
    raise RuntimeError(f"{ad}: hedef katman tanımlı değil")


def uzamsal(t, ad):
    """Hedef katman çıktısını (B, C, h, w) biçimine getir."""
    if t.dim() == 3:                                          # ViT: (B, N, C) — önek jetonları atılır
        n = t.shape[1]; g = int(round((n - ONEK[0]) ** 0.5))
        return t[:, n - g * g:].transpose(1, 2).reshape(t.shape[0], t.shape[2], g, g)
    if t.dim() == 4 and t.shape[1] < t.shape[3]:              # NHWC (Swin)
        return t.permute(0, 3, 1, 2)
    return t


ONEK = [1]


def gradcam(model, x, hedef, ad, katman):
    kayit = {}
    h = katman.register_forward_hook(lambda m, i, o: kayit.__setitem__("a", o if torch.is_tensor(o) else o[0]))
    try:
        x = x.clone().requires_grad_(True)
        z = model(x)
        a = kayit["a"]
        g, = torch.autograd.grad(z.gather(1, hedef[:, None]).sum(), a)
    finally:
        h.remove()
    a, g = uzamsal(a.float(), ad), uzamsal(g.float(), ad)
    w = g.mean((2, 3), keepdim=True)
    cam = F.relu((w * a).sum(1, keepdim=True))
    return _olcekle(F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]), z.detach()


def _dikkat_kancalari(model):
    """timm ViT bloklarında birleşik dikkati kapat ve softmax dikkatini (attn_drop girdisi) yakala."""
    tut = []
    kancalar = []
    for b in model.blocks:
        b.attn.fused_attn = False
        def k(m, i, o, tut=tut):
            a = i[0]
            if a.requires_grad: a.retain_grad()
            tut.append(a)
        kancalar.append(b.attn.attn_drop.register_forward_hook(k))
    return tut, kancalar


def rollout_chefer(model, x, hedef):
    tut, kancalar = _dikkat_kancalari(model)
    try:
        z = model(x)
        model.zero_grad(set_to_none=True)
        z.gather(1, hedef[:, None]).sum().backward()
    finally:
        for h in kancalar: h.remove()
    B, _, N, _ = tut[0].shape
    I = torch.eye(N, device=x.device).expand(B, N, N)
    Rr, Rc = I.clone(), I.clone()
    for a in tut:
        af = a.detach().float()
        r = 0.5 * af.mean(1) + 0.5 * I                       # rollout: başlar ortalaması + artık bağlantı
        r = r / r.sum(-1, keepdim=True); Rr = torch.bmm(r, Rr)
        c = (a.grad.float() * af).clamp(min=0).mean(1)         # Chefer 2021b
        Rc = Rc + torch.bmm(c, Rc)
    g = int(round((N - ONEK[0]) ** 0.5))
    def harita(R):
        m = R[:, 0, N - g * g:].reshape(B, 1, g, g)
        return _olcekle(F.interpolate(m, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0])
    return harita(Rr), harita(Rc), z.detach()


def _olcekle(h):
    h = h - h.flatten(1).min(1).values[:, None, None]
    return h / (h.flatten(1).max(1).values[:, None, None] + 1e-8)


def haritalar(model, x, hedef, ad, katman, rng):
    """{yöntem: (B, H, W) [0,1] tensör}, lojitler."""
    H = {}
    H["gradcam"], z = gradcam(model, x, hedef, ad, katman)
    if ad in VIT:
        H["rollout"], H["chefer"], _ = rollout_chefer(model, x, hedef)
    H["rastgele"] = torch.rand(x.shape[0], *x.shape[-2:], generator=rng, device="cpu").to(x.device)
    return {k: v.detach().float() for k, v in H.items()}, z


# ------------------------------------------------------------------ ölçütler
def maske_olcut(h, m):
    """h: (H,W) [0,1] numpy, m: (H,W) bool."""
    from scipy.ndimage import binary_dilation
    alan = float(m.mean())
    if alan == 0: return dict(alan=0.0)
    md = binary_dilation(m, iterations=2)
    iy, ix = np.unravel_index(np.argmax(h), h.shape)
    return dict(alan=alan, isaret=float(md[iy, ix]), enerji=float((h * m).sum() / (h.sum() + 1e-8)),
                auprc=float(average_precision_score(m.ravel(), h.ravel())))


def bulanik(x8, sigma=8.0):
    k = int(4 * sigma) | 1; t = torch.arange(k, device=x8.device, dtype=torch.float32) - k // 2
    g = torch.exp(-t ** 2 / (2 * sigma ** 2)); g = g / g.sum()
    xf = x8.float()
    xf = F.conv2d(F.pad(xf, (k // 2, k // 2, 0, 0), mode="reflect"), g.view(1, 1, 1, k).repeat(3, 1, 1, 1), groups=3)
    xf = F.conv2d(F.pad(xf, (0, 0, k // 2, k // 2), mode="reflect"), g.view(1, 1, k, 1).repeat(3, 1, 1, 1), groups=3)
    return xf


@torch.no_grad()
def egriler(model, x8, hedef, h, dolgu, T, mean, std, amp, adim=20):
    """x8: (B,3,H,W) uint8 GPU, h: (B,H,W) harita. Döndürür silme_auc, ekleme_auc (B,)."""
    B, _, H, W = x8.shape
    sira = torch.argsort(h.flatten(1), 1, descending=True)
    xf = x8.float(); df = dolgu
    sil, ekl = [], []
    for s in range(adim + 1):
        n = int(round(s / adim * H * W))
        mk = torch.zeros(B, H * W, device=x8.device)
        if n: mk.scatter_(1, sira[:, :n], 1.0)
        mk = mk.view(B, 1, H, W)
        for hedef_liste, giris in ((sil, xf * (1 - mk) + df * mk), (ekl, df * (1 - mk) + xf * mk)):
            g = ((giris / 255) - mean) / std
            with torch.autocast("cuda", dtype=amp, enabled=amp is not None):
                p = torch.softmax(model(g).float() / T, 1).gather(1, hedef[:, None])[:, 0]
            hedef_liste.append(p)
    sil = torch.stack(sil, 1); ekl = torch.stack(ekl, 1)
    auc = lambda c: ((c[:, 1:] + c[:, :-1]) / 2).mean(1)
    return auc(sil).cpu().numpy(), auc(ekl).cpu().numpy()


def rastgelelestir(model, oran, gen):
    params = [p for p in model.parameters() if p.dim() > 0]
    k = int(round(oran * len(params)))
    with torch.no_grad():
        for p in params[::-1][:k]:
            s = p.float().std().item() if p.numel() > 1 else 1.0
            p.copy_((torch.randn(p.shape, generator=gen, device="cpu") * (s if s > 0 else 0.02)).to(p))


# ------------------------------------------------------------------ veri
def teknofest_lezyon(a):
    d, _ = E.veri_yukle(argparse.Namespace(veri="teknofest", girdi="png_gri", boyut=224, kademe="G1"))
    secim = np.flatnonzero(np.isin(d["y"], [1, 2]))
    mdir = os.path.join(A.VERI, "maskeler_train")
    var = np.array([os.path.exists(os.path.join(mdir, d["id"][i] + ".png")) for i in secim])
    secim = secim[var]
    return d, secim


def teknofest_maske(i):
    from hazirla import oku_png
    return oku_png(os.path.join(A.VERI, "maskeler_train", i + ".png"), 224, rgb=False)[0] > 127


def aisd_veri():
    d = E._onbellek("aisd_png_gri_224.pt")
    Et = pd.read_csv(os.path.join(A.VERI, "dis", "aisd", "etiket.csv"), dtype={"id": str, "hasta": str})
    poz = {i: k for k, i in enumerate(d["id"])}
    Et = Et[Et.etiket == "Iskemi"].reset_index(drop=True)
    return d, Et, poz


def aisd_maske(hasta, kesit):
    k = os.path.join(A.VERI, "dis", "aisd", "acik")
    im = sorted(glob.glob(os.path.join(k, "image", hasta, "*.png")))
    m = np.asarray(Image.open(os.path.join(k, "mask", hasta, os.path.basename(im[kesit]))))
    m = np.isin(m, [2, 3, 5]).astype(np.uint8) * 255
    return np.asarray(Image.fromarray(m).resize((224, 224), Image.NEAREST)) > 127


# ------------------------------------------------------------------ ana
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--deney", default="G1_png_gri_224_wce_dis2")
    ap.add_argument("--tohum", type=int, default=42)
    ap.add_argument("--katlar", default="0,1,2,3,4")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--n-egri", type=int, default=100, help="kat başına sadakat eğrisi kesit sayısı")
    ap.add_argument("--n-akil", type=int, default=32, help="akıl sağlığı testi kesit sayısı (yalnız kat 0)")
    ap.add_argument("--n-aisd", type=int, default=1000, help="AISD iskemi kesitlerinden örneklem (0 = atla)")
    ap.add_argument("--smoke", type=int, default=0, help=">0: her adımda bu kadar kesit")
    a = ap.parse_args()
    if a.smoke: a.n_egri = a.n_akil = a.smoke; a.n_aisd = 5 * a.smoke
    os.environ["INME_ONEGITIMSIZ"] = "1"                        # ağırlık dosyadan gelir
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = torch.bfloat16 if dev.type == "cuda" and torch.cuda.is_bf16_supported() else None
    od = os.path.join(A.SONUC_DIR, "xai", a.deney + ("_smoke" if a.smoke else ""), a.model); os.makedirs(od, exist_ok=True)
    t0 = time.time()

    d, secim = teknofest_lezyon(a)
    dA, EA, pozA = aisd_veri() if a.n_aisd else (None, None, None)
    if a.n_aisd:
        rs = np.random.default_rng(2026)
        hastalar = np.array(sorted(EA.hasta.unique())); rs.shuffle(hastalar)
        parca = {h: k % 5 for k, h in enumerate(hastalar)}           # hasta → kat modeli
        EA = EA.sample(n=min(a.n_aisd, len(EA)), random_state=2026).reset_index(drop=True)
        EA["kat"] = EA.hasta.map(parca)
    print(f"[{a.model}] TEKNOFEST lezyonlu (maskeli) {len(secim)} kesit; AISD iskemi örneklemi "
          f"{0 if EA is None else len(EA)}; {dev} ({time.time()-t0:.0f} s)", flush=True)

    m0 = M.kur(a.model, 3, 224); mean, std = M.normalizasyon(m0); del m0
    mean = torch.tensor(mean, device=dev).view(1, 3, 1, 1); std = torch.tensor(std, device=dev).view(1, 3, 1, 1)
    rng = torch.Generator().manual_seed(2026)
    MK, EG, AK, HR = {"teknofest": [], "aisd": []}, [], [], {"teknofest": {}, "aisd": {}}

    def model_yukle(kat):
        kd = os.path.join(A.SONUC_DIR, "teknofest", a.deney, a.model, f"t{a.tohum}", f"k{kat}")
        oz = json.load(open(os.path.join(kd, "ozet.json")))
        m = M.kur(a.model, 3, 224)
        m.load_state_dict(torch.load(os.path.join(kd, "en_iyi.pt"), map_location="cpu"), strict=True)
        ONEK[0] = getattr(m, "num_prefix_tokens", 1)
        return m.to(dev).eval(), float(oz["sicaklik"])

    def isle(model, T, katman, X, ids, y, maskeler, kume, kat, egri_n):
        for b in range(0, len(ids), a.batch):
            sl = slice(b, b + a.batch)
            x8 = X[sl].to(dev); hedef = torch.as_tensor(y[sl], device=dev)
            x = E.hazir(x8, 224, mean, std)
            with torch.autocast(dev.type, dtype=amp, enabled=amp is not None):
                H, z = haritalar(model, x, hedef, a.model, katman, rng)
            tah = z.float().argmax(1).cpu().numpy()
            for yn, h in H.items():
                hn = h.float().cpu().numpy()
                for j, i in enumerate(ids[sl]):
                    r = maske_olcut(hn[j], maskeler[b + j]); r.update(id=i, kat=kat, yontem=yn, sinif=SINIF[y[b + j]],
                                                                       dogru=bool(tah[j] == y[b + j]))
                    MK[kume].append(r)
                if yn != "rastgele":
                    k64 = (F.interpolate(h[:, None].float(), size=64, mode="area")[:, 0] * 255).byte().cpu().numpy()
                    HR[kume].setdefault(yn, []).append(k64)
            HR[kume].setdefault("_id", []).extend(list(ids[sl]))
            if egri_n and b < egri_n:
                for dolgu_ad in ("bulanik", "doku"):
                    df = bulanik(x8) if dolgu_ad == "bulanik" else torch.full_like(x8, DOKU_GRI, dtype=torch.float32)
                    for yn, h in H.items():
                        s_, e_ = egriler(model, x8, hedef, h.float(), df, T, mean, std, amp)
                        for j, i in enumerate(ids[sl]):
                            EG.append(dict(id=i, kat=kat, yontem=yn, dolgu=dolgu_ad, sinif=SINIF[y[b + j]],
                                           dogru=bool(tah[j] == y[b + j]), silme_auc=s_[j], ekleme_auc=e_[j]))

    katlar = [int(k) for k in a.katlar.split(",")]
    for kat in katlar:
        model, T = model_yukle(kat); katman = hedef_katman(model, a.model)
        sec = secim[d["dis"][secim] == kat]
        if a.smoke: sec = sec[:a.smoke * 2]
        maskeler = [teknofest_maske(i) for i in d["id"][sec]]
        isle(model, T, katman, d["X"][sec], d["id"][sec], d["y"][sec], maskeler, "teknofest", kat,
             min(a.n_egri, len(sec)))
        print(f"  kat {kat}: TEKNOFEST {len(sec)} kesit ({time.time()-t0:.0f} s)", flush=True)
        if EA is not None:
            G = EA[EA.kat == kat]
            if len(G):
                idx = [pozA[i] for i in G.id]
                maskeler = [aisd_maske(h, int(k)) for h, k in zip(G.hasta, G.kesit)]
                isle(model, T, katman, dA["x"][idx], G.id.values, np.ones(len(G), int), maskeler, "aisd", kat, 0)
                print(f"  kat {kat}: AISD {len(G)} kesit ({time.time()-t0:.0f} s)", flush=True)
        if kat == katlar[0] and a.n_akil:                       # akıl sağlığı: kademeli rastgeleleştirme
            sec_a = sec[:a.n_akil]
            x8 = d["X"][sec_a].to(dev); hedef = torch.as_tensor(d["y"][sec_a], device=dev)
            x = E.hazir(x8, 224, mean, std)
            with torch.autocast(dev.type, dtype=amp, enabled=amp is not None):
                H0, _ = haritalar(model, x, hedef, a.model, katman, rng)
            gen = torch.Generator().manual_seed(7)
            for oran in (0.25, 0.5, 0.75, 1.0):
                mr, _ = model_yukle(kat); rastgelelestir(mr, oran, gen); kr = hedef_katman(mr, a.model)
                with torch.autocast(dev.type, dtype=amp, enabled=amp is not None):
                    H1, _ = haritalar(mr, x, hedef, a.model, kr, rng)
                for yn in H0:
                    if yn == "rastgele": continue
                    p = F.interpolate(H0[yn][:, None].float(), size=56, mode="area")[:, 0].flatten(1).cpu().numpy()
                    q = F.interpolate(H1[yn][:, None].float(), size=56, mode="area")[:, 0].flatten(1).cpu().numpy()
                    for j, i in enumerate(d["id"][sec_a]):
                        AK.append(dict(id=i, yontem=yn, oran=oran, spearman=float(spearmanr(p[j], q[j])[0])))
                del mr; torch.cuda.empty_cache()
            print(f"  akıl sağlığı testi ({time.time()-t0:.0f} s)", flush=True)
        del model; torch.cuda.empty_cache()

    for kume, L in MK.items():
        if L: pd.DataFrame(L).to_csv(os.path.join(od, f"maske_{kume}.csv"), index=False)
    if EG: pd.DataFrame(EG).to_csv(os.path.join(od, "egri.csv"), index=False)
    if AK: pd.DataFrame(AK).to_csv(os.path.join(od, "akil.csv"), index=False)
    for kume, Hk in HR.items():
        if Hk.get("_id"):
            np.savez_compressed(os.path.join(od, f"haritalar_{kume}.npz"), id=np.array(Hk.pop("_id")),
                                **{k: np.concatenate(v) for k, v in Hk.items()})
    # kısa özet
    for kume, L in MK.items():
        if not L: continue
        D = pd.DataFrame(L); D = D[D.alan > 0]
        oz = D.groupby("yontem")[["isaret", "enerji", "auprc", "alan"]].mean().round(3)
        print(f"[{a.model}] {kume} maske örtüşmesi (ortalama):\n{oz.to_string()}", flush=True)
    if EG:
        oz = pd.DataFrame(EG).groupby(["dolgu", "yontem"])[["silme_auc", "ekleme_auc"]].mean().round(3)
        print(f"[{a.model}] sadakat (silme düşük, ekleme yüksek iyi):\n{oz.to_string()}", flush=True)
    if AK:
        oz = pd.DataFrame(AK).groupby(["yontem", "oran"]).spearman.mean().round(3).unstack()
        print(f"[{a.model}] akıl sağlığı (Spearman ρ; düşmeli):\n{oz.to_string()}", flush=True)
    print(f"[{a.model}] bitti ({(time.time()-t0)/60:.1f} dk) → {od}", flush=True)


if __name__ == "__main__":
    main()
