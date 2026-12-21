"""
Bir modeli tek tohumla, bir veri kümesinin bir bölme kademesinde 5 dış katta eğitir (UHeM sürümü).

Verimlilik (UHeM bütün düğümü ayırır; bir GPU'yu birkaç eğitim paylaşır):
- Tüm veri uint8 olarak GPU belleğinde durur; DataLoader ve CPU işçisi yoktur.
- Artırma (rastgele kırpma-ölçekleme, yatay çevirme, ±10° döndürme, %5 kaydırma) GPU'da,
  örnek başına ayrı parametrelerle tek bir affine_grid + grid_sample ile yapılır.
- bf16 (A100/H200) ya da fp16 + GradScaler (V100), TF32, channels_last.
- Kat düzeyinde devam: bitmiş katlar atlanır. DUGUM_BITIS (unix zamanı) verilmişse ve yeni katı
  bitirecek süre kalmamışsa 75 koduyla çıkar; düğüm işçisi görevi başka bir işe bırakır.

Erken durdurma, ağırlık seçimi ve sıcaklık ölçekleme yalnız İÇ DOĞRULAMAYA bakar; dış kat her epoch'ta
yalnızca ölçülüp kaydedilir (A2).

Çıktılar: sonuclar/<veri>/<deney>/<model>/t<tohum>/k<kat>/
  gecmis.csv, lojit_ic.csv, lojit_dis.csv, lojit_test.csv (teknofest), ozet.json, en_iyi.pt (isteğe bağlı)
  --dis-kumeler verilirse ayrıca her kat için lojit_<küme>.csv (dış test: leon, rsna_dis, aisd; yalnız id + lojit,
  etiketler değerlendirmede veri/dis/... dosyalarından eklenir). Dış veri hiçbir seçimde kullanılmaz: erken durdurma,
  ağırlık seçimi ve sıcaklık yine yalnız iç doğrulamadan gelir; dış lojitler seçilen ağırlıkla bir kez hesaplanır.

Örnekler:
  python egitim.py --model convnextv2_t --kademe G1 --tohum 42
  python egitim.py --model deit3_s --kademe G0 --tohum 123
  python egitim.py --model convnextv2_t --kademe L --tohum 42                 (A1b)
  python egitim.py --model deit3_s --kademe Gcihaz --tohum 42                 (A1c)
  python egitim.py --veri rsna_sim --model deit3_s --kademe Ghasta --tohum 42 (A1d)
  python egitim.py --model vit_s --kademe G1 --tohum 42 --lineer-prob         (A5)
  python egitim.py --model deit3_s --kademe G1 --tohum 42 --kayip wce_ls      (A6)
  python egitim.py --model maxvit_t --kademe G1 --girdi png_gri --dis-kumeler leon,rsna_dis,aisd --tohum 42  (dış test)
"""
import argparse, json, math, os, random, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
import ayarlar as A
import modeller as M

DEVAM_KODU = 75   # süre yetmedi: görev yarım kaldı, başka bir iş sürdürür


def args_():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", default="teknofest", choices=list(A.VERI_KUMELERI))
    ap.add_argument("--model", required=True, choices=list(A.MODELLER))
    ap.add_argument("--kademe", default="G1")
    ap.add_argument("--girdi", default="hu3", choices=["hu3", "png_gri"])
    ap.add_argument("--boyut", type=int, default=224)
    ap.add_argument("--kayip", default="wce", choices=["wce", "wce_ls", "ce"])
    ap.add_argument("--tohum", type=int, required=True)
    ap.add_argument("--katlar", default="0,1,2,3,4")
    ap.add_argument("--epoch", type=int, default=100)
    ap.add_argument("--sabir", type=int, default=15)
    ap.add_argument("--min-epoch", type=int, default=10)
    ap.add_argument("--isinma", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--degerlendirme-batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--lineer-prob", action="store_true")
    ap.add_argument("--kaydet-agirlik", action="store_true")
    ap.add_argument("--derle", action="store_true", help="torch.compile (uzun işlerde hızlandırır, ilk epoch yavaş)")
    ap.add_argument("--smoke", type=int, default=0, help=">0: her kümeden bu kadar örnek, 2 epoch")
    ap.add_argument("--dis-kumeler", default="", help="virgülle: leon,rsna_dis,aisd (önbellek <küme>_<girdi>_<boyut>.pt)")
    ap.add_argument("--deney-eki", default="", help="deney adının 'dis' parçasına ek (ör. 2 → ..._dis2); aynı koşulu yeniden koşmak için")
    a = ap.parse_args()
    a.dis_kumeler = [k for k in a.dis_kumeler.split(",") if k]
    if a.kademe not in A.VERI_KUMELERI[a.veri]["kademeler"]:
        ap.error(f"{a.veri} için kademe {A.VERI_KUMELERI[a.veri]['kademeler']} olmalı")
    return a


def deney_adi(a):
    p = [a.kademe, a.girdi, str(a.boyut), a.kayip] + (["lp"] if a.lineer_prob else []) + (["dis" + a.deney_eki] if a.dis_kumeler else [])
    return "_".join(p) + ("_smoke" if a.smoke else "")


def tohumla(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


# ------------------------------------------------------------------ veri
def _onbellek(ad):
    """Önbelleği düğümün belleğindeki (/dev/shm) bir kopyadan yükle. Bir düğümde 16 eğitim aynı dosyayı BeeGFS'ten
    eşzamanlı okuyunca okuma takılabiliyor (iş 594842: 16 süreç aisd önbelleğinde FhgfsOpsHelper_flushCache'te
    durdu). Kopyayı düğümdeki ilk süreç dosya kilidiyle bir kez çıkarır; ötekiler bekleyip bellekten okur.
    Kopyanın adı boyut ve değişiklik zamanını içerir, önbellek yeniden üretilirse eski kopya kullanılmaz.
    INME_SHM=0 ile kapatılır."""
    yol = os.path.join(A.ONBELLEK_DIR, ad)
    shm = os.environ.get("INME_SHM", "/dev/shm/inme_onbellek")
    if shm != "0" and os.path.isdir("/dev/shm"):
        import fcntl, shutil
        st = os.stat(yol)
        hedef = os.path.join(shm, f"{st.st_size}_{int(st.st_mtime)}_{ad}")
        os.makedirs(shm, exist_ok=True)
        with open(hedef + ".kilit", "w") as kilit:
            fcntl.flock(kilit, fcntl.LOCK_EX)
            if not os.path.exists(hedef):
                tmp = f"{hedef}.tmp{os.getpid()}"
                shutil.copyfile(yol, tmp); os.replace(tmp, hedef)
                print(f"  önbellek düğüm belleğine kopyalandı: {ad} ({st.st_size/1e9:.2f} GB)", flush=True)
        yol = hedef
    return torch.load(yol, map_location="cpu")


def veri_yukle(a):
    """Döndürür: havuz (X, y, dis, ic, id, kopya) ve test (teknofest için; diğerlerinde boş)."""
    sinif = {c: i for i, c in enumerate(A.VERI_KUMELERI[a.veri]["siniflar"])}
    d = _onbellek(f"{a.veri}_{a.girdi}_{a.boyut}.pt")
    poz = {i: k for k, i in enumerate(d["id"])}
    test = None
    if a.veri == "teknofest":
        S = pd.read_csv(A.BOLME_CSV, dtype={"id": str}); S = S[S.kullan]
        te = S[S.split != "train"].reset_index(drop=True)
        test = dict(X=d["x"][[poz[i] for i in te.id]], y=te.label3.map(sinif).values, id=te.id.values,
                    split=te.split.values, temiz=(te.train_benzeri_var.astype(str) == "False").values)

    if a.kademe != "L":
        K = pd.read_csv(os.path.join(A.BOLUM_DIR, a.veri, f"katlar_{a.kademe}.csv"), dtype={"id": str})
        return dict(X=d["x"][[poz[i] for i in K.id]], y=K.etiket.map(sinif).values, dis=K.dis_kat.values,
                    ic=K[[f"ic{k}" for k in range(5)]].values.astype(bool), id=K.id.values,
                    kopya=np.zeros(len(K), bool)), test

    # L: literatür protokolü = asıl kesitler + overlay kopyaları, kesit düzeyinde rastgele bölme
    K = pd.read_csv(os.path.join(A.BOLUM_DIR, a.veri, "katlar_G0.csv"), dtype={"id": str})
    L = _onbellek(f"L_{a.veri}_{a.girdi}_{a.boyut}.pt")
    lab = dict(zip(K.id, K.etiket))
    X = torch.cat([d["x"][[poz[i] for i in K.id]], L["x"]])
    ids = np.concatenate([K.id.values, np.array(L["id"])])
    y = np.array([sinif[lab[i]] for i in ids])
    kopya = np.r_[np.zeros(len(K), bool), np.ones(len(L["id"]), bool)]
    dis = np.full(len(y), -1)
    for k, (_, v) in enumerate(StratifiedKFold(5, shuffle=True, random_state=2026).split(np.zeros(len(y)), y)):
        dis[v] = k
    ic = np.zeros((len(y), 5), bool)
    for k in range(5):
        h = np.where(dis != k)[0]
        _, v = next(iter(StratifiedKFold(7, shuffle=True, random_state=2026 + k).split(h, y[h])))
        ic[h[v], k] = True
    return dict(X=X, y=y, dis=dis, ic=ic, id=ids, kopya=kopya), test


# ------------------------------------------------------------------ GPU artırma
def gpu_artir(x, boyut, gen, mean, std):
    """x: uint8 (B,3,H,W) GPU. Örnek başına: RandomResizedCrop(0.85–1, oran 0.9–1.1), yatay çevirme,
    ±10° döndürme, ±%5 kaydırma; tek affine_grid + grid_sample (bilinear). Çıktı normalize edilmiş float."""
    B, dev = x.shape[0], x.device
    u = lambda: torch.rand(B, device=dev, generator=gen)
    alan = 0.85 + 0.15 * u()
    oran = torch.exp(math.log(0.9) + (math.log(1.1) - math.log(0.9)) * u())
    gw = torch.sqrt(alan * oran).clamp(max=1.0); gh = torch.sqrt(alan / oran).clamp(max=1.0)
    cx = (1 - gw) * (2 * u() - 1); cy = (1 - gh) * (2 * u() - 1)            # kırpma merkezi
    cev = torch.where(u() < 0.5, -1.0, 1.0)
    aci = (2 * u() - 1) * math.radians(10)
    tx = 0.1 * (2 * u() - 1); ty = 0.1 * (2 * u() - 1)                       # ±%5 (normalize koordinat 2 birim)
    c, s = torch.cos(aci), torch.sin(aci)
    theta = torch.stack([torch.stack([c * gw * cev, -s * gh, cx + tx], 1),
                         torch.stack([s * gw * cev, c * gh, cy + ty], 1)], 1)
    xf = x.float().div_(255)
    grid = F.affine_grid(theta, (B, 3, boyut, boyut), align_corners=False)
    out = F.grid_sample(xf, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return (out - mean) / std


def hazir(x, boyut, mean, std):
    xf = x.float().div_(255)
    if xf.shape[-1] != boyut:
        xf = F.interpolate(xf, size=(boyut, boyut), mode="bilinear", antialias=True, align_corners=False)
    return (xf - mean) / std


@torch.no_grad()
def lojit(model, X, idx, boyut, mean, std, amp, bs, cl):
    model.eval(); Z = []
    for i in range(0, len(idx), bs):
        x = hazir(X[idx[i:i + bs]].to(mean.device, non_blocking=True), boyut, mean, std)
        if cl: x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(x.device.type, dtype=amp, enabled=amp is not None):
            Z.append(model(x).float())
    return torch.cat(Z).cpu() if Z else torch.zeros(0, 1)


def sicaklik(z, y):
    z = torch.as_tensor(z, dtype=torch.float64); y = torch.as_tensor(y)
    logt = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([logt], lr=0.1, max_iter=200)
    def kapan():
        opt.zero_grad(); l = F.cross_entropy(z / logt.exp(), y); l.backward(); return l
    opt.step(kapan)
    return float(np.clip(logt.exp().item(), 0.05, 20.0))


def kaydet_lojit(yol, ids, y, Z, **ek):
    D = pd.DataFrame({"id": ids, "y": y})
    for j in range(Z.shape[1]): D[f"z{j}"] = Z[:, j]
    for k, v in ek.items(): D[k] = v
    D.to_csv(yol, index=False)


# ------------------------------------------------------------------ ana döngü
def main():
    a = args_()
    cfg = A.MODELLER[a.model]
    n_sinif = len(A.VERI_KUMELERI[a.veri]["siniflar"])
    lr = a.lr or (cfg["lr"] * 10 if a.lineer_prob else cfg["lr"])
    if a.smoke: a.epoch, a.min_epoch, a.sabir = 2, 1, 1
    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", "2"))))
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
        amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:                                    # yalnız sınama içindir (INME_CPU_SINAMA=1)
        assert os.environ.get("INME_CPU_SINAMA"), "GPU gerekli"
        dev, amp = torch.device("cpu"), None
    gpu_adi = torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"
    cl = cfg.get("ozel") is None            # channels_last yalnız timm modellerinde
    bitis = float(os.environ.get("DUGUM_BITIS", "inf"))
    kok = os.path.join(A.SONUC_DIR, a.veri, deney_adi(a), a.model, f"t{a.tohum}")
    os.makedirs(kok, exist_ok=True)

    t0 = time.time()
    tr, te = veri_yukle(a)
    X = tr["X"].to(dev); Xte = te["X"].to(dev) if te else None
    # dış kümeler CPU'da kalır (GPU başına 4 eğitimde ~3,4 GB × 4 tasarruf); yalnız kat sonunda bir kez okunur
    DIS = {k: _onbellek(f"{k}_{a.girdi}_{a.boyut}.pt") for k in a.dis_kumeler}
    m0 = M.kur(a.model, n_sinif, a.boyut); mean, std = M.normalizasyon(m0); del m0
    mean = torch.tensor(mean, device=dev).view(1, 3, 1, 1); std = torch.tensor(std, device=dev).view(1, 3, 1, 1)
    print(f"[{a.veri}/{deney_adi(a)} | {a.model} | tohum {a.tohum}] havuz {len(tr['y'])}, "
          f"test {len(te['y']) if te else 0}, dış {({k: len(d['id']) for k, d in DIS.items()})}, {gpu_adi}, amp {amp}, "
          f"GPU belleği {torch.cuda.memory_allocated()/1e9 if dev.type == 'cuda' else 0:.1f} GB ({time.time()-t0:.0f} s)", flush=True)

    kat_suresi = None
    for k in [int(x) for x in a.katlar.split(",")]:
        kdir = os.path.join(kok, f"k{k}")
        if os.path.exists(os.path.join(kdir, "ozet.json")):
            print(f"  kat {k}: zaten var, atlanıyor", flush=True); continue
        if kat_suresi and time.time() + 1.2 * kat_suresi > bitis:
            print(f"  kat {k}: düğüm süresi yetmeyecek, görev bırakılıyor", flush=True)
            sys.exit(DEVAM_KODU)
        tk = time.time()
        os.makedirs(kdir, exist_ok=True)
        tohum = a.tohum * 10 + k; tohumla(tohum)
        gen = torch.Generator(device=dev).manual_seed(tohum); cgen = torch.Generator().manual_seed(tohum)
        ite = np.where(tr["dis"] == k)[0]; iva = np.where(tr["ic"][:, k])[0]
        itr = np.where((tr["dis"] != k) & ~tr["ic"][:, k])[0]
        tet = np.arange(len(te["y"])) if te else np.zeros(0, int)
        if a.smoke:
            r = np.random.default_rng(0)
            itr, iva, ite, tet = [r.choice(v, min(a.smoke, len(v)), replace=False) if len(v) else v
                                  for v in (itr, iva, ite, tet)]
        ytr_np = tr["y"][itr]
        frek = np.bincount(ytr_np, minlength=n_sinif)
        w = torch.tensor(len(ytr_np) / (n_sinif * np.maximum(frek, 1)), dtype=torch.float32, device=dev)
        crit = {"wce": nn.CrossEntropyLoss(weight=w), "wce_ls": nn.CrossEntropyLoss(weight=w, label_smoothing=0.1),
                "ce": nn.CrossEntropyLoss()}[a.kayip]
        itr_g = torch.as_tensor(itr, device=dev); ytr_g = torch.as_tensor(tr["y"], device=dev)

        model = M.kur(a.model, n_sinif, a.boyut).to(dev)
        if cl: model = model.to(memory_format=torch.channels_last)
        if a.lineer_prob:
            for p in model.parameters(): p.requires_grad = False
            for p in M.siniflandirici_parametreleri(model): p.requires_grad = True
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=a.wd, fused=dev.type == "cuda")
        n_adim = len(itr) // a.batch
        adim = a.epoch * n_adim; isin = max(1, a.isinma * n_adim)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / isin if s < isin else 0.5 * (1 + math.cos(math.pi * (s - isin) / max(1, adim - isin))))
        scaler = torch.amp.GradScaler("cuda", enabled=amp == torch.float16)
        ileri = torch.compile(model) if a.derle else model

        yva, yds = tr["y"][iva], tr["y"][ite]
        en_iyi, en_iyi_ep, sabir, gecmis, durum = (-1.0, 0.0), -1, 0, [], None
        for ep in range(a.epoch):
            model.train(); t1 = time.time(); top = torch.zeros((), device=dev)
            sira = itr_g[torch.randperm(len(itr), generator=cgen).to(dev)]
            for b in range(n_adim):
                bi = sira[b * a.batch:(b + 1) * a.batch]
                x = gpu_artir(X[bi], a.boyut, gen, mean, std)
                if cl: x = x.contiguous(memory_format=torch.channels_last)
                with torch.autocast(dev.type, dtype=amp, enabled=amp is not None):
                    loss = crit(ileri(x).float(), ytr_g[bi])
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
                top += loss.detach()
            ort_kayip = (top / max(1, n_adim)).item()
            zva = lojit(model, X, iva, a.boyut, mean, std, amp, a.degerlendirme_batch, cl)
            f_ic = f1_score(yva, zva.argmax(1).numpy(), average="macro")
            l_ic = F.cross_entropy(zva, torch.as_tensor(yva)).item()
            zds = lojit(model, X, ite, a.boyut, mean, std, amp, a.degerlendirme_batch, cl)   # yalnız kayıt (A2)
            f_ds = f1_score(yds, zds.argmax(1).numpy(), average="macro")
            gecmis.append(dict(epoch=ep, kayip=ort_kayip, ic_f1=f_ic, ic_kayip=l_ic, dis_f1=f_ds,
                               sure_s=time.time() - t1, goruntu_s=n_adim * a.batch / max(1e-6, time.time() - t1)))
            print(f"  k{k} ep{ep:03d} kayıp {ort_kayip:.4f} iç F1 {f_ic:.4f} iç kayıp {l_ic:.4f} | dış F1 {f_ds:.4f} "
                  f"({time.time()-t1:.0f} s, {gecmis[-1]['goruntu_s']:.0f} görüntü/s)", flush=True)
            if (f_ic, -l_ic) > en_iyi:
                en_iyi, en_iyi_ep, sabir = (f_ic, -l_ic), ep, 0
                durum = {n: v.detach().clone() for n, v in model.state_dict().items()}
            else:
                sabir += 1
                if ep + 1 >= a.min_epoch and sabir >= a.sabir:
                    break
            if time.time() > bitis - 120:
                print("  düğüm süresi doluyor; kat yarım bırakılıyor", flush=True); sys.exit(DEVAM_KODU)

        G = pd.DataFrame(gecmis); G.to_csv(os.path.join(kdir, "gecmis.csv"), index=False)
        model.load_state_dict(durum)
        if a.kaydet_agirlik:
            torch.save({n: v.cpu() for n, v in durum.items()}, os.path.join(kdir, "en_iyi.pt"))
        zva = lojit(model, X, iva, a.boyut, mean, std, amp, a.degerlendirme_batch, cl).numpy()
        zds = lojit(model, X, ite, a.boyut, mean, std, amp, a.degerlendirme_batch, cl).numpy()
        Tsic = sicaklik(zva, yva)
        kaydet_lojit(os.path.join(kdir, "lojit_ic.csv"), tr["id"][iva], yva, zva, kopya=tr["kopya"][iva])
        kaydet_lojit(os.path.join(kdir, "lojit_dis.csv"), tr["id"][ite], yds, zds, kopya=tr["kopya"][ite])
        test_f1 = None
        if te:
            zte = lojit(model, Xte, tet, a.boyut, mean, std, amp, a.degerlendirme_batch, cl).numpy()
            kaydet_lojit(os.path.join(kdir, "lojit_test.csv"), te["id"][tet], te["y"][tet], zte,
                         split=te["split"][tet], temiz=te["temiz"][tet])
            test_f1 = float(f1_score(te["y"][tet], zte.argmax(1), average="macro"))
        n_dis_kume = {}
        for ad_, d in DIS.items():
            idx = np.arange(len(d["id"])) if not a.smoke else np.arange(min(a.smoke, len(d["id"])))
            z = lojit(model, d["x"], idx, a.boyut, mean, std, amp, a.degerlendirme_batch, cl).numpy()
            D = pd.DataFrame({"id": np.asarray(d["id"])[idx]})
            for j in range(z.shape[1]): D[f"z{j}"] = z[:, j]
            D.to_csv(os.path.join(kdir, f"lojit_{ad_}.csv"), index=False, float_format="%.5f")
            n_dis_kume[ad_] = len(idx)
        kat_suresi = time.time() - tk
        oz = dict(vars(a), deney=deney_adi(a), kat=k, n_sinif=n_sinif, lr_kullanilan=lr, aile=cfg["aile"],
                  n_egitim=len(itr), n_ic=len(iva), n_dis=len(ite), en_iyi_epoch=int(en_iyi_ep),
                  durulan_epoch=int(len(gecmis) - 1), sicaklik=Tsic,
                  ic_f1=float(G.ic_f1[en_iyi_ep]), dis_f1_secilen=float(G.dis_f1[en_iyi_ep]),
                  dis_f1_kehanet=float(G.dis_f1.max()), dis_f1_kehanet_epoch=int(G.dis_f1.idxmax()),
                  test_f1=test_f1, n_dis_kume=n_dis_kume, sure_dk=kat_suresi / 60, goruntu_s=float(G.goruntu_s.median()),
                  amp=str(amp), torch=torch.__version__, gpu=gpu_adi,
                  tepe_bellek_gb=torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0)
        json.dump(oz, open(os.path.join(kdir, "ozet.json"), "w"), indent=2, ensure_ascii=False)
        print(f"  k{k} bitti: ep {en_iyi_ep}, iç F1 {oz['ic_f1']:.4f}, dış F1 {oz['dis_f1_secilen']:.4f} "
              f"(kehanet {oz['dis_f1_kehanet']:.4f}), T={Tsic:.3f}, {kat_suresi/60:.1f} dk", flush=True)
        del model, opt, ileri, durum
        if dev.type == "cuda": torch.cuda.empty_cache()
    print(f"tamamlandı: {(time.time()-t0)/60:.1f} dk", flush=True)


if __name__ == "__main__":
    main()
