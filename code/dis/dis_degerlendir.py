"""
Dış test değerlendirmesi: TEKNOFEST'te eğitilmiş modellerin (G1, png_gri) León, RSNA dış test ve AISD'deki başarımı.

Her kat modeli (model × tohum × kat = 15 koşu/model) dış kümelerin tamamını bir kez görmüştür (egitim.py
--dis-kumeler). Olasılıklar o katın iç doğrulamada öğrenilmiş sıcaklığıyla (T) ölçeklenir; T öncesi değerler de
yazılır. Karar kuralı TEKNOFEST'teki ile aynı: argmax. Dış veride hiçbir eşik ya da seçim yapılmaz.

Görevler (üç sınıflı model çıktısından):
  leon     : üç sınıf (InmeYok / Iskemi / Kanama)          makro-F1, dengeli doğruluk, AUROC (ovr), sınıf duyarlılıkları
  rsna_dis : Kanama ↔ KanamaYok                             skor p(Kanama); tahmin Kanama ⇔ argmax = Kanama
  aisd     : Iskemi ↔ InmeYok (Görünmez kesitler ayrı)      skor p(Iskemi); tahmin Iskemi ⇔ argmax = Iskemi
İki düzey:
  kesit    : her kesit bir örnek
  hasta    : sınıf skoru = hastanın kesitlerindeki en büyük olasılık; tahmin = en az bir kesitte o sınıfın argmax'ı
             (León hasta etiketi: herhangi bir kesitte Kanama → Kanama, değilse Iskemi → Iskemi, değilse InmeYok).
             AISD'de 393 hastanın 387'si iskemili: hasta düzeyinde yalnız duyarlılık anlamlıdır.
Toplama:
  koşu      : 15 koşunun ortalaması ± SS (model kararsızlığı)
  topluluk  : tohum başına 5 kat modelinin olasılık ortalaması; 3 tohumun ortalaması. %95 GA hasta kümeli bootstrap
              (hastalar yeniden örneklenir, kesitleri birlikte gelir). En iyi modelle eşli bootstrap farkı.
Ek:
  kalibrasyon kayması: ECE (15 kutu) iç doğrulama → dış küme, T ile
  sıralama uyumu: CV makro-F1 sıralaması ile dış ölçütlerin sıralaması (Kendall τ); CV iki girdi için:
                  aynı koşulardaki lojit_dis (png_gri) ve ana deney G1_hu3_224_wce (model_ozet.csv varsa)
  AISD alt kırılımlar: kesit kalınlığı; Görünmez kesitlerin tahmin dağılımı; Kanama yanlış alarmı
  boş kesit: önbellekte içerik oranı (gri > 30 olan piksel payı) ESIK_ICERIK'ten küçük kesitler 'bos' işaretlenir;
             ana sonuçlar boş kesitler hariç, ek tabloda dahil.

  uyumlaştırma (dis2): leon_u, aisd_u (kafa ölçeği TEKNOFEST'e), aisd_uy (ölçek + ~6 HU yoğunluk) kopyaları özgün
             kümenin etiketleri ve boş-kesit işaretiyle değerlendirilir; özgün ↔ uyumlu farkı aynı modelin aynı
             kesitlerinde eşli hasta kümeli bootstrap ile (uyum_farki.csv).

Çıktılar: sonuclar/analiz/dis/<deney>/  (kosu.csv, ozet_<düzey>.csv, topluluk.csv, ikili_bootstrap.csv,
          karisiklik_leon.csv, aisd_kalinlik.csv, aisd_gorunmez.csv, siralama.csv, bos_kesit.csv, rapor.txt)
Kullanım: python dis/dis_degerlendir.py [--deney G1_png_gri_224_wce_dis] [--n-boot 1000] [--bos-dahil]
"""
import argparse, glob, json, os, re, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy import stats
from scipy.special import softmax
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score, confusion_matrix
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import ayarlar as A

SINIF = ["InmeYok", "Iskemi", "Kanama"]          # TEKNOFEST modelinin çıktı sırası
KUMELER = ["leon", "rsna_dis", "aisd", "leon_u", "aisd_u", "aisd_uy"]
UYUM_CIFTLERI = [("leon", "leon_u"), ("aisd", "aisd_u"), ("aisd", "aisd_uy"), ("aisd_u", "aisd_uy")]


def taban(k):
    return re.sub(r"_uy?$", "", k)
ESIK_ICERIK = 0.05
ETIKET_YOLU = {"leon": os.path.join(A.VERI, "dis", "leon", "etiket.csv"),
               "rsna_dis": os.path.join(A.BOLUM_DIR, "rsna_dis", "ornek.csv"),
               "aisd": os.path.join(A.VERI, "dis", "aisd", "etiket.csv")}


# ------------------------------------------------------------------ ölçütler
def ece(p, y, n_bin=15):
    c = p.max(1); d = (p.argmax(1) == y).astype(float); e = 0.0
    for lo, hi in zip(np.linspace(0, 1, n_bin + 1)[:-1], np.linspace(0, 1, n_bin + 1)[1:]):
        m = (c > lo) & (c <= hi)
        if m.any(): e += m.mean() * abs(d[m].mean() - c[m].mean())
    return e


def ikili_olcut(y, s, tahmin, on=""):
    """y: 0/1 gerçek, s: pozitif skor, tahmin: 0/1."""
    tp = int(((tahmin == 1) & (y == 1)).sum()); fn = int(((tahmin == 0) & (y == 1)).sum())
    fp = int(((tahmin == 1) & (y == 0)).sum()); tn = int(((tahmin == 0) & (y == 0)).sum())
    r = {f"{on}duyarlilik": tp / max(tp + fn, 1), f"{on}ozgulluk": tn / max(tn + fp, 1),
         f"{on}f1": 2 * tp / max(2 * tp + fp + fn, 1), f"{on}n_poz": int(y.sum()), f"{on}n_neg": int((1 - y).sum())}
    r[f"{on}auroc"] = roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan
    r[f"{on}dengeli"] = (r[f"{on}duyarlilik"] + r[f"{on}ozgulluk"]) / 2 if r[f"{on}n_neg"] else np.nan
    return r


def olcutler(kume, E, p):
    """E: etiket tablosu (y3 / yb sütunları), p: (N,3) olasılık. Kesit düzeyi."""
    out = {}
    if kume == "leon":
        y = E.y3.values; yh = p.argmax(1)
        out.update(makro_f1=f1_score(y, yh, average="macro", labels=[0, 1, 2]), dengeli=balanced_accuracy_score(y, yh),
                   auroc=roc_auc_score(y, p, multi_class="ovr", labels=[0, 1, 2]), ece=ece(p, y))
        cm = confusion_matrix(y, yh, labels=[0, 1, 2])
        for j, c in enumerate(SINIF):
            out[f"duy_{c}"] = cm[j, j] / max(cm[j].sum(), 1)
            out[f"f1_{c}"] = 2 * cm[j, j] / max(cm[j].sum() + cm[:, j].sum(), 1)
    else:
        j = 2 if kume == "rsna_dis" else 1
        m = E.yb.values >= 0                          # AISD: Görünmez (-1) hariç
        y = E.yb.values[m]; s = p[m, j]; t = (p[m].argmax(1) == j).astype(int)
        out.update(ikili_olcut(y, s, t))
        q = np.stack([1 - s, s], 1); out["ece"] = ece(q, y)
        out["diger_sinif_alarm"] = float((p[m][y == 0].argmax(1) == (1 if j == 2 else 2)).mean()) if (y == 0).any() else np.nan
    return out


def hasta_olcut(kume, E, p):
    G = E.assign(**{f"p{j}": p[:, j] for j in range(3)}, a=p.argmax(1))
    if kume == "leon":
        H = G.groupby("hasta").agg(y=("y3", "max"), p1=("p1", "max"), p2=("p2", "max"),
                                   a1=("a", lambda v: (v == 1).any()), a2=("a", lambda v: (v == 2).any()))
        yh = np.where(H.a2, 2, np.where(H.a1, 1, 0))
        r = dict(h_makro_f1=f1_score(H.y, yh, average="macro", labels=[0, 1, 2]), h_dengeli=balanced_accuracy_score(H.y, yh),
                 h_n=len(H))
        for j, c in [(1, "Iskemi"), (2, "Kanama")]:
            yb = (H.y.values == j).astype(int)
            r[f"h_auroc_{c}"] = roc_auc_score(yb, H[f"p{j}"]) if 0 < yb.sum() < len(yb) else np.nan
            r[f"h_duy_{c}"] = float(((yh == j) & (yb == 1)).sum() / max(yb.sum(), 1))
        r["h_ozg_InmeYok"] = float(((yh == 0) & (H.y.values == 0)).sum() / max((H.y.values == 0).sum(), 1))
        return r
    j = 2 if kume == "rsna_dis" else 1
    G = G[G.yb >= 0]
    H = G.groupby("hasta").agg(y=("yb", "max"), s=(f"p{j}", "max"), t=("a", lambda v: (v == j).any()))
    r = ikili_olcut(H.y.values, H.s.values, H.t.values.astype(int), on="h_"); r["h_n"] = len(H)
    return r


# ------------------------------------------------------------------ veri
def etiketler(kume):
    E = pd.read_csv(ETIKET_YOLU[kume], dtype=str)
    if kume == "leon":
        E["y3"] = E.etiket.map({c: i for i, c in enumerate(SINIF)})
    elif kume == "rsna_dis":
        E["yb"] = (E.etiket == "Kanama").astype(int)
    else:
        E["yb"] = E.etiket.map({"Iskemi": 1, "InmeYok": 0, "Gorunmez": -1})
        E["kalinlik"] = E.kalinlik.astype(float)
    return E


def icerik_orani(kume):
    """Önbellekten her kesitin içerik oranı (gri > 30). Önbellek yoksa (yerel sınama) None."""
    yol = os.path.join(A.ONBELLEK_DIR, f"{kume}_png_gri_224.pt")
    if not os.path.exists(yol): return None
    import torch
    d = torch.load(yol, map_location="cpu")
    o = (d["x"][:, 0] > 30).float().mean((1, 2)).numpy()
    return pd.Series(o, index=list(d["id"]))


def kosulari_oku(deney):
    K = []
    for oz in sorted(glob.glob(os.path.join(A.SONUC_DIR, "teknofest", deney, "*", "t*", "k*", "ozet.json"))):
        o = json.load(open(oz)); d = os.path.dirname(oz)
        if not all(os.path.exists(os.path.join(d, f"lojit_{k}.csv")) for k in ["leon", "rsna_dis", "aisd"]): continue
        K.append(dict(model=o["model"], aile=o["aile"], tohum=o["tohum"], kat=o["kat"], T=o["sicaklik"], dir=d,
                      cv_f1=o["dis_f1_secilen"]))
    return pd.DataFrame(K)


def lojit(d, kume, sira):
    L = pd.read_csv(os.path.join(d, f"lojit_{kume}.csv"), dtype={"id": str}).set_index("id").loc[sira]
    return L[["z0", "z1", "z2"]].values


# ------------------------------------------------------------------ bootstrap
def _boot_is(arg):
    kume, E, P, hidx, n_boot, tohum, duzey = arg
    rng = np.random.default_rng(tohum); hastalar = list(hidx); out = []
    for _ in range(n_boot):
        sec = rng.integers(0, len(hastalar), len(hastalar))
        idx = np.concatenate([hidx[hastalar[i]] for i in sec])
        Eb = E.iloc[idx].copy(); Eb["hasta"] = np.repeat(np.arange(len(sec)), [len(hidx[hastalar[i]]) for i in sec])
        out.append({m: (olcutler(kume, Eb, P[m][idx]) if duzey == "kesit" else hasta_olcut(kume, Eb, P[m][idx])) for m in P})
    return out


def bootstrap(kume, E, P, n_boot, duzey, n_is):
    hidx = {h: np.asarray(v) for h, v in E.groupby("hasta").indices.items()}
    parca = max(1, n_boot // n_is)
    with Pool(n_is) as pool:
        R = sum(pool.map(_boot_is, [(kume, E, P, hidx, parca, 1000 + i, duzey) for i in range(n_is)]), [])
    return R


# ------------------------------------------------------------------ ana
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deney", default="G1_png_gri_224_wce_dis")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--bos-dahil", action="store_true", help="boş kesitleri ana sonuçlara kat")
    ap.add_argument("--esik-icerik", type=float, default=ESIK_ICERIK)
    a = ap.parse_args()
    n_is = int(os.environ.get("SLURM_CPUS_ON_NODE", os.cpu_count() or 1))
    od = os.path.join(A.SONUC_DIR, "analiz", "dis", a.deney); os.makedirs(od, exist_ok=True)
    rapor = []
    def yaz(*s):
        t = " ".join(str(x) for x in s); print(t, flush=True); rapor.append(t)

    K = kosulari_oku(a.deney)
    if K.empty: raise SystemExit("dış lojitli koşu yok")
    tam = K.groupby("model").size()
    yaz(f"koşu: {len(K)} | model başına: {tam.to_dict()}")
    if (tam < 15).any(): yaz("UYARI: 15 koşusu tamamlanmamış modeller var; sonuçlar geçicidir.")

    # iç doğrulama ECE (T ile) — kalibrasyon kayması için
    ic_ece = {}
    for r in K.itertuples():
        L = pd.read_csv(os.path.join(r.dir, "lojit_ic.csv"))
        ic_ece[(r.model, r.tohum, r.kat)] = ece(softmax(L[["z0", "z1", "z2"]].values / r.T, 1), L.y.values)

    kosu, topl, ikili_bs, bos_sat, sira_sat = [], [], [], [], []
    mevcut = [k for k in KUMELER if all(os.path.exists(os.path.join(d, f"lojit_{k}.csv")) for d in K.dir)]
    yaz("dış kümeler:", mevcut)
    BOS, PTOP = {}, {}
    for kume in mevcut:
        tb = taban(kume)
        E = etiketler(tb)
        ic = icerik_orani(tb)
        if ic is not None:
            E["icerik"] = ic.reindex(E.id).values
            E["bos"] = E.icerik < a.esik_icerik
            if kume == tb: bos_sat.append(dict(kume=kume, n=len(E), n_bos=int(E.bos.sum()), **{f"bos_{c}": int(((E.bos) & (E.etiket == c)).sum())
                                                                                for c in E.etiket.unique()}))
            if kume == tb: yaz(f"{kume}: {int(E.bos.sum())} boş kesit (içerik < {a.esik_icerik})")
        else:
            E["bos"] = False
        for bos_dahil in ([True] if ic is None else [a.bos_dahil, not a.bos_dahil]):
            Eu = (E if bos_dahil else E[~E.bos]).reset_index(drop=True)
            etiket_bos = "dahil" if bos_dahil else "haric"
            ana = bos_dahil == a.bos_dahil or ic is None
            P_top, P_tohum = {}, {}
            for r in K.itertuples():
                z = lojit(r.dir, kume, Eu.id.values)
                for T, on in [(1.0, "ham_"), (r.T, "")]:
                    p = softmax(z / T, 1)
                    s = dict(kume=kume, bos=etiket_bos, model=r.model, aile=r.aile, tohum=r.tohum, kat=r.kat, olcek=on or "T")
                    s.update(olcutler(tb, Eu, p)); s.update(hasta_olcut(tb, Eu, p))
                    s["ic_ece"] = ic_ece[(r.model, r.tohum, r.kat)]
                    kosu.append(s)
                    if on == "":
                        P_tohum.setdefault((r.model, r.tohum), []).append(p)
            # topluluk: tohum içinde 5 kat ortalaması, sonra tohumlar ortalaması (yalnız 5 katı tamam tohumlar)
            for (m, t), ps in P_tohum.items():
                if len(ps) == 5: P_top.setdefault(m, []).append(np.mean(ps, 0))
            P_top = {m: np.mean(v, 0) for m, v in P_top.items()}
            for m, p in P_top.items():
                s = dict(kume=kume, bos=etiket_bos, model=m, n_tohum=int(sum(1 for (mm, _), ps in P_tohum.items() if mm == m and len(ps) == 5)))
                s.update(olcutler(tb, Eu, p)); s.update(hasta_olcut(tb, Eu, p)); topl.append(s)
            if not ana or not P_top: continue
            PTOP[kume] = (Eu, P_top)
            # hasta kümeli bootstrap: topluluk GA + en iyi modelle eşli fark
            ana_olcut = "makro_f1" if tb == "leon" else "auroc"
            BS = bootstrap(tb, Eu, P_top, a.n_boot, "kesit", n_is)
            en_iyi = max(P_top, key=lambda m: olcutler(tb, Eu, P_top[m])[ana_olcut])
            for m in P_top:
                v = np.array([b[m][ana_olcut] for b in BS]); dlt = np.array([b[m][ana_olcut] - b[en_iyi][ana_olcut] for b in BS])
                ikili_bs.append(dict(kume=kume, olcut=ana_olcut, model=m, ga_alt=np.nanpercentile(v, 2.5), ga_ust=np.nanpercentile(v, 97.5),
                                     en_iyi=en_iyi, fark_en_iyi=np.nanmean(dlt), fark_ga_alt=np.nanpercentile(dlt, 2.5),
                                     fark_ga_ust=np.nanpercentile(dlt, 97.5), p_iki_yonlu=min(1, 2 * min((dlt >= 0).mean(), (dlt <= 0).mean())) if m != en_iyi else np.nan))
            # kümeye özgü ek tablolar (topluluk, ana koşul)
            if kume in ("leon", "leon_u"):
                cm = {m: confusion_matrix(Eu.y3, p.argmax(1), labels=[0, 1, 2]).ravel() for m, p in P_top.items()}
                pd.DataFrame(cm, index=[f"{g}->{t}" for g in SINIF for t in SINIF]).T.to_csv(os.path.join(od, f"karisiklik_{kume}.csv"))
            if tb == "aisd":
                sat = []
                for m, p in P_top.items():
                    for k_, G in Eu[Eu.yb >= 0].groupby("kalinlik"):
                        s = dict(model=m, kalinlik=k_, n_kesit=len(G), n_hasta=G.hasta.nunique())
                        s.update(ikili_olcut(G.yb.values, p[G.index, 1], (p[G.index].argmax(1) == 1).astype(int))); sat.append(s)
                pd.DataFrame(sat).to_csv(os.path.join(od, f"{kume}_kalinlik.csv"), index=False)
                g = Eu.etiket.values == "Gorunmez"
                pd.DataFrame([dict(model=m, n=int(g.sum()), **{f"tahmin_{c}": float((p[g].argmax(1) == j).mean()) for j, c in enumerate(SINIF)},
                                   ort_p_Iskemi=float(p[g, 1].mean())) for m, p in P_top.items()]).to_csv(os.path.join(od, f"{kume}_gorunmez.csv"), index=False)

    Kd = pd.DataFrame(kosu); Kd.to_csv(os.path.join(od, "kosu.csv"), index=False)
    Td = pd.DataFrame(topl); Td.to_csv(os.path.join(od, "topluluk.csv"), index=False)
    Bd = pd.DataFrame(ikili_bs); Bd.to_csv(os.path.join(od, "ikili_bootstrap.csv"), index=False)
    if bos_sat: pd.DataFrame(bos_sat).to_csv(os.path.join(od, "bos_kesit.csv"), index=False)

    # özet: 15 koşu ortalaması ± SS (T ile, ana boş-kesit koşulu)
    ana_bos = "dahil" if (a.bos_dahil or not bos_sat) else "haric"
    S = Kd[(Kd.olcek == "T") & (Kd.bos == ana_bos)]
    OL = {"leon": ["makro_f1", "dengeli", "auroc", "duy_Iskemi", "duy_Kanama", "ece", "ic_ece", "h_makro_f1"],
          "rsna_dis": ["auroc", "duyarlilik", "ozgulluk", "diger_sinif_alarm", "ece", "ic_ece", "h_auroc", "h_duyarlilik"],
          "aisd": ["auroc", "duyarlilik", "ozgulluk", "diger_sinif_alarm", "ece", "ic_ece", "h_duyarlilik"]}
    for kume, ol in [(k, OL[taban(k)]) for k in mevcut]:
        G = S[S.kume == kume].groupby("model")[ol].agg(["mean", "std"])
        G.columns = [f"{c}_{s}" for c, s in G.columns]
        G = G.sort_values(f"{ol[0]}_mean", ascending=False); G.to_csv(os.path.join(od, f"ozet_{kume}.csv"))
        yaz(f"\n== {kume} (15 koşu ort. ± SS, T ile, boş kesit {ana_bos})")
        yaz(G[[c for c in G.columns if c.endswith("_mean")]].round(3).to_string())
        B = Bd[Bd.kume == kume].set_index("model")
        if len(B):
            yaz(f"-- topluluk {B.olcut.iloc[0]} %95 GA (hasta kümeli bootstrap) ve en iyiyle ({B.en_iyi.iloc[0]}) fark")
            yaz(B[["ga_alt", "ga_ust", "fark_en_iyi", "fark_ga_alt", "fark_ga_ust", "p_iki_yonlu"]].round(3).to_string())

    # sıralama uyumu (Kendall τ): CV (png_gri, aynı koşular) ve ana deney (hu3)
    cv = K.groupby("model").cv_f1.mean()
    hu3 = None
    yol = os.path.join(A.SONUC_DIR, "analiz", "teknofest", "G1_hu3_224_wce", "model_ozet.csv")
    if os.path.exists(yol): hu3 = pd.read_csv(yol, index_col=0)["makro_f1_mean"]
    for kume, ol in [(k, "makro_f1" if taban(k) == "leon" else "auroc") for k in mevcut]:
        dis = S[S.kume == kume].groupby("model")[ol].mean()
        for ad, ref in [("cv_png_gri", cv), ("cv_hu3", hu3)]:
            if ref is None: continue
            ort = sorted(set(dis.index) & set(ref.index))
            if len(ort) < 4: continue
            t = stats.kendalltau(ref[ort], dis[ort])
            sira_sat.append(dict(kume=kume, olcut=ol, referans=ad, n_model=len(ort), tau=t.statistic, p=t.pvalue))
    if sira_sat:
        D = pd.DataFrame(sira_sat); D.to_csv(os.path.join(od, "siralama.csv"), index=False)
        yaz("\n== sıralama uyumu (Kendall τ, CV → dış)"); yaz(D.round(3).to_string(index=False))
    # özgün ↔ uyumlu: aynı model, aynı kesitler; eşli hasta kümeli bootstrap (topluluk) + 15 koşu ortalama farkı
    uf = []
    for o, u in UYUM_CIFTLERI:
        if o not in PTOP or u not in PTOP: continue
        Eo, Po = PTOP[o]; Eu_, Pu = PTOP[u]
        assert (Eo.id.values == Eu_.id.values).all()
        tb = taban(o); ol = "makro_f1" if tb == "leon" else "auroc"
        ortak = sorted(set(Po) & set(Pu))
        BS = bootstrap(tb, Eo, {**{f"{m}|o": Po[m] for m in ortak}, **{f"{m}|u": Pu[m] for m in ortak}}, a.n_boot, "kesit", n_is)
        for m in ortak:
            vo = olcutler(tb, Eo, Po[m]); vu = olcutler(tb, Eo, Pu[m])
            dlt = np.array([b[f"{m}|u"][ol] - b[f"{m}|o"][ol] for b in BS])
            ko = S[(S.kume == o) & (S.model == m)].set_index(["tohum", "kat"])[ol]
            ku = S[(S.kume == u) & (S.model == m)].set_index(["tohum", "kat"])[ol]
            ek = {} if tb == "leon" else {"duy_o": vo["duyarlilik"], "duy_u": vu["duyarlilik"], "ozg_o": vo["ozgulluk"], "ozg_u": vu["ozgulluk"]}
            uf.append(dict(ozgun=o, uyumlu=u, olcut=ol, model=m, topluluk_o=vo[ol], topluluk_u=vu[ol], fark=vu[ol] - vo[ol],
                           ga_alt=np.nanpercentile(dlt, 2.5), ga_ust=np.nanpercentile(dlt, 97.5),
                           p_iki_yonlu=min(1, 2 * min((dlt >= 0).mean(), (dlt <= 0).mean())),
                           kosu_fark_ort=float((ku - ko).mean()), kosu_fark_ss=float((ku - ko).std()), **ek))
    if uf:
        U = pd.DataFrame(uf); U.to_csv(os.path.join(od, "uyum_farki.csv"), index=False)
        yaz("\n== uyumlaştırma etkisi (topluluk, uyumlu − özgün; %95 GA eşli hasta kümeli bootstrap)")
        yaz(U[["ozgun", "uyumlu", "olcut", "model", "topluluk_o", "topluluk_u", "fark", "ga_alt", "ga_ust", "p_iki_yonlu"]].round(3).to_string(index=False))
    open(os.path.join(od, "rapor.txt"), "w").write("\n".join(rapor) + "\n")
    yaz(f"\nçıktılar: {od}")


if __name__ == "__main__":
    main()
