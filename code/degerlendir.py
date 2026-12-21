"""
Değerlendirme ve istatistik (deney planı rev. 2).

Bir deneyin (ör. G3_hu3_224_wce) tüm model × tohum × kat çıktılarını okur ve şunları yazar
(sonuclar/analiz/<deney>/):
  kosu_metrikleri.csv  : her koşu (model, tohum, kat) için dış kat metrikleri, sıcaklık öncesi/sonrası kalibrasyon
  model_ozet.csv       : model başına tohum ortalamalı 5 katın ortalaması ± SS
  ikili_testler.csv    : model çiftleri için Nadeau–Bengio düzeltmeli t-testi + Bayesçi korelasyonlu t-testi (ROPE ±0,01)
  friedman.txt         : tohum ortalamalı 5 kat üzerinde Friedman + ortalama sıralar + Nemenyi kritik farkı
  secim.csv            : A2 — epoch seçimi iyimserliği ve kazananın laneti
  test.csv             : resmî test (tüm / temiz alt küme), tohum başına 5 kat topluluğu, bootstrap %95 GA;
                         ayrıca *_resmi alt kümeleri: yarışmanın dışladığı 3 Test2 kesiti çıkarılmış (Koç ve ark. 2022:
                         2. aşama 97 kesitle yapıldı, 3 kesit standart dışı matris boyutu nedeniyle dışlandı; bunlar
                         veri setinde PNG'si olmayan 10965, 13347, 16961'dir)

A1 için iki deneyi karşılaştırma (aynı modeller):
  python degerlendir.py --deney G3_hu3_224_wce --karsilastir G0_hu3_224_wce

L protokolünde dış kat overlay kopyalarını da içerir. --alt-kume ile yalnızca bir alt küme değerlendirilir
(çıktı klasörü <deney>__<alt-kume>); İnme yok kesitlerinin kopyası yoktur, hepsi her alt kümede kalır:
  tum                          : dış kattaki bütün satırlar (L'de kopyalar dahil)
  ozgun                        : yalnızca özgün kesitler
  ozgun_kopya_egitimde         : özgün kesitler; İskemi/Kanama için yalnızca overlay kopyası o katın eğitiminde olanlar
  ozgun_kopya_egitimde_degil   : özgün kesitler; İskemi/Kanama için kopyası eğitimde olmayanlar (dış katta ya da iç doğrulamada)
"""
ALT_KUMELER = ["tum", "ozgun", "ozgun_kopya_egitimde", "ozgun_kopya_egitimde_degil"]
import argparse, glob, json, os, itertools
import numpy as np, pandas as pd
from scipy import stats
from scipy.special import softmax, log_softmax
from sklearn.metrics import (f1_score, balanced_accuracy_score, roc_auc_score, matthews_corrcoef,
                             cohen_kappa_score, confusion_matrix)
import ayarlar as A

ROPE = 0.01
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164,
       11: 3.219, 12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391}


def ece(p, y, n_bin=15):
    c = p.max(1); d = (p.argmax(1) == y).astype(float)
    kenar = np.linspace(0, 1, n_bin + 1); e = 0.0
    for lo, hi in zip(kenar[:-1], kenar[1:]):
        m = (c > lo) & (c <= hi)
        if m.any(): e += m.mean() * abs(d[m].mean() - c[m].mean())
    return e


def sinif_ece(p, y, n_bin=15):
    return np.mean([ece(np.stack([1 - p[:, j], p[:, j]], 1), (y == j).astype(int), n_bin) for j in range(p.shape[1])])


SINIFLAR = A.VERI_KUMELERI["teknofest"]["siniflar"]


def metrikler(z, y, T=1.0, on=""):
    K = z.shape[1]; p = softmax(z / T, 1); yh = p.argmax(1)
    cm = confusion_matrix(y, yh, labels=list(range(K)))
    r = {f"{on}makro_f1": f1_score(y, yh, average="macro"),
         f"{on}dengeli_dogruluk": balanced_accuracy_score(y, yh),
         f"{on}mcc": matthews_corrcoef(y, yh), f"{on}kappa": cohen_kappa_score(y, yh),
         f"{on}ece15": ece(p, y), f"{on}ece10": ece(p, y, 10), f"{on}ece20": ece(p, y, 20),
         f"{on}sinif_ece": sinif_ece(p, y),
         f"{on}brier": np.mean(np.sum((p - np.eye(K)[y]) ** 2, 1)),
         f"{on}nll": -np.mean(log_softmax(z / T, 1)[np.arange(len(y)), y])}
    try: r[f"{on}auroc"] = (roc_auc_score(y, p[:, 1]) if K == 2 else roc_auc_score(y, p, multi_class="ovr", average="macro"))
    except ValueError: r[f"{on}auroc"] = np.nan
    for j, c in enumerate(SINIFLAR[:K]):
        tp = cm[j, j]; fn = cm[j].sum() - tp; fp = cm[:, j].sum() - tp; tn = cm.sum() - tp - fn - fp
        r[f"{on}duy_{c}"] = tp / max(tp + fn, 1); r[f"{on}ozg_{c}"] = tn / max(tn + fp, 1)
        r[f"{on}f1_{c}"] = 2 * tp / max(2 * tp + fp + fn, 1)
    return r


def alt_kume_sec(L, d, alt):
    """L protokolü: dış kat satırlarını overlay kopyası durumuna göre süz."""
    if alt == "tum" or "kopya" not in L: return L
    oz = L[~L.kopya]
    if alt == "ozgun": return oz
    Ic = pd.read_csv(os.path.join(d, "lojit_ic.csv"), dtype={"id": str})
    disarda = set(L.id[L.kopya]) | (set(Ic.id[Ic.kopya]) if "kopya" in Ic else set())
    yok = oz.y.values == 0                    # İnme yok: kopyası yok, her alt kümede kalır
    egitimde = ~oz.id.isin(disarda).values    # kopyası dış katta da iç doğrulamada da değilse eğitimdedir
    if alt == "ozgun_kopya_egitimde": return oz[yok | egitimde]
    if alt == "ozgun_kopya_egitimde_degil": return oz[yok | ~egitimde]
    raise ValueError(alt)


def oku_deney(deney, veri="teknofest", alt="tum"):
    satir, loj = [], {}
    for oz in glob.glob(os.path.join(A.SONUC_DIR, veri, deney, "*", "t*", "k*", "ozet.json")):
        o = json.load(open(oz)); d = os.path.dirname(oz)
        L = pd.read_csv(os.path.join(d, "lojit_dis.csv"), dtype={"id": str})
        if "kopya" in L and o["kademe"] != "L": L = L[~L.kopya]
        L = alt_kume_sec(L, d, alt) if o["kademe"] == "L" else L
        z, y = L[[c for c in L.columns if c.startswith("z")]].values, L.y.values.astype(int)
        r = dict(model=o["model"], aile=o["aile"], tohum=o["tohum"], kat=o["kat"], n_egitim=o["n_egitim"],
                 n_dis=len(y), en_iyi_epoch=o["en_iyi_epoch"], sicaklik=o["sicaklik"], ic_f1=o["ic_f1"],
                 dis_f1_kehanet=o["dis_f1_kehanet"], sure_dk=o["sure_dk"])
        r.update(metrikler(z, y)); r.update(metrikler(z, y, o["sicaklik"], on="T_"))
        satir.append(r)
        loj[(o["model"], o["tohum"], o["kat"])] = (d, o["sicaklik"])
    return pd.DataFrame(satir), loj


def nadeau_bengio(d, n_te, n_tr):
    """d: (r*k,) eşli farklar. Düzeltilmiş t-testi (Nadeau ve Bengio 2003; Bouckaert ve Frank 2004)."""
    J = len(d); m = d.mean(); v = d.var(ddof=1)
    se = np.sqrt((1 / J + n_te / n_tr) * v) if v > 0 else np.nan
    t = m / se if se and se > 0 else np.nan
    p = 2 * stats.t.sf(abs(t), J - 1) if np.isfinite(t) else np.nan
    yar = stats.t.ppf(0.975, J - 1) * se if np.isfinite(se) else np.nan
    return m, m - yar, m + yar, p


def bayes_kor_t(d, n_te, n_tr, rope=ROPE):
    """Bayesçi korelasyonlu t-testi (Benavoli ve ark. 2017): P(sol), P(ROPE), P(sağ)."""
    J = len(d); m = d.mean(); v = d.var(ddof=1); rho = n_te / (n_te + n_tr)
    if v == 0: return float(m < -rope), float(abs(m) <= rope), float(m > rope)
    sc = np.sqrt((1 / J + rho / (1 - rho)) * v)
    sol = stats.t.cdf(-rope, J - 1, m, sc); sag = 1 - stats.t.cdf(rope, J - 1, m, sc)
    return sol, 1 - sol - sag, sag


def ikili(R, olcut="makro_f1"):
    out = []; n_te = R.n_dis.mean(); n_tr = R.n_egitim.mean()
    P = R.pivot_table(index=["tohum", "kat"], columns="model", values=olcut)
    for a, b in itertools.combinations(P.columns, 2):
        d = (P[a] - P[b]).dropna().values
        if len(d) < 3: continue
        m, lo, hi, p = nadeau_bengio(d, n_te, n_tr); sol, rp, sag = bayes_kor_t(d, n_te, n_tr)
        out.append(dict(model_a=a, model_b=b, fark=m, ga_alt=lo, ga_ust=hi, p_nb=p, n_esli=len(d),
                        P_b_iyi=sol, P_rope=rp, P_a_iyi=sag))
    D = pd.DataFrame(out)
    if len(D):   # Holm düzeltmesi
        s = np.argsort(D.p_nb.values); k = len(D); adj = np.empty(k); en = 0
        for r, i in enumerate(s):
            en = max(en, min(1, (k - r) * D.p_nb.values[i])); adj[i] = en
        D["p_holm"] = adj
    return D


def friedman(R, olcut="makro_f1"):
    B = R.groupby(["kat", "model"])[olcut].mean().unstack()     # tohum ortalamalı 5 kat bloğu
    B = B.dropna(axis=1)
    if B.shape[1] < 3: return "Friedman için en az 3 model gerekir."
    st, p = stats.friedmanchisquare(*[B[c].values for c in B.columns])
    rank = B.rank(axis=1, ascending=False).mean().sort_values()
    k, N = B.shape[1], B.shape[0]
    cd = Q05.get(k, np.nan) * np.sqrt(k * (k + 1) / (6 * N))
    return (f"Friedman ({N} blok = tohum ortalamalı kat, {k} model): chi2={st:.3f}, p={p:.4g}\n"
            f"Nemenyi kritik fark (alfa 0,05): {cd:.3f}\nOrtalama sıralar:\n{rank.to_string()}\n"
            f"Not: 5 blokla testin gücü düşüktür.")


def secim(R):
    """A2: epoch seçimi iyimserliği ve kazananın laneti."""
    S = R.assign(epoch_iyimserlik=R.dis_f1_kehanet - R.makro_f1)
    m = S.groupby("model").epoch_iyimserlik.agg(["mean", "std"]).reset_index()
    # kazananın laneti: her tohumda modeli (a) dış kat ortalamasına göre (b) her katta iç F1'e göre seç
    sat = []
    for t, G in R.groupby("tohum"):
        ort = G.groupby("model").makro_f1.mean()
        yanli = ort.max()
        durust = np.mean([K.loc[K.ic_f1.idxmax(), "makro_f1"] for _, K in G.groupby("kat")])
        sat.append(dict(tohum=t, secilen_model=ort.idxmax(), yanli_skor=yanli, durust_skor=durust,
                        kazananin_laneti=yanli - durust))
    return m, pd.DataFrame(sat)


TEST2_DISLANAN = {"10965", "13347", "16961"}   # PNG'si yok; Koç ve ark. 2022'de 2. aşamadan dışlanan 3 kesit


def test_toplulugu(loj, n_boot=2000):
    out = []; rng = np.random.default_rng(0)
    modeller = sorted({m for m, _, _ in loj})
    for m in modeller:
        for t in sorted({t for mm, t, _ in loj if mm == m}):
            ps, base = [], None
            for (mm, tt, k), (d, T) in loj.items():
                if mm != m or tt != t: continue
                f = os.path.join(d, "lojit_test.csv")
                if not os.path.exists(f): continue
                L = pd.read_csv(f, dtype={"id": str}).sort_values("id")
                ps.append(softmax(L[[c for c in L.columns if c.startswith("z")]].values / T, 1)); base = L
            if len(ps) < 5: continue
            p = np.mean(ps, 0); y = base.y.values.astype(int)
            resmi = ~base.id.astype(str).isin(TEST2_DISLANAN).values
            for alt, mask in [("tum", np.ones(len(y), bool)), ("temiz", base.temiz.values.astype(bool)),
                              ("tum_resmi", resmi), ("temiz_resmi", resmi & base.temiz.values.astype(bool))]:
                yy, pp = y[mask], p[mask]
                f = f1_score(yy, pp.argmax(1), average="macro")
                bs = [f1_score(yy[i], pp[i].argmax(1), average="macro")
                      for i in (rng.integers(0, len(yy), len(yy)) for _ in range(n_boot))]
                out.append(dict(model=m, tohum=t, alt_kume=alt, n=len(yy), sinif_sayisi=np.bincount(yy, minlength=pp.shape[1]).tolist(),
                                makro_f1=f, ga_alt=np.percentile(bs, 2.5), ga_ust=np.percentile(bs, 97.5),
                                ece15=ece(pp, yy)))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", default="teknofest", choices=list(A.VERI_KUMELERI))
    ap.add_argument("--deney", required=True)
    ap.add_argument("--karsilastir", default=None, help="A1: ikinci deney (ör. G0_hu3_224_wce)")
    ap.add_argument("--alt-kume", default="tum", choices=ALT_KUMELER, help="yalnızca L protokolünde etkili")
    ap.add_argument("--modeller", nargs="+", default=None,
                    help="yalnız bu modeller (ör. A5 modelleri G1_hu3_224_wce klasörünü ana modellerle paylaşır)")
    ap.add_argument("--etiket", default="", help="çıktı klasörü son eki (ör. a5) — ana analizin üzerine yazılmasın diye")
    a = ap.parse_args()
    global SINIFLAR
    SINIFLAR = A.VERI_KUMELERI[a.veri]["siniflar"]
    od = os.path.join(A.SONUC_DIR, "analiz", a.veri, a.deney + ("" if a.alt_kume == "tum" else "__" + a.alt_kume)
                      + ("__" + a.etiket if a.etiket else ""))
    os.makedirs(od, exist_ok=True)
    if a.modeller is None and a.veri == "teknofest" and a.deney == "G1_hu3_224_wce":
        a.modeller = list(A.ANA_MODELLER)    # A5 ince ayar modelleri (dinov3_s, radimagenet_r50) aynı klasörde
        print("ana analiz: yalnız ANA_MODELLER (A5 modelleri hariç)", flush=True)
    R, loj = oku_deney(a.deney, a.veri, a.alt_kume)
    if a.modeller:
        R = R[R.model.isin(a.modeller)].reset_index(drop=True)
        loj = {k: v for k, v in loj.items() if k[0] in a.modeller}
    if R.empty: raise SystemExit("koşu bulunamadı")
    R.to_csv(os.path.join(od, "kosu_metrikleri.csv"), index=False)
    ana = ["makro_f1", "dengeli_dogruluk", "auroc", "mcc"] + [f"f1_{c}" for c in SINIFLAR] + \
          ["ece15", "T_ece15", "nll", "T_nll", "brier"]
    katort = R.groupby(["model", "aile", "kat"])[ana].mean().reset_index()
    oz = katort.groupby(["model", "aile"])[ana].agg(["mean", "std"])
    oz.columns = [f"{c}_{s}" for c, s in oz.columns]
    oz = oz.join(R.groupby("model").size().rename("n_kosu"), on="model").sort_values("makro_f1_mean", ascending=False)
    oz.to_csv(os.path.join(od, "model_ozet.csv"))
    print(oz[["makro_f1_mean", "makro_f1_std", "ece15_mean", "T_ece15_mean", "n_kosu"]].round(4).to_string())
    ikili(R).to_csv(os.path.join(od, "ikili_testler.csv"), index=False)
    fr = friedman(R); open(os.path.join(od, "friedman.txt"), "w").write(fr); print(fr)
    m, w = secim(R); m.to_csv(os.path.join(od, "secim_epoch.csv"), index=False); w.to_csv(os.path.join(od, "secim_kazanan.csv"), index=False)
    print("A2 epoch seçimi iyimserliği:\n", m.round(4).to_string(), "\nKazananın laneti:\n", w.round(4).to_string())
    test_toplulugu(loj).to_csv(os.path.join(od, "test.csv"), index=False)

    if a.karsilastir:   # A1: aynı modeller iki protokolde
        R2, _ = oku_deney(a.karsilastir, a.veri, a.alt_kume)
        if a.modeller: R2 = R2[R2.model.isin(a.modeller)].reset_index(drop=True)
        n_te = R.n_dis.mean(); n_tr = R.n_egitim.mean(); sat = []
        for mdl in sorted(set(R.model) & set(R2.model)):
            x = R2[R2.model == mdl].set_index(["tohum", "kat"]).makro_f1
            y = R[R.model == mdl].set_index(["tohum", "kat"]).makro_f1
            d = (x - y).dropna().values      # eşleme tohum ve kat numarasına göre (farklı test kümeleri)
            mm, lo, hi, p = nadeau_bengio(d, n_te, n_tr)
            sat.append(dict(model=mdl, f1_karsilastirilan=x.mean(), f1_deney=y.mean(), fark=mm, ga_alt=lo, ga_ust=hi,
                            p_nb=p, n_esli=len(d)))
        D = pd.DataFrame(sat); D.to_csv(os.path.join(od, f"A1_{a.karsilastir}_vs_{a.deney}.csv"), index=False)
        tau = stats.kendalltau(D.f1_karsilastirilan, D.f1_deney)
        print(D.round(4).to_string(), f"\nKendall tau (sıralama uyumu) = {tau.statistic:.3f}, p={tau.pvalue:.3g}")


if __name__ == "__main__":
    main()
