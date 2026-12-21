"""
UHeM'e iş gönderme (deney planı revizyonu). Ana makinedeki python3 ile çalışır (yalnız standart kütüphane).

Ayarlar: kod/uhem_ayar.sh (kuyruk adları, hesap, düğüm başına GPU, süre, konteyner). Önce uhem_kesif.sh çıktısına
göre doldurun.

Alt komutlar:
  python3 gonder.py hazirlik                 # CPU düğümü: önbellekler + overlay maskeleri (hazirla.py)
  python3 gonder.py gruplama [--rsna]        # GPU düğümü: G0/G1/Gcihaz katları (+ RSNA simülasyonu ve dış test alt kümesi)
  python3 gonder.py egitim ana a1a --dugum 2 # görev listesini yazar ve 2 tam düğüm işi gönderir (işler listeyi paylaşır)
  python3 gonder.py durum ana+a1a            # görev listesinin durumu
  python3 gonder.py degerlendir              # CPU düğümü: tüm deneyler için degerlendir.py (paralel)

Eğitim grupları (revize plan):
  ana  : 11 model × 3 tohum, teknofest G1                          (33 görev = 165 eğitim)
  a1a  : 11 model × 3 tohum, G0                                    (33 = 165)
  a1b  : 3 temsilci × 3 tohum, L (overlay + rastgele)              (9 = 45)
  a1c  : 3 temsilci × 3 tohum, Gcihaz (yalnız uygunsa)             (9 = 45)
  g1eski: 3 temsilci × 3 tohum, önceki çalışmanın G1 grupları (duyarlılık analizi) (9 = 45)
  a1d  : rsna_sim, 3 temsilci × {G0, G1, Ghasta} × tohum 42        (9 = 45; --tum-tohumlar ile 27 = 135)
  a3   : 2 model × 3 tohum, png_gri                                (6 = 30)
  a4   : 2 model × 3 tohum, 384 px                                 (6 = 30)
  a5   : ön eğitim ince ayar + lineer prob                         (21; --biomedclip ile +6)
  a6   : 3 temsilci × {wce_ls, ce} × 3 tohum                       (18 = 90)
  dis  : 11 model × 3 tohum, png_gri, G1 + dış kümelerde lojit (leon, rsna_dis, aisd)  (33 = 165)
  dis2 : dis + uyumlaştırılmış dış kümeler (leon_u, aisd_u, aisd_uy) + ağırlık kaydı (XAI için)  (33 = 165)
  smoke: hızlı deneme (2 epoch, 64 örnek)
Bir görev = bir model × tohum × koşul (5 dış kat). Görevler pahalıdan ucuza sıralanır (düğüm daha iyi dolar).
"""
import argparse, os, shlex, subprocess, sys

KOD = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KOD)
import ayarlar as A

# Göreli maliyet (önceki koşuların sürelerinden); sıralama için
MALIYET = dict(effnetv2_s=1.6, maxvit_t=1.5, mambavision_t=1.3, convnextv2_t=1.1, caformer_s18=1.0, swin_t=1.0,
               coatnet_0=0.9, resnet50=0.9, dinov2_s=0.9, dinov3_s=0.8, vit_s=0.7, deit3_s=0.7,
               radimagenet_r50=0.9, biomedclip_b16=1.6)


def gorevler(grup, a):
    T, L = A.TOHUMLAR, []
    if grup == "ana":   L = [f"--model {m} --kademe G1 --tohum {t}" for m in A.ANA_MODELLER for t in T]
    elif grup == "a1a": L = [f"--model {m} --kademe G0 --tohum {t}" for m in A.ANA_MODELLER for t in T]
    elif grup == "a1b": L = [f"--model {m} --kademe L --tohum {t}" for m in A.TEMSILCILER for t in T]
    elif grup == "a1c":
        if not os.path.exists(os.path.join(A.BOLUM_DIR, "teknofest", "katlar_Gcihaz.csv")):
            print("a1c atlandı: katlar_Gcihaz.csv yok (gruplama raporunda Gcihaz uygun değil)"); return []
        L = [f"--model {m} --kademe Gcihaz --tohum {t}" for m in A.TEMSILCILER for t in T]
    elif grup == "g1eski": L = [f"--model {m} --kademe G1eski --tohum {t}" for m in A.TEMSILCILER for t in T]
    elif grup == "a1d":
        TT = T if a.tum_tohumlar else [42]
        L = [f"--veri rsna_sim --model {m} --kademe {k} --tohum {t}" for m in A.TEMSILCILER
             for k in ["G0", "G1", "Ghasta"] for t in TT]
    elif grup == "a3":  L = [f"--model {m} --kademe G1 --girdi png_gri --tohum {t}" for m in A.ABL_IKILI for t in T]
    elif grup == "a4":  L = [f"--model {m} --kademe G1 --boyut 384 --tohum {t}" for m in A.ABL_IKILI for t in T]
    elif grup == "a5":
        L = [f"--model {m} --kademe G1 --tohum {t}" for m in ["dinov3_s", "radimagenet_r50"] for t in T]
        L += [f"--model {m} --kademe G1 --tohum {t} --lineer-prob"
              for m in ["vit_s", "dinov3_s", "dinov2_s", "resnet50", "radimagenet_r50"] for t in T]
        if a.biomedclip:
            L += [f"--model biomedclip_b16 --kademe G1 --tohum {t}{lp}" for t in T for lp in ["", " --lineer-prob"]]
    elif grup == "a6":  L = [f"--model {m} --kademe G1 --kayip {k} --tohum {t}" for m in A.TEMSILCILER
                             for k in ["wce_ls", "ce"] for t in T]
    elif grup == "dis": L = [f"--model {m} --kademe G1 --girdi png_gri --dis-kumeler leon,rsna_dis,aisd --tohum {t}"
                             for m in A.ANA_MODELLER for t in T]
    elif grup == "dis2": L = [f"--model {m} --kademe G1 --girdi png_gri --dis-kumeler leon,rsna_dis,aisd,leon_u,aisd_u,aisd_uy "
                              f"--kaydet-agirlik --deney-eki 2 --tohum {t}" for m in A.ANA_MODELLER for t in T]
    elif grup == "smoke":
        L = [f"--model {m} --kademe {k} --tohum 42 --smoke 64 --katlar 0{v}" for m, k, v in
             [("resnet50", "G1", ""), ("deit3_s", "G0", ""), ("dinov2_s", "G1", ""), ("convnextv2_t", "L", ""),
              ("mambavision_t", "G1", ""), ("maxvit_t", "G1", ""), ("effnetv2_s", "G1", ""),
              ("deit3_s", "Ghasta", " --veri rsna_sim")]]
    else:
        sys.exit(f"bilinmeyen grup: {grup}")
    maliyet = lambda s: MALIYET.get(s.split("--model ")[1].split()[0], 1) * (3 if "--boyut 384" in s else 1) \
        * (0.3 if "--lineer-prob" in s else 1) * (1.33 if "--kademe L" in s else 1)
    return sorted(L, key=maliyet, reverse=True)


def ayar():
    """uhem_ayar.sh içindeki DEGISKEN=deger satırlarını oku."""
    d = {}
    for s in open(os.path.join(KOD, "uhem_ayar.sh")):
        s = s.strip()
        if s and not s.startswith("#") and "=" in s:
            k, v = s.replace("export ", "").split("=", 1)
            v = shlex.split(v, comments=True); d[k.strip()] = os.path.expandvars(v[0]) if v else ""
    return d


def sbatch(arglar, gonder=True):
    komut = ["sbatch", f"--export=ALL,INME_KOD={KOD}"] + arglar
    print(" ".join(komut))
    if gonder:
        r = subprocess.run(komut, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True); print(r.stdout.strip(), r.stderr.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("komut", choices=["hazirlik", "gruplama", "egitim", "durum", "degerlendir"])
    ap.add_argument("gruplar", nargs="*")
    ap.add_argument("--dugum", type=int, default=1, help="aynı listeyi paylaşan tam düğüm işi sayısı")
    ap.add_argument("--sure", default=None, help="Slurm süre sınırı (örn. 3-00:00:00); varsayılan uhem_ayar.sh")
    ap.add_argument("--gorev-basi-gpu", type=int, default=0)
    ap.add_argument("--tum-tohumlar", action="store_true")
    ap.add_argument("--biomedclip", action="store_true")
    ap.add_argument("--rsna", action="store_true")
    ap.add_argument("--kuru", action="store_true", help="yalnız komutları göster, gönderme")
    a = ap.parse_args()
    C = ayar(); os.makedirs(A.ISLER_DIR, exist_ok=True); os.makedirs(os.path.join(A.KOK, "loglar"), exist_ok=True)
    ortak = ["-A", C["HESAP"]] if C.get("HESAP") else []
    log = os.path.join(A.KOK, "loglar", "%x_%j.out")

    if a.komut in ("hazirlik", "degerlendir") and not C.get("KUYRUK_CPU"):
        sys.exit("uhem_ayar.sh içinde KUYRUK_CPU tanımlı değil. CPU işini GPU düğümüne göndermek GPU'ları boşa ayırır.")
    if a.komut == "hazirlik":
        sbatch(ortak + ["-p", C["KUYRUK_CPU"], "-n", C.get("CEKIRDEK_CPU", "128"), "--time", C.get("SURE_CPU", "04:00:00"), "-J", "inme_hazirlik",
                        "-o", log, os.path.join(KOD, "uhem_is.slurm"), "python -u hazirla.py --girdi hu3 png_gri --boyut 224"],
               not a.kuru)
    elif a.komut == "gruplama":
        is_ = "python -u gruplama.py" + (" && python -u rsna_simulasyon.py" if a.rsna else "")
        sbatch(ortak + ["-p", C["KUYRUK_GPU"], "-n", C.get("CEKIRDEK_GPU", "64"), f"--gres=gpu:{C.get('GPU_BASINA', 1)}", "--time", "06:00:00",
                        "-J", "inme_gruplama", "-o", log, os.path.join(KOD, "uhem_is.slurm"), is_], not a.kuru)
    elif a.komut == "degerlendir":
        sbatch(ortak + ["-p", C["KUYRUK_CPU"], "-n", C.get("CEKIRDEK_CPU", "128"), "--time", "08:00:00", "-J", "inme_degerlendir", "-o", log,
                        os.path.join(KOD, "uhem_is.slurm"), "bash degerlendir_hepsi.sh"], not a.kuru)
    elif a.komut == "durum":
        for g in a.gruplar:
            subprocess.run([sys.executable, os.path.join(KOD, "dugum.py"), "--liste",
                            os.path.join(A.ISLER_DIR, g + ".txt"), "--durum"])
    elif a.komut == "egitim":
        L = [s for g in a.gruplar for s in gorevler(g, a)]
        if not L: sys.exit("görev yok")
        ad = "+".join(a.gruplar); yol = os.path.join(A.ISLER_DIR, ad + ".txt")
        if os.path.exists(yol) and open(yol).read().split("\n")[:-1] != L:
            print(f"UYARI: {yol} farklı içerikle zaten var; üzerine yazılıyor (durum dosyaları görev metnine bağlıdır).")
        open(yol, "w").write("\n".join(L) + "\n")
        sure = a.sure or (C.get("SURE_GPU_SMOKE", "01:00:00") if a.gruplar == ["smoke"] else C["SURE_GPU"])
        gpu = int(C.get("GPU_BASINA", 4)); k = a.gorev_basi_gpu or int(C.get("GOREV_BASI_GPU", 0) or 0)
        print(f"{len(L)} görev (= {5*len(L)} eğitim) -> {yol}; {a.dugum} düğüm × {gpu} GPU")
        for _ in range(a.dugum):
            sbatch(ortak + ["-p", C["KUYRUK_GPU"], "-n", C.get("CEKIRDEK_GPU", "64"), f"--gres=gpu:{gpu}", "--time", sure, "-J", f"inme_{ad}",
                            "-o", log, os.path.join(KOD, "uhem_dugum.slurm"), yol, str(k)], not a.kuru)


if __name__ == "__main__":
    main()
