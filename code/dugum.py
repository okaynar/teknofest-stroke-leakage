"""
Düğüm işçisi: bütün bir düğümü (tüm GPU'lar ve tüm çekirdekler) tek Slurm işiyle alır ve bir görev listesini
eşzamanlı işçilerle tüketir. UHeM bir işe düğümün tamamını ayırıp ona göre hesap düştüğü için hiçbir GPU
ya da çekirdek boş beklemez.

- Görev listesi: isler/<grup>.txt, her satır egitim.py argümanları (bir model × tohum × koşul, 5 kat).
- Her GPU'da --gorev-basi-gpu kadar eğitim aynı anda çalışır (varsayılan GPU belleğine göre otomatik).
- Çekirdekler eşzamanlı görevlere bölünür (OMP_NUM_THREADS).
- Görev sahiplenme dosya kilidiyle atomiktir: aynı listeye birden çok düğüm işi gönderilebilir, iş bölüşülür.
- Süre: Slurm süre sınırına yaklaşınca yeni görev alınmaz; çalışanlar kat sınırında 75 koduyla çıkar ve
  görev bir sonraki işe kalır (bitmiş katlar tekrar eğitilmez).
- Hata: başarısız görev bir kez daha denenir, sonra .hata olarak işaretlenir.

Kullanım (Slurm işinin içinde):
  python dugum.py --liste $INME_KOK/isler/ana.txt --sure-dk 4320 [--gorev-basi-gpu 4] [--python "apptainer exec ..."]
Durum özeti:
  python dugum.py --liste $INME_KOK/isler/ana.txt --durum
"""
import argparse, hashlib, os, shlex, signal, socket, subprocess, sys, time

KOD = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KOD)
import ayarlar as A

DEVAM_KODU = 75
DUR = False


def gid(satir): return hashlib.sha1(satir.encode()).hexdigest()[:12]


def gpu_bilgisi():
    sahte = os.environ.get("DUGUM_SAHTE_GPU")          # sınama için: "0:80,1:80"
    if sahte:
        return [(int(x.split(":")[0]), float(x.split(":")[1]), "sahte") for x in sahte.split(",")]
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.total,name", "--format=csv,noheader,nounits"],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=60).stdout.strip().splitlines()
        g = [(int(x.split(",")[0]), float(x.split(",")[1]) / 1024, x.split(",")[2].strip()) for x in out if x.strip()]
    except Exception:
        g = []
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis and vis not in ("", "NoDevFiles"):        # Slurm'ün verdiği GPU'lar
        izin = [int(v) for v in vis.split(",") if v.strip().isdigit()]
        g = [x for x in g if x[0] in izin] or g
    return g


def otomatik_k(bellek_gb):
    return 4 if bellek_gb >= 70 else 3 if bellek_gb >= 40 else 2 if bellek_gb >= 24 else 1


def is_canli(jobid):
    if not jobid or jobid == "yerel": return False
    try:
        r = subprocess.run(["squeue", "-h", "-j", jobid], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=30)
        return bool(r.stdout.strip())
    except Exception:
        return True       # emin değilsek kilide dokunma


class Durum:
    def __init__(self, liste):
        self.d = liste[:-4] + ".durum"; os.makedirs(self.d, exist_ok=True)
        self.jobid = os.environ.get("SLURM_JOB_ID", "yerel")
    def yol(self, g, ek): return os.path.join(self.d, f"{g}.{ek}")
    def bitti(self, g): return os.path.exists(self.yol(g, "bitti")) or os.path.exists(self.yol(g, "hata"))
    def deneme(self, g):
        try: return int(open(self.yol(g, "deneme")).read())
        except Exception: return 0
    def sahiplen(self, g):
        k = self.yol(g, "kilit")
        try:
            fd = os.open(k, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{self.jobid} {socket.gethostname()} {time.time():.0f}".encode()); os.close(fd)
            return True
        except FileExistsError:
            try: sahip = open(k).read().split()[0]
            except Exception: return False
            if sahip != self.jobid and not is_canli(sahip):      # ölmüş işin kilidi: devral
                try: os.remove(k)
                except FileNotFoundError: pass
                return self.sahiplen(g)
            return False
    def birak(self, g):
        try: os.remove(self.yol(g, "kilit"))
        except FileNotFoundError: pass
    def isaretle(self, g, ek, metin=""):
        open(self.yol(g, ek), "w").write(metin); self.birak(g)


def durum_ozeti(liste):
    S = [s.strip() for s in open(liste) if s.strip() and not s.startswith("#")]
    D = Durum(liste); say = dict(bitti=0, hata=0, calisiyor=0, bekliyor=0)
    for s in S:
        g = gid(s)
        if os.path.exists(D.yol(g, "bitti")): say["bitti"] += 1
        elif os.path.exists(D.yol(g, "hata")): say["hata"] += 1; print("HATA:", s)
        elif os.path.exists(D.yol(g, "kilit")): say["calisiyor"] += 1
        else: say["bekliyor"] += 1
    print(f"{liste}: {len(S)} görev | {say}")


def main():
    global DUR
    ap = argparse.ArgumentParser()
    ap.add_argument("--liste", required=True)
    ap.add_argument("--sure-dk", type=float, default=float(os.environ.get("DUGUM_SURE_DK", 1440)))
    ap.add_argument("--gorev-basi-gpu", type=int, default=0, help="0: GPU belleğine göre otomatik")
    ap.add_argument("--cekirdek", type=int, default=int(os.environ.get("SLURM_CPUS_ON_NODE", os.cpu_count() or 8)))
    ap.add_argument("--pay-dk", type=float, default=20, help="süre bitimine bu kadar kala yeni görev alınmaz")
    ap.add_argument("--en-fazla-deneme", type=int, default=2)
    ap.add_argument("--python", default=os.environ.get("INME_PY", sys.executable),
                    help='örn. "apptainer exec --nv --bind $INME_KOK $SIF python"')
    ap.add_argument("--betik", default=os.path.join(KOD, "egitim.py"))
    ap.add_argument("--durum", action="store_true")
    a = ap.parse_args()
    if a.durum: return durum_ozeti(a.liste)

    basla = time.time(); bitis = basla + a.sure_dk * 60
    gpus = gpu_bilgisi()
    if not gpus: sys.exit("GPU bulunamadı (nvidia-smi). GPU kuyruğuna gönderin.")
    k = a.gorev_basi_gpu or otomatik_k(min(m for _, m, _ in gpus))
    yuvalar = [g for g, _, _ in gpus for _ in range(k)]
    thr = max(1, a.cekirdek // len(yuvalar))
    S = [s.strip() for s in open(a.liste) if s.strip() and not s.startswith("#")]
    D = Durum(a.liste)
    grup = os.path.basename(a.liste)[:-4]
    logdir = os.path.join(A.KOK, "loglar", grup); os.makedirs(logdir, exist_ok=True)
    print(f"düğüm {socket.gethostname()} | GPU: {[(g, round(m), n) for g, m, n in gpus]} | GPU başına {k} görev, "
          f"{len(yuvalar)} yuva, yuva başına {thr} çekirdek | {len(S)} görev | süre {a.sure_dk:.0f} dk", flush=True)

    def sinyal(sig, frm):
        global DUR
        DUR = True; print(f"sinyal {sig}: yeni görev alınmıyor, çalışanlara durdurma iletiliyor", flush=True)
        for p, _, _, _ in calisan.values():
            try: p.send_signal(signal.SIGTERM)
            except Exception: pass
    signal.signal(signal.SIGUSR1, sinyal); signal.signal(signal.SIGTERM, sinyal)

    calisan = {}            # yuva -> (Popen, görev id, satır, log dosyası)
    sira = iter(S)
    tukendi = False; yeniden_tara = False
    tamam = hata = yarim = 0
    while True:
        # bitenleri topla
        for y, (p, g, s, f) in list(calisan.items()):
            rc = p.poll()
            if rc is None: continue
            f.close(); del calisan[y]
            if rc == 0: D.isaretle(g, "bitti"); tamam += 1
            elif rc == DEVAM_KODU or DUR: D.birak(g); yarim += 1
            else:
                n = D.deneme(g) + 1; open(D.yol(g, "deneme"), "w").write(str(n))
                if n >= a.en_fazla_deneme: D.isaretle(g, "hata", f"çıkış {rc}"); hata += 1
                else: D.birak(g); yeniden_tara = True; tukendi = False
                print(f"  [yuva {y}] HATA ({rc}, deneme {n}): {s}", flush=True)
        kalan = bitis - time.time()
        # boş yuvaları doldur
        if not DUR and not tukendi and kalan > a.pay_dk * 60:
            for y in range(len(yuvalar)):
                if y in calisan: continue
                while True:
                    s = next(sira, None)
                    if s is None:
                        if yeniden_tara:                 # tekrar denenecek görevler için listeyi bir kez daha tara
                            sira = iter(S); yeniden_tara = False; continue
                        tukendi = True; break
                    g = gid(s)
                    if D.bitti(g) or not D.sahiplen(g): continue
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(yuvalar[y]), OMP_NUM_THREADS=str(thr),
                               MKL_NUM_THREADS=str(thr), DUGUM_BITIS=str(bitis - 300), PYTHONUNBUFFERED="1")
                    f = open(os.path.join(logdir, f"{g}.log"), "a")
                    f.write(f"\n===== {time.ctime()} | {socket.gethostname()} | GPU {yuvalar[y]} | {s}\n"); f.flush()
                    cmd = shlex.split(a.python) + [a.betik] + shlex.split(s)
                    calisan[y] = (subprocess.Popen(cmd, cwd=KOD, env=env, stdout=f, stderr=subprocess.STDOUT), g, s, f)
                    print(f"  [yuva {y} → GPU {yuvalar[y]}] başladı: {s}", flush=True)
                    break
                if tukendi: break
        if not calisan and (tukendi or DUR or kalan <= a.pay_dk * 60):
            break
        time.sleep(15)
    print(f"bitti: {tamam} tamam, {yarim} yarım (sonraki işe kaldı), {hata} hata | "
          f"{(time.time()-basla)/3600:.2f} saat", flush=True)
    durum_ozeti(a.liste)


if __name__ == "__main__":
    main()
