# İnme 3 sınıf — UHeM (Altay) kılavuzu

UHeM bir işe kaç çekirdek kullanılırsa kullanılsın **bütün düğümü** ayırıp ona göre hesaptan düşer.
Bu yüzden kod tek tek eğitim göndermez; her Slurm işi bir düğümü alır ve onu doldurur:

- `uhem_dugum.slurm` + `dugum.py`: düğümdeki her GPU'da aynı anda birden çok eğitim
  (GPU belleği ≥70 GB → 4, ≥40 GB → 3, ≥24 GB → 2). Çekirdekler bu yuvalara bölünür.
- Veri GPU'da uint8 olarak durur; artırma GPU'da yapılır (CPU veri yükleyicisi darboğaz olmaz).
- bf16 (A100/H200), TF32, channels_last.
- Görev listesi atomik kilitlerle paylaşılır: 2–3 düğüm aynı listeyi birlikte tüketebilir.
- Süre dolmadan yeni kat alınmaz; kesilen eğitim bir sonraki işte kaldığı kattan sürer.
- Hazırlık, gruplama ve değerlendirme de tek düğümde bütün çekirdekleri kullanır (süreç havuzu, `xargs -P`).

## İlk kurulum (sırayla)

1. `bash uhem_kesif.sh` → kuyruklar, düğüm başına GPU/çekirdek/bellek, süre sınırları, Apptainer var mı.
   Çıktıya göre `uhem_ayar.sh`'yi düzeltin (özellikle `KUYRUK_GPU`, `GPU_BASINA`, `SURE_GPU`, `HESAP`, `INME_PY`).
2. Klasör: `$INME_KOK/{kod,veri}`. Bu klasördeki dosyalar `kod/` içine; TRUBA'daki `veri/raw`, `kod/bolme.csv`
   ve (varsa) `veri/rsna` aynı düzende `veri/` altına.
3. Yazılım:
   - Apptainer varsa: `apptainer build inme_uhem.sif inme_uhem.def` (giriş sunucusunda CPU sınırı varsa bir işin içinde).
   - Yoksa: Anaconda modülü + conda ortamı; `torch 2.6 (cu124)`, ardından `inme_uhem.def` içindeki pip satırları.
     `uhem_ayar.sh` içinde `INME_PY`'yi ortamın python'una çevirin.
4. `python3 gonder.py hazirlik` → önbellekler ve overlay maskeleri (CPU düğümü).
5. `python3 gonder.py gruplama --rsna` → G0/G1/Gcihaz katları, RSNA simülasyonu ve dış test alt kümesi.
   `veri/bolumler_v3/teknofest/rapor.txt` dosyasında seçilen eşiği ve Gcihaz kararını okuyun.
6. `python3 gonder.py egitim smoke --sure 01:00:00` → 8 kısa görev; bütün modellerin yüklendiğini doğrular.
7. Ana koşular (öncelik 1):
   ```
   python3 gonder.py egitim ana a1a --dugum 2
   python3 gonder.py egitim a1b a1c a1d a6
   python3 gonder.py durum ana+a1a
   ```
   Öncelik 2: `a3 a4 a5` (`--biomedclip`, `--tum-tohumlar` isteğe bağlı).
8. `python3 gonder.py degerlendir` → `sonuclar/analiz/...`

Her komutta `--kuru` yalnızca sbatch satırlarını gösterir, göndermez.

## Gruplar

| Grup | İçerik | Eğitim |
|---|---|---|
| ana | 11 model × 3 tohum, G1 | 165 |
| a1a | 11 model × 3 tohum, G0 | 165 |
| a1b | 3 temsilci × 3 tohum, L | 45 |
| a1c | 3 temsilci × 3 tohum, Gcihaz (kural sağlanırsa) | 45 |
| a1d | RSNA sim, 3 temsilci × {G0,G1,Ghasta} × 1 tohum | 45 (+90) |
| a3 | 2 model, png_gri | 30 |
| a4 | 2 model, 384 px | 30 |
| a5 | DINOv3, RadImageNet + lineer problar | 105 (+30) |
| a6 | 3 temsilci × {wce_ls, ce} | 90 |
