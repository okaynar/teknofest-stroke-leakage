"""Ortak ayarlar (deney planı revizyonu, UHeM sürümü).

Kök klasör INME_KOK ortam değişkeniyle verilir; verilmezse bu dosyanın bir üst klasörü kullanılır.
  <KOK>/kod/          bu dosyalar
  <KOK>/veri/         ham veri, önbellekler, bölümler
  <KOK>/sonuclar/     eğitim çıktıları
  <KOK>/isler/        görev listeleri ve durum dosyaları
"""
import os

KOK = os.environ.get("INME_KOK", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VERI = os.path.join(KOK, "veri")
BOLME_CSV = os.path.join(KOK, "kod", "bolme.csv")       # TEKNOFEST resmî kümeler, etiketler, G1 grupları, temiz test
RAW = os.path.join(VERI, "raw", "acik")                  # TEKNOFEST açılmış hâli
RSNA_RAW = os.environ.get("RSNA_RAW", os.path.join(VERI, "rsna"))   # stage_2_train/ + stage_2_train.csv
ONBELLEK_DIR = os.path.join(VERI, "onbellek_v3")
BOLUM_DIR = os.path.join(VERI, "bolumler_v3")
SONUC_DIR = os.path.join(KOK, "sonuclar")
ISLER_DIR = os.path.join(KOK, "isler")

# Veri kümeleri: sınıflar ve hangi bölme kademelerinin kullanılabildiği
VERI_KUMELERI = {
    "teknofest": dict(siniflar=["InmeYok", "Iskemi", "Kanama"], kademeler=["G0", "G1", "G1eski", "Gcihaz", "L"]),
    "rsna_sim":  dict(siniflar=["KanamaYok", "Kanama"], kademeler=["G0", "G1", "Ghasta"]),
}
TOHUMLAR = [42, 123, 2026]
PENCERELER = [(40, 80), (40, 40), (80, 200)]           # hu3: merkez/genişlik

# Model tarifleri: timm adı (ya da özel kurucu), aile, taban öğrenme oranı.
MODELLER = {
    # --- CNN ---
    "resnet50":      dict(timm="resnet50.a1_in1k", aile="CNN", lr=1e-4),
    "effnetv2_s":    dict(timm="tf_efficientnetv2_s.in21k_ft_in1k", aile="CNN", lr=1e-4),
    "convnextv2_t":  dict(timm="convnextv2_tiny.fcmae_ft_in22k_in1k", aile="CNN", lr=1e-4),
    # --- Hibrit ---
    "coatnet_0":     dict(timm="coatnet_0_rw_224.sw_in1k", aile="Hibrit", lr=1e-4),
    "maxvit_t":      dict(timm="maxvit_tiny_tf_224.in1k", aile="Hibrit", lr=1e-4),
    "caformer_s18":  dict(timm="caformer_s18.sail_in22k_ft_in1k", aile="Hibrit", lr=1e-4),
    "mambavision_t": dict(ozel="mambavision", hf="nvidia/MambaVision-T-1K", aile="Hibrit", lr=1e-4),
    # --- Dönüştürücü ---
    "vit_s":         dict(timm="vit_small_patch16_224.augreg_in21k_ft_in1k", aile="Donusturucu", lr=5e-5, img_size_ver=True),
    "deit3_s":       dict(timm="deit3_small_patch16_224.fb_in22k_ft_in1k", aile="Donusturucu", lr=5e-5),
    "swin_t":        dict(timm="swin_tiny_patch4_window7_224.ms_in22k_ft_in1k", aile="Donusturucu", lr=5e-5),
    "dinov2_s":      dict(timm="vit_small_patch14_reg4_dinov2.lvd142m", aile="Donusturucu", lr=5e-5, img_size_ver=True),
    # --- Yalnız A5 ---
    "dinov3_s":      dict(timm="vit_small_patch16_dinov3", aile="A5", lr=5e-5, img_size_ver=True),
    "radimagenet_r50": dict(ozel="radimagenet", agirlik=os.path.join(KOK, "agirliklar", "RadImageNet-ResNet50_notop.pth"),
                            aile="A5", lr=1e-4),
    "biomedclip_b16": dict(ozel="open_clip", hf="hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
                           aile="A5", lr=5e-5),
}
ANA_MODELLER = ["resnet50", "effnetv2_s", "convnextv2_t", "coatnet_0", "maxvit_t", "caformer_s18",
                "mambavision_t", "vit_s", "deit3_s", "swin_t", "dinov2_s"]
TEMSILCILER = ["convnextv2_t", "mambavision_t", "deit3_s"]   # A1b, A1c, A1d, A6
ABL_IKILI = ["convnextv2_t", "deit3_s"]                        # A3, A4
