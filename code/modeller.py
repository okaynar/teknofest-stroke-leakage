"""Model kurucuları: timm modelleri, MambaVision (ayrı paket) ve yerel ağırlıklı modeller."""
import os
import torch, torch.nn as nn, timm
import ayarlar as A


def _bas_degistir(m, n_sinif):
    """MambaVision gibi timm dışı modellerde sınıflandırma başını değiştir."""
    for ad in ["head", "fc", "classifier"]:
        h = getattr(m, ad, None)
        if isinstance(h, nn.Linear):
            setattr(m, ad, nn.Linear(h.in_features, n_sinif)); return m
        if isinstance(h, nn.Module) and hasattr(h, "fc") and isinstance(h.fc, nn.Linear):
            h.fc = nn.Linear(h.fc.in_features, n_sinif); return m
    raise RuntimeError("sınıflandırma başı bulunamadı")


def kur(ad, n_sinif=3, boyut=224):
    cfg = A.MODELLER[ad]
    if cfg.get("ozel") == "mambavision":
        # pip: mambavision (mamba_ssm, causal-conv1d ister). Ağırlık HF'den ya da önbellekten.
        from transformers import AutoModelForImageClassification
        m = AutoModelForImageClassification.from_pretrained(cfg["hf"], trust_remote_code=True)
        m = m.model if hasattr(m, "model") else m
        m = _bas_degistir(m, n_sinif)
        m.pretrained_cfg = dict(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        return m
    if cfg.get("ozel") == "open_clip":
        # BiomedCLIP: open_clip görüntü kodlayıcısı + doğrusal baş
        import open_clip
        clip, _, _ = open_clip.create_model_and_transforms(cfg["hf"])
        class Sar(nn.Module):
            def __init__(s):
                super().__init__(); s.govde = clip.visual
                s.head = nn.Linear(clip.visual.output_dim, n_sinif)
            def forward(s, x): return s.head(s.govde(x))
            def get_classifier(s): return s.head
        m = Sar(); m.pretrained_cfg = dict(mean=(0.4815, 0.4578, 0.4082), std=(0.2686, 0.2613, 0.2758))
        return m
    if cfg.get("ozel") == "radimagenet":
        # Keras mimarili ResNet50; timm resnet50'ye yüklenemez (bkz. radimagenet_resnet.py)
        from radimagenet_resnet import RadImageNetSiniflandirici
        agirlik = None if os.environ.get("INME_ONEGITIMSIZ") else cfg["agirlik"]
        if agirlik and not os.path.exists(agirlik):
            raise FileNotFoundError(f"RadImageNet ağırlığı yok: {agirlik}")
        return RadImageNetSiniflandirici(agirlik, n_sinif)
    kw = dict(num_classes=n_sinif)
    if cfg.get("img_size_ver") or boyut != 224:
        kw["img_size"] = boyut
    if cfg.get("yerel_agirlik"):
        m = timm.create_model(cfg["timm"], pretrained=False, **kw)
        sd = torch.load(cfg["yerel_agirlik"], map_location="cpu")
        sd = {k: v for k, v in sd.items() if not k.startswith(("fc.", "head", "classifier"))}
        eksik = m.load_state_dict(sd, strict=False)
        print("yerel ağırlık yüklendi; eksik anahtarlar:", eksik.missing_keys[:6], flush=True)
        return m
    try:
        return timm.create_model(cfg["timm"], pretrained=not os.environ.get("INME_ONEGITIMSIZ"), **kw)
    except TypeError:          # img_size kabul etmeyen modeller
        kw.pop("img_size", None)
        return timm.create_model(cfg["timm"], pretrained=not os.environ.get("INME_ONEGITIMSIZ"), **kw)


def normalizasyon(m):
    c = getattr(m, "pretrained_cfg", None) or {}
    if not hasattr(m, "default_cfg") and "mean" in c:     # timm dışı modeller
        return c["mean"], c["std"]
    try:
        d = timm.data.resolve_data_config({}, model=m)
        return d["mean"], d["std"]
    except Exception:
        return c.get("mean", (0.485, 0.456, 0.406)), c.get("std", (0.229, 0.224, 0.225))


def siniflandirici_parametreleri(m):
    """Lineer prob için yalnız sınıflandırma başının parametreleri."""
    try:
        h = m.get_classifier()
    except Exception:
        h = getattr(m, "head", None) or getattr(m, "fc", None) or getattr(m, "classifier", None)
    return list(h.parameters())
