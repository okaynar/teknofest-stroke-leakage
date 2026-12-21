"""
RadImageNet ResNet50 (Mei ve ark., Radiology: AI 2022) — Keras ağırlıklarının PyTorch karşılığı.

Mimari, Walter H. L. Pinaya'nın github.com/Warvito/radimagenet-models deposundaki radimagenet_models/models/resnet.py
dosyasından alınmıştır (Apache-2.0). Keras ResNet50 timm/torchvision ResNet50'den farklıdır: konvolüsyonlarda bias vardır
ve adım (stride) darboğazın 3x3 değil ilk 1x1 konvolüsyonundadır. Bu yüzden ağırlıklar timm resnet50'ye yüklenemez.

Ağırlık dosyası: RadImageNet-ResNet50_notop.pth (aynı depodaki indirme bağlantısı), yerel olarak
$INME_KOK/agirliklar/RadImageNet-ResNet50_notop.pth; strict=True ile yüklenir.

Girdi önişlemesi: aynı yazarın MONAI GenerativeModels FID örneklerindeki gibi [0,1] ölçeğinde RGB→BGR ve
ImageNet ortalamasının çıkarılması (std bölme yok). pretrained_cfg bunu std=1 ile ifade eder; kanal sırası forward'da çevrilir.
"""
import torch, torch.nn as nn


def _c1(i, o, s=1): return nn.Conv2d(i, o, kernel_size=1, stride=s, bias=True)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = _c1(inplanes, planes, stride); self.bn1 = nn.BatchNorm2d(planes, eps=1.001e-5, momentum=0.99)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=True); self.bn2 = nn.BatchNorm2d(planes, eps=1.001e-5, momentum=0.99)
        self.conv3 = _c1(planes, planes * 4); self.bn3 = nn.BatchNorm2d(planes * 4, eps=1.001e-5, momentum=0.99)
        self.relu = nn.ReLU(inplace=True); self.downsample = downsample

    def forward(self, x):
        idt = x if self.downsample is None else self.downsample(x)
        o = self.relu(self.bn1(self.conv1(x)))
        o = self.relu(self.bn2(self.conv2(o)))
        return self.relu(self.bn3(self.conv3(o)) + idt)


class ResNet50(nn.Module):
    def __init__(self):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=True); self.bn1 = nn.BatchNorm2d(64, eps=1.001e-5, momentum=0.01)
        self.relu = nn.ReLU(inplace=True); self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = self._kat(64, 3); self.layer2 = self._kat(128, 4, 2)
        self.layer3 = self._kat(256, 6, 2); self.layer4 = self._kat(512, 3, 2)

    def _kat(self, planes, n, stride=1):
        ds = None
        if stride != 1 or self.inplanes != planes * 4:
            ds = nn.Sequential(_c1(self.inplanes, planes * 4, stride), nn.BatchNorm2d(planes * 4, eps=1.001e-5, momentum=0.99))
        L = [Bottleneck(self.inplanes, planes, stride, ds)]; self.inplanes = planes * 4
        L += [Bottleneck(self.inplanes, planes) for _ in range(1, n)]
        return nn.Sequential(*L)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        return self.layer4(self.layer3(self.layer2(self.layer1(x))))


class RadImageNetSiniflandirici(nn.Module):
    def __init__(self, agirlik, n_sinif):
        super().__init__()
        self.govde = ResNet50()
        if agirlik:
            self.govde.load_state_dict(torch.load(agirlik, map_location="cpu", weights_only=True), strict=True)
        self.head = nn.Linear(2048, n_sinif)
        # [0,1] ölçeğinde RGB ortalaması; forward'da BGR'ye çevrilince (0.406, 0.456, 0.485) olur. std bölme yok.
        self.pretrained_cfg = dict(mean=(0.485, 0.456, 0.406), std=(1.0, 1.0, 1.0))

    def forward(self, x):
        f = self.govde(x.flip(1))                     # RGB -> BGR (Keras/caffe düzeni)
        return self.head(f.mean((2, 3)))

    def get_classifier(self): return self.head
