# 7 Rakip Modelin Kod-Denetimli İhtiyaç Listesi ve Güncel Benchmark Standardı

Bu belge, **7 açık kod/ağırlıklı rakip modelin** (`NPR`, `FreqNet`, `SBI`, `Effort`, `GenD`, `DeCLIP`, `TruFor` — **PHD-Net hariç**) gerçek kaynak kodlarının satır bazlı denetim bulgularını, **NVIDIA DGX Spark** (`aarch64` / Grace Blackwell GB10 / `sm_121` / CUDA 13 / PyTorch 2.x) uyumluluk yamalarını, güncel literatürdeki değerlendirme standartlarını ve 4 aşamalı koşturma planını içerir.

> **Kapsam Notu:** Bu belgede **PHD-Net yer almaz**; yalnızca 7 rakip modelin çıkarım (*inference*) ve donanım benchmark gereksinimleri tanımlanır. PHD-Net (veya ileride eklenecek başka modeller) için gerekli **modüler genişletilebilirlik sözleşmesi** Bölüm 3.3'te verilmiştir.

---

## Bölüm 1 — 7 Rakip Modelin Kod-Denetimli İhtiyaç Listesi

### 1.1. Tek Bakışta Özet Tablo

| Model | Görev | Baz Mimari | Gerçek Ağırlık Dosyaları / HF ID | Giriş Boyutu & Renk | Piksel Normalizasyonu | Çıktı Formatı & Polarite | Kritik DGX Spark (`aarch64`/`sm_121`/PT 2.x) Yaması |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **NPR** | Detection | ResNet-50 (`layer1`+`layer2`, `fc1(512,1)`) | Repo içi `NPR.pth` (17.4 MB), `model_epoch_last_3090.pth` (5.8 MB); GDrive `sdv4` | `256×256` resize → `224×224` crop (veya çift boyut), **RGB** | `[0,1]` + **ImageNet** mean/std | `(B, 1)` logit → `sigmoid()`, **`0=real, 1=fake`** | Tek (`odd`) piksel boyutta `interpolate` hatası (çift boyut zorunlu); `'model'` dict vs ham `state_dict` ayrımı; `weights_only=False` |
| **FreqNet** | Detection | Özel `FreqNet` (2D FFT/IFFT + `layer1`+`layer2`, `fc1(512,1)`) | Repo içi `4-classes-freqnet-v2.pth` (7.5 MB) *(README'deki ad hatalı)* | `256×256` resize → `224×224` crop (opsiyonel), **RGB** | `[0,1]` + **ImageNet** mean/std | `(B, 1)` logit → `sigmoid()`, **`0=real, 1=fake`** | `__init__` içinde 8 parametrede sabit `.cuda()` (`weight1..4, bias1..4`) → mutlaka `model.to(device)`; `weights_only=False` |
| **SBI** | Detection | `EfficientNet-B4` (`advprop=True`, `num_classes=2`) | Repo içi yok; GDrive `FFraw.tar`, `FFc23.tar` | `380×380` yüz kırpımı, **RGB** | **`[0, 1]` (`/ 255.0`)** *(ImageNet norm YOK)* | `(B, 2)` logit → `softmax(1)[:, 1]`, **`0=real, 1=fake`** | `inference_image.py` L33–34 eksik `import cv2` & `TabError`; pre-cropped yüzde `dlib` atlanır (`retinaface` bypass/fallback); `weights_only=False` |
| **Effort** | Detection | `CLIP ViT-L/14` + `SVDResidualLinear` (`r=1023`) | Baz `openai/clip-vit-large-patch14`; GDrive `FF++` (2-sınıf) / `GenImage` & `Chameleon` (1-sınıf) | `224×224`, **RGB** | `[0,1]` + **CLIP** mean/std | DeepfakeBench: `(B,2)` `softmax[:,1]`; UFD: `(B,1)` `sigmoid()`, **`0=real, 1=fake`** | Hardcoded `../models--openai--clip-vit-large-patch14` yolu; **`torch.linalg.svd` için FP32 zorunluluğu**; `install.sh` (`cu113`/`dlib`/`CLIP.git`) atlanır; `weights_only=False` |
| **GenD** | Detection | `CLIP ViT-L/14`, `PE-Core-L/14` (`timm`) veya `DINOv3 ViT-L/16` + LinearNorm | HF: `yermandy/GenD_CLIP_L_14`, `yermandy/GenD_PE_L`, `yermandy/GenD_DINOv3_L` | `224×224` (`PE_L` için zorlanır), **RGB** | `model.feature_extractor.preprocess(pil)` (omurgaya özel) | `(B, 2)` logit → `softmax(-1)[:, 1]`, **`0=real, 1=fake`** | `transformers==4.56.2` + `timm==1.0.20`; `onnxruntime-gpu` yalnızca `detector.py` için (pre-cropped yüzde kurulmaz); `GenDHF.py` Python ≥ 3.12 (`modeling_gend.py` gerektirmez) |
| **DeCLIP** | IML (+Det) | Gömülü `CLIP` (`ViT-L/14`, `RN50`) + Conv dekoder | GCS `bitdefender_ml_artifacts/declip` (`backbone_VIT/*.pth`, `backbone_VIT+RN50/*.pth`) | Sabit `224×224`, **RGB** | `[0,1]` + **CLIP** mean/std | **`(B, 65536)`** logit → `sigmoid` → `(B,1,256,256)` → `BILINEAR` `(H,W)`, **`1=sahte, 0=gerçek`** | Gömülü `models/clip/clip.py:6` `pkg_resources` uyarısı; `ftfy`, `regex`, `torchmetrics` eklenir; hibrit `ViT-L/14,RN50` sabit `.to("cuda")`; `weights_only=False` |
| **TruFor** | IML (+Det) | SegFormer `mit_b2` + `Noiseprint++` (DnCNN) + CMX + `confpool` | `TruFor_weights.zip` (MD5 `7bee48f...`) → `trufor.pth.tar`; repo içi `noiseprint++.th`, `mit_b2.pth` | Tam çözünürlük keyfi `H×W`, **RGB** | **`/ 256.0`** *(model içinde Noiseprint `[0,1)` + RGB ImageNet norm)* | `out (B,2,H,W)` `softmax(0)[1]`, `conf` `sigmoid`, `det` `sigmoid`, **`1=sahte, 0=gerçek`** | Hafif `test_docker/src/` kullan (`mmcv-full`/`jpegio` yok); **yüksek çözünürlük OOM riski (`max_size=2048` / tiling şart)**; `np.PINF` → `np.inf`; `weights_only=False` |

---

### 1.2. Model Bazlı Kod-Denetimli Teknik Kartlar

#### 1) NPR (`NPR-DeepfakeDetection`)
* **Gerçek Bağımlılıklar:** `NPR/requirements.txt` (L1–L7): `scipy`, `scikit-learn`, `numpy`, `opencv_python`, `Pillow`, `torch>=1.2.0`, `torchvision`. Ayrıca `NPR/data/datasets.py` (L1–L11) `scipy.ndimage.filters.gaussian_filter`, `NPR/validate.py` (L4) `sklearn.metrics` kullanır. `dlib`, `retinaface`, `timm`, `efficientnet_pytorch`, `apex` bağımlılığı **yoktur**.
* **Ağırlık Dosyaları ve Gerçek URL'ler:**
  * Repo kökünde hazır: `NPR/NPR.pth` (`17,393,733` byte — `NPR/README.md` L143) ve `NPR/model_epoch_last_3090.pth` (`5,842,385` byte — `NPR/README.md` L148, AIGCDetectBenchmark ProGAN-4class checkpoint'i).
  * Harici Google Drive (`NPR/README.md` L227, GenImage `sdv4`): `https://drive.google.com/drive/folders/1_mD17F94xMbJqEAsWRW1gVsZ5db6YamI?usp=sharing`.
  * **Checkpoint format ayrımı:** `NPR/test.py` (L54) doğrudan `state_dict` yüklerken `NPR/validate.py` (L31–L32) ve `NPR/networks/base_model.py` (L41, L45) `state_dict['model']` bekler. Wrapper esnek yükleme yapmalıdır (`ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt`).
* **Model Sınıfı, İleri Yayılım ve Ön İşleme:**
  * `NPR/networks/resnet.py` → `ResNet` (L101–L180), `resnet50(pretrained=False, num_classes=1)` (L205–L213). Mimari yalnızca `layer1` ve `layer2` katmanlarını kullanır (`layer3`/`layer4` yoktur), sınıflandırıcı `fc1 = nn.Linear(512, num_classes)` (L119).
  * `forward(self, x)` (L155–L180): `NPR = x - self.interpolate(x, 0.5)` (`scale_factor=0.5` ardından `2.0`, `mode='nearest'`) hesaplayıp `self.conv1(NPR * 2.0 / 3.0)` ile işler.
  * **Giriş Boyutu, Renk ve Normalizasyon:** `NPR/options/base_options.py` (L30–L31) `loadSize=256`, `cropSize=224`. `NPR/data/datasets.py` (L26–L50): **RGB** (PIL), `Resize((256, 256))` (`no_resize=False`), opsiyonel `CenterCrop(224)` (`no_crop=False`), `ToTensor()` sonrası **ImageNet** `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`.
* **Çıktı Formatı ve Polarite:** `(B, 1)` ham logit → `torch.sigmoid(out).flatten()` (`NPR/validate.py` L16). **`0 = real`, `1 = fake`** (`NPR/data/__init__.py` L20 `'0_real'`/`'1_fake'`; `validate.py` L20–L21).
* **DGX Spark Uyumluluk Riskleri ve Yamaları:**
  1. **Tek (`odd`) boyut `F.interpolate` çökmesi:** `NPR/networks/resnet.py` (L154) `recompute_scale_factor=True` kullanır; `NPR/README.md` (L150–L156) tek boyutlu görsellerde `w%2==1` / `h%2==1` kırpması gerektiğini not eder (bu blok `resnet.py` L156–L165'te yorum satırındadır). Wrapper'da giriş boyutu çift sayıya (`224×224` veya `256×256` ya da `H - H%2, W - W%2`) sabitlenmelidir.
  2. **`torch.load`:** `test.py` (L54), `validate.py` (L31), `base_model.py` (L41) `weights_only=False` gerektirir.
  3. **Sabit `.cuda()`:** `test.py` (L55), `validate.py` (L15, L33), `base_options.py` (L104) doğrudan `.cuda()` / `set_device` çağırır; wrapper içinde `model.to(device)` ile yönetilmelidir. (`test.py` L27–L43'teki `/opt/data/private/...` yolları nedeniyle `validate.py` veya doğrudan `resnet50` importu tercih edilir.)

#### 2) FreqNet (`FreqNet-DeepfakeDetection`)
* **Gerçek Bağımlılıklar:** `FreqNet/requirements.txt` (L1–L8): `scipy`, `scikit-learn`, `numpy`, `opencv_python`, `Pillow`, `torch>=1.2.0`, `torchvision`, `gdown==4.7.1`. Kod `torch.fft` ve `torch.complex` API'sini kullandığı için fiilen **PyTorch ≥ 1.8** gerektirir. `dlib`, `retinaface`, `timm`, `efficientnet_pytorch`, `apex` **yoktur**.
* **Ağırlık Dosyaları ve Gerçek URL'ler:**
  * Repo kökünde hazır: `FreqNet/4-classes-freqnet-v2.pth` (`7,496,107` byte).
  * **Önemli tutarsızlık:** `FreqNet/README.md` (L63) komutunda `--model_path ./4-classes-freqnet.pth` yazar, ancak repoda fiilen bulunan dosya **`4-classes-freqnet-v2.pth`**'dır. `README.md` içinde harici ağırlık indirme linki yoktur.
* **Model Sınıfı, İleri Yayılım ve Ön İşleme:**
  * `FreqNet/networks/freqnet.py` → `FreqNet` (L89–L266) ve `freqnet(**kwargs)` (L268–L270; not: `kwargs` `FreqNet()` kurucusuna iletilmez, varsayılan `Bottleneck, [3, 4], num_classes=1` kurulur; L5'te `__all__ = ['FreqNet, freqnet']` yazım hatası olsa da doğrudan import çalışır).
  * `forward(self, x)` (L190–L266): `hfreqWH`, `hfreqC`, 2D `torch.fft.fft2`/`fftshift`/`ifft2` tabanlı kompleks konvolüsyonlar (`realconv1..4`, `imagconv1..4`), `layer1`, `layer2`, `avgpool`, `fc1 = nn.Linear(512, 1)` (L122).
  * **Giriş Boyutu, Renk ve Normalizasyon:** `FreqNet/options/base_options.py` (L30–L31) `loadSize=256`, `cropSize=224`. `FreqNet/data/datasets.py` (L26–L50): **RGB** (PIL), `Resize((256, 256))`, opsiyonel `CenterCrop(224)`, `ToTensor()` + **ImageNet** `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`.
* **Çıktı Formatı ve Polarite:** `(B, 1)` ham logit → `model(x).sigmoid().flatten()` (`FreqNet/validate.py` L16). **`0 = real`, `1 = fake`** (`validate.py` L20–L21).
* **DGX Spark Uyumluluk Riskleri ve Yamaları:**
  1. **KRİTİK — `__init__` içinde sabit `.cuda()` parametreleri:** `FreqNet/networks/freqnet.py` (L96–L97, L101–L102, L107–L108, L112–L113) `weight1..4` ve `bias1..4` tensörlerini doğrudan `.cuda()` (`cuda:0`) ile oluşturur. CUDA yoksa hata verir, diğer katmanlar CPU'da kalacağı için mutlaka `model = freqnet().to(device)` çağrılmalıdır (veya kaynak koddaki `.cuda()` kaldırılarak cihaza taşınmalıdır).
  2. **`torch.load` ve format farkı:** `test.py` (L42), `validate.py` (L31), `base_model.py` (L41) `weights_only=False` gerektirir; ayrıca `validate.py` (L32) `ckpt['model']` beklerken doğrudan `state_dict` dosyaları için esnek yükleme yapılmalıdır.
  3. **Eski FFT / DataParallel:** `torch.rfft` ve `DataParallel` kullanılmaz; modern `torch.fft` (`L159–L181, L201–L256`) PyTorch 2.x ile tam uyumludur.

#### 3) SBI (`SelfBlendedImages`)
* **Gerçek Bağımlılıklar:** Kök dizinde `requirements.txt` yoktur; `SBI/dockerfiles/Dockerfile` (L15–L17) ve `SBI/src/inference/inference_dataset.py` (L22) kapsamında: `efficientnet_pytorch`, `retinaface_pytorch`, `opencv-python`, `scipy`, `pandas`, `tqdm`, `pretrainedmodels`, `imgaug`, `imutils`, `scikit-learn` (`roc_auc_score`, `confusion_matrix`).
  * **Inference vs Preprocess ayrımı:** `dlib` yalnızca `SBI/src/preprocess/crop_dlib_ff.py` (L11) eğitim ön-işlemesinde kullanılır; **inference betiklerinde (`inference_image.py`, `inference_video.py`, `inference_dataset.py`) `dlib` gerekmez**, `retinaface_pytorch` ve `efficientnet_pytorch` kullanılır. `timm` ve `apex` yoktur.
* **Ağırlık Dosyaları ve Gerçek URL'ler:**
  * Repo içinde ağırlık dosyası **yoktur** (`weights/` dizini boştur).
  * `SBI/README.md` (L59–L60, L75) Google Drive linkleri (`./weights/` altına konur):
    * `FF-raw` (`weights/FFraw.tar`): `https://drive.google.com/file/d/12sLyqBp0VFwdpA-oZLdIOkOTkz_ZnIhV/view?usp=sharing`
    * `FF-c23` (`weights/FFc23.tar`): `https://drive.google.com/file/d/1X0-NYT8KPursLZZdxduRQju6E52hauV0/view?usp=sharing`
  * İlk çalıştırmada `EfficientNet.from_pretrained("efficientnet-b4", advprop=True, num_classes=2)` (`SBI/src/inference/model.py` L14) ImageNet advprop ağırlığını ve `retinaface.pre_trained_models.get_model("resnet50_2020-07-20", ...)` (`inference_image.py` L36) RetinaFace ağırlığını indirir (Internet yoksa önceden önbelleğe alınmalıdır).
* **Model Sınıfı, İleri Yayılım ve Ön İşleme:**
  * `SBI/src/inference/model.py` → `Detector` (L10–L19): `self.net = EfficientNet.from_pretrained("efficientnet-b4", advprop=True, num_classes=2)` (L14), `forward(self, x)` → `self.net(x)` (L17–L19).
  * **Giriş Boyutu ve Renk:** **`380×380`**, **RGB** (`SBI/src/configs/sbi/base.json` L5 `"image_size": 380`; `SBI/src/inference/preprocess.py` L7, L30, L45, L64, L77).
  * **KRİTİK Normalizasyon:** **`[0, 1]` (`/ 255.0`) — ImageNet mean/std normalizasyonu UYGULANMAZ** (`SBI/src/inference/inference_image.py` L42: `torch.tensor(face_list).to(device).float() / 255`; `inference_video.py` L38; `SBI/src/utils/sbi.py` L95–L96).
* **Çıktı Formatı ve Polarite:** `(B, 2)` ham logit → `model(img).softmax(1)[:, 1]` (`inference_image.py` L44, `inference_video.py` L39, `inference_dataset.py` L59). **`0 = real`, `1 = fake`** (`fakeness` skoru, `SBI/src/inference/datasets.py` L22/L35, L47, L72, L90, L110).
* **DGX Spark Uyumluluk Riskleri ve Yamaları:**
  1. **KRİTİK — `inference_image.py` L33–34 Kod Hatası:** `cv2.imread(...)` çağrılır ancak dosyada **`import cv2` eksiktir** (`NameError`), ayrıca L34 tab (`\tframe = ...`), L33 boşluk ile girintilenmiştir (`TabError` riski). Wrapper doğrudan `Detector` sınıfını import etmelidir.
  2. **`torch.load`:** `inference_image.py` (L29), `inference_video.py` (L28), `inference_dataset.py` (L30) `torch.load(...)["model"]` çağırır; `.tar` dosyaları için `map_location='cpu', weights_only=False` gereklidir.
  3. **Yüz Kırpma (`retinaface_pytorch`) Davranışı:** Ortak veri setinde zaten yüzler kırpılmışsa `extract_face` başarısız olduğunda boş liste döndürür (`inference_dataset.py` L73–L75 `try/except` ile `0.5` döndürerek hatayı gizler). Ortak benchmarkta tüm modeller aynı yüz kırpımlarını kullanacağından, pre-cropped yüz görseli doğrudan `380×380` boyutuna yeniden boyutlandırılarak `Detector`'e verilebilir (veya RetinaFace bulunamayan karelerde doğrudan kırpılmış kareye geri düşülür).
  4. **Sabit `cuda`:** `inference_image.py` (L59), `inference_video.py` (L71), `inference_dataset.py` (L96) `torch.device('cuda')` kullanır.

#### 4) Effort (`Effort-AIGI-Detection`)
* **İki Ayrı Kod Hattı:** Repo hem **Face Deepfake** (`DeepfakeBench/` altında `effort_detector.py`, `demo.py`, `test.py`) hem **Genel AIGI** (`UniversalFakeDetect_Benchmark/` altında `models/clip_models.py`, `validate.py`, `script/test.sh`) hatlarını barındırır. Ayrıca `GenD/src/model/Effort.py` ve `GenD/src/model/effort/model.py` içinde Effort'un temizlenmiş bir sarmalayıcısı yer alır.
* **Gerçek Bağımlılıklar (`Effort/install.sh:1–33`):**
  * Gerçekte model yükleyen kütüphane **`transformers`** (`CLIPModel`, `effort_detector.py:25`, `clip_models.py:6`) ve yardımcı paketler (`einops`, `kornia`, `timm`, `scikit-image`, `opencv-python`).
  * `install.sh:33`'teki `git+https://github.com/openai/CLIP.git` **kodda hiç kullanılmaz**; `loralib` (`effort_detector.py:24`, `clip_models.py:7`) import edilir fakat aktif SVD katmanında kullanılmaz.
  * `install.sh:18`'deki `torch==1.12.0+cu113` (`x86_64`) ve `install.sh:6`'daki `dlib==19.24.0` (yalnızca `demo.py:8` ve `abstract_dataset.py:17` yüz hizalaması için) DGX Spark üzerinde **kurulmamalıdır**. `open_clip_torch` ve `peft` yoktur.
* **Ağırlık Dosyaları ve Gerçek URL'ler:**
  * Baz omurga: Hugging Face `openai/clip-vit-large-patch14` (224×224, `self_attn` lineer katmanlarına `r = 1024 - 1 = 1023` ile `SVDResidualLinear` uygulanır — `effort_detector.py:48–53`). Baz CLIP ağırlıkları için repo içinde GDrive klasörü de verilir: `https://drive.google.com/drive/folders/1fm3Jd8lFMiSP1qgdmsxfqlJZGpr_bXsx?usp=drive_link` (`effort_detector.py:43`).
  * Tüm checkpoint klasörü (`Effort/README.md:1`, `DeepfakeBench/training/weights/readme.md:3`): `https://drive.google.com/drive/folders/19kQwGDjF18uk78EnnypxxOLaG4Aa4v1h?usp=sharing`.
  * Veri kümesine göre ayrılmış checkpoint'ler (`Effort/README.md:77–82`):
    1. **FaceForensics++ (yüz deepfake — DeepfakeBench 2-sınıf hattı):** `https://drive.google.com/file/d/1m4fyJecABU-Yk3bJ4b1WhUwQa0xCkMLI/view?usp=drive_link` (`README.md:78`).
    2. **GenImage (`sdv1.4` — UniversalFakeDetect 1-sınıf hattı):** `https://drive.google.com/file/d/1UXf1hC9FC1yV93uKwXSkdtepsgpIAU9d/view?usp=sharing` (`README.md:81`).
    3. **Chameleon (`sdv1.4` — UniversalFakeDetect 1-sınıf hattı):** `https://drive.google.com/file/d/1GlJ1y4xmTdqV0FfIcyBwNNU6cQird9DR/view?usp=sharing` (`README.md:82`).
  * *(Kodda örnek adlar: `easy_clipl14_cdf.pth` `demo.py:31`, `effort_ckpt.pth` `test.py:41`, `model_iters_18000.pth` `UniversalFakeDetect_Benchmark/script/test.sh:6`.)*
* **Model Sınıfı, İleri Yayılım ve Ön İşleme:**
  * **DeepfakeBench (`EffortDetector`, `effort_detector.py:31–171`):** `forward(self, data_dict: dict, inference=False)` → `data_dict['image']` `(B, 3, 224, 224)` → `pooler_output` (1024-d) → `nn.Linear(1024, 2)` (`:36`).
  * **UniversalFakeDetect (`ClipModel`, `clip_models.py:10–43`):** `forward(self, x, return_feature=False)` → `nn.Linear(1024, 1)` (`:11, 25`).
  * **Giriş Boyutu, Renk ve Normalizasyon:** `224×224`, **RGB** (`demo.py:172`, `abstract_dataset.py:325`, `validate.py:213`), **CLIP** `mean=[0.48145466, 0.4578275, 0.40821073]`, `std=[0.26862954, 0.26130258, 0.27577711]` (`effort.yaml:46–47`, `effort_detector.py:45–46`, `validate.py:35, 42`).
* **Çıktı Formatı ve Polarite:**
  * **DeepfakeBench (FF++ checkpoint):** `{'cls': (B,2), 'prob': softmax(cls, dim=1)[:, 1], 'feat': ...}` (`effort_detector.py:167–169`). **`0 = Real`, `1 = Fake`** (`effort_detector.py:119–120`, `demo.py:263`). *(Not: `demo.py:200` `cls_out` yazdırırken argmax almaz, wrapper doğrudan `prob` kullanmalıdır.)*
  * **UniversalFakeDetect (GenImage/Chameleon checkpoint):** `(B, 1)` ham logit → `sigmoid().flatten()` (`validate.py:123`). **`0 = Real`, `1 = Fake`** (`validate.py:65, 200–202`).
* **DGX Spark Uyumluluk Riskleri ve Yamaları:**
  1. **Hardcoded CLIP Yolları:** `effort_detector.py:49` (`../models--openai--clip-vit-large-patch14`) ve `UniversalFakeDetect_Benchmark/models/__init__.py:7` (`/Youtu_Pangu_Security_Public/...`) doğrudan `"openai/clip-vit-large-patch14"` (veya yerel HF snapshot yolu) olarak yamalanmalıdır.
  2. **KRİTİK — SVD (`torch.linalg.svd`) FP32 Zorunluluğu:** `replace_with_svd_residual` (`effort_detector.py:302`, `clip_models.py:132`) ve `compute_weight_loss` (`effort_detector.py:106`) `torch.linalg.svd` çağırır. **PyTorch'ta `torch.linalg.svd` FP16/BF16 desteklemez.** Model mutlaka `float32` olarak başlatılıp `state_dict` yüklendikten (ve SVD ayrışımı tamamlandıktan) sonra `BF16` donanım profiline geçilmelidir.
  3. **`torch.load` & DeepfakeBench Kalıntıları:** `demo.py:161`, `test.py:191`, `validate.py:286, 289` için `weights_only=False` gerekir (`module.` öneki temizlenmeli). `test.py:155–161` sabit `I:\transform_2_lmdb` / küme yolları içerdiğinden wrapper doğrudan `EffortDetector` (veya `GenD/src/model/effort/model.py` içindeki `EffortModel`) ile çalışmalıdır.

#### 5) GenD (`GenD`)
* **Gerçek Bağımlılıklar:**
  * Minimal çıkarım (`GenD/README.md:20–28`): `torch==2.8.0`, `torchvision==0.23.0`, `transformers==4.56.2`. **`GenD_PE_L` omurgası için `timm` (`1.0.20`) zorunludur** (`src/hf/modeling_gend.py:79`).
  * Tam repo (`GenD/requirements.txt:1–33`): `lightning==2.5.5`, `peft==0.15.2`, `pytorch-metric-learning==2.8.1`, `pydantic==2.11.9`, `fire==0.7.0`, `scikit-learn==1.6.1`, `opencv-python-headless`, `imageio`, `av`, `onnxruntime-gpu==1.21.0` (yalnızca `src/retinaface.py:6` için), `gradio==5.49.1`. `open_clip_torch`, `openai/CLIP` ve `albumentations` **yoktur**.
* **Ağırlık Dosyaları ve Gerçek URL'ler:**
  * Hugging Face Koleksiyonu: `https://huggingface.co/collections/yermandy/gend` (`README.md:4, 39`).
  * Yayınlanan 3 HF modeli (`README.md:40–43`, `app/run.py:42–46`, `src/exp/examples.py:60, 74, 88` — hepsi **FaceForensics++** üzerinde eğitilmiştir, `run_exp.py:77`, `README.md:115`):
    1. `yermandy/GenD_CLIP_L_14` — Baz omurga: `openai/clip-vit-large-patch14` (`modeling_gend.py:22, 112`).
    2. `yermandy/GenD_PE_L` — Baz omurga: `vit_pe_core_large_patch14_336` (`timm`, `modeling_gend.py:76, 138`).
    3. `yermandy/GenD_DINOv3_L` — Baz omurga: `facebook/dinov3-vitl16-pretrain-lvd1689m` (`config.py:70`, `modeling_gend.py:58–61, 141`).
  * Ön-işlenmiş HF veri seti: `https://huggingface.co/datasets/yermandy/GenD` (`README.md:71`).
* **Model Sınıfı, İleri Yayılım ve Ön İşleme:**
  * `from src.hf.modeling_gend import GenD` → `model = GenD.from_pretrained("yermandy/GenD_CLIP_L_14")` (`modeling_gend.py:118–163`).
  * `forward(self, inputs: torch.Tensor) -> torch.Tensor` (`:160–163`): `(B, 2)` ham logit (`LinearNorm` başlığında önce `F.normalize(x, p=2, dim=1)` uygulanır, `:15–18`).
  * **Giriş Boyutu, Renk ve Normalizasyon:** Her zaman **RGB `PIL.Image`** üzerinden **`model.feature_extractor.preprocess(pil_img)`** çağrılır (`README.md:50`, `app/run.py:90`):
    * `GenD_CLIP_L_14`: `CLIPProcessor` → `224×224`, RGB, CLIP mean/std (`modeling_gend.py:28, 45`).
    * `GenD_DINOv3_L`: `AutoImageProcessor` → DINOv3 işlemcisi (`224×224`, ImageNet mean/std, `modeling_gend.py:60, 66`).
    * `GenD_PE_L`: `timm.data.resolve_model_data_config` sonrası **`input_size = (3, 224, 224)` zorlanır** (`modeling_gend.py:89–92`).
* **Çıktı Formatı ve Polarite:** `(B, 2)` ham logit → `logits.softmax(dim=-1)[:, 1]` (`README.md:52`, `src/model/GenDHF.py:29, 58`, `app/run.py:176–178`). **`0 = real`, `1 = fake`** (`src/dataset/dataset.py:30–31, 50`).
* **DGX Spark Uyumluluk Riskleri ve Yamaları:**
  1. **`transformers` ve `timm` sürümü:** `facebook/dinov3-vitl16-pretrain-lvd1689m` ve `vit_pe_core_large_patch14_336` için güncel **`transformers>=4.56.2`** ve **`timm>=1.0.20`** gerekir.
  2. **`onnxruntime-gpu==1.21.0` Muafiyeti:** Yalnızca yüz tespiti (`detector.py` / `src/retinaface.py`) için kullanılır; önceden kırpılmış yüzlerle çalışılırken kurulmasına gerek yoktur.
  3. **Python `override` dekoratörü:** `src/model/GenDHF.py:2` ve `src/model/Effort.py:1` `from typing import override` (**Python ≥ 3.12**) gerektirir; ancak minimal `src/hf/modeling_gend.py` `override` kullanmaz.
  4. **BF16/FP16 & `torch.load`:** `GenD.from_pretrained` safetensors kullandığından güvenlidir (`app/run.py:97` yerel `.ckpt` yükleyicisinde `weights_only=False` gerekir). SVD yoktur; `sm_121` üzerinde `BF16` sorunsuzdur.

#### 6) DeCLIP (`DeCLIP`)
* **Gerçek Bağımlılıklar:** Repoda `requirements.txt` yoktur; `README.md` (L43–L55) ve kaynak kod importları: `torch`, `torchvision`, `scikit-learn`, `pandas`, `numpy`, `pillow`, `seaborn`, `matplotlib`, **`ftfy`**, **`regex`** (`models/clip/simple_tokenizer.py:6–7`), **`setuptools`** (`models/clip/clip.py:6` → `from pkg_resources import packaging`), **`torchmetrics`** (`utils/utils.py:6–7` → `ConfusionMatrix`, `AveragePrecision`). `tensorboardX` yalnızca `train.py:4`'te vardır (`validate.py`'de yoktur). `timm`, `yacs`, `einops` kullanılmaz; CLIP kodu harici paket değil, **`models/clip/` içinde gömülüdür** (`models/clip_models.py:1`).
* **Ağırlık Dosyaları ve Gerçek URL'ler:**
  * Gömülü CLIP omurga ağırlıkları (`models/clip/clip.py:31–41`, `~/.cache/clip` altına iner):
    * `RN50`: `https://openaipublic.azureedge.net/clip/models/afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762/RN50.pt` (`clip.py:32`)
    * `ViT-L/14`: `https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt` (`clip.py:39`)
  * DeCLIP eğitilmiş GCS checkpoint'leri (`README.md:92–104`, `bitdefender_ml_artifacts/declip`, tarayıcı: `https://console.cloud.google.com/storage/browser/bitdefender_ml_artifacts/declip`):
    * `backbone_VIT/` (`layer20`, `conv-20`):
      * `ViT_layer20_conv-20_pluralistic.pth`: `https://storage.cloud.google.com/bitdefender_ml_artifacts/declip/backbone_VIT/ViT_layer20_conv-20_pluralistic.pth`
      * `ViT_layer20_conv-20_lama.pth`, `ViT_layer20_conv-20_repaint-p2-9k.pth`, `ViT_layer20_conv-20_ldm.pth`, `ViT_layer20_conv-20_cocosd.pth`
    * `backbone_VIT+RN50/` (`layer20+layer3`, `conv-20`):
      * `ViT_layer20+RN50_layer3_conv-20_pluralistic.pth`, `ViT_layer20+RN50_layer3_conv-20_lama.pth`, `ViT_layer20+RN50_layer3_conv-20_repaint-p2-9k.pth`, `ViT_layer20+RN50_layer3_conv-20_ldm.pth`
  * *(Not: Depoda HuggingFace aynası veya checkpoint MD5/SHA256 değeri verilmemiştir.)*
* **Model Sınıfı, İleri Yayılım ve Ön İşleme:**
  * `CLIPModelLocalisation(nn.Module)` (`models/clip_models.py:10`), `models/__init__.py:11–16` `get_model(opt)` (`arch` seçenekleri: `'CLIP:RN50'`, `'CLIP:ViT-L/14'`, `'CLIP:xceptionnet'`, `'CLIP:ViT-L/14,RN50'`).
  * `forward(self, x)` (`models/clip_models.py:159–199`).
  * **Giriş Boyutu, Renk ve Normalizasyon:** Sabit **`224×224`** (`data/datasets.py:53` `Resize((224, 224))`), **RGB** (`:121, 168`), `ToTensor()` + **CLIP** `mean=[0.48145466, 0.4578275, 0.40821073]`, `std=[0.26862954, 0.26130258, 0.27577711]` (`data/datasets.py:13–15, 53`; `validate.py:29, 33`).
* **Çıktı Formatı ve Polarite:**
  * `forward(x)` şekli **`(B, 65536)` ham logits** döndürür (`models/clip_models.py:198`: `256×256` haritanın düzleştirilmiş hali).
  * Lokalizasyon (`validate.py:74, 83, 87`): `torch.sigmoid(logits).view(-1, 1, 256, 256)` → hedef `(H, W)` maske boyutuna `BILINEAR` interpolasyon.
  * Görüntü tespiti (`validate.py:44–45`): `torch.mean(torch.sigmoid(logits), dim=1)`.
  * **Polarite:** **`1 = sahte/manipüle`, `0 = gerçek/orijinal`** (`data/datasets.py:158–159`; `data/datasets.py:106–107` ve `validate.py:76–77` Dolos maskelerini `ImageOps.invert` ile ters çevirir).
* **DGX Spark Uyumluluk Riskleri ve Yamaları:**
  1. **Gömülü CLIP `pkg_resources` Riski:** `models/clip/clip.py:6` içindeki `from pkg_resources import packaging` güncel `setuptools` sürümlerinde kaldırılma/uyarı riski taşır → `models/clip/clip.py:24` satırındaki `packaging.version.parse(...)` çağrısıyla uyumlu olması için `import packaging.version` olarak yamalanmalıdır.
  2. **Hibrit Mod Sabit `.to("cuda")`:** `models/clip_models.py:39` (`CLIP:ViT-L/14,RN50`) `self.model = [model1.to("cuda"), model2.to("cuda")]` yapar; çoklu cihaz/CPU senaryosunda dikkat edilmelidir.
  3. **`torch.load` & Eski Pinler:** `README.md:46–48` içindeki `pytorch=2.2.2+cu118` atlanır (saf PyTorch'tur, CUDA uzantısı yoktur). `validate.py:124` (`opt.ckpt` içinde `feature_layer`, `decoder_type`, `optimizer` bulunabildiğinden) ve `models/clip/clip.py:137` için `weights_only=False` gerekir.
  4. **VRAM:** Giriş daima `224×224` olduğu için VRAM riski düşüktür.

#### 7) TruFor (`TruFor`)
* **İki Alt Yapı:** Hafif çıkarım odaklı **`test_docker/`** ve tam eğitim+test odaklı `TruFor_train_test/`. `TruFor_train_test/trufor_conda.yaml` `python=3.7.13`, `pytorch=1.11.0+cu113`, `mmcv-full==1.5.3`, `mmsegmentation==0.25.0`, `jpegio==0.2.2` gibi `aarch64` + PyTorch 2.x + CUDA 13 ortamında sorunlu paketlere bağımlıdır. **Benchmark için mutlaka `test_docker/src/` kullanılmalıdır** (`mmcv-full`, `albumentations`, `jpegio` gerektirmez).
* **Gerçek Bağımlılıklar (`test_docker/Dockerfile:1, 8`, `metrics.py:23`):** `torch`, `torchvision`, `tqdm`, `yacs>=0.1.8`, `timm>=0.5.4`, `numpy`, `Pillow`, `matplotlib`, `scipy`, `scikit-learn`.
* **Ağırlık Dosyaları ve Gerçek URL'ler:**
  * Ana checkpoint (`test_docker/README.md:8–9`, `test_docker/Dockerfile:14`, `TruFor_train_test/README.md:101–102`):
    * URL: `https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip`
    * **MD5:** `7bee48f3476c75616c3c5721ab256ff8`
    * Arşiv içindeki dosya: `trufor.pth.tar` (`test_docker/src/trufor.yaml:22` → `../weights/trufor.pth.tar`).
  * Repo içinde hazır ağırlıklar (`TruFor_train_test/README.md:12`): `noiseprint++/noiseprint++.th` ve `segformers/mit_b2.pth`.
  * *(Not: Depoda HuggingFace aynası verilmemiştir; doğrudan resmi `grip.unina.it` URL'si kullanılmalıdır.)*
* **Model Sınıfı, İleri Yayılım ve Ön İşleme:**
  * `myEncoderDecoder(nn.Module)` (`test_docker/src/models/cmx/builder_np_conf.py:34`, `config.MODEL.NAME == 'detconfcmx'`, `test_docker/src/trufor_test.py:86–88`).
  * `forward(self, rgb)` (`builder_np_conf.py:161`) → `(out, conf, det, modal_x)`.
  * **Giriş Boyutu, Renk ve Normalizasyon:** Tam çözünürlük keyfi **`H × W`** (resize/padding yok, `batch_size=1`, `trufor_test.py:76`), **RGB** (`test_docker/src/data_core.py:38`). Piksel değerleri **`/ 256.0`** ile ölçeklenir (`data_core.py:39`: `torch.tensor(img_RGB.transpose(2,0,1), dtype=torch.float) / 256.0`); model `forward` içinde ham `[0, 1)` tensörü `self.dncnn(rgb)` (Noiseprint++, `:165`) dalına verir, RGB dalını ise `self.prepro(rgb)` (`:16–20, 171`) ile ImageNet `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]` ile normalize eder.
* **Çıktı Formatı ve Polarite (`test_docker/src/trufor_test.py:128–155`):**
  * **Lokalizasyon (`map`):** `out` `(B, 2, H, W)` ham logits → `F.softmax(torch.squeeze(pred, 0), dim=0)[1]` (`:142–143`). **`1 = manipüle/sahte (forged), 0 = orijinal (pristine)`**.
  * **Güven (`conf`):** `(B, 1, H, W)` → `torch.sigmoid(torch.squeeze(conf, 0))[0]` (`:131–132`).
  * **Görüntü skoru (`det`):** `(B, 1)` → `torch.sigmoid(det).item()` (`:140`), **`1 = sahte, 0 = orijinal`** (`test_docker/metrics.py:149–154`).
* **DGX Spark Uyumluluk Riskleri ve Yamaları:**
  1. **KRİTİK — Yüksek Çözünürlükte VRAM OOM Riski:** `dual_segformer.py:114–136` içindeki `Attention.forward` stage-1'de `N = (H/4)*(W/4)` ve `K = (H/32)*(W/32)` boyutlu tam `(q @ k.T)` dikkat matrisi kurar; 12 MP gibi büyük görüntülerde OOM oluşturur (bu yüzden `TruFor_train_test/lib/config/trufor_ph3.yaml:48`'de `VALID.MAX_SIZE: 2048` sınırı konmuştur). Wrapper'da mutlaka **uzun kenar `max_size=2048` sınırı veya örtüşmeli tiling** uygulanmalıdır (`224×224` yüz kırpımlarında OOM oluşmaz, tam çözünürlüklü Dolos/IML görsellerinde koruma şarttır).
  2. **`torch.load` (`weights_only=False`):** `test_docker/src/trufor_test.py:84`, `builder_np_conf.py:107`, `dual_segformer.py:443` çağrılarına `weights_only=False` eklenmelidir.
  3. **NumPy 2.0 & `timm` uyumu:** `test_docker/metrics.py:122` içindeki `np.PINF` NumPy 2.0'da kaldırılmıştır → `np.inf` yapılmalıdır (`timm.models.layers` deprecation uyarısı çalışmayı engellemez).

---

## Bölüm 2 — Literatürdeki Güncel Benchmark Standartları

### 2.1. DeepfakeBench (NeurIPS 2023) ve DF40 (NeurIPS 2024) Tespit Protokolleri
* **Kare Örnekleme Standardı:** Video başına tekdüze (*uniform*) örnekleme ile **32 kare/video** (çapraz-model karşılaştırmalarda ortak bütçe).
* **Standart Test Bölünmeleri ve Veri Kümeleri:**
  * **FaceForensics++ (FF++):** 1.000 özgün video kimlik düzeyinde **720 eğitim / 140 doğrulama / 140 test** ayrılır (`dataset/splits/{train,val,test}.json`). 4 standart manipülasyon yönteminde (Deepfakes, Face2Face, FaceSwap, NeuralTextures) **140 gerçek + 560 sahte = 700 test videosu**. Sıkıştırma düzeyleri: **C0 (Raw)**, **C23 (HQ, QP=23)**, **C40 (LQ, QP=40)**.
  * **Celeb-DF v2 (CDF-v2):** Resmi `List_of_testing_videos.txt` üzerinde **518 test videosu** (**178 gerçek + 340 sahte**).
  * **DFDC-test:** Kaggle DFDC halka açık test bölünmesi — **5.000 test videosu**.
* **DF40 (NeurIPS 2024) 4 Protokolü:** 40 üretim tekniğini (**10 Face-Swapping [FS]**, **13 Face-Reenactment [FR]**, **Entire Face Synthesis [EFS / AIGC]**, **Face Editing [FE]**) kapsar:
  1. **Protocol-1 (Cross-Forgery):** Aynı domain içinde bir sahtecilik tekniğinden diğer tekniklere genelleme.
  2. **Protocol-2 (Cross-Domain):** Aynı sahtecilik türünü bir domainde (ör. FF++) eğitip başka domainde (ör. Celeb-DF) test etme.
  3. **Protocol-3 (Unknown Forgery & Domain):** Açık-küme (*open-set*) bilinmeyen modern üretici ve kaynak testi.
  4. **Protocol-4 (One-Versus-All, OvA):** Tekil yöntemin diğer tüm tekniklere karşı ayrıştırılabilirliği.
  * *(Metrik kuralı: Tüm alt kümelerde birincil metrik **Frame-AUC**'dir; EFS ve FE hareketsiz görüntü olduğu için **Video-AUC** yalnızca video akışı olan **FS ve FR** alt kümelerinde raporlanır.)*
* **Tespit Metrikleri ve Toplulaştırma:**
  * **Frame-AUC:** Örneklenen tüm kareler üzerinde ROC-AUC.
  * **Video-AUC:** Literatür standardı olarak bir videoya ait kare sahtecilik olasılıklarının **aritmetik ortalaması (`mean` pooling)** birincil video skoru kabul edilir ($1\text{ video} = 1\text{ örnek}$). Uç-değer ve yüz algılama gürültüsüne duyarlılığı görmek için **medyan (`median` pooling)** ikincil sağlamlık metriği olarak raporlanır.
  * **EER (Equal Error Rate):** $\text{FAR} = \text{FRR}$ eşiğindeki hata oranı (düşük daha iyi).
  * **AP (Average Precision):** Precision–Recall eğrisi altındaki alan (özellikle Celeb-DF v2 gibi 178/340 dengesiz kümelerde ROC-AUC'yi tamamlar).
  * **$\Delta_{C23 \rightarrow C40}$:** Sıkıştırma dayanıklılığı kaybı ($\text{AUC}_{C23} - \text{AUC}_{C40}$).

### 2.2. IML (Piksel Lokalizasyonu) Protokolleri (IMDL-BenCo / P-FF++ / Dolos)
* **P-FF++ (`C23` ve `C40` Maskeleri):** FF++ test bölünmesinin piksel maskeli karşılığı; manipüle piksel = `1` (`255`), arka plan/gerçek = `0`. Ağır `C40` sıkıştırmasının piksel lokalizasyonuna etkisini ölçer.
* **Dolos Protokolü ve KRİTİK Ters Maske Polaritesi (`bit-ml/dolos`):**
  * Dolos ham PNG maskelerinde polarite standart IML çerçevelerinin **tam tersidir**: **`0` (Siyah) = Sahte / manipüle edilmiş bölge**, **`255` (Beyaz) = Gerçek / özgün bölge**.
  * Herhangi bir metrik hesabından önce zorunlu dönüşüm uygulanmalıdır:
    ```python
    gt_mask = 1.0 - (mask_255.astype(np.float32) / 255.0)  # Artık 1 = sahte, 0 = gerçek
    ```
* **Lokalizasyon Metrikleri:**
  * **Sabit Eşik `@0.5` IoU / mIoU / Dice (F1):** IMDL-BenCo ve TruFor/IML-ViT karşılaştırmalarının birincil objektif standardı ($\tau = 0.5$). Model polariteleri önceden `1 = sahte` olacak şekilde hizalanır (adil kıyas için TruFor kodundaki `max(F1(pred), F1(1-pred))` hilesi kullanılmaz).
  * **Eşik Taramalı `best-F1` (`oF1`):** Ham uzamsal sıralama kalitesini kalibrasyon yanlılığından ayırmak için ikincil metrik olarak raporlanır.
  * **Pixel-AUC:** Eşik-bağımsız piksel ROC-AUC.
* **Gerçek (`Real / Authentic`) Görüntülerde IML Kuralı (Tampered-Only vs. Image-AUC):**
  * Gerçek görüntülerde $G = \emptyset$ ($\text{TP}=0, \text{FN}=0$) olduğu için piksel F1/IoU hesabı $0/0$ veya tek bir yanlış pozitif pikselde `0.0` uç değerine düşer.
  * **Zorunlu Kural:** Piksel **IoU@0.5, mIoU@0.5, Dice(F1)@0.5, best-F1 ve Pixel-AUC** yalnızca manipüle edilmiş (**`tampered-only`**) görüntüler üzerinden hesaplanır. Gerçek görüntülerdeki yanlış alarmlar ise tüm küme (**`all-images`**) üzerinde **`Image-AUC`**, **`Image-F1`** ve **`Pixel-FPR`** (gerçek görüntülerdeki yanlış pozitif piksel oranı) olarak ayrı raporlanır.

### 2.3. Donanım ve Verimlilik Benchmark Standardı
* **Statik Karmaşıklık (`Params` ve `GFLOPs`):**
  * `Params (M)`: Toplam parametre sayısı ($10^6$).
  * **`thop` vs `fvcore` ve $1\text{ MAC} = 2\text{ FLOPs}$ Kuralı:** Hem `fvcore.nn.FlopCountAnalysis` hem `thop.profile` iç hesaplamada **MAC (Multiply-Accumulate)** sayar; katı donanım tanımı $\text{FLOPs} = 2 \times \text{MACs}$'tır. Karışıklığı önlemek için araç adı (`fvcore` birincil, `thop` doğrulama) ile birlikte hem **`gmacs`** hem **`gflops` (`2 × gmacs`)** açıkça raporlanmalıdır. Hesaplama yüz tespiti hariç yalnızca model ileri geçişi üzerinde yapılır.
  * **Çözünürlükler:** Modellerin doğal giriş boyutları korunur (`224×224`, SBI için `380×380` [2.88× daha fazla piksel], TruFor için standart `224×224` yüz profili + tam çözünürlüklü IML temsili boyutu örn. `1024×1024` ayrı not edilir).
* **Çalışma Zamanı Gecikmesi, FPS ve Peak VRAM (`FP32` + `BF16`):**
  * `model.eval()`, `torch.inference_mode()` (veya `torch.no_grad()`).
  * **20 warm-up** (10–50 standardı içinde) + **100 zamanlı iterasyon**.
  * Her ölçüm öncesi ve sonrası **`torch.cuda.synchronize()`** zorunludur.
  * **`Batch = 1`** (tek kare gecikmesi, $\text{FPS} = 1000 / \text{median\_ms}$) ve **`Batch = 32`** (video başı 32 kare toplu çıkarım, $\text{FPS} = 32 \times 1000 / \text{median\_ms}$); medyan (**p50**) ve kuyruk (**p95**) ms raporlanır.
  * **Peak GPU VRAM:** Warm-up sonrası `torch.cuda.reset_peak_memory_stats(device)` → ölçüm sonrası `torch.cuda.max_memory_allocated(device) / (1024**2)` (MiB).
  * **İki Hassasiyet Modu:** Her model için **`FP32`** ve **`BF16`** (`torch.autocast("cuda", dtype=torch.bfloat16)`) ayrı ayrı ölçülür *(Effort için SVD ayrışımı `float32` kalır, ileri geçiş `BF16` ölçülür)*.

---

## Bölüm 3 — Tabloya Girecek Testler, Koşturma Adımları ve Modüler Sözleşme

### 3.1. 4 Test Paketinin Adım Adım Koşturma Sırası

Tek bir **NVIDIA DGX Spark** düğümünde 7 model sırayla (izole hata toleransıyla) aşağıdaki 4 paket üzerinden koşturulur:

1. **Adım 0 — Ortam, Veri İndeksi ve Smoke Testler:**
   * `aarch64`, `sm_121`, NGC PyTorch konteyneri (`-c /tmp/torch-constraints.txt` ile `torch` korunarak), `/data/datasets/` indekslemesi (**32 kare/video** uniform manifest, ortak önceden kırpılmış yüz kareleri, Dolos maske polaritesi kontrolü) ve 7 modelin her biri için 1-örnek GPU smoke testi.
2. **Paket 1 — Donanım ve Verimlilik Benchmarkı (Tüm 7 Model):**
   * `NPR`, `FreqNet`, `SBI`, `Effort`, `GenD`, `DeCLIP`, `TruFor` için `FP32` ve `BF16` modlarında `Batch=1` ve `Batch=32` (TruFor tam çözünürlük kısıtı nedeniyle `Batch=1` zorunlu; `224×224` ve `1024×1024` ayrı satırlarda) ölçülür → `hardware_benchmark.csv`.
3. **Paket 2 — İkili Tespit: FF++ C23 & C40 + Sıkıştırma Dayanıklılığı ($\Delta_{\text{C23}\to\text{C40}}$):**
   * 5 tespit modeli (`NPR`, `FreqNet`, `SBI`, `Effort`, `GenD`) FF++ resmi **140 test kimliği (700 video, 32 kare/video)** üzerinde hem **C23** hem **C40** için çalıştırılır; `Frame-AUC`, `Video-AUC (mean)`, `Video-AUC (median)`, `EER`, `AP` ve $\Delta_{\text{C23}\to\text{C40}}$ hesaplanır → `detection_benchmark.csv`.
4. **Paket 3 — Zero-Shot Çapraz Genelleme (Celeb-DF v2, DFDC-test, DF40):**
   * Aynı 5 tespit modeli, aynı paylaşılan yüz kırpımları üzerinde `Celeb-DF v2` (**518 video**), `DFDC-test` (**5.000 video**) ve `DF40` (**4 protokol**; EFS/FE için `Frame-AUC`, FS/FR için `Frame-AUC` + `Video-AUC`) üzerinde çalıştırılır → `detection_benchmark.csv`.
5. **Paket 4 — Piksel Lokalizasyonu (IML: P-FF++ C23/C40 & Dolos):**
   * 2 IML modeli (`DeCLIP`, `TruFor` [max_size=2048/tiling korumalı]), `P-FF++ (C23, C40)` ve `Dolos` (`gt_mask = 1.0 - mask/255.0`) üzerinde çalıştırılır. **Tampered-only** üzerinde `IoU@0.5`, `mIoU@0.5`, `Dice(F1)@0.5`, `best-F1`, `Pixel-AUC`; **all-images** üzerinde `Image-AUC`, `Image-F1`, `Pixel-FPR` raporlanır → `iml_benchmark.csv`.

### 3.2. Çıktı Tablolarının Birebir Sütun Şemaları

Üretilecek 3 ana CSV dosyası (`/workspace/sota_bench/results/`) ve yardımcı JSON/Markdown çıktıları aşağıdaki şemaya uymalıdır:

1. **`hardware_benchmark.csv`:**
   ```text
   model,task_scope,input_size,precision,batch_size,params_m,flop_tool,gmacs,gflops,latency_p50_ms,latency_p95_ms,fps,peak_gpu_mem_mb,status
   ```
2. **`detection_benchmark.csv`:**
   ```text
   model,pretrained_source,dataset,protocol_or_split,compression,num_frames,num_videos,frame_auc,video_auc_mean,video_auc_median,frame_eer,video_eer,video_ap,video_acc,delta_c23_c40,status
   ```
3. **`iml_benchmark.csv`:**
   ```text
   model,pretrained_source,dataset,subset_or_compression,num_tampered,num_real,iou_05,miou_05,dice_f1_05,best_f1,pixel_auc,image_auc,image_f1,pixel_fpr,status
   ```
4. **Yardımcı dosyalar:** `system_info.json`, `benchmark_summary.json` (tüm metriklerin birleşik JSON'ı) ve `run_status.md` (başarılı/kısmi/başarısız modeller, tam hata izleri ve özet karşılaştırma tabloları).

### 3.3. Modüler Genişletilebilirlik Sözleşmesi (Sonradan Eklenecek Modeller / PHD-Net Yer Tutucu Notu)

> **Modüler Genişletilebilirlik:** Wrapper arayüzü, başlangıçtaki 7 rakip modelden bağımsız olarak sonradan eklenecek harici modelleri (ör. ileride eklenecek **PHD-Net** veya yeni bir SOTA modeli) aynı donanım, tespit ve IML tablolarına tek adımda satır ekleyecek şekilde temiz tutulur.

* **Ortak Wrapper Sözleşmesi (`wrappers/base_wrapper.py`):**
  * Her yeni model yalnızca aşağıdaki arayüzü uygulayan bir Python modülü ile eklenir ve aynı ortak veri manifestini (`32 kare/video`, `Dolos 1 - mask/255`, `tampered-only` vs `all-images`) tüketir:
    * `metadata() -> dict`: `model`, `pretrained_source`, `tasks` (`["hardware", "detection", "iml"]`), `input_size`, `supported_precisions`
    * `load(device, precision) -> nn.Module`
    * `preprocess(pil_rgb) -> torch.Tensor`: modelin kendi normalizasyonu (ör. `[0, 1]` vs ImageNet vs CLIP vs `/ 256.0`)
    * `predict_detection(batch_tensor) -> np.ndarray`: **`[0, 1]` aralığında `p_fake` (`0=real, 1=fake`)**
    * `predict_iml(batch_tensor, target_hw) -> tuple[np.ndarray, np.ndarray]`: **`(H, W)` boyutunda `p_mask` (`1=sahte, 0=gerçek`) ve `p_image` (`1=sahte, 0=gerçek`)**
* Yeni bir model (ör. PHD-Net) hazır olduğunda yalnızca kendi wrapper sınıfı kaydedilir (`--models <yeni_model> --append-results`); mevcut 7 rakip model yeniden çalıştırılmadan doğrudan `hardware_benchmark.csv`, `detection_benchmark.csv` ve `iml_benchmark.csv` tablolarına şema-uyumlu satır eklenir.
