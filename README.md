# PHD-Net (Phase-Harmonic Discrepancy Network)

PHD-Net, video yüz manipülasyonu (*deepfake*) tespiti ve piksel düzeyinde adli manipülasyon yerelleştirmesi için **Kuaterniyon Faz Uyumu (QPC)**, **Öğrenilebilir Harmonik Frekans Kapısı (LFG)** ve **EdgeNeXt** uzamsal omurgasını birleştiren hafif bir derin öğrenme çerçevesidir.

Depoda model mimarisi, uçtan uca veri hazırlama, Self-Blended Images (SBI) sentetik manipülasyon üretimi, iki aşamalı eğitim/değerlendirme akışları, açıklanabilirlik (XAI) tanılama araçları ve hazır ağırlık dosyası ([`weights/phdnet.pt`](weights/phdnet.pt)) yer alır.

---

## Mimari Genel Bakış

PHD-Net, uzamsal doku ile frekans ve faz tutarsızlıklarını birlikte işleyen çok görevli bir yapıya sahiptir:

1. **Uzamsal-Faz Kolu:**
   - RGB yüz kırpmaları (`224×224`) üzerinden çok ölçekli Log-Gabor kuadratür filtre bankasıyla **Kuaterniyon Faz Uyumu (QPC)** ve **Kromatik Faz Dispersiyonu ($\Delta\Phi_{\text{chrom}}$)** haritaları çıkarılır.
   - `PhaseAttentionGate`, uzamsal stem özelliklerini faz uyumu haritalarıyla dinamik olarak modüle eder.
   - Çok-ölçekli `EdgeNeXt-XS` omurgasıyla `56×56`, `28×28` ve `14×14` seviyelerinde hiyerarşik uzamsal öznitelikler üretilir.

2. **Harmonik Frekans Kolu (`LFG` + `HER`):**
   - Görüntüye `8×8` blok 2B DCT-II dönüşümü uygulanır.
   - Düşük, orta ve yüksek frekans alt-bantlarından tekillik-güvenli log-fark **Harmonik Enerji Oranı (HER)** çıkarılır.
   - `LearnableFreqGate` (LFG), öğrenilebilir frekans/bant kapıları ve spektral düşürme (*FreqDrop*) ile `28×28` ve `14×14` frekans öznitelikleri üretir.

3. **Kalıntı DFSC Füzyonu ve Çok Görevli Başlıklar:**
   - Sıfır-başlatmalı kalıntı **Dinamik Frekans-Uzamsal Kalibrasyon (DFSC)** modülü uzamsal ve harmonik kolları iki ölçekte kalibre eder.
   - **Sınıflandırma & Kontrastif Başlık:** İkili sahte/gerçek sınıflandırma ($B \times 1$) ve $L_2$-normalize kontrastif gömme ($B \times 128$, $\mathcal{L}_{\text{CCM}}$).
   - **FPN Piksel Lokalizasyon Başlığı:** QPC kenar rehberli derinlemesine ayrılabilir FPN çözücüsüyle $B \times 1 \times 224 \times 224$ adli manipülasyon ısı haritası üretir. İsteğe bağlı iki aşamalı eğitimde (**Stage 2**) omurga ve sınıflandırıcı dondurularak yalnızca konumlandırma başlığı ince ayarlanır.

---

## Kurulum ve Çalıştırma

Depoyu klonlayıp proje dizinine geçin:

```sh
git clone https://github.com/4topal/phd-net.git
cd phd-net
```

### Seçenek A — Podman Konteyneri (Önerilen)
Önkoşul: Linux üzerinde [Podman](https://podman.io/) veya Windows üzerinde [Podman Desktop + WSL 2](https://podman-desktop.io/docs/installation/windows-install). İlk çalıştırmada konteyner imajı `Containerfile` üzerinden otomatik derlenir.

**Windows (PowerShell):**
```powershell
# Oturumluk betik izni gerekirse:
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# Veri seti olmadan sentetik duman testi (GPU)
.\run.ps1 -Gpu src/evaluate.py --smoke_test --model phdnet --ablation full --checkpoint weights/phdnet.pt

# Modül doğrulama testleri
.\run.ps1 -Gpu src/learnable_freq_gate.py
.\run.ps1 -Gpu src/phase_congruency.py
```

**Linux (Bash):**
```bash
# GPU ile duman testi
./run.sh --gpu src/evaluate.py --smoke_test --model phdnet --ablation full --checkpoint weights/phdnet.pt

# İmajı sıfırdan derlemek için
./run.sh --build src/phase_congruency.py
```

### Seçenek B — Docker Konteyneri
Aynı `Containerfile` doğrudan Docker ile de kullanılabilir:

```sh
docker build -t phd-net-dev:latest -f Containerfile .
docker run --rm --gpus all --shm-size 4g \
  -v "$(pwd):/workspace" -w /workspace \
  -e PYTHONPATH=/workspace/src:/workspace \
  phd-net-dev:latest python3 src/evaluate.py --smoke_test --model phdnet --ablation full --checkpoint weights/phdnet.pt
```

### Seçenek C — Yerel Python `venv` (Konteynersiz)
`requirements.txt`, çalışma zamanı paketlerini içerir (`torch` / `torchvision` donanıma göre ayrı kurulur):

```sh
python3 -m venv .venv
# Linux/macOS: source .venv/bin/activate | Windows: .\.venv\Scripts\Activate.ps1
pip install torch torchvision
pip install -r requirements.txt
# CPU-only ortamda onnxruntime-gpu yerine `pip install onnxruntime` kurabilirsiniz.

# Linux/macOS:
PYTHONPATH=src python3 src/evaluate.py --smoke_test --model phdnet --ablation full --checkpoint weights/phdnet.pt
# Windows PowerShell:
$env:PYTHONPATH="src"; python src/evaluate.py --smoke_test --model phdnet --ablation full --checkpoint weights/phdnet.pt
```

---

## Veri Seti Yapısı

Veri setleri depoya dahil edilmez. Varsayılan olarak proje kökündeki `datasets/` klasörü konteyner içinde `/datasets` yoluna salt-okunur (`:ro`) bağlanır. Farklı konumlar için aşağıdaki ortam değişkenleri kullanılabilir:

- `PHD_NET_DATASETS`: Tüm veri setlerinin kök dizini (varsayılan: `<repo>/datasets`).
- `PHD_NET_FFPP`: FaceForensics++ veri seti kök dizini (tanımlıysa konteyner içinde `/datasets_ffpp` yoluna bağlanır).
- `PHD_NET_CELEBDF`: Celeb-DF v2 veri seti kök dizini (tanımlıysa konteyner içinde `/datasets_celebdf` yoluna bağlanır).

```text
datasets/
├── FF_Dataset/                   # FaceForensics++ (original, Deepfakes, Face2Face, FaceSwap, NeuralTextures, FaceShifter, DeepFakeDetection, actors)
└── celebdf_v2/                   # Celeb-real, YouTube-real, Celeb-synthesis, List_of_testing_videos.txt
```

```powershell
# Örnek: Windows'ta harici veri dizinleri tanımlama
$env:PHD_NET_DATASETS="E:\datasets"
$env:PHD_NET_FFPP="E:\FF_Dataset"
$env:PHD_NET_CELEBDF="E:\celeb-df_v2"
```

---

## Çalıştırma Rehberi

### 1. Yüz Çıkarma ve Ön İşleme
```sh
# Video dizininden veya veri setinden hizalı 224x224 yüz kareleri ve maskeler çıkarın
./run.sh --gpu src/face_extractor.py --dataset_mode ffpp --output_dir data/processed_faces
```

### 2. Eğitim (`train.py`)
```sh
# Veri seti olmadan uçtan uca sentetik duman testi
./run.sh --gpu src/train.py --smoke_test --model phdnet --ablation full --epochs 2 --stage2_loc_epochs 1

# Tam eğitim (Stage 1 + dondurulmuş omurgalı Stage 2 lokalizasyon ince ayarı)
./run.sh --gpu src/train.py \
  --model phdnet --ablation full \
  --epochs 20 --min_epochs 12 --early_stop_patience 8 \
  --stage2_loc_epochs 6
```

### 3. Değerlendirme ve XAI Analizi
```sh
# 3-protokollü değerlendirme (Within-Dataset, Cross-Manipulation, Cross-Dataset & hız benchmark'ı)
./run.sh --gpu src/evaluate.py \
  --model phdnet --ablation full \
  --checkpoint weights/phdnet.pt \
  --output_report outputs/logs/eval_phdnet.json \
  --output_roc outputs/logs/roc_phdnet.npz

# Açıklanabilirlik analizi (LayerCAM, PHDA uzamsal/frekans payı, DCT nedensellik ve görsel paneller)
./run.sh --gpu src/xai_inspect.py \
  --checkpoint weights/phdnet.pt \
  --out_dir outputs/xai \
  --title_prefix "PHD-Net XAI"
```

---

## Modüller ve Depo Yapısı

| Modül / Dizin | Açıklama |
|---|---|
| `src/phasefreq_net.py` | PHD-Net iki dallı mimarisi, kalıntı DFSC, FPN lokalizasyon başlığı ve kayıp fonksiyonları |
| `src/phase_congruency.py` | Monokrom ve kuaterniyon faz uyumu (`QPC`), `PhaseAttentionGate` |
| `src/learnable_freq_gate.py` | `8×8` blok DCT, Harmonik Enerji Oranı (`HER`) ve `LearnableFreqGate` |
| `src/dataset.py` | Kimlik-ayrık FF++ bölünmesi, çok-bölgeli SBI ve `BalancedBatchSampler` |
| `src/train.py` | İki aşamalı eğitim döngüsü, `ModelEMA`, doğrulama ve erken durdurma |
| `src/evaluate.py` | Doğrulama eşiği kalibrasyonlu 3-protokollü değerlendirme ve hız ölçümü |
| `src/xai_inspect.py` | LayerCAM, PHDA Jacobian ayrıştırma, DCT bant nedenselliği ve Adebayo testi |
| `src/face_extractor.py` | SCRFD / YuNet yüz tespiti, çoklu-yüz koruması ve `224×224` kırpma |
| `src/mesonet.py` / `src/frequency_extractor.py` | Meso-4 ve klasik FFT+DCT kıyaslama modülleri |
| `src/plot_figures.py` | Eğitim eğrileri, ROC, QPC–HER dağılımı ve ablasyon karşılaştırma grafikleri |

```text
.
├── Containerfile                         # PyTorch + CUDA konteyner tanımı
├── README.md                             # Proje dokümantasyonu
├── requirements.txt                      # Çalışma zamanı Python bağımlılıkları
├── run.ps1 / run.sh                      # Windows / Linux Podman çalıştırıcıları
├── models/
│   └── face_detection_yunet_2023mar.onnx # YuNet yüz tespit modeli
├── weights/
│   └── phdnet.pt                         # Hazır PHD-Net model ağırlığı
└── src/                                  # Kaynak kodlar
```
