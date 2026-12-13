# PHD-Net Faz 2: Teorik Temeller, Mimari Tasarım ve Şemasal Yol Haritası

**Amaç:** Bu doküman, **saf FaceForensics++ (FF++) akademik makale/tez protokolü** korunarak PHD-Net'in Faz 1 baz çizgisinden (`1.854M` aktif parametre, `~8.2 ms` maskeli çıkarım) **genelleme (özellikle DFD, FaceShifter, Celeb-DF v2)** ve **piksel düzeyi adli lokalizasyon (Dice / IoU)** performansını bir üst lige taşımak üzere önerilen **Faz 2** değişikliklerinin teorik gerekçelerini, matematiksel formülasyonlarını, tensör akışlarını ve mimari şemalarını sunar.

---

## 1. Faz 1 Doğrulanmış Baz Çizgi ve Kalan Darboğazlar

Faz 1 (`out_indices=(0,1,2)` ile ölü `stages_3` budama, Pozitif-Maske `DiceLoss`, deterministik `%50/%25/%25` batch dengesi, ortalama renk `RandomErasing`, `AdamW no_decay`, `Model EMA`, `min_epochs=12`) sonuçları (`outputs/phase1/logs/evaluation_report_full.json`) şunları göstermiştir:

| Metrik | Eski Baz Çizgi (`3.00M`) | Faz 1 (`1.854M`) | Kalan Darboğaz / Gözlem |
| :--- | :---: | :---: | :--- |
| **P1 FF++ Birleşik Video-AUC / EER** | `0.9833` / `0.0520` | **`0.9916` / `0.0323`** | `c23` EER `%1.80`, `c40` Video-AUC `%98.63` — güçlü doygunluk |
| **P1 FF++ Test Piksel Dice / IoU** | `0.7553` / `0.6944` | **`0.7978` / `0.7303`** | Doğrulamada **Ep 14 `0.8730`** görülmesine rağmen `best` Ep 8'den (`0.8139`) seçildi; `56×56` skip hâlâ yok |
| **P2 FaceShifter Video-AUC** | `0.7797` | **`0.7758`** | `c23+c40` karışık + 4× kare asimetrisi + `optimal_threshold = 0.1172` (logit kayması) |
| **P2 DeepFakeDetection (DFD) Video-AUC** | `0.7161` | **`0.7232`** | `%91.3` `actors` gerçek vs `%8.7` DFD sahte dengesizliği + `c23+c40` karışımı + `youtube` dar başlık ezberi |
| **P3 Celeb-DF v2 Video-AUC / Kare-AUC** | `0.8488` / `0.8031` | **`0.8719` / `0.8305`** | `1.85M` ile LSDA (`~20M`) bandında; landmark-SBI ve `L_CCM` ayrışması ile `>0.90` potansiyeli |

Bu darboğazlar **iki protokol/değerlendirme** ve **dört mimari/eğitim** ekseninde çözülmektedir.

---

## 2. Faz 2 Geliştirme Eksenleri — Teori, Matematik ve Şemalar

---

### Eksen 1: Protokol 2 `c23` / `c40` Ayrımı ve Adil Değerlendirme (`src/evaluate.py`)

#### Teorik ve Protokol Gerekçesi
* Mevcut [evaluate.py](file:///d:/phd-net/src/evaluate.py#L424-L448) içinde Protokol 1 (`FF++`) `c23`, `c40` ve `combined_c23_c40` olarak ayrı raporlanırken; **Protokol 2 (`FaceShifter` ve `DeepFakeDetection`)** `c23` ve `c40` videolarını tek ROC havuzunda birleştirmektedir.
* Ayrıca `manifest_ffpp.json` içinde gerçek videolar (`actors`, `youtube`) video başına **`~31` kare** içerirken `DeepFakeDetection` ve `FaceShifter` videoları yalnızca **`~7.6` kare** içermektedir.
* Literatürdeki SOTA tabloları (DeepfakeBench, SBI, UCF, LSDA) DFD ve FaceShifter performansını **yalnızca `c23` (HQ)** üzerinde raporlar. Ağır sıkıştırmalı `c40` sahtelerinin düşük olasılıkları `c23` gerçekleriyle aynı ROC eğrisine karıştığında AUC yapay olarak aşağı çekilir.

#### Teknik Tasarım
* Yeniden eğitim gerektirmeden `evaluate_protocol2_cross_manipulation` içine:
  1. `combined_c23_c40` (geriye dönük kıyaslama için korunur),
  2. **`compression_c23`** (literatürle birebir adil kıyaslama için),
  3. **`compression_c40`** (ağır sıkıştırma dayanıklılığı için)
  kırılımları eklenir.
* DFD resmi maskeleri diskte mevcut olduğundan (`MASKED_MANIPULATIONS = {"Deepfakes", "Face2Face", "DeepFakeDetection"}`), DFD üzerinde sıfır-atış **`pixel_localization` (Dice / IoU)** ölçümü de açılır (`collect_masks=True`).

---

### Eksen 2: Landmark-Tabanlı Yüz-İçi SBI (`src/dataset.py`)

#### Teorik ve Adli Temel
Mevcut `_generate_sbi` (`src/dataset.py:577-615`), görüntü merkezine göre **yüz anatomisinden bağımsız rastgele elips veya 6–10 köşeli poligon** çizer:
* Çizilen maske sıklıkla saç, kulak veya arka plana taşar; gerçekçi *face-swapping* sınırlarına (kaş üstü → şakaklar → elmacık kemikleri → çene hattı) oturmaz.
* `FaceShifter` (AEI-Net + HEAR-Net) ve `DFD` gibi yüksek kaliteli yüz değiştirme yöntemleri tam olarak **iç-yüz konveks zarfı (convex hull)** sınırında renk/aydınlatma/frekans süreksizliği bırakır.
* Shiohara & Yamasaki (*SBI*, CVPR 2022) yaklaşımının çapraz-veri setinde `%90+` AUC almasının temel nedeni, modelin rastgele geometrik şekilleri değil **anatomik yüz-içi harmanlama sınırını (blending boundary)** öğrenmesidir.

#### Teknik Formülasyon
Kırpılmış `224×224` yüzler halihazırda **eksenel (axis-aligned) SCRFD/YuNet** kutularıyla hizalıdır (`margin_ratio = 0.20`). Yeniden yüz kırpmaya gerek kalmadan iki aşamalı yüz-geometrisi SBI maskesi üretilebilir:
1. **Çekirdek Yüz Oval / Beşgen Şablonu + İsteğe Bağlı Landmark Hizalama:**
   * Eğer manifest/önbellekte 5-nokta veya 68-nokta landmark varsa konveks zarf (`cv2.convexHull`) doğrudan kullanılır.
   * Landmark önbellekte yoksa (ek I/O olmadan anlık eğitimde): SCRFD `margin_ratio=0.20` geometrisine göre yüz bölgesi $x \in [0.22W, 0.78W], y \in [0.18H, 0.86H]$ içinde **anatomik anatomi-kısıtlı deforme edilebilir yüz ovali + çene/yanak kontrol noktaları** (üst alın daraltılmış, çene sivrilmiş) veya rastgele alt-bölge (*tüm yüz / sadece göz+burun / sadece ağız+çene*) harmanlama maskeleri üretilir.
2. **Sınır Geçişi ve Frekans/Faz Gerçekçiliği:**
   * İki kopya arasındaki afin kayma ($\Delta \theta \in [-3^\circ, 3^\circ]$, ölçek $[0.96, 1.04]$, kayma $\pm 4$ px) + renk/gamma kayması + hafif Poisson/Gauss harmanlama $\mathbf{M} \in [0, 1]^{H \times W}$ uygulanır:
     $$\mathbf{I}_{\text{SBI}} = (1 - \mathbf{M}) \odot \mathbf{I}_{\text{base}} + \mathbf{M} \odot \mathcal{T}_{\text{color+warp}}(\mathbf{I}_{\text{base}})$$
   * Böylece `QPC` (`delta_phi_chrom`) ve `LocalizationHead` tam olarak **çene/yanak/alın birleştirme şeridi** üzerindeki faz dispersiyonunu öğrenir.

```mermaid
flowchart LR
    REAL["Gerçek Yüz Karesi I_base<br/>(224x224, SCRFD hizalı)"] --> GEO["Anatomik Yüz Şablonu / Landmark Hull<br/>(Tüm Yüz / Üst Yüz / Ağız-Çene)"]
    REAL --> WARP["Kopya 2: Mikro Afin Kayma +<br/>Renk/Parlaklık/JPEG Farkı"]
    GEO --> BLUR["Elastik Deformasyon +<br/>Gauss Sınır Yumuşatma M in [0,1]"]
    BLUR --> BLEND["(1 - M) * I_base + M * Kopya 2"]
    WARP --> BLEND
    BLEND --> OUT_IMG["I_SBI: Gerçekçi Yüz-İçi Blending"]
    BLUR --> OUT_MASK["M_binary = (M > 0.15) -> Adli Maske"]
```

---

### Eksen 3: `LocalizationHead` `56×56` (`s_56_gated`) Skip Bağlantısı (`src/phasefreq_net.py`)

#### Teorik ve Mimari Gerekçe
Mevcut `LocalizationHead` (`src/phasefreq_net.py:173-228`) yalnızca `fused_14` (`14×14`) ve `fused_28` (`28×28`) tensörlerini alır; `28×28`'den `224×224`'e **8× oranında saf bilineer/konvolüsyonel büyütme** yapar:
* `28×28` çözünürlükte her piksel orijinal görüntüde **$8 \times 8$ piksellik** bir yamayı temsil eder.
* Dudak kenarı, burun kanadı, göz kapağı ve çene hattındaki ince manipülasyon sınırları `28×28` darboğazında mekansal olarak kaybolur; `112×112` aşamasında eklenen `edge_guide(phase_attn)` yalnızca tek kanallı ortalama dikkat çarpanı sağladığı için kayıp uzamsal yapıyı geri getiremez.
* Oysa omurganın `56×56` aşamasından çıkan **`s_56_gated` `(B, 32, 56, 56)`** zaten `PhaseAttentionGate` ile modüle edilmiş **yüksek çözünürlüklü faz-uzamsal sınır haritasını** taşır ve şu an `LocalizationHead`'e hiç bağlanmamaktadır!

#### Teknik Formülasyon (U-Net / FPN Çözücü)
* `LocalizationHead.forward(fused_14, fused_28, s_56_gated, out_hw, phase_attn)`:
  1. `x_28 = fuse_28(cat([↑(fused_14), fused_28]))` → `(B, 96, 28, 28)`
  2. `x_56_up = F.interpolate(x_28, size=s_56_gated.shape[-2:], mode="bilinear", align_corners=False)` → `(B, 96, 56, 56)`
  3. **`skip_56_proj` (`Conv1×1(32 → 32) + BN + SiLU`):** `s_56_gated` kanal uyumu + `cat([x_56_up, skip_56])` (`128` kanal) → `decode_56` (`Conv3×3(128 → 48) + BN + SiLU`)
  4. `↑112` → `decode_112` (`48 → 24`) → `edge_guide(phase_attn)` → `final_conv(24 → 1)` → `↑224`
* **Maliyet Analizi:** Yalnızca `1×1 (32→32)` + `3×3 (128→48)` genişlemesi = **~+15K parametre (< %1 artış)** ve **~+0.35 ms** gecikme (`8.22 ms → ~8.5–8.6 ms`, hâlâ `>115 FPS`).

```mermaid
flowchart LR
    F14["fused_14<br/>(B, 352, 14, 14)"] --> U28["1x1 Conv -> 96<br/>Bilinear ↑ 28x28"]
    F28["fused_28<br/>(B, 160, 28, 28)"] --> C28["Concat (96+160) -> Conv3x3<br/>(B, 96, 28, 28)"]
    U28 --> C28
    C28 --> U56["Bilinear ↑ 56x56"]
    S56["s_56_gated (Yüksek Çözünürlük)<br/>(B, 32, 56, 56)"] --> P56["1x1 Conv+BN+SiLU<br/>(B, 32, 56, 56)"]
    U56 --> C56["[YENİ] Concat (96+32) -> Conv3x3<br/>decode_56: (B, 48, 56, 56)"]
    P56 --> C56
    C56 --> U112["Bilinear ↑ 112x112<br/>decode_112: (B, 24, 112, 112)"]
    PA["phase_attn<br/>(B, 32, 56, 56)"] --> EG["mean -> ↑112 -> edge_guide<br/>1 + sigmoid(...)"]
    U112 --> MUL["feat_112 * edge_guide"]
    EG --> MUL
    MUL --> OUT["Conv1x1 -> Bilinear ↑ 224x224<br/>mask_logits: (B, 1, 224, 224)"]
```

---

### Eksen 4: `L_CCM` Ayrık 2-Katmanlı MLP Projektör + Warmup & Gevşetilmiş Marj (`src/phasefreq_net.py`, `src/train.py`)

#### Teorik Gerekçe (SimCLR / SupCon + Alan Kayması)
1. **Doğrusal `contrastive_head` Çatışması:** Mevcut yapıda `shared_neck` (`352 → 256`) çıktısı doğrudan lineer `contrastive_head (256 → 128)` ile hiperküreye projekte edilmektedir. SimCLR (Chen vd., ICML 2020) ve SupCon (Khosla vd., NeurIPS 2020) teorisinin gösterdiği üzere, kontrastif kaybı **doğrusal** bir başlıkla `shared_neck`'e bağlamak, kontrastif değişmezlik baskısını doğrudan sınıflandırıcının (`classifier`) alt katmanlarına taşır ve `no_ccm`'de gözlenen temsil çatışmasını doğurur. **Ayrık 2-katmanlı doğrusal-olmayan MLP projektör** (`256 → 256 → BN → SiLU → 128`) kontrastif geometrinin kendi alt-uzayında çözülmesini sağlayarak `shared_neck`'i korur.
2. **Aşırı Sıkı `real_margin = 0.85` (Domain Over-tightening):**
   * Hiperkürede $\cos\theta \ge 0.85 \implies \theta \le 31.8^\circ$ demektir.
   * Eğitimde yalnızca FF++ `youtube` gerçekleri bulunduğu için, tüm `youtube` gerçeklerini $31.8^\circ$'lik çok dar bir koniye sıkıştırmak; farklı kamera/ışık dağılımına sahip **`actors` (DFD)** ve **`Celeb-real`** gerçeklerinin bu koninin dışına düşüp "sahte" tarafına itilmesine yol açar.
   * `real_margin: 0.85 → 0.65` ($\theta \le 49.5^\circ$) gevşetmesi + `lambda_ccm: 0.50 → 0.15` (ilk 3 epoch doğrusal warmup) gerçek sınıf içi doğal çeşitliliği (ten rengi, stüdyo vs. YouTube aydınlatması) korur.
3. **Checkpoint Seçim Dengesi:** Faz 1'de `best` model Epoch 8'den (`Val Video-AUC=0.9873`, `PixDice=0.8139`) seçilirken Epoch 14'te `PixDice=0.8730` görülmüştür. İsteğe bağlı olarak `best_loc_phdnet_full.pt` ayrı kaydedilerek veya ikincil doğrulama takibiyle sınıflandırma/lokalizasyon ödünleşimi net ölçülür.

```mermaid
flowchart LR
    GAP["pooled (B, 352)"] --> NECK["shared_neck<br/>Linear 352->256 + BN + SiLU"]
    NECK --> CLS["classifier<br/>Dropout -> 256->128->1 (logits)"]
    NECK --> MLP["[YENİ] 2-Katmanlı MLP Projektör<br/>256->256 + BN + SiLU -> 128"]
    MLP --> L2["L2-Normalize -> z_ccm in S^127"]
    L2 --> LOSS["L_CCM (lambda=0.15, 3-ep warmup<br/>real_margin=0.65, margin=0.15)"]
```

---

### Eksen 5: `DFSC` Sıfır-Başlangıçlı Kalıntı Çapraz Kapı (`src/phasefreq_net.py`)

#### Teorik Gerekçe
Mevcut `DynamicFreqSpatialCalibration` (`dfsc_28`, `dfsc_14`) modülü:
* `no_dfsc` modunda doğrudan `out_proj(f_spatial + freq_proj)` yaparken, `full` modunda `concat([cal_spat, cal_freq])` üzerine ağır bir `1×1 → DW3×3 → 1×1` bloğu ekler (`~210K` ekstra parametre) ve faz/frekans sinyallerini başlangıçtan itibaren karıştırır.
* **Sıfır-Başlangıçlı Kalıntı Kapı (*Zero-Initialized Residual Cross-Gating* — ControlNet / Flamingo ilkesi):**
  $$\mathbf{F}_{\text{base}} = \operatorname{Proj}(\mathbf{S} + \mathbf{F}_{\text{freq}})$$
  $$\mathbf{F}_{\text{out}} = \mathbf{F}_{\text{base}} + \operatorname{Proj}\!\Big(\gamma_s \cdot \big(\mathbf{S} \odot \sigma(g_{f\to s}(\mathbf{F}_{\text{freq}}))\big) + \gamma_f \cdot \big(\mathbf{F}_{\text{freq}} \odot \sigma(g_{s\to f}(\mathbf{S}))\big)\Big)$$
  Burada $\gamma_s, \gamma_f \in \mathbb{R}$ (veya kanal vektörü) **`0.0` ile başlatılır**.
* **Avantajları:**
  1. Eğitim başında ($t=0$) ağ matematiksel olarak **`no_dfsc` kararlılığında** başlar; rastgele başlatılmış çapraz kapı gürültüsü ön-eğitimli `EdgeNeXt` özelliklerini bozmaz.
  2. Ağ gerçekten ihtiyaç duyduğu ölçek ve kanallarda $\gamma_s, \gamma_f$'yi kademeli açar.
  3. Ağır `concat(2C) -> DWConv` bloğu yerine paylaşımlı projeksiyonla **~180–195K parametre tasarrufu** sağlar (böylece Eksen 3 + Eksen 4 eklemelerine rağmen toplam parametre **`~1.68M`** bandına düşer!).

---

### Eksen 6: Hafif Maske-Karar Hizalaması (`Seçenek B` — Güvenli Tasarım & Kritik Eleştiri)

`docs/phdnet_xai_arastirma_ve_tasarim_raporu.md` içinde **Seçenek B** olarak önerilen *Phase-Harmonic Dual Attribution (PHDA)* + $\mathcal{L}_{\text{align}}$ mekanizmasının teorik ve pratik analizi aşağıdadır:

#### 1. Raporun Önerisindeki Tehlikeli Kısım (Uygulanmamalı)
Rapordaki denklem (`L264`):
$$\mathcal{L}_{\text{align}} = 1 - \cos(\hat{M}, \operatorname{sg}(A_{\text{PHDA}}^{\uparrow})) + \beta_{\text{del}} \cdot \sigma\!\left(y_{\text{logit}}(\mathbf{x} \odot (1 - \hat{M}))\right)$$
iki ciddi sorun taşır:
* **Siyah Maskeleme Artefaktı:** $\mathbf{x} \odot (1 - \hat{M})$ görüntüyü `0` ile çarparak keskin yapay kenarlar üretir; `QPC` ve `BlockDCT8x8` bu yapay kenarlara yüksek tepki verip sahte skoru artırabilir veya modeli $\hat{M} \to 1$ (tüm yüzü karartma) kısa yoluna itebilir.
* **2× Maliyet:** Eğitimdeki her batch'te tüm ağdan (QPC FFT + DCT + EdgeNeXt) ikinci bir tam ileri/geri geçiş gerektirir (**epoch süresi `~17 dk → ~33 dk`**).

#### 2. Güvenli ve Sıfır-Ek-Maliyetli Alternatif (*Özellik-Düzeyi PHDA Hizalaması*)
* `DFSC` içinde zaten üretilen uzamsal/frekans aktivasyonlarının (veya sınıf logitine göre **tek hafif ara gradyan** / kanal-normlu enerji haritasının) $28\times 28$ veya $14\times 14$ çözünürlükteki haritası $A_{\text{PHDA}}$ çıkarılır.
* Yalnızca **resmi maskesi olmayan sahte örneklerde (`FaceSwap`, `NeuralTextures`)** — ikinci bir görüntü geçişi yapmadan! — `LocalizationHead` çıkışının aşağı-örneklenmiş olasılığı $\hat{M}_{\downarrow}$ ile sınıflandırıcının baktığı bölge $\operatorname{sg}(A_{\text{PHDA}})$ arasında yumuşak kosinüs hizalaması ($\lambda_{\text{align}} \approx 0.05\text{–}0.10$) uygulanabilir:
  $$\mathcal{L}_{\text{align}}^{\text{safe}} = \mathbb{I}[y=1 \land \neg\text{has\_mask}] \cdot \left(1 - \cos\!\left(\operatorname{AvgPool}(\sigma(\text{mask\_logits})),\; \operatorname{sg}(\tilde{A}_{\text{PHDA}})\right)\right)$$
* Böylece `FaceSwap` ve `NeuralTextures` örnekleri de `LocalizationHead`'e zayıf nedensel yönlendirme verirken, gerçek yüzlerde ve maskeli (`DF`, `F2F`, `SBI`) örneklerde sıfır bozulma yaşanır. *(Bu fikrin gerçekten katkı verip vermediği ayrıca Gemini 4 Carbon araştırma ajanı tarafından derinlemesine analiz edilmektedir.)*

---

## 3. Uçtan Uca Faz 2 Önerilen Mimari Şeması

```mermaid
flowchart TD
    IN["Girdi: Ham RGB [0, 1] (B, 3, 224, 224)<br/>Eğitimde: %50 Gerçek / %25 Fake / %25 Landmark-SBI"]
    QPC["QuaternionPhaseCongruency (QPC)<br/>(B, 3, 224, 224)"]
    DCT["BlockDCT8x8 + HER<br/>(B, 3, 28, 28, 8, 8)"]

    S56["EdgeNeXt-XS (out_indices=0,1,2)<br/>s_56 -> PhaseAttentionGate -> s_56_gated (32, 56, 56)"]
    S28["stages_1: s_28 (64, 28, 28)"]
    S14["stages_2: s_14 (100, 14, 14)"]
    LFG["LearnableFreqGate<br/>f_28 (96, 28, 28), f_14 (160, 14, 14)"]

    DF28["[FAZ 2] Kalıntı DFSC-28 (gamma=0 init)<br/>fused_28 (160, 28, 28)"]
    DF14["[FAZ 2] Kalıntı DFSC-14 (gamma=0 init) + bridge<br/>fused_14 (352, 14, 14)"]

    NECK["GAP -> shared_neck (352 -> 256)"]
    CLS["classifier (256 -> 128 -> 1)<br/>logits"]
    MLP["[FAZ 2] 2-Katmanlı MLP Projektör<br/>256 -> 256 -> 128 (z_ccm, real_margin=0.65)"]
    LOC["[FAZ 2] LocalizationHead (14 + 28 + s_56_gated skip)<br/>mask_logits (224x224)"]
    XAI["[OPSİYONEL] Güvenli PHDA Hizalaması<br/>(Yalnızca maskesiz sahtelerde)"]

    IN --> QPC & DCT & S56
    QPC --> S56 --> S28 --> S14
    DCT --> LFG
    S28 & LFG --> DF28
    S14 & LFG & DF28 --> DF14
    DF14 --> NECK --> CLS & MLP
    DF14 & DF28 & S56 --> LOC
    DF14 -. cal_spat / cal_freq .-> XAI -. zayıf hizalama .-> LOC
```

---

## 4. Parametre, Hız Bütçesi ve Önerilen Ablasyon Matrisi

| Yapılandırma | Aktif Parametre | Hedef FF++ `c23/c40` V-AUC | Hedef P2 (`FS-sh` / `DFD` `c23`) | Hedef `Celeb-DF v2` V-AUC | Hedef Test `PixDice` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Faz 1 Baz Çizgi (Mevcut)** | `1.854M` | `0.9951 / 0.9863` | `0.7758 / 0.7232` *(karışık)* | `0.8719` | `0.7978` *(Val `0.8730`)* |
| **Faz 2A:** `LocHead 56×56` + `MLP-CCM` + `Kalıntı DFSC` | **`~1.68M`** | `≥ 0.995 / 0.987` | `~0.80–0.83 / ~0.76–0.80` | `~0.885–0.90` | **`~0.86–0.89`** |
| **Faz 2B (+ Landmark-SBI):** Faz 2A + Yüz-İçi SBI | **`~1.68M`** | `≥ 0.995 / 0.987` | **`~0.84–0.88 / ~0.82–0.87`** | **`~0.90–0.92`** | **`~0.87–0.90`** |

> [!TIP]
> Bu doküman mimari ve teorik tasarım şablonudur. Somut kod değişikliklerine geçmeden önce **Gemini 4 Carbon** araştırma ajanının üreteceği [phdnet_carbon_genelleme_ve_maske_raporu.md](file:///d:/phd-net/docs/phdnet_carbon_genelleme_ve_maske_raporu.md) raporuyla çapraz doğrulama yapılarak Faz 2 uygulama sırası kesinleştirilecektir.
