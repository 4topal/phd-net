# PHD-Net (Phase-Harmonic Discrepancy Network): Teknik ve Teorik Proje Özeti Raporu

> **Amaç ve Bağlam:** Bu doküman, **PHD-Net** (*Phase-Harmonic Discrepancy Network*) derin sahtecilik (deepfake) tespit ve adli lokalizasyon projesinin kaynak kodları, matematiksel formülasyonları, eğitim/değerlendirme protokolleri ve deneysel çıktıları incelenerek **Gemini Notebook / NotebookLM** bilgi tabanına referans olması amacıyla hazırlanmıştır. Metin boyunca akademik literatür taramalarıyla (literature survey) doğrudan çapraz eşleştirme yapılabilmesi için Türkçe açıklamaların yanında standart İngilizce makine öğrenmesi ve görüntü adli bilişimi (image forensics) terimleri parantez içinde verilmiştir.

---

## 1. Yönetici Özeti ve Araştırma Konumlandırması (Executive Summary & Research Positioning)

**PHD-Net** (`src/phasefreq_net.py`, model sürümü: **`phdnet_2.3`**, hazır ağırlık: `weights/phdnet.pt`), yüz manipülasyonu (deepfake) içeren görüntü ve videolarda hem **ikili sahtecilik tespitini** (*binary deepfake detection*) hem de **piksel düzeyinde adli manipülasyon yerelleştirmesini** (*pixel-level forensic localization*) tek bir birleşik mimaride gerçekleştiren, hafif (**1,505,559 / ~1.51M parametre**) ve sıkıştırma-dayanıklı (compression-robust) bir iki-dallı sinir ağıdır.

Mevcut derin sahtecilik tespit yaklaşımlarının büyük bölümü iki temel darboğazla karşılaşmaktadır:
1. **Ağır Video Sıkıştırmaya Kırılganlık (*Compression Fragility*):** H.264 gibi kayıplı kodekler (özellikle düşük bit hızlı `c40` seviyesi), 8×8 blok DCT kuantizasyonu yoluyla yüksek frekanslı sentetik yapaylıkları (*high-frequency artifacts*) baskılar; bu durum yalnızca ham yüksek frekans spektrumuna veya RGB doku kalıntılarına dayanan modellerde ciddi performans düşüşüne yol açar.
2. **Sınırlı Genelleme ve Açıklanabilirlik Eksikliği (*Limited Cross-Manipulation / Cross-Dataset Generalization & Explainability*):** Eğitim sırasında görülmeyen manipülasyon algoritmalarına (ör. `FaceShifter`, `DeepFakeDetection`) veya farklı veri kümelerine (ör. `Celeb-DF v2`) aktarımda modeller aşırı uyum (overfitting) gösterir ve kararların yüzün gerçekten manipüle edilmiş sınırlarından mı yoksa arka plan/sıkıştırma kestirmelerinden (*shortcuts*) mi kaynaklandığı şeffaf biçimde doğrulanamaz.

PHD-Net bu sorunlara dört temel teorik ve mühendislik katkısıyla yanıt verir:
- **Kuaterniyon Faz Uyumu (*Quaternion Phase Congruency — QPC*):** Kovesi (1999/2003) 2B analitik Log-Gabor kuadratür analizini Ell & Sangwine (2007) dik saf kuaterniyon renk uzayıyla birleştirerek parlaklık değişiminden bağımsız (*illumination/contrast invariant*), izolüminant tekillikten arındırılmış ve eksenel kromatik faz dispersiyonunu yakalayan 3 kanallı faz haritası üretir.
- **Harmonik Enerji Oranı (*Harmonic Energy Ratio — HER*) ve Öğrenilebilir Frekans Kapısı (*Learnable Frequency Gate — LFG*):** 8×8 blok DCT-II uzayında orta frekans enerjisinin düşük frekans enerjisine log-stabilize oranını ($\text{HER}$) ve eğitim sırasında spektral düzenlileştirme sağlayan *AC FreqDrop* mekanizmasını kullanır.
- **Dinamik Frekans-Uzamsal Kalibrasyon (*Dynamic Frequency-Spatial Calibration — DFSC*) ve Çapraz Manipülasyon Kontrastif Kaybı ($L_{\text{CCM}}$):** Uzamsal ve harmonik dalları sıfır-ilklendirmeli çift yönlü artık kapılarla birleştirir; gerçek yüzleri tek bir 0B noktaya çökertmeden birim hiperküre ($S^{d-1}$) üzerinde bir başlık (*hyperspherical cap*) içinde toplayarak sahte sınıflardan ayırır.
- **İki Aşamalı Eğitim (*Two-Stage Training*) + Anatomik-Spektral SBI (*Self-Blended Images*):** Aşama 1'de ortak sınıflandırma-lokalizasyon-kontrastif eğitim, Aşama 2'de ise sınıflandırma omurgası dondurularak sıfır sınıflandırma sapması (*zero classification drift*) ile piksel lokalizasyon başlığının ince ayarı yapılır.

### Temel Performans ve Verimlilik Özeti (`phdnet_2.3`)

| Metrik / Protokol | PHD-Net (`phdnet_2.3`, Staged) | Kaynak / Not |
|---|---|---|
| **Parametre Sayısı** | **1,505,559** (~1.51M) | `src/phasefreq_net.py` / `weights/phdnet.pt` |
| **Çıkarım Hızı (Maskesiz / Maskeli)** | **7.33 ms (136.4 FPS)** / **7.36 ms (135.9 FPS)** | `evaluation_report_staged_full.json` (RTX 5080 Laptop GPU, Batch=1, 224×224) |
| **Protokol 1: FF++ Birleşik (`c23 + c40`) Video-AUC / EER** | **0.9783** / **0.0714** | `evaluation_report_staged_full.json` |
| **Protokol 1: FF++ `c23` Video-AUC / EER** | **0.9857** / **0.0435** | `evaluation_report_staged_full.json` |
| **Protokol 1: FF++ `c40` Video-AUC / EER** | **0.9690** / **0.0929** | `evaluation_report_staged_full.json` |
| **Protokol 1: Piksel Yerelleştirme (Dice / IoU)** | **0.8783** / **0.8083** | Kör merkez maskesi alt-sınırını (`0.8691` Dice) aşar |
| **Protokol 2: Görülmemiş `FaceShifter` Video-AUC (`c23`/`c40`)** | **0.7901** (0.8022 / 0.8078) | `evaluation_report_staged_full.json` |
| **Protokol 2: Görülmemiş `DeepFakeDetection` Video-AUC (Zero-Shot Dice)** | **0.7330** (`c23`: **0.8076**, Dice: **0.5504**) | `evaluation_report_staged_full.json` |
| **Protokol 3: `Celeb-DF v2` Alt Kümesi Video-AUC / Kare-AUC** | **0.8934** / **0.8393** *(resmi olmayan alt küme: `YouTube-real` hariç)* | `evaluation_report_staged_full.json` |

---

## 2. Teorik Temeller ve Matematiksel Formülasyonlar (Theoretical Foundations & Mathematical Formulations)

### 2.1. Kuaterniyon Faz Uyumu (*Quaternion Phase Congruency — QPC*)

Kaynak modül: `src/phase_congruency.py` (`MonochromePhaseCongruency`, `QuaternionPhaseCongruency`, `PhaseAttentionGate`).

Klasik gradyan tabanlı kenar/sınır dedektörleri (ör. Sobel, Canny) görüntü parlaklık ve kontrast ölçeğine duyarlıdır. Kovesi (1999, 2003), insan görsel sisteminin kenar ve yapısal süreksizlikleri Fourier bileşenlerinin **fazlarının uzamsal olarak hizalandığı** (*phase congruency*) noktalarda algıladığını göstermiştir. PHD-Net'te 2B FFT uzayında kaydırılmamış koordinatlar üzerinde **4 ölçek** ($n_{\text{scales}} = 4$) ve **6 yönelim** ($n_{\text{orientations}} = 6$) içeren tek taraflı analitik **Log-Gabor kuadratür filtre bankası** (`_build_log_gabor_bank`) kurulur:
- Minimum dalga boyu: $\lambda_{\min} = 3.0$, ölçek çarpanı: $\text{mult} = 2.1$, radyal bant genişliği: $\sigma / f_0 = 0.55$, açısal örtüşme: $\Delta\theta / \sigma_\theta = 1.2$.
- Köşe örtüşmesini (*aliasing*) bastırmak için Kovesi Butterworth alçak-geçiren filtresi uygulanır:
  $$H_{\text{LP}}(r) = \frac{1}{1 + (r / r_c)^{2p}}, \quad r_c = 0.45,\; p = 15$$
- Her ölçek $s$ ve yönelim $o$ için elde edilen karmaşık IFFT tepkisinin gerçel kısmı çift-simetrik (*even*, $e_{s,o}$) ve sanal kısmı tek-simetrik (*odd / Hilbert quadrature*, $o_{s,o}$) yanıtı verir; yerel genlik $A_{s,o} = \sqrt{e_{s,o}^2 + o_{s,o}^2 + \epsilon^2}$ ($\epsilon = 10^{-4}$) biçiminde hesaplanır.
- **Hızlı Rayleigh Medyan Gürültü Kestirimi:** En ince ölçekteki ($s = 0$) genlik haritası `stride=2` uzamsal alt-örneklemeyle (GPU sıralama yükünü 4× azaltmak için) örneklenerek medyan $m_0$ bulunur; $\tau = m_0 / \sqrt{\ln 4}$ ve geometrik seri toplamıyla toplam gürültü eşiği $T_o = \mu_n + k_{\text{noise}} \sigma_n$ ($k_{\text{noise}} = 2.0$) hesaplanır.
- **Frekans Yayılım Ağırlığı (*Frequency Spread Weight*):**
  $$W_o = \frac{1}{1 + \exp\left(\text{gain} \cdot \left(\text{cut\_off} - \frac{\sum_s A_{s,o} / (\max_s A_{s,o} + \epsilon) - 1}{n_{\text{scales}} - 1}\right)\right)}, \quad \text{cut\_off}=0.5,\; \text{gain}=10.0$$
- **Kovesi Faz Sapma Enerjisi:** Ortalama faz doğrultusu $(\bar{e}_o, \bar{o}_o)$ üzerinden
  $$E_o = \sum_s \left[ (e_{s,o}\bar{e}_o + o_{s,o}\bar{o}_o) - |e_{s,o}\bar{o}_o - o_{s,o}\bar{e}_o| \right]$$

#### Monokrom PC Kısıtlarının Giderilmesi ve Dik Kuaterniyon Uzayı

Standart monokrom faz uyumu renkli kanallar arası uyumsuzluğu göremez. Saf hiperkompleks kuaterniyon görüntü alanı $q(x,y) = R(x,y)i + G(x,y)j + B(x,y)k$ (Ell & Sangwine, 2007) akromatik gri eksen $\mu = (i+j+k)/\sqrt{3}$ etrafında **Parseval enerjisi korunumlu dik (orthonormal) $\{L, C_1, C_2\}$ alt-uzayına** dönüştürülür:
$$L = \frac{R + G + B}{\sqrt{3}}, \qquad C_1 = \frac{R - G}{\sqrt{2}}, \qquad C_2 = \frac{R + G - 2B}{\sqrt{6}}$$

Bu temsil üzerinde tek bir 2B FFT/IFFT geçişiyle üretilen 3 kanallı **QPC tensörü** $\mathbf{Q} \in [0, 1]^{B \times 3 \times H \times W}$, klasik renkli faz uyumunda görülen üç matematiksel kusuru çözer:

1. **Kanal 0 — Birleşik Kuaterniyon Faz Uyumu (`qpc_joint`):**
   $$\text{QPC}_{\text{joint}} = \frac{\sum_o W_{\text{joint}, o} \sqrt{\sum_{c \in \{L, C_1, C_2\}} \text{ReLU}(E_{c,o} - T_{c,o})^2}}{\sum_{s,o} \sqrt{A_{L,s,o}^2 + A_{C_1,s,o}^2 + A_{C_2,s,o}^2} + \epsilon}$$
   Paydada yalnızca parlaklık genliği ($A_{\text{lum}}$) yerine tam kuaterniyon normu kullanıldığından, parlaklığın sabit kaldığı renk sınırlarında (*isoluminant boundaries*) $0/0$ tekilliği ortadan kalkar.
2. **Kanal 1 — 2B Krominans Düzlemi Faz Uyumu (`qpc_chrom`):**
   $$\text{QPC}_{\text{chrom}} = \frac{\sum_o W_{\text{chrom}, o} \sqrt{\text{ReLU}(E_{C_1,o} - T_{C_1,o})^2 + \text{ReLU}(E_{C_2,o} - T_{C_2,o})^2}}{\sum_{s,o} \sqrt{A_{C_1,s,o}^2 + A_{C_2,s,o}^2} + \epsilon}$$
   $\{C_1, C_2\}$ düzleminde dönel-değişmez (*rotation-invariant*) Öklid normu kullanıldığı için $C_1 + C_2$ skaler toplamının birbirini götürdüğü renk yönelimlerine karşı körlük yaşanmaz.
3. **Kanal 2 — Cebirsel Çift-Açı Eksenel Kromatik Faz Dispersiyonu (`delta_phi_chrom`):**
   Dik dönüşümün transpozuyla (sıfır ek FFT maliyetiyle) R, G, B kuadratür tepkileri $(e_c, o_c)$ geri elde edilir ve kanal enerjisi $E_c = e_c^2 + o_c^2 + \epsilon^2$ üzerinden $\phi \to \phi + \pi$ altında tam değişmez **çift-açı birim fazörleri** hesaplanır:
   $$\cos(2\phi_c) = \frac{e_c^2 - o_c^2}{E_c}, \qquad \sin(2\phi_c) = \frac{2 e_c o_c}{E_c}$$
   Genlik ağırlıkları $w_c = \sqrt{E_c} / (\sum_{c'} \sqrt{E_{c'}} + \epsilon)$ ile ortalama vektör uzunluğu bulunur:
   $$D_{\text{axial}} = 1 - \sqrt{\left(\sum_c w_c \cos 2\phi_c\right)^2 + \left(\sum_c w_c \sin 2\phi_c\right)^2}$$
   Ardından krominans enerji kapısı $g_{\text{chrom}} = A_{\text{chrom}} / (A_q + 0.05)$ ile ağırlıklandırılarak ölçek ve yönelimler üzerinden toplanır. Çift-açı formülasyonu sayesinde doğal 180° zıt polariteli kenarlarda (ör. kırmızıdan yeşile keskin ama hizalı geçişlerde) yanlış alarm üretilmez; buna karşılık yüz harmanlama (blending) ve renk-kaymalı (chromatic aberration / misalignment) sentetik sınırlar yüksek duyarlılıkla yakalanır.

---

### 2.2. 8×8 Blok DCT-II, Harmonik Enerji Oranı (*HER*) ve Öğrenilebilir Frekans Kapısı (*LFG*)

Kaynak modül: `src/learnable_freq_gate.py` (`BlockDCT8x8`, `build_dct_band_masks`, `HarmonicEnergyRatio`, `LearnableFreqGate`).

Giriş RGB görüntüsü ($[0, 1]$ aralığında, **ImageNet normalizasyonu uygulanmadan**), JPEG ve H.264 bloklama ızgarasıyla uyumlu olacak biçimde örtüşmeyen 8×8 bloklara ayrılır ve ortonormal 2B DCT-II matrisi $D$ ile dönüştürülür:
$$\text{DCT}(u, v) = \sum_{x=0}^{7}\sum_{y=0}^{7} D_{u,x} \, I(x,y) \, D_{v,y}$$
224×224 boyutlu bir yüz görüntüsü tam olarak $28 \times 28$ adet 8×8 DCT bloğuna bölünür.

Manhattan frekans indeksi $k = u + v \in [0, 14]$ üzerinden üç ayrık frekans bandı tanımlanır (`include_dc=False`, yani $(0,0)$ DC bileşeni hariç tutulur):
- **Düşük Frekans Bandı ($\Omega_{\text{low}}$):** $1 \le u + v \le 3$ (9 katsayı)
- **Orta Frekans Bandı ($\Omega_{\text{mid}}$):** $4 \le u + v \le 8$ (35 katsayı)
- **Yüksek Frekans Bandı ($\Omega_{\text{high}}$):** $9 \le u + v \le 14$ (19 katsayı)

Blok bazlı ve görüntü bazlı bant enerjileri $E_{\text{band}} = \sum_{(u,v) \in \Omega_{\text{band}}} |\text{DCT}(u,v)|$ üzerinden **Harmonik Enerji Oranı (*HER*)** log-stabilize fark biçiminde tanımlanır:
$$\text{HER}(i, j) = \log(1 + E_{\text{mid}}(i, j)) - \log(1 + E_{\text{low}}(i, j)) \approx \log\left(\frac{1 + E_{\text{mid}}}{1 + E_{\text{low}}}\right)$$
Benzer şekilde yüksek-düşük oranı `high_to_low` $= \log(1 + E_{\text{high}}) - \log(1 + E_{\text{low}})$ olarak hesaplanır.

**Teorik Gerekçe:** H.264 gibi kayıplı sıkıştırma algoritmaları öncelikle yüksek frekans bandındaki ($\Omega_{\text{high}}$) katsayıları sıfıra kuantize eder. Buna karşın $\Omega_{\text{mid}}$ bandındaki enerjinin yapısal aydınlatma/düşük frekans enerjisine ($\Omega_{\text{low}}$) göre bağıl oranı, sıkıştırma şiddeti (CRF) arttığında mutlak yüksek frekans enerjisine kıyasla çok daha kararlı kalır ve gerçek vs. sahte yüz dokusu arasındaki harmonik uyumsuzluğu taşır.

#### Öğrenilebilir Frekans Kapısı (*LFG*) ve *AC FreqDrop*
1. **Parametrik Frekans Kapıları:** Her RGB kanalı ($c \in \{0,1,2\}$) ve her 8×8 frekans konumu $(u, v)$ için öğrenilebilir katsayı kapısı $G_{\text{freq}} = 2\,\sigma(\theta_{\text{logits}}) \in (0, 2)^{3 \times 8 \times 8}$ ile bant ölçekleme çarpanı $s_{\text{band}} = \min(\text{softplus}(\beta_{\text{band}}), 2.0) \in (0, 2]^{3 \times 3}$ çarpılarak $\log(1 + |\text{DCT}|)$ tensörüne uygulanır.
2. **AC FreqDrop ($p = 0.20$):** Eğitim sırasında $u + v \ge 2$ olan AC frekans katsayıları her örnek için bağımsız olarak $p = 0.20$ olasılıkla düşürülüp $1/(1-p)$ ile yeniden ölçeklenir (inverted dropout). Bu, modelin tek bir frekans katsayısına aşırı güvenmesini engeller ve sıkıştırma altında frekans kaybına dayanıklılık kazandırır.
3. **Bant Yığını ve HER Uzamsal Kapısı:** Kapılanmış $3 \times 64 = 192$ DCT kanalı ile $3 \times 5 = 15$ bant istatistiği kanalı (`her_map`, `high_to_low`, $\log(1+E_{\text{low}})$, $\log(1+E_{\text{mid}})$, $\log(1+E_{\text{high}})$) birleştirilerek 207 kanallı tensör `28×28×96` boyutuna projekte edilir (`proj_28`). Ardından `her_map` ve `high_to_low` haritalarından üretilen uzamsal kapı (`her_spatial_gate`) ile modüle edilir:
   $$F_{28} = \text{SiLU}\left(F_{28}^{\text{base}} \odot \left(1 + \sigma(\text{ConvGate}([\text{HER}, \text{H2L}]))\right)\right)$$
   Son olarak stride-2 derinlemesine ayrılabilir evrişim (`down_14`) ile `14×14×160` frekans özniteliği ($F_{14}$) üretilir.

---

### 2.3. Dinamik Frekans-Uzamsal Kalibrasyon (*Dynamic Frequency-Spatial Calibration — DFSC*)

Kaynak modül: `src/phasefreq_net.py` (`DynamicFreqSpatialCalibration`).

Uzamsal öznitelikler ($F_s \in \mathbb{R}^{B \times C_s \times H \times W}$) ile frekans öznitelikleri ($F_f \in \mathbb{R}^{B \times C_f \times H \times W}$) önce $1\times 1$ evrişimle aynı kanal boyutuna ($F_f' \in \mathbb{R}^{B \times C_s \times H \times W}$) hizalanır. Ardından sıfır-ilklendirmeli ($\gamma_s = \mathbf{0}, \gamma_f = \mathbf{0}$) **çift yönlü çapraz kapılama** uygulanır:
- **Uzamsal $\to$ Frekans Kanal Kapısı (`s_to_f_gate`):** Global ortalama havuzlama + darboğaz MLP ($C_s \to C_s/4 \to C_s$) + Sigmoid; hangi frekans kanallarının vurgulanacağını belirler.
- **Frekans $\to$ Uzamsal Mekânsal Kapı (`f_to_s_gate`):** $3\times 3$ evrişim ($C_s \to 1$) + Sigmoid; frekans anomalisinin görüldüğü uzamsal bölgeleri vurgular.

Füzyon denklemi:
$$h = F_s + F_f' + \gamma_s \odot \Big(F_s \odot \big(G_{f \to s}(F_f') - 0.5\big)\Big) + \gamma_f \odot \Big(F_f' \odot \big(G_{s \to f}(F_s) - 0.5\big)\Big)$$
Çıkış, $1\times 1$ projeksiyon + $3\times 3$ derinlemesine ayrılabilir evrişim (`out_proj`) ile hedef boyuta (`28×28` ölçeğinde `160`, `14×14` ölçeğinde `352`) aktarılır. Başlangıçta $\gamma_s = \gamma_f = 0$ olması, ön eğitimli uzamsal omurganın eğitim başında bozulmadan doğrudan toplama (*identity-safe residual*) ile kararlı ısınmasını sağlar.

---

## 3. Mimari Tasarım ve Veri Akışı (Architecture & Dataflow)

PHD-Net, giriş olarak $224 \times 224$ boyutunda $[0, 1]$ aralığında ham RGB tensörü alır. **Kritik Tasarım İlkesi:** ImageNet ortalama/standart sapma normalizasyonu *yalnızca* `spatial_backbone` öncesinde uygulanır; `QuaternionPhaseCongruency`, `BlockDCT8x8` ve `ClassicalFrequencyExtractor` fiziksel/spektral doğruluk için normalize edilmemiş $[0, 1]$ RGB tensörünü işler.

```mermaid
flowchart TD
    RGB["Girdi RGB (B, 3, 224, 224) in [0, 1]"] --> NORM["ImageNet Norm (sadece Dal 1)"]
    RGB --> QPC["QuaternionPhaseCongruency (L, C1, C2 -> 3 kanal)"]
    RGB --> DCT["BlockDCT8x8 (28x28 blok, 8x8 katsayi)"]

    NORM --> STEM["EdgeNeXt-XS stem_0 + stem_1 + stages_0 -> s_56 (32 ch, 56x56)"]
    QPC -->|"MaxPool2d tepe-koruyucu"| PAG["PhaseAttentionGate (56x56)"]
    STEM --> PAG
    PAG -->|"s_56_gated"| ST1["EdgeNeXt-XS stages_1 -> s_28 (64 ch, 28x28)"]
    ST1 --> ST2["EdgeNeXt-XS stages_2 -> s_14 (100 ch, 14x14)"]

    DCT --> HER["HarmonicEnergyRatio (HER + bant enerjileri)"]
    DCT --> LFG["LearnableFreqGate + AC FreqDrop (p=0.20)"]
    HER --> LFG
    LFG -->|"f_28 (96 ch, 28x28)"| DFSC28["DFSC_28 (Cross-Gating -> 160 ch)"]
    ST1 --> DFSC28
    LFG -->|"f_14 (160 ch, 14x14)"| DFSC14["DFSC_14 (Cross-Gating -> 352 ch)"]
    ST2 --> DFSC14

    DFSC28 -->|"fused_28 (160 ch)"| BRIDGE["bridge_28_to_14 (Stride-2 DWConv + PWConv -> 352 ch)"]
    BRIDGE --> ADD14(("+"))
    DFSC14 --> ADD14
    ADD14 -->|"fused_14 (352 ch, 14x14)"| GAP["AdaptiveAvgPool2d(1) -> pooled (352)"]

    GAP --> NECK["shared_neck (352 -> 256, BN + SiLU)"]
    NECK --> CLS["classifier (Dropout 0.2 -> 128 -> 1 logit)"]
    NECK --> CCM["contrastive_head (256 -> 128, L2-Norm S^127)"]

    ADD14 --> LOC["LocalizationHead FPN (14->28->56->112)"]
    DFSC28 -->|"skip_28"| LOC
    PAG -->|"skip_56"| LOC
    QPC -->|"edge_guide (112x112)"| LOC
    LOC --> MASK["mask_logits (B, 1, 224, 224)"]
```

### Temel Mimari Bileşenler ve Boyut Dökümü

1. **Dal 1 — Uzamsal-Faz Kolu (*Spatial-Phase Branch*):**
   - `timm` üzerinden ön eğitimli **EdgeNeXt-XS** (`edgenext_xs` / `edgenext_x_small`, `features_only=True, out_indices=(0, 1, 2)`). Aşamalar ardışık çalıştırılır (`stem_0 -> stem_1 -> stages_0 -> PhaseAttentionGate -> stages_1 -> stages_2`); böylece `56×56` (`32` kanal) aşamasında uygulanan faz dikkat kapısı ($F_{\text{out}} = F_s \odot (1 + \alpha \cdot \sigma(\text{ConvGate}(\text{MaxPool}(\text{QPC})))$), $\alpha$ öğrenilebilir skaler, başlangıç `1.0`) sonraki `28×28` (`64` kanal) ve `14×14` (`100` kanal) aşamalarını doğrudan modüle eder.
   - `PhaseAttentionGate` içinde bilinear enterpolasyon yerine **tepe-koruyucu `F.max_pool2d`** (`stride=2`) kullanılır; böylece 1 piksellik ince faz uyumu sırtları alt-örneklemede sönümlenmez.
2. **Dal 2 — Sıkıştırma-İnvaryant Harmonik Kol (*Harmonic Branch*):**
   - `BlockDCT8x8` $\to$ `HarmonicEnergyRatio` $\to$ `LearnableFreqGate` (`f_28`: 96 kanal, `f_14`: 160 kanal).
3. **Hiyerarşik Füzyon ve Köprü:**
   - `dfsc_28`: `(64, 96) -> 160` (`28×28`).
   - `bridge_28_to_14`: `Stride-2 3×3 DWConv (160) + 1×1 PWConv (160 -> 352)`, `fused_28` bilgisini `fused_14` üzerine taşır.
   - `dfsc_14`: `(100, 160) -> 352` (`14×14`).
4. **Çok Görevli Başlıklar (*Multi-Task Heads*):**
   - **Sınıflandırma ve Kontrastif Başlık:** `pooled (352)` $\to$ `shared_neck (256)` $\to$ `classifier (1 logit)` ve `contrastive_head` (L2-normalize $z_{\text{CCM}} \in \mathbb{R}^{128}$).
   - **Adli Lokalizasyon Başlığı (`LocalizationHead`):** Hafif derinlemesine ayrılabilir FPN çözücü (`14×14 [352] -> 28×28 [+skip 160] -> 56×56 [+skip 32] -> 112×112 [24]`). `112×112` aşamasında 3 kanallı QPC haritası (`adaptive_max_pool2d`) üzerinden öğrenilen `edge_guide` kapısı (`feat_112 * (1 + sigmoid(Conv(QPC_112)))`) sınır keskinliğini artırır ve bilineer yükseltme ile `224×224` maske logiti üretir. `compute_mask=False` seçildiğinde çıkarımda atlanabilir.

### Mimari Karşılaştırma ve Referans Modeller

| Model / Varyant | Parametre Sayısı | Açıklama |
|---|---|---|
| **PHD-Net (`full` / `phdnet_2.3`)** | **1,505,559** (`1.51M`) | EdgeNeXt-XS (ilk 3 aşama) + QPC + LFG + kalıntı DFSC + DW-FPN LocalizationHead |
| **Meso-4 (`src/mesonet.py`)** | **24,137** (224×224) / **27,977** (256×256) | Afchar et al. (WIFS 2018) mesoskopik 4-katmanlı CNN baseline |
| **Klasik Frekans (`classical_freq`)** | `ClassicalFrequencyExtractor` (öğrenilmez 91-B) + lineer projeksiyon | Durall et al. (CVPR 2020) 64-bin azimutal FFT profili + Frank et al. (ICML 2020) 27-boyutlu 8×8 DCT istatistiği |

---

## 4. Çok Görevli Kayıp Fonksiyonları ve İki Aşamalı Eğitim Stratejisi

Kaynak modüller: `src/phasefreq_net.py` (`PHDNetMultiTaskLoss`, `CrossManipulationContrastiveLoss`), `src/train.py`.

### 4.1. Birleşik Çok Görevli Kayıp Formülasyonu

Toplam eğitim kaybı beş bileşenden oluşur:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{BCE}}(\epsilon=0.05) + \lambda_{\text{loc}}\mathcal{L}_{\text{Loc}} + \lambda_{\text{CCM}}\mathcal{L}_{\text{CCM}} + \lambda_{\text{RRR}}\mathcal{L}_{\text{RRR}} + \lambda_{\text{weak}}\mathcal{L}_{\text{Weak}}$$
Varsayılan ağırlıklar: $\lambda_{\text{loc}} = 1.0$, $\lambda_{\text{CCM}} = 0.15$ (ilk 3 epoch doğrusal ısınma ile $0.15 \cdot \min(1, t/3)$), $\lambda_{\text{RRR}} = 0.02$, $\lambda_{\text{weak}} = 0.02$.

1. **Etiket Yumuşatmalı İkili Çapraz Entropi ($\mathcal{L}_{\text{BCE}}$):**
   $y_{\text{target}} = y (1 - \epsilon) + 0.5\epsilon$ ($\epsilon = 0.05$) ile aşırı güven (*overconfidence*) bastırılır.

2. **Çapraz Manipülasyon Kontrastif Kaybı ($\mathcal{L}_{\text{CCM}}$ — `CrossManipulationContrastiveLoss`):**
   L2-normalize gömmeler $z_i \in S^{127}$ üzerinde üç alt terim içerir:
   - **Gerçek Yüz Hiperküresel Başlık Terimi ($L_{\text{real}}$):**
     $$L_{\text{real}} = \frac{1}{|P_{\text{real}}|} \sum_{\substack{i \ne j \\ y_i = y_j = 0}} \text{ReLU}\big(m_{\text{real}} - \langle z_i, z_j \rangle\big)^2, \qquad m_{\text{real}} = 0.65$$
     Gerçek yüz temsillerini tek bir 0-boyutlu noktaya çökertmeden (intra-class varyansı koruyarak) kosinüs benzerliği $\ge 0.65$ olan bir hiperküresel başlık içinde toplar.
   - **Gerçek-Sahte Marjlı Ayrıştırma ve Zor Negatif İtme ($L_{\text{sep}}$):**
     $$L_{\text{sep}} = \text{mean}_{i \in \mathcal{I}_{\text{real}},\, k \in \mathcal{I}_{\text{fake}}} \text{ReLU}(\langle z_i, z_k \rangle - m)^2 + 0.5 \cdot \tau \log\left(1 + \text{mean}\exp\left(\frac{\langle z_i, z_k \rangle - m}{\tau}\right)\right)$$
     Varsayılanlar: $m = 0.15$, sıcaklık $\tau = 0.10$ (taşma koruması için üstel argüman $\le 50.0$ kırpılır).
   - **SBI–Veri Seti Sahtesi Köprü Terimi ($L_{\text{bridge}}$):**
     Sentetik SBI sahteleri ($k \in \mathcal{I}_{\text{SBI}}$) ile gerçek veri seti sahteleri ($j \in \mathcal{I}_{\text{fake}} \setminus \mathcal{I}_{\text{SBI}}$) arasındaki temsili uyumlulaştırır:
     $$L_{\text{bridge}} = 0.25 \cdot \text{mean} \, \text{ReLU}\big(0.35 - \langle z_j, z_k \rangle\big)^2$$

3. **Kısmi Denetimli Bileşik Adli Lokalizasyon Kaybı ($\mathcal{L}_{\text{Loc}}$):**
   Yalnızca resmi veya sentetik maskeye sahip (`has_mask=True`: `youtube`/Real sıfır-maskesi, `Deepfakes`, `Face2Face`, `DeepFakeDetection`, `SBI`) örnekler üzerinde hesaplanır; maskesiz sahtelerde (`FaceSwap`, `NeuralTextures`, `Celeb-DF`) sıfır olarak atlanır:
   $$\mathcal{L}_{\text{Loc}} = 0.45\,\mathcal{L}_{\text{WBCE}} + 0.40\,\mathcal{L}_{\text{Tversky}} + 0.15\,\mathcal{L}_{\text{BoundaryDice}}$$
   - **Sınır Ağırlıklı BCE ($\mathcal{L}_{\text{WBCE}}$):** $5\times 5$ morfolojik gradyanla çıkarılan sınır haritası $b_{\text{gt}}$ kullanılarak piksel ağırlığı $w_{\text{pix}} = 1 + m_{\text{gt}} + 3\,b_{\text{gt}}$ atanır.
   - **Tversky Kaybı ($\mathcal{L}_{\text{Tversky}}$):** $\alpha = 0.4$ (FP), $\beta = 0.6$ (FN) ile sahte bölgenin kaçırılmasını (recall) daha ağır cezalandırır.
   - **Sınır Dice ($\mathcal{L}_{\text{BoundaryDice}}$):** Tahmin ile GT maskesinin $b_{\text{gt}}$ sınır kuşağı üzerindeki örtüşmesini optimize eder.

4. **Right for the Right Reasons ($\mathcal{L}_{\text{RRR}}$):**
   Sınıflandırıcı logitinin `pooled` üzerindeki gradyan ağırlıkları $w_{\text{eff}} = \nabla_{\text{pooled}} \sum \text{logits}$ ile `fused_14` üzerinde $A_{14} = \sum_c w_{\text{eff}, c} F_{14, c}$ sınıf aktivasyon haritası hesaplanır. Genişletilmiş (dilated $3\times 3$) maske dışındaki pozitif aktivasyon enerjisi cezalandırılır:
   $$\mathcal{L}_{\text{RRR}} = \frac{\sum ((1 - M_{14}^{\text{dil}}) \odot \text{ReLU}(A_{14}))}{\sum \text{ReLU}(A_{14}) + 10^{-6}}$$
   Böylece sınıflandırıcının yüz dışındaki arka plan ipuçlarından kestirme öğrenmesi engellenir.

5. **Zayıf Maske Denetimi ($\mathcal{L}_{\text{Weak}}$):**
   Resmi maskesi olmayan sahte örneklerde (`FaceSwap`, `NeuralTextures`) iki düzenlileştirme uygulanır: (i) dış 12 piksellik çerçeve kenarında maske olasılığını sıfıra çeken `l_border`, (ii) $14\times 14$ yüz içi öncelik kutusu ($r \in [2,12), c \in [3,11)$) içindeki pozitif $A_{14}$ aktivasyonlarının lokalizasyon maskesi tarafından kapsanmasını zorlayan `l_contain`.

### 4.2. İki Aşamalı Eğitim Protokolü (*Two-Stage Training*)

| Parametre / Aşama | Aşama 1: Ortak Çok Görevli Eğitim | Aşama 2: Dondurulmuş Lokalizasyon İnce Ayarı |
|---|---|---|
| **Epoch Sayısı** | 20 (erken durdurma sabrı 8, min 12 epoch) | 6 (`--stage2_loc_epochs 6`) |
| **Optimizer & LR** | AdamW, `lr=3e-4`, omurga için `0.25x` (`7.5e-5`), WD=`1e-2` (4-grup decay ayrımı) | AdamW, `lr=3e-4`, yalnızca `localization_head` eğitilir |
| **Zamanlayıcı & Hassasiyet** | 2 epoch doğrusal ısınma + Cosine Annealing (`eta_min=1e-6`), `bfloat16` AMP, grad clip `2.0` | 1 epoch ısınma + Cosine Annealing, `loc_only=True` |
| **EMA & Kontrol Noktası** | `ModelEMA` (`decay=0.999`); `best_cls` (Video-AUC), `best_loc` (PixDice), `best` ($0.75\,\text{AUC} + 0.25\,\text{PixDice}$) | `best_cls` yüklenir; omurga/sınıflandırıcı `eval()` + dondurulmuş; `ModelEMA` (`0.995`) $\to$ `best_staged` |

Aşama 2 tasarımının temel avantajı, Aşama 1'de elde edilen en yüksek sınıflandırma genellemesinin (`best_cls`) gradyan girişimi olmadan korunması (**zero classification drift**) ve lokalizasyon başlığının bu sabit öznitelikler üzerinde maksimum piksel segmentasyonuna ulaşmasıdır.

---

## 5. Veri Ön İşleme, Sızıntısız Ayrım ve Anatomik-Spektral SBI

Kaynak modüller: `src/face_extractor.py`, `src/dataset.py`.

1. **Yüz Tespiti ve Kırpma (`src/face_extractor.py`):**
   - Birincil dedektör **SCRFD-10G** (`scrfd_10g_bnkps.onnx`, multi-stride `{8, 16, 32}`, 5-noktalı yüz işaretleri), otomatik yedek **YuNet 2023mar** (`face_detection_yunet_2023mar.onnx`, SHA256 doğrulamalı).
   - **Eksenel %20 Marjlı Kırpma:** Dönme (alignment rotation) yapılmaz (*strictly axis-aligned*); 5-noktalı landmark ağırlık merkezi ile sınırlayıcı kutu merkezi $\%50 / \%50$ harmanlanır, kare kutuya %20 marj eklenerek `224×224` boyutuna örneklenir (maskeler `INTER_NEAREST` ile).
   - **Hibrit Birincil Yüz Seçimi:** Resmi maske mevcutsa maske ile kesişen yüz (Mode A), yoksa `alan × güven² × zamansal süreklilik` skoru (Mode B) seçilir.

2. **Sızıntısız FF++ 720 / 140 / 140 Ayrımı (`build_or_load_ffpp_splits`):**
   - FaceForensics++ içindeki 1000 baz kimlik (`000`–`999`) ve `A_B` manipülasyon çiftleri bir çizge olarak modellenir; bağlı bileşenler (*connected components*) `seed=42` ile deterministik biçimde **720 eğitim / 140 doğrulama / 140 test** kimliği olarak ayrılır. Böylece aynı kişinin hem kaynak hem hedef olduğu çiftlerin eğitim ve test kümelerine sızması (*cross-split identity leakage*) önlenir.

3. **Çalışma Anında Anatomik-Spektral SBI (`_generate_sbi`):**
   Gerçek yüz karelerinden (`label == 0`) eğitim sırasında dinamik olarak sentetik manipülasyonlar üretilir:
   - **Kopya Üretimi:** Kopya 1 hafif parlaklık/kontrast kayması; Kopya 2 mikro-afin bükme ($\pm 2.5^\circ$ dönme, $0.975$–$1.025$ ölçek, $\pm 3$ px öteleme), **%70 olasılıkla çözünürlük/spektral uyumsuzluk** (`{64, 80, 96, 112, 144}` px küçültme + lineer/kübik büyütme) ve Lab renk kayması.
   - **Maske Geometrisi:** 14-noktalı kanonik yüz kabuğu ($\pm\%4$ elastik titreşim) $\cap$ merkez yamadan hesaplanan uyarlamalı YCrCb cilt olasılığı ($p_{\text{skin}} > 0.25$).
   - **Üçlü Harmanlama Kipi (`multi_region`):** Tam yüz (%40), anatomik alt-bölge (%30: üst/alt/orta/sol-sağ yanak) ve yerel DFD benzeri yama (%30: yuvarlatılmış dikdörtgen veya 5–8 köşeli dışbükey çokgen, ~%15–45 alan). Morfolojik aşındırma/genişletme + çok ölçekli Gauss yumuşatma ($\sigma \in [1.5, 9.0]$) uygulanır; $M > 0.15$ ikili adli maske (`has_mask=True`) olarak etiketlenir.

4. **Dengeli Örnekleme (`BalancedBatchSampler`) ve Senkronize Veri Artırma:**
   - Her mini-batch tam **%50 Gerçek / %50 Sahte** dengesine sahiptir (`batch_size=64` için 32 gerçek, 12 deterministik SBI [`(B*3)//16`], 20 veri seti sahtesi — manipülasyon türleri arasında döngüsel dengeli).
   - Eğitim artırmaları: Senkronize yatay çevirme (%50), `RandomResizedCrop` ($0.82$–$1.0$), parlaklık/kontrast ($\pm\%10$), HSV renk özü/doygunluk jitter (%50), Gauss bulanıklaştırma (%20), bellek-içi JPEG sıkıştırma simülasyonu ($Q \in [35, 95]$, $p=0.45$) ve senkronize `RandomErasing` (%20).

---

## 6. Değerlendirme Protokolleri, Deneysel Sonuçlar ve Verimlilik Analizi

Kaynak modüller ve loglar: `src/evaluate.py`, `src/run_compression_experiments.py`, `ablations/00_full_ref/logs/evaluation_report_staged_full.json`, `outputs/_archive_v1/logs/benchmark.json`, `outputs/_archive_v1/logs/her_compression_analysis.json`.

Test sızıntısını önlemek için tüm karar eşikleri FF++ doğrulama (*val*) ayrımı (25,790 kare / 554 video) üzerinde Youden's J istatistiğiyle kalibre edilmiştir ($\tau_{\text{frame}} = 0.6029$, $\tau_{\text{video}} = 0.5440$).

### 6.1. Çoklu-Protokol Değerlendirme Sonuçları (Referans Tam Model: `00_full_ref`)

| Protokol ve Alt Küme | Örnek / Video | Kare AUC | Kare EER | Video AUC | Video EER | Video F1 (@0.50 / @Val) | Piksel Dice / IoU |
|---|---|---|---|---|---|---|---|
| **P1: FF++ Birleşik (`c23+c40`)** | 24,957 kare | 0.9333 | 0.1422 | **0.9783** | 0.0714 | 0.9363 / 0.9406 | **0.8783 / 0.8083** |
| **P1: FF++ `c23` (Yüksek Kalite)** | — | 0.9569 | 0.1030 | **0.9857** | 0.0435 | 0.9650 / 0.9574 | — |
| **P1: FF++ `c40` (Ağır Sıkıştırma)** | — | 0.9015 | 0.1812 | **0.9690** | 0.0929 | 0.9085 / 0.9241 | — |
| **P2: `FaceShifter` (Birleşik)** | 10,352 kare (278R/274F vid) | 0.7634 | 0.3059 | **0.7901** | 0.2878 | 0.5640 / 0.5261 | — |
| **P2: `FaceShifter` (`c23` / `c40`)** | — | 0.7869 / 0.7655 | 0.2954 / 0.3090 | **0.8022 / 0.8078** | 0.2701 / 0.2555 | 0.4817 / 0.6320 (@0.50) | — |
| **P2: `DeepFakeDetection` (Birleşik)** | 24,743 kare (726R/280F vid) | 0.7024 | 0.3587 | **0.7330** | 0.3278 | 0.5347 / 0.5307 | **0.5504 / 0.4312** *(zero-shot)* |
| **P2: `DeepFakeDetection` (`c23` / `c40`)** | — | 0.7760 / 0.6160 | 0.2952 / 0.4223 | **0.8076 / 0.6390** | 0.2507 / 0.4022 | 0.6246 / 0.4469 (@0.50) | — |
| **P3: `Celeb-DF v2` (Alt Küme)** | 7,993 kare / 518 vid listesi | **0.8393** | 0.2463 | **0.8934** | 0.1910 | 0.8525 / 0.8502 | — |

Gerçek yüzlerde yanlış pozitif maske oranı (*Real Mask Mean Prob / FP Pixel Rate*): FF++ üzerinde yalnızca `0.0543 / 0.0499` iken, görülmemiş `actors` gerçek yüzlerinde (DFD protokolü) `0.1358 / 0.1338` düzeyindedir.

### 6.2. 4-Katmanlı Ablasyon Planı ve Mevcut Tamamlanan Sonuçlar

Projede `ablations/` dizini altında `docs/reports/phdnet_2.3_ablasyon_plani.md` ile tanımlanan 4 katmanlı tam yayın ablasyon paketi yürütülmektedir: `00_full_ref` (`seed=42`) referansı + **16 yeni eğitim** + **7 değerlendirme / sıfır-eğitimli test-zamanı teşhisi**:
- **Katman 1 (Çekirdek Mimari — 4 yeni eğitim):** `01_no_qpc`, `02_no_lfg`, `03_classical_freq`, `04_no_dfsc` *(4/4 eğitim tamamlandı)*.
- **Katman 2 (Kayıp & Aşamalı Eğitim — 3 yeni eğitim + 1 eval):** `05_no_ccm`, `06_no_p7`, `07_no_stage2` *(sadece eval)*, `08_no_loc` *(3/3 eğitim tamamlandı)*.
- **Katman 3 (İç-Tasarım & Veri Hattı — 7 yeni eğitim):** `09_monochrome_pc`, `10_no_sbi`, `11_sbi_single_mode` *(devam ediyor)*, `12_no_freqdrop`, `13_no_her`, `14_no_edge_guide`, `15_bce_dice_only` *(2/7 eğitim tamamlandı)*.
- **Katman 4 (Çoklu Tohum & Test-Zamanı Teşhisleri — 2 yeni eğitim + 5 analiz):** `16_full_seed123`, `17_full_seed2026`, `18_crf_robustness`, `19_test_time_diagnostics` (`19a` maliyet kırılımı, `19b` JPEG/bulanıklık/gürültü bozulma eğrileri, `19c` DFD kör merkez maskesi alt-sınırı, `19d` CAM–Mask IoU ve ECS tutarlılığı).

Toplam **9/16 yeni eğitim** tamamlanmış olup, nihai toplu değerlendirme ve XAI çalıştırmaları tüm eğitimler bittikten sonra planlanmıştır. Değerlendirme raporu şimdiden üretilmiş ilk 3 konfigürasyonun karşılaştırması aşağıdadır:

| Ablasyon | FF++ Birleşik V-AUC (`c23` / `c40`) | Piksel Dice / IoU | `FaceShifter` V-AUC | `DFD` V-AUC | `Celeb-DF` V-AUC |
|---|---|---|---|---|---|
| **`00_full_ref` (Tam PHD-Net `phdnet_2.3`)** | 0.9783 (0.9857 / 0.9690) | 0.8783 / 0.8083 | 0.7901 | 0.7330 | **0.8934** |
| **`01_no_qpc` (QPC Kapalı)** | 0.9802 (0.9868 / 0.9714) | **0.8478 / 0.7640** ($\downarrow$) | **0.7539** ($\downarrow$) | 0.7476 | **0.8826** ($\downarrow$) |
| **`02_no_lfg` (LFG Kapalı)** | **0.9802** (0.9858 / **0.9735**) | **0.8827 / 0.8136** | **0.7968** | 0.7402 | 0.8928 |

**Ön Gözlem:** QPC kaldırıldığında (`01_no_qpc`), FF++ içi ikili sınıflandırma korunmasına rağmen piksel yerelleştirme (`0.8783 -> 0.8478`), görülmemiş `FaceShifter` genellemesi (`0.7901 -> 0.7539`) ve `Celeb-DF` aktarımı (`0.8934 -> 0.8826`) belirgin şekilde düşmektedir; bu da QPC'nin sınır hassasiyeti ve alan dışı genelleme açısından kritik rolünü doğrulamaktadır. Öte yandan mevcut aşamada `02_no_lfg`'nin `00_full_ref` ile çok yakın (hatta FF++ `c40` ve `FaceShifter`'da marjinal olarak yüksek) sonuç vermesi, harmonik dalın katkısının tamamlanan ancak henüz değerlendirilmemiş diğer ablasyonlarla (`03_classical_freq`, `04_no_dfsc`) ve bekleyen sıkıştırma/bozulma deneyleriyle (`13_no_her`, `18_crf_robustness`, `19b`) birlikte incelenmesini gerektirmektedir.

### 6.3. GPU Çıkarım Gecikmesi ve HER Sıkıştırma Proxy Analizi

- **PHD-Net (`phdnet_2.3`, `1.51M`) Çıkarım Hızı (`evaluation_report_staged_full.json`, RTX 5080 Laptop GPU, FP32, Batch=1, 224×224):**
  - `fast_detection_no_mask`: **7.33 ms** medyan (`8.65 ms` ort., `12.99 ms` p95, **136.4 FPS**).
  - `forensic_localization_with_mask`: **7.36 ms** medyan (`8.05 ms` ort., `13.62 ms` p95, **135.9 FPS**).
- **Meso-4 Baseline Referans Hızı (`outputs/_archive_v1/logs/benchmark.json`):** `0.285 ms` medyan (**3512.8 FPS**, `20.88 MB` tepe VRAM).
- **HER CRF Sıkıştırma Proxy Deneyi (`outputs/_archive_v1/logs/her_compression_analysis.json`):**
  - FF++ C23 kaynaklı 5'er video (`original`, `Deepfakes`, `Face2Face`) `libx264` ile CRF `{0, 18, 23, 32, 40}` seviyelerinde yeniden kodlandığında, CRF `{0, 23, 40}` arası Değişim Katsayısı (*CV%*) `original` için **%7.321** (ham `mid_energy` CV %12.346'ya kıyasla) ve `Deepfakes` için **%6.300** (ham `mid_energy` CV %11.185'e kıyasla) ölçülmüştür.

---

## 7. Açıklanabilir Yapay Zeka (XAI) ve Nedensel Tanı Bulguları

Kaynak modül ve rapor: `src/xai_inspect.py`, `ablations/00_full_ref/xai/xai_diagnostic_report.json` (8 katmanlı test grubundan 32'şer örnek üzerinde).

1. **PHDA Uzamsal vs. Harmonik Jakobiyen Enerji Payı:** Karar gradyanı enerjisinin **%77.85–%82.05**'i uzamsal koldan (`spatial_share`), **%17.95–%22.15**'i harmonik koldan (`freq_share`) gelmektedir; yani her iki dal da son karara aktif katkı sunmaktadır.
2. **LayerCAM (`fused_14`) ve Adli Maske Uyumu:**
   - **Pointing Game Doğruluğu (tam / 3px genişletilmiş):** FF++ `c23` üzerinde **%100.0 / %100.0**, FF++ `c40` üzerinde **%96.77 / %100.0**, görülmemiş `DeepFakeDetection` üzerinde **%67.74 / %80.65**.
   - **GT Maske İçi Enerji Oranı (`inside_gt_mask_frac`):** FF++ `c23`'te **%62.85**, `c40`'ta **%68.66**, DFD'de **%42.83**.
   - **Merkez Yüz Enerji Oranı (`central_face_frac`):** Sahte yüzlerde **%63.91–%80.96** iken gerçek yüzlerde (`youtube`, `actors`, `celebdf_real`) **%47.23–%55.59** düzeyindedir (arka plan kestirmesine bağımlılık düşüktür).
   - **Lokalizasyon Maskesi–LayerCAM Pearson Korelasyonu:** FF++ `c23`'te **0.7633**, `c40`'ta **0.7153**, DFD'de **0.5915**, Celeb-DF sahtelerinde **0.5983**.
3. **Sadakat (Faithfulness) — Deletion & Insertion AUC (Nötr Ortalama-Piksel Tabanı):**
   - Nötr ortalama-piksel silme tabanıyla tüm gruplarda fiziksel tutarlılık (`ins_auc >> del_auc`) gözlenir: FF++ `c23`: Del-AUC = **0.3643**, Ins-AUC = **0.8802**; FF++ `c40`: Del-AUC = **0.3974**, Ins-AUC = **0.8690**; Celeb-DF sahte: Del-AUC = **0.4062**, Ins-AUC = **0.8621**; FaceShifter: Del-AUC = **0.2804**, Ins-AUC = **0.5854**.
4. **DCT 3-Bant Nedensel Atıf (*Causal Band Attribution*):**
   - `LFG` ve `QPC` mutlak genliklerini koruduğu için yüksek frekans duyarlılığı (`|Δ_high|`) **`0.0634 – 0.1706`** bandındadır: yüksek ve orta frekans müdahalesi sahte tahmin olasılığını taşırken (`delta_high` sahtelerde $+0.0629$ ile $+0.1706$, `delta_mid` $+0.0327$ ile $+0.0701$), düşük frekans çıkarımı (`delta_low`) özellikle gerçek yüzlerde güçlü negatif kayma ($-0.2476$ ile $-0.3565$) oluşturmaktadır.
5. **Adebayo Parametre Rastgeleleştirme Tutarlılık Testi ($n=16$):** Model ağırlıkları yeniden ilklendirildiğinde LayerCAM korelasyonu **Pearson $-0.6264 \pm 0.0699$** (Spearman $-0.4686 \pm 0.0818$) seviyesine düşerek dikkat haritalarının yalnızca kenar dedektörü davranışı değil, öğrenilmiş parametrelere duyarlı gerçek açıklamalar ürettiğini doğrular.
