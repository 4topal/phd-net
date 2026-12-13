# PHD-Net İçin Açıklanabilir Yapay Zeka (XAI) Araştırma Raporu

**Kapsam:** *Phase-Harmonic Discrepancy Network* (PHD-Net) derin sahtecilik tespit ve adli yerelleştirme mimarisi için Açıklanabilir Yapay Zeka (Explainable AI — XAI) araştırma raporu. Bu doküman; (1) PHD-Net'in doğal adli gözlemlenebilirlik yatkınlıklarını ve yapısal sınırlarını, (2) dört eksenli doğrulanmış akademik literatür taramasını, (3) `src/` kod tabanındaki gerçek tensör, hook ve kayıp haritasını ve (4) sıkıştırma (H.264 CRF) ile çapraz-veri kümesi altında nicel XAI değerlendirme protokolünü ve Faz 3 tanısal bulgularını sunar.

---

## 1. Giriş ve PHD-Net'in Doğal XAI Yatkınlıkları

### 1.1. Araştırma Bağlamı ve Mevcut Referans Profili

Derin sahtecilik (deepfake) tespit sistemlerinin adli bilişim, medya doğrulama ve hukuki delil değerlendirme süreçlerinde güvenilir biçimde kullanılabilmesi için yalnızca yüksek ikili sınıflandırma başarımı (ör. ROC-AUC) yeterli değildir; kararın **hangi uzamsal yüz bölgesine**, **hangi frekans/faz anomalisine** ve **hangi sıkıştırma koşullarına** dayandığının nedensel olarak sadık (faithful) ve kararlı (robust) biçimde açıklanabilmesi gerekir. Mevcut literatürde standart RGB omurgalara sonradan uygulanan Grad-CAM, RISE veya LIME gibi *post-hoc* yöntemlerin manipülasyon türüne göre tutarsız davrandığı (Tsigos vd., 2024), arka plan veya H.264 sıkıştırma gürültüsüne kayabildiği ve klasik silme/ekleme metriklerinin sahtecilik artefaktlarının yapısal doğası nedeniyle yanıltıcı olabildiği (Gowrisankar & Thing, 2024) gösterilmiştir.

**PHD-Net** (`src/phasefreq_net.py`, **Faz 3**), **1,505,559 (1.51M)** eğitilebilir parametre ile hafif, saf PyTorch operatörlerine dayalı çift-dallı bir mimaridir. Güncel referans değerlendirmelerinde (`outputs/phase3/`):
* **FF++ (Birleşik `c23+c40`)** üzerinde Video-AUC **0.9783** (`c23` Video-AUC **0.9857**, `c40` Video-AUC **0.9690**),
* **Resmi maskeli alt kümede** (`Deepfakes`, `Face2Face`) piksel lokalizasyon **Dice 0.8783 / IoU 0.8083** (gerçek yüzlerde maske yanlış-pozitif oranı **%4.99**),
* **Sıfır-atış (Zero-Shot) Genelleme** testlerinde FaceShifter Video-AUC **0.7901** (`c23=0.8022`, `c40=0.8078`), DeepFakeDetection Video-AUC **0.7330** (`c23=0.8076`, sıfır-atış piksel lokalizasyonu **Dice 0.5504 / IoU 0.4312**) ve **Celeb-DF v2\*** Video-AUC **0.8934** (`EER=0.1910`),
* **Çıkarım hızında** (Batch=1, 224×224, FP32) maskeli uçtan uca medyan **7.36 ms (135.9 FPS)** ve maskesiz **7.33 ms (136.4 FPS)** başarımı elde etmektedir.

### 1.2. PHD-Net'in Doğal (Built-in) XAI Yatkınlıkları ve Yapısal Sınırları

Kara-kutu RGB CNN/ViT dedektörlerinin aksine PHD-Net, adli yorumlanabilirlik açısından beş yapısal yatkınlığa sahiptir:

1. **Kuaterniyon Faz Uyumu ve Kromatik Faz Dispersiyonu (`QuaternionPhaseCongruency`):** `qpc_map` `(B, 3, 224, 224)` doğrudan üç fiziksel-anlamlı kanal üretir: birleşik lüminans-krominans faz uyumu (`qpc_joint`), dönel-değişmez 2B krominans düzlemi faz uyumu (`qpc_chrom`) ve çift-açı eksenel kromatik faz dağılımı (`delta_phi_chrom`). Böylece aydınlatma/kontrast değişiminden bağımsız kenar/sınır uyumsuzlukları piksel çözünürlüğünde gözlemlenebilir.
2. **Faz Dikkat Kapılaması (`PhaseAttentionGate`):** `56×56` aşamasında `PhaseAttentionGate`, `qpc_56` `(B, 3, 56, 56)` girdisinden ürettiği `attn_mask` `(B, 32, 56, 56)` (sigmoid) ile `s_56`'yı `s_56 * (1 + alpha * attn_mask)` modülasyonuyla `s_56_gated`'e dönüştürür; omurganın hangi uzamsal bölgeleri faz uyumuyla güçlendirdiğini doğrudan gösteren bu dikkat maskesi modülün içindedir ve `PHDNet.forward` dönüş sözlüğüne çıkarılmaz (yalnızca `model.phase_gate` üzerinde forward hook ile gözlemlenebilir; `no_qpc` modunda `phase_gate = None`).
3. **Sıkıştırma-İnvaryant Harmonik Enerji Oranı (`HarmonicEnergyRatio` & `LearnableFreqGate`):** `8×8` blok DCT üzerinde tanımlanan log-fark tabanlı `her_map` `(B, 3, 28, 28)` ile öğrenilebilir `freq_gate_logits` `(3, 8, 8)` ve `band_scales` `(3, 3)` parametrelerinin ürettiği `total_gate` `(1, 3, 1, 1, 8, 8)`, modelin hangi `8×8` DCT frekans katsayılarına ve hangi `28×28` yüz bloklarına ağırlık verdiğini spektral ve uzamsal olarak açıklar.
4. **Çift-Yönlü Modalite Hakimiyeti (`DynamicFreqSpatialCalibration` — DFSC):** `dfsc_28` ve `dfsc_14` modüllerindeki sıfır-ilklendirmeli kalıntı `s_to_f_gate` (kanal kapısı) ve `f_to_s_gate` (uzamsal kapı), karar sürecinde uzamsal akışın mı yoksa harmonik akışın mı baskın olduğunu ölçülebilir kılar.
5. **Hiperküresel Gömme (`z_ccm`), Adli Maske (`mask_logits`) ve Tanısal XAI Paketi (`src/xai_inspect.py`):** `CrossManipulationContrastiveLoss` (`L_CCM`) ile eğitilen L2-normalize 128-boyutlu `z_ccm` gömmesi örnek-tabanlı yakın komşu analizine olanak tanırken; `56×56` skip bağlantılı ve `112×112` QPC kenar rehberlikli `LocalizationHead` `224×224` manipülasyon maskesi üretir. Mevcut `src/xai_inspect.py` modülü bu sinyaller üzerinde LayerCAM, PHDA uzamsal/harmonik Jacobian enerji ayrıştırması, 3-bant DCT nedensel pertürbasyonu, Deletion/Insertion AUC, Pointing Game, Maske-CAM Pearson korelasyonu ve Adebayo parametre-rastgeleleştirme güvenilirlik testini çalıştırmaktadır.

**Buna karşın PHD-Net'in mevcut durumunda dört yapısal XAI sınırı gözlemlenmektedir:**
* **Maske Denetimi Kısıtı:** `DeepfakeFaceDataset.MASKED_MANIPULATIONS` yalnızca `{"Deepfakes", "Face2Face", "DeepFakeDetection"}` kümelerini kapsar; `FaceSwap`, `NeuralTextures`, `FaceShifter` ve `Celeb-DF v2` için resmi piksel maskesi yoktur. `GAP-Jacobian RRR` ve iki aşamalı ince ayar (`Stage 2`) ile sıfır-atış lokalizasyon iyileşmiş olsa da, maskesiz manipülasyonlarda piksel maskesi denetimli veri kümelerindeki kesinliği taşımaz.
* **Karar-Lokalizasyon Ayrışması:** `logits` (`shared_neck -> classifier`) ile `mask_logits` (`LocalizationHead`) `fused_14` ve `fused_28` özelliklerini paylaşsa da, eğitim hedefinde iki başlığın piksel sadakatini doğrudan eşitleyen bir zorlama terimi bulunmamaktadır.
* **Sıkıştırma Altında Uzamsal Açıklama Kararlılığı Belirsizliği:** Eski proxy sıkıştırma betikleri (CRF yeniden kodlama kabuk betiği ve ilişkili tek seferlik Python deney betiği) kod tabanından kaldırılmıştır (tam adlar ve ayrıntı: `docs/reports/cleanup_and_refactoring_changelog.md` Bölüm 2.2); `her_global` skorunun ve uzamsal/spektral açıklama haritalarının CRF artışında manipüle bölgeden arka plana/makrobloklara kayma oranı (ECS) henüz sistematik olarak ölçülmemiştir. Bu CRF'e bağımlı ölçüm `18_crf_robustness` (skor/HER kararlılık eğrileri) ve `19d` (uzamsal XAI/ECS) kapsamında, yerel `FF_Dataset` verisi + `src/evaluate.py` üzerinden hazırlanacak yeni bir protokolle yapılacaktır.
* **İnsan-Anlaşılır Kavram ve Metin Katmanı Eksikliği:** `qpc_map`, `her_map` ve `z_ccm` adli uzmanlar için zengin fiziksel sinyaller sunsa da, anatomik bölge bazlı kavram skorları (göz/ağız/çene sınırı) veya doğal dil gerekçesi üretmemektedir.

---

## 2. 4 Eksenli Literatür Taraması ve Karşılaştırma Tabloları

> **Doğrulama İlkesi:** Bu bölümdeki tüm akademik atıflar yalnızca çalışma sırasında çevrimiçi olarak doğrulanan kaynaklara (tam başlık, yazarlar, yıl, konferans/dergi ve doğrulanmış URL/arXiv/DOI) dayanmaktadır.

### 2.1. Eksen 1: Uzamsal / Post-hoc Deepfake XAI

Uzamsal *post-hoc* XAI yöntemleri (Grad-CAM, Grad-CAM++, RISE, SHAP, LIME, LRP, Integrated Gradients), eğitilmiş dedektörlerin mimarisini değiştirmeden girdi piksel veya özellik haritası önemini tahmin etmeye çalışır.

* **Tsigos vd. (2024, ACM MAD'24 / ICMR '24):** EfficientNet tabanlı dedektörlerde (FF++ DF, F2F, FS, NT) Grad-CAM++, RISE, SHAP, LIME ve SOBOL yöntemlerini adversarial perturbation temelli sadakat metrikleriyle kıyaslamıştır. LIME ve SHAP gerçek manipülasyon bölgelerini en tutarlı yakalayan yöntemler olurken, Grad-CAM++'ın manipülasyon türüne göre kararsız kaldığını (DF/FS'de göz, NT'de çene, F2F'de başarısız), RISE'ın ise gürültülü ve arka plan odaklı olduğunu göstermiştir.
* **Gowrisankar & Thing (2024, *Computers & Security*):** Grad-CAM, RISE, SHAP, Integrated Gradients ve LRP için klasik deletion/insertion testlerinin deepfake artefaktlarının yapısal bütünlüğü nedeniyle yanıltıcı olduğunu kanıtlamış ve adversarial saldırı tabanlı yeni bir değerlendirme çerçevesi önermiştir.
* **Pino, Carman & Bestagini (2021, arXiv):** DFDC veri kümesinde EfficientNet üzerinde Grad-CAM, SHAP, LIME ve self-attention yöntemlerini kullanıcı çalışmalarıyla değerlendirmiş; video kareleri arasında zamansal titreme ve LIME/SHAP'ın yüksek hesaplama maliyetini temel kısıtlar olarak raporlamıştır.
* **Zhao vd. (2021, CVPR 2021 — Multi-Attentional Deepfake Detection):** Çoklu uzamsal dikkat haritaları ve Bölgesel Bağımsızlık Kaybı (*Regional Independence Loss*) ile ince taneli bölgesel dikkat üreterek küresel aşırı uyumu azaltmıştır; ancak FF++ `c40` gibi ağır sıkıştırmada sığ doku özellikleri zayıflamaktadır.
* **Trinh vd. (2021, WACV 2021 — DPNet) & Aghasanli, Kangin & Angelov (2023, ICCVW DFAD):** Post-hoc ısı haritalarının kırılganlığına karşı dinamik/vaka-tabanlı prototip açıklamalarının FF++ → Celeb-DF genellemesinde ve difüzyon tabanlı sahteciliklerde daha tutarlı olduğunu göstermiştir.

| Çalışma | Yıl / Yayın Yeri | XAI Tekniği | Güçlü Yönleri | Zayıf Yönleri ve Sıkıştırma / Genelleme Davranışı | Doğrulanmış Kaynak |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tsigos vd.** | 2024, ACM MAD'24 (ICMR) | Grad-CAM++, RISE, SHAP, LIME, SOBOL | Manipülasyon türüne göre nicel sadakat karşılaştırması | Grad-CAM++ manipülasyon tipleri arasında tutarsız; RISE arka plan gürültüsüne duyarlı | [arXiv:2404.18649](https://arxiv.org/abs/2404.18649) |
| **Gowrisankar & Thing** | 2024, *Computers & Security* | Grad-CAM, RISE, SHAP, IG, LRP + Adv. Eval | Yapısal sahtecilik izi ile arka plan gürültüsünü ayıran sadakat testi | Klasik piksel silme/ekleme metriklerinin deepfake için yanıltıcı olabildiğini gösterir | [arXiv:2312.06627](https://arxiv.org/abs/2312.06627) / [DOI](https://doi.org/10.1016/j.cose.2023.103684) |
| **Pino vd.** | 2021, arXiv | Grad-CAM, SHAP, LIME, Self-Attention | DFDC üzerinde çoklu açıklayıcı ve insan değerlendirmesi | Video karelerinde zamansal titreme; LIME/SHAP için yüksek çıkarım maliyeti | [arXiv:2105.05902](https://arxiv.org/abs/2105.05902) |
| **Zhao vd.** | 2021, CVPR | Çoklu Uzamsal Dikkat + Bölgesel Kayıp | İnce taneli bölgesel odaklanma; Celeb-DF genelleme artışı | Ağır sıkıştırmada (FF++ `c40`) sığ uzamsal doku özellikleri zayıflar | [CVF OpenAccess](https://openaccess.thecvf.com/content/CVPR2021/html/Zhao_Multi-Attentional_Deepfake_Detection_CVPR_2021_paper.html) / [arXiv:2103.02406](https://arxiv.org/abs/2103.02406) |
| **Aghasanli vd.** | 2023, ICCVW (DFAD) | Part/Prototip Tabanlı İçsel Açıklama | Difüzyon üretimi sahteciliklerde örnek-tabanlı yorumlanabilirlik | Prototip kümesi ve gömme uzayı tasarımına bağımlılık | [CVF PDF](https://openaccess.thecvf.com/content/ICCV2023W/DFAD/papers/Aghasanli_Interpretable-Through-Prototypes_Deepfake_Detection_For_Diffusion_Models_ICCVW_2023_paper.pdf) |

### 2.2. Eksen 2: Frekans ve Faz Tabanlı Deepfake XAI

Frekans ve faz yaklaşımları, RGB piksel uzayındaki semantik içeriğe (kimlik, arka plan) aşırı uyumu azaltarak üretici izlerini (GAN upsampling, blending kenarları, faz süreksizliği) spektral düzlemde görünür kılar.

* **Frank vd. (2020, ICML):** DCT spektral analiziyle GAN upsampling (transposed convolution) kaynaklı periyodik ızgara artefaktlarını çok hafif doğrusal/CNN modellerle yorumlanabilir biçimde ayrıştırmıştır; ancak ağır kayıplı sıkıştırma yüksek frekanslı DCT izlerini bastırır.
* **F3-Net (Qian vd., 2020, ECCV):** DCT tabanlı *Frequency-Aware Decomposition* (FAD) ve *Local Frequency Statistics* (LFS) ile frekans-bandı düzeyinde anomali haritaları çıkarır; ancak `c40` ve cross-dataset (Celeb-DF) geçişlerinde performans düşüşü yaşar.
* **SPSL (Liu vd., 2021, CVPR):** Genlik yerine yapısal/geometrik bilgiyi koruyan **FFT Faz Spektrumu** + sığ uzamsal ağ kullanarak FF++ → Celeb-DF transferini iyileştirmiştir; fakat ağır `c40` sıkıştırması ince faz detaylarını aşındırabilir.
* **Wolter vd. (2022, *Machine Learning*) & F²Trans (Miao vd., 2023, IEEE TIFS):** Çok ölçekli *Wavelet-Packet Transform* (WPT) ve *High-Frequency Wavelet Sampler* (HWS) kullanarak uzamsal-frekans lokalizasyonunu birlikte korur ve kayıplı sıkıştırmaya daha zarif dayanıklılık sağlar.
* **FreqNet (Tan vd., 2024, AAAI), DomainForensics (Lv vd., 2024, IEEE TIFS), CUTA (Shi vd., 2025, IEEE TIFS) & FreqDebias (Kashiani vd., 2025, CVPR):** FFT/iFFT faz-genlik öğrenimi, çift yönlü adaptasyon + Grad-CAM doğrulaması, ViT adaptöründe frekans maskeleme ve *spectral bias* (dar frekans bandına aşırı bağımlılık) sorununu çözen CAM-tabanlı tutarlılık düzenlileştirmesi sunar.

| Çalışma | Yıl / Yayın Yeri | Frekans / Faz & XAI Mekanizması | Sıkıştırma (H.264 CRF) & Genelleme Davranışı | Doğrulanmış Kaynak |
| :--- | :--- | :--- | :--- | :--- |
| **Frank vd.** | 2020, ICML | 2B DCT spektral ayrıştırma (upsampling izleri) | Kırpma/bulanıklığa dirençli, çok hafif; ağır sıkıştırma yüksek frekansları siler | [arXiv:2003.08685](https://arxiv.org/abs/2003.08685) |
| **Qian vd. (F3-Net)** | 2020, ECCV | DCT tabanlı FAD + LFS (bant düzeyi anomali) | FF++ `c23/c40` farklarını yakalar; Celeb-DF transferi (~%65–73 AUC) sınırlı | [arXiv:2007.09355](https://arxiv.org/abs/2007.09355) |
| **Liu vd. (SPSL)** | 2021, CVPR | FFT Faz Spektrumu + Sığ Uzamsal Ağ | Genlik/doku aşırı uyumunu azaltır (Celeb-DF ~%76.88 AUC); `c40` fazı aşındırır | [CVF OpenAccess](https://openaccess.thecvf.com/content/CVPR2021/html/Liu_Spatial-Phase_Shallow_Learning_Rethinking_Face_Forgery_Detection_in_Frequency_Domain_CVPR_2021_paper.html) / [arXiv:2103.01856](https://arxiv.org/abs/2103.01856) |
| **Wolter vd.** | 2022, *Machine Learning* | Çok ölçekli Wavelet-Packet Transform (WPT) | Uzamsal + frekans lokalizasyonunu birlikte koruyarak kayıplı sıkıştırmaya dayanır | [DOI](https://doi.org/10.1007/s10994-022-06225-5) / [arXiv:2106.09369](https://arxiv.org/abs/2106.09369) |
| **Miao vd. (F²Trans)** | 2023, IEEE TIFS | High-Frequency Wavelet Sampler + CDA | FF++ (`c23`, `c40`) ve cross-dataset (Celeb-DF, DFDC) senaryolarında ince izleri korur | [DOI:10.1109/TIFS.2022.3233774](https://doi.org/10.1109/TIFS.2022.3233774) |
| **Tan vd. (FreqNet)** | 2024, AAAI | FFT/iFFT faz + genlik yüksek-frekans öğrenimi | Üreticiye özgü aşırı uyumu azaltır (Celeb-DF ~%72.7); ağır sıkıştırmada zayıflar | [arXiv:2403.07240](https://arxiv.org/abs/2403.07240) |
| **Lv vd. (DomainForensics)** | 2024, IEEE TIFS | Çift yönlü alan adaptasyonu + Grad-CAM | Uzamsal-frekans artefakt kaymalarını alanlar arası yorumlanabilir kılar | [DOI:10.1109/TIFS.2024.3426317](https://doi.org/10.1109/TIFS.2024.3426317) |
| **Shi vd. (CUTA)** | 2025, IEEE TIFS | ViT adaptöründe frekans maskeleme | Tekil frekans kalıplarına aşırı uyumu engelleyerek genellemeyi artırır | [DOI:10.1109/TIFS.2025.3574983](https://doi.org/10.1109/TIFS.2025.3574983) |
| **Kashiani vd. (FreqDebias)** | 2025, CVPR | Forgery Mixup + CAM yerel tutarlılık | Dar bant *spectral bias* sorununu kırarak uzamsal-spektral odak tutarlılığı sağlar | [CVF OpenAccess](https://openaccess.thecvf.com/content/CVPR2025/html/Kashiani_FreqDebias_Towards_Generalizable_Deepfake_Detection_via_Consistency-Driven_Frequency_Debiasing_CVPR_2025_paper.html) / [arXiv:2509.22412](https://arxiv.org/abs/2509.22412) |

### 2.3. Eksen 3: İçsel (Intrinsic), Kavram/Prototip, Lokalizasyon-Tabanlı ve MLLM/VLM Deepfake XAI

Üçüncü eksen, karar sonrası tahmin yürütmek yerine modelin karar mekanizmasını doğrudan insan-anlaşılır kavramlara, prototiplere, piksel segmentasyonuna veya çok-modlu dil gerekçelerine bağlar:

* **Prototip Tabanlı İçsel Modeller:** **ProtoPNet** (Chen vd., 2019, NeurIPS Spotlight) sınıf başına gizli uzayda parça prototipleri öğrenerek *"bu bölge şuna benziyor"* biçiminde vaka-tabanlı karar verir. **DPNet** (Trinh vd., 2021, WACV) bu fikri video deepfake tespitine uyarlayarak zamansal tutarsızlıkları dinamik prototipler ve zamansal mantıkla açıklar.
* **Kavram Darboğazı Modelleri (CBM):** **Concept Bottleneck Models** (Koh vd., 2020, ICML) kararı ara insan-anlaşılır kavram vektöründen geçirerek test zamanında uzman müdahalesine (*intervention*) izin verir. **DF-CBM** (Tsoumplekas vd., 2026, ECCV AI4MFDD Workshop) bunu yüz anatomisine (göz, burun, ağız, çene hattı, arka plan) bağlayarak bölge-farkındalıklı adli kavram açıklamaları üretir.
* **Lokalizasyon-Tabanlı (Localization-as-Explanation):** **Nguyen vd. (2019, IEEE BTAS)** çok görevli Y-şekilli kodlayıcı-çözücü ile sınıflandırma ve segmentasyonu birleştirmiştir (PHD-Net'in `LocalizationHead` tasarımının kavramsal öncülü).
* **MLLM / VLM Tabanlı Yeni Nesil XAI:** **FakeShield** (Xu vd., 2025, ICLR), **ForgeryGPT** (Zhang vd., 2024) ve **SIDA** (Huang vd., 2025, CVPR), büyük çok-modlu dil modellerini (MLLM) özel segmentasyon token'ları (`<SEG>` / `[SEG]`) ve düşük seviyeli adli iz çıkarıcılarla birleştirerek eşzamanlı tespit, piksel maskesi ve doğal dil açıklaması üretmektedir. Ancak bu modeller milyar-parametreli olmaları nedeniyle PHD-Net'in ~7.36 ms gerçek zamanlı çıkarım bütçesinin çok üzerindedir.

| Çalışma | Yıl / Yayın Yeri | İçsel / MLLM Mekanizması | XAI Araştırması Açısından Bulgular | Doğrulanmış Kaynak |
| :--- | :--- | :--- | :--- | :--- |
| **Chen vd. (ProtoPNet)** | 2019, NeurIPS | Parça-prototip L2 benzerliği + doğrusal başlık | `z_ccm` veya uzamsal yamalar üzerinde prototip tabanlı vaka açıklaması | [arXiv:1806.10574](https://arxiv.org/abs/1806.10574) |
| **Trinh vd. (DPNet)** | 2021, WACV | Dinamik prototipler + zamansal mantık | Cross-dataset kararlılığı için prototip destekli açıklama | [arXiv:2006.15473](https://arxiv.org/abs/2006.15473) |
| **Koh vd. (CBM)** | 2020, ICML | Ara kavram darboğazı + test zamanı müdahale | Uzman denetimi ve nedensel kavram müdahalesi arayüzü | [arXiv:2007.04612](https://arxiv.org/abs/2007.04612) |
| **Tsoumplekas vd. (DF-CBM)** | 2026, ECCV WS | Anatomik yüz bölgesi kavram darboğazı | Göz/ağız/çene-hattı/arka-plan bazlı ayrıştırılmış adli kavram skoru | `arXiv:2609.35096` |
| **Nguyen vd.** | 2019, IEEE BTAS | Çok görevli tespit + segmentasyon | Çok görevli maske başlığının açıklayıcı olarak hizalanması | `arXiv:1906.06876` |
| **Xu vd. (FakeShield)** | 2025, ICLR | Domain Tag + MLLM gerekçe + `<SEG>` SAM maskesi | MLLM gerekçelendirme katmanının hafif dedektörlerden ayrıştırılması | `arXiv:2410.02761` |
| **Zhang vd. (ForgeryGPT)** | 2024, arXiv | FL-Expert + Mask-Aware Extractor + MLLM diyalog | Düşük seviyeli adli sinyallerin dil uzayına hizalanması | `arXiv:2410.10238` |
| **Huang vd. (SIDA)** | 2025, CVPR | 300K SID-Set + `[SEG]` maske + metin açıklama | Sentetik/yerel/gerçek ayrımında çok-görevli açıklama standardı | `arXiv:2412.04292` |

### 2.4. Eksen 4: Nicel XAI Değerlendirme Metrikleri ve Sıkıştırma / Dağılım Kayması Kararlılığı

XAI çıktılarının görsel beğeni (cherry-picking) yerine nesnel olarak değerlendirilmesi dört metrik ailesini gerektirir:

1. **Sadakat (Faithfulness) Metrikleri:**
   * **Deletion & Insertion AUC** (Petsiuk, Das & Saenko, 2018, BMVC): En önemli pikseller silindikçe olasılığın hızlı düşmesi (düşük Deletion AUC) ve eklendikçe hızlı yükselmesi (yüksek Insertion AUC).
   * **Faithfulness Correlation** (Bhatt, Weller & Moura, 2020, IJCAI): Rastgele $S$ özellik altkümelerindeki atıf toplamının, özellikler referans $\bar{x}_S$ ile değiştirildiğindeki model çıktı değişimiyle Pearson korelasyonu:
     $$\mu_F(f, g, x, S) = \operatorname{corr}\left(\frac{1}{|S|} \sum_{i \in S} g(f, x)_i,\; f(x) - f\left(x_{[x_S = \bar{x}_S]}\right)\right)$$
   * **IROF (*Iterative Removal of Features*)** (Rieger & Hansen, 2020, ICLR Workshop, `arXiv:2003.08747`): Görüntüyü algısal süper-piksel segmentlerine bölüp en önemli segmentleri sırayla veri kümesi ortalamasıyla değiştirerek OOD piksel artefaktlarını azaltır ve sınıf olasılığı düşüş alanını ölçer.
2. **Lokalizasyon ve Hizalama Metrikleri:**
   * **Pointing Game** (Zhang vd., 2016/2017): $\text{Accuracy} = \frac{\text{Hits}}{\text{Hits} + \text{Misses}}$ (maksimum atıf pikselinin ground-truth maske içine düşme oranı).
   * **Dice / IoU / F1 & Kıyaslama Araçları:** Deepfake XAI değerlendirmeleri için **Tsigos vd. (2024)** ([arXiv:2404.18649](https://arxiv.org/abs/2404.18649)), **Zhang vd. (2023)** (`xaibenchmark`, `arXiv:2310.08537`) ve 35+ nicel metriği birleştiren **Quantus** kütüphanesi (Hedström vd., 2023, [JMLR 24(34)](http://jmlr.org/papers/v24/22-0142.html)).
3. **Güvenilirlik Denetimleri (*Sanity Checks*):**
   * **Adebayo vd. (2018, NeurIPS Spotlight)** ([arXiv:1810.03292](https://arxiv.org/abs/1810.03292)): *Model Parameter Randomization Test* ve *Data Randomization Test*. Guided Backprop gibi yöntemlerin ağırlıklar rastgeleleştirilse dahi kenar dedektörü gibi davranıp testten kaldığını gösterir. *PHD-Net açısından metodolojik önemi:* `qpc_map` sabit parametresiz bir ön-işlemci olduğundan, üretilen açıklamaların yalnızca `qpc_map`'i tekrarlamayıp eğitilmiş `PhaseAttentionGate`, `LearnableFreqGate` ve `DFSC` ağırlıklarına duyarlı olduğu Adebayo testiyle doğrulanır.
4. **Sıkıştırma (H.264 CRF) ve Alan Kayması Altında Tutarlılık:**
   * H.264 blok-tabanlı DCT ve nicemleme (özellikle CRF `23 -> 32 -> 40`), yüksek frekanslı GAN/difüzyon izlerini ve birleştirme sınırlarını bastırarak standart ısı haritalarının manipüle yüz bölgesinden arka plana veya `8×8`/`16×16` makroblok gürültüsüne dağılmasına yol açar. Bu nedenle açıklamaların FF++ ↔ Celeb-DF geçişinde ve CRF `{0, 18, 23, 32, 40}` seviyelerinde IoU, SSIM ve sadakat kararlılığıyla (*Explanation Consistency*) ölçülmesi gerekir.

---

## 3. PHD-Net XAI Sinyal ve Hook Haritası

Bu bölümdeki tüm dosya yolları, sınıf/fonksiyon adları, tensör boyutları, `ablation_mode` seçenekleri ve kayıp ağırlıkları `src/` kaynak kodunun doğrudan denetimine dayanmaktadır.

### 3.1. Uçtan Uca Tensör Akışı ve Ara Sinyaller

Girdi tensörü `rgb` `(B, 3, 224, 224)` aralığında `[0, 1]` değerlidir (`PHDNet.forward`, `src/phasefreq_net.py:424-532`). `spatial_backbone` girişi için `rgb_norm = (rgb - imagenet_mean) / imagenet_std` uygulanırken (`L447`), `QuaternionPhaseCongruency`, `BlockDCT8x8` ve `ClassicalFrequencyExtractor` ham `[0, 1]` RGB tensörünü alır.

| Aşama / Modül | Kaynak Dosya & Sınıf / Satır | Sinyal / Parametre Adı | Tensör Boyutu & Aralık / Tip | XAI Anlamı (Adli Yorumu) |
| :--- | :--- | :--- | :--- | :--- |
| **QPC Ön-İşleme** | `src/phase_congruency.py` `QuaternionPhaseCongruency.forward` (L340-474) | `qpc_map` | `(B, 3, 224, 224)` `[0, 1]` (`ch0: qpc_joint`, `ch1: qpc_chrom`, `ch2: delta_phi_chrom`) | Aydınlatma/kontrasttan bağımsız birleşik faz uyumu, 2B krominans fazı ve kromatik faz dispersiyonu |
| **QPC Özet Harita** | `src/phase_congruency.py` `QuaternionPhaseCongruency.summary_map` (L477-480) | `combined` | `(B, 1, 224, 224)` `[0, 1]` (`0.50*ch0 + 0.25*ch1 + 0.25*ch2`) | Görselleştirme amaçlı tek kanallı QPC bileşkesi |
| **Uzamsal Omurga (56×56)** | `src/phasefreq_net.py` `spatial_backbone` (`edgenext_xs`, `out_indices=(0, 1, 2)`, L325-330, 453-454) | `s_56` | `(B, 32, 56, 56)` | Düşük seviyeli RGB doku ve yapısal öznitelikler |
| **Faz Dikkat Kapısı** | `src/phase_congruency.py` `PhaseAttentionGate.forward` (L504-529) & `src/phasefreq_net.py` (L460-465) | `qpc_56`, `phase_attn` (`attn_mask`), `s_56_gated`, `alpha` | `qpc_56`: `(B, 3, 56, 56)` (max-pool); `phase_attn`: `(B, 32, 56, 56)` (sigmoid); `s_56_gated`: `(B, 32, 56, 56)`; `alpha`: skaler `nn.Parameter` | `s_56 * (1 + alpha * phase_attn)` modülasyonu; `no_qpc` modunda `phase_attn=None` |
| **Uzamsal Derin Aşamalar** | `src/phasefreq_net.py` `stages_1`, `stages_2` (L467-468) | `s_28`, `s_14` | `s_28`: `(B, 64, 28, 28)`; `s_14`: `(B, 100, 14, 14)` | Faz modülasyonunun downstream hiyerarşik yayılımı |
| **8×8 Blok DCT** | `src/learnable_freq_gate.py` `BlockDCT8x8.forward` (L77-90) | `dct_blocks` | `(B, 3, 28, 28, 8, 8)` | Her `8×8` blok için ortonormal 2B DCT-II spektrumu |
| **Harmonik Enerji Oranı** | `src/learnable_freq_gate.py` `HarmonicEnergyRatio.compute_from_dct_blocks` (L97-118) | `her_map`, `her_global`, `low_energy`, `mid_energy`, `high_energy`, `mean_abs_spectrum` | `*_energy`, `her_map`: `(B, 3, 28, 28)`; `her_global`: `(B,)`; `mean_abs_spectrum`: `(B, 3, 8, 8)` | Log-fark formülasyonu: `log1p(mid_energy) - log1p(low_energy)` (`0/1e-6` tekilliği olmadan). Tüm ablasyon modlarında `her_global` `(B,)` döner |
| **Öğrenilebilir Frekans Kapısı** | `src/learnable_freq_gate.py` `LearnableFreqGate.forward` (L236-347) | `freq_gate`, `band_weight_map`, `total_gate`, `flat_dct`, `band_stack`, `raw_in`, `feat_28_base`, `her_attn`, `f_28`, `f_14` | `freq_gate`/`band_weight_map`: `(3, 8, 8)`; `total_gate`: `(1, 3, 1, 1, 8, 8)`; `flat_dct`: `(B, 192, 28, 28)`; `band_stack`: `(B, 15, 28, 28)`; `raw_in`: `(B, 207, 28, 28)`; `her_attn`/`f_28`: `(B, 96, 28, 28)`; `f_14`: `(B, 160, 14, 14)` | Öğrenilen `(3, 8, 8)` frekans katsayı maskesi, mutlak genlik koruyucu frekans akışı ve HER uzamsal kapısı (`her_attn`) |
| **Klasik Frekans (Ablasyon)** | `src/frequency_extractor.py` `ClassicalFrequencyExtractor` (L67-127) & `src/phasefreq_net.py` (L490-496) | `fft_azimuthal_profile`, `dct_band_stats`, `combined_features` | `(B, 64)`, `(B, 27)`, `(B, 91)` -> projeksiyonla `(B, 96, 28, 28)` ve `(B, 160, 14, 14)` | Yalnızca `ablation_mode == "classical_freq"` için el yapımı küresel spektral istatistikler |
| **DFSC Çapraz Kalibrasyon** | `src/phasefreq_net.py` `DynamicFreqSpatialCalibration` (L121-167, 501-502) | `freq_align`, `s_to_f_gate`, `f_to_s_gate`, `gamma_s`, `gamma_f`, `fused_28`, `fused_14` | `s_to_f_gate`: `(B, C_s, 1, 1)`, `f_to_s_gate`: `(B, 1, H, W)`, `fused_28`: `(B, 160, 28, 28)`, `fused_14`: `(B, 352, 14, 14)` | Sıfır-ilklendirmeli kalıntı (`gamma_s`, `gamma_f`) çapraz-kapılama (`h = f_spatial + freq_proj + ...`) + `bridge_28_to_14` artıksal toplamı |
| **Boyun & Sınıflandırma / CCM** | `src/phasefreq_net.py` (L390-423, 505-508) | `pooled`, `neck`, `logits`, `z_ccm` | `pooled`: `(B, 352)`; `neck`: `(B, 256)`; `logits`: `(B, 1)`; `z_ccm`: `(B, 128)` (L2-normalize) | Karar logiti (`256→1`) ve 2-katmanlı MLP (`256→256→128`) birim hiperküre $S^{127}$ kontrastif adli temsili |
| **Lokalizasyon Başlığı** | `src/phasefreq_net.py` `LocalizationHead` (L170-243, 511-521) | `fuse_28`, `decode_56`, `feat_112`, `edge_guide`, `mask_logits` | `fuse_28`: `(B, 96, 28, 28)`; `decode_56`: `(B, 48, 56, 56)`; `feat_112`/`edge_guide`: `(B, 24, 112, 112)`; `mask_logits`: `(B, 1, 224, 224)` | DW-ayrılabilir FPN: `s_56_gated` (`56×56`) skip bağlantısı ve `112×112` doğrudan 3-kanallı `qpc_map` `edge_guide` kapılamalı piksel manipülasyon haritası (`compute_mask=False` ise `None`) |

### 3.2. Doğrudan Dönüş Sözlüğü ve Forward Hook Noktaları

* **Doğrudan Dönüş Sözlüğü (`src/phasefreq_net.py:523-532`):**
  `PHDNet.forward` ekstra hook gerektirmeden `{"logits", "embedding", "mask_logits", "her_global", "fused_14", "pooled"}` sözlüğünü döndürür; `PhaseAttentionGate`'in `attn_mask` dikkat haritası bu sözlükte yer almaz (modül içinde kalır, yalnızca aşağıdaki 2. nolu `model.phase_gate` forward hook'u ile yakalanabilir).
* **Doğal Forward Hook Hedefleri (Sıfır Mimari Değişiklikle XAI Erişimi):**
  1. `model.preprocessor.qpc` → 3-kanallı `qpc_map` `(B, 3, 224, 224)` yakalar.
  2. `model.phase_gate` / `model.phase_gate.encoder` → `phase_attn` `(B, 32, 56, 56)` ve `s_56_gated` yakalar.
  3. `model.freq_branch.her_calc` & `model.freq_branch.her_spatial_gate` → log-fark `her_map` `(B, 3, 28, 28)`, `her_attn` `(B, 96, 28, 28)` ve öğrenilen `freq_gate_logits` `(3, 8, 8)` / `band_scales` `(3, 3)` parametrelerini yakalar.
  4. `model.dfsc_28` & `model.dfsc_14` (`s_to_f_gate`, `f_to_s_gate`, `out_proj[0]`): Ölçek-bazlı kanal (`(B, 64/100, 1, 1)`) ve uzamsal (`(B, 1, 28/14, 28/14)`) çapraz-kapı aktivasyonları ile PHDA uzamsal/harmonik Jacobian enerji ayrıştırmasını yakalar.
  5. `model.global_pool` (girdisi `fused_14` `(B, 352, 14, 14)`) → `src/xai_inspect.py` içinde LayerCAM atfı için son ortak uzamsal özellik katmanı olarak kullanılır.
  6. `model.localization_head.{decode_112, edge_guide}` → `112×112` yüksek çözünürlüklü adli özellik haritasını ve QPC sınır kapısını yakalar.
  7. `model.shared_neck` (`(B, 256)`) & `model.contrastive_head` (`z_ccm`, `(B, 128)`) → hiperküresel prototip ve k-NN vaka analizi için gömme katmanı.

### 3.3. `ablation_mode` Seçenekleri ve Kayıp Fonksiyonları

* **Desteklenen `ablation_mode` Seçenekleri (`PHDNet.__init__`, `src/phasefreq_net.py:275`):**
  * `"full"`: Tam çift-dallı PHD-Net (QPC + LFG + DFSC + CCM + LocalizationHead).
  * `"no_qpc"`: `phase_gate = None`, `s_56_gated = s_56`, `phase_attn = None` (QPC atlanır).
  * `"no_lfg"`: `freq_branch = None`; `f_28` ve `f_14` sıfır tensörleriyle doldurulur (yalnızca uzamsal kol).
  * `"no_dfsc"`: `dfsc_28` ve `dfsc_14` içinde `use_cross_gating = False`; çapraz kapılama yerine `out_proj(f_spatial + freq_proj)` uygulanır.
  * `"classical_freq"`: `LearnableFreqGate` yerine `ClassicalFrequencyExtractor` (64-boyutlu FFT azimutal profili + 27-boyutlu DCT bant istatistiği = 91 öznitelik) ve lineer projeksiyonlar (`classical_proj_28`, `classical_proj_14`) kullanılır.
  * `"no_ccm"`: Mimari aynıdır; eğitimde `lambda_ccm = 0.0` atanarak kontrastif kayıp kapatılır.
* **Kayıp Fonksiyonları (`src/phasefreq_net.py:559-700`, `src/train.py`):**
  * **`CrossManipulationContrastiveLoss` (`L_CCM`):** Varsayılanlar `margin = 0.15`, `real_margin = 0.65`, `temperature = 0.10`; ek olarak SBI ve veri seti sahteleri arasında yumuşak köprüleme terimi içerir.
  * **`PHDNetMultiTaskLoss`:**
    $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{BCE}}(\text{logits}, y_{\text{smooth}}) + \lambda_{\text{ccm}} \mathcal{L}_{\text{CCM}}(\mathbf{z}_{\text{ccm}}, y) + \lambda_{\text{dice}} \mathcal{L}_{\text{Loc}}(\text{mask\_logits}, M) + \lambda_{\text{rrr}} \mathcal{L}_{\text{RRR}} + \lambda_{\text{weak}} \mathcal{L}_{\text{weak}}$$
    Faz 3 varsayılanları: `lambda_dice = 1.0`, `lambda_ccm = 0.15` (3-epoch warmup), `lambda_rrr = 0.02` (`GAP-Jacobian RRR` dış-sınır gradyan bastırma), `lambda_weak_mask = 0.02` (maskesiz sahtelerde zayıf sınır/yüz önseli düzenlileştirmesi) ve `label_smoothing = 0.05`. Lokalizasyon kaybı `5×5` morfolojik sınır şeritli `WBCE + Tversky(α=0.4, β=0.6) + BoundaryDice` bileşimidir.

---

## 4. Nicel XAI Değerlendirme Protokolü ve Faz 3 Tanısal Bulguları

Bu bölüm, `src/evaluate.py`, `src/dataset.py` ve `src/xai_inspect.py` içindeki XAI ve adli değerlendirme standartlarını ve Faz 3 (`outputs/phase3/xai/xai_diagnostic_report.json`) bulgularını özetler. Eski proxy sıkıştırma betikleri kaldırıldığından (ayrıntı: `docs/reports/cleanup_and_refactoring_changelog.md` Bölüm 2.2), CRF'e bağımlı uzamsal XAI kararlılığı (Protokol 4 / ECS) `18_crf_robustness` ve `19d` kapsamında, yerel `FF_Dataset` verisi + `src/evaluate.py` üzerinden hazırlanacak yeni bir protokolle ölçülecektir.

### 4.1. Veri Kümeleri, Bölünmeler ve Maske Kuralları

| Protokol | Veri Kümesi & Alt Kümeler | Bölünme & Örneklem Kuralı (`src/dataset.py` & `src/evaluate.py`) | Resmi Maske Durumu (`has_mask`) | Değerlendirilen XAI Boyutu |
| :--- | :--- | :--- | :--- | :--- |
| **Protokol 1 (Within-Dataset)** | FF++ (`Deepfakes`, `Face2Face`, `FaceSwap`, `NeuralTextures`), `c23` + `c40` | Kimlik-ayrık 720/140/140 baz kimlik (`seed=42`, `build_or_load_ffpp_splits`); `c23`, `c40` ve birleşik `c23+c40` ayrı raporlanır | `DF`, `F2F`: `True` (maskeli); `FS`, `NT`: `False` (yalnızca pertürbasyon XAI) | Maskeli alt kümede Dice/IoU/Pointing Game + tüm alt türlerde Deletion/Insertion, Maske-CAM korelasyonu, DCT bant atfı |
| **Protokol 2 (Cross-Manipulation)** | FF++ sıfır-atış `FaceShifter` ve `DeepFakeDetection` (`c23`, `c40`) | `evaluate_protocol2_cross_manipulation` (`DFD` için `allowed_real={"actors"}`) | `DFD`: `True`; `FaceShifter`: `False` | Görülmemiş manipülasyonda sadakat, PHDA enerji dengesi ve sıfır-atış piksel lokalizasyonu |
| **Protokol 3 (Cross-Dataset)** | **Celeb-DF v2\*** alt-kümesi | Sızıntısız `518` videoluk (`178 Celeb-real + 340 Celeb-synthesis`) test alt-kümesi (`non_official_celebreal_subset_missing_youtube_real`) | `False` (resmi maske yok) | Alan kayması altında Deletion/Insertion, sınır/merkez CAM odağı ve DCT bant duyarlılığı |
| **Protokol 4 (CRF Kararlılık)** | FF++ C23 (`original`, `Deepfakes`, `Face2Face`) `libx264` CRF yeniden kodlama | `CRFS = [0, 18, 23, 32, 40]`, `CORE_CRFS = [0, 23, 40]`, sabit `YuNet` yüz kutuları | `DF`, `F2F`: kaynak maske referansı | CRF'ler arası `her_global` kararlılığı (CV% ve Cohen's $d$) ve uzamsal **Explanation Consistency Score (ECS)** |

### 4.2. Nicel XAI Metrikleri ve Uygulama Tanımları

1. **Deletion AUC ($\downarrow$) & Insertion AUC ($\uparrow$)** (Petsiuk vd., 2018):
   * Atıf haritası $A \in [0, 1]^{224 \times 224}$ önem sırasına göre adımlı dilimler hâlinde pikseller nötr referans değerle (veri kümesi kanal ortalaması / bulanık referans) değiştirilir.
   * Deletion eğrisi altındaki alan $\text{AUC}_{\text{del}} = \int_0^1 \sigma(y_{\text{logit}}(\mathbf{x}^{(t)}_{\text{del}}))\,dt$ (düşük değer daha güçlü sadakat), Insertion eğrisi $\text{AUC}_{\text{ins}} = \int_0^1 \sigma(y_{\text{logit}}(\mathbf{x}^{(t)}_{\text{ins}}))\,dt$ (yüksek değer daha güçlü sadakat) olarak ölçülür.
2. **IROF ($\uparrow$)** (Rieger & Hansen, 2020) & **Faithfulness Correlation ($\uparrow$)** (Bhatt vd., 2020):
   * IROF, görüntüyü SLIC süper-piksellerine bölerek segment bazlı silme alanını ölçer; Faithfulness Correlation $\mu_F$ ise rastgele özellik altkümelerindeki atıf toplamı ile çıktı değişimi arasındaki Pearson korelasyonunu hesaplar *(literatür standardı; `src/xai_inspect.py` kapsamı dışında tutulmuştur)*.
3. **Pointing Game ($\uparrow$) & Maske Hizalama (Dice / IoU / Maske-CAM Korelasyonu):**
   * `MASKED_MANIPULATIONS` (`Deepfakes`, `Face2Face`, `DeepFakeDetection`) için sınıflandırıcı atıf haritası $A$ (en yüksek aktivasyon pikselinin ground-truth maske $M_{\text{GT}}$ veya 3px genişletilmiş maske içine düşme oranı: `pointing_acc_exact` / `pointing_acc_dilated_3px`) ve `inside_gt_mask_frac` hesaplanır.
   * **Maske-Karar Tutarlılığı (`mask_cam_pearson`):** Sınıflandırıcı LayerCAM haritası $A$ ile `LocalizationHead` çıktısı $\sigma(\text{mask\_logits})$ arasındaki piksel düzeyi Pearson korelasyonunu ölçer.
4. **DCT 3-Bant Nedensel Atfı ($\Delta_{\text{low}}, \Delta_{\text{mid}}, \Delta_{\text{high}}$) & PHDA Enerji Oranı:**
   * `src/xai_inspect.py` içinde `dct_blocks` üzerindeki alçak (`1<=u+v<=3`), orta (`4<=u+v<=8`) ve yüksek (`9<=u+v<=14`) DCT bantları ayrı ayrı maskelenerek olasılık değişimi ($|\Delta_{\text{band}}|$) ölçülür.
   * `dfsc_14` girişindeki uzamsal ve harmonik Jacobian enerjileri üzerinden `spatial_share` ve `freq_share` oranları ayrıştırılır.
5. **CRF `{0, 18, 23, 32, 40}` Açıklama Kararlılığı (*Explanation Consistency Score* — ECS):**
   * Her CRF seviyesi $q \in \{18, 23, 32, 40\}$ için üretilen atıf haritası $A^{(q)}$ ile referans $A^{(0)}$ arasında $\text{ECS}_{\text{SSIM}}(q)$, $\text{ECS}_{\text{IoU}}(q)$ ve $\text{ECS}_{\rho}(q)$ olarak tanımlanır.
6. **Adebayo Sanity Checks (Adebayo vd., 2018):**
   * *Model Parameter Randomization* kapsamında ağ ağırlıkları rastgele yeniden başlatıldığında üretilen $A_{\text{rand}}$ ile orijinal $A_{\text{orig}}$ arasındaki Pearson ve Spearman korelasyonlarının sıfıra veya negatife düşmesi beklenir; bu test açıklamanın sabit ön-işlemciye (`qpc_map`) değil, öğrenilmiş ağ parametrelerine dayandığını doğrular.

### 4.3. Faz 3 Tanısal XAI Bulguları (`outputs/phase3/xai/xai_diagnostic_report.json`)

Aşağıdaki tablo, Faz 3 (`best_staged_phdnet_full.pt`, 32 örnek/grup, `seed=42`) üzerinde `src/xai_inspect.py` tarafından ölçülen nicel XAI sonuçlarını özetler:

| Değerlendirme Grubu | Uzamsal / Harmonik Pay (`spatial / freq`) | Merkez / Sınır Enerjisi (`central / border`) | GT Maske İçi & Pointing (`exact / 3px`) | Maske-CAM Pearson ($\uparrow$) | $|\Delta_{\text{low}}|$ / $|\Delta_{\text{mid}}|$ / $|\Delta_{\text{high}}|$ | Deletion AUC ($\downarrow$) / Insertion AUC ($\uparrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FF++ DF+F2F (`c23`)** | `0.8138 / 0.1862` | `0.7708 / 0.2292` | `0.6285` \| `1.000 / 1.000` | `0.7633` | `0.0570 / 0.0332 / 0.0634` | `0.3643` / `0.8802` |
| **FF++ DF+F2F (`c40`)** | `0.8081 / 0.1919` | `0.8096 / 0.1904` | `0.6866` \| `0.9677 / 1.000` | `0.7153` | `0.0650 / 0.0701 / 0.1071` | `0.3974` / `0.8690` |
| **P2 FaceShifter (Zero-Shot)** | `0.7894 / 0.2106` | `0.5353 / 0.4647` | `—` | `0.4867` | `0.3335 / 0.0793 / 0.1586` | `0.2804` / `0.5854` |
| **P2 DFD Fake (Zero-Shot)** | `0.8102 / 0.1898` | `0.6848 / 0.3152` | `0.4283` \| `0.6774 / 0.8065` | `0.5915` | `0.1201 / 0.0616 / 0.1125` | `0.3167` / `0.7478` |
| **P3 Celeb-DF v2\* Fake** | `0.8205 / 0.1795` | `0.6391 / 0.3609` | `—` | `0.5983` | `0.1463 / 0.0597 / 0.1706` | `0.4062` / `0.8621` |

* **Adebayo Sanity Check (`n=16`):** Rastgeleleştirme sonrası `mean_pearson = -0.6264` (`std=0.0699`), `mean_spearman = -0.4686` (`std=0.0818`) olarak ölçülmüş olup açıklamaların öğrenilmiş ağırlıklara duyarlı olduğu doğrulanmıştır.
* **Temel Gözlemler:** Tüm sahte gruplarda `ins_auc >> del_auc` tutarlılığı korunmuş; yüksek-frekans DCT duyarlılığı (`|Δ_high|`) ağır `c40` sıkıştırmada (`0.1071`) ve çapraz veri kümesi Celeb-DF v2\*'de (`0.1706`) aktif spektral katkı sağlamıştır.

---

## 5. Doğrulanmış Kaynakça

1. Adebayo vd. (2018). *Sanity Checks for Saliency Maps*. NeurIPS Spotlight. https://arxiv.org/abs/1810.03292
2. Aghasanli, Kangin & Angelov (2023). *Interpretable-through-prototypes deepfake detection for diffusion models*. ICCVW (DFAD). https://openaccess.thecvf.com/content/ICCV2023W/DFAD/papers/Aghasanli_Interpretable-Through-Prototypes_Deepfake_Detection_For_Diffusion_Models_ICCVW_2023_paper.pdf
3. Bhatt, Weller & Moura (2020). *Evaluating and Aggregating Feature-based Model Explanations*. IJCAI.
4. Chen vd. (2019). *This Looks Like That: Deep Learning for Interpretable Image Recognition* (ProtoPNet). NeurIPS Spotlight. https://arxiv.org/abs/1806.10574
5. Frank, Eisenhofer, Schönherr, Fischer, Kolossa & Holz (2020). *Leveraging Frequency Analysis for Deep Fake Image Recognition*. ICML. https://arxiv.org/abs/2003.08685
6. Gowrisankar & Thing (2024). *An adversarial attack approach for eXplainable AI evaluation on deepfake detection models*. Computers & Security (Elsevier). https://arxiv.org/abs/2312.06627 | https://doi.org/10.1016/j.cose.2023.103684
7. Hedström vd. (2023). *Quantus: An Explainable AI Toolkit for Responsible Evaluation of Neural Network Explanations and Beyond*. JMLR 24(34):1–11. http://jmlr.org/papers/v24/22-0142.html
8. Huang vd. (2025). *SIDA: Social Media Image Deepfake Detection, Localization and Explanation with Large Multimodal Model*. IEEE/CVF CVPR (`arXiv:2412.04292`).
9. Kashiani, Talemi & Afghah (2025). *FreqDebias: Towards Generalizable Deepfake Detection via Consistency-Driven Frequency Debiasing*. CVPR. https://openaccess.thecvf.com/content/CVPR2025/html/Kashiani_FreqDebias_Towards_Generalizable_Deepfake_Detection_via_Consistency-Driven_Frequency_Debiasing_CVPR_2025_paper.html | https://arxiv.org/abs/2509.22412
10. Koh vd. (2020). *Concept Bottleneck Models*. ICML. https://arxiv.org/abs/2007.04612
11. Liu, Li, Zhou, Chen, He, Xue, Zhang & Yu (2021). *Spatial-Phase Shallow Learning: Rethinking Face Forgery Detection in Frequency Domain* (SPSL). CVPR. https://openaccess.thecvf.com/content/CVPR2021/html/Liu_Spatial-Phase_Shallow_Learning_Rethinking_Face_Forgery_Detection_in_Frequency_Domain_CVPR_2021_paper.html | https://arxiv.org/abs/2103.01856
12. Lv vd. (2024). *DomainForensics: Exposing Face Forgery Across Domains via Bi-Directional Adaptation*. IEEE TIFS, Vol. 19, pp. 7275–7289. https://doi.org/10.1109/TIFS.2024.3426317
13. Miao, Tan, Chu, Liu, Hu & Yu (2023). *F²Trans: High-Frequency Fine-Grained Transformer for Face Forgery Detection*. IEEE TIFS, Vol. 18, pp. 1039–1051. https://doi.org/10.1109/TIFS.2022.3233774
14. Nguyen vd. (2019). *Multi-task Learning For Detecting and Segmenting Manipulated Facial Images and Videos*. IEEE BTAS (`arXiv:1906.06876`).
15. Petsiuk, Das & Saenko (2018). *RISE: Randomized Input Sampling for Explanation of Black-box Models*. BMVC.
16. Pino, Carman & Bestagini (2021). *What's wrong with this video? Comparing Explainers for Deepfake Detection*. arXiv. https://arxiv.org/abs/2105.05902
17. Qian, Yin, Li & Jia (2020). *Thinking in Frequency: Face Forgery Detection by Mining Frequency-aware Clues* (F3-Net). ECCV. https://arxiv.org/abs/2007.09355
18. Rieger & Hansen (2020). *IROF: a low resource evaluation metric for explanation methods*. ICLR Workshop (`arXiv:2003.08747`).
19. Shi, Chen, Jia, Zhang, Lu & Yang (2025). *Customized Transformer Adapter With Frequency Masking for Deepfake Detection* (CUTA). IEEE TIFS, Vol. 20, pp. 5904–5918. https://doi.org/10.1109/TIFS.2025.3574983
20. Tan, Zhao, Wei, Gu, Liu & Wei (2024). *Frequency-Aware Deepfake Detection: Improving Generalizability through Frequency Space Learning* (FreqNet). AAAI. https://arxiv.org/abs/2403.07240
21. Trinh, Tsang, Rambhatla & Liu (2021). *Interpretable and Trustworthy Deepfake Detection via Dynamic Prototypes* (DPNet). IEEE/CVF WACV. https://arxiv.org/abs/2006.15473
22. Tsigos, Apostolidis, Baxevanakis, Papadopoulos & Mezaris (2024). *Towards Quantitative Evaluation of Explainable AI Methods for Deepfake Detection*. ACM MAD'24 (ICMR '24). https://arxiv.org/abs/2404.18649
23. Tsoumplekas vd. (2026). *DF-CBM: Region-Aware Concept Bottleneck Models for Deepfake Detection*. ECCV AI4MFDD Workshop (`arXiv:2609.35096`).
24. Wolter, Blanke, Heese & Garcke (2022). *Wavelet-Packets for Deepfake Image Analysis and Detection*. Machine Learning (ECML PKDD), Vol. 111, pp. 4295–4327. https://doi.org/10.1007/s10994-022-06225-5 | https://arxiv.org/abs/2106.09369
25. Xu vd. (2025). *FakeShield: Explainable Image Forgery Detection and Localization via Multi-modal Large Language Models*. ICLR (`arXiv:2410.02761`).
26. Zhang vd. (2016/2017). *Top-Down Neural Attention by Excitation Backprop* (Pointing Game). ECCV / IJCV.
27. Zhang vd. (2023). *XAI Benchmark for Visual Explanation* (`xaibenchmark`, `arXiv:2310.08537`).
28. Zhang vd. (2024). *ForgeryGPT: A Multimodal LLM for Interpretable Image Forgery Detection and Localization*. `arXiv:2410.10238`.
29. Zhao, Zhou, Chen, Wei, Zhang & Yu (2021). *Multi-Attentional Deepfake Detection*. CVPR. https://openaccess.thecvf.com/content/CVPR2021/html/Zhao_Multi-Attentional_Deepfake_Detection_CVPR_2021_paper.html | https://arxiv.org/abs/2103.02406
