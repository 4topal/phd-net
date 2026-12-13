# PHD-Net Deney ve Değişiklik Günlüğü (*Experiment Changelog*)

Bu dosya, PHD-Net üzerinde yapılan her eğitim fazındaki kod, mimari, veri, kayıp fonksiyonu, değerlendirme ve XAI değişikliklerini kronolojik ve karşılaştırılabilir biçimde kayıt altına alır.

---

## Özet Karşılaştırma Tablosu

| Faz / Koşu | Tarih | Git Commit | Parametre | En İyi Ep | P1 FF++ V-AUC (`c23 / c40`) | P1 Kare-AUC | P1 Test PixDice / IoU | P2 FaceShifter V-AUC (`c23`) | P2 DFD V-AUC (`c23`) | P3 Celeb-DF v2 V-AUC (`F-AUC`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v1 Baz Çizgi** | 2026-11-13 | `0c7ed19` | `3,002,555` (`3.00M`) | Ep 5 | `0.9833` (`0.9899 / 0.9756`) | `0.9251` | `0.7553 / 0.6944` | `0.7797` (`—`) | `0.7161` (`—`) | `0.8488` (`0.8031`) |
| **Faz 1** | 2026-11-30 | `7c2c8b1` | `1,854,287` (`1.85M`) | Ep 8 | **`0.9916`** (**`0.9951 / 0.9863`**) | `0.9322` | `0.7978 / 0.7303` | `0.7758` (`—`) | `0.7232` (`—`) | `0.8719` (`0.8305`) |
| **Faz 2 (`P1–P6`)** | 2026-11-30 | `85feb15` | `1,505,565` (`1.51M`) | Ep 9 *(bileşik)* | `0.9812` (`0.9861 / 0.9738`) | **`0.9350`** | `0.8285 / 0.7497` | `0.7859` (`0.7915`) | `0.7113` (`0.7791`) | `0.8898` (**`0.8421`**) |
| **Faz 2B (`P7` + Aşamalı S2)** | 2026-12-01 | *yerel (commit yok)* | `1,505,565` (`1.51M`) | Ep 9 + S2 Ep 4 | `0.9856` (`0.9881 / 0.9824`) | `0.9343` | `0.8483 / 0.7745` | `0.7735` (`0.7651`) | `0.7054` (`0.7792`) | `0.8804` (`0.8359`) |
| **Faz 3 (Adil Cetvel + LFG/HER/SBI/Sampler)** | 2026-12-02 | *yerel (commit yok)* | **`1,505,559` (`1.51M`)** | Ep 10 + S2 Ep 6 | `0.9783` (`0.9857 / 0.9690`) | `0.9333` | **`0.8783 / 0.8083`** | **`0.7901`** (**`0.8022`**) | **`0.7330`** (**`0.8076`**) | **`0.8934`**\* (`0.8393`) |

---

## Faz 0 — v1 Baz Çizgi (`outputs/checkpoints/`, `outputs/logs/`)
* **Commit:** `0c7ed19`
* **Kurulum:** `EdgeNeXt-XS` (4 aşama yüklü, `stages_3` forward'da ölü `1.15M` param), doğrusal `contrastive_head`, `28+14` `LocalizationHead`, rastgele elips/poligon SBI (`sbi_prob=0.35` sampler sonrası), beyaz gürültülü `RandomErasing`, `weight_decay=1e-2` ayrım yapılmadan tüm parametrelere, EMA yok, `min_epochs` yok.
* **Sonuç & Teşhis:** Epoch 5'te yüksek LR (`2.80e-4`) tepesinde donup Epoch 10'da erken durdu (JSON bug'ı yüzünden Ep 10 yazılmadı). `best` Video-AUC `0.9792`, Test PixDice `0.7553`, Celeb-DF v2 Video-AUC `0.8488`.

---

## Faz 1 — Eğitim, Veri ve Parametre Temizliği (`outputs/phase1/`)
* **Tarih:** 2026-11-30 | **Commit:** `7c2c8b1`
* **Eğitim Süresi:** `16,177.8 sn` (~4.49 saat, 16 epoch, Ep 16'da `patience=8/8` ile erken durma, `~1009 sn/epoch`).

### Yapılan Değişiklikler
1. **`src/phasefreq_net.py`:**
   * `timm.create_model(..., out_indices=(0, 1, 2))` ile ölü `stages_3` budandı (`3,002,555 → 1,854,287` param, `-38.2%`).
   * `PHDNetMultiTaskLoss`: `DiceLoss` yalnızca pozitif (`target.sum() > 0`) maskelerde hesaplanacak şekilde düzeltildi; `BCE` tüm `has_mask=True` örneklerde korundu.
   * `PHDNet.__init__`: yapılandırılabilir `dropout` parametresi eklendi.
2. **`src/dataset.py`:**
   * `BalancedBatchSampler` + `DeepfakeFaceDataset`: Deterministik **`%50 Gerçek (32) / %25 Veri Seti Sahtesi (16) / %25 SBI (16)`** batch dengesi kuruldu (eski `%32.5 / %67.5` sapma giderildi).
   * `RandomErasing`: beyaz gürültü yerine görüntünün kanal ortalaması rengiyle dolgu yapıldı.
   * `jpeg_sim_prob`: `0.30 → 0.45`, kalite aralığı `[50, 95] → [35, 95]`.
3. **`src/train.py`:**
   * `AdamW` 4-gruplu `no_decay` ayrımı (`bias`, normlar, `alpha`, `freq_gate_logits`, `band_scales` için `wd=0.0`).
   * `ModelEMA (decay=0.999)` + `eta_min=1e-6` kosinüs tabanı + `min_epochs=12`, `early_stop_patience=8`.
   * Doğrulamada `val_bce`, `val_ccm`, `val_dice`, `val_pixel_dice`, `val_pixel_iou` loglandı ve erken durdurma JSON yazım sırası düzeltildi.
4. **`src/evaluate.py`:** Eski `stages_3` içeren checkpoint'ler için `strict=False` uyumluluk filtresi eklendi.

### Faz 1 Sonuçları ve XAI Teşhisi (`outputs/phase1/xai/xai_diagnostic_report.json`)
* **Kazanımlar:** P1 FF++ Video-AUC `0.9833 → 0.9916` (`c23=0.9951`, `c40=0.9863`), Test PixDice `0.7553 → 0.7978`, Celeb-DF v2 Video-AUC `0.8488 → 0.8719`.
* **XAI & Kök Neden Bulguları:**
  * `LFG` karar payı yalnızca `%12.6–13.7` idi ve `mid`/`high` DCT bantları neredeyse ölüydü (`|Δ_mid| ≈ 0.003–0.007`, `|Δ_high| ≈ 0.001–0.003`).
  * `Val PixDice` Ep 14'te `0.8730` görmesine rağmen `best` Ep 8'den (`0.8139`) seçilmişti.
  * `val_loader(shuffle=False)` nedeniyle `val_ccm = 0.0037` yanlış ölçülüyordu.

---

## Faz 2 (`P1–P6`) — Genelleme, FPN Maske ve Frekans Uyanışı (`outputs/phase2/`)
* **Tarih:** 2026-12-01 | **Eğitim Süresi:** `16,989.5 sn` (~4.72 saat, 17 epoch, `~996 sn/epoch`).
* **Kaydedilen Modeller:** `best_phdnet_full.pt` (Ep 9, `Forensic=0.9485`), `best_cls_phdnet_full.pt` (Ep 6, `Val V-AUC=0.9863`), `best_loc_phdnet_full.pt` (Ep 16, `Val PixDice=0.8678 / IoU=0.7968`).

### Yapılan Değişiklikler
1. **`src/learnable_freq_gate.py` (`P3` Domain-Invariant LFG):**
   * `InstanceNorm2d(192, affine=False)` ile görüntü-içi uzamsal DCT Z-normalizasyonu, `her_map_norm` (+3 kanal, `raw_freq_dim=207`), `band_scales` üst sınırı `max=2.0`, ve eğitimde AC `FreqDrop(p=0.20)`.
2. **`src/phase_congruency.py`:** `PhaseAttentionGate` girişine `InstanceNorm2d(3, affine=True)` (`qpc_norm`) eklendi.
3. **`src/phasefreq_net.py` (`P4` + `P5` + `P6`):**
   * **`P6` Sıfır-Başlangıçlı Kalıntı `DFSC`:** Ağır `concat(2C)` bloğu kaldırılıp `gamma_s, gamma_f = 0` başlatmalı kalıntı çapraz kapılama + paylaşımlı `out_proj` eklendi (`-195.6K` param).
   * **`P4` DW-Separable FPN `LocalizationHead`:** Yoğun `fuse_28` (`221K`) hafifletildi (`-219.4K` param), **`s_56_gated` (`56×56`) skip bağlantısı** ve **`112×112` doğrudan 3-kanallı `qpc_map` `edge_guide`** eklendi.
   * **`P4` Kayıp:** $5\times 5$ morfolojik sınır şeritli `WBCE + Tversky(α=0.4, β=0.6) + BoundaryDice`.
   * **`P5` MLP `L_CCM`:** `contrastive_head` `256→256→128` 2-katmanlı MLP'ye yükseltildi (`+66K` param), `real_margin: 0.85 → 0.65`, `SBI`–veri seti sahtesi yumuşak köprüleme terimi eklendi. `her_global` boyutu tüm ablasyonlarda `1B` eşitlendi.
4. **`src/dataset.py` (`P2` Anatomik-Spektral SBI):**
   * Kanonik 14-nokta yüz konturu $\cap$ `YCrCb` Mahalanobis cilt maskesi (`%25` üst/alt bölgesel alt-maske), mikro-afin (`±2.5°, ±3px`), `%70` `copy2` downscale-upscale (`64–144px → 224px`), hafif Lab kayması ve `is_sbi` bayrağı eklendi.
5. **`src/train.py` (`P1` + Warmup):**
   * `lambda_ccm` varsayılanı `0.15` + 3-epoch doğrusal warmup; dengeli alt-örneklemle gerçek `val_ccm` hesabı; `forensic_score = 0.75 * V_AUC + 0.25 * PixDice` ile `best`, ayrıca ayrı `best_cls` ve `best_loc` kaydı; `no_decay` listesine `gamma` ve `qpc_norm` eklendi.
6. **`src/evaluate.py` & `src/xai_inspect.py`:**
   * Protokol 2 (`FaceShifter`, `DeepFakeDetection`) için `compression_c23` / `compression_c40` kırılımları ve DFD üzerinde sıfır-atış `pixel_localization` (`collect_masks=True`) açıldı.
   * `xai_inspect.py` kalıntı `dfsc_14` hook'u ile güncellendi.

### Faz 2 Sonuçları ve XAI Değişimi (`outputs/phase2/xai/xai_diagnostic_report.json`)
* **Celeb-DF v2:** Video-AUC **`0.8719 → 0.8898`** (`+1.79`), Kare-AUC **`0.8305 → 0.8421`**, Opt-F1 **`0.8431 → 0.8730`**, Sabit F1(0.5) **`0.7138 → 0.7987`**.
* **FF++ Test Lokalizasyonu:** Test PixDice **`0.7978 → 0.8285`** (`+3.07`), IoU **`0.7303 → 0.7497`** (`best_loc` doğrulamada `0.8678`).
* **Protokol 2 (`c23 / c40` ayrımıyla):** FaceShifter birleşik **`0.7859`** (`c23=0.7915, c40=0.8113`), DFD `c23` Video-AUC **`0.7791`** (birleşik `0.7113`, çünkü `c40=0.6197`), DFD Sıfır-Atış PixDice **`0.4429`**.
* **XAI Uyanışı:** Harmonik (`LFG`) karar payı `%12.6–13.7 →` **`%19.5–22.8`**; `|Δ_mid|` ve `|Δ_high|` DCT etkileri **`3.3× – 7.9×`** arttı; Pointing Game (`FF++ c23 = 1.000`, `DFD = 0.774`); Adebayo Sanity (`Pearson = -0.523`, `Spearman = -0.388`).
* **Açık İyileştirme Alanı:** `border_energy_frac` (`%19–28 → %36–48`) arttığı için bir sonraki aşamada **`GAP-Jacobian RRR` (`P7`)** + **Aşamalı `LocalizationHead` İnce Ayarı** değerlendirilebilir.

---

## Faz 2B — `P7` Nedensel Regülarizasyon + İki Aşamalı Eğitim (`outputs/phase2b/`)
* **Tarih:** 2026-12-01 | **Commit:** *yerel değişiklikler (henüz commit edilmedi)*
* **Eğitim Süresi:** `24,128.7 sn` (~6.70 saat) — **Stage 1:** 17 epoch (`~1103 sn/epoch`, Ep 17'de `patience=8/8` erken durma; `best_cls` Ep 9 `Video-AUC=0.9891`, `best_loc` Ep 16 `PixDice=0.8714`); **Stage 2:** 6 epoch (`~897 sn/epoch`, `best_staged` S2 Ep 4 `PixDice=0.8592 / IoU=0.7830`, `Val Video-AUC=0.9891` sıfır kayma).

### Yapılan Değişiklikler
1. **`src/phasefreq_net.py` (`P7` + Stage 2 Modu):**
   * `PHDNet.forward` ara sözlüğüne `"fused_14"` ve `"pooled"` eklendi; `loc_only=True` desteklendi.
   * **GAP-Jacobian RRR (`lambda_rrr=0.10`):** Maskeli sahte örneklerde sınıflandırma mantığının dış arka plan / sınır gradyan enerjisini (`(1 - M_face_14)`) bastıran uzamsal gradyan cezası (`train_rrr: 0.3775 → 0.0145`).
   * **Zayıf Sınır Bastırma & Yüz Önseli (`lambda_weak_mask=0.05`):** Maskesiz sahte örneklerde 12px dış çerçeve bastırma ve `a_14` dikkat önseli ile tek yönlü taşma önleme (`train_weak: 0.2036 → 0.0054`).
2. **`src/train.py` (Aşamalı Eğitim — Stage 2):**
   * `--lambda_rrr`, `--lambda_weak_mask`, `--stage2_loc_epochs` (6), `--stage2_lr` (`3e-4`), `--freeze_backbone_for_loc` eklendi.
   * `run_stage2_loc_finetune` ile Stage 1'in `best_cls` (Ep 9) modeli yüklenip omurga/LFG/PHDA/QPC/sınıflandırma başlığı tamamen dondurularak (`model.eval()`, sadece `localization_head.train()`, `decay=87088, no_decay=1121`) yalnız konumlandırma başlığı eğitildi ve `best_staged_phdnet_full.pt` kaydedildi.

### Faz 2B (`best_staged_phdnet_full.pt`) Sonuçları ve XAI Değişimi (`outputs/phase2b/`)
* **Stage 2 Sıfır Kayma Doğrulaması:** 6 Stage 2 epoch'unun tamamında `Val Video-AUC = 0.9891` ve `Kare-AUC = 0.9327` birebir korundu; `Val PixDice` Ep 9'daki `0.8411`'den S2 Ep 4'te **`0.8592`**'ye (`IoU: 0.7623 → 0.7830`) yükseldi.
* **Protokol 1 (FF++ Test):** Birleşik Video-AUC **`0.9856`** (`c23=0.9881`, `c40=0.9824`), EER **`0.0305`**, Opt-F1 **`0.9696`**; **Test PixDice `0.8285 → 0.8483`** (`+0.0198`) ve **IoU `0.7497 → 0.7745`** (`+0.0248`).
* **Protokol 2 (Cross-Manipulation):** FaceShifter Video-AUC `0.7735` (`c23=0.7651`, `c40=0.8091`); DFD Video-AUC `0.7054` (`c23=0.7792`, `c40=0.6149`); **DFD Sıfır-Atış Piksel Lokalizasyonu `Dice = 0.4429 → 0.4932`** (`+0.0503`) ve **`IoU = 0.3396 → 0.3786`** (`+0.0390`).
* **Protokol 3 (Celeb-DF v2):** Video-AUC `0.8804` (`EER=0.2141`, `Opt-F1=0.8576`), Kare-AUC `0.8359` (`Opt-F1=0.8149`).
* **Hız Benchmark:** `fast_detection_no_mask = 7.49 ms` (`133.6 FPS`), `forensic_localization_with_mask = 8.72 ms` (`114.7 FPS`).
* **XAI (`outputs/phase2b/xai/xai_diagnostic_report.json`):** `P7` RRR etkisiyle özellikle FF++ sahtelerinde sınır enerjisi belirgin biçimde düştü (`ffpp_df_f2f_c23`: `border_energy_frac = 0.2662`, `central_face_frac = 0.7338`, `pointing_acc_exact = 1.000`, `mask_cam_pearson = 0.6470`, `del_auc = 0.9269`; `ffpp_df_f2f_c40`: `border_energy_frac = 0.3771`, `pointing_acc_exact = 0.9677`; `p2_dfd_fake`: `border_energy_frac = 0.4540`, `pointing_acc_exact = 0.6129` / `dilated_3px = 0.7419`; `p3_celebdf_fake`: `border_energy_frac = 0.4551`, `mask_cam_pearson = 0.4336`). Adebayo Sanity (`Pearson = -0.6098`, `Spearman = -0.3142`); LFG karar payı `%17.94–23.20`.

---

## Faz 3 — Ölçüm Dürüstlüğü + 3 Yapısal Öğrenme Engelinin Giderilmesi (`outputs/phase3/`)
* **Tarih:** 2026-12-02 | **Commit:** *yerel değişiklikler (henüz commit edilmedi)*
* **Eğitim Süresi:** `22,936.9 sn` (~6.37 saat) — **Stage 1:** 16 epoch (`~1096 sn/epoch`, Ep 16'da `patience=8/8` erken durma; `best_cls` Ep 10 `Video-AUC=0.9829`, `best_loc` Ep 15 `PixDice=0.8806` / Ep 16 `IoU=0.8104`, `best_forensic` Ep 8 `0.9545`); **Stage 2:** 6 epoch (`~891 sn/epoch`, `best_staged` S2 Ep 6 `Val PixDice=0.8763 / IoU=0.8057`, `Val Video-AUC=0.9829` & `Val EER=0.0580` sıfır ULP kayma).

### Yapılan Değişiklikler
1. **Frekans & Faz Mimarisi (`src/learnable_freq_gate.py`, `src/phase_congruency.py`):**
   * `LearnableFreqGate` içindeki `self.dct_norm` (`InstanceNorm2d(192)`) ve `PhaseAttentionGate` içindeki `self.qpc_norm` (`InstanceNorm2d(3)`) kaldırıldı (`QPC` `224×224` korundu; toplam parametre `1,505,559`).
   * `HER` `0 / 1e-6` tekilliği giderilerek sınırlı log-fark (`log1p(mid) - log1p(low)`, `log1p(high) - log1p(low)`) formülüne geçildi.
2. **Veri Hattı (`src/dataset.py`):**
   * **3 Modlu Çok-Bölgeli SBI:** `%40` tam yüz kabuğu $\cap$ cilt, `%30` anatomik alt-bölge (göz/kaş, ağız/çene, burun/orta yüz, sol/sağ yanak), `%30` yerel DFD benzeri dikdörtgen/poligon yama (`sigma ∈ [1.5, 7.0]`).
   * **`BalancedBatchSampler` %50 Atlama Düzeltmesi:** `32 Real + 12 SBI + 20 FF++ Fake` (`5`/manipülasyon) ve epoch'lar arası kalıcı havuz işaretçileri (`_fake_pools`/`_fake_ptrs`) ile tüm FF++ sahte karelerinin sıfır açlıkla taranması.
   * `check_celebdf_official_status` eklendi.
3. **Kayıp & Stage 2 Düzeltmeleri (`src/phasefreq_net.py`, `src/train.py`):**
   * `lambda_rrr = 0.02`, `lambda_weak_mask = 0.02`; Stage 2'de `PHDNet.classify_from_pooled` ile `l_contain` yeniden etkinleştirildi (`train_weak = 0.0058`).
   * `ModelEMA.update(..., only_trainable=True)` ile donuk ağırlıklardaki float32 ULP kayması sıfırlandı; `compute_eer` doğrusal ROC kesişim enterpolasyonuna geçirildi.
4. **Değerlendirme & XAI Dürüstlüğü (`src/evaluate.py`, `src/xai_inspect.py`):**
   * Test seti eşik sızıntısı (`opt_f1`/`opt_accuracy`) tamamen kaldırıldı; yalnızca `FF++ val` üzerinde kalibre edilen `val_frame_thresh=0.6029` / `val_video_thresh=0.5440` sabit olarak tüm protokollere taşındı.
   * Boş GT maskeleri filtrelendi ve `label=0` gerçek yüz maske yanlış-pozitif oranları (`real_mask_mean_prob`, `real_mask_fp_pixel_rate`) eklendi; P2 `class_balance` + dengeli 8-kare `balanced_frame_metrics` ve P3 `official_518_test_list=False` (`non_official_celebreal_subset_missing_youtube_real`) açık etiketi eklendi.
   * `xai_inspect.py` silme tabanı nötr ortalama-piksele çevrildi (`ins_auc >> del_auc` fiziksel tutarlılık sağlandı) ve dinamik `--title_prefix` eklendi.

### Faz 3 (`best_staged_phdnet_full.pt`) Sonuçları ve XAI Değişimi (`outputs/phase3/`)
* **Stage 2 Sıfır Kayma Doğrulaması:** 6 Stage 2 epoch'unun tamamında `Val Video-AUC = 0.9829` ve `Val EER = 0.0580` (tüm kare/video metrikleriyle birlikte) bit düzeyinde sabit kalırken `Val PixDice` `0.8592 → 0.8763` (`IoU: 0.7867 → 0.8057`) yükseldi.
* **Protokol 1 (FF++ Test):** Birleşik Video-AUC `0.9783` (`c23=0.9857`, `c40=0.9690`), `F1@0.50 = 0.9363`, `F1@Val = 0.9406`; **Test PixDice `0.8483 → 0.8783`** (`IoU: 0.7745 → 0.8083` — kör merkez maskesini (`0.8691`) geçti) ve **Gerçek Yüz Maske FP = `%4.99`** (`RealMaskMean = 0.0543`).
* **Protokol 2 (Sıfır-Atış Cross-Manipulation — Plato Kırıldı):**
  * **FaceShifter:** Video-AUC **`0.7735 → 0.7901`** (`c23: 0.7651 → 0.8022`, `c40 = 0.8078`), `F1@0.50: 0.3658 → 0.5640`, dengeli Kare-AP `0.7319`.
  * **DeepFakeDetection:** Video-AUC **`0.7054 → 0.7330`** (`c23: 0.7792 → 0.8076`, `c40: 0.6149 → 0.6390`), **Sıfır-Atış Piksel Lokalizasyonu `Dice: 0.4932 → 0.5504` / `IoU: 0.3786 → 0.4312`** (`+5.72` Dice, `RealMaskFP = %13.38`).
* **Protokol 3 (Celeb-DF v2 — `*non_official_celebreal_subset_missing_youtube_real`):** Video-AUC **`0.8804 → 0.8934`** (tüm fazların en yükseği), `EER = 0.1910`, `F1@0.50 = 0.8525`, `F1@Val(τ=0.54) = 0.8502`, Kare-AUC `0.8393`.
* **Hız Benchmark:** `fast_detection_no_mask = 7.33 ms` (`136.4 FPS`), `forensic_localization_with_mask = 7.36 ms` (`135.9 FPS`).
* **XAI (`outputs/phase3/xai/xai_diagnostic_report.json`):**
  * **Frekans Kolu Nedensel Uyanışı:** `|Δ_high|` etkileri **5× – 24×** sıçradı (`ffpp_c23: 0.0063 → 0.0634`, `ffpp_c40: 0.0074 → 0.1071`, `FaceShifter: 0.0066 → 0.1586`, `DFD: 0.0220 → 0.1125`, `Celeb-DF: 0.0215 → 0.1706`); `delta_low` patlaması giderildi.
  * **Fiziksel Silme/Ekleme Tutarlılığı:** Tüm gruplarda `ins_auc >> del_auc` (`ffpp_c23: 0.8802 vs 0.3643`, `ffpp_c40: 0.8690 vs 0.3974`, `DFD: 0.7478 vs 0.3167`, `Celeb-DF: 0.8621 vs 0.4062`).
  * **CAM Odağı:** `ffpp_c23` `border=0.2292, inside_gt=0.6285, pearson=0.7633`; `ffpp_c40` `border=0.1904, inside_gt=0.6866, pearson=0.7153`; `DFD` `border=0.3152, inside_gt=0.4283, pointing_dilated=0.8065, pearson=0.5915`; Adebayo Sanity `Pearson = -0.6264`, `Spearman = -0.4686`.
