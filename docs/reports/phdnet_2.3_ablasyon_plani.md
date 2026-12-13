# PHD-Net (`phdnet_2.3`) — Tam Yayın Paketi Ablasyon Planı

**Hedef Sürüm:** `phdnet_2.3` (`1,505,559` parametre / `1.51M`, EdgeNeXt-XS + QPC + LFG/HER + Kalıntı DFSC + DW-FPN LocalizationHead + 3-Modlu SBI + İki Aşamalı Eğitim)  
**Amaç:** Related Works ve SOTA kıyaslamasına geçmeden önce `phdnet_2.3` mimarisinin, kayıp fonksiyonlarının, veri hattının ve eğitim stratejisinin her bir bileşeninin katkısını **tek tip, adil ve sızıntısız ölçüm protokolüyle** bilimsel olarak kanıtlamak.  
**Çıktı Politikası:** Her ablasyon koşusunun ağırlıkları (`checkpoints/`), eğitim/değerlendirme logları (`logs/`), kayıp grafikleri (`figures/`) ve XAI çıktıları (`xai/`) kendi alt klasöründe izole olarak saklanır.  
**Yürütme Sırası:** Önce tüm eğitim koşuları art arda tamamlanır (her eğitim sonrası yalnızca ~3 sn süren CPU `figures/loss_curves.png` çizilir). Tüm `evaluate.py`, `xai_inspect.py`, sıfır-eğitimli test-zamanı teşhisleri ve **nihai karşılaştırmalı analiz raporları** eğitimlerin tamamı bittikten sonra topluca çalıştırılacaktır.

---

## 1. Toplam Eğitim Bütçesi Özeti

| Katman | Kapsam | Yeni Eğitim Sayısı | Sadece Eval / Test | Tahmini GPU Süresi *(RTX 5080, ~6.3 sa/koşu)* |
| :--- | :--- | :---: | :---: | :---: |
| **Referans** | `phdnet_2.3` (`full`, `seed=42`) | **0** *(mevcut)* | 1 *(grafik & kopya)* | ~0.1 saat |
| **Katman 1** | Çekirdek Mimari Ablasyonları | **4** | — | ~25.2 saat |
| **Katman 2** | Kayıp Fonksiyonu & Aşamalı Eğitim | **3** | 1 (`07_no_stage2`) | ~17.5 saat |
| **Katman 3** | İç-Tasarım & Veri Hattı (SBI/QPC/LFG/Loc) | **7** | — | ~44.1 saat |
| **Katman 4** | Çoklu Tohum (Multi-Seed) & Test-Zamanı Teşhisleri | **2** | 5 (`18_crf` + 4 sıfır-eğitimli test) | ~13.5 saat |
| **TOPLAM** | **Tam Yayın Paketi** | **16 Yeni Eğitim** *(9/16 bitti, 7 kaldı)* | **7 Eval / Test-Zamanı Analiz** | **~100 saat (~4.2 gün)** |

> **Not:** `08_no_loc` koşusunda Stage 2 lokalizasyon ince ayarı olmadığı için ~4.5 saat sürer. Mevcut `00_full_ref` (`seed=42`) dahil edildiğinde toplam **17 eğitilmiş model** elde edilir.

---

## 2. Dizin Yapısı ve İzolasyon Standardı

Tüm ablasyon çıktıları proje kökündeki `ablations/` dizini altında tutulur:

```text
d:\phd-net\ablations\
├── ABLATION_PLAN.md              # Bu plan ve durum takip dosyası
├── 00_full_ref\                  # phdnet_2.3 referans (seed=42, mevcut ağırlık & loglar)
│   ├── checkpoints\
│   ├── logs\
│   ├── figures\                  # loss_curves.png (Stage 1 + Stage 2)
│   └── xai\
├── 01_no_qpc\                    # ... her koşu için aynı 4 alt klasör
├── 02_no_lfg\
...
├── 17_full_seed2026\
├── 18_crf_robustness\            # H.264 CRF sıkıştırma dayanıklılığı çıktıları
├── 19_test_time_diagnostics\     # Sıfır-eğitimli test-zamanı ablasyonları (maliyet, perturbation, DFD kör maske, ECS/CAM-IoU)
└── final_reports\                # (En son oluşturulacak) nihai analiz raporları ve makale tabloları
```

Her eğitim koşusu sonunda ilgili klasörde **zorunlu olarak** şu 4 ürün bulunur:
1. `checkpoints/`: `best_phdnet_*.pt`, `best_cls_phdnet_*.pt`, `best_loc_phdnet_*.pt`, `best_staged_phdnet_*.pt`, `latest_phdnet_*.pt`
2. `logs/`: `train_history_*.json`, `eval_staged.json`, `roc_staged.npz`
3. `figures/`: `loss_curves.png` *(Stage 1 Train/Val Loss, BCE/CCM/Loc/RRR/Weak kırılımı, Video/Frame AUC, Val PixDice, LR ve varsa Stage 2 PixDice/IoU eğrisi)*
4. `xai/`: `xai_diagnostic_report.json` ve görsel paneller *(seçili kritik koşularda zorunlu, tercihen tümünde)*

---

## 3. Sabit Eğitim ve Değerlendirme Protokolü (`phdnet_2.3` Standardı)

Tüm koşular **birebir aynı hiperparametre ve bölünmeyle** yürütülür; yalnızca test edilen bileşen değiştirilir:
* **Veri Bölünmesi:** Kimlik-ayrık FF++ `720 / 140 / 140` (`outputs/splits/ffpp_splits.json`), `c23 + c40` birlikte.
* **Batch & Örnekleme:** `batch_size=64` (`32 Real / 12 SBI / 20 FF++ Fake`), kalıcı havuz işaretçileri, `num_workers=4`, `prefetch_factor=2`.
* **Optimizasyon:** `AdamW`, `lr=3e-4` (`backbone_lr_mult=0.25`), `weight_decay=1e-2` (4-gruplu `no_decay`), `CosineAnnealingLR` (`eta_min=1e-6`), `ModelEMA (decay=0.999, only_trainable=True)`, AMP (`bfloat16`).
* **Eğitim Süresi:** Stage 1: `epochs=20`, `min_epochs=12`, `early_stop_patience=8`; Stage 2: `stage2_loc_epochs=6`, `stage2_lr=3e-4` (`08_no_loc` hariç).
* **Kayıp Ağırlıkları (Varsayılan):** `lambda_dice=1.0`, `lambda_ccm=0.15` (`ccm_warmup_epochs=3`, `ccm_real_margin=0.65`), `lambda_rrr=0.02`, `lambda_weak_mask=0.02`, `label_smoothing=0.05`.
* **Adil Değerlendirme:** Test etiketinden eşik seçimi (`opt_f1`) **yasaktır**; yalnızca FF++ doğrulama kümesinden kalibre edilen sabit `val_frame_thresh` / `val_video_thresh` ve `0.50` tüm protokollere (P1 FF++ `c23/c40` + PixDice/IoU + RealMaskFP, P2 FaceShifter & DFD + DFD Zero-Shot Dice, P3 Celeb-DF v2, Param/FPS) taşınır.

---

## 4. Detaylı Ablasyon Matrisi ve Durum Takibi

### 4.0 Referans (`phdnet_2.3`, `seed=42`)
| Durum | Klasör | Açıklama | Yeni Eğitim | XAI |
| :---: | :--- | :--- | :---: | :---: |
| `[x]` | `00_full_ref` | Mevcut `outputs/phase3/` çıktılarının `phdnet_2.3` adıyla bu klasöre kopyalanması ve `loss_curves.png` çizimi | Hayır (Mevcut) | Mevcut |

### 4.1 Katman 1 — Çekirdek Mimari Ablasyonları *(Kodda Hazır — 4 Yeni Eğitim)*
| Durum | Klasör | Ablasyon / Bayrak | Değişen Bileşen | Neyi Kanıtlar? | XAI |
| :---: | :--- | :--- | :--- | :--- | :---: |
| `[x]` | `01_no_qpc` | `--ablation no_qpc` | QPC + `PhaseAttentionGate` + `112×112` QPC `edge_guide` kapalı | Kuaterniyon faz uyumunun genelleme (P2/P3) ve piksel sınır keskinliği katkısı | Evet |
| `[x]` | `02_no_lfg` | `--ablation no_lfg` | Harmonik kol (`BlockDCT + HER + LFG`) tamamen kapalı | Frekans kolunun `c40` sıkıştırma dayanıklılığı ve yüksek-frekans duyarlılığı | Evet |
| `[x]` | `03_classical_freq` | `--ablation classical_freq` | `LFG + HER` yerine klasik sabit FFT+DCT (`ClassicalFrequencyExtractor`) | Öğrenilebilir blok-DCT + HER + FreqDrop tasarımının klasik spektruma üstünlüğü | Evet |
| `[x]` | `04_no_dfsc` | `--ablation no_dfsc` | Sıfır-başlatmalı kalıntı çapraz kapılama (`gamma_s, gamma_f`) kapalı → basit toplama | Yeniden tasarlanan kalıntı DFSC'nin iki dalı kalibre etme katkısı | Opsiyonel |

### 4.2 Katman 2 — Kayıp Fonksiyonu & İki Aşamalı Eğitim Ablasyonları *(CLI Bayraklarıyla Hazır — 3 Yeni Eğitim + 1 Eval)*
| Durum | Klasör | Ablasyon / Bayrak | Değişen Bileşen | Neyi Kanıtlar? | XAI |
| :---: | :--- | :--- | :--- | :--- | :---: |
| `[x]` | `05_no_ccm` | `--ablation no_ccm` | `L_CCM` (hiperküresel gerçek başlık + `L_bridge`) kapalı (`lambda_ccm=0`) | Kontrastif metrik öğrenmenin P2/P3 çapraz manipülasyon/veri seti genellemesine etkisi | Opsiyonel |
| `[x]` | `06_no_p7` | `--lambda_rrr 0.0 --lambda_weak_mask 0.0` | `GAP-Jacobian RRR` ve zayıf sınır/kapsama bastırma kapalı *(Not: `lambda_rrr` kodda yalnızca `loc_only=False` yani Stage 1 sırasında çalıştığı için tam Stage 1 eğitimi zorunludur)* | Nedensel odaklanma (`border_energy_frac`, `pointing_acc`, `inside_gt`) ve DFD sıfır-atış Dice katkısı | **Evet** |
| `[ ]` | `07_no_stage2` | *(Eğitim yok — `00_full_ref` `best_cls` ve `best_phdnet_full` üzerinde `evaluate.py`)* | Dondurulmuş omurgalı Stage 2 ince ayarı kapalı | Stage 2'nin sınıflandırma AUC'sini **0.0000 kaymayla** koruyup PixDice/IoU ve RealMaskFP'yi iyileştirdiği | Evet |
| `[x]` | `08_no_loc` | `--lambda_dice 0.0 --lambda_weak_mask 0.0 --stage2_loc_epochs 0` | Piksel lokalizasyon denetimi tamamen kapalı (tek görevli sınıflandırma) | Çok görevli piksel denetiminin sınıflandırma genellemesine düzenlileştirme (multi-task synergy) katkısı | Opsiyonel |

### 4.3 Katman 3 — İç-Tasarım & Veri Hattı Ablasyonları *(Küçük Bayrak Eklemesi Gerektirir — 7 Yeni Eğitim)*
| Durum | Klasör | Önerilen CLI Bayrağı | Değişen Bileşen | Neyi Kanıtlar? | XAI |
| :---: | :--- | :--- | :--- | :--- | :---: |
| `[x]` | `09_monochrome_pc` | `--ablation monochrome_pc` | 3-kanallı `QPC` yerine gri-ton `MonochromePhaseCongruency` (`phase_congruency.py`) | Kromatik faz dispersiyonunun (`qpc_chrom`, `delta_phi_chrom`) monokrom Kovesi PC'ye üstünlüğü | Evet |
| `[x]` | `10_no_sbi` | `--sbi_mode none` | Batch içinde SBI kapalı (`32 Real / 0 SBI / 32 FF++ Fake`) | Sentetik SBI verisinin P2/P3 sıfır-atış genellemesine temel katkısı | Opsiyonel |
| `[/]` | `11_sbi_single_mode` | `--sbi_mode full_face` | 3-modlu çok-bölgeli SBI yerine tek-modlu tam-yüz SBI | 3-modlu SBI'nın (tam yüz / alt-bölge / yerel yama) oval kısayolunu kırıp DFD Dice'ı nasıl artırdığı | Evet |
| `[ ]` | `12_no_freqdrop` | `--freq_drop_prob 0.0` | `LearnableFreqGate` içinde AC `FreqDrop` kapalı | Spektral düşürmenin frekans kolunda aşırı uyumu önleme katkısı | Opsiyonel |
| `[ ]` | `13_no_her` | `--disable_her` | `HER` log-fark haritası ve `her_spatial_gate` kapalı (yalnızca log-DCT) | Harmonik Enerji Oranı (`HER`) ve uzamsal kapısının frekans temsiline katkısı | Evet |
| `[ ]` | `14_no_edge_guide` | `--disable_edge_guide` | `LocalizationHead` içindeki `112×112` QPC `edge_guide` kapalı | Çözücüde yüksek çözünürlüklü QPC kenar rehberliğinin piksel maskesi sınır keskinliğine etkisi | Opsiyonel |
| `[ ]` | `15_bce_dice_only` | `--loc_loss_mode bce_dice` | `0.45 WBCE + 0.40 Tversky + 0.15 BoundaryDice` yerine standart `0.5 BCE + 0.5 Dice` | Sınır ağırlıklı + Tversky bileşik lokalizasyon kaybının maske Dice/IoU ve RealMaskFP katkısı | Opsiyonel |

### 4.4 Katman 4 — Çoklu Tohum Kararlılığı & Sıfır-Eğitimli Test-Zamanı Ablasyonları *(2 Yeni Eğitim + 5 Test-Zamanı Analiz)*
| Durum | Klasör | Komut / Kapsam | Amaç |
| :---: | :--- | :--- | :--- |
| `[ ]` | `16_full_seed123` | `phdnet_2.3` (`--ablation full --seed 123`) | 3-tohum (`42, 123, 2026`) ortalama ± std kararlılık raporu |
| `[ ]` | `17_full_seed2026` | `phdnet_2.3` (`--ablation full --seed 2026`) | 3-tohum (`42, 123, 2026`) ortalama ± std kararlılık raporu |
| `[ ]` | `18_crf_robustness` | Eski proxy CRF betikleri (`reencode_crf_clips.sh` ve ilişkili tek seferlik Python deney betiği) **kaldırıldı** (tam adlar ve ayrıntı: `docs/reports/cleanup_and_refactoring_changelog.md` Bölüm 2.2); CRF dayanıklılığı yerel `datasets/FF_Dataset/` + `src/evaluate.py` üzerinden (gerekiyorsa yeni bir betik yazılarak) `phdnet_2.3` (`full`, `no_lfg`, `classical_freq`) CRF `0/18/23/32/40` ile ölçülecek | H.264 yeniden kodlama altında skor ve HER kararlılık eğrileri *(0 eğitim)* |
| `[ ]` | `19_test_time_diagnostics` *(19a — Maliyet Kırılımı)* | Bileşen bazlı `Params / FLOPs / ms / FPS` profili (`EdgeNeXt-XS`, `QPC`, `LFG/HER`, `DFSC`, `L_CCM`, `LocalizationHead`) | Her modülün tekil parametre ve gecikme payı tablosu *(0 eğitim)* |
| `[ ]` | `19_test_time_diagnostics` *(19b — Bozulma Dayanıklılığı)* | FF++ test karelerinde artan **JPEG sıkıştırma, Gauss bulanıklığı ve Gauss gürültüsü** altında `V-AUC` & `Dice` eğrileri (`00_full_ref`, `01_no_qpc`, `02_no_lfg`, `03_classical_freq`) | Ağır test-zamanı bozulmalarda `QPC` ve `LFG/HER` katkısının kanıtlanması *(0 eğitim)* |
| `[ ]` | `19_test_time_diagnostics` *(19c — DFD Kör Maske)* | Eğitim maskesi ortalamasından oluşan sabit kör merkez maskesinin **DFD sıfır-atış** maskeleri üzerindeki Dice/IoU alt-sınırı | `phdnet_2.3`'ün (`0.5504`) yerel yamalara gerçekten uyum sağladığının kanıtlanması *(0 eğitim)* |
| `[ ]` | `19_test_time_diagnostics` *(19d — Ek XAI Doğrulaması)* | Mevcut checkpoint'ler üzerinde **`CAM–Mask IoU`** ve **`ECS` (LayerCAM / Grad-CAM / Grad-CAM++ tutarlılığı)** | Açıklanabilirlik güvenilirliğinin ek nicel metriklerle pekiştirilmesi *(0 eğitim)* |

> **Opsiyonel Not (`InstanceNorm2d + Eski HER`):** Spektral uyanış (`5×–24× |Δ_high|`) kıyası için önceki `outputs/phase2b/` checkpoint'i mevcuttur; birebir aynı `phdnet_2.3` veri/sampler hattıyla izole tek-değişkenli kanıt istenirse Katman 3 sonuna opsiyonel `+1` eğitim eklenebilir.

---

## 5. Koşular Başlamadan Önce Gerekli Küçük Altyapı Hazırlıkları

1. **Otomatik Loss Grafiği Üretimi (`src/plot_figures.py` + `src/train.py`):**
   * `plot_training_curves(history_json_path, output_path)` fonksiyonuna CLI desteği (`--history`, `--output`, `--title`) eklenmesi ve Stage 2 `stage2_loc_history` (PixDice / IoU / Loss) alt-grafiğinin dahil edilmesi.
   * `src/train.py` tamamlandığında (veya erken durduğunda) otomatik olarak ilgili ablasyon klasörünün `figures/loss_curves.png` dosyasını çizmesi.
2. **Katman 3 CLI Bayraklarının Eklenmesi:**
   * `src/phasefreq_net.py`: `monochrome_pc` modu, `disable_her`, `freq_drop_prob`, `disable_edge_guide`, `loc_loss_mode` (`composite` | `bce_dice`) parametreleri.
   * `src/dataset.py`: `sbi_mode` (`multi_region` | `full_face` | `none`) desteği.
   * `src/train.py` & `src/evaluate.py`: Yukarıdaki bayrakların CLI'dan alınıp checkpoint `args` sözlüğüne kaydedilmesi ve değerlendirmede otomatik okunması.
   * Tüm yeni bayraklar varsayılan değerlerde **mevcut `phdnet_2.3` davranışını bit-düzeyinde korumalı** ve ekleme sonrası `--smoke_test` ile doğrulanmalıdır.
3. **Standart Koşu Komutu Şablonu (Örnek: `01_no_qpc`):**
   ```powershell
   # 1) Eğitim (ağırlıklar ve loglar kendi klasörüne)
   .\run.ps1 -Gpu src/train.py `
     --model phdnet --ablation no_qpc --seed 42 `
     --batch_size 64 --num_workers 4 --prefetch_factor 2 `
     --epochs 20 --min_epochs 12 --early_stop_patience 8 --stage2_loc_epochs 6 `
     --checkpoint_dir ablations/01_no_qpc/checkpoints `
     --log_dir ablations/01_no_qpc/logs

   # 2) 3-Protokollü Adil Değerlendirme
   .\run.ps1 -Gpu src/evaluate.py `
     --model phdnet --ablation no_qpc `
     --checkpoint ablations/01_no_qpc/checkpoints/best_staged_phdnet_no_qpc.pt `
     --output_report ablations/01_no_qpc/logs/eval_staged.json `
     --output_roc ablations/01_no_qpc/logs/roc_staged.npz

   # 3) Loss Grafiği (eğitim sonunda otomatik üretilmezse)
   .\run.ps1 src/plot_figures.py `
     --history ablations/01_no_qpc/logs/train_history_phdnet_no_qpc.json `
     --output ablations/01_no_qpc/figures/loss_curves.png `
     --title "phdnet_2.3 — 01_no_qpc"

   # 4) XAI Tanılama (gerekli koşularda)
   .\run.ps1 -Gpu src/xai_inspect.py `
     --checkpoint ablations/01_no_qpc/checkpoints/best_staged_phdnet_no_qpc.pt `
     --out_dir ablations/01_no_qpc/xai `
     --title_prefix "phdnet_2.3 (01_no_qpc)"
   ```

---

## 6. Nihai Analiz Aşaması *(Tüm Koşular Tamamlandıktan Sonra)*

Tüm 16 eğitim + 7 değerlendirme/test-zamanı analizi bittiğinde `ablations/final_reports/` altında tek seferde üretilecek çıktılar:
1. **Ana Ablasyon Tablosu (Markdown + LaTeX + CSV):** `phdnet_2.3` ve 16 ablasyonun P1 (FF++ `c23`/`c40` V-AUC, EER, F1@Val, PixDice, IoU, RealMaskFP), P2 (FaceShifter V-AUC, DFD V-AUC/`c23`, DFD Zero-Shot Dice), P3 (Celeb-DF v2 V-AUC/F-AUC), Parametre ve FPS karşılaştırması.
2. **Çoklu Tohum (Mean ± Std) Kararlılık Özeti:** `00_full_ref` (`seed=42`), `16_full_seed123`, `17_full_seed2026`.
3. **XAI & Spektral Nedensellik Karşılaştırması:** `|Δ_high|`, `border_energy_frac`, `pointing_acc`, `inside_gt` ve `ins_auc vs del_auc` özeti.
4. **Toplu Makale Grafikleri:** Ablasyon karşılaştırma çubuk/radar grafikleri, CRF dayanıklılık eğrileri ve birleşik ROC eğrileri.
5. **Related Works / SOTA Geçiş Kontrolü:** Celeb-DF v2 resmi 518-video listesi (`YouTube-real` + `List_of_testing_videos.txt`) eklendiğinde yalnızca `evaluate.py` yeniden çalıştırılarak tüm `ablations/*/checkpoints/` modelleri resmi P3 protokolünde güncellenebilir.
