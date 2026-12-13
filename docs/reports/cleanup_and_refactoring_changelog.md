# PHD-Net Kod Tabanı Temizlik, Ölü Kod ve Taşınabilirlik Değişiklik Raporu (Agent Handoff)

> **Amaç:** Bu rapor, ablasyon eğitim/değerlendirme oturumlarında çalışan ajanların (ve geliştiricilerin) güncel dosya düzenini, kaldırılan CLI bayraklarını/sözlük anahtarlarını, koşullu modül oluşturmayı (`A2`), jenerik yol çözümlemesini ve çalışma ağacı durumunu eksiksiz bilmesi için hazırlanmıştır. **Ablasyon oturumu başlamadan önce Bölüm 7'deki doğrulama ve kontrol listesini mutlaka okuyun.**

---

## 1. Git Durumu ve Geri Dönüş Noktası

- **Dal (Branch):** `phdnet-v2-training` (`origin/phdnet-v2-training`)
- **Güvenli Ara Commit (Pushlanmış):** `bfbbb13` — `chore: strip comments/docstrings and add NotebookLM summary before dead-code cleanup` *(Yorum/docstring temizliği + `docs/` arşivi sonrası, ölü kod silinmeden önceki tam geri dönüş noktası)*.
- **Güncel Çalışma Ağacı (Henüz Commit Edilmemiş):** `21 dosya değişti (+202 / -1303 satır)` + izlenmeyen yeni dosya `docs/reports/cleanup_and_refactoring_changelog.md` (bu rapor). İçerik: yüksek güvenilirlikli ölü kod temizliği (`Bölüm 1–3`), dokümantasyon senkronizasyonu (`A1`), kalan ölü kod/bağımlılık temizliği (`B4`), kabuk betiği taşınabilirliği (`B5`), jenerik dosya yolu düzenlemeleri, **koşullu modül oluşturma (`A2` — Bölüm 2.4)**, **eski dokümanlardaki kalma referansların temizliği (Bölüm 2.3)** ve **`phasefreq_net.py` `__main__` self-test graph-yeniden-kullanım düzeltmesi (Bölüm 2.5)**.
- **✅ Podman GPU (`cuda`) Çalışma Zamanı Smoke Testleri (TAMAMLANDI — hepsi PASSED):** İlk taslaktaki placeholder geçersizdir; tüm self-test ve smoke koşuları çalıştırıldı ve geçti — `phasefreq_net.py`, `learnable_freq_gate.py`, `phase_congruency.py`, `mesonet.py` self-testleri; `train.py --smoke_test` (Stage 1 + Stage 2 + zero-drift denetimi) ve `evaluate.py --smoke_test` (`weights/phdnet.pt` + Protokol 1-3 + gecikme kıyaslaması). Somut sonuçlar Bölüm 5'tedir; turda bulunan tek hata (`__main__` graph-yeniden-kullanım) Bölüm 2.5'te düzeltildi. Kalan tek adım `git commit/push`'tur (Bölüm 6).

---

## 2. Dizin ve Dosya Değişiklikleri

### 2.1. Arşivlenen Çıktılar (`outputs/`)
- `outputs/phase1/`, `outputs/phase2/`, `outputs/phase2b/`, `outputs/phase3/` dizinleri **`outputs/_archive_phases/`** altına taşındı.
- **Korunanlar:** `outputs/_archive_v1/`, `outputs/splits/ffpp_splits.json`, `weights/phdnet.pt`, `ablations/`, `docs/archive/dgx_spark_benchmark_paket_prompt.md`.

### 2.2. Silinen Dosyalar
- `reencode_crf_clips.sh` *(73 satır — var olmayan `ffc32/` ve `ister3-preprocess:v1` imajına bağlı eski CRF proxy betiği)*
- `src/run_compression_experiments.py` *(604 satır — aynı eski proxy hattına bağlı tek seferlik deney betiği)*

> **Ablasyon Ajanları İçin Not:** `18_crf_robustness` plan satırı (`docs/reports/phdnet_2.3_ablasyon_plani.md`) bu kaldırmayı yansıtacak biçimde güncellendi: CRF dayanıklılığı bu betikler üzerinden değil, yerel `datasets/FF_Dataset/` + `src/evaluate.py` üzerinden (gerekiyorsa yeni bir betik yazılarak) ölçülecek. Tasarım raporundaki (`docs/design/phdnet_xai_arastirma_ve_tasarim_raporu.md`) `run_compression_experiments.py` referansları da temizlendi (Bölüm 2.3). Eski betiğin kaynağı gerekirse git geçmişinden (`git show bfbbb13:src/run_compression_experiments.py`) incelenebilir.

### 2.3. Yeni / Güncellenen Dokümanlar
- **Yeni:** `docs/phd_net_notebooklm_summary.md` — Güncel `phdnet_2.3` (`1,505,559` / `~1.51M` parametre) mimarisi, teorik formülasyonlar, eğitim/değerlendirme protokolleri ve XAI bulgularını içeren NotebookLM teknik özeti.
- **Güncellendi:** `README.md` — Silinen CRF proxy betik referansları kaldırıldı; veri seti düzeni `datasets/FF_Dataset/` + `datasets/celebdf_v2/` ve `PHD_NET_DATASETS`, `PHD_NET_FFPP`, `PHD_NET_CELEBDF` ortam değişkenleriyle güncellendi.
- **Güncellendi (kalma referans temizliği — eski "Ertelenmiş İşler" 3. maddesi tamamlandı):**
  - `docs/reports/phdnet_2.3_ablasyon_plani.md` (`18_crf_robustness` satırı): kaldırılan `reencode_crf_clips.sh` / `run_compression_experiments.py` proxy hattına referans kaldırıldı; CRF dayanıklılığının yerel `datasets/FF_Dataset/` + `src/evaluate.py` üzerinden (gerekiyorsa yeni bir betikle) ölçüleceği belirtildi.
  - `docs/design/phdnet_xai_arastirma_ve_tasarim_raporu.md`: `phase_attention` referansları (`L24`, `L146`) gerçek davranışla değiştirildi (`PhaseAttentionGate` `56×56` aşamasında `qpc_56` ile `s_56`'yı `s_56 * (1 + alpha * attn_mask)` modülasyonuyla `s_56_gated`'e dönüştürür; dikkat maskesi `PhaseAttentionGate` içinde kalır ve `PHDNet.forward` dönüş sözlüğüne çıkarılmaz). `her_channel` referansı (`L136`) gerçek `HarmonicEnergyRatio` dönüş anahtarlarıyla değiştirildi (`her_map`, `her_global`, `low_energy`, `mid_energy`, `high_energy`, `mean_abs_spectrum`; satır aralığı `L97-118` olarak düzeltildi). `src/run_compression_experiments.py` referansları (`L32`, `L175`) betiğin kaldırıldığını ve CRF'e bağımlı uzamsal XAI kararlılığının `18_crf_robustness` / `19d` kapsamında yerel `FF_Dataset` + `src/evaluate.py` üzerinden yapılacak yeni protokolle beklendiğini yansıtacak biçimde güncellendi.

### 2.4. A2 — Koşullu Modül Oluşturma (Tamamlandı; `13_no_her` / `14_no_edge_guide` Parametre Doğruluğu)

Eski "Ertelenmiş İşler" 2. maddesi (`bilerek dokunulmamıştı` notu) uygulanıp tamamlandı:

- **`src/phasefreq_net.py` `LocalizationHead.__init__`:** `self.edge_guide` artık **yalnızca** `use_edge_guide=True` iken oluşturuluyor; aksi hâlde `self.edge_guide = None`. `forward` içindeki koruma: `if self.use_edge_guide and self.edge_guide is not None and qpc_map is not None:`.
- **`src/learnable_freq_gate.py` `LearnableFreqGate.__init__`:** `self.her_spatial_gate` artık **yalnızca** `disable_her=False` iken oluşturuluyor; aksi hâlde `self.her_spatial_gate = None`. `forward` içindeki koruma: `if self.disable_her or self.her_spatial_gate is None:`.
- **`full` modu bit-düzeyinde korundu:** modüller aynı öznitelik adıyla, aynı `state_dict` konumu ve yapısıyla oluşturulur; herhangi bir import eklenmedi. `weights/phdnet.pt` güncel kodda `strict=False` ile **0 missing / 0 unexpected** anahtarla yüklenir (Podman konteyneri içinde doğrulandı).
- **Ablasyon parametre sayıları (Podman konteyneri içinde doğrulandı):**

| Yapılandırma | Toplam Parametre | Fark |
|---|---:|---|
| `full` (`use_edge_guide=True`, `disable_her=False`) | `1,505,559` | referans |
| `13_no_her` (`--disable_her`) | `1,498,167` | `−7,392` (`freq_branch.her_spatial_gate.*` anahtarları yok) |
| `14_no_edge_guide` (`--disable_edge_guide`) | `1,504,863` | `−696` (`localization_head.edge_guide.*` anahtarları yok) |
| `13_no_her` + `14_no_edge_guide` birlikte | `1,497,471` | `−8,088` |

- **Checkpoint uyumu:** `src/evaluate.py` (L752) ve `src/xai_inspect.py` (L117-118) checkpoint `args` sözlüğünden `disable_her` / `disable_edge_guide` okuyup modeli buna göre kurduğundan `13_no_her` / `14_no_edge_guide` checkpoint'leri anahtar uyumsuzluğu olmadan yüklenir; `disable_*` koşularının forward yolunun davranışı değişmedi (yalnızca kapalı modül ağırlıkları artık oluşturulmaz).

### 2.5. `phasefreq_net.py` `__main__` Self-Test Düzeltmesi (Graph-Yeniden-Kullanım Hatası — Tamamlandı)

Podman GPU smoke turunda (`.\run.ps1 -Gpu src/phasefreq_net.py`) `RuntimeError: Trying to backward through the graph a second time` yüzeye çıktı: `loss_masked["total_loss"].backward()` serbest bıraktığı `out_masked` autograd grafı, `has_mask` tümü-False denetiminde yeniden kullanılıyordu (`PHDNetMultiTaskLoss.forward` içindeki `torch.autograd.grad(outputs["logits"].sum(), outputs["pooled"], ...)` çağrısı serbest kalan grafı ikinci kez geri katmeye çalışıyordu).

- **Düzeltme:** `has_mask` tümü-False denetiminden önce taze bir ileri geçiş yapılır — `out_all_false = net_test(sample_rgb, compute_mask=True)`; `loss_all_false = criterion(out_all_false, ...)` bu taze grafı kullanır. Grad özellikli yol aynen korunur (kriterin `a_14`/zayıf-maske dalları çalışmaya devam eder) ve `loss_all_false` üzerinde `backward()` çağrılmadığından graf tekrar serbest kalmaz. `out_all_false` sondaki `del` listesine eklendi.
- **Ablasyon modu döngüsü denetimi (`ablation_modes`):** değişiklik gerekmedi — her yinelemede taze model + tek ileri geçiş + tek `backward()` (kriterin iç `autograd.grad` çağrısı `retain_graph=True`'dur), `abl_out` geri yayılımdan sonra yalnızca `.shape`/`.item()` için okunur, batch=2 `BatchNorm1d` için yeterlidir; 6 mod da PASSED.
- Düzeltme sonrası `python -m py_compile` ve AST taraması yeniden geçti (0 yorum/docstring/kullanılmayan import) ve `.\run.ps1 -Gpu src/phasefreq_net.py` uçtan uca PASSED (Bölüm 5).

---

## 3. Ablasyon ve Değerlendirme Komutlarını Etkileyebilecek API / CLI Değişiklikleri

Ablasyon oturumundaki betikler veya komut şablonları aşağıdaki değişikliklere dikkat etmelidir:

| Dosya | Kaldırılan / Değiştirilen Öğe | Yeni Davranış / Etki |
|---|---|---|
| `src/evaluate.py` | `--ffpp_root`, `--seed` CLI bayrakları **kaldırıldı** | Hiçbir yerde okunmadıkları için kaldırıldılar. Komutlarda `--ffpp_root` veya `--seed` geçilirse `argparse` hata verir (`PHD_NET_FFPP` env var veya `--data_root` kullanılmalı). |
| `src/xai_inspect.py` | `--checkpoint` varsayılanı: `outputs/phase1/...` $\to$ **`weights/phdnet.pt`**<br>`--out_dir` varsayılanı: `outputs/phase1/xai` $\to$ **`outputs/xai`**<br>`title_prefix` `phase1`–`phase3` dalı kaldırıldı | `--checkpoint` / `--out_dir` verilmeden çağrıldığında artık güncel yollara bakar. |
| `src/face_extractor.py` | `--only_test_list` CLI bayrağı ve `only_test_list` parametresi **kaldırıldı**<br>`SCRFDFaceExtractor.process_video(...)` **eklendi**<br>`SCRFDFaceExtractor.detect_primary_face` & `.extract_face_crop` **kaldırıldı** | `--data_dir` + varsayılan `--detector scrfd` ile `run_extraction` artık `AttributeError` vermeden çalışır (`frame_interval=30`, `self.margin_ratio`, `self.target_size` ile uyumlu). |
| `src/phasefreq_net.py` | `PHDNet.forward` çıktı sözlüğünden **`"phase_attention"`** kaldırıldı<br>`PHDNetMultiTaskLoss.forward` çıktı sözlüğünden **`"loc_loss"`** kaldırıldı<br>`LocalizationHead.forward(..., phase_attn)` kaldırıldı<br>`PHDNet.__init__` içinden `pretrained`, `stem_dim`, `stage_dims`, `stage_depths`, `expand_ratio` kaldırıldı<br>`MultiScaleDWBlock`, `DownsampleStage`, `PHDNet.localization_head_status` kaldırıldı<br>Eğitimsiz benchmark yığını (`DEFAULT_BENCHMARK_PATH`, `run_phdnet_benchmark` vb.) kaldırıldı | Lokalizasyon kaybı için yalnızca `"dice_loss"` okunmalıdır. Ön-eğitimli omurga için `use_pretrained_backbone=` kullanılmalıdır. `count_parameters` korunmuştur. `__main__` self-testi kırık `dfsc_28.fuse[0]` yerine `dfsc_28.out_proj[0]` ile düzeltilmiştir. |
| `src/phasefreq_net.py` (`A2`) | `LocalizationHead.edge_guide` **koşullu** oluşturma: `use_edge_guide=False` iken `None` (Bölüm 2.4) | `full` modu ve `weights/phdnet.pt` bit-düzeyinde aynıdır; `14_no_edge_guide` gerçekten daha az parametreye sahiptir. |
| `src/learnable_freq_gate.py` | `HarmonicEnergyRatio` çıktı sözlüğünden **`"her_channel"`** kaldırıldı | Yalnızca `her_map`, `her_global`, `low_energy`, `mid_energy`, `high_energy`, `mean_abs_spectrum` döndürülür. |
| `src/learnable_freq_gate.py` (`A2`) | `LearnableFreqGate.her_spatial_gate` **koşullu** oluşturma: `disable_her=True` iken `None` (Bölüm 2.4) | `full` modu değişmez; `13_no_her` gerçekten daha az parametreye sahiptir. |
| `src/phase_congruency.py` | `compute_qpc_numpy` kaldırıldı | Tüm QPC hesaplamaları PyTorch `QuaternionPhaseCongruency` üzerinden yapılır. |
| `src/mesonet.py` | `run_meso4_benchmark` kaldırıldı | Hız/gecikme ölçümleri `src/evaluate.py` (`benchmark_inference_latency`) üzerinden yapılır. |
| `src/plot_figures.py` | `plot_all_roc_curves(eval_report_path=...)` parametresi kaldırıldı | Yalnızca `roc_data_path` (`.npz`) alır. |
| `src/dataset.py` | `BalancedBatchSampler(..., drop_last=False)` kaldırıldı | Kullanılmayan argüman temizlendi. |
| `src/frequency_extractor.py` | `__main__` glob yolları güncellendi | `data/processed_faces/faces/celebdf/Celeb-real` ve `Celeb-synthesis` dizinlerini arar. |
| `src/train.py`, `src/evaluate.py`, `src/xai_inspect.py` | `spatial_backbone.stages_3.*` (`legacy_stages3`) checkpoint filtresi kaldırıldı<br>`src/train.py` içindeki hatalı `sklearn` `ImportError` yedeği kaldırıldı | Eski `outputs/_archive_v1/**` (`3.00M` v1) checkpoint'leri doğrudan yüklenmeye kalkılırsa `stages_3` anahtarları `unexpected_keys` uyarısı verir (`evaluate.py`/`train.py`) veya `xai_inspect.py` `RuntimeError` yükseltir. Güncel `1.51M` ve tüm `ablations/` checkpoint'leri etkilenmez. |

---

## 4. Jenerik / Taşınabilir Yol Çözümlemesi ve Konteyner Sarmacıları (`B5`)

- **`src/project_paths.py`:**
  - Sabit Windows yolları (`D:/FF_Dataset`, `D:/celeb-df_v2`) ve üst dizin (`../datasets`) araması tamamen kaldırıldı.
  - `get_ffpp_root()` sırası: `PHD_NET_FFPP` $\to$ `/datasets_ffpp` $\to$ `get_datasets_root() / "FF_Dataset"` $\to$ `get_datasets_root() / "ffpp"` (varsayılan `FF_Dataset`).
  - `get_celebdf_root()` sırası: `PHD_NET_CELEBDF` $\to$ `/datasets_celebdf` $\to$ `get_datasets_root() / "celebdf_v2"` $\to$ `get_datasets_root() / "celebdf"` (`List_of_testing_videos.txt` içeren dizin öncelikli).
- **`src/dataset.py`:** Sabit `D:/` yolları içeren kopya `ImportError` fallback'i kaldırıldı; doğrudan `project_paths` / `src.project_paths` kullanılır.
- **`run.ps1` & `run.sh`:**
  - `PHD_NET_FFPP` ortam değişkeni ayarlandığında konteynere `/datasets_ffpp:ro` olarak bağlanıp `-e PHD_NET_FFPP=/datasets_ffpp` aktarılır.
  - Eski `../datasets` / `$LegacyDatasets` fallback'i kaldırıldı.
  - `run.sh` içinde `set -u` + eski bash (<4.4) uyumu için `${ARR[@]+"${ARR[@]}"}` koruması uygulandı.
- **`requirements.txt`:** Kullanılmayan `PyYAML==6.0.2` kaldırıldı.

---

## 5. Kod Tabanı Kuralı ve Yapılan Statik Doğrulamalar

- **Yorum ve Docstring Politikası:** Tüm `src/*.py` dosyalarından ve kök kabuk betiklerinden (`run.ps1`, `run.sh`) `#` yorumları ve `"""..."""` docstring blokları tamamen temizlenmiştir (yalnızca `src/dataset.py` içindeki `# type: ignore[arg-type]` ve `run.sh` içindeki `#!/usr/bin/env bash` korunmuştur). **Yeni kod yazan ajanlar aksi istenmedikçe yorum/docstring eklememelidir.**
- **Doğrulanan Kontroller (ölü kod temizliği sonrası ilk tur + `A2` sonrası yeniden tur + self-test düzeltmesi sonrası son tur):**
  - `python -m py_compile` ile tüm `13/13` `src/*.py` dosyası hatasız derlendi.
  - AST taraması: **0 kullanılmayan import**, **0 yeni yorum/docstring**, **0 sabit `D:/` yolu**.
  - `run.ps1` PowerShell parser (`0` hata) ve `bash -n run.sh` (`0` hata) geçti.
  - `A2` ek kontrolü (Podman konteyneri içinde): `full` = `1,505,559` parametre, `weights/phdnet.pt` yüklemesi `0 missing / 0 unexpected`; `--disable_her` / `--disable_edge_guide` modellerinde kapalı modüller `None` ve forward hatasız (Bölüm 2.4).
- **Podman GPU (`cuda`) Çalışma Zamanı Smoke Testleri (TAMAMLANDI — 6/6 PASSED):**
  1. `.\run.ps1 -Gpu src/phasefreq_net.py` — ileri/geri yayılım, kısmi maske ve `has_mask` tümü-False denetimleri + 6 ablasyon modu: `full=1,505,559`, `no_qpc=1,503,222`, `no_lfg=1,450,702`, `no_dfsc=1,496,500`, `classical_freq=1,474,510`, `no_ccm=1,505,559` (Bölüm 2.5 düzeltmesi sonrası).
  2. `.\run.ps1 -Gpu src/learnable_freq_gate.py` — IDCT maks. hata `1.55e-06`; LFG ileri geçiş + gradyan OK.
  3. `.\run.ps1 -Gpu src/phase_congruency.py` — a/b/c/d testleri OK.
  4. `.\run.ps1 -Gpu src/mesonet.py` — parametre sayıları: `224×224=24,137`, `256×256=27,977`.
  5. `.\run.ps1 -Gpu src/train.py --smoke_test --model phdnet --ablation full --epochs 2 --stage2_loc_epochs 1` — Stage 1 (`2` epoch) + Stage 2 (`1` epoch) tamamlandı; zero-drift denetimi `0.6094` OK.
  6. `.\run.ps1 -Gpu src/evaluate.py --smoke_test --model phdnet --ablation full --checkpoint weights/phdnet.pt` — `weights/phdnet.pt` hatasız yüklendi; Protokol 1-3 değerlendirmesi + gecikme kıyaslaması OK.

---

## 6. Bilinen Ertelenmiş İşler (Sonraki Adımlar)

1. **Git Commit/Push (kalan tek ertelenmiş iş):** Çalışma ağacı tüm statik doğrulamaları (Bölüm 5) ve Podman GPU (`cuda`) çalışma zamanı smoke testlerini (Bölüm 5, 6/6 PASSED) geçti; değişikliklerin `phdnet-v2-training` dalına commit edilip pushlanması beklemektedir (bu raporun yazıldığı oturumlarda bilinçli olarak yapılmamıştır).

> **Tamamlanan işler (eskiden bu bölümde ertelenmişti):** (1) Podman GPU smoke testleri ve tüm modül self-testleri — **PASSED** (somut sonuçlar Bölüm 5'te; smoke turında bulunan `phasefreq_net.py` `__main__` graph-yeniden-kullanım hatası Bölüm 2.5'te düzeltildi); (2) `A2` koşullu modül oluşturma (Bölüm 2.4); (3) eski doküman referanslarının temizliği (Bölüm 2.3). **Not:** `src/xai_inspect.py`'in tam XAI tanı koşusu smoke kapsamında değildir (`--smoke_test` bayrağı yoktur, veri bağımlı tam tanıdır) — model/checkpoint uyumluluğu Bölüm 2.4'te doğrulandığından ablasyon/XAI oturumlarında çalıştırılması yeterlidir.

---

## 7. Ablasyon Oturumu Ajanları İçin Doğrulama & Kontrol Listesi

Ablasyon komutunu/yetke kontrol noktasını çalıştırmadan önce bu listeyi tek tek kontrol edin; kod, doküman veya komut şablonu arasında herhangi bir uyuşmazlık görürseniz bu raporu temel alın:

1. **Kaldırılan CLI bayrakları:**
   - `src/evaluate.py`: `--ffpp_root` ve `--seed` **YOK** — komut şablonunda geçerseniz `argparse` hata verir. FF++ kökü için `PHD_NET_FFPP` ortam değişkeni (`run.ps1`/`run.sh` otomatik `/datasets_ffpp:ro` bağlar) veya `--data_root` kullanın. (`src/train.py`'de `--seed` hâlâ mevcuttur; kaldırılan yalnızca `evaluate.py`'dekilerdir.)
   - `src/face_extractor.py`: `--only_test_list` **YOK** — `--data_dir` + `run_extraction` (`SCRFDFaceExtractor.process_video`, `frame_interval=30`) kullanılır.
2. **Silinen betikler:** `src/run_compression_experiments.py` ve `reencode_crf_clips.sh` **YOK**. `18_crf_robustness` için bunları çağırmayın; CRF dayanıklılığı yerel `datasets/FF_Dataset/` + `src/evaluate.py` üzerinden (gerekiyorsa yeni bir betikle) ölçülecek. Eski betiğin kaynağı gerekirse `git show bfbbb13:src/run_compression_experiments.py` ile incelenebilir.
3. **Kaldırılan sözlük anahtarları (kod asla bunları okumamalı):**
   - `PHDNet.forward` çıktısında `"phase_attention"` **YOK** (gerçek anahtarlar: `logits`, `embedding`, `mask_logits`, `her_global`, `fused_14`, `pooled`); faz dikkat maskesi `PhaseAttentionGate` içindedir, gerekirse `model.phase_gate` üzerinde forward hook ile yakalanır.
   - `PHDNetMultiTaskLoss.forward` çıktısında `"loc_loss"` **YOK** — lokalizasyon kaybı `"dice_loss"` (+ `"dice_evaluated"`) okunmalıdır.
   - `HarmonicEnergyRatio` çıktısında `"her_channel"` **YOK** — gerçek anahtarlar: `her_map`, `her_global`, `low_energy`, `mid_energy`, `high_energy`, `mean_abs_spectrum`.
4. **A2 koşullu modüller:** `--disable_her` verildiğinde `model.freq_branch.her_spatial_gate = None`; `--disable_edge_guide` verildiğinde `model.localization_head.edge_guide = None`. Bu modüllerin `state_dict` anahtarları `13_no_her` / `14_no_edge_guide` checkpoint'lerinde **yoktur**; bunları `full` bir model üstüne yüklemeye kalkmayın (`missing_keys` uyarısı verir). `src/evaluate.py` ve `src/xai_inspect.py` checkpoint `args`'tan doğru yapılandırmayı otomatik kurar — el ile model kuruyorsanız checkpoint ile aynı `ablation_mode`/`disable_*` değerlerini verin.
5. **Beklenen parametre sayıları:** `full = 1,505,559`; `13_no_her = 1,498,167` (−7,392); `14_no_edge_guide = 1,504,863` (−696); ikisi birlikte `1,497,471`. `13_no_her` / `14_no_edge_guide` koşunuzda `count_parameters` bu sayıları vermiyorsa `A2` geri alınmış veya yanlış bayrak kullanılıyor demektir.
6. **`weights/phdnet.pt` uyumluluğu:** `full` mod (`use_edge_guide=True`, `disable_her=False`) bit-düzeyinde korunur — güncel kodda `strict=False` yüklemesi `0 missing / 0 unexpected` verir (konteyner içinde doğrulandı). Referans checkpoint ile ablasyon karşılaştırmaları her zaman aynı kod tabanı revizyonu üzerinde yapılmalıdır.
7. **Yorumsuz kod kuralı:** `src/*.py`, `run.ps1`, `run.sh` içine **hiçbir `#` yorum veya `"""..."""` docstring eklemeyin** (yalnız izinli istisnalar: `src/dataset.py` içindeki `# type: ignore[arg-type]`, `run.sh` içindeki `#!/usr/bin/env bash`). Yeni yardımcı betik/kod yazarken de bu kurala uyun; commit öncesi AST taraması bunu doğrular.
8. **Jenerik yol çözümlemesi:** `src/*.py` içine sabit `D:/...` yolu **yazmayın**. `PHD_NET_DATASETS`, `PHD_NET_FFPP`, `PHD_NET_CELEBDF` ortam değişkenleri + `project_paths.get_datasets_root()` / `get_ffpp_root()` / `get_celebdf_root()` kullanın; `run.ps1`/`run.sh` bu değişkenleri konteynere otomatik bağlar.
9. **Eski arşiv checkpoint uyarısı:** `outputs/_archive_v1/**` içindeki `3.00M` v1 checkpoint'leri `stages_3.*` anahtarlarından ötürü güncel kodla `unexpected_keys` uyarısı (`evaluate.py`/`train.py`) veya `RuntimeError` (`xai_inspect.py`) verir. Güncel `1.51M` `weights/phdnet.pt` ve `ablations/` checkpoint'leri etkilenmez.
10. **Koşu öncesi hızlı doğrulama:** `python -m py_compile src/*.py` hatasız geçmeli; ilk smoke koşusunda import/anahtar hatası yüzeye çıkarsa Bölüm 3 tablosundaki ilgili satırı kontrol edin. Podman GPU (`cuda`) smoke testleri tamamlanmış ve **PASSED** olup sonuçlar Bölüm 5'te belgelenmiştir; bu rapor güncel çalışma ağacını birebir yansıtmaktadır.
