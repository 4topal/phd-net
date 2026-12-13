# NVIDIA DGX Spark (Tek Düğüm) — İlk Dalga 8 Model Kurulum, Doğrulama ve Benchmark Paketi

**Amaç:** Bu belge, **PHD-Net** (*Phase-Harmonic Discrepancy Network*) ve **7 açık kod/ağırlıklı rakip SOTA modelin** (`PHD-Net`, `NPR`, `FreqNet`, `SBI`, `Effort`, `GenD`, `DeCLIP`, `TruFor` — toplam **8 model**) tek bir **NVIDIA DGX Spark** (`aarch64` / Grace Blackwell GB10 / `sm_121` / CUDA 13.x / 128 GB birleşik bellek) makinesi üzerinde **iki ayrı aşamada** çalıştırılması için hazırlanmıştır:
1. **Aşama 1 (Öncelikli İlk Hedef — Bölüm 1A):** Ortam kurulumu, 8 repo ve açık ağırlığın indirilmesi, zorunlu kod yamaları ve **her modelin `sm_121` GPU üzerinde çalıştığının 1-örnekle doğrulanması (Smoke Test)**.
2. **Aşama 2 (Ayrı Adım — Bölüm 1B):** Aşama 1'den `PASS` alan modeller üzerinde **Çekirdek 4'lü Literatür Standardı** tam veri kümesi ve donanım benchmarkının koşturulması.

**Kullanım Biçimi (Hibrit Paket):**
* **Bölüm 1A ve 1B**, doğrudan DGX Spark üzerinde çalışan bir AI kodlama ajanına (Claude Code, Codex, Gemini CLI, Antigravity vb.) sırasıyla kopyalayıp yapıştırabileceğiniz **iki ayrı One-Shot Prompt** içerir. İndirilecek tüm repolar (`PHD-Net` dahil, **`phdnet-v2-training`** dalı ve repo içi `weights/phdnet.pt`), ağırlık dosya adları, Hugging Face ID'leri, Google Drive / GCS / HTTP linkleri ve kurulum komutları doğrudan Aşama 1 promptunun içine gömülmüştür.
* **Bölüm 2–7**, hem ajanın referans alacağı hem de danışman hocanın manuel olarak adım adım doğrulayıp uygulayabileceği gerçek repo koduna dayalı teknik detayları, Çekirdek 4'lü Literatür Standardı protokolünü ve çıktı şemasını sunar. *(Ayrıca 7 rakip modelin satır-referanslı kod denetimi için [rakip_modeller_kod_ve_benchmark_standardi.md](file:///d:/phd-net/docs/rakip_modeller_kod_ve_benchmark_standardi.md) belgesine başvurulabilir.)*

> **Önemli Kapsam ve Modülerlik Notları:**
> * Bu pakette **hiçbir model eğitimi (training/fine-tuning) yapılmaz**. Aşama 2 için veri kümelerinin (`/data/datasets/` altında `FF++`, `Celeb-DF v2`, `Dolos`, `DF40`, `DFDC-test`) makinede hazır bulunduğu varsayılır; **Aşama 1 ise harici veri kümesi olmadan da tek başına çalışır.**
> * **`PHD-Net` GitHub Dalı Uyarısı:** `4topal/phd-net` reposunun varsayılan `main` dalı eski prototipi içerir; güncel mimari (`src/phasefreq_net.py`, `src/evaluate.py`) ve hazır `weights/phdnet.pt` (~5.91 MB) ağırlığı **`phdnet-v2-training`** dalındadır (`-b phdnet-v2-training` zorunlu).
> * **Modüler Genişletilebilirlik:** Wrapper arayüzü (`base_wrapper.py`), ileride 2. dalga rakipleri kolayca kabul edecek şekilde modüler tutulur.

---

## Bölüm 1A — Aşama 1 Promptu: Kurulum, İndirme ve Çalıştırılabilirlik Doğrulaması (İlk Hedef)

Önce yalnızca aşağıdaki bloğu kopyalayıp AI ajanına verin. Bu aşama **tam veri kümesi benchmarkı çalıştırmaz**; tüm repoları ve açık ağırlıkları indirir, gerekli yamaları uygular ve 8 modelin her birinin DGX Spark `sm_121` üzerinde hatasız ileri yayılım (*forward pass*) yaptığını doğrular.

````markdown
You are an ML systems engineer operating on a **single NVIDIA DGX Spark** node (`aarch64` ARM64 CPU, NVIDIA GB10 Blackwell GPU with Compute Capability `sm_121`, CUDA 13.x, 128 GB unified LPDDR5x memory, DGX OS 7 / Ubuntu 24.04 ARM64, Docker + NVIDIA Container Toolkit, internet access enabled).

### Mission (Stage 1 ONLY — Acquisition, Patching & Smoke Verification)
Your ONLY goal in this stage is to **set up the environment, download all 8 open-weight repositories + checkpoints (`PHD-Net` + 7 SOTA baselines), apply compatibility patches, and verify that every single model runs cleanly on the `sm_121` GPU with a 1-sample forward pass**.
- **DO NOT run full dataset benchmarks yet** (Stage 2 will handle full dataset evaluation separately).
- **NO TRAINING / NO FINE-TUNING.**

**Modular Extensibility:** Build a clean `wrappers/base_wrapper.py` interface under `/workspace/sota_bench/wrappers/` so Stage 2 and future external models can plug into the exact same wrappers cleanly.

### Strict Constraints & Safety Rules
1. **PROTECT `torch` & `sm_121` / `aarch64`:**
   - NEVER run `pip install` of PyTorch wheels pinned to `cu113`, `cu118`, `cu121`, `cu124`, `cu128`, or `x86_64`.
   - Use an **ARM64 NVIDIA NGC PyTorch container** with CUDA 13+ and `sm_121` support (e.g. `nvcr.io/nvidia/pytorch:25.11-py3` or the newest available CUDA 13 ARM64 tag).
   - Inside the container, lock `torch` and `torchvision` in `/tmp/torch-constraints.txt` and install only missing Python packages with `-c /tmp/torch-constraints.txt` or `--no-deps`.
   - NEVER install `onnxruntime-gpu`, `dlib`, or `mmcv-full` on `aarch64`; bypass repo-specific container/install scripts (`Containerfile`, `run.sh`, `install.sh`, `trufor_conda.yaml`).
2. **FAULT TOLERANCE:** Do NOT stop if one model fails to download or run. Catch the exception, log the full traceback under `/workspace/sota_bench/logs/<model>_smoke.log`, mark `status: "FAIL"` in `smoke_test_status.json`, and continue verifying all remaining models.
3. **STANDARDIZED OUTPUT CONTRACT:** Every wrapper must standardize polarity (`p_fake in [0, 1]`, `0 = real, 1 = fake`; `p_mask in [0, 1]`, `1 = forged, 0 = authentic`).

### Step 1 — System Audit & Container Setup
1. Verify `uname -m == aarch64`, `nvidia-smi`, Docker GPU access, and `torch.cuda.get_device_capability(0) == (12, 1)`.
2. Create workspace directories:
   `/workspace/sota_bench/{repos,checkpoints/{phdnet,npr,freqnet,sbi,effort,gend,declip,trufor},wrappers,logs,results}`
3. Start persistent NGC ARM64 container (`--gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864`) mounting `/workspace/sota_bench` (and `/data/datasets:ro` if present).
4. Inside container, create `/tmp/torch-constraints.txt` pinning the container's exact `torch` and `torchvision` versions, install system tools (`apt-get update && apt-get install -y --no-install-recommends git git-lfs ffmpeg curl wget unzip`), and install lightweight Python deps with `-c /tmp/torch-constraints.txt`:
   `transformers>=4.56.2 timm>=1.0.20 scikit-learn scipy tqdm pyyaml pillow matplotlib huggingface_hub gdown thop fvcore ftfy regex torchmetrics packaging einops kornia yacs scikit-image`
   (Also check `python3 -c "import cv2"`; if missing, install unpinned `opencv-python-headless` with `-c /tmp/torch-constraints.txt` so `PHD-Net`'s `src/dataset.py` works without pinning `==5.0.0.93`.)
   Plus `pip install --no-cache-dir --no-deps efficientnet-pytorch retinaface_pytorch`.

### Step 2 — Exact Download Sources & Mandatory Code Patches (All 8 Models)

0. **PHD-Net** (Target Model — **Detection + IML**)
   - Clone (CRITICAL — MUST use branch `phdnet-v2-training`, NOT `main`):
     `git clone --depth 1 -b phdnet-v2-training https://github.com/4topal/phd-net.git /workspace/sota_bench/repos/PHD-Net`
   - Weights (already inside repo): `/workspace/sota_bench/repos/PHD-Net/weights/phdnet.pt` (~5.91 MB, `pretrained_source: "FF++ (PHD-Net v2)"`).
   - Patch & Smoke Test:
     - Skip `Containerfile`, `run.sh`, and `requirements.txt` (`onnxruntime-gpu==1.22.0`, `opencv-python-headless==5.0.0.93` break on `aarch64`).
     - Patch `src/evaluate.py:814` `torch.load(args.checkpoint, map_location=device)` -> add `weights_only=False`. Also run built-in smoke test: `PYTHONPATH=/workspace/sota_bench/repos/PHD-Net/src python3 /workspace/sota_bench/repos/PHD-Net/src/evaluate.py --smoke_test --model phdnet --ablation full --checkpoint /workspace/sota_bench/repos/PHD-Net/weights/phdnet.pt`.
     - In wrapper: instantiate `PHDNet(ablation_mode="full", use_pretrained_backbone=False)`, load `ckpt = torch.load(..., map_location='cpu', weights_only=False)`, `model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)`.
     - **CRITICAL NORM:** `PHDNet.forward(rgb, compute_mask=...)` expects **`224×224` RGB in `[0, 1]` float32 ONLY — DO NOT apply external ImageNet mean/std** (`PHDNet` normalizes internally for `spatial_backbone` only while keeping QPC and 8×8 DCT in `[0, 1]`).
     - Test BOTH `compute_mask=False` (Detection: `torch.sigmoid(out["logits"]).flatten()`) and `compute_mask=True` (Detection + IML: `torch.sigmoid(out["mask_logits"])`, `(B, 1, 224, 224)` -> `1=forged, 0=authentic`).

1. **NPR**
   - Clone: `git clone --depth 1 https://github.com/chuangchuangtan/NPR-DeepfakeDetection.git /workspace/sota_bench/repos/NPR`
   - Weights (already inside repo): `NPR.pth` and `model_epoch_last_3090.pth` (`pretrained_source: "AIGC-ProGAN/4-class"`). Optional GenImage `sdv4` GDrive folder: `https://drive.google.com/drive/folders/1_mD17F94xMbJqEAsWRW1gVsZ5db6YamI?usp=sharing`.
   - Patch & Smoke Test: Use `torch.load(..., map_location='cpu', weights_only=False)` supporting both `ckpt['model']` and raw `state_dict`. Input: `224×224` RGB (MUST have even H, W because `networks/resnet.py:154` `x - self.interpolate(x, 0.5)` crashes on odd dimensions), ImageNet mean/std. Output: `(B, 1)` -> `sigmoid()`.

2. **FreqNet**
   - Clone: `git clone --depth 1 https://github.com/chuangchuangtan/FreqNet-DeepfakeDetection.git /workspace/sota_bench/repos/FreqNet`
   - Weights (already inside repo): **`4-classes-freqnet-v2.pth`** (NOTE: README says `4-classes-freqnet.pth`, actual file is `4-classes-freqnet-v2.pth`; `pretrained_source: "AIGC-ProGAN/4-class"`).
   - Patch & Smoke Test: `networks/freqnet.py` initializes 8 parameters (`weight1..4`, `bias1..4`) with `.cuda()`, so always call `model.to(device)` after init; load with `weights_only=False` + `ckpt.get('model', ckpt)`. Input: `224×224` RGB, ImageNet mean/std. Output: `(B, 1)` -> `sigmoid()`.

3. **SBI**
   - Clone: `git clone --depth 1 https://github.com/mapooon/SelfBlendedImages.git /workspace/sota_bench/repos/SBI`
   - Weights (download via `gdown --fuzzy` into `/workspace/sota_bench/checkpoints/sbi/` and copy/symlink directly — **DO NOT untar**, as `FFraw.tar` and `FFc23.tar` are PyTorch checkpoints loaded directly via `torch.load` — into `repos/SBI/weights/`):
     - `FFraw.tar`: `https://drive.google.com/file/d/12sLyqBp0VFwdpA-oZLdIOkOTkz_ZnIhV/view?usp=sharing`
     - `FFc23.tar`: `https://drive.google.com/file/d/1X0-NYT8KPursLZZdxduRQju6E52hauV0/view?usp=sharing`
   - Patch & Smoke Test: DO NOT run `inference_image.py` (has missing `import cv2` and `TabError` at lines 33–34) and DO NOT install `dlib`. Import `Detector` directly from `src/inference/model.py`, load `torch.load(..., map_location='cpu', weights_only=False)["model"]`. Input MUST be **`380×380` RGB scaled to `[0, 1]` (`/ 255.0`) ONLY — NO ImageNet mean/std**. Output: `(B, 2)` -> `softmax(dim=1)[:, 1]`.

4. **Effort**
   - Clone: `git clone --depth 1 https://github.com/YZY-stack/Effort-AIGI-Detection.git /workspace/sota_bench/repos/Effort`
   - Base Backbone: Download/cache `openai/clip-vit-large-patch14` via `huggingface_hub`.
   - Checkpoints (download via `gdown --fuzzy` into `/workspace/sota_bench/checkpoints/effort/`, or fallback folder `https://drive.google.com/drive/folders/1fm3Jd8lFMiSP1qgdmsxfqlJZGpr_bXsx?usp=drive_link`):
     - FF++ (DeepfakeBench 2-class `EffortDetector`): `https://drive.google.com/file/d/1m4fyJecABU-Yk3bJ4b1WhUwQa0xCkMLI/view?usp=drive_link`
     - GenImage `sdv1.4` (UniversalFakeDetect 1-class `ClipModel`): `https://drive.google.com/file/d/1UXf1hC9FC1yV93uKwXSkdtepsgpIAU9d/view?usp=sharing`
     - Chameleon `sdv1.4` (UniversalFakeDetect 1-class `ClipModel`): `https://drive.google.com/file/d/1GlJ1y4xmTdqV0FfIcyBwNNU6cQird9DR/view?usp=sharing`
   - Patch & Smoke Test: Skip `install.sh`. Replace hardcoded `../models--openai--clip-vit-large-patch14` (`effort_detector.py:49`) and `/Youtu_Pangu_Security_Public/...` (`UniversalFakeDetect_Benchmark/models/__init__.py:7`) with `"openai/clip-vit-large-patch14"`. **CRITICAL:** `torch.linalg.svd` does NOT support FP16/BF16 — build model, run `replace_with_svd_residual`, and load `state_dict` (`weights_only=False`, strip `module.`) in **`float32`**. Input: `224×224` RGB, CLIP mean/std (`[0.48145466, 0.4578275, 0.40821073]`, `[0.26862954, 0.26130258, 0.27577711]`). Output: FF++ `(B, 2)` -> `softmax(dim=1)[:, 1]`; UFD `(B, 1)` -> `sigmoid()`.

5. **GenD**
   - Clone: `git clone --depth 1 https://github.com/yermandy/GenD.git /workspace/sota_bench/repos/GenD`
   - Weights (download via `huggingface_hub` / `from_pretrained`):
     - Primary: `yermandy/GenD_CLIP_L_14` (base `openai/clip-vit-large-patch14`)
     - Optional: `yermandy/GenD_PE_L` (`timm>=1.0.20`, forces `224×224`) and `yermandy/GenD_DINOv3_L` (`facebook/dinov3-vitl16-pretrain-lvd1689m`)
   - Patch & Smoke Test: Use `src/hf/modeling_gend.py` (`GenD.from_pretrained(...)`); skip `onnxruntime-gpu` (`detector.py` only). Input: RGB `PIL.Image` -> `model.feature_extractor.preprocess(img)`. Output: `(B, 2)` -> `softmax(dim=-1)[:, 1]`.

6. **DeCLIP**
   - Clone: `git clone --depth 1 https://github.com/bit-ml/DeCLIP.git /workspace/sota_bench/repos/DeCLIP`
   - Weights:
     - Embedded OpenAI CLIP (`ViT-L-14.pt` / `RN50.pt`) auto-downloads to `~/.cache/clip` via Azure CDN.
     - Download DeCLIP GCS checkpoints via `curl -fL` (or `gsutil`) into `/workspace/sota_bench/checkpoints/declip/` (minimum primary `ViT_layer20_conv-20_ldm.pth` & `ViT_layer20_conv-20_lama.pth`; optionally all 5 `backbone_VIT/` + 4 `backbone_VIT+RN50/`):
       - `https://storage.googleapis.com/bitdefender_ml_artifacts/declip/backbone_VIT/ViT_layer20_conv-20_ldm.pth`
       - `https://storage.googleapis.com/bitdefender_ml_artifacts/declip/backbone_VIT/ViT_layer20_conv-20_lama.pth`
       - `https://storage.googleapis.com/bitdefender_ml_artifacts/declip/backbone_VIT/ViT_layer20_conv-20_repaint-p2-9k.pth`
       - `https://storage.googleapis.com/bitdefender_ml_artifacts/declip/backbone_VIT/ViT_layer20_conv-20_pluralistic.pth`
       - `https://storage.googleapis.com/bitdefender_ml_artifacts/declip/backbone_VIT/ViT_layer20_conv-20_cocosd.pth`
       - (Optional `backbone_VIT+RN50/`: replace folder with `backbone_VIT%2BRN50/ViT_layer20%2BRN50_layer3_conv-20_{ldm,lama,repaint-p2-9k,pluralistic}.pth`)
   - Patch & Smoke Test: Skip `torch==2.2.2+cu118`. Patch `models/clip/clip.py:6` (`from pkg_resources import packaging` -> `import packaging.version` matching `clip.py:24` `packaging.version.parse(...)`); patch `validate.py:124` and `clip.py:137` (`weights_only=False`); replace hardcoded `.to("cuda")` in `models/clip_models.py:39` with `device`. Input: `224×224` RGB, CLIP mean/std. Output: `(B, 65536)` logits -> `torch.sigmoid(logits).view(-1, 1, 256, 256)` -> `BILINEAR` resize to `(H, W)` (`p_mask in [0, 1]`).

7. **TruFor**
   - Clone: `git clone --depth 1 https://github.com/grip-unina/TruFor.git /workspace/sota_bench/repos/TruFor`
   - Weights:
     - `wget -O /workspace/sota_bench/checkpoints/trufor/TruFor_weights.zip https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip`
     - Verify MD5: `7bee48f3476c75616c3c5721ab256ff8` and unzip (`trufor.pth.tar`). (Repo also contains `TruFor_train_test/pretrained_models/noiseprint++/noiseprint++.th` and `segformers/mit_b2.pth`.)
   - Patch & Smoke Test: Use ONLY lightweight `test_docker/src/` (`myEncoderDecoder`, `trufor.yaml`) — NEVER `TruFor_train_test/`. Patch `weights_only=False` in `trufor_test.py:84`, `builder_np_conf.py:107`, `dual_segformer.py:443`; patch `np.PINF` -> `np.inf` in `test_docker/metrics.py:122`. Enforce `max_size=2048` / tiling guard for `dual_segformer.py`. Input: `(1, 3, H, W)` RGB `float32 / 256.0` (test both `224×224` and `512×512` synthetic image in smoke test). Output: `F.softmax(out[0], dim=0)[1]` (`p_mask in [0, 1]`), `torch.sigmoid(det).item()` (`p_image in [0, 1]`).

### Step 3 — Stage 1 Verification & Outputs
Run a single-sample GPU smoke test (both `FP32` and `BF16` where supported, remembering Effort SVD stays `FP32` during init) for all 8 models (`PHD-Net` tested with both `compute_mask=False` and `compute_mask=True`) and save under `/workspace/sota_bench/results/`:
1. `system_info.json` (GPU name, `sm_121`, CUDA/PyTorch/NGC versions, `uname -m`, unified RAM).
2. `smoke_test_status.json` (per model: `status` `PASS/FAIL`, `repo_path`, `weights_downloaded`, `weight_paths`, `input_shape`, `output_shape`, `output_range`, `fp32_ok`, `bf16_ok`, `smoke_latency_ms`, `error_if_any`).
3. `smoke_test_report.md` (clean PASS/FAIL summary table for all 8 models, downloaded checkpoint sizes, patches applied, and exact troubleshooting notes for any `FAIL`).

Begin immediately with Step 1 and report the final `smoke_test_report.md` table when finished.
````

---

## Bölüm 1B — Aşama 2 Promptu: Çekirdek 4'lü Literatür Standardı Benchmark Koşusu (Ayrı Adım)

Aşama 1'de modellerin `PASS` aldığını gördükten sonra, tam veri kümesi ve donanım benchmarkını koşturmak için aşağıdaki bloğu ajana verin:

````markdown
You are continuing on the **same NVIDIA DGX Spark** node and inside the **same NGC ARM64 container + `/workspace/sota_bench/` workspace** verified in Stage 1.

### Mission (Stage 2 — Core 4-Suite Literature Benchmark)
Using the verified wrappers and downloaded weights from Stage 1 (`/workspace/sota_bench/results/smoke_test_status.json`), run the **Core 4-Suite Literature Benchmark** across all `PASS` models (`PHD-Net` + 7 SOTA baselines) on the pre-staged datasets under `/data/datasets/`, and write standardized CSV, JSON, and Markdown reports under `/workspace/sota_bench/results/`.

### Strict Benchmark & Fairness Rules
1. **NO TRAINING / NO FINE-TUNING:** Inference and hardware profiling only.
2. **COMMON DATA & SPLIT CONTRACT:**
   - Index `/data/datasets/` once and reuse the **exact same 32-frame/video uniform sampling manifest and exact same pre-cropped face frames** across all 6 Detection models (`PHD-Net`, `NPR`, `FreqNet`, `SBI`, `Effort`, `GenD`).
   - Standardize polarity: Detection `p_fake in [0, 1]` (`0=real, 1=fake`); IML `p_mask in [0, 1]` (`1=forged, 0=authentic`).
   - **CRITICAL FOR PHD-Net:** Feed `[0, 1]` float32 RGB ONLY without external ImageNet mean/std normalization.
   - **CRITICAL FOR DOLOS:** Invert raw Dolos PNG masks before computing metrics (`gt_mask = 1.0 - (mask_255 / 255.0)`).
   - Keep `num_workers` between `4` and `8` to avoid unified-memory page-cache OOM.
   - Continue past any per-model or per-dataset failure; log errors in `run_status.md` and `benchmark_summary.json`.

### Execution Suites
1. **Suite 1 — Hardware & Efficiency Benchmark (all 8 `PASS` models, `FP32` & `BF16`):**
   - Measure total `params_m`, `gmacs` and `gflops = 2 * gmacs` via `fvcore` (fallback `thop`) on native forward pass (`224×224`, `PHD-Net` in both `compute_mask=False` and `compute_mask=True`, `380×380` for SBI, and both `224×224` & `1024×1024` for TruFor; exclude face detection).
   - Measure `Batch=1` and `Batch=32` (`Batch=1` only for TruFor) with **20 warm-up + 100 timed iterations** using `torch.cuda.synchronize()`: report `latency_p50_ms`, `latency_p95_ms`, `fps`, and `peak_gpu_mem_mb` (`reset_peak_memory_stats()` -> `max_memory_allocated() / 1024**2`).
   - For `Effort`: initialize/SVD in `FP32`, then benchmark forward pass in both `FP32` and `BF16` autocast.
2. **Suite 2 — In-Domain & Compression Robustness (`FF++ C23` & `C40` — 6 Detection models):**
   - Official FF++ 140 test identities (700 test videos across 4 manipulations + real, 32 uniform frames/video).
   - Report `frame_auc`, `video_auc_mean` (primary), `video_auc_median`, `frame_eer`, `video_eer`, `video_ap`, `video_acc` (@0.5), and `delta_c23_c40 = video_auc_mean(C23) - video_auc_mean(C40)`.
3. **Suite 3 — Zero-Shot Cross-Dataset Generalization (`Celeb-DF v2`, `DFDC-test`, `DF40` — 6 Detection models):**
   - `Celeb-DF v2` (`List_of_testing_videos.txt`: 518 videos), `DFDC-test` (5,000 videos), `DF40` (Protocols 1–4: report `frame_auc` on all subsets and `video_auc` on FS & FR only), 32 uniform frames/video.
4. **Suite 4 — Pixel Localization / IML (`PHD-Net` [`compute_mask=True`], `DeCLIP`, `TruFor` on `P-FF++` C23/C40 & `Dolos`):**
   - Apply `max_size=2048` / tiling guard for `TruFor`. Resize `PHD-Net` `(224×224)` and `DeCLIP` `(256×256)` probability maps bilinearly to ground-truth mask `(H, W)`. Invert Dolos GT masks (`1 - mask/255`).
   - Compute **`tampered-only`** pixel metrics: `iou_05`, `miou_05`, `dice_f1_05` (threshold `0.5`), `best_f1`, and `pixel_auc`.
   - Compute **`all-images`** image/false-positive metrics: `image_auc`, `image_f1`, and `pixel_fpr` (on authentic images).

### Required Final Outputs (`/workspace/sota_bench/results/`)
- `hardware_benchmark.csv`
- `detection_benchmark.csv`
- `iml_benchmark.csv`
- `benchmark_summary.json`
- `run_status.md` (executive summary, executed vs failed models/datasets, and formatted comparison tables)

Begin immediately with indexing `/data/datasets/` and Suite 1, then Suites 2–4, and present the summary tables upon completion.
````

---

## Bölüm 2 — Ön Koşullar ve Dizin Sözleşmesi

Hem ajanın hem manuel kurulum yapan kullanıcının aynı yol yapısını kullanması için aşağıdaki dizin kontratı esas alınır.

### 2.1. Önerilen Dizin Yerleşimi

```text
/workspace/sota_bench/
├── checkpoints/
│   ├── phdnet/                      # (Opsiyonel bağ; asıl ağırlık repos/PHD-Net/weights/phdnet.pt içindedir)
│   ├── npr/                         # NPR.pth, model_epoch_last_3090.pth
│   ├── freqnet/                     # 4-classes-freqnet-v2.pth
│   ├── sbi/                         # FFraw.tar, FFc23.tar
│   ├── effort/                      # FF++ / GenImage / Chameleon GDrive ckpt
│   ├── gend/                        # HF cache (yermandy/GenD_CLIP_L_14, GenD_PE_L, GenD_DINOv3_L)
│   ├── declip/                      # GCS bitdefender_ml_artifacts/declip/*.pth
│   └── trufor/                      # TruFor_weights.zip -> trufor.pth.tar
├── repos/                           # 8 modelin git clone klasörleri (PHD-Net -b phdnet-v2-training)
├── wrappers/                        # Modüler base_wrapper.py ve model sarmalayıcıları
├── logs/                            # Model bazlı kurulum ve hata günlükleri
└── results/                         # Nihai CSV, JSON ve Markdown raporları

/data/datasets/                      # Makinede hazır bulunduğu varsayılan veri kök dizini
├── ffpp/                            # FF++ C23, C40 videoları/kareleri (720/140/140) ve P-FF++ maskeleri
├── celebdf_v2/                      # Celeb-real, Celeb-synthesis, List_of_testing_videos.txt (518 video)
├── dfdc_test/                       # DFDC test alt kümesi (5.000 video) ve etiket dosyası
├── df40/                            # DF40 test alt kümesi (4 protokol: FS, FR, EFS, FE)
├── dolos/                           # Dolos test görüntüleri ve ters polariteli maskeleri (0=sahte, 255=gerçek)
└── processed_faces/                 # (Varsa) önceden çıkarılmış ortak yüz kırpmaları & 32-kare manifestleri
```

> **Modüler Genişletilebilirlik:** `wrappers/` altındaki soyut temel sınıf (`base_wrapper.py`), sonradan eklenecek harici modelleri (yeni bir Python sarmalayıcısı kaydederek mevcut sonuç CSV/JSON dosyalarına satır ekleyecek biçimde) kolayca kabul edecek şekilde temiz tutulur.

### 2.2. DGX Spark Donanım ve Docker Ön Doğrulama Komutları

Kuruluma geçmeden önce tek DGX Spark düğümünde şu 4 kontrol çalıştırılmalıdır:

```bash
# 1. ARM64 mimari ve işletim sistemi kontrolü (aarch64 ve Ubuntu 24.04 beklenir)
uname -m && cat /etc/os-release | grep -E "PRETTY_NAME|VERSION"

# 2. GPU, sürücü ve CUDA 13.x kontrolü
nvidia-smi

# 3. Docker ve NVIDIA Container Toolkit erişim testi
docker --version && docker run --rm --gpus all nvcr.io/nvidia/pytorch:25.11-py3 \
  python3 -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda, 'Arch:', torch.cuda.get_device_capability(0))"

# 4. Hazır veri kümesi dizininin varlık kontrolü
ls -lh /data/datasets/
```

> **Beklenen Çıktı:** `uname -m` → `aarch64`; `torch.cuda.get_device_capability(0)` → `(12, 1)` (`sm_121`). Eğer `25.11-py3` yerine daha güncel bir CUDA 13 ARM64 NGC etiketi (`26.01-py3` vb.) mevcutsa o etiket de kullanılabilir.

---

## Bölüm 3 — DGX Spark (`aarch64` / `sm_121`) Konteyner ve Bağımlılık Stratejisi

DGX Spark ortamında en sık karşılaşılan hata kaynağı, `x86_64` varsayan `pip install -r requirements.txt` komutlarının **NGC içindeki `sm_121` uyumlu `torch` / `torchvision` kurulumunu ezmesi** veya `aarch64` wheel'i olmayan paketlerin (`mmcv-full==1.5.3`, `dlib==19.24.0`, `onnxruntime-gpu`) derlemede kırılmasıdır.

### 3.1. Altın Konteyner Kuralı (Tek Ortak NGC İmajı + Constraints İzolasyonu)

Tüm 8 model için tek baz imaj olarak **NVIDIA NGC ARM64 PyTorch** kullanılır:

```bash
docker run -it --name sota-bench \
  --gpus all \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -v /workspace/sota_bench:/workspace/sota_bench \
  -v /data/datasets:/data/datasets:ro \
  nvcr.io/nvidia/pytorch:25.11-py3 \
  bash
```

Konteyner içine girdikten sonra mevcut `torch` ve `torchvision` sürümleri kilitlenerek yalnızca eksik hafif bağımlılıklar kurulur:

```bash
# Sistem araçları
apt-get update && apt-get install -y --no-install-recommends git git-lfs ffmpeg curl wget unzip

# PyTorch'u koruyan kısıtlama dosyası oluştur
python3 - <<'PY' > /tmp/torch-constraints.txt
import torch, torchvision
print(f"torch=={torch.__version__.split('+')[0]}")
print(f"torchvision=={torchvision.__version__.split('+')[0]}")
PY

# Ortak hafif bağımlılıklar (torch/torchvision'a dokunmadan)
pip install --no-cache-dir -c /tmp/torch-constraints.txt \
  "transformers>=4.56.2" "timm>=1.0.20" scikit-learn scipy tqdm pyyaml pillow \
  matplotlib huggingface_hub gdown thop fvcore ftfy regex torchmetrics \
  packaging einops kornia yacs scikit-image

# OpenCV mevcut değilse pinlemesiz opencv-python-headless kur (PHD-Net src/dataset.py gereksinimi)
python3 -c "import cv2" 2>/dev/null || pip install --no-cache-dir -c /tmp/torch-constraints.txt opencv-python-headless

# SBI için PyTorch bağımlılıklarını ezmeden sadece model/detector paketleri
pip install --no-cache-dir --no-deps efficientnet-pytorch retinaface_pytorch
```

---

## Bölüm 4 — Model Bazlı Kurulum, Ağırlık İndirme ve Gerçek Kod Yamaları (8 Model: PHD-Net + 7 Rakip)

Her model için tek kural geçerlidir: **Yalnızca çıkarım (`model.eval()` + `torch.inference_mode()`), sabit/doğrulanmış açık ağırlık**. Aşağıdaki kartlar doğrudan 8 deponun gerçek kaynak kodlarından doğrulanmıştır:

### 4.0. PHD-Net (Hedef Model — Detection + IML)
* **Repo & Zorunlu Dal:** `https://github.com/4topal/phd-net.git` — **MUTLAKA `-b phdnet-v2-training` dalı** klonlanmalıdır (`main` eski prototiptir; `src/evaluate.py`, `src/train.py` ve `weights/phdnet.pt` yalnızca `phdnet-v2-training` dalındadır).
* **Gerçek Ağırlık:** Doğrudan repo içinde **`weights/phdnet.pt`** (`6,192,975` byte ≈ 5.91 MB, `.gitignore` L23 istisnası). `pretrained_source: "FF++ (PHD-Net v2)"`.
* **Giriş & Normalizasyon:** **`224×224` RGB**, **`[0, 1]` ham `float32`** (`src/phasefreq_net.py:301–311, 424–447`). **KRİTİK:** Dışarıdan ImageNet mean/std **kesinlikle uygulanmaz**; `PHDNet.forward()` ImageNet normalizasyonunu yalnızca `spatial_backbone` (`edgenext_xs`) öncesinde kendi uygular, `QPC` ve `8×8 DCT` (`HER`) `[0, 1]` RGB alır.
* **Çıktı & Polarite (`src/phasefreq_net.py:424–531`):** `out = model(rgb, compute_mask=True/False)`:
  * Tespit: `torch.sigmoid(out["logits"]).flatten()` (`0 = real`, `1 = fake`).
  * IML (`compute_mask=True`): `torch.sigmoid(out["mask_logits"])` (`(B, 1, 224, 224)` → hedef maske `(H, W)` boyutuna `BILINEAR`; **`1 = sahte/manipüle`, `0 = gerçek`**).
* **Zorunlu Kod Yamaları:**
  1. `Containerfile` (`amd64` + CUDA 12.8 + WSL2), `run.sh` (`podman`) ve `requirements.txt` (`onnxruntime-gpu==1.22.0`, `opencv-python-headless==5.0.0.93`) atlanır; NGC ARM64 konteyneri + `timm>=1.0.9` yeterlidir.
  2. `src/evaluate.py:814` `torch.load(args.checkpoint, map_location=device)` çağrısına `weights_only=False` eklenmelidir.
  3. Wrapper içinde `PHDNet(ablation_mode="full", use_pretrained_backbone=False)` kurulup `ckpt = torch.load(..., map_location='cpu', weights_only=False); model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)` uygulanır.

### 4.1. NPR — *Neighboring Pixel Relationships* (CVPR 2024 — Detection)
* **Repo:** `https://github.com/chuangchuangtan/NPR-DeepfakeDetection`
* **Gerçek Ağırlıklar:** Repo kökünde `NPR.pth` (`17,393,733` byte) ve `model_epoch_last_3090.pth` (`5,842,385` byte, ProGAN-4class); ayrıca GenImage `sdv4` için GDrive klasörü: `https://drive.google.com/drive/folders/1_mD17F94xMbJqEAsWRW1gVsZ5db6YamI?usp=sharing` (`NPR/README.md:143, 148, 227`). `pretrained_source: "AIGC-ProGAN/4-class"`.
* **Giriş & Normalizasyon:** **RGB**, `Resize((256, 256))` + opsiyonel `CenterCrop(224)` (`options/base_options.py:30–31`, `data/datasets.py:26–50`), `ToTensor()` + **ImageNet** `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`.
* **Çıktı & Polarite:** `(B, 1)` ham logit → `torch.sigmoid(out).flatten()` (`validate.py:16`). **`0 = real`, `1 = fake`**.
* **Zorunlu Kod Yamaları:**
  1. `networks/resnet.py:154` `x - self.interpolate(x, 0.5)` tek (`odd`) boyutlu görsellerde şekil uyuşmazlığı verir (`README.md:150–156`). Wrapper'da giriş boyutu çift sayıya (`224×224` veya `H - H%2, W - W%2`) sabitlenmelidir.
  2. `test.py:54` ham `state_dict`, `validate.py:31–32` `ckpt['model']` bekler. Wrapper'da `torch.load(..., map_location='cpu', weights_only=False)` ile `ckpt['model'] if 'model' in ckpt else ckpt` kullanılmalıdır.

### 4.2. FreqNet (AAAI 2024 — Detection)
* **Repo:** `https://github.com/chuangchuangtan/FreqNet-DeepfakeDetection`
* **Gerçek Ağırlık:** Repo kökünde **`4-classes-freqnet-v2.pth`** (`7,496,107` byte). *(Dikkat: `README.md:63` komutunda `4-classes-freqnet.pth` yazar ancak repoda fiilen `4-classes-freqnet-v2.pth` bulunur.)* `pretrained_source: "AIGC-ProGAN/4-class"`.
* **Giriş & Normalizasyon:** **RGB**, `Resize((256, 256))` + opsiyonel `CenterCrop(224)` (`data/datasets.py:26–50`), `ToTensor()` + **ImageNet** mean/std.
* **Çıktı & Polarite:** `(B, 1)` ham logit → `torch.sigmoid(out).flatten()` (`validate.py:16`). **`0 = real`, `1 = fake`**.
* **Zorunlu Kod Yamaları:**
  1. **KRİTİK:** `networks/freqnet.py` (L96–97, L101–102, L107–108, L112–113) 8 adet öğrenilebilir parametreyi (`weight1..4`, `bias1..4`) doğrudan `.cuda()` ile başlatır; diğer katmanlar CPU'da kaldığından `model = freqnet().to(device)` çağrısı zorunludur.
  2. `torch.fft` kullanımı PyTorch 2.x ile uyumludur; `torch.load(..., map_location='cpu', weights_only=False)` ve esnek `ckpt['model']`/ham `state_dict` yüklemesi uygulanmalıdır.

### 4.3. SBI — *Self-Blended Images* (CVPR 2022 — Detection)
* **Repo:** `https://github.com/mapooon/SelfBlendedImages`
* **Gerçek Ağırlıklar:** Repo içinde yoktur; `SBI/README.md:59–60, 75` üzerinden `./weights/` altına indirilir (`pretrained_source: "FF++ Self-Blended"`):
  * `FFraw.tar`: `https://drive.google.com/file/d/12sLyqBp0VFwdpA-oZLdIOkOTkz_ZnIhV/view?usp=sharing`
  * `FFc23.tar`: `https://drive.google.com/file/d/1X0-NYT8KPursLZZdxduRQju6E52hauV0/view?usp=sharing`
* **Giriş & Normalizasyon:** **`380×380` RGB** (`src/configs/sbi/base.json:5`). **KRİTİK:** Normalizasyon yalnızca **`[0, 1]` (`/ 255.0`)** şeklindedir (`inference_image.py:42`, `inference_video.py:38`, `utils/sbi.py:95–96`); **ImageNet mean/std kesinlikle uygulanmaz!**
* **Çıktı & Polarite:** `Detector` (`EfficientNet-B4`, `advprop=True, num_classes=2`) → `(B, 2)` logit → `softmax(dim=1)[:, 1]` (`0 = real`, `1 = fake`).
* **Zorunlu Kod Yamaları:**
  1. **KRİTİK:** `src/inference/inference_image.py:33–34` içinde `import cv2` eksiktir (`NameError`) ve tab/boşluk karışıklığı (`TabError`) vardır. Wrapper bu CLI betiğini değil doğrudan `src/inference/model.py` içindeki `Detector` sınıfını import etmelidir.
  2. `dlib` yalnızca `src/preprocess/crop_dlib_ff.py:11` içindedir — kurulmaz. Ortak ön-kırpılmış yüz kareleri doğrudan `380×380` boyutuna alınarak verilir (`retinaface_pytorch` yalnızca tam kare gerekirse kullanılır).
  3. `torch.load(weight_path, map_location='cpu', weights_only=False)["model"]` ile yüklenir.

### 4.4. Effort — *Orthogonal Subspace Decomposition* (ICML 2025 Oral — Detection)
* **Repo:** `https://github.com/YZY-stack/Effort-AIGI-Detection`
* **Gerçek Ağırlıklar:** Baz omurga HF `openai/clip-vit-large-patch14` (veya GDrive klasörü `https://drive.google.com/drive/folders/1fm3Jd8lFMiSP1qgdmsxfqlJZGpr_bXsx?usp=drive_link`); checkpoint'ler (`Effort/README.md:77–82`):
  * **FaceForensics++ (DeepfakeBench 2-sınıf hattı):** `https://drive.google.com/file/d/1m4fyJecABU-Yk3bJ4b1WhUwQa0xCkMLI/view?usp=drive_link`
  * **GenImage `sdv1.4` (UniversalFakeDetect 1-sınıf hattı):** `https://drive.google.com/file/d/1UXf1hC9FC1yV93uKwXSkdtepsgpIAU9d/view?usp=sharing`
  * **Chameleon `sdv1.4` (UniversalFakeDetect 1-sınıf hattı):** `https://drive.google.com/file/d/1GlJ1y4xmTdqV0FfIcyBwNNU6cQird9DR/view?usp=sharing`
* **Giriş & Normalizasyon:** `224×224` **RGB**, **CLIP** `mean=[0.48145466, 0.4578275, 0.40821073]`, `std=[0.26862954, 0.26130258, 0.27577711]` (`effort_detector.py:45–46`, `validate.py:35, 42`).
* **Çıktı & Polarite:** İki hat ayrımı zorunludur: DeepfakeBench (`EffortDetector`) `(B, 2)` → `softmax(dim=1)[:, 1]`; UniversalFakeDetect (`ClipModel`) `(B, 1)` → `sigmoid()`. Her ikisinde **`0 = Real`, `1 = Fake`**.
* **Zorunlu Kod Yamaları:**
  1. `install.sh` (`torch==1.12.0+cu113`, `dlib==19.24.0`, kullanılmayan `openai/CLIP.git`) **çalıştırılmaz**; model gerçekte `transformers.CLIPModel` kullanır.
  2. `effort_detector.py:49` (`../models--openai--clip-vit-large-patch14`) ve `UniversalFakeDetect_Benchmark/models/__init__.py:7` (`/Youtu_Pangu_Security_Public/...`) yolları `"openai/clip-vit-large-patch14"` olarak yamalanır.
  3. **KRİTİK SVD KISITI:** `torch.linalg.svd` (`effort_detector.py:106, 302`, `clip_models.py:132`) **FP16 ve BF16 desteklemez**. Model başlangıçta **`float32`** kurulup SVD ve checkpoint yüklemesi tamamlandıktan sonra `BF16` ölçümüne geçilir.
  4. `torch.load(..., map_location='cpu', weights_only=False)` ve `module.` öneki temizliği uygulanır; `DeepfakeBench/test.py` sabit yolları yerine doğrudan `EffortDetector` (veya `GenD/src/model/effort/model.py`) çağrılır.

### 4.5. GenD — *Generalizable Deepfake Detection* (arXiv / WACV 2025 — Detection)
* **Repo:** `https://github.com/yermandy/GenD`
* **Gerçek Ağırlıklar (HF Hub — hepsi `FF++` eğitimli):**
  * `yermandy/GenD_CLIP_L_14` (baz `openai/clip-vit-large-patch14`)
  * `yermandy/GenD_PE_L` (baz `vit_pe_core_large_patch14_336`, `timm` gerektirir)
  * `yermandy/GenD_DINOv3_L` (baz `facebook/dinov3-vitl16-pretrain-lvd1689m`)
* **Giriş & Normalizasyon:** RGB `PIL.Image` üzerine doğrudan `model.feature_extractor.preprocess(img)` (`modeling_gend.py:45, 66, 89–92` — `CLIP_L_14` CLIP norm, `DINOv3_L` ImageNet norm, `PE_L` `input_size=(3, 224, 224)` zorlamalı `timm` norm).
* **Çıktı & Polarite:** `(B, 2)` ham logit → `logits.softmax(dim=-1)[:, 1]` (`modeling_gend.py:160–163`, `app/run.py:176–178`). **`0 = real`, `1 = fake`**.
* **Zorunlu Kod Yamaları:**
  1. `src/hf/modeling_gend.py` (`GenD.from_pretrained(...)`) minimal `torch` + `transformers>=4.56.2` (+ `GenD_PE_L` için `timm>=1.0.20`) ile çalışır; `onnxruntime-gpu==1.21.0` yalnızca `detector.py` / RetinaFace için olduğundan pre-cropped yüzlerde kurulmaz.
  2. `src/model/GenDHF.py:2` Python ≥ 3.12 (`typing.override`) ister; `modeling_gend.py` bu kısıta takılmaz.

### 4.6. DeCLIP (WACV 2025 — IML + Image Detection)
* **Repo:** `https://github.com/bit-ml/DeCLIP`
* **Gerçek Ağırlıklar:**
  * Gömülü CLIP omurgası (`models/clip/clip.py:31–41`): OpenAI Azure CDN `ViT-L-14.pt` ve `RN50.pt` (`~/.cache/clip`).
  * DeCLIP GCS checkpoint'leri (`README.md:92–104`, `storage.googleapis.com/bitdefender_ml_artifacts/declip/`):
    * `https://storage.googleapis.com/bitdefender_ml_artifacts/declip/backbone_VIT/ViT_layer20_conv-20_ldm.pth`
    * `https://storage.googleapis.com/bitdefender_ml_artifacts/declip/backbone_VIT/ViT_layer20_conv-20_lama.pth`
    * `https://storage.googleapis.com/bitdefender_ml_artifacts/declip/backbone_VIT/ViT_layer20_conv-20_repaint-p2-9k.pth`
    * `https://storage.googleapis.com/bitdefender_ml_artifacts/declip/backbone_VIT/ViT_layer20_conv-20_pluralistic.pth`
    * `https://storage.googleapis.com/bitdefender_ml_artifacts/declip/backbone_VIT/ViT_layer20_conv-20_cocosd.pth`
    * *(Opsiyonel `backbone_VIT+RN50/`):* `https://storage.googleapis.com/bitdefender_ml_artifacts/declip/backbone_VIT%2BRN50/ViT_layer20%2BRN50_layer3_conv-20_{ldm,lama,repaint-p2-9k,pluralistic}.pth`
* **Giriş & Normalizasyon:** Sabit **`224×224` RGB** (`data/datasets.py:53`), `ToTensor()` + **CLIP** `mean=[0.48145466, 0.4578275, 0.40821073]`, `std=[0.26862954, 0.26130258, 0.27577711]`.
* **Çıktı & Polarite:** `forward(x)` şekli **`(B, 65536)` ham logit** döndürür (`models/clip_models.py:198`).
  * Lokalizasyon: `torch.sigmoid(logits).view(-1, 1, 256, 256)` → `F.interpolate(..., size=(H, W), mode="bilinear", align_corners=False)`. **`1 = sahte/manipüle`, `0 = gerçek`**.
  * Görüntü tespiti: `torch.mean(torch.sigmoid(logits), dim=1)`.
* **Zorunlu Kod Yamaları:**
  1. `README.md:46–48` `pytorch=2.2.2+cu118` atlanır; `ftfy`, `regex`, `torchmetrics`, `packaging` kurulur.
  2. `models/clip/clip.py:6` içindeki `from pkg_resources import packaging` yerine (`clip.py:24`'teki `packaging.version.parse(...)` çağrısıyla uyumlu olarak) `import packaging.version` yazılır.
  3. `validate.py:124` ve `models/clip/clip.py:137` için `weights_only=False` eklenir; `CLIP:ViT-L/14,RN50` hibrit modundaki `models/clip_models.py:39` sabit `.to("cuda")` çağrısı hedef `device`'a uyarlanır.

### 4.7. TruFor (CVPR 2023 — IML + Image Detection)
* **Repo:** `https://github.com/grip-unina/TruFor`
* **Gerçek Ağırlıklar:** `https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip` (MD5: `7bee48f3476c75616c3c5721ab256ff8` → `trufor.pth.tar`), ayrıca depoda hazır `TruFor_train_test/pretrained_models/noiseprint++/noiseprint++.th` ve `segformers/mit_b2.pth`. *(Depoda HuggingFace aynası yoktur.)*
* **Giriş & Normalizasyon:** Tam çözünürlük keyfi **`H × W` RGB** (`batch_size=1`), **`float32 / 256.0`** (`test_docker/src/data_core.py:38–39`). Model `forward(rgb)` içinde `[0, 1)` veriyi Noiseprint++ (`self.dncnn`) dalına, RGB dalını ise ImageNet normalizasyonuna (`self.prepro`) gönderir.
* **Çıktı & Polarite (`test_docker/src/trufor_test.py:128–155`):** `out, conf, det, _ = model(rgb_div_256)`:
  * Lokalizasyon: `F.softmax(out[0], dim=0)[1]` (`1 = sahte/forged`, `0 = orijinal/pristine`).
  * Güven: `torch.sigmoid(conf[0])[0]`; Görüntü tespiti: `torch.sigmoid(det).item()` (`1 = sahte`, `0 = orijinal`).
* **Zorunlu Kod Yamaları:**
  1. `TruFor_train_test/` (`mmcv-full==1.5.3`, `jpegio==0.2.2`, `python=3.7`) yerine saf PyTorch **`test_docker/src/`** tabanı kullanılır.
  2. `test_docker/src/trufor_test.py:84`, `builder_np_conf.py:107` ve `dual_segformer.py:443` `torch.load` çağrılarına `weights_only=False` eklenir; `test_docker/metrics.py:122` `np.PINF` → `np.inf` yapılır.
  3. **KRİTİK VRAM OOM KORUMASI:** `dual_segformer.py:114–136` tam `(q @ k.T)` dikkat matrisi nedeniyle çok yüksek çözünürlükte OOM verebilir; wrapper'da `max_size=2048` (`TruFor_train_test/lib/config/trufor_ph3.yaml:48` `VALID.MAX_SIZE: 2048` standardı) veya örtüşmeli tiling uygulanmalıdır.

---

## Bölüm 5 — Çekirdek 4'lü Literatür Standardı Benchmark Protokolü

### 5.1. Paket 1 — Donanım ve Verimlilik Benchmarkı (Tüm 8 Model)
Tüm modeller izole şekilde (`model.eval()`, `torch.inference_mode()`) ölçülür:
* **Params (M):** Toplam parametre sayısı ($10^6$).
* **MACs & GFLOPs (`fvcore` / `thop`):** Tek görüntü (`B=1`, modelin yerel giriş boyutu: `224×224`, `PHD-Net` için hem `compute_mask=False` hem `compute_mask=True`, SBI `380×380`, TruFor için `224×224` ve temsili IML `1024×1024` ayrı satır). $1\text{ MAC} = 2\text{ FLOPs}$ kuralı gereği araç adı (`fvcore` birincil) ile birlikte hem **`gmacs`** hem **`gflops = 2 × gmacs`** raporlanır (ön-işleme yüz tespiti hariç).
* **Gecikme (p50 / p95 ms), FPS & Peak VRAM:** **20 warm-up** + **100 zamanlı iterasyon**; her adım öncesi ve sonrası `torch.cuda.synchronize()`. Hem **`Batch = 1`** ($\text{FPS} = 1000 / \text{p50\_ms}$) hem **`Batch = 32`** ($\text{FPS} = 32000 / \text{p50\_ms}$; TruFor `Batch=1`), hem **`FP32`** hem **`BF16`** (`torch.autocast("cuda", dtype=torch.bfloat16)`; Effort için SVD `float32`, ileri geçiş `BF16`) ölçülür. Tepe bellek: `torch.cuda.reset_peak_memory_stats()` → `torch.cuda.max_memory_allocated() / (1024**2)` (MiB).

### 5.2. Paket 2 — İkili Tespit: FF++ C23 & C40 + Sıkıştırma Dayanıklılığı (6 Detection Modeli)
* **Modeller:** `PHD-Net`, `NPR`, `FreqNet`, `SBI`, `Effort`, `GenD`.
* **Veri Bölünmesi & Örnekleme:** FF++ resmi **720 eğitim / 140 doğrulama / 140 test** kimlik ayrımı (4 yöntemde 140 gerçek + 560 sahte = **700 test videosu**), video başına tekdüze **32 kare/video**.
* **Metrikler:** `Frame-AUC`, `Video-AUC (mean)` (birincil: video kare olasılıklarının ortalaması), `Video-AUC (median)` (uç-değer duyarlılık sütunu), `Frame-EER`, `Video-EER`, `Video-AP`, `Video-Acc (@0.5)` ve **$\Delta_{\text{C23}\to\text{C40}} = \text{Video-AUC}_{\text{C23}} - \text{Video-AUC}_{\text{C40}}$**.

### 5.3. Paket 3 — Zero-Shot Çapraz Genelleme (6 Detection Modeli)
* **Modeller:** `PHD-Net`, `NPR`, `FreqNet`, `SBI`, `Effort`, `GenD` (aynı 32-kare/video yüz kırpımı manifesti).
* **Veri Kümeleri:**
  * **`Celeb-DF v2`:** Resmi `List_of_testing_videos.txt` (**518 test videosu**: 178 gerçek + 340 sahte).
  * **`DFDC-test`:** Resmi **5.000 test videosu**.
  * **`DF40`:** 4 yapılandırılmış protokol (**Protocol-1 Cross-Forgery**, **Protocol-2 Cross-Domain**, **Protocol-3 Unknown Forgery & Domain**, **Protocol-4 One-Versus-All**). Tüm alt kümelerde **Frame-AUC** raporlanır; EFS ve FE hareketsiz görüntü olduğu için **Video-AUC** yalnızca **FS ve FR** alt kümelerinde raporlanır.

### 5.4. Paket 4 — Piksel Lokalizasyonu / IML (3 IML Modeli × 2 Küme)
* **Modeller:** `PHD-Net` (`compute_mask=True`), `DeCLIP`, `TruFor` (`max_size=2048` veya tiling korumalı).
* **Veri Kümeleri:** `P-FF++` (`C23` ve `C40` maskeleri) ve `Dolos`.
* **Zorunlu Dolos Polarite Dönüşümü:** Dolos PNG maskeleri ters polariteli olduğu için (`0=sahte, 255=gerçek`) metrikten önce `gt_mask = 1.0 - (mask_255 / 255.0)` uygulanır. `PHD-Net` (`224×224`) ve `DeCLIP` (`256×256`) olasılık haritaları GT maske boyutuna `BILINEAR` enterpole edilir.
* **Tampered-Only vs. All-Images Kuralı:**
  * Boş gerçek maskelerdeki $0/0$ ve tek-piksel $0.0$ bozulmasını önlemek için **`IoU@0.5`**, **`mIoU@0.5`**, **`Dice(F1)@0.5`**, **`best-F1`** ve **`Pixel-AUC`** yalnızca manipüle edilmiş (**`tampered-only`**) görüntülerde hesaplanır.
  * Gerçek görüntüleri de içeren tüm küme (**`all-images`**) üzerinde **`Image-AUC`**, **`Image-F1`** ve gerçek görüntülerdeki yanlış pozitif piksel oranı (**`Pixel-FPR`**) ayrı sütunlarda raporlanır.

---

## Bölüm 6 — Standart Çıktı Dosyaları ve JSON/CSV Şeması

Tüm çıktılar `/workspace/sota_bench/results/` dizini altında iki aşamaya göre üretilir:

### 6.1. Aşama 1 (Çalıştırılabilirlik Doğrulaması) Çıktıları
1. `system_info.json`: GPU adı (`NVIDIA GB10`), `sm_121` capability, CUDA/PyTorch/NGC imaj sürümü, `uname -m` (`aarch64`), toplam birleşik bellek (`128 GB`).
2. `smoke_test_status.json`: Her 8 model için `status` (`PASS`/`FAIL`), `repo_path`, `weights_downloaded`, `weight_paths`, `input_shape`, `output_shape`, `output_range`, `fp32_ok`, `bf16_ok`, `smoke_latency_ms`, `error_if_any`.
3. `smoke_test_report.md`: 8 modelin `PASS`/`FAIL` özet tablosu, indirilen checkpoint boyutları, uygulanan yamalar ve başarısız olan modeller için tam hata teşhis notları.

### 6.2. Aşama 2 (Çekirdek 4'lü Benchmark) Çıktıları
1. `hardware_benchmark.csv`:
   `model,task_scope,input_size,precision,batch_size,params_m,flop_tool,gmacs,gflops,latency_p50_ms,latency_p95_ms,fps,peak_gpu_mem_mb,status`
2. `detection_benchmark.csv`:
   `model,pretrained_source,dataset,protocol_or_split,compression,num_frames,num_videos,frame_auc,video_auc_mean,video_auc_median,frame_eer,video_eer,video_ap,video_acc,delta_c23_c40,status`
3. `iml_benchmark.csv`:
   `model,pretrained_source,dataset,subset_or_compression,num_tampered,num_real,iou_05,miou_05,dice_f1_05,best_f1,pixel_auc,image_auc,image_f1,pixel_fpr,status`
4. `run_status.md`:
   Başarılı, kısmi ve başarısız tüm modellerin tablosu; hata alan modellerin tam istisna özeti; 8 modelin donanım, tespit ve IML özet tabloları.
5. `benchmark_summary.json` (örnek yapı):

```json
{
  "generated_at_utc": "2026-12-01T00:00:00Z",
  "hardware": {
    "device_name": "NVIDIA GB10",
    "compute_capability": "12.1",
    "arch": "aarch64",
    "cuda_version": "13.x",
    "pytorch_version": "2.x",
    "ngc_image": "nvcr.io/nvidia/pytorch:25.11-py3",
    "unified_memory_gb": 128
  },
  "datasets_evaluated": {
    "ffpp_c23": {"videos": 700, "frames": 22400, "has_masks": true},
    "ffpp_c40": {"videos": 700, "frames": 22400, "has_masks": true},
    "celebdf_v2": {"videos": 518, "frames": 16576, "has_masks": false},
    "dfdc_test": {"videos": 5000, "frames": 160000, "has_masks": false},
    "df40": {"protocols": 4, "has_masks": false},
    "dolos": {"tampered": 0, "real": 0, "has_masks": true, "mask_inverted": true}
  },
  "models": {
    "NPR": {
      "status": "success",
      "pretrained_source": "AIGC-ProGAN/4-class (NPR.pth)",
      "hardware": {},
      "detection": {}
    }
  },
  "errors": []
}
```

---

## Bölüm 7 — Bilinen Tuzaklar ve Sorun Giderme (Troubleshooting)

| Sorun / Hata Belirtisi | Kök Neden | Kesin Çözüm |
| :--- | :--- | :--- |
| `CUDA error: no kernel image is available for execution on the device` | NGC PyTorch yerine `pip install` ile `cu113`/`cu118`/`cu128` tekerleği kurulmuş; `sm_121` çekirdeği yok. | Yeni temiz NGC ARM64 konteyneri açın ve her `pip install` çağrısında `-c /tmp/torch-constraints.txt` / `--no-deps` kullanın. |
| `PHD-Net` yanlış dal (`main` klonlanmış) veya `weights/phdnet.pt` yok | Varsayılan `main` dalı eski prototiptir; güncel kod ve `weights/phdnet.pt` `phdnet-v2-training` dalındadır. | `git clone --depth 1 -b phdnet-v2-training https://github.com/4topal/phd-net.git` kullanın. |
| `PHD-Net` AUC beklenenden çok düşük (~0.50) çıkıyor | Dışarıdaki DataLoader'da ImageNet mean/std uygulanıp modele verilmiş (çift normalizasyon). | `PHDNet.forward(rgb)` yalnızca `[0, 1]` ham `float32` RGB bekler; dış ImageNet normalizasyonunu kaldırın. |
| `UnpicklingError: Weights only load failed` (`PHD-Net`, `NPR`, `FreqNet`, `SBI`, `Effort`, `DeCLIP`, `TruFor`) | PyTorch 2.6+ sürümünde `torch.load` varsayılanı `weights_only=True` olmuştur. | Güvenilir checkpoint yüklemelerinde `torch.load(..., map_location='cpu', weights_only=False)` kullanın (`src/evaluate.py:814` dahil). |
| `NPR` `RuntimeError: The size of tensor a must match tensor b` | `x - self.interpolate(x, 0.5)` tek (`odd`) piksel boyutlu görsellerde 1 piksel fark üretir. | Giriş yüksekliği ve genişliğini çift sayıya (`224×224` veya `H - H%2, W - W%2`) sabitleyin. |
| `FreqNet` ağırlık bulunamıyor veya cihaz uyuşmazlığı hatası | README'de `4-classes-freqnet.pth` yazar (gerçek dosya `4-classes-freqnet-v2.pth`); `__init__` içindeki 8 parametre `.cuda()` ile başlar. | `4-classes-freqnet-v2.pth` dosyasını verin ve kurulumdan hemen sonra `model.to(device)` çağırın. |
| `SBI` `NameError: name 'cv2' is not defined` / aşırı düşük AUC (~0.50) | `inference_image.py` L33–34 bozuk (`import cv2` eksik + tab hatası) veya modele yanlışlıkla ImageNet normalizasyonu uygulanmış. | `Detector` sınıfını doğrudan import edin, `dlib`'i atlayın ve **`380×380` RGB `[0, 1]` (`/ 255.0`)** dışında normalizasyon uygulamayın. |
| `Effort` `NotImplementedError: linalg_svd` (BF16/FP16) veya `OSError` CLIP yolu | `torch.linalg.svd` FP16/BF16 desteklemez; `effort_detector.py:49` yerel `../models--openai--clip-vit-large-patch14` arar. | CLIP yolunu `"openai/clip-vit-large-patch14"` yapın; SVD/yükleme adımını `float32` çalıştırıp sonra `BF16` autocast uygulayın. |
| `DeCLIP` `ImportError: pkg_resources` veya Dolos IoU/AUC ters çıkması | Eski `models/clip/clip.py:6` `pkg_resources` importu; Dolos maskelerinde `0=sahte, 255=gerçek` polaritesi ters çevrilmemiş. | `import packaging.version` yaması yapın (`clip.py:24` ile uyumlu); Dolos GT maskelerine `1.0 - mask_255 / 255.0` uygulayın. |
| `TruFor` yüksek çözünürlükte GPU OOM (`128 GB` olsa bile) veya `np.PINF` hatası | `dual_segformer.py` tam `(q @ k.T)` dikkat matrisi 12 MP görsellerde bellek patlatır; NumPy 2.0'da `np.PINF` kaldırılmıştır. | Hafif `test_docker/src/` kullanın, `np.PINF` → `np.inf` yapın ve girişe `max_size=2048` veya örtüşmeli tiling uygulayın. |
| `onnxruntime-gpu==1.21.0` veya `dlib` kurulum hatası (`GenD` / `SBI` / `Effort`) | `linux/aarch64` + CUDA 13 için `onnxruntime-gpu` wheel yok; `dlib` ARM64 derlemesi kırılır. | Kurmayın. Ortak önceden kırpılmış yüz kareleri üzerinden bu yüz tespitçilerini atlayın. |
