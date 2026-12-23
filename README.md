# PHD-Net

Yüz manipülasyonu (deepfake) tespiti ve manipüle edilen bölgenin piksel düzeyinde bulunması için küçük bir model (yaklaşık 1,5 milyon parametre) ve onun veri, ölçüm ve analiz kodu. Bitirme projesi.

Model tek kareyle çalışır: EdgeNeXt-XS omurgası, bir faz haritası, 8×8 blok DCT'ye dayalı bir frekans kolu, bu kolları birleştiren bir modül, bir sınıflandırma başlığı ve bir maske başlığı. Parçaların tek tek katkısı ablasyonlarla ölçüldü.

> **Ad hakkında:** Kodda faz haritasının adı `quaternion` / `QuaternionPhaseCongruency` (QPC) olarak geçer. Hesap bir kuaterniyon işlemi içermez; renk karşıtlığı kanallarında Kovesi faz uyumudur. Ad, eğitilmiş modellerle uyum için korunuyor.

## Depo yapısı

| Yol | İçerik |
|---|---|
| `src/phdnet/` | **Güncel kaynak kod** (`import phdnet`) |
| `configs/` | Bütün ayarlar (YAML): model, kayıp, veri, ölçüm, grafik, açıklanabilirlik |
| `tests/` | Birim testleri ve eski kodla eşdeğerlik testleri |
| `archive/` | Eski kod (`src`, `src_v3`). Yalnızca referanstır; bkz. [archive/README.md](archive/README.md) |
| `weights/phdnet.pt` | **Eski sürümün** ağırlığı. Güncel sonuçlar bu ağırlıktan gelmez |
| `models/` | Yüz tespit modeli ve indirilen omurga ağırlıkları |

Git'e girmeyen klasörler: `data/` (çıkarılmış yüzler, manifestler), `datasets/` (ham veri), `outputs_v3/` (güncel eğitimler ve ölçümler), `docs/` (belgeler; giriş noktası `docs/README.md`), `outputs/` ve `ablations/` (eski sürümün günlükleri).

### `src/phdnet/` içindekiler

| Paket | Görev |
|---|---|
| `extract` | Videolardan hizalı yüz kırpma ve maske çıkarma |
| `data` | Manifestler, veri seti kataloğu, bölünmeler, SBI (self-blended images), örnekleyici |
| `models`, `losses` | Model bileşenleri ve kayıplar |
| `eval` | Tahmin, kalibrasyon, metrikler, bozulma testleri, ölçüm kuyruğu |
| `stats` | Bootstrap, DeLong, seed özetleri |
| `plots`, `profiling`, `xai` | Grafikler, verimlilik ölçümü, açıklanabilirlik |

**Eğitim döngüsü henüz bu pakette yok.** Mevcut 20 model `archive/src_v3/train_v3.py` ile eğitildi.

## Kurulum

[Podman](https://podman.io/) gerekir (Windows'ta Podman Desktop + WSL 2). İmaj ilk çalıştırmada `Containerfile`'dan kurulur; `-Build` / `--build` yeniden kurar.

```powershell
.\run.ps1 src/phdnet/cli.py paths          # Windows; GPU için: .\run.ps1 -Gpu ...
```
```sh
./run.sh src/phdnet/cli.py paths           # Linux; GPU için: ./run.sh --gpu ...
```

Veri setleri varsayılan olarak `datasets/` altında aranır. Başka yer için ortam değişkenleri: `PHD_NET_DATASETS`, `PHD_NET_FFPP`, `PHD_NET_CELEBDF`.

## Kullanım

Bütün işler `src/phdnet/cli.py` üzerinden yürür; `--help` komutları listeler.

```powershell
.\run.ps1 -Gpu src/phdnet/cli.py extract --config configs/extract/retinaface_32f.yaml --dataset ffpp
.\run.ps1 src/phdnet/cli.py build-manifest --source ffpp
.\run.ps1 src/phdnet/cli.py measure --list       # hangi ölçümler bitti, hangileri kaldı
.\run.ps1 src/phdnet/cli.py measure --tables     # biten ölçümlerden tablolar
```

Ölçüm kuyruğu `configs/measure/v3.yaml` dosyasındadır. Kesilirse kaldığı yerden sürer.

## Testler

```sh
bash tests/run_all.sh        # hepsi; GPU ve gerçek veri ister (~5 dk)
```
```powershell
.\run.ps1 tests/run_pytest.py -q tests/unit       # yalnızca birim testleri
```
