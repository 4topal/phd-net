# PHD-Net

Bir videodaki yüzün sahte (deepfake) olup olmadığını söyleyen ve değiştirilen bölgeyi işaretleyen küçük bir model: 1,51 milyon parametre. Kocaeli Üniversitesi Bilgisayar Mühendisliği bitirme projesi.

- **Tespit ve konum birlikte:** tek model hem kararı hem de piksel düzeyinde maskeyi üretir.
- **Yerel demo:** video tarayıcıda, bu bilgisayarda incelenir; hiçbir yere gönderilmez.
- **Yeniden üretilebilir:** repodaki model tek komutla ölçülür ve beklenen sonuçlarla karşılaştırılır.

## Sonuçlar

Repodaki modelin (seed 42) video AUC değerleri. Model yalnızca FaceForensics++ c23 ile eğitildi.

| Test verisi | Video AUC |
|---|---|
| FaceForensics++ c23 | 0,975 |
| FaceForensics++ c40 (güçlü sıkıştırma) | 0,813 |
| DFD c23 / c40 | 0,840 / 0,631 |
| DFDC-P | 0,818 |
| Celeb-DF v2 | 0,775 |
| DF40 (40 yöntemin ortalaması) | 0,764 |
| DFDC | 0,751 |
| FaceShifter c23 / c40 | 0,735 / 0,667 |
| WildDeepfake | 0,731 |
| FFIW-10K | 0,646 |
| DOLOS | 0,544 |

FaceForensics++ c23 testinde maskenin Dice değeri 0,753'tür. Beş eğitimin ortalaması FF++ c23'te 0,971, c40'ta 0,818, Celeb-DF v2'de 0,774'tür.

**Sınırlar:** Model, eğitildiğinden farklı kaynaklarda ve güçlü sıkıştırmada belirgin biçimde daha çok yanılır. Skor bir olasılık değildir; karar tek başına kanıt sayılmaz.

## Kurulum

[Podman](https://podman.io/) gerekir (Windows'ta Podman Desktop + WSL 2). İmaj ilk komutta kurulur; paket sürümleri sabittir ve birkaç GB iner.

```powershell
.\run.ps1 src/phdnet/cli.py --help              # Windows; GPU için: .\run.ps1 -Gpu ...
```
```sh
./run.sh src/phdnet/cli.py --help               # Linux; GPU için: ./run.sh --gpu ...
```

Yüz bulucu (RetinaFace, yaklaşık 100 MB) ilk kullanımda, omurga ağırlığı (yaklaşık 9 MB) ilk eğitimde iner. Bunlardan sonra `-Offline` / `--offline` ile ağsız çalışılabilir.

## Kullanım

### Tek video

```powershell
.\run.ps1 -Gpu src/phdnet/cli.py analyze datasets/video.mp4 --out outputs_v3/analiz
```

### Demo

```powershell
.\run.ps1 -Gpu -Port 8000 src/phdnet/cli.py demo      # sonra http://127.0.0.1:8000
```

Kendi dosyanızı yükleyebilirsiniz. Örnek videolar FaceForensics++ ve Celeb-DF v2 test bölümlerindendir, repoda yoktur; veri setleri `datasets/` altındaysa görünür.

### Sonuçları yeniden üretme

```powershell
.\run.ps1 src/phdnet/cli.py reproduce --list          # hangi veri hazır, eksik için ne yapılmalı
.\run.ps1 -Gpu src/phdnet/cli.py reproduce            # ölç ve beklenen sonuçlarla karşılaştır
```

Yalnızca eldeki veri setleri ölçülür. Fark en çok 0,001 ise ve kareler aynıysa sonuç `OK` olur. Kesilirse aynı komut kaldığı yerden sürer. Çıktıdaki "face crops differ" notu yüz görüntülerinin bizimkilerden farklı olduğunu söyler; olası nedenler eksik video ya da farklı veri seti sürümüdür.

### Eğitim

```powershell
.\run.ps1 -Gpu src/phdnet/cli.py train --list                      # raporlanan 20 model
.\run.ps1 -Gpu src/phdnet/cli.py train --run 00_full --seed 42     # tam model
```

- Tam model yaklaşık 14 GB GPU belleği ister. RTX 5080 Laptop'ta bir eğitim 2-4 saat sürdü. Kesilen eğitim son biten epoch'tan sürer.
- Eğitim aynı sayıları birebir vermez, çünkü GPU işlemleri belirlenimci değildir. Tam modelin FF++ c23 video AUC'si için tek eğitimde beklenen aralık 0,971 ± 0,013'tür (5 eğitimden, %95).

Eğitilen modeli ölçmek için:

```powershell
.\run.ps1 -Gpu src/phdnet/cli.py measure --config configs/measure/seed42.yaml output=outputs_v3/my_model models.00_full_seed42.scorer.checkpoint=outputs_v3/reproduce_train/00_full/seed42/best_staged.pt
```

`08_no_loc` ve `16_baseline` için `best_staged.pt` yerine `best_cls.pt` kullanılır.

## Veri setleri

Repoda veri yoktur. Her veri seti kendi sahibinden, kendi koşullarıyla alınır. En az FaceForensics++ gerekir; diğerleri yalnızca kendi ölçümleri içindir.

| Veri seti | Kaynak | Bizim kullandığımız |
|---|---|---|
| FaceForensics++, FaceShifter, DFD | [ondyari/FaceForensics](https://github.com/ondyari/FaceForensics) | c23 ve c40 videoları, maskeler, [resmî bölme](https://github.com/ondyari/FaceForensics/tree/master/dataset/splits) (720/140/140) |
| Celeb-DF v2 | [yuezunli/celeb-deepfakeforensics](https://github.com/yuezunli/celeb-deepfakeforensics) | Resmî 518 test videosu |
| DFDC, DFDC-P | [SCLBD/DeepfakeBench](https://github.com/SCLBD/DeepfakeBench) | İşlenmiş sürüm ve JSON listeleri |
| WildDeepfake | [xingjunm/wild-deepfake](https://github.com/xingjunm/wild-deepfake) | Test bölümü |
| FFIW-10K | [tfzhou/FFIW](https://github.com/tfzhou/FFIW) | Doğrulama bölümü |
| DF40 | [YZY-stack/DF40](https://github.com/YZY-stack/DF40) | Test bölümü ve JSON listeleri |
| DOLOS | [bit-ml/dolos](https://github.com/bit-ml/dolos) | Test verisi |

<details>
<summary>Klasör düzeni ve hazırlama</summary>

```
datasets/
  FF_Dataset/
    splits/{train,val,test}.json                                  resmî repodaki dataset/splits dosyaları
    original_sequences/youtube/{c23,c40}/videos/*.mp4
    original_sequences/actors/{c23,c40}/videos/*.mp4              DFD gerçekleri
    manipulated_sequences/<yöntem>/{c23,c40}/videos/*.mp4
    manipulated_sequences/<yöntem>/masks/videos/*.mp4
  celebdf_v2/   Celeb-real/  Celeb-synthesis/  YouTube-real/  List_of_testing_videos.txt
  dfdc/         DFDC/  DFDC.json  DFDCP/  DFDCP.json
  wilddeepfake/ real_test/  fake_test/
  ffiw10k/      source/val/  target/val/  target_mask/val/
  df40test/     <yöntem klasörleri>/  FaceForensics++_real_data_for_DF40/  .../dataset_json/*.json
  dolos/wacv_data/
```

`<yöntem>`: Deepfakes, Face2Face, FaceSwap, NeuralTextures, FaceShifter, DeepFakeDetection. Başka bir yer için `PHD_NET_DATASETS`, `PHD_NET_FFPP` ve `PHD_NET_CELEBDF` ortam değişkenleri kullanılır.

Video olarak gelen setlerde (`ffpp`, `faceshifter`, `dfd`, `celebdf`, `ffiw10k`) önce yüzler çıkarılır, sonra manifest kurulur. Diğerlerinde (`dfdc`, `dfdcp`, `wilddeepfake`, `df40`, `dolos`) yalnızca manifest kurulur.

```powershell
.\run.ps1 -Gpu src/phdnet/cli.py extract --config configs/extract/retinaface_32f.yaml --dataset ffpp
.\run.ps1 src/phdnet/cli.py build-manifest --source ffpp
```

FF++ çıkarımı 10.000 videodan yaklaşık 320.000 yüz görüntüsü üretir ve kesilirse kaldığı yerden sürer. Çıkarım ayarları değiştirilmemelidir; sonuçlar bu görüntülere bağlıdır.

</details>

## Depo yapısı

| Yol | İçerik |
|---|---|
| `src/phdnet/` | Kaynak kod: yüz çıkarma, model, eğitim (`training/`), ölçüm, istatistik, grafik, açıklanabilirlik, demo |
| `configs/` | Bütün ayarlar; `seed42/` altında beklenen sonuçlar ve karar eşikleri |
| `weights/` | Yayımlanan model (tam model, seed 42) |
| `models/` | Yüz bulucu; indirilen ağırlıklar da buraya gelir |
| `tests/` | Birim testleri |

Kodda faz haritasının adı `quaternion` / `QPC` olarak geçer. Hesap kuaterniyon işlemi içermez; ad, eğitilmiş modellerle uyum için korunuyor.

```powershell
.\run.ps1 tests/run_pytest.py -q tests/unit       # birim testleri
```

## Bilinen kısıtlar

- Raporlanan modeller iki bilinen hatayla eğitildi. Aynı sonuçları vermesi için eğitim kodu düzeltilmedi: model seçiminde aynı kaynaktan üretilen dört sahte tek video sayılır (test ölçümünü etkilemez) ve sınır kaybı maskeyi biraz geniş öğretir.
- Repoda tek model vardır; diğer 19 modelin ağırlıkları yayımlanmadı.
- Yalnızca Windows, Podman (WSL 2) ve RTX 5080 Laptop ile denendi. `run.sh` ile Linux'ta GPU kullanımı denenmedi.
- Ağırlık FaceForensics++ ile eğitildiği için o veri setinin kullanım koşulları göz önünde tutulmalıdır.
