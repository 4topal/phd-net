# PHD-Net Proje Evrim Özeti (*Danışman & Sunum Raporu*)

**Amaç:** İlk çekirdek kod tabanından (`d4699f7`) bugünkü en güçlü **Faz 3** modeline kadar mimari, veri hattı, eğitim stratejisi ve ölçüm protokolünde atılan adımları yüksek seviyeli dönüm noktaları ve nicel kazanımlarla özetlemek.

---

## 1. Tek Bakışta Büyük Resim (`v1 Baz Çizgi` → `Faz 3`)

| Eksen | `v1 Baz Çizgi` (`0c7ed19`) | `Faz 3` *(En Güçlü Model)* | Net Kazanım |
| :--- | :---: | :---: | :---: |
| **Parametre Bütçesi** | `3,002,555` (`3.00M`) | **`1,505,559` (`1.51M`)** | **%-49.9** *(yarı yarıya hafifledi)* |
| **Çıkarım Hızı (Maskesiz / Maskeli)** | `—` | **`7.33 ms` (`136.4 FPS`) / `7.36 ms` (`135.9 FPS`)** | Gerçek zamanlı adli analiz |
| **P1 FF++ Piksel Maske (Dice / IoU)** | `0.7553 / 0.6944` | **`0.8783 / 0.8083`** | **`+12.30` Dice / `+11.39` IoU** |
| **P2 FaceShifter Sıfır-Atış V-AUC** | `0.7797` | **`0.7901`** (`c23=0.8022`, `c40=0.8078`) | **`+1.04`** *(ve `+2.3` `c23`)* |
| **P2 DFD Sıfır-Atış V-AUC (`c23`)** | `0.7161` (`—`) | **`0.7330`** (**`0.8076`**) | **`+1.69`** *(ve DFD Lok. `0.4429 → 0.5504`)* |
| **P3 Celeb-DF v2\* Sıfır-Atış V-AUC** | `0.8488` | **`0.8934`** (`F1@0.50 = 0.8525`) | **`+4.46` puan** |
| **XAI Yüksek-Frekans (`|Δ_high|`) Duyarlılığı** | `< 0.01` *(Faz 2B)* | **`0.063 – 0.171`** | **5× – 24×** spektral uyanış |

---

## 2. Kronolojik Dönüm Noktaları (`v0` → `Faz 3`)

```mermaid
flowchart LR
    V0["v0 Çekirdek<br/>d4699f7..e067b80"] --> V05["v0.5 Veri & Split<br/>cc7e8c5..decbbd8"]
    V05 --> V1["v1 Baz Çizgi (3.00M)<br/>0c7ed19"]
    V1 --> P1["Faz 1 (1.85M)<br/>7c2c8b1"]
    P1 --> P2["Faz 2 (1.51M)<br/>85feb15"]
    P2 --> P2B["Faz 2B (Aşamalı S2)<br/>yerel"]
    P2B --> P3["Faz 3 (1.51M, En Güçlü)<br/>yerel"]
```

1. **Çekirdek Kurulum & GPU Altyapısı (`d4699f7`, `83575b8`, `e067b80`):**
   * Hafif hibrit PHD-Net omurga iskeleti (`QPC` + `LFG/HER` + uzamsal füzyon + konumlandırma başlığı) ve platform bağımsız Podman GPU konteyner iş akışı kuruldu.

2. **Sızıntısız Veri & Protokol Omurgası (`cc7e8c5`, `decbbd8`):**
   * SCRFD yüz çıkarma hattı ve **kimlik-ayrık FF++ `720 / 140 / 140` split** yapısı oturtularak tüm eğitim/değerlendirme döngüsü kuruldu (`0` kimlik/çift sızıntısı).

3. **v1 Baz Çizgi & İlk Ablasyonlar (`0c7ed19`, `3.00M`):**
   * `EdgeNeXt-XS` omurgası ve ilk Self-Blended Images (SBI) sentetik sahte üretimi eklendi; 3 protokollü (FF++ Within-Dataset, FaceShifter/DFD Cross-Manipulation, Celeb-DF Cross-Dataset) değerlendirme ve 6 modlu ablasyon tamamlandı.
   * **Teşhis:** Model Ep 5'te erken dondu; `stages_3` bloğunun forward geçişinde ölü `1.15M` parametre taşıdığı ve frekans/lokalizasyon başarımının henüz ham olduğu görüldü.

4. **Faz 1 — Mimari Temizlik ve Eğitim Kararlılığı (`7c2c8b1`, `1.85M`):**
   * Ölü `stages_3` budandı (**`-38.2%` parametre**), deterministik `%50 Real / %25 SBI / %25 FF++ Fake` örnekleme, pozitif-maske `DiceLoss`, `ModelEMA`, `no_decay` ve `min_epochs=12` eklendi.
   * **Kazanım:** FF++ içi Video-AUC **`0.9833 → 0.9916`** ile zirve yaptı; Celeb-DF\* `0.8488 → 0.8719`, Test PixDice `0.7553 → 0.7978`'e çıktı.

5. **Faz 2 — Konumlandırma, Anatomik SBI ve XAI Altyapısı (`85feb15`, `1.51M`):**
   * Hafif DW-ayrılabilir FPN `LocalizationHead` (`112×112` QPC kenar rehberli), sıfır-başlatmalı kalıntı DFSC, 2-katmanlı MLP `L_CCM` ve **14-nokta anatomik-spektral SBI** eklendi; ilk kez **XAI tanılama paketi** (`xai_inspect.py`) kuruldu.
   * **Kazanım:** Celeb-DF\* `0.8719 → 0.8898`, Test PixDice `0.7978 → 0.8285`, FaceShifter `0.7758 → 0.7859`; ayrıca Protokol 2 için `c23/c40` ve DFD sıfır-atış piksel maske (`0.4429`) ölçümü açıldı.

6. **Faz 2B — İki Aşamalı Eğitim (Stage 2) ve Nedensel Sınır Odaklama (`yerel`, `1.51M`):**
   * Sınıflandırıcıyı bozmadan maske keskinliğini artırmak için **dondurulmuş omurgalı Stage 2** (`LocalizationHead` ince ayarı) + `GAP-Jacobian RRR` / zayıf sınır bastırma (`P7`) eklendi.
   * **Kazanım & Teşhis:** FF++ Test PixDice `0.8483` ve DFD sıfır-atış PixDice `0.4932`'ye çıktı; ancak görünmeyen veri seti AUC'leri platoda kaldı. Bağımsız iç denetimle bunun arkasındaki 3 temel kök neden (`InstanceNorm2d`'nin spektral enerjiyi silmesi, örnekleyicinin FF++ sahtelerinin %50'sini atlaması ve tek-modlu tam-yüz SBI'nın oval kısayolu üretmesi) tespit edildi.

7. **Faz 3 — Yapısal Kilitlerin Açılması ve En Güçlü Model (`yerel`, `1.51M`):**
   * **Frekans & Faz Kurtarma:** `LFG` ve `QPC` içindeki mutlak genlik silici `InstanceNorm2d` kaldırıldı; `HER` oranındaki `0 / 1e-6` tekilliği log-fark (`log1p(mid) - log1p(low)`) ile çözüldü (`QPC` `224×224` korundu).
   * **Kısayol Kıran Veri Hattı:** `32 Real / 12 SBI / 20 FF++ Fake` ve epoch'lar arası kalıcı pointer ile FF++ sahtelerinin **%100'ü** tarandı; SBI 3 moda (tam yüz / anatomik alt-bölge / yerel DFD-benzeri yama) bölünerek tam-yüz ovali ezberi bozuldu.
   * **Aşamalı Eğitim & Adil Cetvel:** Stage 2 EMA ULP kayması sıfırlandı, `P7` (`0.02`) yumuşatıldı ve değerlendirmede test-etiketi eşik sızıntısı kaldırıldı.
   * **Kazanım:** **FaceShifter (`0.7901`)**, **DFD (`0.7330` / `c23=0.8076`)**, **DFD Sıfır-Atış Dice (`0.5504`)**, **FF++ Test Dice (`0.8783`)** ve **Celeb-DF\* (`0.8934`)** alanlarının **tamamında en yüksek skorlara** ulaşıldı; yüksek-frekans DCT nedensel duyarlılığı **5× – 24×** arttı.

---

## 3. Fazlar Arası Karşılaştırma Tablosu

| Faz / Koşu | Param | En İyi Ep | P1 FF++ V-AUC (`c23 / c40`) | P1 Kare-AUC | P1 PixDice / IoU | P2 FaceShifter V-AUC (`c23`) | P2 DFD V-AUC (`c23`) | P2 DFD Dice | P3 Celeb-DF\* V-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v1 Baz Çizgi** (`0c7ed19`) | `3.00M` | Ep 5 | `0.9833` (`0.9899 / 0.9756`) | `0.9251` | `0.7553 / 0.6944` | `0.7797` (`—`) | `0.7161` (`—`) | `—` | `0.8488` |
| **Faz 1** (`7c2c8b1`) | `1.85M` | Ep 8 | **`0.9916`** (**`0.9951 / 0.9863`**) | `0.9322` | `0.7978 / 0.7303` | `0.7758` (`—`) | `0.7232` (`—`) | `—` | `0.8719` |
| **Faz 2** (`85feb15`) | `1.51M` | Ep 9 | `0.9812` (`0.9861 / 0.9738`) | **`0.9350`** | `0.8285 / 0.7497` | `0.7859` (`0.7915`) | `0.7113` (`0.7791`) | `0.4429` | `0.8898` |
| **Faz 2B** *(yerel)* | `1.51M` | Ep 9 + S2 Ep 4 | `0.9856` (`0.9881 / 0.9824`) | `0.9343` | `0.8483 / 0.7745` | `0.7735` (`0.7651`) | `0.7054` (`0.7792`) | `0.4932` | `0.8804` |
| **Faz 3** *(yerel, En Güçlü)* | **`1.51M`** | Ep 10 + S2 Ep 6 | `0.9783` (`0.9857 / 0.9690`) | `0.9333` | **`0.8783 / 0.8083`** | **`0.7901`** (**`0.8022`**) | **`0.7330`** (**`0.8076`**) | **`0.5504`** | **`0.8934`** |

---

## 4. Kısa Metodolojik Dipnotlar
* **\*Celeb-DF v2 Protokol Notu:** Yerel veri seti dizininde resmi `List_of_testing_videos.txt` ve `YouTube-real` videoları bulunmadığı için Protokol 3 sızıntısız biçimde `Celeb-real` + `Celeb-synthesis` üzerinden seçilen `518` videoluk (`178 + 340`) alt-kümede ölçülmüştür; Faz 3 raporunda bu durum açıkça `non_official_celebreal_subset_missing_youtube_real` olarak etiketlenir.
* **Eşik Kalibrasyonu & Adil Ölçüm:** Faz 3'ten itibaren F1 ve doğruluk metrikleri test etiketlerinden eşik seçen `opt_f1` yerine yalnızca **`FF++ val`** üzerinde belirlenen sabit eşiklerle (`τ_frame=0.6029`, `τ_video=0.5440`) ve `0.50` ile raporlanır; gerçek yüzlerde maske yanlış-pozitifi (`%4.99`) ayrıca ölçülür.
* **Kör Merkez Maskesi Kıyası:** Eğitim maskelerinin ortalamasından oluşan görüntü-bağımsız sabit maske FF++ testinde `0.8691` Dice alırken, Faz 3 bu kör alt-sınırı aşan tek model olmuştur (**`0.8783`**) ve görmediği DFD'de lokalizasyonu `0.4429 → 0.5504`'e taşımıştır.
