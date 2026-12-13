# PHD-Net Açıklanabilir Yapay Zeka (XAI) Mimarisi ve Güncel Bulgular Raporu

**Hazırlanan Model Kontrol Noktası:** [`weights/phdnet.pt`](file:///d:/phd-net/weights/phdnet.pt) (`Faz 3`, `1,505,559` parametre)  
**Ana XAI Çıktıları:** [`xai_diagnostic_report.json`](file:///d:/phd-net/outputs/phase3/xai/xai_diagnostic_report.json) ve [Görsel Paneller](file:///d:/phd-net/outputs/phase3/xai/panels/panel_ffpp_df_f2f.png)

---

## 1. Yönetici Özeti (Danışman Sunumu İçin Ana Mesaj)

PHD-Net'te açıklanabilirlik, yalnızca sonradan üretilen bir "renkli ısı haritası" değil; **eğitim sırasındaki nedensel düzenlileştirmeden (`L_RRR`) test sırasındaki dal ayrıştırma (`PHDA`), spektral müdahale ve sadakat (*faithfulness*) doğrulamasına kadar** model mimarisinin içine gömülü bir adli tanı sistemidir:

1. **Karar Odağı (`LayerCAM` + `L_RRR`):** Modelin sahte/gerçek kararını yüzün *hangi bölgesine* bakarak verdiği ölçülür; arka plan/çerçeve kestirmeleri eğitim sırasında `GAP-Jacobian RRR` (`L_RRR`) ile bastırılır.
2. **Çift-Dal Nedensel Ayrıştırma (`PHDA` + DCT Bant Nedenselliği):** Karar enerjisinin ne kadarının **Uzamsal (`EdgeNeXt-XS + QPC`)** ve ne kadarının **Harmonik Frekans (`LFG + HER`)** dalından geldiği Jakobiyen enerji oranıyla hesaplanır; ayrıca düşük/orta/yüksek `8×8` DCT bantları tek tek kapatılarak olasılık düşüşü (`ΔP`) ölçülür.
3. **Adli Lokalizasyon vs. Karar Açıklaması Ayrımı (`Pred Mask` vs. `LayerCAM`):** Piksel maskesi "manipülasyon nerede?" sorusunu yanıtlarken `LayerCAM + PHDA` "sınıflandırıcı *niçin* bu kararı verdi?" sorusunu yanıtlar; iki harita arası tutarlılık `mask_cam_pearson` ile izlenir ve gerçek yüzlerdeki yanlış-pozitif maske taşması (`real_mask_fp_pixel_rate`) ölçülür.
4. **Sadakat (*Faithfulness*) Doğrulaması:** Adebayo parametre rastgeleleştirme testi (`Pearson = -0.6264`) ve nötr-tabanlı Silme/Ekleme (`Deletion/Insertion AUC`) testleriyle açıklamaların rastgele veya görsel kenar artefaktı olmadığı matematiksel olarak doğrulanır.

---

## 2. PHD-Net 6 Sütunlu Adli XAI Hattı

```mermaid
flowchart LR
    RGB["1. RGB (224x224)<br/>GT ve P(fake)"] --> NET["PHD-Net Ileri/Geri Gecis<br/>(fused_14 + dfsc_14 Hook)"]
    NET --> MASK["3. Pred Mask Overlay<br/>FPN + 112x112 QPC Guide<br/>(Manipulasyon Nerede?)"]
    NET --> CAM["4. LayerCAM (fused_14)<br/>ReLU(ReLU(grad) * act)<br/>(Karar Odagi Nerede?)"]
    NET --> PHDA["5. PHDA (Spatial vs Freq)<br/>dfsc_14 Jakobiyen Payi<br/>(Kirmizi=Uzamsal, Mavi=Frekans)"]
    NET --> QPC["6. QPC (delta_phi_chrom) + HER<br/>Kromatik Faz Dispersiyonu<br/>ve Log-Fark Spektral Indeks"]
    GT["2. GT Forensic Mask<br/>(Varsa Referans)"] --> EVAL["Nicel XAI & Sadakat Testleri<br/>Pointing Game | DCT Nedensellik<br/>Deletion/Insertion AUC | Adebayo"]
    CAM --> EVAL
    MASK --> EVAL
```

---

## 3. PHD-Net'e Eklenen Güncel XAI Bileşenleri ve Yapılan İyileştirmeler

### A. Çıkarım Sonrası Adli Tanılama Paketi ([`src/xai_inspect.py`](file:///d:/phd-net/src/xai_inspect.py))
* **Kalıntı Füzyon Uyumlu `LayerCAM` & `PHDA` (`compute_layercam_and_phda`, L304–415):**
  * `model.global_pool` girişindeki birleşik `fused_14` tensöründen `LayerCAM` ısı haritası (`224×224`) üretilir.
  * `model.dfsc_14` giriş (`f_spatial`) ve frekans hizalama çıkış (`freq_proj`) kancaları üzerinden $|g_s \cdot a_s|$ vs. $|g_f \cdot a_f|$ Jakobiyen enerji payları (`spatial_share` / `freq_share`) ve iki ayrı renk kanallı **PHDA** haritası (kırmızı = uzamsal odak, mavi = harmonik frekans odağı) oluşturulur.
* **Spektral Nedensellik Testi (`compute_dct_band_causality`, L423–448):**
  * `8×8` blok DCT katsayılarında **Low**, **Mid** ve **High** frekans bantları tek tek sıfırlanarak model çıkış olasılığındaki nedensel değişim (`Δ_band = P_orig - P_masked` ve `|Δ_band|`) ölçülür.
* **Nötr Tabanlı Silme / Ekleme Testi (`compute_deletion_insertion_auc`, L452–492):**
  * Eski `GaussianBlur(σ=11)` tabanı, model bulanık yüzleri sahte sentez kalıntısı sandığı için ters (`del_auc > ins_auc`) eğri üretiyordu. Bu hata **görüntü-başı ortalama piksel (`mean_rgb`) nötr tabanına** geçirilerek düzeltildi ve fiziksel olarak tutarlı `ins_auc >> del_auc` elde edildi.
* **Adebayo Rastgeleleştirme Kontrolü (`compute_adebayo_sanity_check`, L495–529):**
  * `classifier`, `shared_neck` ve `dfsc_14` ağırlıkları yeniden ilklendirildiğinde `LayerCAM` haritasının özgün harita ile korelasyonu ölçülür (yüksek negatif/sıfır korelasyon açıklamanın gerçekten öğrenilmiş karar ağırlıklarına dayandığını kanıtlar).
* **6 Sütunlu Yayın Kalitesinde Paneller (`_render_panel`, L536–690):**
  * Her grup için en açıklayıcı/kritik örnekler (görülen `c23`/`c40`, görülmemiş `FaceShifter` yüksek/düşük olasılıklı, `DFD Fake`, yanlış-pozitif `Actors Real`, `Celeb-DF`) otomatik seçilip `--title_prefix` başlıklı `180 DPI` paneller olarak kaydedilir.

### B. Eğitim İçi XAI / Nedensel Odaklanma ve Spektral Uyanış ([`src/phasefreq_net.py`](file:///d:/phd-net/src/phasefreq_net.py), [`src/learnable_freq_gate.py`](file:///d:/phd-net/src/learnable_freq_gate.py), [`src/dataset.py`](file:///d:/phd-net/src/dataset.py), [`src/evaluate.py`](file:///d:/phd-net/src/evaluate.py))
* **Frekans Kolundaki `InstanceNorm2d` Engelinin Kaldırılması & Log-Fark `HER`:**
  * Önceki sürümde `LearnableFreqGate` içindeki uzamsal `InstanceNorm2d` görüntü genelindeki yüksek-frekans sönümlenme farkını sildiği için DCT yüksek-frekans müdahalelerine tepki `< 0.01` düzeyindeydi; `HER` (`mid / (low + 1e-6)`) ise `low ≈ 0` yamalarında `10^6` kat tekillik üretiyordu.
  * `InstanceNorm2d` kaldırılıp `HER` sınırlı log-fark (`log1p(mid) - log1p(low)`) formülüne geçirildiğinde model ilk kez yüksek-frekans DCT sinyallerini nedensel olarak kullanmaya başladı (**5× – 24× artış**).
* **`GAP-Jacobian RRR` (`L_RRR`, $\lambda=0.02$) & Zayıf Sınır Bastırma (`L_weak_mask`, $\lambda=0.02$):**
  * Maskeli sahtelerde sınıflandırma aktivasyonunun (`a_14`) genişletilmiş yüz maskesi dışına (`1 - M_14_dil`) taşan pozitif enerjisi cezalandırılır.
  * İki aşamalı eğitimde (**Stage 2**), dondurulmuş sınıflandırıcıya ait `PHDNet.classify_from_pooled` önseli üzerinden tek yönlü `l_contain` aktif edilerek maske keskinliği sıfır AUC kaymasıyla artırılır.
* **3 Modlu Çok-Bölgeli SBI (`_generate_sbi`):**
  * Sabit tam-yüz ovali yerine `%40` tam yüz + `%30` anatomik alt-bölge + `%30` yerel DFD-benzeri yama kullanılarak `LocalizationHead`'in kör merkez ovali kısayolu kırması sağlandı.
* **Gerçek Yüzlerde Maske Yanlış-Pozitifi Ölçümü (`evaluate.py`):**
  * Yalnızca sahte yüzlerde `Dice/IoU` değil, `label=0` gerçek yüzlerde maske olasılık ortalaması (`real_mask_mean_prob`) ve eşik üstü yanlış-pozitif piksel oranı (`real_mask_fp_pixel_rate`) da ölçülür hale getirildi.

---

## 4. Nicel XAI Sonuçları (`Phase 2B` → `Phase 3` Karşılaştırması)

Veriler: [`outputs/phase3/xai/xai_diagnostic_report.json`](file:///d:/phd-net/outputs/phase3/xai/xai_diagnostic_report.json) (`32` örnek/grup, `seed=42`) ve [`evaluation_report_staged_full.json`](file:///d:/phd-net/outputs/phase3/logs/evaluation_report_staged_full.json).

### Tablo 1 — Grup Bazlı XAI Odağı, Frekans Payı ve DCT Nedensellik Sonuçları (Faz 3)

| Test Grubu (`n=32`) | Ort. `P(fake)` | `Spatial / Freq` Payı | Merkez Yüz / Sınır Enerjisi | GT İçi Enerji (`inside_gt`) | Pointing Game (`Exact / 3px`) | Mask–CAM Korelasyon | `\|Δ_high\|` (Faz 2B → **Faz 3**) | `Del AUC` ↓ / `Ins AUC` ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ffpp_df_f2f_c23`** *(Görülen)* | `0.9110` | `%81.4 / %18.6` | `0.7708 /` **`0.2292`** | **`0.6285`** | **`1.000 / 1.000`** | **`0.7633`** | `0.0063 →` **`0.0634`** (**10.1×**) | `0.3643 /` **`0.8802`** |
| **`ffpp_df_f2f_c40`** *(Ağır Sık.)* | `0.9044` | `%80.8 / %19.2` | `0.8096 /` **`0.1904`** | **`0.6866`** | `0.9677 /` **`1.000`** | **`0.7153`** | `0.0074 →` **`0.1071`** (**14.5×**) | `0.3974 /` **`0.8690`** |
| **`p2_faceshifter`** *(Sıfır-Atış)* | `0.4346` | `%78.9 / %21.1` | `0.5353 / 0.4647` | `—` | `—` | `0.4867` | `0.0066 →` **`0.1586`** (**24.0×**) | `0.2804 /` **`0.5854`** |
| **`p2_dfd_fake`** *(Sıfır-Atış)* | `0.7243` | `%81.0 / %19.0` | `0.6848 /` **`0.3152`** | **`0.4283`** | `0.6774 /` **`0.8065`** | **`0.5915`** | `0.0220 →` **`0.1125`** (**5.1×**) | `0.3167 /` **`0.7478`** |
| **`p3_celebdf_fake`** *(Sıfır-Atış)* | `0.7870` | `%82.1 / %17.9` | `0.6391 / 0.3609` | `—` | `—` | **`0.5983`** | `0.0215 →` **`0.1706`** (**7.9×**) | `0.4062 /` **`0.8621`** |
| **`ffpp_youtube_real`** *(Gerçek)* | `0.1746` | `%77.9 / %22.1` | `0.4723 / 0.5277` | `—` | `—` | `0.3059` | `0.0102 → 0.0830` | `—` |
| **`p2_actors_real`** *(Gerçek)* | `0.3810` | `%78.8 / %21.2` | `0.5559 / 0.4441` | `—` | `—` | `0.4502` | `0.0200 → 0.1138` | `—` |
| **`p3_celebdf_real`** *(Gerçek)* | `0.3347` | `%80.9 / %19.1` | `0.4890 / 0.5110` | `—` | `—` | `0.3692` | `0.0082 → 0.1241` | `—` |

### Tablo 2 — Sadakat (*Sanity Check*) ve Lokalizasyon Kısayol Kırma Kanıtı

| Ölçüt | Faz 2B Değerleri | Faz 3 Değerleri | Yorum |
| :--- | :---: | :---: | :--- |
| **Adebayo Sanity (`Pearson / Spearman`, `n=16`)** | `-0.6098 / -0.3142` | **`-0.6264 / -0.4686`** | Ağırlıklar rastgeleleştirildiğinde harita tamamen bozuluyor; XAI çıktısı modele sadık. |
| **`DFD` CAM Sınır Enerjisi (`border_energy_frac`)** | `0.4540` | **`0.3152`** (`-13.9 pp`) | Görülmemiş DFD yüzlerinde arka plan odağı ciddi oranda yüz içine çekildi. |
| **`DFD` GT Maske İçi Enerji (`inside_gt_mask_frac`)** | `0.2809` | **`0.4283`** (`+14.7 pp`) | CAM zirvesi gerçek manipülasyon kutusu içine toplandı (`Mask–CAM r = 0.5915`). |
| **FF++ Test Piksel `Dice / IoU` vs. Kör Merkez Maskesi** | `0.8483 / 0.7745` | **`0.8783 / 0.8083`** | Görüntüye bakmayan sabit merkez ovali (`0.8691`) geçildi; gerçek yüz maske FP **`%4.99`**. |
| **DFD Sıfır-Atış Piksel `Dice / IoU`** | `0.4932 / 0.3786` | **`0.5504 / 0.4312`** | Görülmemiş yama manipülasyonunda `+5.72 pp` yerelleştirme kazanımı (`RealMaskFP = %13.38`). |

---

## 5. Sunumda Gösterilecek Görsel Paneller

1. **FF++ Görülen Manipülasyonlar (`c23` vs `c40`):** [`panel_ffpp_df_f2f.png`](file:///d:/phd-net/outputs/phase3/xai/panels/panel_ffpp_df_f2f.png)  
   *`c40` ağır sıkıştırma altında bile (`border=0.07–0.22`) `LayerCAM` odağının iç yüzde kaldığını ve tahmin maskesinin `GT` sınırlarıyla örtüştüğünü gösterir.*
2. **Görülmemiş Manipülasyonlar (`FaceShifter`, `DFD`, `Actors Real`):** [`panel_p2_faceshifter_dfd.png`](file:///d:/phd-net/outputs/phase3/xai/panels/panel_p2_faceshifter_dfd.png)  
   *`DFD Fake` örneğinde `LayerCAM`'in merkezdeki manipüle yama üzerine oturduğunu ve kaçırılan `FaceShifter` örneğinde (`P=0.022`) tahmin maskesinin temiz biçimde `0.00` kaldığını; ancak yüksek-FP `Actors Real (P=0.970)` örneğinde hâlâ yüz maskesi tetiklenebildiğini şeffafça gösterir.*
3. **Cross-Dataset (`Celeb-DF v2*`):** [`panel_p3_celebdf.png`](file:///d:/phd-net/outputs/phase3/xai/panels/panel_p3_celebdf.png)  
   *Farklı veri kümesinde (`Celeb-DF Fake High`) sınıflandırma odağı ve maskenin yüz bölgesinde tutarlılığını gösterir.*

---

## 6. Hocanın Sorabileceği 2 Açık Nokta ve Bilimsel Yanıtı

1. **"Model kararının yaklaşık `%80`'i uzamsal koldan, `%20`'si frekans kolundan geliyor; frekans kolu yeterince etkili mi?"**  
   * *Yanıt:* Faz 2B'de yüksek-frekans DCT bandını kapatmak olasılığı `< 0.01` değiştirirken, Faz 3'te `InstanceNorm2d` kaldırıldıktan sonra **`|Δ_high|` tepkisi `0.063–0.171` aralığına (`5×–24×` artış)** çıkmıştır. Yani `%18–22`'lik Jakobiyen enerji payı pasif değil, özellikle `c40` ve `FaceShifter`/`Celeb-DF`'de yüksek frekans artifaktlarına **doğrudan nedensel katkı** vermektedir.
2. **"Yanlış-pozitif çıkan gerçek yüzlerde (`Actors Real`, `RealMaskFP = %13.38`) neden hâlâ yüz maskesi boyanabiliyor?"**  
   * *Yanıt:* Çünkü `LocalizationHead` paylaşılan omurga öznitelikleri (`dfsc_28`, `dfsc_14`, `s_56_gated`) üzerinden beslenmekte ve sınıflandırıcının sahte sandığı (`P=0.97`) gerçek örneklerde yüz sınırını şüpheli olarak işaretlemektedir. FF++ içinde bu oran `%4.99` ile oldukça düşük tutulmuştur; alan-dışı (`Actors/DFD`) için eğitimde gerçek yüzlere pozitif-maskesiz/arka plan kontrastı ve daha güçlü alan-uyumsuz kalibrasyon gelecek adım olarak planlanabilir.
