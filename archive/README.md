# Arşiv

Bu klasör **güncel kod değildir**. Güncel paket: `src/phdnet/`.

| Klasör | Nedir? |
|---|---|
| `src/` | İlk sürüm. `src_v3` model tanımını buradan alır |
| `src_v3/` | İkinci sürüm. `outputs_v3/ablations/` altındaki 20 model `train_v3.py` ile eğitildi |

Neden duruyor?
- `tests/equivalence/` yeni kodun çıktısını bu dosyalarla karşılaştırır. Dosyalar `3be0e12` commit'iyle aynı kalmalıdır; `test_reference_untouched.py` bunu denetler. **Düzenlemeyin.**
- Eğitim döngüsü henüz `src/phdnet/` paketine taşınmadı.

Bu kod buradan doğrudan çalıştırılamaz, çünkü proje kökünü bir üst klasör sanır. Eski eğitimi aynen tekrarlamak için `3be0e12` commit'ine dönün.
