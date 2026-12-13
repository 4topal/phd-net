# Aşama 1: Tekilleştirme, Ön Eleme ve Kalite Denetim Raporu

> **Not:** Kaynak klasörler (`docs/makale_pdf/ilk_literatur_taramasi` ve `docs/makale_pdf/ikinci_literatur_taramasi`) salt okunur tutulmuştur; hiçbir PDF dosyası taşınmamış, yeniden adlandırılmamış veya silinmemiştir.

## 1. Yönetici Özeti ve Sayısal Dağılım

| Metrik | Değer | Açıklama |
|---|---:|---|
| Toplam taranan PDF | 171 | `ilk_literatur_taramasi`: 58, `ikinci_literatur_taramasi`: 113 (diskte dokunulmadı) |
| Onaylanan tekrar grubu | 14 | `DUP_01`–`DUP_10`, `DUP_12`–`DUP_15` (`DUP_11` yanlış pozitif olarak ayrıldı) |
| Elenen tekrar kopya (`duplicate_losers`) | 15 | 13 gruptan 1'er, `DUP_13` grubundan 2 kopya |
| **Tekil makale sayısı (`unique_papers`)** | **156** | `156 + 15 = 171` değişmezi doğrulandı |
| Kaynak kapsamı: `her_ikisi` | 10 | Her iki klasörde birden bulunan tekil makale (kazanan `ikinci`'den) |
| Kaynak kapsamı: `ilk` | 48 | Yalnızca ilk literatür taramasında bulunan tekil makale |
| Kaynak kapsamı: `ikinci` | 98 | Yalnızca ikinci literatür taramasında bulunan tekil makale |
| Nihai karar: `KEEP` | 97 | Onaylı nihai havuz (`nihai_literatur_taramasi/`) |
| Nihai karar: `REVIEW` | 0 | Tüm sınırda kararlar netleştirildi |
| Nihai karar: `DROP` | 59 | 1 kapsam dışı (`P154`) + 3 onay kapısı + 22 genel/VLForgery + 26 FREQ/GEN + 7 SURVEY elemesi |
| `proposed_filename` çakışması | 0 | Tekil 156 makale arasında ASCII-güvenli ve çakışmasız |

### Eksenlere Göre Tekil Makale Dağılımı (156 Tekil Makale — Güncel: 97 KEEP / 59 DROP)

| Eksen | Toplam Tekil | KEEP | REVIEW | DROP |
|---|---:|---:|---:|---:|
| `LIGHT` | 13 | 13 | 0 | 0 |
| `FREQ` | 46 | 28 | 0 | 18 |
| `GEN` | 49 | 33 | 0 | 16 |
| `LOC` | 16 | 4 | 0 | 12 |
| `XAI` | 13 | 12 | 0 | 1 |
| `SURVEY` | 18 | 7 | 0 | 11 |
| `OUT_OF_SCOPE` | 1 | 0 | 0 | 1 |

