# TEKNOFEST Proje Raporu
## Proje Adı
Survival Civilization Simulation (Çok Ajanlı Evrimsel Medeniyet Simülasyonu)

## Proje Türü
Yapay Zeka / Çok Ajanlı Sistemler / Evrimsel Algoritmalar

## Rapor Amacı
Bu doküman, TEKNOFEST başvuru ve teknik değerlendirme süreçlerinde kullanılmak üzere projenin:
- motivasyonunu,
- mimarisini,
- yöntemini,
- sürüm/senaryo bazlı gelişim adımlarını,
- tüm kritik deney sonuçlarını,
- ölçülen kazanım ve darboğazlarını,
- gelecek yol haritasını
tek bir yerde, devredilebilir ve denetlenebilir şekilde sunar.

---

## 1. Problem Tanımı
Klasik tek ajanlı öğrenme kurgularının aksine bu projede hedef, 200 ajandan oluşan bir popülasyonda:
- hayatta kalma,
- sosyal koordinasyon,
- kaynak üretim/tüketim dengesi,
- ortak yapı inşası,
- rol ayrışması,
davranışlarının merkezi bir denetleyici olmadan ortaya çıkarılmasıdır.

Kritik teknik problem:
- Popülasyon, orta vadede (özellikle 20-40 gün bandında) kaynak kapanışı nedeniyle toplu çöküş (extinction) üretmeye eğilimlidir.
- Yalnızca lokal refleks güçlendirmeleri kalıcı çözüm üretmeyebilir; objective (fitness) ile gerçek hedef (200 gün sürdürülebilirlik) aynı hizaya getirilmeli ve kaynak döngüsü sürdürülebilir olmalıdır.

---

## 2. Çözüm Yaklaşımı
### 2.1 Öğrenme Paradigması
Bu sistem reinforcement learning değildir. Temel motor:
- genetik algoritma (evolutionary strategy),
- popülasyon değerlendirme,
- elit seçilim,
- crossover + mutasyon,
- champion doğrulama.

### 2.2 Çok Ajan + Rol Tabanlı Tasarım
Toplam 200 ajan, 4 role ayrılır:
- SCOUT
- GATHER
- BUILDER
- CARE

Her rolün ayrı lineer beyni vardır (GroupBrain). Genome, 4 ayrı LinearBrain ağırlık matrisinden oluşur.

### 2.3 Karar Mekanizması
Her aksiyon için skor: lineer kombinasyon.
- `score(action) = Σ(weight_i * feature_i)`
- argmax aksiyon seçimi
- üstüne additive bias tabanlı refleks/öncelik katmanları

Not: Önceki çarpan (multiplicative) modülasyon, negatif logit uzayında ters etki ürettiği için additive yapıya geçirilmiştir.

---

## 3. Sistem Mimarisi (Güncel)
Ana bileşenler:
- `EvoWorld`
- `WorldState`
- `AgentState[200]`
- `GroupBrain`
- `evaluate_population()`
- `evolve()`
- `run_champion()`

Temel dosya:
- `evo_simCv5.py`

Destek dokümanları:
- `agent.md` (kanonik devir + güncel plan)
- `progress.md` (iteratif ilerleme günlükleri)

---

## 4. Çevresel Model ve Aksiyonlar
### 4.1 Dünya
- Ortak stok: `wood, stone, food, water`
- Bölgesel stok: 4 region (dominant kaynak dağılımı)
- Yapılar: `communal_fire`, `communal_shelter`, `communal_storage`
- Mesaj panosu: `need_*`, `found_*`, `call_*` sinyalleri

### 4.2 Aksiyon Uzayı
- Yaşam: `water, food, rest, warmth, shade, heal`
- Ekonomi: `explore, gather, craft, build`
- Sosyal: `socialize, message`

### 4.3 Yeni Sürdürülebilirlik Mekanikleri (Güncel)
1. Yağmur:
- Sezon olasılığına bağlı tetiklenir.
- Region su stokları + ortak su stoğu yenilenir.

2. Hayvanlar ve avlanma:
- Region’larda `animals` stoku bulunur.
- Günlük regen + cap vardır.
- `gather->food` akışı içinde, region food yoksa animals kullanılır.
- Maliyet/yield, food gather ile eşdeğer tutulmuştur (fitness dengesi bozulmadan entegrasyon).

---

## 5. Fitness Tasarımı
### 5.1 Eski Sorun
Önceki yapıda risk cezaları kümülatif toplandığı için uzun yaşam bazen daha kötü fitness üretiyordu.

### 5.2 Güncel Objective
200 gün sürdürülebilirliği hedefler:
- `alive_at_target`
- `alive_auc_ratio`
- normalize risk (`avg_risk_over_run`, `avg_risk_spike_over_run`)
- günlük ani düşüş cezası (`daily_dieoff_sum`)
- extinction cezası
- gated teknoloji/rol katkıları

### 5.3 Seçilim Stabilitesi
- Tek seed yerine `k=3` multi-seed ortalama fitness ile birey sıralama

---

## 6. Sürüm Evrimi (Eski evo_sim dosyaları dahil)
Bu bölüm, dosya ailesinin teknik evrimini özetler.

### 6.1 Erken Faz (evo_sim.py, evo_sim2.py)
- Tekil/erken çok ajanlı denemeler
- Temel fizyoloji + envanter + kaynak tüketimi
- B seçeneğiyle (shared world) ilk topluluk kurguları

### 6.2 Stabilizasyon Fazı (evo_sim3.py, evo_sim4.py, evo_sim5.py)
- 150/200 ajan ölçeğinde shared world
- sosyal ihtiyaç dinamikleri
- communal yapı inşası
- iletişim/koordinasyon denemeleri
- fitness’te çöküş/erken extinction cezaları

### 6.3 İletişim ve C Opsiyonu Denemeleri (evo_sim6.py, evo_sim7.py, evo_sim8.py, evo_simC.py)
- message/talk/symbolic communication
- role broadcast
- mesaj histogram/features
- grup bazlı stok/koordinasyon deneyleri

### 6.4 Deneysel Basit Model (evo_sim9.py)
- zone tabanlı minimal model (water/wood/stone)
- daha yalın üretim-sürdürülebilirlik testi

### 6.5 Bilimsel Fitness Revizyonu ve Çoklu Gelişim (evo_sim10.py, evo_sim11.py, evo_sim12.py, evo_sim13.py)
- extinction ve collapse baskılarının yeniden ayarı
- role-split, anti-spam ve sosyal/koordinasyon iyileştirmeleri
- Option C çizgisine yakınsama

### 6.6 Güncel Ana Hat (evo_simCv2.py -> evo_simCv5.py)
- Cv2: survival-first fitness + override yaklaşımı
- Cv3: survival gating + exploration quota + mesaj logu
- Cv4: robust overrides + node economy + daha güçlü dayanıklılık
- Cv5: bölgesel stoklar, additive bias, objective refactor (200 gün), rain + animals/hunting, multi-seed eval, consume-priority, resource-hold

---

## 7. Kronolojik Deney Günlüğü (Kritik Değişiklikler ve Etkileri)
Aşağıdaki satırlar, kayıtlı deneylerden alınmıştır. (Kaynak: `progress.md`)

| Aşama | Teknik değişiklik | Gözlenen metrik etkisi |
|---|---|---|
| 2026-02-27 log özeti | Erken rejim | `days_ran=33`, extinction gün 33, build yüksek ama tamamlanma yok |
| #22 | Koşullu öncelik + gather/consumption dengelemesi | Son champion `days_ran=15`, `final_alive=0`, fire var, shelter yok |
| #23 | Additive modülasyon + global-best saklama | Karar etkisi düzeldi, global-best persistence doğrulandı |
| #24 | Kısa doğrulama | `days_ran=31` (15’ten +16), extinction devam |
| #25 | Tam tur (aynı rejim) | Global-best eğitim `days_ran=16`; champion run `days_ran=17` (gerileme) |
| #26 | Water urgency + build readiness | `days_ran=18`, ölüm nedeni açlığa kaydı |
| #27 | Food simetrisi + thermal sıkılaştırma | `days_ran=44` (40+ eşiği kırıldı), extinction devam |
| #28 | İnce ayar | `days_ran=39` (regresyon), hunger baskın |
| #29 | Food tüketim önceliği güçlendirme | `days_ran=43` (seed7), seed varyansı yüksek |
| #31 | 5-seed stabilite testi | `days=[43,36,34,36,40]`, medyan 36 |
| #32 | Kritik analiz | Uzun yaşamın fitness’te cezalanabildiği objective uyumsuzluğu tespit edildi |
| #33 | Risk normalizasyon + k=3 + min-35 guard | 5 seed’de `days=36` sabitlendi (guard etkisi) |
| #35 | Objective refactor (200 gün) | Guard kaldırıldı; ilk kısa testte `days_ran=30` |
| #37 | Tam tur (200-gün objective) | Build (fire+shelter+storage) düzenli; ama extinction ~32-34 gün |
| #38 | Day>=20 consume-priority + bağış yumuşatma | Fitness iyileşti, extinction bandı sürüyor |
| #39 | Tam tur sonrası | Champion `days_ran=33`, `alive_at_target=0` |
| #40 | Rain + animals/hunting (fitness değiştirmeden) | İlk büyük kırılım: `days_ran=220`, `final_alive=4`, extinction yok |
| #41 | Heal-spam baskılama + build window | `heal_spam` ciddi düştü, ama `final_alive=1`, build geriledi |
| #42 | Resource-hold (dengeyi bozmadan) | Sonuçlar stabil, belirgin kazanım yok |
| #43 | Tam tur (güncel konfig) | Eğitim global-best: `final_alive=46/200` (140 günde), champion: `days=220`, `final_alive=5`, full-build |
| #44 | 5-seed stabilite + heal/build ek tuning | `alive_day_200` medyanı korundu, `heal_spam` medyanı `870 -> 556` |

---

## 8. Son Durum Özeti (Başvuru için kritik sayı seti)
### 8.1 Eğitim (Son tam tur global-best)
- `global_best_fitness = 2588.5406`
- `days_ran = 140/140`
- `final_alive = 46/200`
- `built = fire=1, shelter=1, storage=1`
- `alive_at_target(140) = 46`
- `alive_auc_ratio = 0.319107`
- multi-seed eval (k=3): fitness `[2532.79, 2573.12, 2659.72]`

### 8.2 Champion Run (220 gün)
- `days_ran = 220`
- `final_alive = 5/200`
- `alive_day_200 = 5`
- `alive_day_220 = 5`
- `extinction_day = yok`
- `built = fire=1, shelter=1, storage=1`
- `alive_auc_ratio = 0.243475`

### 8.3 Yorum
- Proje, “200 günde sıfır olmayan yaşayan popülasyon” eşiğini geçti.
- İnşa kapasitesi ile sürdürülebilir hayatta kalma aynı koşuda birlikte görüldü.

---

## 9. Bilimsel/Teknik Yenilik Değeri
1. Additive bias tabanlı refleks katmanı:
- negatif logit uzayında çarpan yan etkilerini ortadan kaldırmıştır.

2. Objective-hizalama:
- fitness, doğrudan 200-gün hedef metriklerine bağlanmıştır.

3. Çoklu-seed evrim seçilimi:
- tek seed gürültüsünü düşüren daha sağlam seçilim yaklaşımı.

4. Sürdürülebilir çevre mekanikleri:
- yağmurla su yenilenmesi,
- hayvan regen + avlanma,
- bu ikisinin fitness dengesini bozmadan entegrasyonu.

5. Reprodüksiyon yerine davranış-ekonomi dengesi:
- kaynak/aksiyon/bias katmanlarıyla toplu çöküş geciktirilmiş ve kısmen kırılmıştır.

---

## 10. Teknik Mimari Detayı (Başvuru Savunması için)
### 10.1 Durum değişkenleri
- Fizyoloji: health, energy, hunger, thirst, temperature, morale
- Sosyal: social_sat
- Envanter: wood/stone/food_store/water_store/has_tool
- Keşif belleği: known_* alanları
- Dünya: stock, region_stock, msg_board, communal yapı bayrakları

### 10.2 Karar girdileri
- ajan normalize fizyoloji
- envanter
- bilinen kaynak sayıları
- world per-capita stok
- yapı bayrakları
- sezon
- mesaj panosu sinyalleri
- grup/region
- survival risk

### 10.3 Karar katmanı blokları (özet)
- soft survival shaping
- warmup
- intrinsic motivasyon
- homeostatik bias
- conditional consume > gather > other
- water urgency
- food urgency
- late-phase stabilization
- build readiness + resource-hold

---

## 11. Ölçüm ve Raporlama Metodolojisi
### 11.1 Birincil KPI
- `alive_at_target` (hedef gün)
- `final_alive`
- `days_ran`
- `extinction_day`

### 11.2 İkincil KPI
- `alive_auc_ratio`
- `built` / `first_build_day`
- `daily_dieoff_sum`
- `heal_spam`

### 11.3 Loglar
- `evo_evolution_log.jsonl`
- `champion_run.jsonl`
- `messages_log.jsonl`
- `champion_brain.json`

---

## 12. Güçlü ve Zayıf Yönler
### Güçlü Yönler
- 200+ gün koşuda yaşayan popülasyon üretildi.
- Full communal build (fire+shelter+storage) başarısı gösterildi.
- Çok aşamalı tuning süreci sistematik kaydedildi.
- Devir/izlenebilirlik disiplini yüksek (`agent.md` + `progress.md`).

### Zayıf Yönler / Riskler
- Heal-spam bazı konfigürasyonlarda tekrar yükseliyor.
- Seedler arası varyans hâlâ var.
- Uzun vadede kaynak kapanışına karşı kırılganlık tamamen çözülmüş değil.

---

## 13. Gelecek Planı (Başvuru Sonrası Yol Haritası)
### Kısa Vadeli (1-2 sprint)
1. 5-seed stabiliteyi standardize et (`7,17,27,37,47`).
2. Heal davranışını daha bağlamsal sınırla (`health<65` aktif bandı).
3. Build fail spamını azaltacak readiness filtrelerini ince ayarla.

### Orta Vadeli
1. Rain/animal regen parametrelerinin adaptif kalibrasyonu.
2. Builder/Gather rol etkileşiminde kapanış verimini artırma.
3. Long-run (220+) final_alive medyanını yükseltme.

### Uzun Vadeli
1. Dynamic role reassignment
2. Memory persistence across days
3. Daha güçlü sosyal koordinasyon (mesaj semantiği)

---

## 14. Teknofest Başvurusunda Kullanılabilecek Kısa Vurgu Metni
Bu proje, 200 ajanlı bir evrimsel simülasyonda yalnızca refleks değil, sosyal koordinasyon ve ortak yapı inşasını da kapsayan sürdürülebilir davranışların ortaya çıkmasını hedeflemektedir. Sistem, objective-hizalı fitness tasarımı, çoklu-seed seçilim, yağmur destekli su yenileme ve avlanma-regenerasyon döngüsüyle kritik bir eşiği aşmıştır: 220 günlük koşuda extinction olmadan yaşayan popülasyon korunmuştur (`alive_day_200>0`). Aynı senaryoda communal fire+shelter+storage tamamlanabilmekte, böylece hayatta kalma ile topluluk teknolojisi aynı çatı altında optimize edilmektedir.

---

## 15. Yeniden Üretilebilirlik
### 15.1 Çalıştırma
- Hızlı kontrol: `python3 evo_simCv5.py`
- Tam tur: `RUN_MODE="evolve_then_champion"` ve ardından `python3 evo_simCv5.py`

### 15.2 Çalışma Ortamı
- Python 3.x
- Harici ağır bağımlılık gerektirmez (tek dosya simülasyon yaklaşımı)

### 15.3 Kayıt Disiplini
Her deney turunda aşağıdakiler zorunlu kaydedilir:
- global-best fitness
- champion `days_ran`, `final_alive`, `alive_day_200`, `built`
- baskın sorun
- sonraki tek net teknik adım

---

## 16. Ek: Dosya Ailesi Referansı
İncelenen ana sürümler:
- `evo_sim.py`
- `evo_sim2.py`
- `evo_sim3.py`
- `evo_sim4.py`
- `evo_sim5.py`
- `evo_sim6.py`
- `evo_sim7.py`
- `evo_sim8.py`
- `evo_sim9.py`
- `evo_sim10.py`
- `evo_sim11.py`
- `evo_sim12.py`
- `evo_sim13.py`
- `evo_simC.py`
- `evo_simCv2.py`
- `evo_simCv3.py`
- `evo_simCv4.py`
- `evo_simCv5.py`

Bu rapordaki kronoloji ve metrikler, bu dosya ailesi + `progress.md` + güncel log/summary çıktılarından derlenmiştir.
