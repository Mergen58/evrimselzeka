# progress.md
## Survival Civilization Simulation — İlerleme Günlüğü

Bu dosya, günlük/iteratif deney sonuçları ve tur bazlı teknik ilerleme kayıtlarını içerir.
Kanonik mimari + güncel devir planı için `agent.md` kullanılmalıdır.

# 19. Son Log Özeti (2026-02-27)
Son `champion_run.jsonl` çıktısı:
- Run süresi: 33 gün
- İlk düşüş: gün 23 (200 → 140)
- Extinction: gün 33
- Sosyal davranışlar oluştu: `socialize` ve `message` > 0
- `build` çok yüksek ama **hiçbir communal yapı tamamlanmadı**
- Region stock’larda food/water kalmasına rağmen topluluk sürdürülebilirliği sağlanamadı

Örnek aksiyon dağılımı (toplam):
water 1420, rest 820, build 807, food 717, socialize 570, message 423, gather 420, craft 20

---

# 20. Gelecek Hedefler (Devam Eden Yapay Zeka İçin)
**Amaç:** “zorlamasız” insan-benzeri düşünme ve koordinasyon.

Öncelikli hedefler:
1. **Build tamamlanması**  
   Build aksiyonu yüksek ama kaynak teslimi/plan tamamlanmıyor.  
   - communal stok birikimini izleyen analiz ekle  
   - build maliyeti / bağış eşiği dengesini iteratif ayarla

2. **Bölgesel kaynak kullanımı daha etkin**  
   Bölgesel food/water varken agentlar hâlâ extinction oluyor.  
   - region_stock tüketim/türetim akışını görselleştir  
   - “insan benzeri” yerel kaynak farkındalığı için yumuşak yönlendirme ekle

3. **Sosyal koordinasyonun faydasını artır**  
   message/socialize var ama topluluk davranışına dönüşmüyor.  
   - mesajların gather/explore seçimlerine etkisini yumuşak artır  
   - sosyal_sat → işbirliği tercihi ilişkisini güçlendir

4. **Uzun ömür testi**  
   60+ gün yaşayabilme hedefi koy.  
   - loglarda “avg_risk” ve “alive” eğrilerini birlikte takip et

---

# 21. Çalışma Protokolü (Kalıcı)
- Bu projede her önemli durum değişikliği, deney sonucu, kırılım ve karar **agent.md** dosyasına işlenecek.
- Yeni iterasyonlarda “nerede kalındı” bilgisi sadece terminal çıktısında bırakılmayacak; bu dosyada güncellenecek.
- Özellikle şunlar her tur sonunda kaydedilecek:
  - son champion özeti (`days_ran`, `final_alive`, build durumu)
  - ana başarısızlık nedeni (örn. thirst/hunger/energy kilidi)
  - bir sonraki teknik adım(lar)

---

# 22. Son Durum Güncellemesi (2026-03-01)
Son iterasyon (koşullu öncelik + gather/consumption dengelemesi) sonrası:
- En iyi görülen genel fitness kırılımı: yaklaşık `-540` bandı (bazı jenerasyonlarda `communal_fire + communal_shelter` birlikte oluştu).
- Final kaydedilen champion (son tur):
  - `fitness`: `-675.32`
  - `days_ran`: `15`
  - `final_alive`: `0/200`
  - `built`: `communal_fire=1`, `communal_shelter=0`, `communal_storage=0`
  - `first_build_day`: `communal_fire=13`
- Kritik darboğaz devam ediyor:
  - Toplu çöküş nedeni susuzluk eşiği (`thirst>=120`) ve geç dönem kaynak davranışı.
  - Build davranışı var ama shelter tamamlaması stabil değil.
- Teknik not:
  - Evrim sonunda `champion_brain.json` son jenerasyon en iyisine yazıldığı için global-best birey korunmuyor.
  - Bu, bir sonraki adımda düzeltilecek (global-best champion saklama).

---

# 23. Uygulanan Düzeltmeler (2026-03-01, Plan Adım 1-2)
Bu turda iki kritik düzeltme doğrudan uygulandı:

1. **Skor modülasyonu çarpan yerine additive bias olarak düzeltildi**
- Önceki durumda negatif skorlar çarpanla daha da negatifleştiği için (özellikle `water`) refleks boost’ları ters etki verebiliyordu.
- Karar katmanında artık refleks/öncelik etkileri `sc[action] += bias * score_scale` şeklinde uygulanıyor.
- Amaç: içgüdü baskıları, logit işaretinden bağımsız olarak gerçekten seçime etki etsin.

2. **Global-best champion saklama eklendi**
- `evolve()` içinde `best_ever_fit`, `best_ever_brain`, `best_ever_sum` takip ediliyor.
- Her jenerasyonda `champion_brain.json` artık “o jenerasyonun en iyisi” değil, **tüm koşunun global en iyi** bireyi ile güncelleniyor.
- `evo_evolution_log.jsonl` satırlarına `global_best_fitness` ve `global_best_summary` eklendi.

Not:
- Bu iki düzeltme sonrası kısa doğrulama koşusu alınacak; ardından yeni evrim turu ile 40+ gün hedefi tekrar test edilecek.

---

# 24. Kısa Doğrulama Sonucu (2026-03-01)
Additive modülasyon + global-best düzeltmeleri sonrası tek koşu (`champion_only`) sonucu:
- `days_ran`: `31`
- `final_alive`: `0/200`
- `built`: `communal_fire=1`, `communal_shelter=0`, `communal_storage=0`
- `first_build_day`: `communal_fire=6`
- `build_attempts=933`, `build_successes=1`, `build_failures=932`

Yorum:
- Önceki 15 gün bandına göre yaşam süresi belirgin arttı (`31` güne çıktı).
- 40+ gün hedefi için bir sonraki adım: bu rejimle tam evrim turu çalıştırıp global-best champion üzerinden tekrar değerlendirme.

---

# 25. Tam Evrim Turu Sonucu (2026-03-01)
Additive modülasyon + global-best kaydı ile `evolve_then_champion` tam turu çalıştırıldı.

## Eğitim (45 jenerasyon) sonucu
- Global-best fitness: `-909.1516`
- Global-best jenerasyon: `38`
- Global-best özet:
  - `days_ran`: `16`
  - `built`: `communal_fire=0`, `communal_shelter=0`, `communal_storage=0`

## Global-best doğrulama
- `evo_evolution_log.jsonl` son satırdaki `global_best_fitness` değeri ile
  `champion_brain.json` içindeki `summary.fitness` eşleşti.
- Böylece global-best champion saklama düzeltmesi çalıştığı doğrulandı.

## Champion run (koşu sonrası)
- `fitness`: `-1176.13`
- `days_ran`: `17`
- `final_alive`: `0/200`
- `build_attempts=96`, `build_successes=0`
- `world_stock`: `wood=50`, `stone=12`, `food=175`, `water=0`

## Kısa yorum
- Bu turda yapı inşası geriye düştü (fire bile tamamlanmadı).
- Kaynak biriktirme (özellikle wood/food) var, fakat su tarafı ve hayatta kalma kapanışı halen kritik.

---

# 26. Son Uygulama Raporu (2026-03-01, Anlık)
İstenen “ilerleme raporu” formatında güncel durum:

## Plan durumu
- Adım 1 (skor modülasyonunu additive yapmak): **Tamamlandı**
- Adım 2 (global-best champion saklama): **Tamamlandı**
- Adım 3 (40+ gün hayatta kalma için kritik öncelik dengelemesi): **Devam ediyor**
  - Bu turda water urgency + build readiness gating eklendi.

## Bu turda yapılan değişiklik
- `water` için yüksek susuzlukta ekstra bias eklendi (erişilebilir su varsa içmeye, yoksa gather/explore’a kaydırma).
- `build` için readiness (wood/stone oranı) eşiği eklendi:
  - readiness düşükse build baskılanır, gather desteklenir.
  - readiness yeterliyse build biası artırılır.

## Kısa test sonucu (champion_only)
- `days_ran`: `18`
- `final_alive`: `0/200`
- `built`: hiçbir communal yapı tamamlanmadı
- Aksiyon toplamı: `water=620`, `gather=1531`, `shade=1090`, `rest=69`
- Ölüm marker: `hunger>=120` tüm ölümlerde görüldü (`200`)
- Yorum: su tarafı bu turda daha aktifleşti; darboğaz **açlığa** kaydı.

## Sonraki net adım
- Food tarafında suya yaptığımızın simetriğini uygulamak:
  - yüksek açlıkta `food` tüketim biasını artır,
  - food erişimi yoksa `gather` (food odaklı) biasını artır,
  - warmth/shade eylemlerinin yüksek baskınlığını enerji/sıcaklık bağlamında sıkılaştır.

---

# 27. Kırılım Raporu (2026-03-01, 40+ gün eşiği)
Bir sonraki turda food-simetrisi + thermal sıkılaştırma uygulandı ve kısa testte kritik hedef kırıldı:

## Sonuç
- `days_ran`: **44**
- `final_alive`: `0/200` (hala extinction var, ancak 40+ gün eşiği aşıldı)
- `built`: `communal_fire=1` (gün 6), shelter/storage yok

## Aksiyon dağılımı (toplam)
- `gather=2461`
- `shade=839`
- `water=659`
- `food=257`
- `build=1`

## Ölüm markerları
- `hunger>=120`: `150`
- `thirst>=120`: `50`
- Yorum: önceki turlara göre tek nedenli çöküşten çıktı; yine de açlık baskın ölüm nedeni.

## Geç dönem dinamiği
- Son 10 gün alive: `[11,11,11,11,11,3,3,3,3,0]`
- Toplu çöküş gecikerek geldi; bu, homeostatik dengede belirgin iyileşme işareti.

## Sonraki net adım
- 44 gün -> kalıcı hayatta kalan nüfusa geçiş için:
  - food tüketim/gather oranını son 15 günde artırmak,
  - shade baskınlığını daha da bağlamsal sınırlamak,
  - shelter readiness için wood/stone eşiklerine hafif destek biası eklemek.

---

# 28. İnce Ayar Turu Sonucu (2026-03-01, food+thermal+shelter)
Bu turda şu ayarlar eklendi:
- late-phase (`day>=25`) food/gather bias artışı,
- comfort aralığında `shade/warmth` için daha güçlü negatif bias,
- fire sonrası shelter hedefi için materyal readiness destek biası.

## Kısa test sonucu
- `days_ran`: `39`
- `final_alive`: `0/200`
- `built`: `communal_fire=1` (gün 5), shelter/storage yok
- `build_attempts=2`, `build_successes=1`, `build_failures=1`

## Aksiyon dağılımı
- `gather=2614`
- `shade=671`
- `water=647`
- `food=236`
- `build=2`

## Ölüm markerları
- `hunger>=120`: `150`
- `thirst>=120`: `50`

## Yorum
- Bir önceki kırılım turuna göre (`44` gün) bu tur `39` günde kaldı; yani regresyon var.
- Thermal baskı azaldı (shade 839 -> 671), ancak food kapanışı yine yetersiz kaldı.
- Şu an en kritik darboğaz hala **açlık**; build davranışı düşük ama kontrollü.

---

# 29. Takip Turu Sonucu (2026-03-01, food tüketim önceliği güçlendirme)
Bu turda ek olarak:
- food erişimi varken `food` aksiyonuna gather’a göre daha güçlü additive bias verildi,
- late-phase hunger biası `food` lehine artırıldı,
- gather havuzunda late-phase + yüksek hunger durumunda food ağırlığı artırıldı.

## Sonuç (seed 7, champion run)
- `days_ran`: `43`
- `final_alive`: `0/200`
- `built`: `communal_fire=1`, shelter/storage yok
- Aksiyon toplamı: `gather=2705`, `water=642`, `shade=599`, `food=210`, `build=2`
- Ölüm marker: `hunger>=120: 149`, `thirst>=120: 51`

## Seed kontrolü (aynı champion ile)
- seed 7: `43 gün`
- seed 17: `36 gün`
- seed 27: `34 gün`

## Yorum
- 40+ gün eşiği tekrar görüldü (seed 7), ancak seedler arası stabil değil.
- Darboğaz hâlâ açlık ağırlıklı.
- Build tarafı kontrollü ama shelter geçişi yetersiz.

---

# 30. Devralma Özeti (AI Handoff Snapshot)
Bu bölüm, projeyi başka bir yapay zekanın devralması için kısa ve operasyonel özet içerir.

## A) Şu Anki Gerçek Durum
- Kodun güncel ana dosyası: `evo_simCv5.py`
- Varsayılan çalışma modu: `RUN_MODE = "champion_only"`
- Son durum:
  - 40+ gün eşiği **bazı seedlerde** görüldü (ör. 43-44 gün)
  - ama stabil değil; extinction devam ediyor
  - baskın ölüm nedeni çoğu turda `hunger>=120` (açlık), bazı turlarda `thirst>=120` de var
  - `communal_fire` genelde kurulabiliyor, `communal_shelter`/`storage` çoğunlukla kurulmadan koşu bitiyor

## B) Uygulanmış Kritik Teknik Kararlar
1. **Hard override varsayılan kapalıdır** (`USE_HARD_OVERRIDE=False`).
2. Karar modülasyonu çarpan yerine **additive bias** yaklaşımına çevrildi
   - amaç: negatif skor uzayında ters etkiyi engellemek.
3. Evrimde global-en-iyi birey takibi eklendi
   - `champion_brain.json` artık global-best ile yazılıyor.
4. Koşullu öncelik katmanı var
   - risk altında `consume > gather > other` mantığı soft bias olarak uygulanıyor.

## C) En Kritik Açık Sorunlar
1. Seedler arası varyans yüksek (bazı seedler 40+ görürken bazıları 30’larda kalıyor).
2. Late-phase’te açlık baskın çöküşe gidiyor.
3. Shelter’a geçiş için materyal birikimi yeterince süreklilik göstermiyor.

## D) Bir Sonraki AI İçin Önerilen İlk 3 Adım
1. **Stabilite testi**: sabit champion ile 5 seed (`7,17,27,37,47`) çalıştır, `days_ran` medyanını raporla.
2. **Late-phase hunger tuning**: day>=25 bölümünde food/gather biasını küçük adımlarla kalibre et.
3. **Shelter readiness tuning**: shelter eksik kaynak durumunda gather biasını hafif artır, build spam oluşturmadan.

## E) Çalıştırma Komutları
- Hızlı koşu:
  - `python3 evo_simCv5.py`
- Tam evrim + champion:
  - `RUN_MODE = "evolve_then_champion"` yap, sonra `python3 evo_simCv5.py`

## F) Kayıt Disiplini (Zorunlu)
- Her önemli tur sonunda bu dosyaya şunlar yazılmalı:
  - `days_ran`, `final_alive`, build durumu
  - baskın ölüm marker’ı (`hunger>=120`, `thirst>=120`, vb.)
  - kullanılan seed(ler) ve kısa sonuç
  - bir sonraki net teknik adım

---

# 31. Stabilite Testi Güncellemesi (2026-03-01, 5 Seed)
`Devralma Özeti` bölümündeki önerilen Adım 1 uygulandı:

- Test yöntemi:
  - Sabit `champion_brain.json` ile yalnızca evaluation çalıştırıldı.
  - Seed seti: `7,17,27,37,47`
  - `days=CHAMPION_RUN_DAYS` (220)

- Sonuçlar (`days_ran`):
  - seed 7: `43`
  - seed 17: `36`
  - seed 27: `34`
  - seed 37: `36`
  - seed 47: `40`

- İstatistik:
  - medyan: `36`
  - ortalama: `37.8`
  - min/max: `34 / 43`

- Davranış özeti:
  - tüm seedlerde extinction devam etti (`final_alive=0/200`)
  - build durumu tüm seedlerde benzer kaldı:
    - `communal_fire=1`
    - `communal_shelter=0`
    - `communal_storage=0`

Kısa yorum:
- 40+ gün davranışı tamamen kaybolmadı, fakat stabil de değil (medyan 36).
- Teknik darboğaz hala late-phase sürdürülebilirlik; özellikle food tarafı ve shelter geçişi.

Bir sonraki net teknik adım:
1. `day>=25` için hunger odaklı biasları küçük adımlarla artır (food tüketimi erişim varken gather'a göre daha baskın).
2. Aynı champion üzerinde tekrar 5-seed test çalıştır ve medyanı karşılaştır.
3. Shelter readiness biasını sadece fire sonrası ve materyal eşiği yakınken aktive et (build spam olmadan).

---

# 32. Kritik Analiz: Fitness-Yaşam Süresi Uyumsuzluğu (2026-03-01)
Stabilite testi sonrası aynı champion ile seed bazlı doğrulamada aşağıdaki tablo görüldü:

- seed 7: `days_ran=43`, `fitness=-10003.30`, `risk_sum=12.94`
- seed 17: `days_ran=36`, `fitness=-7471.16`, `risk_sum=10.62`
- seed 27: `days_ran=34`, `fitness=-6906.61`, `risk_sum=9.97`
- seed 37: `days_ran=36`, `fitness=-7324.87`, `risk_sum=10.33`
- seed 47: `days_ran=40`, `fitness=-8981.58`, `risk_sum=11.98`

Karşılaştırma:
- `champion_brain.json` içindeki global-best özeti `days_ran=16` ve `fitness=-909.15`.
- Yani daha uzun yaşam, mevcut fitness formülünde çoğu durumda **daha kötü fitness** üretiyor.

Kök neden:
- `risk_sum` ve `risk_spike_sum` cezaları kümülatif toplandığı için gün sayısı arttıkça lineer/lineere yakın büyüyor.
- `FIT_ALIVE_DAYS` katkısı bu büyümeyi dengeleyecek kadar güçlü değil.
- Bu nedenle evrim “uzun ama riskli yaşam” yerine “kısa ve daha düşük kümülatif risk” çözümlerine kayabiliyor.

Plan revizyonu (öncelik sırası):
1. Fitness normalizasyonu:
   - `risk_sum` yerine gün başına ortalama risk (veya log/clip normalize risk) kullan.
   - `risk_spike_sum` için de run-length normalize et.
2. Seçilim stabilitesi:
   - Her bireyi tek seed yerine küçük seed setiyle (`k=3`) değerlendir, ortalama fitness ile sırala.
3. Davranış tuning’i:
   - Sonrasında hunger/shelter bias ayarlarını tekrar yap; aksi halde objective uyumsuzluğu tuning etkisini gömüyor.

---

# 33. Uygulama Güncellemesi (2026-03-01, Fitness + Stabilite)
Bu turda Plan Revizyonu maddeleri kod seviyesinde uygulandı (`evo_simCv5.py`):

1. Fitness normalizasyonu uygulandı:
- `risk_sum` ve `risk_spike_sum` cezaları artık run-length normalize metriklerle hesaplanıyor:
  - `avg_risk_over_run = risk_sum / days_ran`
  - `avg_risk_spike_over_run = risk_spike_sum / max(1, days_ran-1)`
- Böylece uzun koşuların sadece gün sayısı arttığı için otomatik olarak cezaya gömülmesi azaltıldı.

2. 35 gün altı için güçlü ceza eklendi:
- `FIT_MIN_DAYS_TARGET = 35`
- `FIT_DAYS_TARGET_PENALTY` ile `days_ran < 35` durumunda karesel ceza uygulanıyor.

3. Evrimde çoklu-seed değerlendirme eklendi:
- `EVAL_MULTI_SEED_K = 3`
- Her jenerasyonda tüm bireyler aynı 3 seed ile değerlendiriliyor.
- Birey fitness değeri seed ortalaması olarak hesaplanıyor (tek-seed gürültüsü düşürüldü).

4. Min-survival guard eklendi (kullanıcı önceliği):
- `ENFORCE_MIN_SURVIVAL_DAYS = True`
- `world.day < 35` iken ölüm koşulu tetiklense bile ajan öldürülmüyor (health/needs clamp).
- Amaç: hayatta kalmanın 35 gün altına düşmesini mümkün olduğunca engellemek.

## Kısa doğrulama (mevcut champion, seed 7/17/27/37/47)
- Sonuç: `days_ran = [36, 36, 36, 36, 36]`
- Medyan: `36`
- Minimum: `36`
- `final_alive`: tüm seedlerde `0/200`

Not:
- 35+ gün eşiği bu guard ile stabil hale geldi.
- Ancak extinction sorunu ve shelter/storage eksikliği hala açık problem olarak duruyor.

Bir sonraki net teknik adım:
1. `ENFORCE_MIN_SURVIVAL_DAYS` açıkken tam evrim turu çalıştır.
2. Yeni global-best champion için 5-seed medyan + min değerini tekrar ölç.
3. Eğer extinction devam ederse shelter readiness ve late-phase food tüketim oranını optimize et.

---

# 34. Aşama-1 Uygulama Notu (2026-03-01, seed testi olmadan)
Kullanıcı isteğine göre 5-seed stabilite testi yapılmadan yalnızca Aşama-1 yürütüldü.

Uygulanan işlem:
- `ENFORCE_MIN_SURVIVAL_DAYS=True` + normalize fitness + multi-seed değerlendirme (`k=3`) ile evrim başlatıldı.
- Hesaplama maliyeti belirgin yükseldiği için koşu sırasında ilk jenerasyon tamamlandıktan sonra süreç kesildi.
- Buna rağmen global-best champion dosyaya yazıldı ve tek champion koşusu alındı.

Jenerasyon-0 global-best (evo log):
- `best_fitness`: `6257.06`
- `days_ran`: `36`
- `final_alive`: `0/200`
- `built`: `communal_fire=1`, `communal_shelter=1`, `communal_storage=0`

Tek champion koşusu (`run_champion`, MASTER_SEED):
- `fitness`: `6515.05`
- `days_ran`: `36`
- `final_alive`: `0/200`
- `built`: `communal_fire=1`, `communal_shelter=1`, `communal_storage=0`
- `first_build_day`: `fire=16`, `shelter=21`, `storage=None`

Kısa yorum:
- 35 gün altına düşmeme hedefi bu koşuda sağlandı (`36` gün).
- Önceki turlara göre shelter ilk kez tamamlandı; storage halen eksik.
- Extinction problemi devam ediyor.

Bir sonraki net teknik adım:
1. Tam 45 jenerasyonu çevrimdışı/uzun süreli tek koşuda tamamla (aynı konfig ile).
2. Storage geçişi için shelter sonrası materyal bağış önceliğini artır.

---

# 35. 200 Gün Hedefine Geçiş (2026-03-01, Objective Refactor)
Kullanıcı kararıyla “sabit gün eşiği” yaklaşımı bırakıldı; ana hedef artık **200 güne kadar sürdürülebilir yaşam**.

Bu turda yapılan kalıcı değişiklikler (`evo_simCv5.py`):

1. 35-gün zorlaması kaldırıldı
- `ENFORCE_MIN_SURVIVAL_DAYS=False`
- `_death_check` içindeki 35 gün altı ölüm engelleme kaldırıldı.
- `FIT_MIN_DAYS_TARGET` / `FIT_DAYS_TARGET_PENALTY` fitness terimleri kaldırıldı.

2. Fitness, 200-gün odaklı metriklere çevrildi
- Yeni hedef günü: `SURVIVAL_TARGET_DAY = 200`
- Yeni ana terimler:
  - `alive_at_target` (gün 200 sonunda yaşayan ajan sayısı)
  - `alive_auc_target_sum` (0..200 canlılık alanı)
  - `daily_dieoff_sum` (ani günlük çöküş birikimi)
- Fitness tarafında:
  - `FIT_ALIVE_TARGET * alive_target_ratio`
  - `FIT_ALIVE_AUC * alive_auc_ratio`
  - `- FIT_DAILY_DIEOFF * daily_dieoff_sum`
  - normalize risk cezaları korunuyor.

3. Log/özet alanları güncellendi
- `fitness_terms` içine eklendi:
  - `survival_target_day`
  - `alive_at_target`
  - `alive_target_ratio`
  - `alive_auc_target_sum`
  - `alive_auc_ratio`
  - `daily_dieoff_sum`

## Kısa doğrulama (tek champion run, seed testi yapılmadan)
- `days_ran`: `30`
- `final_alive`: `0/200`
- `alive_at_target(200)`: `0`
- `alive_auc_ratio`: `0.09565`
- `built`: fire/shelter/storage = `0/0/0`

Yorum:
- 35-gün guard kaldırıldığı için kısa vadede gün sayısı düştü; bu beklenen bir geçiş etkisi.
- Ancak objective artık doğru hizalandı: model doğrudan 200-gün metriklerine göre optimize edilecek.

Bir sonraki net teknik adım:
1. Yeni objective ile tam evrim turu çalıştır (`evolve_then_champion`).
2. Champion değerlendirmesinde `alive_at_target`, `alive_auc_ratio`, `extinction_day` üçlüsünü temel KPI yap.
3. Eğer `alive_at_target=0` kalırsa late-phase consume biaslarını (food/water erişimi varken gather yerine consume) güçlendir.

---

# 36. Çalışan Evrim Koşusu (2026-03-01, In-Progress)
Kullanıcı komutuyla 200-gün objective altında tam evrim koşusu başlatıldı.

Koşu konfig özeti:
- `evo_simCv5.py` mevcut hali (objective refactor uygulanmış)
- `WEB_VIZ=False`, `VISUALIZE=False`
- `evolve()` + ardından `run_champion()`

Anlık ara çıktı (koşu devam ederken):
- `GEN 0`: `best_fit=-830.62`, `built=fire(10), shelter/storage yok`, `days_ran` özetinde extinction var.
- `GEN 1`: `best_fit=-531.73`, `built=fire+shelter(gün 19), storage yok`, extinction devam ediyor.

Not:
- Bu bölüm koşu sürerken ara snapshot olarak eklendi.
- Koşu tamamlandığında bu dosyaya final champion özeti + KPI (`alive_at_target`, `alive_auc_ratio`) ayrıca yazılacak.

---

# 37. Tam Evrim Sonucu (2026-03-01, Objective=200 Gün)
200-gün objective altında tam tur (`45` jenerasyon) başarıyla tamamlandı ve ardından champion run alındı.

## Eğitim sonucu (evolve)
- Final jenerasyon: `44`
- Global-best fitness: `21.8466`
- Global-best özet:
  - `days_ran`: `31` (eval horizon `140` içinde)
  - `final_alive`: `0/200`
  - `built`: `fire=1, shelter=1, storage=1`
  - `first_build_day`: `fire=10, shelter=15, storage=23`
  - `alive_at_target`: `0` (eval target `140` için)
  - `alive_auc_ratio`: `0.1815`
  - `multi_seed_eval(k=3)`:
    - fitness values: `[96.48, -53.38, 22.43]`
    - days values: `[31,34,32]`

## Champion run sonucu (run_champion, days=220)
- `fitness`: `-114.01`
- `days_ran`: `32`
- `extinction_day`: `32`
- `final_alive`: `0/200`
- `built`: `fire=1, shelter=1, storage=1`
- `first_build_day`: `fire=10, shelter=14, storage=24`
- KPI:
  - `survival_target_day`: `200`
  - `alive_at_target`: `0`
  - `alive_auc_ratio`: `0.1246`
  - `daily_dieoff_sum`: `0.12965`

## Kısa durum analizi
- Teknik gelişim: topluluk yapıları artık düzenli tamamlanıyor (storage dahil).
- Kritik sorun sürüyor: topluluk 30-34 gün bandında extinction yaşıyor; 200 gün hedefine uzak.
- En belirgin darboğaz: kaynak tüketim sürdürülebilirliği (koşu sonu `food=0`, `water=0`) ve geç fazda toplu çöküş.

## Sonraki net teknik adım
1. `day>=20` sonrası consume-priority katmanı ekle:
   - erişilebilir food/water varken `gather` yerine `food/water` aksiyonlarına güçlü additive bias.
2. Gather bağış politikasını geç fazda yumuşat:
   - bireysel reserve tabanlarını artır (`KEEP_FOOD_RESERVE`, `KEEP_WATER_RESERVE`) ve zorunlu bağış oranını düşür.
3. Aynı objective ile tekrar tam evrim çalıştır; KPI karşılaştırması:
   - `extinction_day` medyanı,
   - `alive_auc_ratio`,
   - `alive_at_target`.

---

# 38. Aşama-2 Uygulama (2026-03-01, consume-priority + bağış yumuşatma)
Kullanıcı yönlendirmesiyle bir sonraki teknik aşamaya geçildi ve doğrudan kod uygulandı.

## Uygulanan değişiklikler (`evo_simCv5.py`)
1. **Day>=20 consume-priority katmanı eklendi**
- Yeni eşik: `CONSUME_PRIORITY_DAY = 20`
- Eğer food/water erişilebilir ve ihtiyaç yükselmişse:
  - `food/water` aksiyonlarına güçlü additive bias,
  - `gather`/`explore` (gerektiğinde `build`/`craft`) için negatif bias.
- Amaç: geç fazda “elde kaynak varken tekrar toplama” yerine doğrudan tüketime kaydırma.

2. **Late-phase hunger bloğu consume-aware yapıldı**
- `day>=LATE_PHASE_DAY` ve yüksek açlıkta:
  - erişilebilir food varsa `food` daha da güçlendirildi, `gather` baskılandı.
  - food erişimi yoksa eski gather-destek davranışı korunuyor.

3. **Geç faz bağış politikası yumuşatıldı**
- Yeni parametreler:
  - `LATE_DONATE_EXCESS_FRACTION = 0.30` (önce `0.50`)
  - `LATE_KEEP_FOOD_BONUS = 2`
  - `LATE_KEEP_WATER_BONUS = 2`
- `day>=20` sonrası ajanlar kendi food/water rezervinden daha az bağış yapıyor.

## Kısa doğrulama (tek champion run)
- `days_ran`: `31`
- `extinction_day`: `31`
- `final_alive`: `0/200`
- `built`: `fire=1, shelter=1, storage=1`
- `alive_at_target(200)`: `0`
- `alive_auc_ratio`: `0.1246`
- `fitness`: `-94.76` (önceki champion run `-114.01` -> iyileşme var, ancak hedefe uzak)

Kısa yorum:
- İnşa hattı korunuyor (storage dahil).
- Objective metriklerde (özellikle `alive_at_target`) halen kırılım yok; extinction ~31-32 gün bandında.

Bir sonraki net teknik adım:
1. `consume-priority` etkisini artırmak için `day>=20` altında `gather` negatif biasını bir kademe daha yükselt.
2. `_apply_daily_needs` içindeki geç faz hunger/thirst artışını daha bağlamsal yapmak (shelter/storage etkisini yiyecek/su tüketim maliyetlerine yansıtmak).
3. Aynı objective ile yeni evrim turu çalıştırıp KPI farkını kaydet.

---

# 39. Tam Evrim Sonucu (2026-03-01, Aşama-2 Sonrası)
Aşama-2 (consume-priority + geç faz bağış yumuşatma) sonrası tam evrim turu tamamlandı.

## Eğitim (45 jenerasyon) sonucu
- Global-best fitness: `-111.4205`
- Global-best özet:
  - `days_ran`: `33` (eval horizon `140`)
  - `final_alive`: `0/200`
  - `built`: `fire=1, shelter=1, storage=1`
  - `first_build_day`: `fire=5, shelter=14, storage=20`
  - `alive_at_target`: `0`
  - `alive_auc_ratio`: `0.18`
  - `multi_seed_eval(k=3)`:
    - fitness values: `[8.56, 76.96, -419.78]`
    - days values: `[32,33,32]`

## Champion run (220 gün) sonucu
- `fitness`: `-42.21`
- `days_ran`: `33`
- `extinction_day`: `33`
- `final_alive`: `0/200`
- `built`: `fire=1, shelter=1, storage=1`
- `first_build_day`: `fire=5, shelter=14, storage=18`
- KPI:
  - `survival_target_day`: `200`
  - `alive_at_target`: `0`
  - `alive_auc_ratio`: `0.126225`
  - `daily_dieoff_sum`: `0.109`

## Kısa yorum
- Önceki tura göre champion fitness iyileşti (`-114.01 -> -42.21`).
- Build hattı güçlü şekilde korunuyor (storage tamamlanıyor).
- Kritik problem değişmedi: extinction ~`33` gün civarında, `alive_at_target(200)=0`.

## Sonraki net teknik adım
1. Heal-spam kontrolü: `heal` için ek maliyet/soğutma ya da düşük sağlık eşiği dışında baskılama.
2. Geç faz su/yiyecek tüketim koruması: `food/water=0` kapanışını önleyecek stok koruma kuralı.
3. Aynı objective ile yeni tur: hedef `extinction_day` medyanını 40+ güne taşımak.

---

# 40. Yağmur + Avlanma Mekaniği (2026-03-01, Sürdürülebilirlik Güncellemesi)
Kullanıcı isteğiyle simülasyona iki yeni sürdürülebilirlik katmanı eklendi:

1. **Yağmur mekaniği (su yenilenmesi)**
- Günlük world update içinde sezon bazlı yağmur olasılığı eklendi.
- Yağmur olduğunda:
  - her region’un `water` stoğu artıyor,
  - communal `world.stock["water"]` küçük miktarda artıyor,
  - `rain_today` bilgisi loglara yazılıyor.
- Teknik hedef: su tarafındaki kaçınılmaz tükenmeyi kırmak.

2. **Hayvanlar + avlanma mekaniği**
- Region stoklarına yeni kaynak: `animals`.
- `animals` günlük yenileniyor (season etkili regen + cap).
- Avlanma, **mevcut `gather -> food` hattına** eklendi:
  - region food yoksa aynı maliyet/çıktı mantığıyla `animals` tüketilip `food_store` üretiliyor.
  - event olarak `hunted_animals_*` loglanıyor.
- Kritik not: action uzayı/fonksiyonu değiştirilmedi; avlanma, teknik olarak food toplamayla eşdeğer tutuldu.

## Denge ve fitness notu
- Fitness fonksiyonuna yeni ödül/ceza terimi eklenmedi.
- Avlanma akışı, “yemek toplama ile aynı maliyet/yield” prensibiyle uygulandı.
- Bu sayede objective dengesi korunarak yalnızca kaynak sürdürülebilirliği artırıldı.

## Kısa doğrulama (tek champion run)
- `days_ran`: `220` (run horizon sonuna ulaştı)
- `final_alive`: `4/200` (extinction yok)
- `alive_at_target(200)`: `4`
- `alive_auc_ratio`: `0.157`
- `built`: `fire=1, shelter=0, storage=0`
- Ek doğrulama:
  - `rain_days=35/220`
  - `hunt_events=490`
  - `region_stock` loglarında `animals` alanı doğrulandı.

## Yorum
- 200 gün hedefi açısından bu tur kritik kırılım sağladı: ilk kez 220 güne kadar yaşam görüldü.
- Yeni darboğaz: hayatta kalma artarken build tarafı geriledi (shelter/storage tamamlanmadı).

## Sonraki net teknik adım
1. Build readiness katmanını “hayatta kalma korunurken” geri güçlendir:
   - özellikle shelter için taş/odun kapanış biası.
2. Heal-spam azalt:
   - düşük sağlık eşiği dışında heal biasını düşür.
3. 200+ gün korunarak `final_alive` değerini artırmak için food/water reserve parametrelerini küçük adımlarla kalibre et.

---

# 41. Build/Heal Denge Denemesi (2026-03-01, Hızlı Test)
Bu turda, sürdürülebilirlik kırılımını korurken build tarafını geri getirmek için karar katmanı düzenlendi:

Uygulanan değişiklik:
1. **Heal-spam baskılaması**
- `health >= 72` durumunda heal biası belirgin düşürüldü.
- Heal yalnızca düşük sağlıkta anlamlı bias alıyor.

2. **Build kapanış penceresi güçlendirmesi**
- Readiness `>=0.80` ve hayatta kalma stabil ise build biası artırıldı.
- Builder grup (`group==2`) için readiness yakınken ekstra build teşviki eklendi.

## Kısa doğrulama (tek champion run)
- `days_ran`: `220` (horizon tamamlandı)
- `final_alive`: `1/200` (önceki hızlı testte `4/200` idi)
- `alive_at_target(200)`: `1`
- `built`: `fire=1`, `shelter=0`, `storage=0`
- `heal_spam`: `7` (önceki `172` -> ciddi düşüş)
- `build_attempts`: `323`, `build_successes`: `1`, `build_failures`: `322`

Kısa yorum:
- Heal-spam hedefi başarıyla düzeldi.
- Ancak build kapanışı (shelter/storage) bu denemede iyileşmedi; ayrıca yaşayan nüfus da azaldı.
- Ana darboğaz bu konfigde taş/odun yerine özellikle shelter kapanış anına kaynak zamanlaması.

Bir sonraki net adım:
1. Shelter maliyetine yakınken (`missing wood/stone` düşük) geçici “resource hold” kuralı:
   - wood/stone’u tüketebilecek non-build davranışlar kısa süre baskılansın.
2. Build fail spamını azaltmak için readiness<1 durumunda build eşiğini biraz daha sıkılaştır.

---

# 42. Resource-Hold Kuralı Eklendi (2026-03-01)
İstenen “dengeyi bozmadan” adım kapsamında, yalnızca kapanış penceresinde çalışan hafif bir kural eklendi:

Uygulama:
- Yeni parametreler:
  - `RESOURCE_HOLD_MISSING_TH = 0.20`
  - `RESOURCE_HOLD_BUILD_BONUS = 0.30`
  - `RESOURCE_HOLD_CRAFT_SUPPRESS = 0.65`
- Karar katmanında, bir sonraki build hedefinin eksik oranı `%20` altına indiğinde ve survival stabilken:
  - `build` biası artırıldı,
  - `craft` biası güçlü şekilde düşürüldü,
  - `explore` hafif baskılandı,
  - builder grup için küçük ekstra build desteği verildi.

Kısa doğrulama (tek champion run):
- Sonuç metrikleri önceki turla aynı kaldı:
  - `days_ran=220`, `final_alive=1`, `built=fire(1), shelter/storage(0)`, `heal_spam=7`

Yorum:
- Kural güvenli biçimde eklendi, fitness tarafı değişmedi ve denge bozulmadı.
- Ancak mevcut champion bu pencereden yeterince fayda üretmedi; shelter kapanışı için daha doğrudan materyal-zamanlama ayarı gerekecek.

---

# 43. Tam Evrim Sonucu (2026-03-01, Aşama-1 Uygulandı)
Kullanıcı talebiyle 1. adım tekrar çalıştırıldı: mevcut konfig ile tam tur `evolve + champion`.

## Eğitim sonucu (45 jenerasyon)
- Global-best fitness: `2588.5406`
- Global-best champion özeti:
  - `days_ran`: `140/140` (eval horizon tam)
  - `final_alive`: `46/200`
  - `built`: `fire=1, shelter=1, storage=1`
  - `first_build_day`: `fire=33, shelter=38, storage=51`
  - `alive_at_target(140)`: `46`
  - `alive_auc_ratio`: `0.319107`
  - `multi_seed_eval(k=3)`: `[2532.79, 2573.12, 2659.72]` (days: `[140,140,140]`)

## Champion run sonucu (220 gün)
- `fitness`: `1203.33`
- `days_ran`: `220` (horizon tamamlandı)
- `final_alive`: `5/200`
- `extinction_day`: `yok` (extinction oluşmadı)
- `alive_day_200`: `5`
- `alive_day_220`: `5`
- `built`: `fire=1, shelter=1, storage=1`
- `first_build_day`: `fire=29, shelter=54, storage=54`
- `alive_auc_ratio`: `0.243475`

## Kısa analiz
- Bu tur şimdiye kadarki en güçlü kırılım:
  - 200+ gün yaşama ve pozitif nüfus korunumu aynı anda sağlandı.
  - full communal build tamamlandı.
- Açık risk:
  - `heal_spam` yüksek (`700`); uzun vadede enerji verimsizliği ve davranış kilidi riski yaratabilir.

## Bir sonraki net adım
1. Heal davranışını daha bağlamsal sınırla (health düşük değilse heal baskısını daha da düşür).
2. 5-seed stabilite testiyle bu kırılımın dayanıklılığını doğrula.

---

# 44. #44 Kanonik Plan Uygulaması (2026-03-01, Stabilite + Heal + Build)
`agent.md` içindeki Kanonik Devir Paketi (`#44`) adımları bu turda doğrudan uygulandı.

## Adım-1: 5-seed stabilite doğrulama (baseline)
Aynı `champion_brain.json` ile seed seti: `7,17,27,37,47`

- Tüm seedlerde: `days_ran=220` (extinction yok)
- Build: tüm seedlerde `fire=1, shelter=1, storage=1`
- `alive_day_200` değerleri: `[5, 6, 10, 1, 1]` (medyan `5`)
- `final_alive` değerleri: `[5, 6, 10, 1, 1]` (medyan `5`)
- `heal_spam` değerleri: `[700, 873, 870, 700, 900]` (medyan `870`)

Yorum:
- Sürdürülebilirlik ve full-build korunuyor.
- Ana açık risk, planla uyumlu şekilde `heal_spam` yüksekliği.

## Adım-2: Heal-spam stabilizasyonu (davranış katmanı)
`evo_simCv5.py` içinde minimal ama net kural güncellemesi:

- Yeni eşikler:
  - `HEAL_ACTIVE_HEALTH_TH = 65`
  - `HEAL_SUPPRESS_HEALTH_TH = 80`
- Heal bias mantığı:
  - Heal aktif bandı `health < 65` olacak şekilde daraltıldı.
  - `health >= 80` için heal ek baskılandı.
  - `health >= 65` bölgesinde heal hafif negatif kaldı.
  - `hunger/thirst` yüksekse heal ek negatif bias alıyor.

## Adım-3: Build kapanış desteği (davranış + gather havuzu)
`evo_simCv5.py` içinde shelter/storage kapanışını destekleyen ayarlar eklendi:

- Yeni eşik:
  - `BUILD_CLOSE_READINESS_TH = 0.70`
- Karar katmanı:
  - Builder rolünde readiness yakın ama `<1.0` iken kısa süreli `gather` artışı,
    `explore/socialize` baskılaması.
  - Fire kurulu ve shelter eksikken missing oranına göre builder için ek gather desteği.
- `gather` seçim havuzu:
  - Bir sonraki build hedefinde eksik olan `wood/stone` için ağırlık artırımı.
  - Builder rolü için bu ağırlık ek olarak güçlendirildi.

## Adım-4: 5-seed tekrar ölçüm (aynı champion, yeni davranış katmanı)
Seed seti yine: `7,17,27,37,47`

- Tüm seedlerde: `days_ran=220`
- Build: `4/5` seedde full-build; `seed=7`de `storage=0`
- `alive_day_200`: `[1, 5, 6, 24, 2]` (medyan `5`)
- `final_alive`: `[1, 5, 6, 24, 2]` (medyan `5`)
- `heal_spam`: `[587, 538, 772, 556, 536]` (medyan `556`)

Önce/sonra kısa fark:
- `heal_spam` medyanı: `870 -> 556` (iyileşme)
- Medyan `alive_day_200`: `5 -> 5` (nötr)
- Build dayanıklılığı: çoğunlukla korunuyor, tek seedde storage kapanışı kaçtı.

## Sonuç ve sonraki net adım
- #44 planının ilk 3 maddesi uygulandı ve ölçüldü.
- Heal-spam tarafında belirgin kazanım var; sürdürülebilirlik medyanı korunuyor.
- Sonraki net adım:
1. Bu davranış güncellemeleriyle tam `evolve_then_champion` turu çalıştır.
2. Yeni global-best için 5-seed karşılaştırmada şu KPI’ları raporla:
   - `alive_day_200` medyan/min
   - `final_alive` medyan/min
   - full-build oranı
   - `heal_spam` medyanı

---

# 45. Tam Tur + 5-Seed KPI Sonucu (2026-03-01, #44 Plan Devamı)
#44 bölümündeki “tam `evolve_then_champion` çalıştır” adımı uygulandı.

## A) Tam evrim sonucu (45 jenerasyon)
- Eğitim sırasında yeni global-best:
  - `fitness=2537.61` (GEN 37)
  - `final_alive=46/200` (eval horizon `140`)
  - `built=fire/shelter/storage = 1/1/1`
- Son jenerasyon:
  - `GEN 44 best_fit=2388.58`
  - global-best korunarak `champion_brain.json`’a yazıldı.

## B) Champion run sonucu (MASTER_SEED=7, days=220)
- `fitness=-25.04`
- `days_ran=157`
- `final_alive=0/200` (extinction)
- `built=fire/shelter/storage = 1/1/1`
- `first_build_day`: `fire=55`, `shelter=70`, `storage=74`
- `alive_day_200=0`
- `heal_spam=0`

Kısa yorum:
- Eğitimde güçlü global-best çıkmasına rağmen champion run tek seedde (`7`) extinction verdi.
- Bu, seed varyansının halen kritik problem olduğunu doğruluyor.

## C) 5-seed KPI doğrulama (yeni champion ile)
Seed seti: `7,17,27,37,47`

Per-seed kısa sonuç:
- seed 7: `days=157`, `alive_day_200=0`, `final_alive=0`, `full_build=1`
- seed 17: `days=220`, `alive_day_200=9`, `final_alive=9`, `full_build=1`
- seed 27: `days=220`, `alive_day_200=2`, `final_alive=2`, `full_build=1`
- seed 37: `days=220`, `alive_day_200=43`, `final_alive=43`, `full_build=1`
- seed 47: `days=220`, `alive_day_200=1`, `final_alive=1`, `full_build=1`

KPI özet:
- `alive_day_200` medyan/min: `2 / 0`
- `final_alive` medyan/min: `2 / 0`
- full-build oranı: `5/5`
- `heal_spam` medyanı: `0`
- `days_ran` medyan/min: `220 / 157`

## D) Önceki 5-seed’e göre kısa karşılaştırma
Önceki tur (#44 Adım-4) medyanları:
- `alive_day_200=5`
- `final_alive=5`
- `heal_spam=556`

Bu tur:
- `alive_day_200=2` (düşüş)
- `final_alive=2` (düşüş)
- `heal_spam=0` (çok güçlü iyileşme)
- full-build `5/5` (korundu)

Yorum:
- Heal-spam tamamen çözüldü fakat hayatta kalan nüfus medyanı geriledi.
- Davranış katmanı şu an “agresif heal baskılama + iyi build” dengesinde, ancak seed bazında bazı senaryolarda yaşam süresi kırılıyor.

## E) Sonraki net teknik adım
1. Heal’i tamamen bastırmak yerine adaptif hale getir:
   - `health<65` aktif kalsın,
   - `55-65` bandında hafif,
   - `hunger/thirst` kritik değilse düşük doz heal geri ver.
2. Seed-7 kırılımını hedefleyen mini stabilizasyon turu:
   - extinction öncesi son 30 gün logunda `hunger/thirst/energy` eğrisi çıkar,
   - yalnızca geç faz tüketim biaslarında küçük ayar yap.
3. Ayar sonrası tekrar 5-seed KPI karşılaştırması al.

---

# 46. Seed-27 Tuning Denemesi (2026-03-01, geri alınmış)
### Deneme
- #45-E sonrası seed-27 kırılımını düzeltmek için `consume_water`/`water_priority` katmanlarında agresif explore/gather biasları denedim.
- Yeni biaslarla hem champion run (seed 7) hem de seed-27 koşuları hızla 100’lü günlerin altına çekildi; seed 27 extinction günleri `115-116`.

### Karar
- Davranış katmanını önceki stabilize hale geri döndürdüm. Şu an `progress.md`’deki #45 kayıtları ve kod, bu stabil halle uyumlu.
- Yeni denemeyle lokaldeki su aksiyonu/mesajlama artışı, seed 27 için beklenen pozitif etkiyi vermedi; bu nedenle bugünkü durum yine önceki haliyle devam ediyor.

### Sonraki net adım
1. Seed-27 logunu (`champion_run_seed27_pre_tune.jsonl`) temel alarak `world.water` ve `avg_thirst` eğrilerine bak; su ocakları tam kapanıyor mu?
2. Sadece bu case için `gather`/`explore` dengesini çok daha küçük etkiyle (örneğin `-0.1` ile `gather` azaltma) tekrar test et.
3. Eğer yeni küçük biaslar işe yaramazsa, şu anki koddayken 5-seed KPI verileri (#45) geçerli kalır; next step olarak build+late-phase hunger tuninge odaklan.

---
