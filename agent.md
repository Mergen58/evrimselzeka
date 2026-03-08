# agent.md  
## Survival Civilization Simulation — Teknik Devir Dokümanı

Bu dosya, projeyi devralan bir geliştiricinin **kod mimarisini, tasarım kararlarını, evrim sistemini, metrikleri ve çalışma mantığını eksiksiz anlayarak devam edebilmesi** için hazırlanmıştır.

Gereksiz anlatım yoktur. Sadece sistemsel olarak kritik bilgiler yer alır.

---

# 1. Proje Amacı

Amaç:  
Çoklu ajanlı (200 agent) bir simülasyonda, evrimsel algoritma kullanarak:

- Hayatta kalma
- Sosyal koordinasyon
- Kaynak üretimi
- Ortak yapı inşası
- Rol ayrışması

davranışlarının ortaya çıkıp çıkmadığını ölçmek.

Bu bir reinforcement learning sistemi değildir.  
Bu sistem **evrimsel strateji (genetik algoritma)** kullanır.

---

# 2. Mimari Genel Yapı

Ana bileşenler:
EvoWorld
├─ WorldState
├─ AgentState[200]
└─ step_day()

GroupBrain
├─ 4 ayrı LinearBrain
└─ act()

evaluate_population()
evolve()
run_champion()
---

# 3. Agent Yapısı

## AgentState Alanları

### Fizyolojik
- health (0–100)
- energy (0–100)
- hunger (0–120)
- thirst (0–120)
- temperature
- morale

### Sosyal
- social_sat (0–1)

### Envanter
- wood
- stone
- food_store
- water_store
- has_tool

### Keşif Hafızası
- known_water
- known_food
- known_wood
- known_stone
- known_cave

### Diğer
- group (0–3)
- alive (bool)

---

# 4. Dünya Yapısı

## WorldState

### Ortak Stok
world.stock = {
wood,
stone,
food,
water
}
Başlangıçta `INITIAL_WORLD_STOCK` kullanılır.

### Bölge Stokları (Yeni)
4 bölge vardır ve her grup kendi bölgesinde başlar.
Her bölgede temel food/water vardır ve bir kaynak baskın çıkar.
`region_stock` listesi her bölgenin stoklarını tutar.

Örnek dominantlar:
- REGION 0: wood
- REGION 1: food
- REGION 2: stone
- REGION 3: water
### Ortak Yapılar
- communal_fire
- communal_shelter
- communal_storage

### İlk Kurulum Günleri
first_build_day = {
communal_fire,
communal_shelter,
communal_storage
}


### Koordinasyon Panosu (msg_board)
Sürekli değerli sinyaller içerir:

- need_water
- need_food
- need_help
- found_water
- found_food
- found_wood
- found_stone
- call_build
- call_explore

Her gün BOARD_DECAY oranında azalır.

---

# 5. Rol Sistemi (Option C)

Toplam 200 ajan.

4 role ayrılır:

| Group ID | Rol      |
|----------|----------|
| 0        | SCOUT    |
| 1        | GATHER   |
| 2        | BUILDER  |
| 3        | CARE     |

Her rolün ayrı beyni vardır.

Genome = 4 ayrı LinearBrain ağırlık matrisi.

---

# 6. Karar Mekanizması

## Brain Tipi

Linear skorlayıcı:
score(action) = Σ (weight_i * feature_i)

En yüksek skor seçilir.

## Feature Vector

- Agent fizyoloji normalize edilmiş
- Envanter
- Bilinen kaynak sayıları
- World stock per-capita
- Yapı varlığı (binary)
- Season
- msg_board sinyalleri
- group id
- survival risk (v4+)

FEATURE_DIM dinamik hesaplanır.

---

# 7. Hayatta Kalma Katmanı

## Hard Override (kritik eşik)

- thirst >= CRIT_THIRST → water
- hunger >= CRIT_HUNGER → food
- energy <= CRIT_ENERGY → rest

Bu evrimden bağımsızdır.

## Soft Survival Shaping (v4)

Risk arttıkça:

- water / food / rest skorları çarpanla artırılır
- build / explore / message baskılanır
- risk yüksekse diğer tüm aksiyonlar gate ile küçültülür

Amaç:
Uzun vadeli davranışların kısa vadeli ölüm riskine üstün gelmesini engellemek.

## Warmup + Intrinsic (Güncel)
- İlk `WARMUP_DAYS` boyunca risk cezaları yumuşatılır.
- Erken dönemde gather/explore/socialize/message aksiyonları hafifçe boost edilir.
- **Zorlama yok**: refleks zorlaması kaldırıldı.
- Sosyal doyum düşükse `socialize` skoru hafif artar.
- Dünya stokları hedefin altındaysa `gather` skoru hafif artar.
- `need_*` sinyali yüksekse `message` skoru hafif artar.

## Yerel Tüketim (Yeni)
- `water` ve `food` aksiyonları önce **region_stock**’tan tüketir.
- Bölgesel tüketim daha düşük enerji maliyeti ve biraz daha yüksek fayda sağlar.

---

# 8. Survival Risk Modeli

agent_risk(a) ∈ [0,1]

Bileşenler:

- thirst / 120
- hunger / 120
- düşük energy
- düşük health
- aşırı sıcak/soğuk

Risk:
max-weighted bileşen kombinasyonu.

Fitness içinde ağır ceza alır.

---

# 9. Eylemler

Temel:
- water
- food
- rest
- warmth
- shade
- heal

Ekonomik:
- explore
- gather
- craft
- build

Sosyal:
- socialize
- message

---

# 10. Ekonomi Akışı

## explore
- Bilgi üretir (known_* artar)
- Yaralanma riski var
- msg_board found_* sinyali üretir

## gather
- Bilinen kaynaklara göre üretim
- Fazla stok world.stock'a bağışlanır
- msg_board need_* yönlendirme etkiler

## craft
- Tool üretir
- Fazla materyali communal pool'a atabilir

## build
- Sırasıyla:
  1. communal_fire
  2. communal_shelter
  3. communal_storage

### Not (Güncel Denge)
- Build maliyetleri gerçekçiliği koruyacak şekilde biraz düşürüldü.
- Gather bağış eşiği azaltıldı; communal stok daha hızlı birikiyor.

---

# 11. Evrim Sistemi

Parametreler:

- GENERATIONS
- POP_SIZE
- ELITE_K
- mutation rate
- crossover

Süreç:

1. Popülasyon rastgele başlatılır
2. Her beyin evaluate edilir
3. En iyi ELITE_K korunur
4. Crossover + mutation ile yeni jenerasyon üretilir
5. Her jenerasyonda champion JSON'a yazılır

---

# 12. Fitness Fonksiyonu (v4)

## Pozitif

- total_alive_days
- gate * tech_score
- gate * role_score
- gate * board_use

## Negatif

- risk_sum (ağır)
- risk_spike_sum (çok ağır)
- collapse_events
- extinction
- heal_spam

Gate = max(GATE_MIN, 1 - avg_risk_over_run)

Risk yüksekse:
teknoloji ve rol getirileri azalır.

---

# 13. Log Dosyaları

## evo_evolution_log.jsonl
Her jenerasyon:
- best_fitness
- best_summary
- elite fitness listesi

## champion_run.jsonl
Her agent step kaydı:
- agent_state
- world_state
- action
- brain_input
- brain_scores

Ayrıca day_summary satırları içerir.

## messages_log.jsonl
Sadece message aksiyonları.

---

# 14. Kritik Sistem Davranışları

- Stok bozulması:
  - Depo yoksa yüksek decay
  - Depo varsa düşük decay

- Season:
  75 gün per season

- Collapse detection:
  Eğer alive düşüşü %25 üzerindeyse collapse event

---

# 15. Devralacak Kişi İçin Önemli Notlar

1. Risk katsayıları fitness davranışını dramatik değiştirir.
2. Gather > explore oranı uzun vadede kritik.
3. World.nodes sistemi yoksa kaynak sonsuzmuş gibi davranabilir.
4. Gate mekanizması çok agresif olursa teknoloji hiç gelişmez.
5. Hard override kaldırılırsa sistem hızla çöker.
6. Role_score sadece evrim baskısıdır; doğrudan ödül değildir.

---

# 16. Bilinen Sorunlar

- Kaynak düğüm tüketim sistemi sınırlı.
- Uzun vadede enerji sıfıra yakın ama ölüm yok durumları oluşabiliyor.
- Mesaj sistemi sinyal temelli; semantik koordinasyon sınırlı.
- Builder role bazen gather’a kayabiliyor.

---

# 17. Geliştirme Alanları

- World.nodes depletion modeli
- Reproduction mekanizması
- Gerçek reward shaping yerine hierarchical policy
- Dynamic role reassignment
- Memory persistence across days
- Risk-based dynamic exploration rate

---

# 18. Çalıştırma
python evo_simCv5.py

Bu:
1. evolve()
2. run_champion()

sırasıyla çalıştırır.

---

Bu dokümanla projeyi devralan kişi:

- Mimarinin mantığını
- Evrim sürecini
- Risk sistemini
- Fitness baskısını
- Log yapısını
- Rol sistemini

tam olarak anlayarak geliştirmeye devam edebilir.

---


---

# İlerleme Günlüğü Notu
- Bu dokümandaki tur bazlı ilerleme kayıtları `progress.md` dosyasına taşındı.
- `#19`-`#43` arası tüm tarihsel sonuçlar ve ara raporlar için `progress.md`yi kullan.
- Bu dosya (`agent.md`) kanonik teknik devir + güncel plan referansıdır.

# 44. Kanonik Devir Paketi (Tek Başına Devam İçin)
Bu bölüm, bu dosyadan projeyi **tek başına ve hatasız şekilde** devralmak için hazırlanmış güncel referanstır.
Önceki bölümler tarihçe niteliğindedir; **çelişki durumunda bu bölüm önceliklidir**.

## A) Güncel gerçek durum (son doğrulanmış)
- Ana dosya: `evo_simCv5.py`
- Varsayılan çalışma modu: `RUN_MODE="champion_only"`
- Objective: 200 gün sürdürülebilir yaşam (`SURVIVAL_TARGET_DAY=200`)
- Son tam tur sonucu:
  - Eğitim global-best: `fitness=2588.5406`, `days_ran=140`, `final_alive=46/200`, `built=1/1/1`
  - Champion run (220 gün): `final_alive=5/200`, `alive_day_200=5`, `alive_day_220=5`, extinction yok

## B) Aktif mekanikler (kodda açık)
1. Yağmur mekaniği:
- Sezon bazlı olasılıkla yağmur olur, region/world su stokları yenilenir.
- Loglarda `rain_today` tutulur.

2. Hayvan + avlanma:
- Region’larda `animals` stoğu var, günlük yenilenir (cap ile).
- `gather->food` içinde food yoksa animals tüketilerek food üretilir.
- Maliyet/yield, mevcut gather-food ile eşdeğer tutulmuştur (fitness dengesini bozmaz).

3. 200 gün objective:
- Fitness ana ekseni: `alive_at_target` + `alive_auc_ratio` + normalize risk + dieoff cezası.
- Eski “35 gün zorlaması” devre dışıdır.

4. Çoklu-seed değerlendirme:
- Evrim seçiminde `EVAL_MULTI_SEED_K=3` seed ortalaması kullanılır.

5. Consume-priority + geç faz bağış yumuşatma:
- `day>=20` sonrası erişilebilir food/water varsa tüketim öne çekilir.
- Geç fazda food/water reserve tutulumu artırılır, bağış oranı düşer.

6. Resource-hold:
- Build kapanışına yakınken craft/explore baskılanır, build biası artırılır.

## C) Güncel kritik parametreler (devralan AI için hızlı kontrol listesi)
- `SURVIVAL_TARGET_DAY=200`
- `EVAL_DAYS=140`, `CHAMPION_RUN_DAYS=220`, `EVAL_MULTI_SEED_K=3`
- `ENFORCE_MIN_SURVIVAL_DAYS=False`
- `CONSUME_PRIORITY_DAY=20`, `LATE_PHASE_DAY=25`
- `DONATE_EXCESS_FRACTION=0.50`, `LATE_DONATE_EXCESS_FRACTION=0.30`
- `LATE_KEEP_FOOD_BONUS=2`, `LATE_KEEP_WATER_BONUS=2`
- `RESOURCE_HOLD_MISSING_TH=0.20`, `RESOURCE_HOLD_BUILD_BONUS=0.30`, `RESOURCE_HOLD_CRAFT_SUPPRESS=0.65`
- `REGION_ANIMAL_BASE=90`, `REGION_ANIMAL_CAP=220`

## D) Bilinen açık riskler (hala çözülmedi)
1. `heal_spam` yüksek kalabiliyor (bazı iyi champion’larda dahi yüzler seviyesi).
2. Seedler arası varyans hâlâ potansiyel risk; 1 seedde iyi görünen çözüm başka seedde düşebilir.
3. Uzun koşuda food/water son günlerde tekrar dip yapabiliyor; sürdürülebilirlik kırılganlığı var.

## E) Gelecek planı (öncelik sırası, doğrudan uygulanabilir)
1. Stabilite doğrulama:
- Aynı champion ile seed seti (`7,17,27,37,47`) çalıştır.
- Raporla: `alive_day_200`, `final_alive`, `days_ran`, `built`, medyan/min.

2. Heal-spam stabilizasyonu (minimal değişiklik):
- Heal biasını sadece düşük health bandında aktif bırak (`health<65` gibi).
- `health>=80` bölgesinde heal’i daha sert baskıla.
- Fitnessa yeni terim eklemeden davranış katmanında çöz.

3. Build sürdürülebilir kapanış:
- Shelter/storage eşiğine yaklaşınca builder rolü için kısa süreli gather-wood/stone yönlendirmesi artır.
- Build fail spamını azaltmak için readiness<1.0 iken build girişlerini bir kademe daha filtrele.

4. Kaynak kalıcılığı iyileştirme:
- Rain ve animal regen oranlarını küçük adımlarla kalibre et (agresif artırma yapma).
- Amaç: 200 gün sonunda `final_alive` artışı, build korunarak.

## F) Çalıştırma protokolü (devralan AI doğrudan kullansın)
1. Hızlı kontrol:
- `python3 evo_simCv5.py` (RUN_MODE champion_only ise sadece champion run)

2. Tam tur:
- Kodda `RUN_MODE="evolve_then_champion"` yap
- `python3 evo_simCv5.py`

3. Rapor zorunluluğu (her tur sonunda bu dosyaya ekle):
- `global_best_fitness`
- champion `days_ran`, `final_alive`, `alive_day_200`, `built`
- baskın sorun (örn. heal-spam, su kapanışı, build fail)
- sonraki tek net teknik adım

## G) Bu devirde ulaşılan hedef
- Kullanıcı ana hedefi olan “200 gün yaşatma” için pratik kırılım sağlandı:
  - `alive_day_200=5` (0 değil)
  - `days_ran=220` ve extinction yok
- Bundan sonrası optimizasyon hedefi:
  - `alive_day_200` ve `final_alive` değerlerini stabil şekilde yükseltmek.
