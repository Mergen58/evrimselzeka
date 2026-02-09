import json
import random
import re
from collections import Counter, defaultdict
from datetime import datetime

import joblib

# -----------------------------
# Ayarlar
# -----------------------------
MODEL_PATH = "instinct_model.pkl"
OUT_LOG_PATH = "sim_log.jsonl"
DAYS = 300  # kaç adım loglayacağız?

# Analiz için anahtar kelimeler (istersen genişlet)
KEYWORDS = {
    "water": ["su", "susuz", "iç", "içmeliyim", "su aramalıyım"],
    "food": ["yemek", "aç", "açlık", "ye", "yemeliyim"],
    "rest": ["dinlen", "uyku", "yorgun", "uzan"],
    "warmth": ["üşü", "ısın", "soğuk"],
    "shade": ["gölge", "sıcak"],
    "fear": ["kork", "dikkatli", "tehlike"],
    "explore": ["incele", "bak", "ara", "keşfet"],
    "safe": ["güvende", "rahat"]
}

# Basit tokenize (Türkçe için yeterli bir ilk yaklaşım)
TOKEN_RE = re.compile(r"[a-zA-ZçğıöşüÇĞİÖŞÜ]+", re.UNICODE)


def random_state():
    return {
        "energy": random.randint(0, 100),
        "hunger": random.randint(0, 100),
        "thirst": random.randint(0, 100),
        "temperature": random.randint(-5, 40),
        "health": random.randint(50, 100),
        "environment": random.choice([
            "karanlık", "soğuk", "sıcak", "açık alan", "ormanlık",
            "yağmurlu", "sessiz", "rüzgarlı", "taşlık", "loş"
        ])
    }


def state_to_input(state: dict) -> str:
    return (
        f"enerji:{state['energy']} açlık:{state['hunger']} susuzluk:{state['thirst']} "
        f"sıcaklık:{state['temperature']} sağlık:{state['health']} çevre:{state['environment']}"
    )


def tokenize(text: str):
    return [t.lower() for t in TOKEN_RE.findall(text)]


def keyword_hits(text: str):
    text_l = text.lower()
    hits = {}
    for group, words in KEYWORDS.items():
        hits[group] = 0
        for w in words:
            if w in text_l:
                hits[group] += 1
    return hits


def run_and_log(model, days=DAYS, out_path=OUT_LOG_PATH):
    with open(out_path, "w", encoding="utf-8") as f:
        for day in range(1, days + 1):
            state = random_state()
            inp = state_to_input(state)
            out = model.predict([inp])[0]

            record = {
                "ts": datetime.utcnow().isoformat() + "Z",
                "day": day,
                "state": state,
                "input": inp,
                "output": out
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"✅ {days} adım loglandı → {out_path}")


def analyze_log(path=OUT_LOG_PATH, top_n=25):
    outputs = []
    states = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            outputs.append(rec["output"])
            states.append(rec["state"])

    # 1) Kelime frekansı
    word_counter = Counter()
    for o in outputs:
        word_counter.update(tokenize(o))

    # 2) Anahtar-kategori sayımları
    group_counts = Counter()
    per_day_groups = []  # zaman serisi gibi bakmak istersen
    for o in outputs:
        hits = keyword_hits(o)
        per_day_groups.append(hits)
        for g, c in hits.items():
            if c > 0:
                group_counts[g] += 1

    # 3) Durum → tepki ilişkisini kaba gözlem: örn. thirst yüksekken "water" tepkisi geliyor mu?
    # Basit bir oran hesabı:
    def rate_when(condition_fn, group_name):
        total = 0
        triggered = 0
        for st, out in zip(states, outputs):
            if condition_fn(st):
                total += 1
                if keyword_hits(out).get(group_name, 0) > 0:
                    triggered += 1
        return (triggered / total) if total else 0.0, total

    water_rate_hi_thirst, n_hi_thirst = rate_when(lambda s: s["thirst"] >= 70, "water")
    food_rate_hi_hunger, n_hi_hunger = rate_when(lambda s: s["hunger"] >= 70, "food")
    rest_rate_lo_energy, n_lo_energy = rate_when(lambda s: s["energy"] <= 30, "rest")
    warmth_rate_cold, n_cold = rate_when(lambda s: s["temperature"] <= 10, "warmth")

    print("\n====================")
    print("📊 DAVRANIŞ ÖZETİ")
    print("====================")

    print("\n🔤 En sık kelimeler:")
    for w, c in word_counter.most_common(top_n):
        print(f"  {w:>12}  {c}")

    print("\n🏷️ Kategori (anahtar kelime) görülme sayısı (kaç adımda en az 1 kez geçti):")
    for g, c in group_counts.most_common():
        print(f"  {g:>8}  {c}/{len(outputs)}")

    print("\n🔗 Durum→Tepki oranları (kaba tutarlılık testi):")
    print(f"  Susuzluk>=70 iken 'water' tepkisi oranı:  {water_rate_hi_thirst:.2%}  (n={n_hi_thirst})")
    print(f"  Açlık>=70 iken 'food' tepkisi oranı:      {food_rate_hi_hunger:.2%}  (n={n_hi_hunger})")
    print(f"  Enerji<=30 iken 'rest' tepkisi oranı:     {rest_rate_lo_energy:.2%}  (n={n_lo_energy})")
    print(f"  Sıcaklık<=10 iken 'warmth' tepkisi oranı: {warmth_rate_cold:.2%}  (n={n_cold})")

    print("\n✅ Analiz bitti. İstersen log dosyasını açıp (sim_log.jsonl) tek tek günleri inceleyebilirsin.")


if __name__ == "__main__":
    model = joblib.load(MODEL_PATH)
    run_and_log(model, days=DAYS, out_path=OUT_LOG_PATH)
    analyze_log(OUT_LOG_PATH, top_n=25)
