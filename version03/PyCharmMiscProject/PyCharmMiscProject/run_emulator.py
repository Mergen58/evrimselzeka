import random
import joblib

# -------------------------------------------------
# Modeli yükle
# -------------------------------------------------
model = joblib.load("instinct_model.pkl")

# -------------------------------------------------
# Rastgele durum üreten fonksiyon
# -------------------------------------------------
def random_state():
    return {
        "energy": random.randint(0, 100),
        "hunger": random.randint(0, 100),
        "thirst": random.randint(0, 100),
        "temperature": random.randint(-5, 40),
        "health": random.randint(50, 100),
        "environment": random.choice([
            "karanlık","soğuk","sıcak","açık alan","ormanlık","yağmurlu","sessiz","rüzgarlı"
        ])
    }

# -------------------------------------------------
# Tek bir tahmin
# -------------------------------------------------
def predict_action(state):
    input_text = (
        f"enerji:{state['energy']} açlık:{state['hunger']} susuzluk:{state['thirst']} "
        f"sıcaklık:{state['temperature']} sağlık:{state['health']} çevre:{state['environment']}"
    )
    return model.predict([input_text])[0]

# -------------------------------------------------
# Simülasyon döngüsü
# -------------------------------------------------
for day in range(1, 11):  # 10 tur için örnek
    state = random_state()
    reaction = predict_action(state)
    print(f"\n🌅 Gün {day}")
    print(f"Durum: {state}")
    print(f"Model tepkisi: {reaction}")
