import random
import json


# -------------------------------------------------
# 1️⃣ Olası çevresel değer aralıkları
# -------------------------------------------------
def random_state():
    return {
        "energy": random.randint(0, 100),
        "hunger": random.randint(0, 100),
        "thirst": random.randint(0, 100),
        "temperature": random.randint(-5, 40),
        "health": random.randint(50, 100),
        "environment": random.choice([
            "karanlık", "aydınlık", "soğuk", "sıcak",
            "sessiz", "rüzgarlı", "yağmurlu", "açık alan", "ormanlık", "taşlık"
        ])
    }


# -------------------------------------------------
# 2️⃣ İçgüdüsel kural tabanlı cevap üretici
# -------------------------------------------------
def instinctive_response(state):
    """Durumdan ilkel tepki üretir"""
    e, h, t, temp, health = state["energy"], state["hunger"], state["thirst"], state["temperature"], state["health"]
    env = state["environment"]

    responses = []

    # Açlık ve susuzluk
    if h > 70:
        responses.append("yemek bulmam gerek")
    if t > 70:
        responses.append("su aramalıyım")

    # Enerji azsa
    if e < 30:
        responses.append("dinlenmeliyim")

    # Sıcaklık ve ortam
    if temp < 10:
        responses.append("üşüyorum ısınmalıyım")
    elif temp > 35:
        responses.append("çok sıcak gölgeye gitmeliyim")

    # Sağlık düşükse
    if health < 70:
        responses.append("kendimi zayıf hissediyorum iyileşmeliyim")

    # Ortam etkisi
    if env in ["karanlık", "ormanlık"] and random.random() < 0.3:
        responses.append("biraz korkuyorum dikkatli olmalıyım")
    if env in ["aydınlık", "açık alan"] and random.random() < 0.3:
        responses.append("burada güvende hissediyorum")

    # Hiçbiri tetiklenmediyse
    if not responses:
        responses.append("her şey normal görünüyor etrafı incelemeliyim")

    return ", ".join(responses)


# -------------------------------------------------
# 3️⃣ Eğitim verisi üretimi
# -------------------------------------------------
def generate_dataset(n=1000, save_path="primitive_dataset.jsonl"):
    dataset = []
    for _ in range(n):
        state = random_state()
        response = instinctive_response(state)

        input_text = (
            f"enerji:{state['energy']} açlık:{state['hunger']} susuzluk:{state['thirst']} "
            f"sıcaklık:{state['temperature']} sağlık:{state['health']} çevre:{state['environment']}"
        )

        dataset.append({"input": input_text, "output": response})

    with open(save_path, "w", encoding="utf-8") as f:
        for item in dataset:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"{n} adet örnek üretildi ve '{save_path}' dosyasına kaydedildi.")
    return dataset


# -------------------------------------------------
# 4️⃣ Test
# -------------------------------------------------
if __name__ == "__main__":
    data = generate_dataset(20)
    for i, d in enumerate(data[:5]):
        print(f"\n[{i+1}] Girdi  → {d['input']}")
        print(f"     Çıktı → {d['output']}")