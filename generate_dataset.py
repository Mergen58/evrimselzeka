import json
import random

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

def instinctive_response(state):
    e,h,t,temp,health = state["energy"], state["hunger"], state["thirst"], state["temperature"], state["health"]
    env = state["environment"]
    responses = []
    if h > 70: responses.append("yemek bulmam gerek")
    if t > 70: responses.append("su aramalıyım")
    if e < 30: responses.append("dinlenmeliyim")
    if temp < 10: responses.append("üşüyorum ısınmalıyım")
    if temp > 35: responses.append("çok sıcak gölgeye gitmeliyim")
    if health < 70: responses.append("kendimi zayıf hissediyorum iyileşmeliyim")
    if env in ["karanlık","ormanlık"] and random.random() < 0.3: responses.append("biraz korkuyorum dikkatli olmalıyım")
    if env in ["aydınlık","açık alan"] and random.random() < 0.3: responses.append("burada güvende hissediyorum")
    if not responses: responses.append("her şey normal görünüyor etrafı incelemeliyim")
    return ", ".join(responses)

def generate_dataset(n=200, save_path="primitive_dataset.jsonl"):
    with open(save_path, "w", encoding="utf-8") as f:
        for _ in range(n):
            s = random_state()
            inp = f"enerji:{s['energy']} açlık:{s['hunger']} susuzluk:{s['thirst']} sıcaklık:{s['temperature']} sağlık:{s['health']} çevre:{s['environment']}"
            out = instinctive_response(s)
            f.write(json.dumps({"input":inp,"output":out}, ensure_ascii=False)+"\n")
    print(f"{n} örnek '{save_path}' dosyasına yazıldı.")

if __name__ == "__main__":
    generate_dataset()
