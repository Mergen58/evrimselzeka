import random, json
from datetime import datetime
import joblib
import pandas as pd  # ✅ EKLE

model = joblib.load("numeric_brain.pkl")

LABELS = ["water","food","rest","warmth","shade","heal","explore","fear","safe"]

def random_state():
    return {
        "energy": random.randint(0, 100),
        "hunger": random.randint(0, 100),
        "thirst": random.randint(0, 100),
        "temperature": random.randint(-5, 40),
        "health": random.randint(50, 100),
        "environment": random.choice(["karanlık","soğuk","sıcak","açık alan","ormanlık","yağmurlu","sessiz","rüzgarlı","taşlık","loş"])
    }

def decide_labels(state):
    X = pd.DataFrame([state])          # ✅ dict -> DataFrame
    y = model.predict(X)[0]            # ✅ artık 2D geliyor
    return {lab:int(val) for lab, val in zip(LABELS, y)}

def labels_to_text(labels):
    parts = []
    if labels["water"]: parts.append("su aramalıyım")
    if labels["food"]: parts.append("yemek bulmam gerek")
    if labels["rest"]: parts.append("dinlenmeliyim")
    if labels["warmth"]: parts.append("üşüyorum ısınmalıyım")
    if labels["shade"]: parts.append("çok sıcak gölgeye gitmeliyim")
    if labels["heal"]: parts.append("kendimi zayıf hissediyorum iyileşmeliyim")
    if labels["fear"]: parts.append("biraz korkuyorum dikkatli olmalıyım")
    if labels["safe"]: parts.append("burada güvende hissediyorum")
    if not parts:
        parts.append("etrafı incelemeliyim")
    return ", ".join(parts)

if __name__ == "__main__":
    out_path = "sim_log_numeric.jsonl"
    DAYS = 300

    with open(out_path, "w", encoding="utf-8") as f:
        for day in range(1, DAYS+1):
            st = random_state()
            labs = decide_labels(st)
            out = labels_to_text(labs)
            rec = {
                "ts": datetime.utcnow().isoformat()+"Z",
                "day": day,
                "state": st,
                "labels": labs,
                "output": out
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"✅ Yazıldı: {out_path}")
