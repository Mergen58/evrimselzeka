import json
import re
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.multioutput import MultiOutputClassifier
from sklearn.linear_model import LogisticRegression
import pandas as pd

# ---- output -> label sözlüğü ----
LABELS = ["water","food","rest","warmth","shade","heal","explore","fear","safe"]

KEYWORDS = {
    "water":  ["su aramalıyım", "susuz", "su"],
    "food":   ["yemek bulmam gerek", "açlık", "yemek"],
    "rest":   ["dinlenmeliyim", "uyumalıyım", "dinlen"],
    "warmth": ["üşüyorum", "ısınmalıyım", "soğuk"],
    "shade":  ["gölgeye", "çok sıcak", "gölge"],
    "heal":   ["iyileşmeliyim", "zayıf hissediyorum", "iyileş"],
    "explore":["incelemeliyim", "etraflı", "etrafı", "incele"],
    "fear":   ["korkuyorum", "dikkatli olmalıyım", "kork"],
    "safe":   ["güvende hissediyorum", "güvende", "rahat"]
}

def text_to_labels(output_text: str):
    t = output_text.lower()
    y = {lab:0 for lab in LABELS}
    for lab, kws in KEYWORDS.items():
        for kw in kws:
            if kw in t:
                y[lab] = 1
                break
    return y

def parse_input(inp: str):
    # enerji:13 açlık:0 susuzluk:94 sıcaklık:6 sağlık:87 çevre:taşlık
    def grab(key):
        m = re.search(rf"{key}:(-?\d+)", inp)
        return int(m.group(1)) if m else None

    env_m = re.search(r"çevre:([^\s]+)", inp)
    env = env_m.group(1) if env_m else "bilinmeyen"

    return {
        "energy": grab("enerji"),
        "hunger": grab("açlık"),
        "thirst": grab("susuzluk"),
        "temperature": grab("sıcaklık"),
        "health": grab("sağlık"),
        "environment": env
    }

def load_dataset(path="primitive_dataset.jsonl"):
    rows = []
    ys = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = json.loads(line)
            rows.append(parse_input(s["input"]))
            ys.append(text_to_labels(s["output"]))
    X = pd.DataFrame(rows)
    Y = pd.DataFrame(ys)[LABELS]
    return X, Y

if __name__ == "__main__":
    X, Y = load_dataset("primitive_dataset.jsonl")

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42
    )

    pre = ColumnTransformer(
        transformers=[
            ("env", OneHotEncoder(handle_unknown="ignore"), ["environment"]),
            ("num", "passthrough", ["energy","hunger","thirst","temperature","health"])
        ]
    )

    clf = MultiOutputClassifier(
        LogisticRegression(max_iter=2000, solver="lbfgs")
    )

    model = Pipeline([
        ("preprocess", pre),
        ("clf", clf)
    ])

    model.fit(X_train, Y_train)

    score = model.score(X_test, Y_test)  # exact match (tüm etiketler aynı mı)
    print(f"✅ Exact-match skor: {score:.2f}")

    joblib.dump(model, "numeric_brain.pkl")
    print("💾 Kaydedildi: numeric_brain.pkl")
