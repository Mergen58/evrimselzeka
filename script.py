import json
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

# ---------------------------------------------
# Veri yükleme
# ---------------------------------------------
def load_dataset(path="primitive_dataset.jsonl"):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            sample = json.loads(line.strip())
            data.append(sample)
    return data

# ---------------------------------------------
# Model eğitimi
# ---------------------------------------------
def train_model(dataset):
    X = [item["input"] for item in dataset]
    y = [item["output"] for item in dataset]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = make_pipeline(CountVectorizer(), DecisionTreeClassifier(max_depth=8, random_state=42))
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"✅ Test doğruluğu: {acc:.2f}")
    return model

# ---------------------------------------------
# Ana akış
# ---------------------------------------------
if __name__ == "__main__":
    data = load_dataset("primitive_dataset.jsonl")
    model = train_model(data)
    joblib.dump(model, "instinct_model.pkl")
    print("💾 Model 'instinct_model.pkl' olarak kaydedildi.")
