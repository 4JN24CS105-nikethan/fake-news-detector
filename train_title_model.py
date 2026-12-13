import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

fake = pd.read_csv("data/Fake.csv")
true = pd.read_csv("data/True.csv")
fake["label"] = 1
true["label"] = 0
df = pd.concat([fake, true], ignore_index=True)
df["content"] = df["title"].fillna("").astype(str)

X_train, X_test, y_train, y_test = train_test_split(
    df["content"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=False, max_features=30000, ngram_range=(1, 2))),
    ("clf", LogisticRegression(max_iter=1000, C=0.5)),
])
model.fit(X_train, y_train)
print(classification_report(y_test, model.predict(X_test)))
joblib.dump(model, "style_model.joblib")
print("Saved style_model.joblib")