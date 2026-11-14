from pathlib import Path
import json
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from src.dataset import save_dataset
from src.preprocessing import prepare_reviews

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT/"data", ROOT/"outputs"

def main():
    save_dataset(DATA/"reviews.csv")
    df = prepare_reviews(pd.read_csv(DATA/"reviews.csv"))
    x_train, x_test, y_train, y_test = train_test_split(
        df.clean_review, df.sentiment, test_size=.3, random_state=42, stratify=df.sentiment)
    model = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1,2))),
                      ("classifier", LogisticRegression(max_iter=1000, random_state=42))])
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    OUT.mkdir(exist_ok=True)
    metrics = {"accuracy": round(float(accuracy_score(y_test,pred)),4),
               "f1_macro": round(float(f1_score(y_test,pred,average="macro")),4),
               "warning": "Corpus synthétique : métriques non généralisables."}
    (OUT/"metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame({"review":x_test.values,"actual":y_test.values,"predicted":pred}).to_csv(OUT/"predictions.csv",index=False)
    joblib.dump(model, OUT/"sentiment_model.joblib")
    print(metrics)

if __name__ == "__main__":
    main()
