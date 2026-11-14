import re
import pandas as pd

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"https?://\\S+|www\\.\\S+", " ", text)
    text = re.sub(r"[^a-zàâçéèêëîïôûùüÿñæœ\\s]", " ", text)
    return re.sub(r"\\s+", " ", text).strip()

def prepare_reviews(df):
    if not {"review","sentiment"}.issubset(df.columns):
        raise ValueError("Colonnes requises : review, sentiment")
    data = df.dropna(subset=["review","sentiment"]).copy()
    data["clean_review"] = data["review"].map(clean_text)
    return data[data["clean_review"].str.len() > 0].drop_duplicates("clean_review")
