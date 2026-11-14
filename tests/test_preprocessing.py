import pandas as pd
from src.preprocessing import clean_text, prepare_reviews

def test_clean_text():
    assert clean_text("SUPER !!! Livraison rapide.") == "super livraison rapide"

def test_deduplication():
    df = pd.DataFrame({"review":["Très bon produit","Très bon produit"],"sentiment":["positif","positif"]})
    assert len(prepare_reviews(df)) == 1
