import pandas as pd
from pathlib import Path

def demo_reviews():
    positive = ["Produit excellent et livraison rapide", "Très bonne qualité je recommande",
      "Service client réactif et efficace", "Application simple et pratique",
      "Commande conforme et emballage soigné", "Très satisfait de mon achat",
      "Interface intuitive et agréable", "Produit fiable et facile à utiliser",
      "Livraison ponctuelle et produit impeccable", "Bonne expérience globale"]
    negative = ["Produit décevant et livraison tardive", "Mauvaise qualité je déconseille",
      "Service client lent et inefficace", "Application compliquée et lente",
      "Commande incomplète et emballage abîmé", "Très déçu de mon achat",
      "Interface confuse et désagréable", "Produit fragile et difficile à utiliser",
      "Livraison en retard et produit endommagé", "Expérience très frustrante"]
    return pd.DataFrame([{"review":x,"sentiment":"positif"} for x in positive] +
                        [{"review":x,"sentiment":"negatif"} for x in negative])

def save_dataset(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    demo_reviews().to_csv(path, index=False)
