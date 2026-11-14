# Customer Reviews — Sentiment Analysis
Pipeline NLP en français : nettoyage du texte, vectorisation TF-IDF, classification par régression logistique et évaluation.

## Lancement
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m src.train
```
Le corpus est synthétique et volontairement réduit. Les scores servent uniquement à vérifier le fonctionnement du pipeline, pas à revendiquer une performance réelle.
