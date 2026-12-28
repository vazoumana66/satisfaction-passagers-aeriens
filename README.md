# Satisfaction des passagers aériens

Prédiction de la satisfaction de 103 901 passagers et analyse de ce qui la détermine, avec une application Streamlit.

📄 [Rapport](rapport.pdf) · 📓 [Notebook](notebooks/analyse.ipynb) · 💻 [Application](app.py)

![Application de simulation](images/application.png)

## Résultats

**Le motif du voyage compte plus que la classe : en Business, 72 % des voyageurs d'affaires sont satisfaits, contre 12 % des voyageurs personnels.**

<img src="images/motif_classe.png" width="75%" alt="Part de passagers satisfaits selon la classe et le motif du voyage">

| Modèle | AUC en validation croisée | Exactitude en test |
| --- | --- | --- |
| **CatBoost** | **0,995** | **96,5 %** |
| XGBoost | 0,995 | 96,4 % |
| LightGBM | 0,995 | 96,4 % |
| Forêt aléatoire | 0,993 | 96,2 % |
| Gradient boosting | 0,987 | 94,1 % |
| Arbre de décision | 0,984 | 93,5 % |
| Régression logistique | 0,927 | 87,4 % |

CatBoost repère 98 % des passagers insatisfaits du test.

<img src="images/importance.png" width="75%" alt="Contribution des dix premières variables à la prédiction">

*Contribution moyenne de chaque variable à la prédiction (valeurs SHAP).*

## Démarche

1. Nettoyage des saisies impossibles et des valeurs manquantes
2. Exploration selon le motif du voyage, la classe et les services
3. Comparaison de sept modèles en validation croisée
4. Choix du seuil de décision
5. Interprétation par les valeurs SHAP

## Recommandations

- Faire passer la note du wifi de 3 à 4 : c'est là que la satisfaction bascule
- Simplifier l'embarquement en ligne pour les voyageurs d'affaires
- Étudier à part les voyages personnels, où neuf passagers sur dix sont insatisfaits
- Soigner les clients occasionnels

## Utilisation

```bash
pip install -r requirements.txt
streamlit run app.py
```

Le modèle entraîné est fourni. Pour le recalculer, placer le fichier de données dans [`data/`](data/), puis lancer `python train_model.py`.

## Outils

Python · pandas · scikit-learn · CatBoost · XGBoost · LightGBM · SHAP · Streamlit

## Auteurs

ARRAWO Esse Sidane Yoseph · KANTE Vazoumana · OULOBO Elmas Trésor  
Master 1 Data Science & IA, Université Félix Houphouët-Boigny

Données : [Airline Passenger Satisfaction](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction), Kaggle
