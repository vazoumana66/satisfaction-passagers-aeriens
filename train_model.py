"""Compare sept modèles, retient le meilleur en validation croisée et l'enregistre.

Usage : python train_model.py
"""

import joblib
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

import config
import preprocessing as prep
import utils


def modeles():
    g = config.GRAINE
    return {
        "Régression logistique": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Arbre de décision": DecisionTreeClassifier(max_depth=8, random_state=g),
        "Forêt aléatoire": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=g),
        "Gradient boosting": GradientBoostingClassifier(random_state=g),
        "XGBoost": XGBClassifier(n_jobs=-1, random_state=g),
        "LightGBM": LGBMClassifier(random_state=g, verbose=-1),
        "CatBoost": CatBoostClassifier(random_state=g, verbose=0, allow_writing_files=False),
    }


def separer():
    df = prep.nettoyer(prep.charger())
    return train_test_split(
        df, prep.cible(df), test_size=config.PART_TEST, random_state=config.GRAINE, stratify=prep.cible(df)
    )


def main():
    df_train, df_test, y_train, y_test = separer()
    preparation = prep.Preparation()
    X_train = preparation.fit_transform(df_train)
    X_test = preparation.transform(df_test)
    print(f"Entraînement : {len(X_train)} passagers · Test : {len(X_test)}")

    plis = StratifiedKFold(config.PLIS, shuffle=True, random_state=config.GRAINE)
    lignes, hors_pli = [], {}
    for nom, modele in modeles().items():
        hors_pli[nom] = cross_val_predict(modele, X_train, y_train, cv=plis, method="predict_proba")[:, 1]
        modele.fit(X_train, y_train)
        proba = modele.predict_proba(X_test)[:, 1]
        lignes.append({
            "Modèle": nom,
            "AUC en validation croisée": roc_auc_score(y_train, hors_pli[nom]),
            **utils.evaluer(y_test, proba),
        })
        print(lignes[-1], flush=True)

    tableau = pd.DataFrame(lignes).sort_values("AUC en validation croisée", ascending=False)
    config.MODELES.mkdir(exist_ok=True)
    tableau.round(6).to_csv(config.COMPARAISON, index=False)

    nom = tableau.iloc[0]["Modèle"]
    final = modeles()[nom].fit(X_train, y_train)
    seuil = utils.seuil_youden(y_train, hors_pli[nom])
    joblib.dump({"nom": nom, "modele": final, "preparation": preparation, "seuil": seuil}, config.MODELE)
    print(f"Modèle retenu : {nom} · seuil {seuil:.3f}")


if __name__ == "__main__":
    main()
