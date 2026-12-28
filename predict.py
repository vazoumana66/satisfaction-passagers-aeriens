"""Score d'un passager à partir du modèle enregistré."""

import joblib
import pandas as pd

import config
import preprocessing as prep


def charger_modele():
    return joblib.load(config.MODELE)


def predire(passager, artefacts):
    """Renvoie la probabilité de satisfaction, la décision et les variables préparées."""
    df = prep.corriger_saisies(pd.DataFrame([passager]))
    X = artefacts["preparation"].transform(df)
    proba = float(artefacts["modele"].predict_proba(X)[0, 1])
    return {"probabilite": proba, "satisfait": proba >= artefacts["seuil"], "variables": X}
