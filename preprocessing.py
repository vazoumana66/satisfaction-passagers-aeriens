"""Chargement, nettoyage et préparation des données."""

import pandas as pd
from sklearn.preprocessing import OneHotEncoder

import config


def charger(chemin=config.DONNEES):
    """Lit la feuille de données en ignorant ses lignes d'en-tête techniques."""
    df = pd.read_excel(chemin, sheet_name=config.FEUILLE, header=2, skiprows=[3])
    df.columns = [str(c).strip() for c in df.columns]
    return df


def nettoyer(df):
    """Retire doublons et lignes sans réponse, et rend manquantes les saisies impossibles."""
    df = df.dropna(subset=[config.CIBLE]).drop_duplicates()
    df = df.drop(columns=config.IDENTIFIANTES, errors="ignore").reset_index(drop=True)
    return corriger_saisies(df)


def corriger_saisies(df):
    df = df.copy()
    for col, valides in config.MODALITES.items():
        df[col] = df[col].where(df[col].isin(valides))
    for col in config.NOTES:
        df[col] = df[col].where(df[col].between(0, 5))
    return df


def cible(df):
    """1 pour un passager satisfait, 0 pour un passager neutre ou insatisfait."""
    return (df[config.CIBLE].astype(str).str.strip() == config.CLASSE_POSITIVE).astype(int)


class Preparation:
    """Imputation, écrêtage et encodage, appris sur l'entraînement uniquement."""

    def fit(self, df):
        self.medianes = df[config.NUMERIQUES].median()
        self.modes = df[config.CATEGORIELLES].mode().iloc[0]
        self.bornes = df[config.CONTINUES].quantile([0.01, 0.99])
        self.encodeur = OneHotEncoder(drop="if_binary", sparse_output=False, handle_unknown="ignore")
        self.encodeur.fit(df[config.CATEGORIELLES].fillna(self.modes))
        return self

    def transform(self, df):
        num = df[config.NUMERIQUES].astype(float).fillna(self.medianes)
        for col in config.CONTINUES:
            num[col] = num[col].clip(*self.bornes[col])
        cat = pd.DataFrame(
            self.encodeur.transform(df[config.CATEGORIELLES].fillna(self.modes)),
            columns=self.encodeur.get_feature_names_out(),
            index=df.index,
        )
        return pd.concat([num, cat], axis=1)

    def fit_transform(self, df):
        return self.fit(df).transform(df)
