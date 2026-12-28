"""Application de simulation : satisfaction d'un passager.

Lancement : streamlit run app.py
"""

import shap
import streamlit as st

import config
import figures
import predict

st.set_page_config(page_title="Satisfaction des passagers", layout="wide")

TRADUCTIONS = {
    "Female": "Femme", "Male": "Homme",
    "Loyal Customer": "Fidèle", "disloyal Customer": "Occasionnel",
    "Business travel": "Affaires", "Personal Travel": "Personnel",
}


@st.cache_resource
def charger():
    artefacts = predict.charger_modele()
    return artefacts, shap.TreeExplainer(artefacts["modele"])


def choix(colonne):
    return st.selectbox(
        config.LIBELLES[colonne], config.MODALITES[colonne], format_func=lambda v: TRADUCTIONS.get(v, v)
    )


artefacts, explicateur = charger()

st.title("Satisfaction des passagers aériens")
st.caption("Décrivez un passager et son vol pour estimer sa satisfaction.")

saisie = {}
gauche, droite = st.columns([1.15, 1], gap="large")

with gauche:
    a, b = st.columns(2)
    with a:
        saisie["Type of Travel"] = choix("Type of Travel")
        saisie["Class"] = choix("Class")
        saisie["Flight Distance"] = st.number_input("Distance du vol", 30, 5000, 850)
        saisie["Departure Delay in Minutes"] = st.number_input("Retard au départ (min)", 0, 1600, 0)
    with b:
        saisie["Customer Type"] = choix("Customer Type")
        saisie["Gender"] = choix("Gender")
        saisie["Age"] = st.number_input("Âge", 7, 85, 40)
        saisie["Arrival Delay in Minutes"] = st.number_input("Retard à l'arrivée (min)", 0, 1600, 0)
    st.markdown("**Notes données aux services** (1 à 5)")
    colonnes = st.columns(3)
    for i, note in enumerate(config.NOTES):
        with colonnes[i % 3]:
            saisie[note] = st.slider(config.LIBELLES[note], 1, 5, 3)

resultat = predict.predire(saisie, artefacts)

with droite:
    proba = resultat["probabilite"]
    texte = "moins de 1 %" if proba < 0.01 else "plus de 99 %" if proba > 0.99 else f"{proba:.0%}".replace("%", " %")
    c1, c2 = st.columns(2)
    c1.metric("Probabilité de satisfaction", texte)
    c2.metric("Prédiction", "Satisfait" if resultat["satisfait"] else "Insatisfait")
    st.progress(proba)
    st.markdown("**Ce qui pèse le plus**")
    X = resultat["variables"]
    st.pyplot(figures.contributions_passager(explicateur.shap_values(X), X.columns))
    st.caption("En vert, ce qui augmente la satisfaction prédite. En ocre, ce qui la réduit.")
    st.caption("« Insatisfait » regroupe les passagers neutres et insatisfaits, comme dans l'enquête.")
