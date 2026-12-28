"""Chemins, variables et paramètres du projet."""

from pathlib import Path

RACINE = Path(__file__).resolve().parent
DONNEES = RACINE / "data" / "dataset.xlsx"
FEUILLE = "Data"
MODELES = RACINE / "models"
MODELE = MODELES / "modele.pkl"
COMPARAISON = MODELES / "comparaison.csv"

CIBLE = "satisfaction"
CLASSE_POSITIVE = "satisfied"
IDENTIFIANTES = ["Numero", "id"]

# Modalités valides : toute autre saisie est traitée comme manquante.
MODALITES = {
    "Gender": ["Male", "Female"],
    "Customer Type": ["Loyal Customer", "disloyal Customer"],
    "Type of Travel": ["Business travel", "Personal Travel"],
    "Class": ["Business", "Eco", "Eco Plus"],
}
CATEGORIELLES = list(MODALITES)

# Notes de 1 à 5 ; 0 signifie « non noté ».
NOTES = [
    "Inflight wifi service",
    "Departure/Arrival time convenient",
    "Ease of Online booking",
    "Gate location",
    "Food and drink",
    "Online boarding",
    "Seat comfort",
    "Inflight entertainment",
    "On-board service",
    "Leg room service",
    "Baggage handling",
    "Checkin service",
    "Inflight service",
    "Cleanliness",
]
CONTINUES = ["Flight Distance", "Departure Delay in Minutes", "Arrival Delay in Minutes"]
NUMERIQUES = ["Age"] + CONTINUES + NOTES

LIBELLES = {
    "Gender": "Sexe",
    "Customer Type": "Type de client",
    "Type of Travel": "Motif du voyage",
    "Class": "Classe",
    "Age": "Âge",
    "Flight Distance": "Distance du vol",
    "Departure Delay in Minutes": "Retard au départ",
    "Arrival Delay in Minutes": "Retard à l'arrivée",
    "Inflight wifi service": "Wifi à bord",
    "Departure/Arrival time convenient": "Horaires",
    "Ease of Online booking": "Réservation en ligne",
    "Gate location": "Porte d'embarquement",
    "Food and drink": "Restauration",
    "Online boarding": "Embarquement en ligne",
    "Seat comfort": "Confort du siège",
    "Inflight entertainment": "Divertissement",
    "On-board service": "Service à bord",
    "Leg room service": "Espace pour les jambes",
    "Baggage handling": "Bagages",
    "Checkin service": "Enregistrement",
    "Inflight service": "Service en vol",
    "Cleanliness": "Propreté",
}

GRAINE = 42
PART_TEST = 0.25
PLIS = 5
