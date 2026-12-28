"""Mesures de performance et choix du seuil."""

import numpy as np
from sklearn import metrics


def evaluer(y, proba, seuil=0.5):
    pred = (np.asarray(proba) >= seuil).astype(int)
    return {
        "AUC": metrics.roc_auc_score(y, proba),
        "Exactitude": metrics.accuracy_score(y, pred),
        "Précision": metrics.precision_score(y, pred),
        "Rappel": metrics.recall_score(y, pred),
        "F1": metrics.f1_score(y, pred),
    }


def seuil_youden(y, proba):
    """Seuil qui maximise sensibilité + spécificité - 1."""
    fpr, tpr, seuils = metrics.roc_curve(y, proba)
    return float(seuils[np.argmax(tpr - fpr)])


def seuil_cout(y, proba, cout_manque=2, cout_alerte=1):
    """Seuil de moindre coût.

    cout_manque : un passager insatisfait que le modèle croit satisfait.
    cout_alerte : un passager satisfait signalé à tort.
    """
    y = np.asarray(y)
    seuils = np.linspace(0.01, 0.99, 99)
    couts = [
        cout_manque * ((proba >= s) & (y == 0)).sum() + cout_alerte * ((proba < s) & (y == 1)).sum()
        for s in seuils
    ]
    return float(seuils[int(np.argmin(couts))])
