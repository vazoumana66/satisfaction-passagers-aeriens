"""Figures communes au notebook, au rapport et à l'application."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

import config

VERT, OCRE, GRIS, ENCRE = "#2F6B4F", "#B5652B", "#B9BEC3", "#23282D"
MOTIFS = {"Business travel": "Affaires", "Personal Travel": "Personnel"}
COULEURS = {"Affaires": VERT, "Personnel": OCRE}

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9AA0A6",
    "axes.labelcolor": "#555B61", "xtick.color": "#555B61", "ytick.color": "#555B61",
    "legend.frameon": False, "figure.dpi": 110,
})


def _pct(ax, axe="x"):
    getattr(ax, f"{axe}axis").set_major_formatter(lambda v, _: f"{v:.0f} %")


def taux_par_classe(df, y):
    """Part de passagers satisfaits selon la classe et le motif du voyage."""
    t = (y.groupby([df["Class"], df["Type of Travel"].map(MOTIFS)]).mean() * 100).unstack()
    t = t.loc[["Business", "Eco Plus", "Eco"]]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    pos = np.arange(3)
    for i, motif in enumerate(t):
        x = pos + (i - 0.5) * 0.38
        ax.bar(x, t[motif], 0.35, color=COULEURS[motif], label=motif)
        for a, v in zip(x, t[motif]):
            ax.text(a, v + 1.5, f"{v:.0f} %", ha="center", color=ENCRE)
    ax.set_xticks(pos, t.index)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    ax.legend(title="Motif du voyage", loc="upper right")
    return fig


def taux_par_note(df, y, colonne="Inflight wifi service"):
    """Part de passagers satisfaits selon la note donnée à un service."""
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ok = df[colonne].between(1, 5)
    for code, motif in MOTIFS.items():
        s = y[ok & (df["Type of Travel"] == code)].groupby(df[colonne]).mean() * 100
        ax.plot(s.index, s, color=COULEURS[motif], lw=2.4, marker="o", ms=7, mec="white", label=motif, clip_on=False)
    ax.set_xticks(range(1, 6))
    ax.set_ylim(0, 104)
    ax.set_xlabel(f"Note : {config.LIBELLES[colonne].lower()}")
    ax.set_ylabel("Passagers satisfaits")
    _pct(ax, "y")
    ax.grid(axis="y", color="#ECEEF0")
    ax.legend(title="Motif du voyage", loc="upper left")
    return fig


def courbes_roc(y, probas):
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    teintes = [VERT, OCRE, "#4F7CAC"]
    for (nom, p), c in zip(probas.items(), teintes):
        fpr, tpr, _ = roc_curve(y, p)
        auc = f"{roc_auc_score(y, p):.3f}".replace(".", ",")
        ax.plot(fpr, tpr, color=c, lw=2, label=f"{nom} ({auc})")
    ax.plot([0, 1], [0, 1], color=GRIS, ls="--", lw=1)
    for axe in (ax.xaxis, ax.yaxis):
        axe.set_major_formatter(lambda v, _: f"{v:.1f}".replace(".", ","))
    ax.set_xlabel("Taux de faux positifs")
    ax.set_ylabel("Taux de vrais positifs")
    ax.legend(loc="lower right", fontsize="small")
    return fig


def confusion(y, proba, seuil):
    m = confusion_matrix(y, np.asarray(proba) >= seuil)
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    ax.imshow(m / m.sum(axis=1, keepdims=True), cmap="Greens", vmin=0, vmax=1.3)
    for (i, j), v in np.ndenumerate(m):
        ax.text(j, i, f"{v:,}".replace(",", " "), ha="center", va="center", fontsize="x-large",
                weight="bold", color="white" if i == j else ENCRE)
    noms = ["Insatisfait", "Satisfait"]
    ax.set_xticks([0, 1], noms)
    ax.set_yticks([0, 1], noms)
    ax.set_xlabel("Prédiction")
    ax.set_ylabel("Réponse réelle")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    return fig


def regrouper(contributions, colonnes):
    """Additionne les contributions SHAP des modalités d'une même variable."""
    def variable(c):
        return next((k for k in config.CATEGORIELLES if c.startswith(k + "_")), c)

    s = pd.DataFrame(contributions, columns=[variable(c) for c in colonnes])
    return s.T.groupby(level=0).sum().T


def importance(contributions, colonnes, n=10):
    s = regrouper(contributions, colonnes).abs().mean().sort_values().tail(n)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh([config.LIBELLES[c] for c in s.index], s, color=VERT, height=0.62)
    for i, v in enumerate(s):
        ax.text(v + 0.04, i, f"{v:.1f}".replace(".", ","), va="center", color=ENCRE)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(length=0)
    return fig


def contributions_passager(contributions, colonnes, n=8):
    s = regrouper(np.atleast_2d(contributions), colonnes).iloc[0]
    s = s.reindex(s.abs().sort_values().index).tail(n)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.barh([config.LIBELLES[c] for c in s.index], s, color=[VERT if v > 0 else OCRE for v in s], height=0.62)
    ax.axvline(0, color="#555B61", lw=0.8)
    ax.set_xticks([])
    ax.spines[["bottom", "left"]].set_visible(False)
    ax.tick_params(length=0)
    return fig
