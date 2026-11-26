import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="Pilotage des hôtels",
    page_icon="🏨",
    layout="wide"
)

st.title("🏨 Tableau de bord — Pilotage des deux hôtels")
st.caption("Indicateurs de gestion et estimation du risque d'annulation")

# -------------------------------------------------------------------
# 1. Chargement des données
# -------------------------------------------------------------------
@st.cache_data
def charger_donnees(fichier):
    return pd.read_csv(fichier)

fichier_local = Path(__file__).parent / "reservations_hotels.csv"

if fichier_local.exists():
    donnees_brutes = charger_donnees(str(fichier_local))
    st.sidebar.success("Fichier de données chargé depuis le projet.")
    remplacer = st.sidebar.checkbox("Importer un autre fichier CSV")
    if remplacer:
        fichier_charge = st.sidebar.file_uploader("Choisir reservations_hotels.csv", type="csv")
        if fichier_charge is not None:
            donnees_brutes = pd.read_csv(fichier_charge)
else:
    fichier_charge = st.sidebar.file_uploader("Importer reservations_hotels.csv", type="csv")
    if fichier_charge is None:
        st.info("Déposez le fichier reservations_hotels.csv dans le même dossier que app.py, ou importez-le ici.")
        st.stop()
    donnees_brutes = pd.read_csv(fichier_charge)

colonnes_requises = [
    "hotel", "annee", "mois", "delai_reservation", "nuits",
    "adultes", "enfants", "segment", "type_client", "client_habitue",
    "annulations_precedentes", "depot", "prix_nuit",
    "demandes_speciales", "annulee"
]
manquantes = [c for c in colonnes_requises if c not in donnees_brutes.columns]
if manquantes:
    st.error("Colonnes absentes du fichier : " + ", ".join(manquantes))
    st.stop()

# -------------------------------------------------------------------
# 2. Nettoyage identique aux décisions du notebook
#    - nuits > 0
#    - adultes > 0
#    - prix_nuit entre 0 et 1 000 inclus
#    Les valeurs manquantes de enfants sont conservées.
# -------------------------------------------------------------------
donnees = donnees_brutes[
    (donnees_brutes["nuits"] > 0)
    & (donnees_brutes["adultes"] > 0)
    & (donnees_brutes["prix_nuit"] >= 0)
    & (donnees_brutes["prix_nuit"] <= 1000)
].copy()

donnees["ca"] = donnees["prix_nuit"] * donnees["nuits"]
donnees["date_mois"] = (
    donnees["annee"].astype(str) + "-"
    + donnees["mois"].astype(int).astype(str).str.zfill(2)
)

# -------------------------------------------------------------------
# 3. Filtres
# -------------------------------------------------------------------
st.sidebar.header("Filtres")
hotels = sorted(donnees["hotel"].dropna().unique().tolist())
choix_hotels = st.sidebar.multiselect("Hôtel", hotels, default=hotels)
annees = sorted(donnees["annee"].dropna().unique().tolist())
choix_annees = st.sidebar.multiselect("Année d'arrivée", annees, default=annees)

filtre = donnees[
    donnees["hotel"].isin(choix_hotels)
    & donnees["annee"].isin(choix_annees)
].copy()

if filtre.empty:
    st.warning("Aucune réservation ne correspond aux filtres sélectionnés.")
    st.stop()

# -------------------------------------------------------------------
# 4. Indicateurs de gestion selon les définitions du notebook
# -------------------------------------------------------------------
st.header("1. Indicateurs de gestion")

def calcul_indicateurs(df):
    nb_reservations = len(df)
    nb_annulees = int(df["annulee"].sum())
    taux_annulation = (nb_annulees / nb_reservations * 100) if nb_reservations else 0

    realisees = df[df["annulee"] == 0]
    annulees = df[df["annulee"] == 1]

    ca_realise = realisees["ca"].sum()
    nuits_vendues = realisees["nuits"].sum()
    prix_moyen = ca_realise / nuits_vendues if nuits_vendues else 0
    ca_annule = annulees["ca"].sum()

    return {
        "Réservations": nb_reservations,
        "Taux d'annulation": taux_annulation,
        "CA réalisé": ca_realise,
        "Nuits vendues": nuits_vendues,
        "Prix moyen par nuit": prix_moyen,
        "CA annulé": ca_annule,
    }

k = calcul_indicateurs(filtre)
c1, c2, c3 = st.columns(3)
c1.metric("Réservations", f"{k['Réservations']:,}".replace(",", " "))
c2.metric("Taux d'annulation", f"{k["Taux d'annulation"]:.2f} %")
c3.metric("Nuits vendues", f"{k['Nuits vendues']:,}".replace(",", " "))

c4, c5, c6 = st.columns(3)
c4.metric("CA réalisé", f"{k['CA réalisé']:,.2f} €".replace(",", " "))
c5.metric("Prix moyen / nuit", f"{k['Prix moyen par nuit']:,.2f} €".replace(",", " "))
c6.metric("CA annulé", f"{k['CA annulé']:,.2f} €".replace(",", " "))

st.subheader("Indicateurs par hôtel")
par_hotel = pd.DataFrame(
    [{"Hôtel": hotel, **calcul_indicateurs(groupe)}
     for hotel, groupe in filtre.groupby("hotel")]
)
st.dataframe(par_hotel.round(2), use_container_width=True, hide_index=True)

# -------------------------------------------------------------------
# 5. CA réalisé mois par mois
# -------------------------------------------------------------------
st.header("2. Évolution du chiffre d'affaires réalisé")
realisees = filtre[filtre["annulee"] == 0]
ca_mensuel = (
    realisees.groupby("date_mois", as_index=True)["ca"]
    .sum()
    .sort_index()
)
if not ca_mensuel.empty:
    st.line_chart(ca_mensuel, y_label="Chiffre d'affaires (€)", x_label="Mois")
else:
    st.info("Aucun chiffre d'affaires réalisé pour cette sélection.")

# -------------------------------------------------------------------
# 6. Analyse des annulations
# -------------------------------------------------------------------
st.header("3. Comprendre les annulations")
gauche, droite = st.columns(2)

with gauche:
    st.subheader("Taux d'annulation selon le segment")
    taux_segment = (filtre.groupby("segment")["annulee"].mean() * 100).sort_values(ascending=False)
    st.bar_chart(taux_segment, y_label="Taux d'annulation (%)")

with droite:
    st.subheader("Taux d'annulation selon le type de dépôt")
    taux_depot = (filtre.groupby("depot")["annulee"].mean() * 100).sort_values(ascending=False)
    st.bar_chart(taux_depot, y_label="Taux d'annulation (%)")

bornes = [-1, 30, 90, 180, 365, np.inf]
etiquettes = ["0–30 jours", "31–90 jours", "91–180 jours", "181–365 jours", "Plus de 365 jours"]
filtre["categorie_delai"] = pd.cut(
    filtre["delai_reservation"], bins=bornes, labels=etiquettes
)
taux_delai = (filtre.groupby("categorie_delai", observed=False)["annulee"].mean() * 100)
st.subheader("Taux d'annulation selon le délai de réservation")
st.bar_chart(taux_delai, y_label="Taux d'annulation (%)")

# -------------------------------------------------------------------
# 7. Outil de prévision
#    Variables connues au moment de la réservation uniquement.
#    On exclut statut_final, chambre_changee, annulee, reservation,
#    date_arrivee et ca.
# -------------------------------------------------------------------
st.header("4. Estimer le risque d'annulation d'une réservation")
st.write(
    "Le modèle est entraîné sur les réservations historiques nettoyées. "
    "Il utilise uniquement des informations disponibles au moment de la réservation."
)

variables_numeriques = [
    "annee", "mois", "delai_reservation", "nuits", "adultes",
    "enfants", "client_habitue", "annulations_precedentes",
    "prix_nuit", "demandes_speciales"
]
variables_categorielles = ["hotel", "segment", "type_client", "depot"]
variables = variables_numeriques + variables_categorielles

@st.cache_resource
def entrainer_modele(df):
    X_modele = df[variables].copy()
    y_modele = df["annulee"].astype(int)

    numerique = Pipeline(steps=[
        ("imputation", SimpleImputer(strategy="median")),
        ("standardisation", StandardScaler())
    ])
    categorielle = Pipeline(steps=[
        ("imputation", SimpleImputer(strategy="most_frequent")),
        ("encodage", OneHotEncoder(handle_unknown="ignore"))
    ])
    preparation = ColumnTransformer(transformers=[
        ("num", numerique, variables_numeriques),
        ("cat", categorielle, variables_categorielles)
    ])
    pipeline = Pipeline(steps=[
        ("preparation", preparation),
        ("modele", LogisticRegression(max_iter=3000, class_weight=None))
    ])
    pipeline.fit(X_modele, y_modele)
    return pipeline

try:
    modele = entrainer_modele(donnees)
except Exception as erreur:
    st.error(f"Impossible d'entraîner le modèle : {erreur}")
    st.stop()

st.caption(
    "Attention : ce modèle est entraîné sur l'ensemble de l'historique disponible. "
    "Son évaluation doit être réalisée séparément dans le notebook avec le découpage chronologique demandé."
)

with st.form("formulaire_reservation"):
    st.subheader("Renseigner une réservation")
    col1, col2, col3 = st.columns(3)

    with col1:
        hotel = st.selectbox("Hôtel", hotels)
        annee = st.number_input("Année d'arrivée", min_value=2015, max_value=2035, value=2026)
        mois = st.selectbox("Mois d'arrivée", list(range(1, 13)), index=5)
        delai = st.number_input("Délai de réservation (jours)", min_value=0, max_value=2000, value=60)
        nuits = st.number_input("Nombre de nuits", min_value=1, max_value=365, value=3)

    with col2:
        adultes = st.number_input("Nombre d'adultes", min_value=1, max_value=50, value=2)
        enfants = st.number_input("Nombre d'enfants", min_value=0, max_value=20, value=0)
        segment = st.selectbox("Segment", sorted(donnees["segment"].dropna().unique()))
        type_client = st.selectbox("Type de client", sorted(donnees["type_client"].dropna().unique()))
        depot = st.selectbox("Type de dépôt", sorted(donnees["depot"].dropna().unique()))

    with col3:
        client_habitue = st.selectbox("Client habituel ?", [0, 1], format_func=lambda x: "Oui" if x == 1 else "Non")
        annulations_precedentes = st.number_input("Annulations précédentes", min_value=0, max_value=50, value=0)
        prix_nuit = st.number_input("Prix par nuit (€)", min_value=0.0, max_value=1000.0, value=100.0, step=5.0)
        demandes_speciales = st.number_input("Nombre de demandes spéciales", min_value=0, max_value=20, value=0)

    seuil = st.slider("Seuil de signalement", min_value=0.05, max_value=0.95, value=0.50, step=0.05)
    lancer = st.form_submit_button("Estimer le risque d'annulation")

if lancer:
    reservation = pd.DataFrame([{
        "annee": int(annee),
        "mois": int(mois),
        "delai_reservation": int(delai),
        "nuits": int(nuits),
        "adultes": int(adultes),
        "enfants": float(enfants),
        "client_habitue": int(client_habitue),
        "annulations_precedentes": int(annulations_precedentes),
        "prix_nuit": float(prix_nuit),
        "demandes_speciales": int(demandes_speciales),
        "hotel": hotel,
        "segment": segment,
        "type_client": type_client,
        "depot": depot
    }])
    probabilite = modele.predict_proba(reservation[variables])[0, 1]
    st.metric("Probabilité estimée d'annulation", f"{probabilite * 100:.1f} %")
    if probabilite >= seuil:
        st.warning("Réservation à surveiller : la probabilité estimée dépasse le seuil choisi.")
    else:
        st.success("Risque estimé inférieur au seuil choisi.")
    st.caption("Cette estimation est une aide à la décision, pas une certitude. Ne l'utilisez pas seule pour décider d'une surréservation.")

with st.expander("Méthode et limites"):
    st.markdown(
        "- Les lignes sont nettoyées selon les décisions du notebook : nuits > 0, adultes > 0 et prix par nuit entre 0 et 1 000 €.\n"
        "- Le CA par réservation est calculé par `prix_nuit × nuits`.\n"
        "- Le CA réalisé et les nuits vendues portent sur `annulee = 0` ; le CA annulé porte sur `annulee = 1`.\n"
        "- La cible `annulee` comprend les réservations annulées et les clients non présentés, conformément au dictionnaire du fichier.\n"
        "- Les indicateurs dépendent des filtres choisis. Le modèle ne prouve pas une relation de cause à effet."
    )
