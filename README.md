# Tableau de bord des deux hôtels

## Contenu
- `app.py` : application Streamlit (indicateurs, graphiques et estimation du risque d'annulation).
- `reservations_hotels.csv` : données utilisées par le notebook.
- `requirements.txt` : bibliothèques nécessaires.

## Lancer l'application
Dans un terminal :
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Publication sur Streamlit Community Cloud
1. Créez un dépôt GitHub.
2. Ajoutez `app.py`, `requirements.txt` et `reservations_hotels.csv` à la racine du dépôt.
3. Sur https://share.streamlit.io, connectez GitHub et choisissez le dépôt.
4. Sélectionnez `app.py` comme fichier principal, puis déployez.

## Méthode
Les indicateurs reprennent les définitions inscrites dans le notebook fourni.
Le modèle de démonstration utilise les variables disponibles au moment de la réservation et exclut `statut_final`, `chambre_changee`, `annulee`, `reservation`, `date_arrivee` et `ca`.

Important : le modèle de l'application est réentraîné sur tout l'historique nettoyé pour illustrer une estimation sur une nouvelle réservation. L'évaluation académique doit rester celle du notebook, avec le découpage chronologique demandé par l'enseignant.
