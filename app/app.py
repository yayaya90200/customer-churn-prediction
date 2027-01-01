import pandas as pd
import numpy as np
import streamlit as st
import joblib
from pathlib import Path

# Charger le modèle
BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "churn_model.pkl"

model_package = joblib.load(MODEL_PATH)

model = model_package["model"]
encoder = model_package["encoder"]

numeric_columns = model_package["numeric_columns"]
categorical_columns = model_package["categorical_columns"]

# Titre
st.title("Prédiction du Customer Churn")

st.write("Renseignez les informations du client.")

# Formulaire
with st.form("customer_form"):

    customer_data = {}

    st.subheader("Informations numériques")

    for col in numeric_columns:

        if col == "SeniorCitizen":
            customer_data[col] = st.selectbox(
                col,
                [0, 1]
            )

        elif col == "tenure":
            customer_data[col] = st.number_input(
                "Ancienneté (mois)",
                min_value=0,
                max_value=72,
                value=12
            )

        elif col == "MonthlyCharges":
            customer_data[col] = st.number_input(
                col,
                min_value=0.0,
                value=50.0
            )

        elif col == "TotalCharges":
            customer_data[col] = st.number_input(
                col,
                min_value=0.0,
                value=500.0
            )

    st.subheader("Informations catégorielles")

    for col, categories in zip(
        categorical_columns,
        encoder.categories_
    ):
        customer_data[col] = st.selectbox(
            col,
            list(categories)
        )

    submitted = st.form_submit_button("Valider")

if submitted:

    # 1. Récupérer les variables numériques
    numeric_data = pd.DataFrame(
        [[customer_data[col] for col in numeric_columns]],
        columns=numeric_columns
    )

    # 2. Récupérer les variables catégorielles
    categorical_data = pd.DataFrame(
        [[customer_data[col] for col in categorical_columns]],
        columns=categorical_columns
    )

    # 3. Encoder les variables catégorielles
    encoded_data = encoder.transform(categorical_data)

    # 4. Convertir en tableau NumPy
    if hasattr(encoded_data, "toarray"):
        encoded_data = encoded_data.toarray()

    # 5. Fusionner les variables numériques et encodées
    customer_final = np.hstack([
        numeric_data.to_numpy(),
        encoded_data
    ])

    # 6. Faire la prédiction
    prediction = model.predict(customer_final)[0]

    # 7. Calculer la probabilité de départ
    class_index = list(model.classes_).index("Yes")

    probability = model.predict_proba(customer_final)[0, class_index]

    # 8. Afficher le résultat
    st.subheader("Résultat de la prédiction")

    if prediction == "Yes":
        st.error("Ce client risque de quitter l'entreprise.")
    else:
        st.success("Ce client ne devrait pas quitter l'entreprise.")

    st.metric(
        "Probabilité estimée de départ",
        f"{probability:.2%}"
    )