# Customer Churn Prediction

## Présentation du projet

Ce projet consiste à développer un modèle de Machine Learning capable de prédire si un client d'un opérateur téléphonique risque de résilier son abonnement (Churn).

L'objectif est d'identifier les clients susceptibles de partir afin d'aider l'entreprise à mieux comprendre et anticiper le désabonnement de ses clients.

## Technologies utilisées

- **Python** : langage principal.
- **Pandas et NumPy** : manipulation et traitement des données.
- **Matplotlib et Seaborn** : visualisation des données.
- **Scikit-learn** : prétraitement, entraînement et évaluation des modèles.
- **CatBoost** : entraînement et comparaison de modèles.
- **Streamlit** : création de l'application web.
- **Joblib** : sauvegarde et chargement du modèle.

## Structure du projet

customer-churn-prediction/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── churn_model.pkl
│
├── notebooks/
│   └── 01_exploration.ipynb
│
├── README.md
└── requirements.txt


## Méthodologie

1. **Exploration des données** : analyse des variables, des distributions et du taux de désabonnement.
2. **Nettoyage des données** : traitement des valeurs manquantes et vérification des données.
3. **Prétraitement** : séparation des variables numériques et catégorielles, encodage des variables catégorielles.
4. **Séparation des données** : création des ensembles d'entraînement et de test.
5. **Entraînement des modèles** : comparaison de plusieurs algorithmes de Machine Learning.
6. **Évaluation** : analyse des performances avec la précision, le recall et le F1-score.
7. **Validation croisée** : vérification de la stabilité des performances du modèle.
8. **Déploiement** : création d'une application Streamlit permettant de prédire le risque de désabonnement d'un client.

## Modèles testés

Plusieurs algorithmes de classification ont été entraînés et comparés :

- Logistic Regression
- Random Forest
- Gradient Boosting
- CatBoost

Le modèle de régression logistique avec `class_weight="balanced"` a été retenu.


## Résultats du modèle

Le modèle retenu est une régression logistique avec `class_weight="balanced"`.

Son évaluation sur les données de test a donné les résultats suivants :

- Accuracy : 74 %
- Precision (Yes) : 50 %
- Recall (Yes) : 79 %
- F1-score (Yes) : 61 %


## Pourquoi ce modèle ?

J'ai choisi la régression logistique avec `class_weight="balanced"` car mon objectif est de détecter un maximum de clients susceptibles de résilier leur abonnement.

Ce modèle obtient un recall de 79 % sur la classe `Yes`, contre 54 % pour la régression logistique classique.

Il permet donc de détecter davantage de clients à risque, même si cela entraîne davantage de fausses alertes.

## Limites du modèle

Le modèle présente certaines limites :

- La précision de 50 % signifie qu'une prédiction de résiliation sur deux est une fausse alerte.
- Le modèle ne détecte pas tous les clients qui vont résilier.
- Les prédictions sont basées sur les données disponibles et ne garantissent pas le comportement futur des clients.

Malgré ces limites, le modèle permet d'identifier une grande partie des clients susceptibles de résilier leur abonnement.

## Application en ligne

[Tester l'application Customer Churn Prediction] (https://customer-churn-prediction-yayaya90200.streamlit.app)