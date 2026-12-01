
import time
from pathlib import Path
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

st.set_page_config(
    page_title="Prédiction du diabète",
    page_icon="🩺",
    layout="wide"
)

FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "BMI", "DiabetesPedigreeFunction", "Age"
]
TARGET = "Outcome"
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "BMI"]

st.title("🩺 Application de prédiction du diabète")
st.caption(
    "Exploration des données, comparaison de modèles et prédiction "
    "à partir des variables médicales du jeu de données Diabetes."
)

# -------------------- Chargement des données --------------------
st.sidebar.header("Données")
uploaded_file = st.sidebar.file_uploader(
    "Importer un autre fichier CSV (facultatif)", type=["csv"]
)

# Le CSV fourni avec le projet est chargé automatiquement par défaut.
# L'utilisateur peut le remplacer depuis le menu latéral.
default_csv = Path(__file__).with_name("diabetes.csv")

if uploaded_file is not None:
    data_source = uploaded_file
    source_label = "fichier importé"
elif default_csv.exists():
    data_source = default_csv
    source_label = "jeu de données fourni avec l'application"
else:
    st.warning("Veuillez importer le fichier CSV du projet pour lancer l'application.")
    st.stop()

try:
    df = pd.read_csv(data_source)
    st.sidebar.caption(f"Données utilisées : {source_label}")
except Exception as exc:
    st.error(f"Impossible de lire le fichier CSV : {exc}")
    st.stop()

# Nettoyage léger des noms de colonnes
df.columns = df.columns.str.strip()

required = FEATURES + [TARGET]
missing_columns = [c for c in required if c not in df.columns]
if missing_columns:
    st.error(
        "Le fichier ne contient pas toutes les colonnes nécessaires : "
        + ", ".join(missing_columns)
    )
    st.stop()

# Conversion numérique et suppression des lignes dont la cible est absente/invalide
for col in required:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df = df.dropna(subset=[TARGET]).copy()
df = df[df[TARGET].isin([0, 1])].copy()
df[TARGET] = df[TARGET].astype(int)

if len(df) < 20 or df[TARGET].nunique() < 2:
    st.error("Le jeu de données doit contenir au moins 20 lignes et les deux classes Outcome 0 et 1.")
    st.stop()

# Les zéros des variables médicales ci-dessous sont considérés comme des valeurs manquantes.
# Pregnancies=0 est conservé car cette valeur est possible.
X = df[FEATURES].copy()
for col in ZERO_AS_MISSING:
    X.loc[X[col] == 0, col] = np.nan
y = df[TARGET].copy()

# Paramètres du modèle
st.sidebar.header("Paramètres des modèles")
k = st.sidebar.slider("Nombre de voisins K (KNN)", min_value=1, max_value=25, value=5, step=2)
max_depth = st.sidebar.slider("Profondeur maximale de l'arbre", 1, 12, 4)
test_size = st.sidebar.slider("Part des données réservée au test", 0.20, 0.40, 0.30, 0.05)

# Séparation train/test avant imputation pour limiter la fuite de données
try:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=0, stratify=y
    )
except ValueError:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=0
    )

# Imputation par la moyenne calculée uniquement sur l'ensemble d'entraînement
imputer = SimpleImputer(strategy="mean")
X_train_imp = pd.DataFrame(
    imputer.fit_transform(X_train), columns=FEATURES, index=X_train.index
)
X_test_imp = pd.DataFrame(
    imputer.transform(X_test), columns=FEATURES, index=X_test.index
)

# Standardisation réservée au KNN
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_imp)
X_test_scaled = scaler.transform(X_test_imp)

# -------------------- KNN implémenté manuellement --------------------
class ManualKNN:
    """KNN simple basé sur la distance euclidienne, sans KNN de scikit-learn."""
    def __init__(self, n_neighbors=5):
        self.n_neighbors = n_neighbors

    def fit(self, X, y):
        self.X_train = np.asarray(X, dtype=float)
        self.y_train = np.asarray(y, dtype=int)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        probabilities = []
        k_eff = min(self.n_neighbors, len(self.X_train))
        for row in X:
            distances = np.sqrt(np.sum((self.X_train - row) ** 2, axis=1))
            nearest_idx = np.argsort(distances)[:k_eff]
            neighbor_labels = self.y_train[nearest_idx]
            p1 = np.mean(neighbor_labels == 1)
            probabilities.append([1 - p1, p1])
        return np.asarray(probabilities)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# -------------------- Entraînement et évaluation --------------------
tree = DecisionTreeClassifier(
    max_depth=max_depth, min_samples_leaf=10, random_state=0
)
start = time.perf_counter()
tree.fit(X_train_imp, y_train)
tree_pred = tree.predict(X_test_imp)
tree_time = time.perf_counter() - start

knn = ManualKNN(n_neighbors=k)
start = time.perf_counter()
knn.fit(X_train_scaled, y_train)
knn_pred = knn.predict(X_test_scaled)
knn_time = time.perf_counter() - start

def get_metrics(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Précision": precision_score(y_true, y_pred, zero_division=0),
        "Rappel": recall_score(y_true, y_pred, zero_division=0),
        "F1-score": f1_score(y_true, y_pred, zero_division=0),
    }

tree_metrics = get_metrics(y_test, tree_pred)
knn_metrics = get_metrics(y_test, knn_pred)

# -------------------- Navigation --------------------
tab_dashboard, tab_models, tab_predict, tab_data = st.tabs(
    ["📊 Tableau de bord", "⚖️ Comparaison des modèles", "🔎 Prédiction", "🗂️ Données"]
)

with tab_dashboard:
    st.subheader("Vue générale du jeu de données")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Nombre d'observations", f"{len(df):,}".replace(",", " "))
    c2.metric("Variables utilisées", len(FEATURES))
    c3.metric("Non diabétiques", int((y == 0).sum()))
    c4.metric("Diabétiques", int((y == 1).sum()))

    st.markdown("#### Répartition de la variable cible")
    left, right = st.columns(2)
    with left:
        counts = y.value_counts().reindex([0, 1], fill_value=0)
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.barplot(x=["Non diabétique (0)", "Diabétique (1)"], y=counts.values, ax=ax)
        ax.set_ylabel("Nombre de patientes")
        ax.set_xlabel("")
        ax.set_title("Répartition des classes Outcome")
        ax.bar_label(ax.containers[0])
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with right:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(
            data=df, x="Glucose", hue=TARGET, bins=20,
            element="step", stat="count", common_norm=False, ax=ax
        )
        ax.set_title("Distribution du glucose selon Outcome")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.markdown("#### Relations entre variables")
    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.scatterplot(
            data=df, x="Glucose", y="BloodPressure", hue=TARGET,
            palette={0: "#2878B5", 1: "#D9534F"}, alpha=0.7, ax=ax
        )
        ax.set_title("Glucose et pression artérielle")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with right:
        corr_df = df[FEATURES + [TARGET]].corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
        ax.set_title("Matrice de corrélation")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.caption(
        "Les graphiques décrivent les associations présentes dans le jeu de données. "
        "Ils ne démontrent pas une relation de causalité."
    )

with tab_models:
    st.subheader("Évaluation sur l'ensemble de test")
    st.write(
        f"Découpage : {len(X_train)} observations pour l'entraînement et "
        f"{len(X_test)} pour le test (random_state=0)."
    )

    comparison = pd.DataFrame(
        [tree_metrics, knn_metrics],
        index=["Arbre de décision", f"KNN manuel (K={k})"]
    )
    st.dataframe(comparison.style.format("{:.3f}"), use_container_width=True)

    metric_cols = st.columns(2)
    metric_cols[0].metric("Accuracy – Arbre de décision", f"{tree_metrics['Accuracy']:.1%}")
    metric_cols[1].metric("Accuracy – KNN manuel", f"{knn_metrics['Accuracy']:.1%}")

    fig, ax = plt.subplots(figsize=(8, 4))
    comparison[["Accuracy", "Précision", "Rappel", "F1-score"]].plot(
        kind="bar", ax=ax, ylim=(0, 1), rot=0
    )
    ax.set_ylabel("Score")
    ax.set_title("Comparaison des performances")
    ax.legend(loc="lower right")
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    time_df = pd.DataFrame({
        "Modèle": ["Arbre de décision", f"KNN manuel (K={k})"],
        "Temps (secondes)": [tree_time, knn_time]
    })
    fig, ax = plt.subplots(figsize=(7, 3))
    sns.barplot(data=time_df, x="Modèle", y="Temps (secondes)", ax=ax)
    ax.set_title("Temps d'entraînement et de prédiction")
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    cm_left, cm_right = st.columns(2)
    for container, name, pred in [
        (cm_left, "Arbre de décision", tree_pred),
        (cm_right, f"KNN manuel (K={k})", knn_pred)
    ]:
        with container:
            cm = confusion_matrix(y_test, pred, labels=[0, 1])
            fig, ax = plt.subplots(figsize=(4, 3))
            sns.heatmap(
                cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Prédit 0", "Prédit 1"],
                yticklabels=["Réel 0", "Réel 1"], ax=ax
            )
            ax.set_title(f"Matrice de confusion – {name}")
            ax.set_xlabel("Prédiction")
            ax.set_ylabel("Valeur réelle")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    st.info(
        "Le KNN est ici codé manuellement avec NumPy, conformément à l'objectif "
        "du projet de réaliser KNN sans utiliser l'implémentation sklearn. "
        "La standardisation est appliquée au KNN car il repose sur des distances."
    )

with tab_predict:
    st.subheader("Tester une nouvelle observation")
    st.write("Saisissez les valeurs des variables pour obtenir une estimation du modèle.")
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        values = {}
        with col1:
            values["Pregnancies"] = st.number_input("Nombre de grossesses", 0, 20, 2)
            values["Glucose"] = st.number_input("Glucose", 1.0, 250.0, 120.0)
            values["BloodPressure"] = st.number_input("BloodPressure", 1.0, 150.0, 72.0)
        with col2:
            values["SkinThickness"] = st.number_input("SkinThickness", 1.0, 100.0, 20.0)
            values["BMI"] = st.number_input("IMC (BMI)", 1.0, 80.0, 30.0)
        with col3:
            values["DiabetesPedigreeFunction"] = st.number_input(
                "DiabetesPedigreeFunction", 0.0, 3.0, 0.47, format="%.3f"
            )
            values["Age"] = st.number_input("Âge", 21, 100, 33)
        selected_model = st.selectbox(
            "Modèle à utiliser", ["Arbre de décision", "KNN manuel"]
        )
        submitted = st.form_submit_button("Lancer la prédiction", type="primary")

    if submitted:
        input_df = pd.DataFrame([values], columns=FEATURES)
        input_imp = pd.DataFrame(
            imputer.transform(input_df), columns=FEATURES
        )
        if selected_model == "Arbre de décision":
            prediction = int(tree.predict(input_imp)[0])
            probability = tree.predict_proba(input_imp)[0]
        else:
            input_scaled = scaler.transform(input_imp)
            probability = knn.predict_proba(input_scaled)[0]
            prediction = int(probability[1] >= 0.5)

        st.markdown("#### Résultat")
        if prediction == 1:
            st.error("Le modèle classe cette observation dans la classe Outcome = 1.")
        else:
            st.success("Le modèle classe cette observation dans la classe Outcome = 0.")

        st.write(
            f"Probabilité estimée par le modèle pour Outcome = 1 : **{probability[1]:.1%}**"
        )
        st.progress(float(np.clip(probability[1], 0, 1)))
        st.caption(
            "Avertissement : cette application est un outil pédagogique de démonstration. "
            "Elle ne constitue pas un diagnostic médical et ne remplace pas l'avis d'un professionnel de santé."
        )

with tab_data:
    st.subheader("Aperçu des données")
    st.write("Dimensions :", df.shape)
    st.dataframe(df.head(20), use_container_width=True)

    st.markdown("#### Statistiques descriptives")
    st.dataframe(df[FEATURES + [TARGET]].describe().T, use_container_width=True)

    st.markdown("#### Valeurs nulles et zéros")
    missing_summary = pd.DataFrame({
        "Valeurs manquantes": df[FEATURES + [TARGET]].isna().sum(),
        "Valeurs égales à zéro": (df[FEATURES + [TARGET]] == 0).sum()
    })
    st.dataframe(missing_summary, use_container_width=True)

    st.download_button(
        "Télécharger les données chargées (CSV)",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="diabetes_data.csv",
        mime="text/csv"
    )

st.divider()
st.caption(
    "Projet pédagogique de classification binaire – variable cible : Outcome. "
    "Les résultats dépendent du fichier CSV et des paramètres sélectionnés."
)
