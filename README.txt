Application Streamlit – Prédiction du diabète

Fichiers
- app.py : application Web Streamlit.
- diabetes.csv : données incluses et chargées automatiquement.
- requirements.txt : bibliothèques nécessaires.

Lancement en local
1. Installer Python.
2. Ouvrir un terminal dans ce dossier.
3. Installer : pip install -r requirements.txt
4. Lancer : streamlit run app.py

Le fichier diabetes.csv inclus est chargé automatiquement. Vous pouvez aussi
importer un autre CSV dans le menu latéral.

Choix méthodologiques
- Découpage train/test avec test_size réglable, random_state=0 et stratification.
- Les zéros de Glucose, BloodPressure, SkinThickness et BMI sont traités comme valeurs manquantes.
- L'imputation par moyenne est ajustée uniquement sur l'ensemble d'entraînement.
- Pregnancies=0 est conservé car cette valeur est valide.
- Arbre de décision scikit-learn et KNN implémenté manuellement avec NumPy.
- Standardisation des variables pour le KNN.

Important : démonstration pédagogique, pas un outil de diagnostic médical.
