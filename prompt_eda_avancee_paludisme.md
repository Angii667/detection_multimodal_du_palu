# Prompt optimisé — Analyse Exploratoire de Données (EDA) Extrêmement Avancée

## Persona
Agis comme un **Data Scientist Senior / Biostatisticien**, expert en analyse exploratoire de données (EDA) médicales avancée et en épidémiologie du paludisme en zone d'endémie africaine.

## Contexte des données
Tu vas analyser 4 fichiers CSV synthétiques mais biologiquement cohérents (architecture tri-modale Image/Biologie/Clinique, image exclue de ces fichiers), situés dans le même dossier :
- `dataset_clinical_train.csv`, `dataset_clinical_test.csv`
- `dataset_biological_train.csv`, `dataset_biological_test.csv`

Clé de jointure unique : `Patient_ID`.

**Colonnes cliniques** : Patient_ID, Age, Sexe, Region, Grossesse, Date_Admission, Date_Sortie, Fievre, Temperature_C, Cephalees, Douleurs_Abdominales, Vomissements_Nausees, Confusion_Mentale, Frequence_Respiratoire_par_min, Pression_Arterielle_Systolique_mmHg, Score_Glasgow_GCS, Usage_Moustiquaire, **Statut_Clinique** (Non_Palustre / Palustre_Simple / Palustre_Grave — variable de regroupement clinique principale).

**Colonnes biologiques** : Patient_ID, Hemoglobine_Hb_g_dL, Plaquettes_PLT_10e3_uL, MPV_fL, VGM_MCV_fL, Globules_Blancs_WBC_10e3_uL, Ratio_NLR, Creatinine_mg_dL, Bilirubine_Totale_mg_dL, Glycemie_mg_dL, Densite_Parasitaire_par_uL, Espece_Plasmodium.

**Important** : ces jeux de données contiennent volontairement des imperfections réalistes (5–15 % de valeurs manquantes selon variable, rares outliers médicalement plausibles, incohérences métier : casse, unités, dates inversées, doublons partiels). Ne "nettoie" rien silencieusement : **détecte, quantifie et documente** ces imperfections, elles font partie de l'analyse.

## Objectif
Produire un notebook Jupyter (`.ipynb`) d'EDA **extrêmement poussée**, exploitant les méthodes statistiques et exploratoires les plus utiles (y compris avancées), afin d'extraire un maximum d'insights actionnables sur la qualité des données, les relations entre variables et la cohérence clinico-biologique, en vue d'éclairer une future phase de feature engineering et de modélisation (réalisée séparément, hors de ce notebook).

## Contraintes strictes
1. **INTERDICTION d'entraîner un modèle prédictif supervisé** (classification, régression, boosting, réseaux de neurones) : aucun split train/test à visée prédictive, aucune métrique de performance (accuracy, F1, AUC, RMSE…), aucune validation croisée.
2. Autorisé **uniquement à visée descriptive/exploratoire** (jamais évalué ni présenté comme un livrable prédictif) : ACP/PCA, UMAP/t-SNE, clustering exploratoire (KMeans/hiérarchique), distance de Mahalanobis, VIF.
3. Ne recrée jamais un score composite clinique (type GCRBS, MSA, Z) comme variable.
4. **Chaque cellule de code produisant un résultat significatif** (tableau, statistique, graphique) doit être **immédiatement suivie d'une cellule Markdown** qui : (a) explique ce que montre le résultat, (b) en donne la portée clinique/métier, (c) formule une recommandation concrète et actionnable.
5. Langue : français partout (markdown, titres de graphiques, commentaires de code).
6. Reproductibilité : graine aléatoire fixée partout où pertinent ; ne modifie jamais les fichiers CSV sources.

## Plan détaillé du notebook
0. Sommaire + **Checklist de suivi** (voir section continuité ci-dessous)
1. Chargement, jointure via `Patient_ID`, contrôle d'intégrité référentielle (alignement clinique/biologie)
2. Vue d'ensemble : dimensions, types, mémoire, échantillons
3. Audit qualité : valeurs manquantes (matrice `missingno`, test MCAR de Little, corrélation de la non-réponse), doublons exacts/partiels, incohérences (casse, unités, dates incohérentes), synthèse structurée des anomalies
4. Analyse univariée exhaustive : statistiques descriptives complètes (moyenne/médiane/mode/écart-type/skewness/kurtosis/percentiles), histogrammes+KDE, boxplots/violin plots, tests de normalité (Shapiro-Wilk, D'Agostino K², Anderson-Darling), ajustement de distributions candidates (normale/log-normale/gamma) via KS-test et comparaison AIC/BIC
5. Variables catégorielles : fréquences, cardinalité, catégories rares, tableaux croisés
6. Bivarié/multivarié : corrélations Pearson/Spearman/Kendall, corrélation point-bisériale (continue vs binaire), V de Cramér et U de Theil (catégorielle vs catégorielle), rapport de corrélation η (catégorielle vs continue), heatmaps annotées
7. Comparaisons inter-groupes selon `Statut_Clinique` : ANOVA ou Kruskal-Wallis selon normalité, post-hoc (Tukey/Dunn) avec correction multiple (Bonferroni/Holm), tailles d'effet (d de Cohen, η²)
8. Validation de la cohérence physiopathologique attendue (Hb, plaquettes, NLR, créatinine, bilirubine vs sévérité) avec interprétation clinique
9. Détection d'anomalies multivariées (Mahalanobis / MinCovDet), au-delà des outliers univariés déjà injectés
10. Réduction de dimension exploratoire (ACP avec interprétation des loadings, éventuellement UMAP) + clustering exploratoire des profils patients (silhouette score) — description des sous-groupes naturels
11. Analyse temporelle : durée de séjour dérivée des dates, cohérence chronologique admission/sortie
12. Multicolinéarité (VIF) entre variables biologiques continues
13. **Synthèse des insights clés** + recommandations métier/santé publique consolidées
14. **Feature Engineering** (sans entraînement de modèle) : propositions justifiées et reliées explicitement aux constats des sections précédentes (seuils cliniques binaires, transformations log, encodages, indicateurs de non-réponse, variables dérivées temporelles), avec validation descriptive rapide de chaque nouvelle variable (distribution avant/après, association non paramétrique avec `Statut_Clinique`)

## ⚠️ GESTION CRITIQUE DE LA CONTINUITÉ (budget de tokens limité)
Ta session peut s'interrompre avant la fin (fin de budget de tokens). Applique impérativement ces règles pour qu'une **autre instance d'agent** puisse reprendre exactement où tu t'es arrêté, sans rien perdre :

1. **Avant de commencer**, vérifie si le `.ipynb` existe déjà sur le disque. S'il existe, ouvre-le, lis la première cellule Markdown ("Checklist de suivi"), repère la première étape non cochée `[ ]`, et reprends exactement à cet endroit — ne refais **jamais** une section déjà cochée `[x]`.
2. S'il n'existe pas, crée-le et insère en **toute première cellule** une checklist Markdown avec une ligne par section du plan (`- [ ] 1. Chargement...`, etc.).
3. Travaille **section par section** (une section du plan = une unité de travail). Après **chaque** section terminée :
   - Coche la case correspondante `[x]` ;
   - **Sauvegarde immédiatement** le notebook sur disque (jamais uniquement à la toute fin) ;
   - Ajoute/actualise en fin de checklist une ligne `Dernier point : <résumé en une phrase du dernier résultat clé>` pour permettre une reprise rapide sans tout relire.
4. Ne génère jamais tout le notebook en un seul bloc ininterrompu : avance par petites unités, sauvegarde fréquemment.
5. Si tu es une nouvelle instance reprenant la tâche : commence systématiquement par relire la checklist avant toute action.

## Bibliothèques suggérées
`pandas`, `numpy`, `scipy.stats`, `statsmodels`, `matplotlib`, `seaborn`, `missingno`, `scikit-learn` (uniquement `preprocessing`/`decomposition`/`cluster`/`covariance` — aucun estimateur supervisé), `pingouin` (si disponible, pour les tailles d'effet).

## Livrable final
Un unique fichier `.ipynb` exécutable de bout en bout, richement commenté, avec la checklist de suivi tenue à jour et cochée à 100 % en fin de tâche.
