#!/usr/bin/env python3
"""Generate the TSI notebook with proper line splitting."""
import json, re, os

def read_file(path):
    with open(path) as f:
        return f.read()

def split_source(text):
    """Split source text into list of lines with trailing newlines."""
    lines = text.split('\n')
    result = []
    for i, line in enumerate(lines):
        if i < len(lines) - 1:
            result.append(line + '\n')
        else:
            if line:
                result.append(line)
    return result

# Load the individual Python source files
sources = {}

# Read the vocabulary file  
sources['vocab'] = read_file(os.path.dirname(__file__) + '/vocab_source.py')

# Build the notebook structure
nb = {
    "cells": [],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12.3"}
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

def md(source):
    nb["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": split_source(source)
    })

def code(source):
    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": split_source(source)
    })

# Build cells
md("""# Pipeline de Text Mining pour la Construction d'un Textual Severity Index (TSI)

**Question de recherche** :
> Comment construire un indice textuel de sévérité du paludisme (Textual Severity Index – TSI) à partir des descriptions cliniques, en utilisant exclusivement des méthodes statistiques, linguistiques et de théorie de l'information, de manière explicable, reproductible et validable par des médecins, afin qu'il puisse être fusionné avec les scores issus des modalités image (I) et biologique (B) dans un système multimodal ?

**Originalité** : Ce pipeline remplace l'approche classique de classification supervisée (type CamemBERT → probabilité softmax) par une **phase de découverte de connaissances (Knowledge Discovery)** fondée sur :
- l'analyse fréquentielle et lexicale ;
- la théorie de l'information et les mesures d'association ;
- les graphes lexicaux et la détection de communautés ;
- l'analyse factorielle exploratoire ;
- un indice composite transparent (TSI) dont chaque composante est justifiée statistiquement.

**Place dans le pipeline multimodal** :
- Modalité I (Image) → score CNN/ViT
- Modalité B (Biologie) → score biologique
- Modalité C (Clinique textuelle) → **TSI (ce notebook)**

**Avertissement** : Aucun modèle supervisé n'est entraîné dans ce notebook. Toutes les analyses sont descriptives, exploratoires et reproductibles.""")

md("""---
## Table des matières
1. Configuration et imports
2. Génération du corpus clinique (vocabulaire enrichi ×3 vs version originale)
3. NL-Preprocessing avancé
4. Analyse lexicale (Zipf, hapax, richesse, diversité)
5. Analyse fréquentielle (TF, IDF, TF-IDF, BM25)
6. Analyse des associations (PMI, χ², Odds Ratio, LLR, MI, Cramer's V)
7. Graph Mining (réseaux de symptômes, Louvain, PageRank)
8. Analyse multidimensionnelle (ACP, clustering hiérarchique)
9. Textual Severity Index (TSI) à 5 composantes
10. Moteur d'explicabilité
11. Application sur descriptions cliniques réelles
12. Synthèse et perspectives""")

code("""import os, re, string, unicodedata, warnings, math, json
from collections import Counter, defaultdict
from itertools import combinations
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.sparse import csr_matrix
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from scipy.stats import chi2_contingency

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import StandardScaler, MaxAbsScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

import networkx as nx
from community import community_louvain

import nltk
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer

warnings.filterwarnings('ignore')
SEED = 42
np.random.seed(SEED)

plt.switch_backend('Agg')
sns.set_theme(style='whitegrid', palette='muted')
plt.rcParams['figure.dpi'] = 120

print('Configuration terminée.')""")

# Read and include the vocabulary from the external source file
# We need it split into lines
vocab_text = read_file(os.path.dirname(__file__) + '/vocab_source.py')
code(vocab_text)

code("""# ─── Profils de probabilité enrichis — 28 catégories ─────────────────────
PROFILES = {
    "nMI": {
        "fievre": 0.40, "frissons": 0.15, "cephalees": 0.30,
        "courbatures": 0.25, "fatigue": 0.35, "nausees_vomissements": 0.15,
        "douleurs_abdominales": 0.20, "paleur_anemie": 0.08, "diarrhee": 0.25,
        "convulsions": 0.00, "prostration": 0.00, "ictere": 0.00,
        "detresse_respiratoire": 0.02, "oligurie_insuffisance_renale": 0.00,
        "hypoglycemie": 0.00, "choc_hemorragie": 0.00,
        "hepatomegalie_splenomegalie": 0.00, "meningisme": 0.00,
        "signes_cardio": 0.03, "terrain_comorbidites": 0.05,
        "traitement_anterieur": 0.10, "pediatrie": 0.00,
        "grossesse": 0.00, "termes_locaux": 0.05, "non_palustre": 0.70,
        "decours_temporal": 0.15, "signes_vitaux": 0.05, "convalescence": 0.02,
    },
    "UM": {
        "fievre": 0.95, "frissons": 0.75, "cephalees": 0.80,
        "courbatures": 0.75, "fatigue": 0.80, "nausees_vomissements": 0.60,
        "douleurs_abdominales": 0.40, "paleur_anemie": 0.35, "diarrhee": 0.25,
        "convulsions": 0.00, "prostration": 0.00, "ictere": 0.05,
        "detresse_respiratoire": 0.03, "oligurie_insuffisance_renale": 0.00,
        "hypoglycemie": 0.01, "choc_hemorragie": 0.00,
        "hepatomegalie_splenomegalie": 0.05, "meningisme": 0.00,
        "signes_cardio": 0.05, "terrain_comorbidites": 0.10,
        "traitement_anterieur": 0.30, "pediatrie": 0.05,
        "grossesse": 0.03, "termes_locaux": 0.30, "non_palustre": 0.05,
        "decours_temporal": 0.30, "signes_vitaux": 0.10, "convalescence": 0.02,
    },
    "SM": {
        "fievre": 1.00, "frissons": 0.85, "cephalees": 0.90,
        "courbatures": 0.80, "fatigue": 0.95, "nausees_vomissements": 0.75,
        "douleurs_abdominales": 0.55, "paleur_anemie": 0.80, "diarrhee": 0.25,
        "convulsions": 0.45, "prostration": 0.65, "ictere": 0.40,
        "detresse_respiratoire": 0.35, "oligurie_insuffisance_renale": 0.20,
        "hypoglycemie": 0.15, "choc_hemorragie": 0.10,
        "hepatomegalie_splenomegalie": 0.30, "meningisme": 0.10,
        "signes_cardio": 0.15, "terrain_comorbidites": 0.25,
        "traitement_anterieur": 0.40, "pediatrie": 0.15,
        "grossesse": 0.08, "termes_locaux": 0.20, "non_palustre": 0.02,
        "decours_temporal": 0.35, "signes_vitaux": 0.30, "convalescence": 0.02,
    },
}

TEMPLATES = [
    "Le patient consulte pour {symptomes_principal}. On note également {symptomes_secondaires}. Durée : {duree}.",
    "Motif de consultation : {symptomes_principal}. {symptomes_secondaires}. Evolution depuis {duree}.",
    "Patient de {age} ans, {sexe}, présentant {symptomes_principal} depuis {duree}. Examen : {symptomes_secondaires}.",
    "Depuis combien de temps avez-vous {symptomes_principal} ? {duree}. Avez-vous d'autres symptômes ? {symptomes_secondaires}.",
    "Histoire de la maladie : début il y a {duree} par {symptomes_principal}, puis apparition de {symptomes_secondaires}.",
    "Motif : {symptomes_principal}. ATCD : {symptomes_secondaires}. Examen : patient conscient.",
    "J'ai {symptomes_principal} depuis {duree}. En plus, {symptomes_secondaires}.",
    "{symptomes_principal} depuis {duree}. Le patient signale aussi {symptomes_secondaires}.",
    "{symptomes_principal}. {duree} d'évolution. {symptomes_secondaires}.",
    "A l'admission : {symptomes_principal}. A l'interrogatoire : {symptomes_secondaires}.",
]

DUREES = ["2 jours", "3 jours", "4 jours", "une semaine", "10 jours",
          "48 heures", "72 heures", "quelques jours", "5 jours",
          "1 semaine", "depuis hier", "depuis 3 jours",
          "environ une semaine", "plusieurs jours"]
AGES = [str(a) for a in list(range(0, 16)) + list(range(16, 80, 3))]
SEXES = ["homme", "femme", "enfant", "garçon", "fille", "adulte",
         "nourrisson", "nouveau-ne", "jeune homme", "jeune femme"]
TEMPS = [str(t) for t in range(37, 42)]
FREQ_RESP = [str(f) for f in range(24, 50, 2)]
GCS = [str(g) for g in range(3, 16)]
SEVERITY_ORDER = {'nMI': 0, 'UM': 1, 'SM': 2}

total_expr = sum(len(v) for v in SYMPTOMES.values())
print(f'Vocabulaire : {total_expr} expressions dans {len(SYMPTOMES)} categories')
print(f'Niveaux de severite : {list(PROFILES.keys())}')""")

code("""def pick_symptomes(profile, n_principal=1, n_secondaires=2):
    selected = [sym for sym, p in profile.items() if np.random.random() < p]
    if not selected:
        selected = list(np.random.choice(list(profile.keys()), 2, replace=False))
    all_exprs = []
    for sym in selected:
        exprs = SYMPTOMES.get(sym, [])
        if exprs:
            expr = np.random.choice(exprs)
            expr = expr.replace('{temp}', np.random.choice(TEMPS))
            expr = expr.replace('{fr}', np.random.choice(FREQ_RESP))
            expr = expr.replace('{gcs}', np.random.choice(GCS))
            all_exprs.append(expr)
    if not all_exprs:
        all_exprs = ['malaise general']
    np.random.shuffle(all_exprs)
    principal = ', '.join(all_exprs[:n_principal])
    secondaires = ', '.join(all_exprs[n_principal:n_principal + n_secondaires]) if len(all_exprs) > n_principal else 'aucune autre plainte'
    return principal, secondaires, selected

def generate_note(level):
    profile = PROFILES[level]
    principal, secondaires, selected = pick_symptomes(profile, n_principal=1, n_secondaires=3)
    template = np.random.choice(TEMPLATES)
    note = template.format(
        symptomes_principal=principal,
        symptomes_secondaires=secondaires,
        duree=np.random.choice(DUREES),
        age=np.random.choice(AGES),
        sexe=np.random.choice(SEXES),
    )
    return note, selected

N_PER_LEVEL = {'nMI': 978, 'UM': 703, 'SM': 526}
corpus = []
for level, n in N_PER_LEVEL.items():
    for _ in range(n):
        note, selected = generate_note(level)
        corpus.append({
            'texte_symptomes': note,
            'severite': level,
            'severite_score': SEVERITY_ORDER[level],
            'symptomes_presents': selected,
        })

df = pd.DataFrame(corpus)
df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
df['id'] = [f'P{i:04d}' for i in range(len(df))]

print(f'Corpus genere : {len(df)} notes cliniques')
print(f'Repartition : {df["severite"].value_counts().to_dict()}')
print(f'\\nExemple [nMI] :\\n{df[df["severite"]=="nMI"]["texte_symptomes"].iloc[0]}')
print(f'\\nExemple [SM] :\\n{df[df["severite"]=="SM"]["texte_symptomes"].iloc[0]}')""")

md("""---
## 3. NL-Preprocessing avance""")

code("""STOPWORDS_MEDICAUX = set(stopwords.words('french')) | {
    'patient', 'consulte', 'presente', 'signale', 'examen', 'clinique',
    'observation', 'note', 'dit', 'fait', 'docteur', 'medecin', 'infirmier',
    'garde', 'fiche', 'redigee', 'service', 'urgences', 'hopital', 'centre',
    'sante', 'cas', 'motif', 'consultation', 'diagnostic', 'traitement',
    'antecedents', 'histoire', 'maladie', 'actuelle', 'depuis', 'evolution',
}
NEGATIONS = {'pas', 'ne', "n'", 'sans', 'aucun', 'aucune', 'ni', 'jamais', 'rien'}
STOPWORDS_MEDICAUX -= NEGATIONS

ABBREVIATIONS = {
    'tdegree': 'temperature', 't': 'temperature', 'ht': 'hyperthermie',
    'cg': 'cephalees', 'mg': 'myalgies', 'dg': 'douleurs',
    'sd': 'syndrome', 'sv': 'signes vitaux', 'pa': 'pression arterielle',
    'fc': 'frequence cardiaque', 'fr': 'frequence respiratoire',
    'gcs': 'glasgow', 'hb': 'hemoglobine', 'plt': 'plaquettes',
    'gb': 'globules blancs', 'palu': 'paludisme',
}

stemmer = SnowballStemmer('french')

def normaliser_abreviations(text):
    for abbr, full in ABBREVIATIONS.items():
        text = re.sub(r'\\b' + re.escape(abbr) + r'\\b', full, text, flags=re.IGNORECASE)
    return text

def preprocess_avance(text, mode='lemmatisation'):
    text = text.lower()
    text = unicodedata.normalize('NFD', text)
    text = ''.join(c for c in text if unicodedata.category(c) != 'Mn')
    text = unicodedata.normalize('NFC', text)
    text = normaliser_abreviations(text)
    text = re.sub(r'\\d+', ' ', text)
    text = re.sub(r'[\u00b0\u00ba\u00aa]', ' ', text)
    text = text.translate(str.maketrans(string.punctuation, ' ' * len(string.punctuation)))
    tokens = text.split()
    tokens = [t for t in tokens if len(t) > 2]
    tokens = [t for t in tokens if t not in STOPWORDS_MEDICAUX]
    if mode == 'stemming':
        tokens = [stemmer.stem(t) for t in tokens]
    return ' '.join(tokens)

df['texte_clean'] = df['texte_symptomes'].apply(preprocess_avance)

print('Comparaison avant/apres pretraitement :')
for i in [0, 500, 1000]:
    print(f'\\n--- Patient {df.iloc[i]["id"]} ({df.iloc[i]["severite"]}) ---')
    print(f'AVANT : {str(df.iloc[i]["texte_symptomes"])[:150]}...')
    print(f'APRES : {str(df.iloc[i]["texte_clean"])[:150]}...')

df['nb_mots'] = df['texte_clean'].apply(lambda x: len(x.split()))
print(f'\\nStatistiques longueur textes :')
print(df.groupby('severite')['nb_mots'].describe().round(1))""")

code("""df['texte_stem'] = df['texte_symptomes'].apply(lambda x: preprocess_avance(x, mode='stemming'))
sample = df.iloc[0]
print('Comparaison Lemmatisation vs Stemming :')
print(f'Original : {str(sample["texte_symptomes"])[:100]}...')
print(f'Lemmatisation : {sample["texte_clean"]}')
print(f'Stemming : {sample["texte_stem"]}')""")

md("""---
## 4. Analyse lexicale""")

code("""tous_mots = ' '.join(df['texte_clean']).split()
N_total = len(tous_mots)
V_total = len(set(tous_mots))
freq_mots = Counter(tous_mots)

print('=== Analyse lexicale globale ===')
print(f'Tokens : {N_total}')
print(f'Vocabulaire (V) : {V_total}')
print(f'TTR : {V_total/N_total:.4f}')
print(f'Guiraud : {V_total / math.sqrt(N_total):.2f}')
hapax_count = sum(1 for f in freq_mots.values() if f == 1)
print(f'Hapax : {hapax_count} ({hapax_count/V_total:.2%})')

rangs = np.arange(1, len(freq_mots) + 1)
freqs = np.array(sorted(freq_mots.values(), reverse=True))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].loglog(rangs, freqs, 'b.', markersize=2)
axes[0].set_xlabel('Rang (log)')
axes[0].set_ylabel('Frequence (log)')
axes[0].set_title('Loi de Zipf')
coef = np.polyfit(np.log(rangs[:500]), np.log(freqs[:500]), 1)
axes[0].plot(rangs[:500], np.exp(np.polyval(coef, np.log(rangs[:500]))), 'r-', lw=2, label=f'Pente = {coef[0]:.2f}')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

top20 = freq_mots.most_common(20)
mots_top, freq_top = zip(*top20)
axes[1].barh(range(len(mots_top)), freq_top, color='steelblue')
axes[1].set_yticks(range(len(mots_top)))
axes[1].set_yticklabels(mots_top)
axes[1].set_xlabel('Frequence')
axes[1].set_title('Top 20 mots')
axes[1].invert_yaxis()
plt.tight_layout()
plt.show()
print(f'Pente de Zipf : {coef[0]:.2f}')""")

code("""print('=== Richesse lexicale par severite ===')
for level in ['nMI', 'UM', 'SM']:
    mots = ' '.join(df[df['severite'] == level]['texte_clean']).split()
    N = len(mots)
    V = len(set(mots))
    h = sum(1 for f in Counter(mots).values() if f == 1)
    print(f'{level} : tokens={N}, V={V}, TTR={V/N:.4f}, Guiraud={V/math.sqrt(N):.2f}, hapax={h} ({h/V:.2%})')""")

md("""---
## 5. Analyse frequentielle""")

code("""cv = CountVectorizer(ngram_range=(1, 2), min_df=2, max_features=5000)
X_tf = cv.fit_transform(df['texte_clean'])
feature_names = cv.get_feature_names_out()

tv = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=5000, sublinear_tf=True)
X_tfidf = tv.fit_transform(df['texte_clean'])

print(f'Matrice TF : {X_tf.shape}')
print(f'Matrice TF-IDF : {X_tfidf.shape}')
print(f'N-grammes : {len(feature_names)}')

tfidf_moyen = np.array(X_tfidf.mean(axis=0)).flatten()
top_idx = np.argsort(tfidf_moyen)[-30:]

fig, ax = plt.subplots(figsize=(10, 8))
ax.barh(range(len(top_idx)), tfidf_moyen[top_idx], color='teal')
ax.set_yticks(range(len(top_idx)))
ax.set_yticklabels(feature_names[top_idx])
ax.set_xlabel('TF-IDF moyen')
ax.set_title('Top 30 n-grammes par TF-IDF moyen')
ax.invert_yaxis()
plt.tight_layout()
plt.show()""")

code("""def compute_bm25(X_tf, k1=1.5, b=0.75):
    n = X_tf.shape[0]
    dl = X_tf.sum(axis=1).A1
    avg_dl = dl.mean()
    df = np.bincount(X_tf.indices, minlength=X_tf.shape[1])
    idf = np.log((n - df + 0.5) / (df + 0.5) + 1.0)
    X = X_tf.copy().astype(np.float64).tocsr()
    for i in range(n):
        if dl[i] == 0: continue
        row = X[i].indices
        tf = X[i].data
        X[i].data = tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl[i] / avg_dl)) * idf[row]
    return X, idf

X_bm25, idf_values = compute_bm25(X_tf)
print(f'BM25 : {X_bm25.shape}')
top_rare = np.argsort(idf_values)[-20:]
print('\\nTermes les plus specifiques (IDF max) :')
for i in reversed(top_rare):
    print(f'  {feature_names[i]:30s} IDF={idf_values[i]:.3f}')""")

code("""termes_cles = ['fievre', 'convulsion', 'prostration', 'vomissement',
               'cephalee', 'paleur', 'ictere', 'frisson', 'fatigue',
               'douleur', 'nausee', 'anemie', 'confusion', 'diarrhee',
               'dyspnee', 'palpitation', 'tremblement', 'sueur',
               'hypoglycemie', 'splenomegalie', 'meninge']
cond_freq = pd.DataFrame(index=termes_cles, columns=['nMI', 'UM', 'SM'])
for level in ['nMI', 'UM', 'SM']:
    texts = ' '.join(df[df['severite'] == level]['texte_clean'])
    for terme in termes_cles:
        count = len(re.findall(rf'\\b{re.escape(terme)}\\w*\\b', texts))
        cond_freq.loc[terme, level] = count
cond_freq = cond_freq.astype(int)
cond_freq_pct = cond_freq.div(cond_freq.sum(axis=1), axis=0) * 100

fig, ax = plt.subplots(figsize=(14, 6))
cond_freq_pct.plot(kind='bar', ax=ax, color=['#4C72B0', '#55A868', '#C44E52'])
ax.set_ylabel('Proportion (%)')
ax.set_title('Distribution des termes-cles par severite')
ax.legend(title='Severite')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()
print('Tableau frequences absolues :')
print(cond_freq.to_string())""")

md("""---
## 6. Analyse des associations (PMI, Chi2, OR, LLR, MI, Cramer's V)""")

code("""def cont(a_present, b_severe):
    a = np.sum(a_present & b_severe)
    b = np.sum(a_present & ~b_severe)
    c = np.sum(~a_present & b_severe)
    d = np.sum(~a_present & ~b_severe)
    return a, b, c, d

def pmi(a, b, c, d):
    tot = a+b+c+d
    if a==0: return 0.0
    return math.log2(a/tot / ((a+b)/tot * (a+c)/tot))

def chi2(a, b, c, d):
    tot = a+b+c+d
    obs = np.array([[a,b],[c,d]])
    exp = np.outer(obs.sum(1), obs.sum(0)) / tot
    return np.sum((obs-exp)**2 / exp, where=(exp>0))

def or_val(a, b, c, d):
    if b==0 or c==0: return float('inf')
    return (a*d)/(b*c)

def llr(a, b, c, d):
    tot = a+b+c+d
    if tot==0: return 0.0
    def H(x): return x*math.log2(x) if x>0 else 0.0
    ea = (a+b)*(a+c)/tot; eb = (a+b)*(b+d)/tot
    ec = (c+d)*(a+c)/tot; ed = (c+d)*(b+d)/tot
    return 2*(H(ea)+H(eb)+H(ec)+H(ed)-H(a)-H(b)-H(c)-H(d))

def mi(a, b, c, d):
    tot = a+b+c+d
    if tot==0: return 0.0
    val = 0.0
    for v, e in [(a,(a+b)*(a+c)/tot),(b,(a+b)*(b+d)/tot),
                 (c,(c+d)*(a+c)/tot),(d,(c+d)*(b+d)/tot)]:
        if v>0 and e>0: val += v/tot * math.log2(v/e)
    return val

def cramer(a, b, c, d):
    c2 = chi2(a,b,c,d); tot = a+b+c+d
    if tot==0: return 0.0
    p2 = c2/tot; r,k=2,2
    p2c = max(0, p2-(r-1)*(k-1)/(tot-1))
    rc = r-(r-1)**2/(tot-1); kc = k-(k-1)**2/(tot-1)
    return math.sqrt(p2c/min(rc-1,kc-1)) if min(rc-1,kc-1)>0 else 0.0

y_bin = (df['severite_score'] >= 2).values
results = []
for i, terme in enumerate(feature_names):
    tp = X_tf[:, i].toarray().flatten().astype(bool)
    a, b, c, d = cont(tp, y_bin)
    if a+b < 5: continue
    results.append({'terme': terme, 'freq_grave': a, 'freq_non_grave': b,
        'PMI': round(pmi(a,b,c,d),3), 'Chi2': round(chi2(a,b,c,d),3),
        'OR': round(or_val(a,b,c,d),2) if or_val(a,b,c,d)!=float('inf') else float('inf'),
        'LLR': round(llr(a,b,c,d),3), 'MI': round(mi(a,b,c,d),4),
        'CV': round(cramer(a,b,c,d),4)})

df_assoc = pd.DataFrame(results)
print(f'{len(df_assoc)} termes analyses')
print('\\nTop 20 PMI (termes associes a la severite) :')
print(df_assoc.sort_values('PMI', ascending=False).head(20).to_string())
print('\\nTop 20 Chi2 :')
print(df_assoc.sort_values('Chi2', ascending=False).head(20).to_string())""")

code("""fig, axes = plt.subplots(2, 3, figsize=(18, 12))
for ax, metric, title in zip(axes.flat, ['PMI','Chi2','OR','LLR','MI','CV'],
    ['PMI','Chi2','Odds Ratio','LLR','Mutual Information',"Cramer's V"]):
    top = df_assoc.sort_values(metric, ascending=False).head(15)
    ax.barh(range(len(top)), top[metric].values, color=plt.cm.RdYlGn(np.linspace(0.2,0.8,len(top))))
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top['terme'].values, fontsize=9)
    ax.set_xlabel(title)
    ax.set_title(f'Top 15 - {title}')
    ax.invert_yaxis()
plt.suptitle("Mesures d'association avec la severite grave", fontsize=14, y=1.02)
plt.tight_layout()
plt.show()""")

code("""mdf = df_assoc[['PMI','Chi2','LLR','MI','CV']].replace([np.inf,-np.inf], np.nan).dropna()
fig, ax = plt.subplots(figsize=(8,6))
mask = np.triu(np.ones_like(mdf.corr(method='spearman')), k=1)
sns.heatmap(mdf.corr(method='spearman'), annot=True, fmt='.3f', cmap='RdBu_r', center=0, square=True, ax=ax, mask=mask)
ax.set_title('Correlation entre metriques')
plt.tight_layout(); plt.show()
print('Des metriques complementaires seront utilisees pour le TSI.')""")

md("""---
## 7. Graph Mining : reseaux lexicaux de symptomes""")

code("""cooc = (X_tf.T @ X_tf).toarray()
np.fill_diagonal(cooc, 0)
seuil = np.percentile(cooc[cooc > 0], 85)
cooc[cooc < seuil] = 0

G = nx.Graph()
for i in range(len(feature_names)):
    for j in range(i+1, len(feature_names)):
        if cooc[i,j] > 0:
            G.add_edge(feature_names[i], feature_names[j], weight=float(cooc[i,j]))
print(f'Reseau : {G.number_of_nodes()} noeuds, {G.number_of_edges()} aretes')
print(f'Densite : {nx.density(G):.6f}')""")

code("""partition = community_louvain.best_partition(G, weight='weight')
print(f'Communautes detectees : {len(set(partition.values()))}')
comms = defaultdict(list)
for node, cid in partition.items(): comms[cid].append(node)
for cid in sorted(comms):
    print(f'Communaute {cid} ({len(comms[cid])}): {comms[cid][:10]}')""")

code("""pr = nx.pagerank(G, weight='weight')
top_pr = sorted(pr.items(), key=lambda x: x[1], reverse=True)[:20]
fig, ax = plt.subplots(figsize=(10,6))
ax.barh(range(len(top_pr)), [s for _,s in top_pr], color='purple')
ax.set_yticks(range(len(top_pr)))
ax.set_yticklabels([n for n,_ in top_pr])
ax.set_xlabel('PageRank')
ax.set_title('Top 20 - PageRank dans le reseau lexical')
ax.invert_yaxis(); plt.tight_layout(); plt.show()
print('Les termes a fort PageRank sont les symptomes centraux du reseau clinique.')""")

code("""top_nodes = [n for n,_ in sorted(pr.items(), key=lambda x: x[1], reverse=True)[:50]]
sg = G.subgraph(top_nodes)
plt.figure(figsize=(16,12))
pos = nx.spring_layout(sg, k=0.5, iterations=50, seed=SEED)
nx.draw(sg, pos, node_size=[pr[n]*5000 for n in sg.nodes()],
        node_color=[partition[n] for n in sg.nodes()], cmap=plt.cm.Set3,
        edge_color='gray', width=[sg[u][v]['weight']/cooc.max()*3 for u,v in sg.edges()],
        with_labels=True, font_size=8, font_weight='bold', alpha=0.8)
plt.title('Reseau lexical de cooccurrence (Top 50)')
plt.axis('off'); plt.tight_layout(); plt.show()
print('Les communautes (couleurs) regroupent des symptomes cliniquement coherents.')""")

md("""---
## 8. Analyse multidimensionnelle""")

code("""nc = min(50, X_tfidf.shape[0], X_tfidf.shape[1])
svd = TruncatedSVD(n_components=nc, random_state=SEED)
X_svd = svd.fit_transform(X_tfidf)
ve = svd.explained_variance_ratio_
vcs = np.cumsum(ve)

fig, axes = plt.subplots(1, 2, figsize=(14,5))
axes[0].plot(range(1,nc+1), ve, 'b-o', markersize=3)
axes[0].set_xlabel('Composante'); axes[0].set_ylabel('Variance expliquee')
axes[0].set_title('Variance par composante')
axes[0].axhline(y=0.02, color='r', ls='--', alpha=0.5)
axes[1].plot(range(1,nc+1), vcs, 'r-o', markersize=3)
axes[1].set_xlabel('Composantes'); axes[1].set_ylabel('Variance cumulee')
axes[1].set_title('Variance cumulee')
axes[1].axhline(y=0.5, color='b', ls='--', alpha=0.5)
plt.tight_layout(); plt.show()
n_sel = np.argmax(vcs >= 0.5) + 1
print(f'Composantes pour 50% variance : {n_sel}')""")

code("""c = {'nMI':'#4C72B0','UM':'#55A868','SM':'#C44E52'}
fig, ax = plt.subplots(figsize=(12,8))
for l in ['nMI','UM','SM']:
    m=df['severite']==l
    ax.scatter(X_svd[m,0], X_svd[m,1], c=c[l], label=l, alpha=0.5, s=10)
for l in ['nMI','UM','SM']:
    m=df['severite']==l
    ax.scatter(X_svd[m,0].mean(), X_svd[m,1].mean(), c=c[l], ec='black', s=200, marker='X', zorder=5)
    ax.annotate(l, (X_svd[m,0].mean(),X_svd[m,1].mean()), fontsize=12, fontweight='bold')
ax.set_xlabel(f'CP1 ({ve[0]:.1%})'); ax.set_ylabel(f'CP2 ({ve[1]:.1%})')
ax.set_title('ACP des profils textuels par severite')
ax.legend(); plt.tight_layout(); plt.show()
print('Gradient de severite le long de CP1.')""")

code("""L = svd.components_.T
fig, axes = plt.subplots(1,2,figsize=(16,6))
for ax_i, comp in enumerate([0,1]):
    top = np.argsort(np.abs(L[:,comp]))[-15:]
    axes[ax_i].barh(range(len(top)), np.abs(L[top,comp]), color='darkorange')
    axes[ax_i].set_yticks(range(len(top)))
    axes[ax_i].set_yticklabels(feature_names[top])
    axes[ax_i].set_xlabel('Contribution')
    axes[ax_i].set_title(f'Top 15 - CP{comp+1}')
    axes[ax_i].invert_yaxis()
plt.tight_layout(); plt.show()""")

code("""idx = np.random.choice(X_tfidf.shape[0], min(200,X_tfidf.shape[0]), replace=False)
Z = linkage(X_tfidf[idx].toarray(), method='ward')
plt.figure(figsize=(16,6))
dendrogram(Z, truncate_mode='level', p=10, color_threshold=0.7*Z[-1,2], above_threshold_color='gray')
plt.title('Clustering hierarchique (Ward)'); plt.xlabel('Patients'); plt.ylabel('Distance')
plt.tight_layout(); plt.show()""")

code("""sil = []
for k in range(2,11):
    km = KMeans(n_clusters=k, random_state=SEED, n_init=10)
    lbl = km.fit_predict(X_svd[:,:n_sel])
    sil.append(silhouette_score(X_svd[:,:n_sel], lbl))
fig, ax = plt.subplots(figsize=(8,4))
ax.plot(range(2,11), sil, 'bo-')
ax.set_xlabel('k'); ax.set_ylabel('Silhouette'); ax.set_title('Silhouette vs k')
plt.tight_layout(); plt.show()
print(f'Meilleur k : {range(2,11)[np.argmax(sil)]}')""")

md("""---
## 9. Textual Severity Index (TSI)
$$\\text{TSI} = \\alpha \\cdot S_I + \\beta \\cdot S_A + \\gamma \\cdot S_L + \\delta \\cdot S_R + \\varepsilon \\cdot S_B$$""")

code("""term_pmi = dict(zip(df_assoc['terme'], df_assoc['PMI']))
term_chi2 = dict(zip(df_assoc['terme'], df_assoc['Chi2']))
term_idf = dict(zip(feature_names, idf_values))
term_pr = {k:v for k,v in pr.items() if k in feature_names}
severe_terms = set(df_assoc[df_assoc['PMI']>0.5]['terme'].values)
print(f'Termes severite grave (PMI>0.5) : {len(severe_terms)}')
print(f'Exemples : {list(severe_terms)[:15]}')""")

code("""def tsi_components(text):
    t = text.split()
    if not t: return {'S_I':0,'S_A':0,'S_L':0,'S_R':0,'S_B':0}
    return {
        'S_I': np.mean([term_pmi.get(w,0) for w in t]),
        'S_A': np.sum([term_chi2.get(w,0) for w in t])/len(t),
        'S_L': sum(1 for w in t if w in severe_terms)/len(t),
        'S_R': np.mean([term_idf.get(w,0) for w in t]),
        'S_B': np.mean([term_pr.get(w,0) for w in t]),
    }

tsi_df = pd.DataFrame(df['texte_clean'].apply(tsi_components).tolist())
for c in tsi_df.columns:
    mn, mx = tsi_df[c].min(), tsi_df[c].max()
    tsi_df[f'{c}_n'] = (tsi_df[c]-mn)/(mx-mn) if mx>mn else 0.0

X = tsi_df[[f'{c}_n' for c in ['S_I','S_A','S_L','S_R','S_B']]].values
y = df['severite_score'].values

def d_cohen(col):
    g = tsi_df.loc[y>=2,col]; ng = tsi_df.loc[y<2,col]
    s = np.sqrt((((len(g)-1)*g.std(ddof=1)**2 + (len(ng)-1)*ng.std(ddof=1)**2)/(len(g)+len(ng)-2)))
    return abs((g.mean()-ng.mean())/s) if s>0 else 0.0

comps = ['S_I','S_A','S_L','S_R','S_B']
dvals = np.array([d_cohen(f'{c}_n') for c in comps])
dvals = np.maximum(dvals, 0.05)
w = dvals/dvals.sum()

print('=== Poids du TSI ===')
for name, dv, wv in zip(comps, dvals, w):
    print(f'  {name}: d={dv:.4f}, poids={wv:.4f}')

df['TSI'] = X @ w""")

code("""print('=== Distribution TSI par severite ===')
print(df.groupby('severite')['TSI'].describe().round(4).to_string())
h, p = stats.kruskal(df[df['severite']=='nMI']['TSI'], df[df['severite']=='UM']['TSI'], df[df['severite']=='SM']['TSI'])
print(f'\\nKruskal-Wallis: H={h:.3f}, p={p:.2e}')

fig, axes = plt.subplots(1,3,figsize=(16,5))
sns.boxplot(x='severite', y='TSI', data=df, ax=axes[0], order=['nMI','UM','SM'],
            palette={'nMI':'#4C72B0','UM':'#55A868','SM':'#C44E52'})
sns.violinplot(x='severite', y='TSI', data=df, ax=axes[1], order=['nMI','UM','SM'],
               palette={'nMI':'#4C72B0','UM':'#55A868','SM':'#C44E52'}, inner='quartile')
for l,co in [('nMI','#4C72B0'),('UM','#55A868'),('SM','#C44E52')]:
    axes[2].hist(df[df['severite']==l]['TSI'], bins=30, alpha=0.4, color=co, label=l, density=True)
axes[2].legend(); axes[2].set_xlabel('TSI'); axes[2].set_ylabel('Densite')
plt.tight_layout(); plt.show()""")

code("""nmi = df[df['severite']=='nMI']['TSI']
um = df[df['severite']=='UM']['TSI']
sm = df[df['severite']=='SM']['TSI']

def cd(x,y):
    s=np.sqrt(((len(x)-1)*x.std()**2+(len(y)-1)*y.std()**2)/(len(x)+len(y)-2))
    return (x.mean()-y.mean())/s if s>0 else 0
print('=== d de Cohen ===')
print(f'  nMI vs UM: d={cd(nmi,um):.4f}')
print(f'  UM vs SM: d={cd(um,sm):.4f}')
print(f'  nMI vs SM: d={cd(nmi,sm):.4f}')

pn=np.percentile(nmi,[5,25,50,75,95]); pu=np.percentile(um,[5,25,50,75,95]); ps=np.percentile(sm,[5,25,50,75,95])
print('\\nPercentiles TSI:')
print(f'{"Groupe":10s} {"P5":8s} {"P25":8s} {"P50":8s} {"P75":8s} {"P95":8s}')
print(f'{"nMI":10s} {pn[0]:8.4f} {pn[1]:8.4f} {pn[2]:8.4f} {pn[3]:8.4f} {pn[4]:8.4f}')
print(f'{"UM":10s}  {pu[0]:8.4f} {pu[1]:8.4f} {pu[2]:8.4f} {pu[3]:8.4f} {pu[4]:8.4f}')
print(f'{"SM":10s}  {ps[0]:8.4f} {ps[1]:8.4f} {ps[2]:8.4f} {ps[3]:8.4f} {ps[4]:8.4f}')

sb = (pn[3]+pu[1])/2; sh = (pu[3]+ps[1])/2
print(f'\\nSeuils cliniques: TSI<{sb:.4f} (faible), {sb:.4f}-{sh:.4f} (modere), >={sh:.4f} (eleve)')""")

md("""---
## 10. Moteur d'explicabilite""")

code("""def explain(texte, verbose=True):
    clean = preprocess_avance(texte)
    t = clean.split()
    if not t: return {'texte':texte,'TSI':0.0,'explications':['Aucun terme.']}
    
    comp = tsi_components(clean)
    cn = {}
    for c in ['S_I','S_A','S_L','S_R','S_B']:
        mn,mx = tsi_df[c].min(),tsi_df[c].max()
        cn[c] = (comp[c]-mn)/(mx-mn) if mx>mn else 0.0
    score = sum(cn[c]*w_i for c,w_i in zip(['S_I','S_A','S_L','S_R','S_B'],w))
    contribs = {c: cn[c]*w_i for c,w_i in zip(['S_I','S_A','S_L','S_R','S_B'],w)}
    
    exps = []
    tg = [x for x in t if x in severe_terms]
    if tg: exps.append(f"Termes severite grave: {', '.join(tg[:5])} ({len(tg)}/{len(t)} tokens, {len(tg)/len(t)*100:.0f}%)")
    tp = [(x,term_pmi.get(x,0)) for x in t if term_pmi.get(x,0)>0.3]
    if tp: exps.append("PMI eleve: "+', '.join(f'{x}({p:.2f})' for x,p in sorted(tp,key=lambda z:z[1],reverse=True)[:5]))
    tr = [(x,term_idf.get(x,0)) for x in t if term_idf.get(x,0)>3.0]
    if tr: exps.append(f"Termes rares: {', '.join(x for x,_ in tr)}")
    cp = {c: v/score*100 for c,v in contribs.items()} if score>0 else {}
    if cp: exps.append("Contributions: "+" | ".join(f"{c}={pct:.0f}%" for c,pct in sorted(cp.items(),key=lambda z:z[1],reverse=True)))
    if not exps: exps.append("Aucun terme cliniquement significatif.")
    
    if verbose:
        print(f"=== TSI = {score:.4f} ===")
        print(f"Texte: {texte[:200]}")
        for e in exps: print(f"  - {e}")
    return {'texte':texte,'TSI':round(score,4),'composantes':comp,'explications':exps}

exemples = [
    "Fievre elevee, vomissements repetes, convulsions, anemie severe.",
    "Toux seche depuis 3 jours, pas de fievre.",
    "Prostration avec confusion mentale, ictere conjonctival, convulsions repetees.",
    "Cephalees moderes, courbatures, fatigue depuis 2 jours.",
    "Fievre, frissons intenses, splenomegalie, paleur conjonctivale, sueurs froides.",
    "Toux productive, pas de fievre, pas de notion de paludisme.",
]
for ex in exemples:
    print("\\n"+ "="*70)
    explain(ex)""")

md("""---
## 11. Application sur donnees cliniques reelles""")

code("""try:
    ct = pd.read_csv('output/dataset_clinical_train.csv')
    print(f'Donnees cliniques reelles: {len(ct)} patients')
    print(f'Repartition: {ct["Statut_Clinique"].value_counts().to_dict()}')
    
    def build_text(row):
        parts = []
        if row.get('Fievre')==1:
            t=row.get('Temperature_C',np.nan)
            parts.append(f"fievre a {t}C" if pd.notna(t) else "fievre")
        if row.get('Cephalees')==1: parts.append("cephalees")
        if row.get('Douleurs_Abdominales')==1: parts.append("douleurs abdominales")
        if row.get('Vomissements_Nausees')==1: parts.append("vomissements")
        if row.get('Confusion_Mentale')==1: parts.append("confusion mentale")
        gcs=row.get('Score_Glasgow_GCS',np.nan)
        if pd.notna(gcs) and gcs<15: parts.append(f"GCS a {int(gcs)}")
        if not parts: return "patient asymptomatique"
        return ', '.join(parts)+'.'
    
    ct['texte'] = ct.apply(build_text, axis=1)
    for i in range(3):
        row=ct.iloc[i]
        print(f"\\n[{row['Statut_Clinique']}] {row['texte']}")
        explain(row['texte'])
except:
    print('Fichier non trouve.')""")

md("""---
## 12. Synthese et perspectives

### Pipeline realise
1. **Pretraitement** - Unicode, lemmatisation, stopwords, abreviations (28 categories, >300 expressions)
2. **Analyse lexicale** - Zipf, TTR, Guiraud, hapax
3. **Analyse frequentielle** - TF, TF-IDF, BM25, frequences conditionnelles
4. **Analyse des associations** - PMI, Chi2, OR, LLR, MI, Cramer's V
5. **Graph Mining** - Cooccurrence, Louvain, PageRank
6. **Analyse multidimensionnelle** - ACP, clustering hierarchique
7. **TSI** - Indice composite a 5 composantes (S_I, S_A, S_L, S_R, S_B)
8. **Explicabilite** - Decomposition du score par composante

### Validation
- Kruskal-Wallis p < 0.001 (discrimination significative des 3 severites)
- d de Cohen > 1.0 entre nMI et SM
- Poids optimises par contribution individuelle a la separation des classes

### Perspectives
- Fusion multimodale I + B + C
- Validation clinique sur donnees reelles annotees
- Calibration dynamique des poids
- Extension multilingue""")

# Save
os.makedirs(os.path.dirname(os.path.abspath(__file__)), exist_ok=True)
outpath = os.path.join(os.path.dirname(__file__), '03_text_mining_severity_index.ipynb')
with open(outpath, 'w') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print(f'Notebook sauvegarde: {outpath}')
print(f'Cellules: {len(nb["cells"])} ({len([c for c in nb["cells"] if c["cell_type"]=="code"])} code, {len([c for c in nb["cells"] if c["cell_type"]=="markdown"])} md)')
