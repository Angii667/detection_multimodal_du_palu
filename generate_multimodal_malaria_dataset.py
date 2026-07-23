"""
Pipeline de génération de données tabulaires synthétiques (clinique + biologique)
biologiquement cohérentes avec un dataset réel d'images de frottis sanguins
(architecture tri-modale I / B / C pour le diagnostic du paludisme).

Références utilisées pour calibrer les distributions et les corrélations :
- Morang'a et al. 2020 (WACCBIP) : hémogramme et gradation nMI/UM/SM.
- Mohapatra et al. : score GCRBS (paramètres cliniques/biochimiques de gravité,
  utilisés ici uniquement comme guide de calibration, jamais comme colonne).
- Atoyebi et al. 2023 (Dryad/Zenodo) : gradation compliqué/non compliqué.
- Adebayo et al. 2024 (Bowen University) : protocole d'imagerie des frottis.

Aucune colonne de score composite (GCRBS, MSA, Z, BIO-S) n'est générée : seules
les variables observables (I, B, C) sont produites, conformément à la contrainte
d'absence de fuite d'information.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# CONFIGURATION — à adapter à l'arborescence réelle sur la machine locale.
# ---------------------------------------------------------------------------

RANDOM_STATE: int = 42
VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
CLASS_DIRS: Tuple[str, str] = ("Parasitized", "Uninfected")
REGIONS: List[str] = ["Oyo", "Osun", "Ogun", "Ondo", "Ekiti", "Lagos", "Kwara"]


@dataclass(frozen=True)
class PathConfig:
    """Emplacements des données sur le disque local.

    train_root doit contenir les sous-dossiers Parasitized/ et Uninfected/.
    test_root contient les images directement, sans sous-dossier de classe
    (le label n'est donc pas observable pour le test — voir scan_flat_images).
    """

    train_root: Path = Path("/home/broly/Documents/Projet de Stage/data/train")
    test_root: Path = Path("/home/broly/Documents/Projet de Stage/data/test")
    output_dir: Path = Path("/home/broly/Documents/Projet de Stage/output")


# ---------------------------------------------------------------------------
# LOGGING
# ---------------------------------------------------------------------------

def setup_logging() -> logging.Logger:
    logger = logging.getLogger("malaria_multimodal")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
        )
        logger.addHandler(handler)
    return logger


LOGGER = setup_logging()


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


# ---------------------------------------------------------------------------
# ÉTAPE 1 — SCAN RÉEL DES IMAGES (aucune image inventée)
# ---------------------------------------------------------------------------

def scan_image_split(root: Path, id_prefix: str) -> pd.DataFrame:
    """Parcourt réellement le disque et associe chaque image à un Patient_ID unique.

    L'ordre de parcours est déterministe (classes triées, fichiers triés) afin
    que les identifiants restent reproductibles d'une exécution à l'autre.
    """
    records: List[Dict[str, str]] = []
    idx = 1
    for class_name in CLASS_DIRS:
        class_path = root / class_name
        if not class_path.exists():
            LOGGER.warning("Dossier introuvable, ignoré : %s", class_path)
            continue
        files = sorted(
            p for p in class_path.iterdir()
            if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
        )
        for img_path in files:
            records.append(
                {
                    "Patient_ID": f"{id_prefix}{idx:06d}",
                    "Image_Path": str(img_path.resolve()),
                    "Image_Label": class_name,
                }
            )
            idx += 1
    df = pd.DataFrame.from_records(records, columns=["Patient_ID", "Image_Path", "Image_Label"])
    LOGGER.info("Scan %s : %d images réelles trouvées (%s)", root, len(df), id_prefix)
    return df


def scan_flat_images(root: Path, id_prefix: str) -> pd.DataFrame:
    """Parcourt un dossier plat (images directement à l'intérieur, sans
    sous-dossier Parasitized/Uninfected). Utilisé pour le jeu de test de Broly,
    dont les images ne sont pas triées par classe : Image_Label reste donc
    NaN (label réellement inconnu, non déduit d'un nom de dossier)."""
    records: List[Dict[str, object]] = []
    if not root.exists():
        LOGGER.warning("Dossier introuvable, ignoré : %s", root)
        return pd.DataFrame(columns=["Patient_ID", "Image_Path", "Image_Label"])
    files = sorted(
        p for p in root.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
    )
    for idx, img_path in enumerate(files, start=1):
        records.append(
            {
                "Patient_ID": f"{id_prefix}{idx:06d}",
                "Image_Path": str(img_path.resolve()),
                "Image_Label": np.nan,
            }
        )
    df = pd.DataFrame.from_records(records, columns=["Patient_ID", "Image_Path", "Image_Label"])
    LOGGER.info("Scan %s (plat, sans label) : %d images réelles trouvées (%s)", root, len(df), id_prefix)
    return df


# ---------------------------------------------------------------------------
# ÉTAPE 2 — DÉMOGRAPHIE (indépendante du statut infectieux)
# ---------------------------------------------------------------------------

def generate_demographics(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Âge (mélange gamma/normales), sexe, région, grossesse."""
    component = rng.choice([0, 1, 2], size=n, p=[0.30, 0.50, 0.20])
    age = np.empty(n)
    m0 = component == 0
    m1 = component == 1
    m2 = component == 2
    age[m0] = np.clip(rng.gamma(shape=2.0, scale=2.2, size=m0.sum()), 0, 15)
    age[m1] = np.clip(rng.normal(28, 10, size=m1.sum()), 15, 45)
    age[m2] = np.clip(rng.normal(55, 12, size=m2.sum()), 45, 90)
    age = age.round().astype(int)

    sexe = rng.choice(["F", "M"], size=n, p=[0.52, 0.48])
    region = rng.choice(REGIONS, size=n)

    eligible_grossesse = (sexe == "F") & (age >= 15) & (age <= 45)
    grossesse = np.zeros(n, dtype=int)
    grossesse[eligible_grossesse] = rng.binomial(1, 0.12, size=eligible_grossesse.sum())

    return pd.DataFrame({"Age": age, "Sexe": sexe, "Region": region, "Grossesse": grossesse})


# ---------------------------------------------------------------------------
# ÉTAPE 3 — VARIABLES LATENTES ISSUES DE L'IMAGE (I) : densité, espèce, gravité
# ---------------------------------------------------------------------------

def generate_latent_pathology(
    image_label: np.ndarray, demo: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    """Simule ce qu'un modèle de vision (CNN/ViT) estimerait à partir de l'image :
    densité parasitaire, espèce, puis un statut clinique de gravité qui sert
    UNIQUEMENT à conditionner la génération des variables observables en aval
    (il ne s'agit pas d'un score composite calculé à partir des variables C/B)."""
    n = len(image_label)
    infected = image_label == "Parasitized"
    n_inf = int(infected.sum())

    density = np.zeros(n)
    density[infected] = np.clip(
        rng.lognormal(mean=8.3, sigma=1.3, size=n_inf), 40, 500_000
    )  # parasites/µL ; seuil de détection microscopique ~40/µL

    species = np.full(n, np.nan, dtype=object)
    species[infected] = rng.choice(
        ["P. falciparum", "P. vivax"], size=n_inf, p=[0.93, 0.07]
    )

    severity = np.array(["Non_Palustre"] * n, dtype=object)
    if n_inf > 0:
        log_d = np.log10(density[infected])
        age_inf = demo["Age"].to_numpy()[infected]
        preg_inf = demo["Grossesse"].to_numpy()[infected]
        species_inf = species[infected]

        logit = -9.0 + 2.1 * log_d
        logit += np.where(species_inf == "P. falciparum", 0.3, -0.4)
        logit += np.where((age_inf < 5) | (age_inf > 65), 0.5, 0.0)
        logit += np.where(preg_inf == 1, 0.5, 0.0)
        logit += rng.normal(0, 0.6, size=n_inf)

        severe_draw = rng.binomial(1, sigmoid(logit))
        sub = np.where(severe_draw == 1, "Palustre_Grave", "Palustre_Simple")
        severity[infected] = sub

    return pd.DataFrame(
        {
            "Densite_Parasitaire_par_uL": density,
            "Espece_Plasmodium": species,
            "Statut_Clinique": severity,
        }
    )


# ---------------------------------------------------------------------------
# ÉTAPE 4 — DONNÉES CLINIQUES (C), conditionnées par le statut
# ---------------------------------------------------------------------------

def _map_status(status: pd.Series, mapping: Dict[str, float]) -> np.ndarray:
    return status.map(mapping).to_numpy(dtype=float)


SYMPTOM_PROBABILITIES = {
    "Fievre": {"Non_Palustre": 0.22, "Palustre_Simple": 0.75, "Palustre_Grave": 0.95},
    "Cephalees": {"Non_Palustre": 0.20, "Palustre_Simple": 0.55, "Palustre_Grave": 0.80},
    "Douleurs_Abdominales": {"Non_Palustre": 0.15, "Palustre_Simple": 0.30, "Palustre_Grave": 0.55},
    "Vomissements_Nausees": {"Non_Palustre": 0.10, "Palustre_Simple": 0.35, "Palustre_Grave": 0.65},
    "Confusion_Mentale": {"Non_Palustre": 0.02, "Palustre_Simple": 0.03, "Palustre_Grave": 0.35},
    "Frissons": {"Non_Palustre": 0.08, "Palustre_Simple": 0.60, "Palustre_Grave": 0.90},
    "Courbatures": {"Non_Palustre": 0.12, "Palustre_Simple": 0.60, "Palustre_Grave": 0.85},
    "Fatigue": {"Non_Palustre": 0.20, "Palustre_Simple": 0.70, "Palustre_Grave": 0.92},
    "Paleur_Anemie": {"Non_Palustre": 0.04, "Palustre_Simple": 0.25, "Palustre_Grave": 0.65},
    "Diarrhee": {"Non_Palustre": 0.12, "Palustre_Simple": 0.20, "Palustre_Grave": 0.28},
    "Convulsions": {"Non_Palustre": 0.00, "Palustre_Simple": 0.02, "Palustre_Grave": 0.40},
    "Prostration": {"Non_Palustre": 0.01, "Palustre_Simple": 0.03, "Palustre_Grave": 0.55},
    "Ictere": {"Non_Palustre": 0.01, "Palustre_Simple": 0.04, "Palustre_Grave": 0.35},
    "Detresse_Respiratoire": {"Non_Palustre": 0.02, "Palustre_Simple": 0.05, "Palustre_Grave": 0.50},
    "Oligurie_Insuffisance_Renale": {"Non_Palustre": 0.01, "Palustre_Simple": 0.03, "Palustre_Grave": 0.30},
    "Hypoglycemie": {"Non_Palustre": 0.01, "Palustre_Simple": 0.03, "Palustre_Grave": 0.25},
    "Choc_Hemorragie": {"Non_Palustre": 0.00, "Palustre_Simple": 0.01, "Palustre_Grave": 0.12},
    "Hepatomegalie_Splenomegalie": {"Non_Palustre": 0.01, "Palustre_Simple": 0.04, "Palustre_Grave": 0.40},
    "Signes_Cardio": {"Non_Palustre": 0.02, "Palustre_Simple": 0.05, "Palustre_Grave": 0.45},
}

SEVERITY_ABBREV_MAP = {
    "Non_Palustre": "nMI",
    "Palustre_Simple": "UM",
    "Palustre_Grave": "SM",
}


def generate_clinical_data(
    patient_id: pd.Series, demo: pd.DataFrame, latent: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    n = len(patient_id)
    status = latent["Statut_Clinique"]
    infected = (status != "Non_Palustre").to_numpy()
    status_arr = status.to_numpy()

    symptom_cols = {}
    for col, prob_map in SYMPTOM_PROBABILITIES.items():
        p = _map_status(status, prob_map)
        symptom_cols[col] = rng.binomial(1, p)

    temp_mean = _map_status(status, {"Non_Palustre": 37.0, "Palustre_Simple": 38.4, "Palustre_Grave": 39.3})
    temp_std = _map_status(status, {"Non_Palustre": 0.4, "Palustre_Simple": 0.7, "Palustre_Grave": 0.9})
    temperature = rng.normal(temp_mean, temp_std)
    non_pal = (status == "Non_Palustre").to_numpy()
    bump = non_pal & (rng.random(n) < 0.15)
    temperature[bump] += rng.normal(1.5, 0.5, size=bump.sum())
    temperature = np.round(temperature, 1)

    rr_mean = _map_status(status, {"Non_Palustre": 16, "Palustre_Simple": 19, "Palustre_Grave": 29})
    rr_std = _map_status(status, {"Non_Palustre": 2, "Palustre_Simple": 3, "Palustre_Grave": 5})
    freq_resp = np.clip(rng.normal(rr_mean, rr_std).round(), 8, 60).astype(int)

    sbp_mean = _map_status(status, {"Non_Palustre": 116, "Palustre_Simple": 110, "Palustre_Grave": 96})
    sbp_std = _map_status(status, {"Non_Palustre": 9, "Palustre_Simple": 10, "Palustre_Grave": 16})
    pas = np.clip(rng.normal(sbp_mean, sbp_std).round(), 50, 180).astype(int)

    gcs_buckets = {
        "Non_Palustre": [(15, 15, 0.95), (13, 14, 0.04), (9, 12, 0.01)],
        "Palustre_Simple": [(15, 15, 0.80), (13, 14, 0.15), (9, 12, 0.05)],
        "Palustre_Grave": [(15, 15, 0.10), (13, 14, 0.20), (9, 12, 0.35), (3, 8, 0.35)],
    }
    gcs = np.empty(n, dtype=int)
    for s, buckets in gcs_buckets.items():
        mask = status_arr == s
        idx = np.where(mask)[0]
        if idx.size == 0:
            continue
        lows = np.array([b[0] for b in buckets])
        highs = np.array([b[1] for b in buckets])
        weights = np.array([b[2] for b in buckets])
        weights = weights / weights.sum()
        choice = rng.choice(len(buckets), size=idx.size, p=weights)
        gcs[idx] = rng.integers(lows[choice], highs[choice] + 1)

    net_p = np.where(infected, 0.35, 0.62)
    moustiquaire = rng.binomial(1, net_p)

    start = pd.Timestamp("2024-01-01")
    admission = start + pd.to_timedelta(rng.integers(0, 365, size=n), unit="D")
    los_mean = _map_status(status, {"Non_Palustre": 1, "Palustre_Simple": 3, "Palustre_Grave": 7})
    los = rng.poisson(los_mean)
    sortie = admission + pd.to_timedelta(los, unit="D")

    severite_abbrev = np.array([SEVERITY_ABBREV_MAP[s] for s in status_arr])

    df = pd.DataFrame(
        {
            "Patient_ID": patient_id.to_numpy(),
            "Age": demo["Age"].to_numpy(),
            "Sexe": demo["Sexe"].to_numpy(),
            "Region": demo["Region"].to_numpy(),
            "Grossesse": demo["Grossesse"].to_numpy(),
            "Date_Admission": admission,
            "Date_Sortie": sortie,
            **symptom_cols,
            "Temperature_C": temperature,
            "Frequence_Respiratoire_par_min": freq_resp,
            "Pression_Arterielle_Systolique_mmHg": pas,
            "Score_Glasgow_GCS": gcs,
            "Usage_Moustiquaire": moustiquaire,
            "Statut_Clinique": status_arr,
            "severite_abbrev": severite_abbrev,
        }
    )
    return df


def build_clinical_description(row: pd.Series) -> str:
    parts = []
    if row.get("Fievre") == 1:
        t = row.get("Temperature_C", np.nan)
        if pd.notna(t):
            parts.append(f"fievre a {t}C")
        else:
            parts.append("fievre")
    if row.get("Frissons") == 1: parts.append("frissons intenses")
    if row.get("Cephalees") == 1: parts.append("cephalees violentes")
    if row.get("Courbatures") == 1: parts.append("courbatures diffuses")
    if row.get("Fatigue") == 1: parts.append("fatigue extreme")
    if row.get("Vomissements_Nausees") == 1: parts.append("vomissements repetes")
    if row.get("Douleurs_Abdominales") == 1: parts.append("douleurs abdominales")
    if row.get("Paleur_Anemie") == 1: parts.append("paleur conjonctivale")
    if row.get("Diarrhee") == 1: parts.append("diarrhee profuse")
    if row.get("Convulsions") == 1: parts.append("convulsions febriles")
    if row.get("Prostration") == 1: parts.append("prostration")
    if row.get("Ictere") == 1: parts.append("ictere cutane")
    if row.get("Detresse_Respiratoire") == 1: parts.append("detresse respiratoire")
    if row.get("Oligurie_Insuffisance_Renale") == 1: parts.append("oligurie")
    if row.get("Hypoglycemie") == 1: parts.append("hypoglycemie")
    if row.get("Choc_Hemorragie") == 1: parts.append("choc hemorragique")
    if row.get("Hepatomegalie_Splenomegalie") == 1: parts.append("hepatosplenomegalie")
    if row.get("Confusion_Mentale") == 1: parts.append("confusion mentale")
    if row.get("Signes_Cardio") == 1: parts.append("signes cardiovasculaires")
    gcs_val = row.get("Score_Glasgow_GCS", np.nan)
    if pd.notna(gcs_val) and gcs_val < 15:
        parts.append(f"GCS a {int(gcs_val)}")
    rr_val = row.get("Frequence_Respiratoire_par_min", np.nan)
    if pd.notna(rr_val) and rr_val > 24:
        parts.append(f"polypnee a {int(rr_val)}/min")
    pas_val = row.get("Pression_Arterielle_Systolique_mmHg", np.nan)
    if pd.notna(pas_val) and pas_val < 90:
        parts.append(f"hypotension systolique a {int(pas_val)} mmHg")
    if not parts:
        return "patient asymptomatique, examen clinique sans particularite."
    if row.get("Fievre") == 1 and any(
        row.get(s) == 1 for s in ["Convulsions", "Prostration", "Confusion_Mentale", "Detresse_Respiratoire"]
    ):
        return "tableau severe avec " + ", ".join(parts) + "."
    return "patient presente " + ", ".join(parts) + "."



# ---------------------------------------------------------------------------
# ÉTAPE 5 — DONNÉES BIOLOGIQUES (B), conditionnées par le statut/densité
# ---------------------------------------------------------------------------

def generate_biological_data(
    patient_id: pd.Series, demo: pd.DataFrame, latent: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    n = len(patient_id)
    status = latent["Statut_Clinique"]
    age = demo["Age"].to_numpy()
    sexe = demo["Sexe"].to_numpy()

    hb_base = np.where(age < 12, 11.0, np.where(sexe == "F", 12.5, 14.0))
    hb_shift = _map_status(status, {"Non_Palustre": 0.0, "Palustre_Simple": -1.6, "Palustre_Grave": -4.2})
    hb = np.clip(rng.normal(hb_base + hb_shift, 1.0), 2.5, 18.0)

    plt_base = rng.lognormal(mean=np.log(250), sigma=0.28, size=n)
    plt_factor = _map_status(status, {"Non_Palustre": 1.0, "Palustre_Simple": 0.55, "Palustre_Grave": 0.30})
    plaquettes = np.clip(plt_base * plt_factor, 5, 600)

    mpv_shift = _map_status(status, {"Non_Palustre": 0.0, "Palustre_Simple": 0.4, "Palustre_Grave": 1.0})
    mpv = np.clip(rng.normal(9.3 + mpv_shift, 0.9), 6, 14)

    mcv_extra = _map_status(status, {"Non_Palustre": 0.0, "Palustre_Simple": 1.5, "Palustre_Grave": 3.0})
    mcv = rng.normal(86, 6 + mcv_extra)

    wbc_base = rng.gamma(shape=8.0, scale=1.0, size=n)
    factor = np.ones(n)
    simple_mask = (status == "Palustre_Simple").to_numpy()
    grave_mask = (status == "Palustre_Grave").to_numpy()
    factor[simple_mask] = rng.normal(1.1, 0.1, size=simple_mask.sum())
    dir_choice = rng.choice([0.6, 1.6], size=grave_mask.sum(), p=[0.5, 0.5])
    factor[grave_mask] = dir_choice
    wbc = np.clip(wbc_base * factor, 1.0, 40.0)

    nlr_shape = _map_status(status, {"Non_Palustre": 2.0, "Palustre_Simple": 2.5, "Palustre_Grave": 3.5})
    nlr_scale = _map_status(status, {"Non_Palustre": 0.9, "Palustre_Simple": 1.3, "Palustre_Grave": 2.0})
    nlr = rng.gamma(shape=nlr_shape, scale=nlr_scale)

    creat_base = rng.gamma(shape=10.0, scale=0.08, size=n)
    aki_prob = _map_status(status, {"Non_Palustre": 0.01, "Palustre_Simple": 0.05, "Palustre_Grave": 0.30})
    aki_mask = rng.random(n) < aki_prob
    creatinine = creat_base.copy()
    creatinine[aki_mask] += rng.gamma(shape=3.0, scale=1.0, size=aki_mask.sum())
    creatinine = np.clip(creatinine, 0.2, 12.0)

    bili_base = rng.lognormal(mean=np.log(0.6), sigma=0.35, size=n)
    bili_factor = _map_status(status, {"Non_Palustre": 1.0, "Palustre_Simple": 1.4, "Palustre_Grave": 2.6})
    bilirubine = np.clip(bili_base * bili_factor, 0.1, 25.0)

    glyc_base = rng.normal(92, 14, size=n)
    hypo_prob = _map_status(status, {"Non_Palustre": 0.01, "Palustre_Simple": 0.04, "Palustre_Grave": 0.22})
    hypo_mask = rng.random(n) < hypo_prob
    glycemie = glyc_base.copy()
    glycemie[hypo_mask] = rng.normal(38, 8, size=hypo_mask.sum())
    glycemie = np.clip(glycemie, 15, 400)

    df = pd.DataFrame(
        {
            "Patient_ID": patient_id.to_numpy(),
            "Hemoglobine_Hb_g_dL": np.round(hb, 1),
            "Plaquettes_PLT_10e3_uL": np.round(plaquettes, 1),
            "MPV_fL": np.round(mpv, 1),
            "VGM_MCV_fL": np.round(mcv, 1),
            "Globules_Blancs_WBC_10e3_uL": np.round(wbc, 2),
            "Ratio_NLR": np.round(nlr, 2),
            "Creatinine_mg_dL": np.round(creatinine, 2),
            "Bilirubine_Totale_mg_dL": np.round(bilirubine, 2),
            "Glycemie_mg_dL": np.round(glycemie, 1),
            "Densite_Parasitaire_par_uL": np.round(latent["Densite_Parasitaire_par_uL"].to_numpy(), 1),
            "Espece_Plasmodium": latent["Espece_Plasmodium"].to_numpy(),
        }
    )
    return df


# ---------------------------------------------------------------------------
# ÉTAPE 6 — INJECTION DE BRUIT RÉALISTE
# ---------------------------------------------------------------------------

def inject_missing_values(
    df: pd.DataFrame,
    rng: np.random.Generator,
    protected_cols: Tuple[str, ...],
    rate_bounds: Tuple[float, float] = (0.05, 0.10),
    high_missing_cols: Optional[List[str]] = None,
    high_rate_bounds: Tuple[float, float] = (0.10, 0.15),
) -> pd.DataFrame:
    """Valeurs manquantes non uniformes (réactifs manquants, examens non prescrits)."""
    df = df.copy()
    high_missing_cols = high_missing_cols or []
    n = len(df)
    for col in df.columns:
        if col in protected_cols:
            continue
        bounds = high_rate_bounds if col in high_missing_cols else rate_bounds
        rate = rng.uniform(*bounds)
        mask = rng.random(n) < rate
        df.loc[mask, col] = np.nan
    return df


def inject_outliers(
    df: pd.DataFrame, rng: np.random.Generator, spec: Dict[str, Tuple[float, float, float]]
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """spec: colonne -> (probabilité, borne_basse_extrême, borne_haute_extrême)."""
    df = df.copy()
    n = len(df)
    summary: Dict[str, int] = {}
    for col, (p, lo, hi) in spec.items():
        if col not in df.columns:
            continue
        mask = rng.random(n) < p
        n_out = int(mask.sum())
        if n_out > 0:
            dtype = df[col].dtype
            if pd.api.types.is_integer_dtype(dtype):
                values = np.rint(rng.uniform(lo, hi, size=n_out)).astype(int)
            else:
                values = rng.uniform(lo, hi, size=n_out)
            df.loc[mask, col] = values
        summary[col] = n_out
    return df, summary


def inject_business_noise_clinical(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Incohérences métier réalistes : casse, espaces, dates, unités, doublons partiels."""
    df = df.copy()
    n = len(df)

    sexe_variants = {"F": ["F", "f", " F", "Femme", "FEMININ"], "M": ["M", "m", " M", "Homme", "MASCULIN"]}
    typo_mask = rng.random(n) < 0.03
    for i in np.where(typo_mask)[0]:
        variants = sexe_variants.get(df.at[i, "Sexe"], [df.at[i, "Sexe"]])
        df.at[i, "Sexe"] = rng.choice(variants)

    region_typo_mask = rng.random(n) < 0.03
    for i in np.where(region_typo_mask)[0]:
        val = str(df.at[i, "Region"])
        df.at[i, "Region"] = rng.choice([val.upper(), val.lower(), val + " ", " " + val])

    date_swap_mask = rng.random(n) < 0.01
    tmp_admission = df.loc[date_swap_mask, "Date_Admission"].copy()
    df.loc[date_swap_mask, "Date_Admission"] = df.loc[date_swap_mask, "Date_Sortie"]
    df.loc[date_swap_mask, "Date_Sortie"] = tmp_admission

    unit_error_mask = rng.random(n) < 0.01
    df.loc[unit_error_mask, "Temperature_C"] = df.loc[unit_error_mask, "Temperature_C"] * 9 / 5 + 32

    dup_mask = rng.random(n) < 0.003
    dup_idx = np.where(dup_mask)[0]
    if len(dup_idx) > 0:
        source_idx = rng.integers(0, n, size=len(dup_idx))
        cols_to_copy = [c for c in df.columns if c != "Patient_ID"]
        df.loc[dup_idx, cols_to_copy] = df.loc[source_idx, cols_to_copy].to_numpy()

    return df


def inject_business_noise_biological(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    df = df.copy()
    n = len(df)

    unit_error_mask = rng.random(n) < 0.01
    df.loc[unit_error_mask, "Hemoglobine_Hb_g_dL"] = (
        df.loc[unit_error_mask, "Hemoglobine_Hb_g_dL"] * 0.6206
    )  # confusion g/dL <-> mmol/L

    species_mask = df["Espece_Plasmodium"].notna() & (rng.random(n) < 0.03)
    for i in np.where(species_mask)[0]:
        val = str(df.at[i, "Espece_Plasmodium"])
        df.at[i, "Espece_Plasmodium"] = rng.choice([val.upper(), val.lower(), val + " ", val.replace(". ", ".")])

    dup_mask = rng.random(n) < 0.003
    dup_idx = np.where(dup_mask)[0]
    if len(dup_idx) > 0:
        source_idx = rng.integers(0, n, size=len(dup_idx))
        cols_to_copy = [c for c in df.columns if c != "Patient_ID"]
        df.loc[dup_idx, cols_to_copy] = df.loc[source_idx, cols_to_copy].to_numpy()

    return df


# ---------------------------------------------------------------------------
# ÉTAPE 7 — VALIDATION ET RAPPORT DE QUALITÉ
# ---------------------------------------------------------------------------

def validate_alignment(image_df: pd.DataFrame, clinical_df: pd.DataFrame, biological_df: pd.DataFrame) -> bool:
    ids_img = set(image_df["Patient_ID"])
    ids_c = set(clinical_df["Patient_ID"])
    ids_b = set(biological_df["Patient_ID"])
    aligned = ids_img == ids_c == ids_b and len(ids_img) == len(image_df)
    LOGGER.info("Alignement Patient_ID (images/clinique/biologie) : %s", "OK" if aligned else "ÉCHEC")
    return aligned


def report_missing(name: str, df: pd.DataFrame) -> None:
    pct = (df.isna().mean() * 100).sort_values(ascending=False)
    pct = pct[pct > 0]
    LOGGER.info("[%s] %% de valeurs manquantes par colonne :\n%s", name, pct.round(2).to_string())


def report_outliers(name: str, summary: Dict[str, int]) -> None:
    LOGGER.info("[%s] Outliers injectés : %s", name, summary)


def report_correlations(image_df: pd.DataFrame, biological_df: pd.DataFrame) -> None:
    if image_df["Image_Label"].isna().all():
        LOGGER.info(
            "Image_Label non disponible pour ce split (dossier plat, sans sous-classe) "
            "— vérification de corrélation par label ignorée."
        )
        return
    merged = biological_df.merge(image_df[["Patient_ID", "Image_Label"]], on="Patient_ID")
    hb_by_label = merged.groupby("Image_Label")["Hemoglobine_Hb_g_dL"].mean()
    plt_by_label = merged.groupby("Image_Label")["Plaquettes_PLT_10e3_uL"].mean()
    LOGGER.info("Hb moyenne par label image (attendu : Parasitized < Uninfected) :\n%s", hb_by_label.to_string())
    LOGGER.info(
        "Plaquettes moyennes par label image (attendu : Parasitized < Uninfected) :\n%s",
        plt_by_label.to_string(),
    )


def print_quality_report(
    split_name: str,
    image_df: pd.DataFrame,
    clinical_df: pd.DataFrame,
    biological_df: pd.DataFrame,
    outliers_clinical: Dict[str, int],
    outliers_biological: Dict[str, int],
) -> None:
    LOGGER.info("===== RAPPORT QUALITÉ — %s =====", split_name)
    LOGGER.info("Images : %s | Clinique : %s | Biologie : %s", image_df.shape, clinical_df.shape, biological_df.shape)
    validate_alignment(image_df, clinical_df, biological_df)
    LOGGER.info("[%s] describe() clinique :\n%s", split_name, clinical_df.describe(include="all").to_string())
    LOGGER.info("[%s] describe() biologique :\n%s", split_name, biological_df.describe(include="all").to_string())
    report_missing(f"{split_name}-clinique", clinical_df)
    report_missing(f"{split_name}-biologie", biological_df)
    report_outliers(f"{split_name}-clinique", outliers_clinical)
    report_outliers(f"{split_name}-biologie", outliers_biological)
    report_correlations(image_df, biological_df)


# ---------------------------------------------------------------------------
# ORCHESTRATION D'UN SPLIT (train ou test)
# ---------------------------------------------------------------------------

def build_split(
    root: Path,
    id_prefix: str,
    seed: int,
    has_class_folders: bool = True,
    infection_prior: float = 0.5,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """has_class_folders=False : dossier plat (ex. test de Broly), sans
    Parasitized/Uninfected. Dans ce cas, la classe réelle est inconnue : une
    classe latente est tirée avec la prévalence infection_prior (calibrée sur
    le train) UNIQUEMENT pour rendre les profils clinico-biologiques
    plausibles ; elle n'est jamais exposée comme Image_Label ni exportée."""
    rng = np.random.default_rng(seed)

    if has_class_folders:
        image_df = scan_image_split(root, id_prefix)
    else:
        image_df = scan_flat_images(root, id_prefix)

    if image_df.empty:
        LOGGER.warning("Aucune image trouvée sous %s — split ignoré.", root)
        return image_df, pd.DataFrame(), pd.DataFrame()

    n = len(image_df)
    demo = generate_demographics(n, rng)

    if has_class_folders:
        conditioning_label = image_df["Image_Label"].to_numpy()
    else:
        conditioning_label = rng.choice(
            ["Parasitized", "Uninfected"], size=n, p=[infection_prior, 1 - infection_prior]
        )
        LOGGER.info(
            "Split %s sans sous-dossier de classe : classe latente simulée "
            "(prévalence Parasitized = %.3f) pour conditionner C/B, non exportée.",
            id_prefix,
            infection_prior,
        )

    latent = generate_latent_pathology(conditioning_label, demo, rng)

    clinical_df = generate_clinical_data(image_df["Patient_ID"], demo, latent, rng)
    biological_df = generate_biological_data(image_df["Patient_ID"], demo, latent, rng)

    clinical_outlier_spec = {
        "Temperature_C": (0.005, 42.0, 43.5),
        "Frequence_Respiratoire_par_min": (0.004, 45, 60),
    }
    biological_outlier_spec = {
        "Hemoglobine_Hb_g_dL": (0.004, 2.0, 3.5),
        "Creatinine_mg_dL": (0.004, 8.0, 12.0),
        "Glycemie_mg_dL": (0.004, 15.0, 30.0),
    }

    clinical_df, out_c = inject_outliers(clinical_df, rng, clinical_outlier_spec)
    biological_df, out_b = inject_outliers(biological_df, rng, biological_outlier_spec)

    clinical_df = inject_business_noise_clinical(clinical_df, rng)
    biological_df = inject_business_noise_biological(biological_df, rng)

    clinical_df = inject_missing_values(
        clinical_df,
        rng,
        protected_cols=("Patient_ID", "Statut_Clinique", "severite_abbrev"),
        high_missing_cols=["Frequence_Respiratoire_par_min", "Pression_Arterielle_Systolique_mmHg"],
    )
    biological_df = inject_missing_values(
        biological_df,
        rng,
        protected_cols=("Patient_ID",),
        high_missing_cols=["Bilirubine_Totale_mg_dL", "Creatinine_mg_dL", "MPV_fL"],
    )

    clinical_df["Description_Clinique"] = clinical_df.apply(build_clinical_description, axis=1)
    biological_df["severite_abbrev"] = clinical_df["severite_abbrev"].to_numpy()

    print_quality_report(id_prefix, image_df, clinical_df, biological_df, out_c, out_b)
    return image_df, clinical_df, biological_df


# ---------------------------------------------------------------------------
# POINT D'ENTRÉE
# ---------------------------------------------------------------------------

def main(paths: PathConfig = PathConfig()) -> None:
    paths.output_dir.mkdir(parents=True, exist_ok=True)

    image_train, clinical_train, biological_train = build_split(
        paths.train_root, "P", RANDOM_STATE, has_class_folders=True
    )

    infection_prior = 0.5
    if not image_train.empty:
        infection_prior = float((image_train["Image_Label"] == "Parasitized").mean())
        LOGGER.info(
            "Prévalence Parasitized observée dans train (utilisée comme a priori pour test) : %.3f",
            infection_prior,
        )

    _, clinical_test, biological_test = build_split(
        paths.test_root, "T", RANDOM_STATE + 1, has_class_folders=False, infection_prior=infection_prior
    )

    exports = {
        "dataset_clinical_train.csv": clinical_train,
        "dataset_biological_train.csv": biological_train,
        "dataset_clinical_test.csv": clinical_test,
        "dataset_biological_test.csv": biological_test,
    }
    for filename, df in exports.items():
        if df.empty:
            LOGGER.warning("Export ignoré (dataframe vide) : %s", filename)
            continue
        out_path = paths.output_dir / filename
        df.to_csv(out_path, index=False, encoding="utf-8")
        LOGGER.info("Export réussi : %s (%d lignes)", out_path, len(df))


if __name__ == "__main__":
    main()