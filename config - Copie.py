# --- chemins (adapte-les) ---
PCD_DIR   = r"D:\LcasDataset\LCAS_20160523_1200_1218_pcd"
LABEL_DIR = r"D:\LcasDataset\LCAS_20160523_1200_1218_labels"

# DEBUG / LOGGING
DEBUG = True  # passe à False pour moins de logs

import logging
LOGGER_NAME = "lidar_kf"
_LOG_LEVEL = logging.DEBUG if DEBUG else logging.INFO
logging.basicConfig(
    level=_LOG_LEVEL,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)

def get_logger(name: str = None) -> logging.Logger:
    return logging.getLogger(name or LOGGER_NAME)

# --- affichage (pour viz.py) ---
WINDOW_SIZE = (1280, 720)
POINT_SIZE  = 1.0
COLOR_PED = (0.0, 1.0, 0.0)   # pedestrian
COLOR_GRP = (0.0, 0.4, 1.0)   # group
COLOR_DEF = (1.0, 1.0, 0.0)

# --- tempo lecture (pour main.py) ---
FPS_FIXED = 10.0

# ============================================================================
# PARAMÈTRES DU TRACKER (utilisés dans tracker.py)
# ============================================================================

# Méthode d'association
ASSOCIATION_METHOD = "gnn"  # "gnn"/"hungarian", "nearest_neighbour"/"nn", "nnjpda"
ADAPTIVE_GATING = False  # non utilisé dans tracker.py (gardé pour compatibilité avec main.py)

# Distance pour association (gating / RDI - Region of Data Interest)
# Autour de la position prédite, définit une zone de gating (RDI).
# Seules les détections dans cette RDI sont considérées pour l'association.
GATING_DIST = 0.38  # rayon fixe de la zone de gating autour de la position prédite (mètres)
# Note: valeur recommandée typique = 0.5m, mais peut être ajustée selon les besoins
DISTANCE_METRIC = "euclidean"  # "euclidean" ou "mahalanobis"
MAHALANOBIS_GATING_THRESHOLD = 9  # seuil Mahalanobis² pour gating (≈95% confiance 3D)
CLASS_MISMATCH_PENALTY = 0.5  # pénalité quand les classes ne correspondent pas

# Gestion des tracks
MIN_HITS = 2  # nombre minimum de détections pour confirmer un track (2 = assez permissif)
MAX_AGE = 20  # frames sans update avant suppression des tracks non confirmés (bon pour occlusions)
CLEAR_REMOVE_AGE = 40  # frames sans update avant suppression des tracks confirmés (très permissif)
HISTORY_MAX_LEN = 100  # longueur maximale de l'historique des positions (suffisant)

# Fusion de tracks (anti-doublons)
# IMPORTANT: MERGE_DISTANCE doit être >= GATING_DIST pour fusionner les tracks qui se chevauchent
MERGE_DISTANCE = 0.80  # distance pour fusionner deux tracks confirmés (augmenté pour être plus agressif)
MERGE_DISTANCE_UNCONFIRMED = 1.00  # distance pour fusionner tracks non confirmés (augmenté pour être plus agressif)
# IMPORTANT: MIN_TRACK_DISTANCE doit être >= GATING_DIST pour éviter les zones grises
# Si distance < GATING_DIST (0.38m): détection devrait être associée à un track existant
# Si distance > MIN_TRACK_DISTANCE: peut créer un nouveau track
# Si GATING_DIST <= distance <= MIN_TRACK_DISTANCE: zone grise où la détection est perdue
MIN_TRACK_DISTANCE = 0.30  # distance minimale pour créer un nouveau track (>= GATING_DIST=0.38m)
MERGE_VELOCITY_THRESHOLD = 0.50  # seuil de similarité de vitesse pour fusion (augmenté pour plus de tolérance)

# Type de filtre Kalman
FILTER_TYPE = "KF"  # "KF", "EKF", ou "UKF"

# Contraintes de vitesse pour piétons
PEDESTRIAN_SPEED_MIN = 1.1  # vitesse minimale de marche (m/s)
PEDESTRIAN_SPEED_MAX = 1.5  # vitesse maximale de marche (m/s)
PEDESTRIAN_SPEED_TYPICAL = 1.3  # vitesse typique de marche (m/s)
