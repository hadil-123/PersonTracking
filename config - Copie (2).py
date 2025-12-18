# -*- coding: utf-8 -*-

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

# --- affichage ---
WINDOW_SIZE = (1280, 720)
POINT_SIZE  = 1.0

# couleurs
COLOR_PED = (0.0, 1.0, 0.0)   # pedestrian
COLOR_GRP = (0.0, 0.4, 1.0)   # group
COLOR_DEF = (1.0, 1.0, 0.0)

# --- tempo lecture ---
FPS_FIXED          = 10.0
REALTIME_DEFAULT   = False
TIME_SCALE_DEFAULT = 1.0
DT_CLAMP           = (0.005, 0.2)  # borne min/max pour dt

# --- tracking ---
# Association methods: "hungarian" (or "gnn" for Global Nearest Neighbor), "nearest_neighbour" (or "nn"), "nnjpda"
ASSOCIATION_METHOD = "hungarian"

# Gating / association
GATING_DIST   = 0.35      # ↓ plus strict
MAX_DISTANCE  = 0.35      # utile si tu testes NN
ADAPTIVE_GATING = False

# Track management
MAX_AGE = 3               # ↓ supprime vite les tracks non confirmés
CLEAR_REMOVE_AGE = 10     # ↓ supprime plus vite les tracks confirmés fantômes
MIN_HITS = 3              # ↑ confirme seulement si stable (réduit FP)
HISTORY_MAX_LEN = 100

# Merge / anti-doublons
MERGE_DISTANCE = 0.30
MERGE_DISTANCE_UNCONFIRMED = 0.55
MIN_TRACK_DISTANCE = 0.45         # ↑ empêche de spawn trop près d'un track existant
MERGE_VELOCITY_THRESHOLD = 0.35   # ↓ plus strict sur la similarité de vitesse

CLASS_MISMATCH_PENALTY = 1000.0

# --- filter ---
FILTER_TYPE = "UKF"  # (sur CV linéaire, UKF n'apporte souvent rien)
