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
POINT_SIZE  = 2.0

# couleurs
COLOR_PED = (0.0, 1.0, 0.0)   # pedestrian (vert)
COLOR_GRP = (0.0, 0.6, 1.0)   # group (bleu plus foncé pour mieux distinguer)
COLOR_DEF = (1.0, 1.0, 0.0)

# --- tempo lecture ---
FPS_FIXED          = 10.0
REALTIME_DEFAULT   = True
TIME_SCALE_DEFAULT = 1.0
DT_CLAMP           = (0.005, 0.2)  # borne min/max pour dt

# --- tracking ---
# Association methods: "hungarian" (or "gnn" for Global Nearest Neighbor), "nearest_neighbour" (or "nn"), "nnjpda"
ASSOCIATION_METHOD = "hungarian"
DATA_ASSOCIATION_METHOD = ASSOCIATION_METHOD  # Alias for consistency

# Gating / association
GATING_DIST = 0.38   # m (base gating distance)
MAX_AGE     = 60    # frames sans asso avant suppression
ADAPTIVE_GATING = True  # Use adaptive gating based on track uncertainty

# --- filter ---
FILTER_TYPE = "KF"  # (sur CV linéaire, UKF n'apporte souvent rien)
