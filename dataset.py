# -*- coding: utf-8 -*-
import os
import glob
import struct
import numpy as np
from typing import List, Tuple, Dict, Optional
from config import get_logger

log = get_logger("dataset")

# -----------------------------
# Utilitaires timestamp/filtrage
# -----------------------------
def _float_ts_from_name(path: str) -> float:
    """
    Convertit le nom de fichier (sans extension) en float.
    Ex: "1464001237.670017000" -> 1464001237.670017000
        "1464001237_670017000" -> 1464001237.670017000
    Si impossible -> 0.0 (avec un warning).
    """
    base = os.path.splitext(os.path.basename(path))[0].replace("_", ".")
    try:
        return float(base)
    except Exception:
        log.warning("Nom de fichier non convertible en timestamp: %s", os.path.basename(path))
        return 0.0


def _is_pcd(path: str) -> bool:
    """Vrai si l'extension est .pcd (insensible à la casse)."""
    return os.path.splitext(path)[1].lower() == ".pcd"


# -----------------------------
# Dataset
# -----------------------------
class DatasetPCD:
    """
    Liste triée (path, ts) et lecture robuste des points PCD.
    - Scan UNIQUEMENT le dossier racine (pas de récursif).
    - Déduplique par base de nom (1 fichier/frame).
    - Tri par timestamp numérique issu du nom.
    """

    def __init__(self, pcd_dir: str):
        self.items: List[Tuple[str, float]] = self._scan(pcd_dir)
        log.info(
            "Dataset chargé: %d fichiers .pcd uniques (après déduplication)",
            len(self.items),
        )

    # -----------------------------
    # Scan + dédup + tri
    # -----------------------------
    @staticmethod
    def _scan(folder: str) -> List[Tuple[str, float]]:
        """
        - Récupère *.pcd et *.PCD dans le DOSSIER RACINE seulement
          (PAS de sous-dossiers pour éviter les doublons).
        - Supprime les doublons par 'basename' (sans extension).
        - Tri par timestamp (float) dérivé du nom.
        - Retour: liste [(path, ts), ...]
        """
        if not os.path.isdir(folder):
            log.error("PCD_DIR introuvable: %s", folder)
            return []

        # 1) Récupérer uniquement au niveau racine (pas de **/ recursive)
        raw_files = glob.glob(os.path.join(folder, "*.pcd")) + \
                    glob.glob(os.path.join(folder, "*.PCD"))

        # 2) Filtrer les fichiers non .pcd (par sécurité) et normaliser les chemins
        raw_files = [os.path.normpath(p) for p in raw_files if _is_pcd(p)]
        raw_count = len(raw_files)

        if raw_count == 0:
            log.warning("Aucun .pcd trouvé dans: %s", folder)
            return []

        # 3) Déduplication par 'basename' (sans extension)
        #    En cas de duplicat (même base), on garde le dernier rencontré (ou le premier, au choix).
        #    Ici, on garde le premier rencontré pour la stabilité.
        unique_by_base: Dict[str, str] = {}
        duplicates: Dict[str, int] = {}

        for p in sorted(raw_files):  # tri alpha pour stabiliser le "premier"
            base_noext = os.path.splitext(os.path.basename(p))[0]
            if base_noext not in unique_by_base:
                unique_by_base[base_noext] = p
            else:
                duplicates[base_noext] = duplicates.get(base_noext, 1) + 1

        unique_paths = list(unique_by_base.values())
        uniq_count = len(unique_paths)
        removed = raw_count - uniq_count

        if removed > 0:
            # Montrer un petit aperçu des doublons retirés
            some = ", ".join(list(duplicates.keys())[:5])
            if len(duplicates) > 5:
                some += ", ..."
            log.info(
                "Déduplication: %d brut -> %d uniques (doublons retirés: %d). Exemples de bases dupliquées: %s",
                raw_count, uniq_count, removed, some if some else "—",
            )
        else:
            log.info("Aucun doublon détecté (%d fichiers).", raw_count)

        # 4) Construire la liste (path, ts) + tri par ts
        outs = [(p, _float_ts_from_name(p)) for p in unique_paths]
        outs.sort(key=lambda x: x[1])
        return outs


    # -----------------------------
    # Lecture des points
    # -----------------------------
    @staticmethod
    def read_points(path: str) -> np.ndarray:
        """Legacy method - use read_points_with_intensity instead."""
        pts, _ = DatasetPCD.read_points_with_intensity(path)
        return pts
 
    @staticmethod
    def read_points_with_intensity(path: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Lecture .pcd avec intensité:
        - Essaie Open3D si disponible.
        - Sinon fallback ASCII: parse des lignes après 'DATA'.
        Retourne (points, intensities) où:
        - points: np.ndarray (N,3) float32
        - intensities: np.ndarray (N,) float32 ou None si pas d'intensité
        """
        # 1) Open3D (rapide/robuste si présent, supporte binaire et ASCII)
        open3d_available = False
        try:
            import open3d as o3d
            open3d_available = True
        except (ImportError, AttributeError):
            log.debug("Open3D not available, will try ASCII fallback")
        
        # Variable to store points from Open3D if we get them but no intensities
        pts_from_open3d = None
        
        if open3d_available:
            # Try multiple Open3D reading methods
            methods = [
                lambda p: o3d.io.read_point_cloud(p),
                lambda p: o3d.io.read_point_cloud(p, format='pcd'),
                lambda p: o3d.io.read_point_cloud(p, remove_nan_points=True, remove_infinite_points=True),
            ]
            
            for method_idx, method in enumerate(methods):
                try:
                    log.debug("Trying Open3D method %d for: %s", method_idx + 1, os.path.basename(path))
                    pcd = method(path)
                    
                    if pcd is None:
                        log.warning("Open3D method %d returned None", method_idx + 1)
                        continue
                    
                    pts = np.asarray(pcd.points, dtype=np.float32)
                    if pts is None or pts.size == 0:
                        log.warning("Open3D method %d: PCD vide", method_idx + 1)
                        continue
                    
                    log.info("Open3D method %d: Loaded %d points", method_idx + 1, len(pts))
                    
                    # DIRECT METHOD: Try to get intensities from the point cloud data
                    # Open3D might store intensities differently
                    intensities = None
                    
                    # Method 1: Direct intensities attribute
                    if hasattr(pcd, 'intensities'):
                        try:
                            ints = pcd.intensities
                            if ints is not None and len(ints) > 0:
                                intensities = np.asarray(ints, dtype=np.float32)
                                log.info("Open3D: Found intensities via 'intensities' attribute, shape=%s, range=[%.3f, %.3f]", 
                                       intensities.shape, intensities.min(), intensities.max())
                        except Exception as e:
                            log.debug("Open3D: Error accessing intensities attribute: %s", repr(e))
                    
                    # Method 2: has_intensities() method (newer API)
                    if intensities is None and hasattr(pcd, 'has_intensities'):
                        try:
                            if pcd.has_intensities():
                                intensities = np.asarray(pcd.intensities, dtype=np.float32)
                                log.info("Open3D: Found intensities via has_intensities(), shape=%s, range=[%.3f, %.3f]", 
                                       intensities.shape, intensities.min(), intensities.max())
                        except Exception as e:
                            log.debug("Open3D: Error with has_intensities(): %s", repr(e))
                    
                    # Method 3: Check if intensity is stored in colors (grayscale)
                    if intensities is None and hasattr(pcd, 'colors'):
                        try:
                            colors = np.asarray(pcd.colors, dtype=np.float32)
                            if colors is not None and colors.shape[0] == len(pts) and colors.shape[1] >= 3:
                                # Convert RGB to intensity (use red channel as intensity)
                                intensities = colors[:, 0]
                                log.info("Open3D: Using color channel as intensity, shape=%s, range=[%.3f, %.3f]", 
                                       intensities.shape, intensities.min(), intensities.max())
                        except Exception as e:
                            log.debug("Open3D: Error accessing colors: %s", repr(e))
                    
                    # If we have both points and intensities, return early
                    if intensities is not None:
                        return pts, intensities
                    
                    # If we get here, we have points but no intensities - save points for ASCII parsing
                    log.debug("Open3D: No intensity found, will parse intensities from ASCII")
                    pts_from_open3d = pts
                    break  # Exit loop, we have points, will parse intensities from ASCII
                    
                except Exception as e:
                    log.debug("Open3D method %d failed: %s", method_idx + 1, repr(e))
                    if method_idx == len(methods) - 1:
                        # Last method failed
                        log.warning(
                            "All Open3D methods failed (%s), fallback ASCII pour %s",
                            repr(e), os.path.basename(path)
                        )
                    continue

        # 2) Fallback ASCII - parse header to find fields
        # pts_from_open3d is already set above if Open3D loaded points but no intensities
        data = []
        intensities = []
        fields = []
        intensity_idx = -1
        data_format = "ascii"
        
        try:
            with open(path, "r", errors="ignore") as f:
                lines = f.readlines()
            
            data_start_idx = 0
            # Parse header
            for idx, L in enumerate(lines):
                L_stripped = L.strip().lower()
                log.debug("PCD header line %d: %s", idx, L_stripped[:80])
                
                if L_stripped.startswith("fields"):
                    # Extract field names
                    parts = L.split()
                    if len(parts) > 1:
                        fields = parts[1:]
                        log.info("PCD fields found: %s", fields)
                        # Find intensity column index
                        intensity_idx = -1
                        for i, f in enumerate(fields):
                            if f.lower() in ["intensity", "i"]:
                                intensity_idx = i
                                break
                        log.debug("PCD fields: %s, intensity_idx: %d", fields, intensity_idx)
                elif L_stripped.startswith("data"):
                    # Check if binary or ascii
                    data_line = L.strip().split()
                    if len(data_line) > 1 and data_line[1].lower() == "binary":
                        data_format = "binary"
                        log.warning("PCD binary format not fully supported, trying ASCII fallback")
                    data_start_idx = idx + 1
                    log.debug("Data starts at line %d, format: %s", data_start_idx, data_format)
                    break
            
            # If we couldn't find fields, assume standard: x y z intensity
            if not fields:
                fields = ["x", "y", "z", "intensity"]
                intensity_idx = 3
                log.warning("No fields found in PCD header, assuming standard: x y z intensity")
            
            # Parse data (ASCII or binary)
            if data_format == "binary":
                # Binary format - parse binary data directly
                if intensity_idx < 0:
                    log.warning("Binary PCD format but intensity field not found in header")
                    if pts_from_open3d is not None:
                        return pts_from_open3d, None
                    else:
                        raise RuntimeError(f"PCD binary format: intensity field not found in {os.path.basename(path)}")
                
                # Parse header to get sizes, types, counts, and point count
                sizes = []
                types = []
                counts = []
                point_count = 0
                
                # Parse header info from already-read lines
                for L in lines:
                    L_stripped = L.strip().lower()
                    if L_stripped.startswith("size"):
                        parts = L.split()
                        if len(parts) > 1:
                            sizes = [int(x) for x in parts[1:]]
                    elif L_stripped.startswith("type"):
                        parts = L.split()
                        if len(parts) > 1:
                            types = parts[1:]
                    elif L_stripped.startswith("count"):
                        parts = L.split()
                        if len(parts) > 1:
                            counts = [int(x) for x in parts[1:]]
                    elif L_stripped.startswith("points"):
                        parts = L.split()
                        if len(parts) > 1:
                            point_count = int(parts[1])
                
                if not sizes or not types or not counts or point_count == 0:
                    log.error("Cannot parse binary PCD: missing header information (sizes=%s, types=%s, counts=%s, points=%d)", 
                             sizes, types, counts, point_count)
                    if pts_from_open3d is not None:
                        return pts_from_open3d, None
                    else:
                        raise RuntimeError(f"PCD binary format: incomplete header in {os.path.basename(path)}")
                
                # Verify we have enough info
                if len(sizes) != len(fields) or len(types) != len(fields) or len(counts) != len(fields):
                    log.error("Header mismatch: fields=%d, sizes=%d, types=%d, counts=%d", 
                             len(fields), len(sizes), len(types), len(counts))
                    if pts_from_open3d is not None:
                        return pts_from_open3d, None
                    else:
                        raise RuntimeError(f"PCD binary format: header mismatch in {os.path.basename(path)}")
                
                # Calculate point stride (total bytes per point)
                point_stride = sum(s * c for s, c in zip(sizes, counts))
                
                # Calculate offset to intensity field
                intensity_offset = 0
                for i in range(intensity_idx):
                    intensity_offset += sizes[i] * counts[i]
                
                # Get intensity field size (should be 4 bytes for float32)
                intensity_size = sizes[intensity_idx] * counts[intensity_idx]
                
                log.debug("Binary PCD parsing: point_count=%d, point_stride=%d, intensity_idx=%d, intensity_offset=%d, intensity_size=%d",
                         point_count, point_stride, intensity_idx, intensity_offset, intensity_size)
                
                # Read binary data
                try:
                    with open(path, "rb") as f:
                        # Skip to data start (after header)
                        while True:
                            line = f.readline()
                            if line.startswith(b'DATA'):
                                break
                        data_start_pos = f.tell()
                        
                        # Verify we have the right number of points
                        if pts_from_open3d is not None:
                            if len(pts_from_open3d) != point_count:
                                log.warning("Point count mismatch: Open3D=%d, header=%d, using Open3D count", 
                                          len(pts_from_open3d), point_count)
                                point_count = len(pts_from_open3d)
                        
                        # Read intensities
                        intensities_list = []
                        for i in range(point_count):
                            # Seek to intensity position in this point
                            f.seek(data_start_pos + i * point_stride + intensity_offset)
                            # Read intensity (float32, 4 bytes typically)
                            intensity_bytes = f.read(intensity_size)
                            if len(intensity_bytes) == intensity_size:
                                if intensity_size == 4:
                                    intensity_value = struct.unpack('f', intensity_bytes)[0]
                                elif intensity_size == 8:
                                    intensity_value = struct.unpack('d', intensity_bytes)[0]
                                else:
                                    # Try as float32 anyway
                                    intensity_value = struct.unpack('f', intensity_bytes[:4])[0]
                                intensities_list.append(intensity_value)
                            else:
                                log.warning("Failed to read intensity for point %d", i)
                                intensities_list.append(0.0)
                        
                        intensities_arr = np.array(intensities_list, dtype=np.float32)
                        log.info("Successfully parsed intensities from binary PCD: %d points, range=[%.3f, %.3f]", 
                                len(intensities_arr), intensities_arr.min(), intensities_arr.max())
                        
                        if pts_from_open3d is not None:
                            if len(pts_from_open3d) == len(intensities_arr):
                                return pts_from_open3d, intensities_arr
                            else:
                                log.warning("Point/intensity count mismatch: %d points vs %d intensities", 
                                          len(pts_from_open3d), len(intensities_arr))
                                return pts_from_open3d, None
                        else:
                            # We need to read points too, but that's complex - return None for now
                            log.warning("Binary PCD: points not loaded from Open3D, cannot parse points from binary")
                            return None, intensities_arr
                            
                except Exception as e:
                    log.error("Failed to parse binary PCD intensities: %s", repr(e))
                    import traceback
                    log.debug(traceback.format_exc())
                    if pts_from_open3d is not None:
                        return pts_from_open3d, None
                    else:
                        raise RuntimeError(f"PCD binary format: failed to parse {os.path.basename(path)}")
            
            # ASCII format parsing
            # If we already have points from Open3D, only parse intensities
            if pts_from_open3d is not None and len(pts_from_open3d) > 0:
                # We already have points from Open3D, just parse intensities
                log.debug("Parsing intensities only (points already loaded from Open3D)")
                lines_parsed = 0
                for L in lines[data_start_idx:]:
                    L = L.strip()
                    if not L:  # Skip empty lines
                        continue
                    sp = L.split()
                    if len(sp) >= 3:
                        try:
                            # Get intensity - try multiple possible columns
                            intensity_value = 0.0
                            if intensity_idx >= 0 and len(sp) > intensity_idx:
                                try:
                                    intensity_value = float(sp[intensity_idx])
                                except (ValueError, IndexError):
                                    intensity_value = 0.0
                            elif len(sp) > 3:  # Fallback: assume 4th column is intensity
                                try:
                                    intensity_value = float(sp[3])
                                except (ValueError, IndexError):
                                    intensity_value = 0.0
                            intensities.append(intensity_value)
                            lines_parsed += 1
                            if lines_parsed >= len(pts_from_open3d):
                                break  # Stop when we have enough intensities
                        except (ValueError, IndexError) as e:
                            if lines_parsed < 10:  # Only log first few errors
                                log.debug("Skipping corrupted intensity line %d: %s", lines_parsed, str(e)[:50])
                            continue
            else:
                # Parse both points and intensities
                lines_parsed = 0
                for L in lines[data_start_idx:]:
                    L = L.strip()
                    if not L:  # Skip empty lines
                        continue
                    sp = L.split()
                    if len(sp) >= 3:
                        try:
                            # Always get x, y, z from first 3 columns
                            x, y, z = float(sp[0]), float(sp[1]), float(sp[2])
                            data.append([x, y, z])
                            lines_parsed += 1
                            
                            # Get intensity - try multiple possible columns
                            intensity_value = 0.0
                            if intensity_idx >= 0 and len(sp) > intensity_idx:
                                try:
                                    intensity_value = float(sp[intensity_idx])
                                except (ValueError, IndexError):
                                    intensity_value = 0.0
                            elif len(sp) > 3:  # Fallback: assume 4th column is intensity
                                try:
                                    intensity_value = float(sp[3])
                                except (ValueError, IndexError):
                                    intensity_value = 0.0
                            intensities.append(intensity_value)
                        except (ValueError, IndexError) as e:
                            # On ignore les lignes corrompues
                            if lines_parsed < 10:  # Only log first few errors
                                log.debug("Skipping corrupted line %d: %s", lines_parsed, str(e)[:50])
                            continue
            
            log.debug("Parsed %d data lines from ASCII PCD", lines_parsed)
                            
        except Exception as e:
            log.exception("Error parsing PCD file: %s", os.path.basename(path))
            raise RuntimeError(f"PCD illisible (erreur IO): {os.path.basename(path)} | {e}")

        # Use points from Open3D if available, otherwise use parsed data
        if pts_from_open3d is not None:
            pts = pts_from_open3d
        else:
            pts = np.asarray(data, dtype=np.float32)
        
        if pts.size == 0:
            raise RuntimeError(f"PCD illisible (vide): {os.path.basename(path)}")
        
        log.debug("Final: %d points, %d intensities", len(pts), len(intensities))
        
        # Return intensities if we found any and they match the point count
        if len(intensities) == len(pts) and len(intensities) > 0:
            intensities_arr = np.asarray(intensities, dtype=np.float32)
            # Check if intensities are not all zeros
            if not np.all(intensities_arr == 0):
                log.info("Successfully loaded intensities: %d points, range=[%.3f, %.3f]", 
                        len(intensities_arr), intensities_arr.min(), intensities_arr.max())
                return pts, intensities_arr
            else:
                log.warning("Intensities are all zeros, returning None")
                return pts, None
        else:
            if len(intensities) > 0:
                log.warning("Intensity count mismatch: %d intensities vs %d points", len(intensities), len(pts))
            return pts, None

    @staticmethod
    def debug_pcd_format(path: str) -> None:
        """Debug function to see PCD file format."""
        try:
            with open(path, 'r', errors='ignore') as f:
                lines = f.readlines()[:20]  # First 20 lines
            
            log.info(f"\n=== DEBUG PCD FORMAT: {os.path.basename(path)} ===")
            for i, line in enumerate(lines):
                log.info(f"{i:3}: {line.rstrip()}")
            log.info("="*50)
            
        except Exception as e:
            log.error(f"Debug failed: {e}")

    @staticmethod
    def read_points_with_intensity_fast(path: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Lecture SIMPLIFIÉE des fichiers PCD - force l'ASCII parsing.
        Alternative rapide qui ignore Open3D et parse directement le fichier ASCII.
        """
        try:
            with open(path, 'r', errors='ignore') as f:
                lines = f.readlines()
            
            # Trouver le début des données
            data_start = 0
            for i, line in enumerate(lines):
                if line.strip().startswith('DATA'):
                    data_start = i + 1
                    break
            
            # Parser les données (format ASCII simple)
            points = []
            intensities = []
            
            for line in lines[data_start:]:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) >= 4:  # x, y, z, intensity
                    try:
                        x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                        intensity = float(parts[3])
                        points.append([x, y, z])
                        intensities.append(intensity)
                    except (ValueError, IndexError):
                        continue
            
            pts = np.array(points, dtype=np.float32)
            ints = np.array(intensities, dtype=np.float32) if intensities else None
            
            log.info("Fast parser: %d points, %s intensities", 
                    len(pts), "with" if ints is not None else "without")
            
            return pts, ints
            
        except Exception as e:
            log.error("Fast parser failed: %s", e)
            # Fallback to existing method
            return DatasetPCD.read_points_with_intensity(path)
