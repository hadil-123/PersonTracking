#!/usr/bin/env python3
"""
Évaluation simplifiée qui utilise config.py pour changer les paramètres.
Ne nécessite pas de modifier MultiTracker.__init__().
"""
import os
import json
import sys
import argparse
from datetime import datetime
from typing import List, Dict, Optional
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment  # IMPORTANT: ajouter cette importation

# Ajouter le répertoire courant au path
sys.path.insert(0, '.')

# Import config pour pouvoir le modifier dynamiquement
import config as cfg
from dataset import DatasetPCD
from labels import LabelParser, base_from_path
from tracker import MultiTracker

# Redéfinir get_logger pour éviter les conflits
import logging
log = logging.getLogger("evaluate_comprehensive")

# Configuration des combinaisons à tester
ALL_FILTERS = ["KF", "EKF", "UKF"]
ALL_ASSOCIATIONS = ["hungarian", "nearest_neighbour", "nnjpda"]
ALL_DISTANCES = ["euclidean", "mahalanobis"]

def dist3(a, b) -> float:
    """Distance euclidienne en 3D."""
    a = np.asarray(a, dtype=np.float64).reshape(3,)
    b = np.asarray(b, dtype=np.float64).reshape(3,)
    return float(np.linalg.norm(a - b))

def mahalanobis_distance(measurement: np.ndarray, track) -> float:
    """
    Calcule la distance de Mahalanobis entre une mesure et une prédiction.
    
    Formule: d² = (z - Hx)ᵀ S⁻¹ (z - Hx)
    où S = H P Hᵀ + R (covariance d'innovation)
    """
    z_pred = track.kf.H @ track.kf.x
    innovation = measurement - z_pred.flatten()
    if hasattr(track.kf, 'get_innovation_covariance'):
        S = track.kf.get_innovation_covariance()
    else:
        S = track.kf.H @ track.kf.P @ track.kf.H.T + track.kf.R
    S = (S + S.T) / 2.0
    S += np.eye(3) * 1e-8
    try:
        mahal_sq = innovation.T @ np.linalg.solve(S, innovation)
    except np.linalg.LinAlgError:
        try:
            S_inv = np.linalg.pinv(S)
            mahal_sq = innovation.T @ S_inv @ innovation
        except Exception:
            mahal_sq = float(np.linalg.norm(innovation) ** 2 / np.trace(S))
    mahal_sq = float(mahal_sq)
    if mahal_sq < 0.0:
        mahal_sq = 0.0
    elif mahal_sq > 100.0:
        mahal_sq = 100.0
    return mahal_sq

def _innovation_covariance(track) -> np.ndarray:
    """
    Innovation covariance S = HPHᵀ + R for the given track (3x3).
    Uses track.kf.get_innovation_covariance() when available.
    """
    if hasattr(track.kf, 'get_innovation_covariance'):
        S = track.kf.get_innovation_covariance()
    else:
        S = track.kf.H @ track.kf.P @ track.kf.H.T + track.kf.R

    # Symmetrize + tiny regularization for numerical stability
    S = (S + S.T) / 2.0
    S += np.eye(3) * 1e-8
    return S

def estimate_sigma_ref_from_track(track, method: str = "innovation") -> float:
    """
    Estimate a scalar sigma_ref (meters) for mapping Mahalanobis² <-> meters.

    - method="innovation": sigma = sqrt(trace(S)/3) where S = HPHᵀ + R (recommended)
    - method="R": sigma = sqrt(mean(diag(R))) (quick fallback)
    """
    method = (method or "innovation").lower().strip()
    if method in ["r", "meas", "measurement", "r_diag_mean"]:
        R = np.asarray(track.kf.R, dtype=np.float64)
        R = (R + R.T) / 2.0
        sigma2 = float(np.mean(np.diag(R)))
        return float(np.sqrt(max(sigma2, 0.0)))

    # default: innovation-based
    S = _innovation_covariance(track)
    sigma2 = float(np.trace(S) / 3.0)
    return float(np.sqrt(max(sigma2, 0.0)))

def run_evaluation_with_config(
    pcd_dir: str,
    label_dir: str,
    filter_type: str,
    association_method: str,
    distance_metric: str,
    dt: float = 0.1,
    max_frames: int = None,
    only_confirmed: bool = True,
    mahalanobis_threshold_override: Optional[float] = None,
    sigma_method: str = "innovation"
) -> Dict:
    """Exécute une évaluation avec une configuration spécifique."""
    
    # Sauvegarder les paramètres originaux
    original_config = {
        'FILTER_TYPE': cfg.FILTER_TYPE,
        'ASSOCIATION_METHOD': cfg.ASSOCIATION_METHOD,
        'DISTANCE_METRIC': cfg.DISTANCE_METRIC,
        'GATING_DIST': cfg.GATING_DIST,
        'MAHALANOBIS_GATING_THRESHOLD': cfg.MAHALANOBIS_GATING_THRESHOLD,
        'CLASS_MISMATCH_PENALTY': cfg.CLASS_MISMATCH_PENALTY
    }
    
    try:
        # Configuration dynamique en modifiant config.py
        cfg.FILTER_TYPE = filter_type
        cfg.ASSOCIATION_METHOD = association_method
        cfg.DISTANCE_METRIC = distance_metric
        if distance_metric == "mahalanobis" and mahalanobis_threshold_override is not None:
            cfg.MAHALANOBIS_GATING_THRESHOLD = float(mahalanobis_threshold_override)
        
        # Déterminer le seuil de gating correct SELON LA MÉTRIQUE
        if distance_metric == "mahalanobis":
            # Pour Mahalanobis, le seuil est en distance au carré (chi²)
            gating_threshold = cfg.MAHALANOBIS_GATING_THRESHOLD
            gating_threshold_linear = np.sqrt(gating_threshold)  # Pour affichage seulement
            is_squared_threshold = True
        else:
            # Pour Euclidienne, le seuil est en mètres
            gating_threshold = cfg.GATING_DIST
            gating_threshold_linear = gating_threshold
            is_squared_threshold = False
        
        config_name = f"{filter_type}_{association_method}_{distance_metric}"
        log.info("="*80)
        log.info("CONFIGURATION: %s", config_name)
        log.info("="*80)
        log.info("Filtre: %s, Association: %s, Distance: %s", 
                 filter_type, association_method, distance_metric)
        
        if distance_metric == "mahalanobis":
            log.info("Seuil de gating (Mahalanobis au carré): %.4f", gating_threshold)
            log.info("  Équivalent en mètres: %.4f m (approximation à 95%% confiance)", 
                    gating_threshold_linear)
        else:
            log.info("Seuil de gating (Euclidien): %.4f m", gating_threshold)
        
        # Charger le dataset
        ds = DatasetPCD(pcd_dir)
        if not ds.items:
            raise ValueError("No PCD files found")
        
        # Créer le tracker AVEC LA BONNE CONFIGURATION
        tracker = MultiTracker(
            dt=dt,
            gating=cfg.GATING_DIST,  # Important pour compatibilité
            max_age=cfg.MAX_AGE,
            adaptive_gating=cfg.ADAPTIVE_GATING,
            filter_type=filter_type
        )
        
        # Variables pour les métriques
        TP = FP = FN = 0
        # Always keep localization errors in METERS for comparable RMSE across metrics
        errors_m: List[float] = []
        # Also keep the association cost used by the selected metric (Euclidean meters or Mahalanobis²)
        errors_cost: List[float] = []
        num_eval_frames = 0
        sigma_samples: List[float] = []
        
        log.info("Début de l'évaluation: %d frames", len(ds.items))
        
        for frame_idx, (path, _) in enumerate(ds.items):
            if max_frames is not None and frame_idx >= max_frames:
                break
            
            base = base_from_path(path)
            boxes = LabelParser.load_boxes(label_dir, base)
            
            # Toujours prédire
            tracker.set_dt_all(dt)
            tracker.predict()

            # Collect sigma samples (for Mahalanobis meter mapping)
            if distance_metric == "mahalanobis" and tracker.tracks:
                for tr in tracker.tracks:
                    try:
                        sigma_samples.append(estimate_sigma_ref_from_track(tr, method=sigma_method))
                    except Exception:
                        pass
            
            # Construire les détections depuis les labels GT
            dets = []
            gt_centers = []
            if boxes:
                for b in boxes:
                    cls, center, vis = b[0], b[1], b[4]
                    if vis <= 1:
                        dets.append((center, cls))
                        gt_centers.append(center)
            
            # Mettre à jour le tracker
            tracker.update(dets)
            
            # Évaluer seulement sur les frames avec GT visible
            if len(gt_centers) == 0:
                continue
            
            num_eval_frames += 1
            
            # Choisir quelles tracks évaluer
            if only_confirmed:
                pred_tracks = [tr for tr in tracker.tracks if tr.is_confirmed]
            else:
                pred_tracks = list(tracker.tracks)
            
            # Extraire les positions des tracks
            pred_centers = []
            for tr in pred_tracks:
                pos = tr.kf.pos
                if hasattr(pos, 'flatten'):
                    pos = pos.flatten()
                if len(pos) >= 3:
                    pred_centers.append((float(pos[0]), float(pos[1]), float(pos[2])))
                else:
                    log.warning("Track %d: position invalide", tr.id)
            
            # Matrice de coût
            if len(gt_centers) == 0:
                FP += len(pred_centers)
                continue
            
            if len(pred_centers) == 0:
                FN += len(gt_centers)
                continue
            
            C = np.full((len(gt_centers), len(pred_centers)), np.inf, dtype=np.float64)
            
            # Remplir la matrice de coût AVEC LA MÉTRIQUE CORRECTE
            if distance_metric == "mahalanobis":
                # VRAIE distance de Mahalanobis (au carré)
                for i, g in enumerate(gt_centers):
                    for j, tr in enumerate(pred_tracks):
                        dist_sq = mahalanobis_distance(np.asarray(g), tr)
                        if dist_sq <= gating_threshold:
                            C[i, j] = dist_sq  # Distance au carré
            else:
                # Distance Euclidienne
                for i, g in enumerate(gt_centers):
                    for j, p in enumerate(pred_centers):
                        d = dist3(g, p)
                        if d <= gating_threshold:
                            C[i, j] = d
            
            # Vérifier s'il y a des correspondances valides
            if not np.any(np.isfinite(C)):
                FN += len(gt_centers)
                FP += len(pred_centers)
                continue
            
            # Association selon la méthode (identique à evaluate.py)
            matched_g = set()
            matched_p = set()
            
            if association_method in ["hungarian", "gnn"]:
                # Algorithme hongrois
                try:
                    rows, cols = linear_sum_assignment(C)
                except Exception as e:
                    log.warning("linear_sum_assignment failed: %s", e)
                    FN += len(gt_centers)
                    FP += len(pred_centers)
                    continue
                
                for i, j in zip(rows, cols):
                    if np.isfinite(C[i, j]):
                        matched_g.add(i)
                        matched_p.add(j)
                        TP += 1
                        errors_cost.append(float(C[i, j]))
                        # Compute localization error in meters
                        try:
                            errors_m.append(dist3(gt_centers[i], pred_centers[j]))
                        except Exception:
                            pass
            
            elif association_method in ["nearest_neighbour", "nn"]:
                # Nearest Neighbour (glouton)
                valid_pairs = []
                for i in range(len(gt_centers)):
                    for j in range(len(pred_centers)):
                        if np.isfinite(C[i, j]):
                            valid_pairs.append((C[i, j], i, j))
                
                valid_pairs.sort(key=lambda x: x[0])
                
                for dist, i, j in valid_pairs:
                    if i not in matched_g and j not in matched_p:
                        matched_g.add(i)
                        matched_p.add(j)
                        TP += 1
                        errors_cost.append(float(dist))
                        try:
                            errors_m.append(dist3(gt_centers[i], pred_centers[j]))
                        except Exception:
                            pass
            
            else:  # nnjpda
                # NNJPDA - utiliser les mêmes seuils que evaluate.py
                if distance_metric == "mahalanobis":
                    # Pour Mahalanobis, utiliser le seuil carré
                    gate_threshold = gating_threshold
                    cost_threshold = gate_threshold + cfg.CLASS_MISMATCH_PENALTY * 0.5
                else:
                    gate_threshold = gating_threshold
                    cost_threshold = gate_threshold + cfg.CLASS_MISMATCH_PENALTY * 0.5
                
                # Compute association probabilities
                association_probs = np.zeros_like(C)
                for i in range(len(gt_centers)):
                    for j in range(len(pred_centers)):
                        if np.isfinite(C[i, j]) and C[i, j] < cost_threshold:
                            normalized_cost = C[i, j]
                            # Compute association probability using exponential decay
                            if normalized_cost > gate_threshold:
                                prob = 0.0
                            else:
                                prob = np.exp(-normalized_cost / gate_threshold)
                            association_probs[i, j] = prob
                
                # Greedy matching with probabilistic weights
                for i in range(len(gt_centers)):
                    if i in matched_g:
                        continue
                    
                    best_j = None
                    best_prob = 0.0
                    
                    # Find prediction with highest association probability
                    for j in range(len(pred_centers)):
                        if j in matched_p:
                            continue
                        
                        if np.isfinite(C[i, j]) and C[i, j] < cost_threshold:
                            if association_probs[i, j] > best_prob:
                                best_prob = association_probs[i, j]
                                best_j = j
                    
                    # If found a valid match with positive probability, associate
                    if best_j is not None and best_prob > 0.0:
                        matched_g.add(i)
                        matched_p.add(best_j)
                        TP += 1
                        errors_cost.append(float(C[i, best_j]))
                        try:
                            errors_m.append(dist3(gt_centers[i], pred_centers[best_j]))
                        except Exception:
                            pass
            
            FN += (len(gt_centers) - len(matched_g))
            FP += (len(pred_centers) - len(matched_p))
            
            # Log de progression
            if num_eval_frames % 500 == 0:
                log.info("  Frame %d/%d: TP=%d, FP=%d, FN=%d, Tracks=%d", 
                        frame_idx, min(len(ds.items), max_frames or len(ds.items)), 
                        TP, FP, FN, len(tracker.tracks))
        
        # Calcul des métriques finales
        precision = TP / max(TP + FP, 1)
        recall = TP / max(TP + FN, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        
        # RMSE always in meters (comparable across metrics)
        rmse = float(np.sqrt(np.mean(np.square(errors_m)))) if errors_m else 0.0
        
        # Statistiques supplémentaires
        avg_error_linear = float(np.mean(errors_m)) if errors_m else 0.0
        std_error_linear = float(np.std(errors_m)) if errors_m else 0.0

        if errors_cost:
            avg_cost = float(np.mean(errors_cost))
            std_cost = float(np.std(errors_cost))
        else:
            avg_cost = 0.0
            std_cost = 0.0

        # sigma_ref used to report effective gating radius in meters for Mahalanobis runs
        sigma_ref = float(np.median(sigma_samples)) if sigma_samples else None
        if distance_metric == "mahalanobis":
            r_eff_m = float(sigma_ref * np.sqrt(gating_threshold)) if sigma_ref is not None else None
        else:
            r_eff_m = float(gating_threshold)
        
        # Compiler les résultats
        results = {
            "configuration": {
                "filter_type": filter_type,
                "association_method": association_method,
                "distance_metric": distance_metric,
                "gating_threshold": float(gating_threshold),
                "is_squared_threshold": is_squared_threshold,
                # For Euclidean: meters. For Mahalanobis: r_eff = sigma_ref * √d² if sigma_ref available.
                "gating_linear_meters": float(r_eff_m) if r_eff_m is not None else float("nan"),
                "sigma_ref_meters": float(sigma_ref) if sigma_ref is not None else None,
                "sigma_method": (sigma_method or "innovation"),
                "mahalanobis_sqrt_d2": float(gating_threshold_linear) if distance_metric == "mahalanobis" else None,
                "dt": float(dt),
                "only_confirmed": only_confirmed,
                "max_frames": max_frames
            },
            "metrics": {
                "TP": int(TP),
                "FP": int(FP),
                "FN": int(FN),
                "Precision": float(precision),
                "Recall": float(recall),
                "F1-score": float(f1),
                "RMSE_meters": float(rmse),  # Toujours en mètres
                "AvgError": float(avg_error_linear),
                "StdError": float(std_error_linear),
                "AvgCost": float(avg_cost),
                "StdCost": float(std_cost),
                "CostType": "mahalanobis_sq" if distance_metric == "mahalanobis" else "euclidean_m",
                "NumFrames": int(num_eval_frames),
                "NumErrors": len(errors_m)
            }
        }
        
        log.info("Terminé: F1=%.4f, P=%.4f, R=%.4f, RMSE=%.4fm", f1, precision, recall, rmse)
        log.info("TP=%d, FP=%d, FN=%d, Frames=%d", TP, FP, FN, num_eval_frames)
        
        return results
        
    except Exception as e:
        log.error("Erreur dans l'évaluation %s_%s_%s: %s", 
                  filter_type, association_method, distance_metric, e)
        raise
    finally:
        # Restaurer la configuration originale
        for key, value in original_config.items():
            setattr(cfg, key, value)

def run_all_combinations(
    pcd_dir: str,
    label_dir: str,
    dt: float = 0.1,
    max_frames: int = None,
    only_confirmed: bool = True,
    filters: List[str] = None,
    associations: List[str] = None,
    distances: List[str] = None,
    mahalanobis_thresholds: Optional[List[float]] = None,
    sigma_method: str = "innovation"
) -> List[Dict]:
    """Exécute l'évaluation pour toutes les combinaisons spécifiées."""
    
    # Utiliser les listes par défaut si non spécifiées
    if filters is None:
        filters = ALL_FILTERS
    if associations is None:
        associations = ALL_ASSOCIATIONS
    if distances is None:
        distances = ALL_DISTANCES
    
    all_results = []

    # Compute total combinations accounting for optional Mahalanobis threshold sweep
    total_combinations = 0
    for filter_type in filters:
        for association_method in associations:
            for distance_metric in distances:
                if distance_metric == "mahalanobis" and mahalanobis_thresholds:
                    total_combinations += len(mahalanobis_thresholds)
                else:
                    total_combinations += 1
    current = 0
    
    print(f"\nExécution de {total_combinations} combinaisons...")
    print("="*80)
    
    for filter_type in filters:
        for association_method in associations:
            for distance_metric in distances:
                # Mahalanobis sweep (if requested)
                if distance_metric == "mahalanobis" and mahalanobis_thresholds:
                    thresholds_to_run = list(mahalanobis_thresholds)
                else:
                    thresholds_to_run = [None]

                for thr in thresholds_to_run:
                    current += 1
                    if distance_metric == "mahalanobis" and thr is not None:
                        print(f"\n[{current}/{total_combinations}] Test: {filter_type} + {association_method} + {distance_metric} (d²={thr})")
                    else:
                        print(f"\n[{current}/{total_combinations}] Test: {filter_type} + {association_method} + {distance_metric}")

                    try:
                        results = run_evaluation_with_config(
                            pcd_dir=pcd_dir,
                            label_dir=label_dir,
                            filter_type=filter_type,
                            association_method=association_method,
                            distance_metric=distance_metric,
                            dt=dt,
                            max_frames=max_frames,
                            only_confirmed=only_confirmed,
                            mahalanobis_threshold_override=thr,
                            sigma_method=sigma_method
                        )
                        all_results.append(results)

                        # Afficher un résumé rapide
                        metrics = results["metrics"]
                        extra = ""
                        if results["configuration"]["distance_metric"] == "mahalanobis":
                            sigma_ref = results["configuration"].get("sigma_ref_meters")
                            extra = f", r_eff≈{results['configuration']['gating_linear_meters']:.3f}m, σ_ref≈{(sigma_ref if sigma_ref is not None else float('nan')):.3f}m"
                        print(f"  ✓ F1: {metrics['F1-score']:.4f}, RMSE: {metrics['RMSE_meters']:.4f}m{extra}")

                    except Exception as e:
                        print(f"  ✗ Erreur: {e}")
                        # Ajouter un résultat vide pour maintenir la structure
                        all_results.append({
                            "configuration": {
                                "filter_type": filter_type,
                                "association_method": association_method,
                                "distance_metric": distance_metric,
                                "gating_threshold": float(thr) if thr is not None else None,
                                "error": str(e)
                            },
                            "metrics": None
                        })
    
    return all_results

def save_results(results: List[Dict], output_dir: str = "evaluation_results"):
    """Sauvegarde les résultats dans différents formats."""
    
    # Créer le répertoire de sortie
    os.makedirs(output_dir, exist_ok=True)
    
    # Nom de fichier basé sur la date/heure
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 1. Sauvegarde JSON complète
    json_path = os.path.join(output_dir, f"full_results_{timestamp}.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nRésultats complets sauvegardés: {json_path}")
    
    # 2. Créer un DataFrame pour analyse
    rows = []
    for r in results:
        if r["metrics"] is None:
            continue
            
        row = {
            "filter": r["configuration"]["filter_type"],
            "association": r["configuration"]["association_method"],
            "distance": r["configuration"]["distance_metric"],
            "gating_threshold": r["configuration"]["gating_threshold"],
            "gating_linear_m": r["configuration"]["gating_linear_meters"],
            "sigma_ref_m": r["configuration"].get("sigma_ref_meters"),
            "sigma_method": r["configuration"].get("sigma_method"),
            "f1": r["metrics"]["F1-score"],
            "precision": r["metrics"]["Precision"],
            "recall": r["metrics"]["Recall"],
            "rmse": r["metrics"]["RMSE_meters"],
            "avg_error": r["metrics"]["AvgError"],
            "std_error": r["metrics"]["StdError"],
            "avg_cost": r["metrics"].get("AvgCost"),
            "std_cost": r["metrics"].get("StdCost"),
            "cost_type": r["metrics"].get("CostType"),
            "tp": r["metrics"]["TP"],
            "fp": r["metrics"]["FP"],
            "fn": r["metrics"]["FN"],
            "num_frames": r["metrics"]["NumFrames"]
        }
        rows.append(row)
    
    df = pd.DataFrame(rows)
    
    # 3. Sauvegarde CSV
    csv_path = os.path.join(output_dir, f"summary_{timestamp}.csv")
    df.to_csv(csv_path, index=False)
    print(f"Résumé CSV sauvegardé: {csv_path}")
    
    # 4. Sauvegarde Excel avec mise en forme (optionnelle si openpyxl dispo)
    excel_path = os.path.join(output_dir, f"summary_{timestamp}.xlsx")
    try:
        import importlib.util
        if importlib.util.find_spec("openpyxl") is None:
            raise ModuleNotFoundError("openpyxl not installed")

        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            df.to_excel(writer, sheet_name='Résultats', index=False)
            
            # Formatage optionnel
            workbook = writer.book
            worksheet = writer.sheets['Résultats']
            
            # Ajuster la largeur des colonnes
            for column in df:
                column_width = max(df[column].astype(str).map(len).max(), len(column))
                col_idx = df.columns.get_loc(column)
                worksheet.column_dimensions[chr(65 + col_idx)].width = column_width + 2
        
        print(f"Résumé Excel sauvegardé: {excel_path}")
    except ModuleNotFoundError:
        log.warning("openpyxl non installé: export Excel ignoré. Installez-le avec 'pip install openpyxl' pour activer l'export XLSX.")
    except Exception as e:
        log.warning("Échec export Excel (%s). CSV disponible: %s", e, csv_path)
    
    return df

def print_single_result(results: Dict):
    """Affiche un résultat individuel au format demandé."""
    config = results["configuration"]
    metrics = results["metrics"]
    
    if metrics is None:
        print(f"\n✗ ÉCHEC: {config.get('error', 'Erreur inconnue')}")
        return
    
    print("\n" + "="*70)
    print("RÉSULTATS D'ÉVALUATION (LCAS)")
    print("="*70)
    
    print(f"\nType de filtre:         {config['filter_type']}")
    print(f"Méthode d'association:   {config['association_method']}")
    
    # Afficher correctement le seuil selon la métrique
    if config['distance_metric'] == "mahalanobis":
        print(f"Seuil de gating (Mahalanobis): {config['gating_threshold']:.4f} (distance au carré)")
        sigma_ref = config.get("sigma_ref_meters", None)
        if sigma_ref is not None:
            print(f"σ_ref (méthode={config.get('sigma_method','innovation')}): {sigma_ref:.4f} m")
        print(f"Rayon effectif r_eff:          {config['gating_linear_meters']:.4f} m (σ_ref * √d²)")
    else:
        print(f"Seuil de gating (Euclidien):   {config['gating_threshold']:.2f} m")
    
    print(f"Métrique de distance:   {config['distance_metric'].title()}")
    print(f"Frames évaluées:         {metrics['NumFrames']}")
    print(f"Tracks évalués:          {'Confirmés uniquement' if config['only_confirmed'] else 'Tous'}")
    print(f"GT inclus:               Visible (vis=0) + Partiellement visible (vis=1)")
    
    print("\n" + "-"*70)
    print("MÉTRIQUES:")
    print("-"*70)
    print(f"Precision:              {metrics['Precision']:.4f} ({metrics['TP']}/{metrics['TP'] + metrics['FP']})")
    print(f"Recall:                 {metrics['Recall']:.4f} ({metrics['TP']}/{metrics['TP'] + metrics['FN']})")
    print(f"F1-score:               {metrics['F1-score']:.4f}")
    print(f"\nRMSE (sur TP):          {metrics['RMSE_meters']:.4f} m")
    print(f"Erreur moyenne:         {metrics['AvgError']:.4f} ± {metrics['StdError']:.4f} m")
    
    print("\n" + "-"*70)
    print("COMPTAGES:")
    print("-"*70)
    print(f"True Positives (TP):    {metrics['TP']}")
    print(f"False Positives (FP):  {metrics['FP']}")
    print(f"False Negatives (FN):  {metrics['FN']}")
    print("="*70 + "\n")

def generate_report(df: pd.DataFrame, output_dir: str = "evaluation_results"):
    """Génère un rapport synthétique des résultats."""
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = os.path.join(output_dir, f"report_{timestamp}.txt")
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("RAPPORT D'ÉVALUATION DU TRACKER MULTI-OBJETS\n")
        f.write("="*80 + "\n\n")
        
        f.write("1. MEILLEURES CONFIGURATIONS PAR MÉTRIQUE:\n")
        f.write("-"*80 + "\n")
        
        # Meilleur F1-score
        if not df.empty:
            best_f1 = df.loc[df['f1'].idxmax()]
            f.write(f"\nMeilleur F1-score: {best_f1['f1']:.4f}\n")
            f.write(f"  Configuration: {best_f1['filter']} + {best_f1['association']} + {best_f1['distance']}\n")
            f.write(f"  Précision: {best_f1['precision']:.4f}, Rappel: {best_f1['recall']:.4f}\n")
            f.write(f"  RMSE: {best_f1['rmse']:.4f} m\n")
        
        # Meilleure précision
        best_precision = df.loc[df['precision'].idxmax()]
        f.write(f"\nMeilleure précision: {best_precision['precision']:.4f}\n")
        f.write(f"  Configuration: {best_precision['filter']} + {best_precision['association']} + {best_precision['distance']}\n")
        
        # Meilleur rappel
        best_recall = df.loc[df['recall'].idxmax()]
        f.write(f"\nMeilleur rappel: {best_recall['recall']:.4f}\n")
        f.write(f"  Configuration: {best_recall['filter']} + {best_recall['association']} + {best_recall['distance']}\n")
        
        # Meilleure RMSE
        best_rmse = df.loc[df['rmse'].idxmin()]
        f.write(f"\nMeilleure RMSE: {best_rmse['rmse']:.4f} m\n")
        f.write(f"  Configuration: {best_rmse['filter']} + {best_rmse['association']} + {best_rmse['distance']}\n")
        
        f.write("\n\n2. ANALYSE PAR COMPOSANTE:\n")
        f.write("-"*80 + "\n")
        
        # Analyse par type de filtre
        f.write("\na) Performance par type de filtre:\n")
        filter_stats = df.groupby('filter').agg({
            'f1': 'mean',
            'precision': 'mean', 
            'recall': 'mean',
            'rmse': 'mean'
        }).round(4)
        
        for idx, row in filter_stats.iterrows():
            f.write(f"  {idx}: F1={row['f1']:.4f}, P={row['precision']:.4f}, R={row['recall']:.4f}, RMSE={row['rmse']:.4f}m\n")
        
        # Analyse par méthode d'association
        f.write("\nb) Performance par méthode d'association:\n")
        assoc_stats = df.groupby('association').agg({
            'f1': 'mean',
            'precision': 'mean',
            'recall': 'mean'
        }).round(4)
        
        for idx, row in assoc_stats.iterrows():
            f.write(f"  {idx}: F1={row['f1']:.4f}, P={row['precision']:.4f}, R={row['recall']:.4f}\n")
        
        # Analyse par métrique de distance
        f.write("\nc) Performance par métrique de distance:\n")
        dist_stats = df.groupby('distance').agg({
            'f1': 'mean',
            'rmse': 'mean'
        }).round(4)
        
        for idx, row in dist_stats.iterrows():
            f.write(f"  {idx}: F1={row['f1']:.4f}, RMSE={row['rmse']:.4f}m\n")
        
        f.write("\n\n3. STATISTIQUES GÉNÉRALES:\n")
        f.write("-"*80 + "\n")
        f.write(f"\nNombre total de configurations testées: {len(df)}\n")
        f.write(f"F1-score moyen: {df['f1'].mean():.4f} ± {df['f1'].std():.4f}\n")
        f.write(f"Précision moyenne: {df['precision'].mean():.4f} ± {df['precision'].std():.4f}\n")
        f.write(f"Rappel moyen: {df['recall'].mean():.4f} ± {df['recall'].std():.4f}\n")
        f.write(f"RMSE moyen: {df['rmse'].mean():.4f} ± {df['rmse'].std():.4f} m\n")
        
        f.write("\n\n4. RECOMMANDATIONS:\n")
        f.write("-"*80 + "\n")
        f.write("\nBasé sur les résultats:\n")
        f.write("1. Pour maximiser le F1-score: utiliser " + 
                f"{best_f1['filter']} avec {best_f1['association']} et {best_f1['distance']}\n")
        f.write("2. Pour minimiser les fausses alarmes: utiliser " +
                f"{best_precision['filter']} avec {best_precision['association']} et {best_precision['distance']}\n")
        f.write("3. Pour détecter le plus d'objets: utiliser " +
                f"{best_recall['filter']} avec {best_recall['association']} et {best_recall['distance']}\n")
        f.write("4. Pour la précision de localisation: utiliser " +
                f"{best_rmse['filter']} avec {best_rmse['association']} et {best_rmse['distance']}\n")
    
    print(f"\nRapport généré: {report_path}")
    return report_path

def main():
    """Fonction principale."""
    
    parser = argparse.ArgumentParser(
        description="Évaluation complète du tracker multi-objets avec différentes configurations"
    )
    parser.add_argument("pcd_dir", nargs='?', default=None,
                       help=f"Répertoire contenant les fichiers .pcd (défaut: {cfg.PCD_DIR})")
    parser.add_argument("label_dir", nargs='?', default=None,
                       help=f"Répertoire contenant les labels .json (défaut: {cfg.LABEL_DIR})")
    parser.add_argument("--dt", type=float, default=0.1, help="Pas de temps (défaut: 0.1s)")
    parser.add_argument("--max-frames", type=int, default=None, help="Nombre maximum de frames à traiter")
    parser.add_argument("--all-tracks", action="store_true", help="Évaluer toutes les tracks (pas seulement confirmées)")
    parser.add_argument("--single", action="store_true", help="Exécuter une seule configuration")
    parser.add_argument("--filter", choices=ALL_FILTERS, help="Type de filtre (KF, EKF, UKF)")
    parser.add_argument("--association", choices=ALL_ASSOCIATIONS, help="Méthode d'association")
    parser.add_argument("--distance", choices=ALL_DISTANCES, help="Métrique de distance")
    parser.add_argument("--output-dir", default="evaluation_results", help="Répertoire de sortie")
    parser.add_argument("--no-report", action="store_true", help="Ne pas générer de rapport")
    parser.add_argument("--verbose", "-v", action="store_true", help="Mode verbeux")
    parser.add_argument(
        "--maha-thresholds",
        default=None,
        help=("Liste (séparée par virgules) de seuils Mahalanobis d² à balayer, ex: "
              "'0.15,0.5,1,2,4,7.815,9'. Si omis: utilise config.MAHALANOBIS_GATING_THRESHOLD.")
    )
    parser.add_argument(
        "--sigma-method",
        choices=["innovation", "R"],
        default="innovation",
        help="Méthode d'estimation de σ_ref (innovation: sqrt(trace(S)/3), R: sqrt(mean(diag(R))))"
    )
    
    args = parser.parse_args()

    # Parse Mahalanobis threshold sweep
    maha_thresholds: Optional[List[float]] = None
    if args.maha_thresholds is not None and str(args.maha_thresholds).strip() != "":
        try:
            maha_thresholds = [float(x.strip()) for x in str(args.maha_thresholds).split(",") if x.strip()]
        except Exception:
            parser.error("--maha-thresholds doit être une liste de nombres séparés par des virgules")
    
    # Configuration du logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Utiliser les valeurs par défaut de config.py si non spécifiées
    pcd_dir = args.pcd_dir or cfg.PCD_DIR
    label_dir = args.label_dir or cfg.LABEL_DIR
    
    # Vérification des arguments
    if args.single and (args.filter is None or args.association is None or args.distance is None):
        parser.error("--single nécessite --filter, --association et --distance")
    
    print("\n" + "="*80)
    print("ÉVALUATION COMPLÈTE DU TRACKER MULTI-OBJETS")
    print("="*80)
    print(f"Données: {pcd_dir}")
    print(f"Labels:  {label_dir}")
    print(f"Δt:      {args.dt}s")
    print(f"Frames:  {'Toutes' if args.max_frames is None else args.max_frames}")
    print(f"Tracks:  {'Toutes' if args.all_tracks else 'Confirmées uniquement'}")
    if maha_thresholds:
        print(f"Mahalanobis sweep d²: {maha_thresholds} | σ_ref: {args.sigma_method}")
    print("="*80)
    
    try:
        if args.single:
            # Exécuter une seule configuration
            print(f"\nConfiguration unique:")
            print(f"  Filtre:       {args.filter}")
            print(f"  Association:  {args.association}")
            print(f"  Distance:     {args.distance}")
            print("-"*80)

            if args.distance == "mahalanobis" and maha_thresholds and len(maha_thresholds) > 1:
                all_results = run_all_combinations(
                    pcd_dir=pcd_dir,
                    label_dir=label_dir,
                    dt=args.dt,
                    max_frames=args.max_frames,
                    only_confirmed=not args.all_tracks,
                    filters=[args.filter],
                    associations=[args.association],
                    distances=[args.distance],
                    mahalanobis_thresholds=maha_thresholds,
                    sigma_method=args.sigma_method
                )
                df = save_results(all_results, args.output_dir)
            else:
                thr = maha_thresholds[0] if (args.distance == "mahalanobis" and maha_thresholds) else None
                results = run_evaluation_with_config(
                    pcd_dir=pcd_dir,
                    label_dir=label_dir,
                    filter_type=args.filter,
                    association_method=args.association,
                    distance_metric=args.distance,
                    dt=args.dt,
                    max_frames=args.max_frames,
                    only_confirmed=not args.all_tracks,
                    mahalanobis_threshold_override=thr,
                    sigma_method=args.sigma_method
                )
                print_single_result(results)
                df = save_results([results], args.output_dir)

            if not args.no_report and df is not None and not df.empty:
                generate_report(df, args.output_dir)
            return
        else:
            # Exécuter toutes les combinaisons
            all_results = run_all_combinations(
                pcd_dir=pcd_dir,
                label_dir=label_dir,
                dt=args.dt,
                max_frames=args.max_frames,
                only_confirmed=not args.all_tracks,
                filters=[args.filter] if args.filter else None,
                associations=[args.association] if args.association else None,
                distances=[args.distance] if args.distance else None,
                mahalanobis_thresholds=maha_thresholds,
                sigma_method=args.sigma_method
            )
            
            # Filtrer les résultats valides
            valid_results = [r for r in all_results if r["metrics"] is not None]
            
            if valid_results:
                # Sauvegarde des résultats
                df = save_results(valid_results, args.output_dir)
                
                # Génération du rapport
                if not args.no_report:
                    generate_report(df, args.output_dir)
                
                print(f"\n✅ Évaluation terminée: {len(valid_results)} configurations testées")
                
                # Afficher le top 3
                print("\n" + "="*80)
                print("TOP 3 DES CONFIGURATIONS (par F1-score):")
                print("="*80)
                
                # Créer un DataFrame pour le tri
                summary_rows = []
                for r in valid_results:
                    cfg_name = f"{r['configuration']['filter_type']}_{r['configuration']['association_method']}_{r['configuration']['distance_metric']}"
                    if r["configuration"]["distance_metric"] == "mahalanobis":
                        cfg_name += f"_d2{r['configuration']['gating_threshold']}"
                    summary_rows.append({
                        "config": cfg_name,
                        "f1": r["metrics"]["F1-score"],
                        "precision": r["metrics"]["Precision"],
                        "recall": r["metrics"]["Recall"],
                        "rmse": r["metrics"]["RMSE_meters"]
                    })
                
                summary_df = pd.DataFrame(summary_rows)
                top3 = summary_df.nlargest(3, 'f1')
                
                for idx, row in top3.iterrows():
                    print(f"\n{row['config']}:")
                    print(f"  F1: {row['f1']:.4f}, P: {row['precision']:.4f}, R: {row['recall']:.4f}, RMSE: {row['rmse']:.4f}m")
                
            else:
                print("\n❌ Aucun résultat valide obtenu!")
                return 1
        
        return 0
        
    except Exception as e:
        log.error("Erreur dans l'évaluation principale: %s", e, exc_info=True)
        return 1

if __name__ == "__main__":
    sys.exit(main())