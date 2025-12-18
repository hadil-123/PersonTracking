# -*- coding: utf-8 -*-
"""
Script d'évaluation du tracker multi-objets avec LCAS.

Métriques calculées :
- Precision, Recall, F1-score
- RMSE (Root Mean Square Error) des distances pour les TP
"""
import os
import json
from datetime import datetime
import numpy as np
from typing import List, Tuple, Dict
from scipy.optimize import linear_sum_assignment
import config as cfg
from dataset import DatasetPCD
from labels import LabelParser, base_from_path
from tracker import MultiTracker

log = cfg.get_logger("evaluate")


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
    
    Args:
        measurement: Position mesurée (3,)
        track: Objet Track avec filtre Kalman
    
    Returns:
        Distance de Mahalanobis au carré (float)
    """
    # Position prédite
    z_pred = track.kf.H @ track.kf.x
    
    # Innovation (différence entre mesure et prédiction)
    innovation = measurement - z_pred.flatten()
    
    # Covariance d'innovation (S = H P Hᵀ + R)
    if hasattr(track.kf, 'get_innovation_covariance'):
        S = track.kf.get_innovation_covariance()
    else:
        # Fallback pour KF standard
        S = track.kf.H @ track.kf.P @ track.kf.H.T + track.kf.R
    
    # Assurer que S est définie positive
    S = (S + S.T) / 2.0  # Symétriser
    S += np.eye(3) * 1e-8  # Régulariser
    
    try:
        # Distance de Mahalanobis au carré
        mahal_sq = innovation.T @ np.linalg.solve(S, innovation)
    except np.linalg.LinAlgError:
        # En cas de singularité, utiliser pseudo-inverse
        try:
            S_inv = np.linalg.pinv(S)
            mahal_sq = innovation.T @ S_inv @ innovation
        except Exception:
            # Fallback: distance Euclidienne normalisée
            mahal_sq = float(np.linalg.norm(innovation) ** 2 / np.trace(S))

    mahal_sq = float(mahal_sq)
    # Clamp negatives due to numerical issues and cap extreme outliers (≈10σ)
    if mahal_sq < 0.0:
        mahal_sq = 0.0
    elif mahal_sq > 100.0:
        mahal_sq = 100.0

    return mahal_sq


def _innovation_covariance(track) -> np.ndarray:
    """Innovation covariance S = HPHᵀ + R (3x3)."""
    if hasattr(track.kf, 'get_innovation_covariance'):
        S = track.kf.get_innovation_covariance()
    else:
        S = track.kf.H @ track.kf.P @ track.kf.H.T + track.kf.R
    S = (S + S.T) / 2.0
    S += np.eye(3) * 1e-8
    return S

def estimate_sigma_ref_from_track(track, method: str = "R") -> float:
    """
    Scalar σ_ref (meters) used to report effective Mahalanobis gating radius:
    r_eff = σ_ref * sqrt(d²).

    - method="R": sqrt(mean(diag(R))) (stable, recommended for comparisons)
    - method="innovation": sqrt(trace(S)/3)
    """
    method = (method or "R").lower().strip()
    if method == "innovation":
        S = _innovation_covariance(track)
        sigma2 = float(np.trace(S) / 3.0)
        return float(np.sqrt(max(sigma2, 0.0)))

    R = np.asarray(track.kf.R, dtype=np.float64)
    R = (R + R.T) / 2.0
    sigma2 = float(np.mean(np.diag(R)))
    return float(np.sqrt(max(sigma2, 0.0)))


def eval_lcas(
    pcd_dir: str = None,
    label_dir: str = None,
    dt: float = 0.1,
    gating_dist: float = None,
    association_method: str = None,
    filter_type: str = None,
    distance_metric: str = None,
    max_frames: int = None,
    only_confirmed: bool = True,
    maha_threshold_sq: float = None,
    sigma_method: str = "R",
) -> Dict:
    """
    Évalue le tracker avec la méthode LCAS.
    
    Args:
        pcd_dir: Dossier des fichiers PCD (si None, utilise PCD_DIR de config)
        label_dir: Dossier des labels (si None, utilise LABEL_DIR de config)
        dt: Time step pour le tracker
        gating_dist: Distance seuil pour considérer un match valide (m).
                   Si None, utilise GATING_DIST de config.py.
        association_method: Méthode d'association (si None, utilise ASSOCIATION_METHOD)
        filter_type: Type de filtre (si None, utilise FILTER_TYPE)
        distance_metric: Métrique de distance ("euclidean" ou "mahalanobis", si None utilise DISTANCE_METRIC)
        max_frames: Nombre maximum de frames à évaluer (None = toutes)
        only_confirmed: Si True, ne compte que les tracks confirmés
    
    Returns:
        Dictionnaire avec Precision, Recall, F1-score, RMSE, TP, FP, FN
    """
    pcd_dir = pcd_dir or cfg.PCD_DIR
    label_dir = label_dir or cfg.LABEL_DIR
    gating = float(gating_dist if gating_dist is not None else cfg.GATING_DIST)
    association_method = (association_method or cfg.ASSOCIATION_METHOD or "hungarian").lower()
    # Normalize GNN to hungarian for tracker (they are equivalent)
    # But keep original for evaluation logic
    association_method_for_tracker = association_method
    if association_method == "gnn":
        association_method_for_tracker = "hungarian"
    filter_type = filter_type or cfg.FILTER_TYPE or "KF"
    
    # Determine distance metric (must match tracker configuration)
    distance_metric = (distance_metric or cfg.DISTANCE_METRIC or "euclidean").lower()
    if distance_metric not in ["euclidean", "mahalanobis"]:
        log.warning("Unknown distance metric '%s', using 'euclidean'", distance_metric)
        distance_metric = "euclidean"

    # Gating threshold used for matching (keep exact type: meters for Euclidean, d² for Mahalanobis)
    if distance_metric == "mahalanobis":
        gating_threshold_sq = float(maha_threshold_sq) if maha_threshold_sq is not None else float(cfg.MAHALANOBIS_GATING_THRESHOLD)
        gating_threshold_sq = max(gating_threshold_sq, 0.0)
    else:
        gating_threshold_sq = None

    if not os.path.isdir(pcd_dir) or not os.path.isdir(label_dir):
        raise ValueError(f"Bad dirs: pcd_dir={pcd_dir} label_dir={label_dir}")

    ds = DatasetPCD(pcd_dir)
    if not ds.items:
        raise ValueError("No PCD files found")

    # Make sure tracker uses the SAME distance metric & Mahalanobis threshold
    cfg.DISTANCE_METRIC = distance_metric
    if distance_metric == "mahalanobis" and gating_threshold_sq is not None:
        cfg.MAHALANOBIS_GATING_THRESHOLD = float(gating_threshold_sq)

    tracker = MultiTracker(
        dt=dt,
        gating=gating,  # IMPORTANT: use the SAME gating as evaluation
        max_age=cfg.MAX_AGE,
        adaptive_gating=cfg.ADAPTIVE_GATING,
        filter_type=filter_type,
    )
    # Force association method to match evaluation (use normalized version for tracker)
    tracker.association_method = association_method_for_tracker

    TP = FP = FN = 0
    # Localization error in meters (for RMSE comparable across metrics)
    errors_m: List[float] = []
    # Association cost (meters for Euclidean, √d² for Mahalanobis after linearization)
    errors_cost: List[float] = []
    sigma_samples: List[float] = []
    num_eval_frames = 0

    log.info("Début de l'évaluation LCAS sur %d frames", len(ds.items))
    if distance_metric == "mahalanobis":
        log.info("Gating: d²=%.4f (Mahalanobis), Association: %s, Filter: %s", gating_threshold_sq, association_method, filter_type)
    else:
        log.info("Gating: %.2f m (Euclidien), Association: %s, Filter: %s", gating, association_method, filter_type)

    for frame_idx, (path, _) in enumerate(ds.items):
        if max_frames is not None and frame_idx >= max_frames:
            break

        base = base_from_path(path)
        boxes = LabelParser.load_boxes(label_dir, base)

        # Always step the tracker (even without GT)
        tracker.set_dt_all(dt)
        tracker.predict()

        if distance_metric == "mahalanobis" and tracker.tracks:
            for tr in tracker.tracks:
                try:
                    sigma_samples.append(estimate_sigma_ref_from_track(tr, method=sigma_method))
                except Exception:
                    pass

        # Build detections from GT labels (vis<=1)
        dets = []
        gt_centers = []
        if boxes:
            for b in boxes:
                cls, center, vis = b[0], b[1], b[4]
                if vis <= 1:
                    dets.append((center, cls))
                    gt_centers.append(center)

        tracker.update(dets)  # Tracking-by-detection (here detections come from GT)

        # Evaluate only on frames that actually have visible GT
        if len(gt_centers) == 0:
            continue

        num_eval_frames += 1

        # Choose which tracks to evaluate
        if only_confirmed:
            pred_tracks = [tr for tr in tracker.tracks if tr.is_confirmed]
        else:
            pred_tracks = list(tracker.tracks)

        # Extract track positions as tuples (x, y, z) - keep tracks for Mahalanobis
        pred_centers = []
        for tr in pred_tracks:
            pos = tr.kf.pos
            if hasattr(pos, 'flatten'):
                pos = pos.flatten()
            # Ensure we have a tuple (x, y, z)
            if len(pos) >= 3:
                pred_centers.append((float(pos[0]), float(pos[1]), float(pos[2])))
            else:
                log.warning("Track %d has invalid position shape: %s", tr.id, getattr(pos, 'shape', 'unknown'))

        # Cost matrix (distance), with gating
        if len(gt_centers) == 0:
            FP += len(pred_centers)
            continue
        
        if len(pred_centers) == 0:
            FN += len(gt_centers)
            continue

        # Build cost matrix using selected distance metric
        C = np.full((len(gt_centers), len(pred_centers)), np.inf, dtype=np.float64)
        
        if distance_metric == "mahalanobis":
            # Use Mahalanobis distance (squared) for gating, but linearized cost √d² (matches tracker scale)
            for i, g in enumerate(gt_centers):
                for j, tr in enumerate(pred_tracks):
                    dist_sq = mahalanobis_distance(np.asarray(g), tr)
                    if dist_sq <= gating_threshold_sq:
                        C[i, j] = float(np.sqrt(max(dist_sq, 0.0)))  # linearized cost
        else:
            # Use Euclidean distance (default)
            for i, g in enumerate(gt_centers):
                for j, p in enumerate(pred_centers):
                    d = dist3(g, p)
                    if d <= gating:
                        C[i, j] = d

        # Check if any valid matches exist
        if not np.any(np.isfinite(C)):
            FN += len(gt_centers)
            FP += len(pred_centers)
            continue

        # Utiliser la MÊME méthode d'association que le tracker pour une évaluation cohérente
        if association_method in ["hungarian", "gnn"]:
            # Hungarian algorithm (optimal assignment) - GNN est équivalent à Hungarian
            try:
                rows, cols = linear_sum_assignment(C)
            except ValueError as e:
                log.warning("linear_sum_assignment failed (infeasible matrix): %s. Frame %d: %d GT, %d tracks", 
                           e, frame_idx, len(gt_centers), len(pred_centers))
                # Fallback: no matches
                FN += len(gt_centers)
                FP += len(pred_centers)
                continue
            
            matched_g = set()
            matched_p = set()
            for i, j in zip(rows, cols):
                if np.isfinite(C[i, j]):
                    matched_g.add(i)
                    matched_p.add(j)
                    TP += 1
                    errors_cost.append(float(C[i, j]))
                    try:
                        errors_m.append(dist3(gt_centers[i], pred_centers[j]))
                    except Exception:
                        pass
            
            FN += (len(gt_centers) - len(matched_g))
            FP += (len(pred_centers) - len(matched_p))
            
        elif association_method in ["nearest_neighbour", "nn"]:
            # Nearest Neighbour matching (greedy)
            matched_g = set()
            matched_p = set()
            
            # Trier les paires valides par distance
            valid_pairs = []
            for i in range(len(gt_centers)):
                for j in range(len(pred_centers)):
                    if np.isfinite(C[i, j]):
                        valid_pairs.append((C[i, j], i, j))
            
            # Trier par distance croissante (greedy)
            valid_pairs.sort(key=lambda x: x[0])
            
            # Association greedy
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
            
            FN += (len(gt_centers) - len(matched_g))
            FP += (len(pred_centers) - len(matched_p))
            
        elif association_method == "nnjpda":
            # NNJPDA: Nearest-Neighbour Joint Probabilistic Data Association
            # Implémentation similaire à celle du tracker
            matched_g = set()
            matched_p = set()
            
            # Gate threshold based on distance metric
            if distance_metric == "mahalanobis":
            # Costs are linearized √d² in C, so thresholds must be linear too (matches tracker)
            gate_threshold = float(np.sqrt(gating_threshold_sq))
            cost_threshold = gate_threshold + float(cfg.CLASS_MISMATCH_PENALTY) * 0.5
            else:
                gate_threshold = gating
                cost_threshold = gating + float(cfg.CLASS_MISMATCH_PENALTY) * 0.5
            
            # Compute association probabilities for all pairs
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
            # Process GT centers in order, matching to highest probability prediction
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
            
        else:
            # Méthode non reconnue, utiliser Hungarian par défaut
            log.warning("Unknown association method '%s', using Hungarian", association_method)
            try:
                rows, cols = linear_sum_assignment(C)
            except ValueError as e:
                log.warning("linear_sum_assignment failed: %s", e)
                FN += len(gt_centers)
                FP += len(pred_centers)
                continue
            
            matched_g = set()
            matched_p = set()
            for i, j in zip(rows, cols):
                if np.isfinite(C[i, j]):
                    matched_g.add(i)
                    matched_p.add(j)
                    TP += 1
                    errors_cost.append(float(C[i, j]))
                    try:
                        errors_m.append(dist3(gt_centers[i], pred_centers[j]))
                    except Exception:
                        pass
            
            FN += (len(gt_centers) - len(matched_g))
            FP += (len(pred_centers) - len(matched_p))

        if num_eval_frames % 100 == 0:
            log.info("Évalué %d frames (TP=%d, FP=%d, FN=%d)", 
                    num_eval_frames, TP, FP, FN)

    precision = TP / max(TP + FP, 1)
    recall = TP / max(TP + FN, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    
    # RMSE always in meters (comparable across metrics)
    rmse = float(np.sqrt(np.mean(np.square(errors_m)))) if errors_m else 0.0

    sigma_ref = float(np.median(sigma_samples)) if sigma_samples else None
    r_eff = None
    if distance_metric == "mahalanobis" and sigma_ref is not None and gating_threshold_sq is not None:
        r_eff = float(sigma_ref * np.sqrt(gating_threshold_sq))

    return {
        "TP": TP, "FP": FP, "FN": FN,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "RMSE": rmse,
        "num_frames": num_eval_frames,
        "gating_dist": gating,
        "filter_type": filter_type,
        "association_method": association_method,
        "distance_metric": distance_metric,
        "only_confirmed": only_confirmed,
        "maha_threshold_sq": gating_threshold_sq,
        "sigma_ref_m": sigma_ref,
        "r_eff_m": r_eff,
    }


def print_results(results: Dict):
    """Affiche les résultats de l'évaluation."""
    print("\n" + "="*70)
    print("RÉSULTATS D'ÉVALUATION (LCAS)")
    print("="*70)
    print(f"\nType de filtre:         {results.get('filter_type', 'N/A')}")
    print(f"Méthode d'association:   {results.get('association_method', 'N/A')}")
    distance_metric = results.get('distance_metric', 'euclidean')
    if distance_metric == "mahalanobis":
        print(f"Seuil de gating (Mahalanobis): {results.get('maha_threshold_sq', 0):.4f} (distance au carré)")
        sigma_ref = results.get("sigma_ref_m", None)
        r_eff = results.get("r_eff_m", None)
        if sigma_ref is not None:
            print(f"σ_ref:                  {sigma_ref:.4f} m")
        if r_eff is not None:
            print(f"Rayon effectif r_eff:   {r_eff:.4f} m")
    else:
        print(f"Seuil de distance:      {results.get('gating_dist', 0):.2f} m")
    print(f"Métrique de distance:   {distance_metric.capitalize()}")
    print(f"Frames évaluées:         {results.get('num_frames', 0)}")
    print(f"Tracks évalués:          {'Confirmés uniquement' if results.get('only_confirmed', True) else 'Tous'}")
    print(f"GT inclus:               Visible (vis=0) + Partially visible (vis=1)")
    print("\n" + "-"*70)
    print("MÉTRIQUES:")
    print("-"*70)
    print(f"Precision:              {results.get('Precision', 0):.4f} ({results.get('TP', 0)}/{results.get('TP', 0) + results.get('FP', 0)})")
    print(f"Recall:                 {results.get('Recall', 0):.4f} ({results.get('TP', 0)}/{results.get('TP', 0) + results.get('FN', 0)})")
    print(f"F1-score:               {results.get('F1-score', 0):.4f}")
    print(f"\nRMSE (sur TP):          {results.get('RMSE', 0):.4f} m")
    print("\n" + "-"*70)
    print("COMPTAGES:")
    print("-"*70)
    print(f"True Positives (TP):    {results.get('TP', 0)}")
    print(f"False Positives (FP):  {results.get('FP', 0)}")
    print(f"False Negatives (FN):  {results.get('FN', 0)}")
    print("="*70 + "\n")


def save_results_to_file(results: Dict, output_file: str = None):
    """
    Sauvegarde les résultats d'évaluation dans un fichier JSON.
    
    Args:
        results: Dictionnaire contenant les résultats
        output_file: Chemin du fichier de sortie (si None, génère un nom automatique)
    """
    if output_file is None:
        # Générer un nom de fichier automatique avec timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filter_type = results.get('filter_type', 'KF')
        association = results.get('association_method', 'hungarian')
        output_file = f"evaluation_results_lcas_{filter_type}_{association}_{timestamp}.json"
    
    # Préparer les données pour la sérialisation JSON
    json_data = {
        "evaluation_mode": "lcas",
        "timestamp": datetime.now().isoformat(),
        "filter_type": results.get('filter_type', 'N/A'),
        "parameters": {
            "gating_dist": results.get('gating_dist'),
            "max_age": cfg.MAX_AGE,
            "association_method": results.get('association_method'),
            "distance_metric": results.get('distance_metric', 'euclidean'),
            "dt": 0.1,
            "only_confirmed": results.get('only_confirmed')
        },
        "results": {
            "Precision": float(results.get('Precision', 0.0)),
            "Recall": float(results.get('Recall', 0.0)),
            "F1-score": float(results.get('F1-score', 0.0)),
            "RMSE": float(results.get('RMSE', 0.0)),
            "TP": int(results.get('TP', 0)),
            "FP": int(results.get('FP', 0)),
            "FN": int(results.get('FN', 0)),
            "num_frames": int(results.get('num_frames', 0))
        }
    }
    
    # Sauvegarder dans le fichier
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, indent=2, ensure_ascii=False)
        log.info("Résultats sauvegardés dans: %s", output_file)
        print(f"\n💾 Résultats sauvegardés dans: {output_file}")
    except Exception as e:
        log.error("Erreur lors de la sauvegarde des résultats: %s", e)
        print(f"\n⚠️  Erreur lors de la sauvegarde: {e}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Évalue le tracker multi-objets avec méthode LCAS (distance euclidienne)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemples d'utilisation:

  # Évaluation avec distance euclidienne:
  python evaluate.py --gating_dist 0.5

  # Avec nearest neighbour association:
  python evaluate.py --gating_dist 0.5 --association_method nearest_neighbour

  # Limiter le nombre de frames:
  python evaluate.py --gating_dist 0.5 --max_frames 1000
  
  # Comparer différentes méthodes d'association:
  python evaluate.py --association_method hungarian
  python evaluate.py --association_method nearest_neighbour
  python evaluate.py --association_method nnjpda
        """
    )
    
    parser.add_argument("--pcd_dir", type=str, default=None, help="Dossier des fichiers PCD")
    parser.add_argument("--label_dir", type=str, default=None, help="Dossier des labels")
    parser.add_argument("--gating_dist", type=float, default=None,
                       help=f"Distance seuil pour considérer un match valide (m). Défaut: {cfg.GATING_DIST:.2f}m (GATING_DIST de config.py)")
    default_association = cfg.ASSOCIATION_METHOD or "hungarian"
    parser.add_argument("--association_method", type=str, default=default_association,
                       choices=["hungarian", "gnn", "nearest_neighbour", "nn", "nnjpda"],
                       help=f"Méthode d'association (défaut: {default_association} depuis config.py)")
    default_filter = cfg.FILTER_TYPE or "KF"
    parser.add_argument("--filter_type", type=str, default=default_filter,
                       choices=["KF", "EKF", "UKF"],
                       help=f"Type de filtre (défaut: {default_filter} depuis config.py)")
    default_distance = cfg.DISTANCE_METRIC or "euclidean"
    parser.add_argument("--distance_metric", type=str, default=default_distance,
                       choices=["euclidean", "mahalanobis"],
                       help=f"Métrique de distance (défaut: {default_distance} depuis config.py)")
    parser.add_argument("--dt", type=float, default=0.1, help="Time step pour le tracker")
    parser.add_argument("--max_frames", type=int, default=None, 
                       help="Nombre maximum de frames à évaluer")
    parser.add_argument("--only_confirmed", action="store_true", default=True,
                       help="Ne compter que les tracks confirmés (par défaut)")
    parser.add_argument("--all_tracks", action="store_false", dest="only_confirmed",
                       help="Compter tous les tracks (pas seulement confirmés)")
    parser.add_argument("--output_file", type=str, default=None,
                       help="Fichier de sortie pour sauvegarder les résultats (JSON). Si non spécifié, génère un nom automatique.")
    parser.add_argument("--no_save", action="store_true", default=False,
                       help="Ne pas sauvegarder les résultats dans un fichier")
    parser.add_argument("--maha_threshold_sq", type=float, default=None,
                       help=f"Seuil Mahalanobis d² (par défaut: {cfg.MAHALANOBIS_GATING_THRESHOLD}).")
    parser.add_argument("--sigma_method", choices=["R", "innovation"], default="R",
                       help="Méthode pour estimer σ_ref (utilisé pour reporter r_eff en mètres).")
    
    args = parser.parse_args()
    
    try:
        results = eval_lcas(
            pcd_dir=args.pcd_dir,
            label_dir=args.label_dir,
            gating_dist=args.gating_dist,
            association_method=args.association_method,
            filter_type=args.filter_type,
            distance_metric=args.distance_metric,
            dt=args.dt,
            max_frames=args.max_frames,
            only_confirmed=args.only_confirmed,
            maha_threshold_sq=args.maha_threshold_sq,
            sigma_method=args.sigma_method
        )
        print_results(results)
        
        # Sauvegarder les résultats dans un fichier
        if not args.no_save:
            save_results_to_file(results, output_file=args.output_file)
    except Exception as e:
        log.exception("Erreur lors de l'évaluation: %s", e)
        raise