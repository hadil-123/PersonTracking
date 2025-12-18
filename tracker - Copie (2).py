# -*- coding: utf-8 -*-
import logging
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Type
from scipy.optimize import linear_sum_assignment
from filters import KF3D, EKF3D, UKF3D
import config as cfg
from config import (
    get_logger, 
    CLEAR_REMOVE_AGE,
    MIN_HITS,
    HISTORY_MAX_LEN,
    MERGE_DISTANCE,
    MERGE_DISTANCE_UNCONFIRMED,
    MIN_TRACK_DISTANCE,
    FILTER_TYPE,
    PEDESTRIAN_SPEED_MIN,
    PEDESTRIAN_SPEED_MAX,
    PEDESTRIAN_SPEED_TYPICAL,
    GATING_DIST,
)

log = get_logger("tracker")

@dataclass
class Track:
    """Represents a single tracked object."""
    id: int
    kf: KF3D
    class_name: str = ""  # Object class: "pedestrian", "group", etc.
    age: int = 0
    hits: int = 0  # Number of successful detections
    time_since_update: int = 0  # Frames since last update
    history: List[np.ndarray] = field(default_factory=list)
    last_detection: Optional[np.ndarray] = None
    total_distance: float = 0.0  # Total distance traveled (meters) for statistics

    @property
    def is_confirmed(self) -> bool:
        """Track is confirmed if it has enough hits."""
        return self.hits >= MIN_HITS

    @property
    def quality(self) -> float:
        """Track quality score (0-1)."""
        if self.hits == 0:
            return 0.0
        # Quality based on hit ratio and uncertainty
        hit_ratio = min(self.hits / (self.hits + self.time_since_update), 1.0)
        uncertainty_norm = min(self.kf.uncertainty / 1.0, 1.0)  # Normalize
        return hit_ratio * (1.0 - uncertainty_norm * 0.5)
    
    @property
    def enhanced_quality(self) -> float:
        """
        Qualité améliorée pour person-following.
        Prend en compte la durée de vie, l'incertitude et la stabilité spatiale.
        """
        base_quality = self.quality
        
        # Bonus pour tracks longs
        if self.age > 10:
            base_quality += 0.1
        
        # Bonus pour faible incertitude
        if self.kf.uncertainty < 0.5:
            base_quality += 0.1
        
        # Malus pour tracks instables (position changeante)
        if len(self.history) > 3:
            try:
                recent_positions = np.array(self.history[-3:])
                if recent_positions.shape[0] >= 3 and recent_positions.shape[1] >= 2:
                    recent_changes = np.std(recent_positions, axis=0)
                    position_instability = np.mean(recent_changes[:2])  # x,y seulement
                    if position_instability > 0.2:  # > 20cm d'instabilité
                        base_quality -= 0.15
            except Exception:
                # En cas d'erreur (format inattendu), ignorer le malus
                pass
        
        return min(max(base_quality, 0.0), 1.0)

    def step_history(self) -> None:
        """Add current position to history."""
        # Get position and ensure it's a 1D array
        pos = self.kf.pos
        if hasattr(pos, 'flatten'):
            pos = pos.flatten()
        # Ensure we have exactly 3 values
        if len(pos) >= 3:
            self.history.append(pos[:3].copy())
        else:
            log.warning("Track %d: invalid position in step_history, shape=%s", self.id, getattr(pos, 'shape', 'unknown'))
        if len(self.history) > HISTORY_MAX_LEN:
            self.history.pop(0)
    
    def update_history(self) -> None:
        """Update the last history entry with current position (used after update to replace predicted position)."""
        if len(self.history) > 0:
            # Get position and ensure it's a 1D array
            pos = self.kf.pos
            if hasattr(pos, 'flatten'):
                pos = pos.flatten()
            # Ensure we have exactly 3 values
            if len(pos) >= 3:
                self.history[-1] = pos[:3].copy()
            else:
                log.warning("Track %d: invalid position in update_history, shape=%s", self.id, getattr(pos, 'shape', 'unknown'))

    def clear(self) -> None:
        """Clear track history."""
        self.history.clear()

class MultiTracker:
    """
    Multi-object tracker using Kalman Filters (KF/EKF/UKF) with configurable association method.
    
    Features:
    - Hungarian algorithm (optimal assignment) or Nearest-Neighbour association
    - Multiple filter types: KF (Standard Kalman Filter), EKF (Extended Kalman Filter), UKF (Unscented Kalman Filter)
    - Euclidean or Mahalanobis distance gating
    - Track quality metrics
    - Confirmed vs tentative tracks
    - Automatic merging of duplicate tracks
    - Tracks removed based on age (frames without update)
    
    Association methods:
    - "hungarian" or "gnn": Optimal assignment using Hungarian algorithm (Global Nearest Neighbor)
    - "nearest_neighbour" or "nn": Greedy Nearest-Neighbour matching (as in the paper)
    - "nnjpda": Nearest-Neighbour Joint Probabilistic Data Association
    """
    
    def __init__(self, dt: float, gating: float = 1.0, max_age: int = 30,
                 adaptive_gating: bool = False, filter_type: str = None):
        """
        Initialize tracker.
        
        Args:
            dt: Default time step
            gating: Gating distance (meters) for Euclidean distance matching
            max_age: Maximum age before track removal (frames without update)
            adaptive_gating: Ignored (kept for compatibility, always uses Euclidean distance)
            filter_type: Filter type ("KF", "EKF", or "UKF")
        """
        self.dt = float(dt)
        self.base_gating = float(gating)
        self.max_age = int(max_age)
        # adaptive_gating parameter is ignored - always uses Euclidean distance
        
        # Determine filter type
        filter_type = (filter_type or FILTER_TYPE or "KF").upper()
        if filter_type == "EKF":
            self.filter_class: Type = EKF3D
            filter_name = "Extended Kalman Filter"
        elif filter_type == "UKF":
            self.filter_class: Type = UKF3D
            filter_name = "Unscented Kalman Filter"
        else:
            self.filter_class: Type = KF3D
            filter_name = "Standard Kalman Filter"
        
        self.tracks: List[Track] = []
        self._next_id = 0
        
        # Parameters for association (use cfg.* so evaluate scripts can override config at runtime)
        self.max_distance = self.base_gating  # Use base_gating instead of separate cfg.MAX_DISTANCE
        
        # Determine distance metric
        self.distance_metric = (cfg.DISTANCE_METRIC or "euclidean").lower()
        if self.distance_metric not in ["euclidean", "mahalanobis"]:
            log.warning("Unknown distance metric '%s', using 'euclidean'", self.distance_metric)
            self.distance_metric = "euclidean"
        
        # Determine association method
        self.association_method = (cfg.ASSOCIATION_METHOD or "hungarian").lower()
        if self.association_method in ["nn", "nearest_neighbour", "nearest-neighbour"]:
            self.association_method = "nearest_neighbour"
            association_name = "Nearest-Neighbour"
        elif self.association_method == "nnjpda":
            association_name = "NNJPDA"
        elif self.association_method == "gnn":
            self.association_method = "hungarian"  # GNN is alias for Hungarian
            association_name = "GNN (Hungarian)"
        else:
            self.association_method = "hungarian"
            association_name = "Hungarian"
        
        log.info("MultiTracker init: dt=%.3f gating=%.2f max_age=%d filter=%s",
                 self.dt, self.base_gating, self.max_age, filter_name)
        log.info("Association: %s | Distance: %s | gating=%.1fm",
                 association_name, self.distance_metric, self.base_gating)

    @staticmethod
    def _dist3(a: Tuple[float, float, float], 
               b: Tuple[float, float, float]) -> float:
        """Euclidean distance in 3D."""
        return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))

    def _mahalanobis_distance(self, measurement: np.ndarray, track: Track) -> float:
        """
        Calcule la distance de Mahalanobis entre une mesure et une prédiction.
        
        Formule: d² = (z - Hx)ᵀ S⁻¹ (z - Hx)
        où S = H P Hᵀ + R (covariance d'innovation)
        
        Args:
            measurement: Position mesurée (3,)
            track: Objet Track avec filtre Kalman
        
        Returns:
            Distance de Mahalanobis au carré (float). Note: pour le calcul de coût
            dans la matrice C, on utilise ensuite la racine de cette quantité
            (distance linéaire) afin d'être cohérent avec les distances Euclidiennes
            et les pénalités additives.
        """
        # Position prédite
        z_pred = track.kf.H @ track.kf.x
        
        # Innovation (différence entre mesure et prédiction)
        innovation = measurement - z_pred.flatten()
        
        # Covariance d'innovation (S = H P Hᵀ + R)
        # MODIFIÉ: utilisez get_innovation_covariance() si disponible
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

    def _get_cost_threshold(self) -> float:
        """
        Get cost threshold based on distance metric.
        
        Returns:
            Cost threshold for association (linearized for Mahalanobis, linear for Euclidean)
        """
        if self.distance_metric == "mahalanobis":
            # Pour Mahalanobis, _mahalanobis_distance() renvoie d². Dans la matrice
            # de coût on utilise √(d²) pour rester sur une échelle linéaire,
            # comparable aux distances Euclidiennes et aux pénalités de classe.
            # Le seuil doit donc être exprimé en mètres (√ du seuil au carré).
            return np.sqrt(cfg.MAHALANOBIS_GATING_THRESHOLD) + cfg.CLASS_MISMATCH_PENALTY * 0.5
        else:
            # Pour Euclidien, le coût est déjà une distance linéaire.
            return self.base_gating + cfg.CLASS_MISMATCH_PENALTY * 0.5

    def predict(self) -> None:
        """Predict next state for all tracks."""
        for tr in self.tracks:
            # Store position before prediction for distance calculation
            prev_pos = tr.kf.pos.copy()
            
            # Apply Kalman prediction
            tr.kf.predict()
            tr.age += 1
            tr.time_since_update += 1
            
            # Update total distance traveled (for statistics)
            # This represents the movement predicted by the motion model
            curr_pos = tr.kf.pos
            if prev_pos is not None and curr_pos is not None:
                # Ensure positions are 1D arrays
                prev_pos_flat = prev_pos.flatten()[:3] if prev_pos.ndim > 1 else prev_pos[:3]
                curr_pos_flat = curr_pos.flatten()[:3] if curr_pos.ndim > 1 else curr_pos[:3]
                dist_step = self._dist3(
                    tuple(prev_pos_flat),
                    tuple(curr_pos_flat)
                )
                tr.total_distance += dist_step
            
            # Add current position to history after prediction (for trace visualization)
            tr.step_history()
        
        if self.tracks:
            log.debug("Predict %d track(s), ages=%s",
                     len(self.tracks), [t.age for t in self.tracks])

    def update(self, detections: List[Tuple[Tuple[float, float, float], str]]) -> None:
        """
        Update tracks with new detections.
        
        Args:
            detections: List of (position, class_name) tuples
                       position is (x, y, z), class_name is "pedestrian", "group", etc.
        
        """
        detections = list(detections) if detections else []
        log.debug("Update: %d det(s), %d track(s)",
                  len(detections), len(self.tracks))

        # Important: Tracks can persist even without detections in current frame
        # This is normal behavior - tracks continue predicting position even when
        # objects are temporarily occluded or not detected.
        # Tracks are only removed after MAX_AGE frames without update.

        # Match detections to tracks using selected association method
        if len(detections) > 0 and len(self.tracks) > 0:
            # Trier les tracks par ID pour garantir un ordre déterministe
            # (important pour NN/NNJPDA quand plusieurs tracks ont le même coût)
            sorted_tracks = sorted(self.tracks, key=lambda tr: tr.id)
            track_id_to_index = {tr.id: j for j, tr in enumerate(self.tracks)}
            
            # Build cost matrix with selected distance metric and class matching
            C = np.full((len(detections), len(self.tracks)), 
                       np.inf, dtype=np.float64)
            
            for i, (d_pos, d_class) in enumerate(detections):
                for j, tr in enumerate(sorted_tracks):
                    # Utiliser l'index original dans self.tracks pour la matrice C
                    orig_j = track_id_to_index[tr.id]
                    
                    # Use selected distance metric for gating and cost
                    if self.distance_metric == "mahalanobis":
                        # VRAIE distance de Mahalanobis (au carré)
                        dist_sq = self._mahalanobis_distance(np.asarray(d_pos), tr)
                        # Seuil est déjà au carré pour Mahalanobis
                        within_gate = dist_sq <= cfg.MAHALANOBIS_GATING_THRESHOLD
                        # Utiliser la racine pour rester dans une échelle linéaire comparable aux pénalités
                        base_cost = np.sqrt(max(dist_sq, 0.0))
                    else:
                        # Distance Euclidienne (défaut)
                        dist = self._dist3(d_pos, tr.kf.pos)
                        within_gate = dist <= self.base_gating
                        base_cost = dist
                    
                    if within_gate:
                        # Add uncertainty penalty (scaled appropriately)
                        if self.distance_metric == "mahalanobis":
                            # For Mahalanobis, uncertainty is already incorporated in the distance
                            uncertainty_penalty = 0.0  # No additional penalty needed
                        else:
                            uncertainty_penalty = tr.kf.uncertainty * 0.1
                        base_cost = base_cost + uncertainty_penalty
                    else:
                        continue  # Skip if outside gating
                    
                    # Add class penalty if classes don't match
                    # MODIFIÉ: pénalité réduite et logique améliorée
                    class_penalty = 0.0
                    if tr.class_name and d_class:
                        # Normalize class names for comparison
                        tr_class_norm = tr.class_name.lower().strip()
                        d_class_norm = d_class.lower().strip()
                        
                        # Determine if detection is pedestrian or group
                        det_is_ped = "pedestrian" in d_class_norm
                        det_is_group = "group" in d_class_norm
                        tr_is_ped = "pedestrian" in tr_class_norm
                        tr_is_group = "group" in tr_class_norm
                        
                        # Apply class penalty ONLY if classes are clearly incompatible
                        # Allow pedestrian <-> group transitions with small penalty
                        if (tr_is_ped and det_is_group) or (tr_is_group and det_is_ped):
                            # Different classes but both are human-related: small penalty
                            class_penalty = cfg.CLASS_MISMATCH_PENALTY * 0.3
                        elif (tr_is_ped and not det_is_ped and not det_is_group) or \
                             (tr_is_group and not det_is_group and not det_is_ped) or \
                             (det_is_ped and not tr_is_ped and not tr_is_group) or \
                             (det_is_group and not tr_is_group and not tr_is_ped):
                            # Complete class mismatch (e.g., pedestrian -> vehicle): normal penalty
                            class_penalty = cfg.CLASS_MISMATCH_PENALTY
                        else:
                            # Same or compatible classes: no penalty
                            class_penalty = 0.0
                    
                    C[i, orig_j] = base_cost + class_penalty
            
            # Use selected association method
            if self.association_method == "nearest_neighbour" or self.association_method == "nn":
                match_pairs = self._associate_nearest_neighbour(C, detections)
            elif self.association_method == "nnjpda":
                match_pairs = self._associate_nnjpda(C, detections)
            else:  # hungarian or gnn (default)
                match_pairs = self._associate_hungarian(C, detections)
            
            # Process matches
            for i, j in match_pairs:
                d_pos, d_class = detections[i]
                tr = self.tracks[j]
                
                # Store position before update for distance calculation
                prev_pos = tr.kf.pos.copy()
                
                # Apply Kalman update
                tr.kf.update(d_pos)
                tr.age = 0
                tr.time_since_update = 0
                tr.hits += 1
                
                # Update total distance traveled (for statistics)
                # This represents the correction applied by the Kalman update
                curr_pos = tr.kf.pos
                if prev_pos is not None and curr_pos is not None:
                    # Ensure positions are 1D arrays
                    prev_pos_flat = prev_pos.flatten()[:3] if prev_pos.ndim > 1 else prev_pos[:3]
                    curr_pos_flat = curr_pos.flatten()[:3] if curr_pos.ndim > 1 else curr_pos[:3]
                    dist_step = self._dist3(
                        tuple(prev_pos_flat),
                        tuple(curr_pos_flat)
                    )
                    tr.total_distance += dist_step
                
                # Update class if not set or if detection class is more specific
                if not tr.class_name or (d_class and len(d_class) > len(tr.class_name)):
                    tr.class_name = d_class
                
                tr.last_detection = np.asarray(d_pos)
                
                # Update the last history entry with the corrected position after update
                tr.update_history()
                
                # Log the match
                if self.association_method == "nearest_neighbour" or self.association_method == "nn":
                    method_name = "NN"
                elif self.association_method == "nnjpda":
                    method_name = "NNJPDA"
                else:  # hungarian or gnn (default)
                    method_name = "GNN"
                
                log.debug("%s Match det[%d] (%s) -> track[%d] (%s) (dist=%.3f, hits=%d, quality=%.2f, total_dist=%.2fm)",
                          method_name, i, d_class, tr.id, tr.class_name, C[i, j], tr.hits, tr.quality, tr.total_distance)

            # Create new tracks for unmatched detections
            matched_detection_indices = {i for i, _ in match_pairs}
            for i, (d_pos, d_class) in enumerate(detections):
                if i not in matched_detection_indices:
                    # Check if this detection is too close to an existing track
                    # to avoid creating duplicate tracks for the same object
                    too_close = False
                    closest_track = None
                    closest_dist = float('inf')
                    
                    for tr in self.tracks:
                        # Use Euclidean distance for spawn check (consistent regardless of distance metric)
                        dist = self._dist3(d_pos, tr.kf.pos)
                        # Allow matching if classes are compatible and distance is reasonable
                        class_compatible = (
                            not tr.class_name or not d_class or
                            tr.class_name.lower() == d_class.lower() or
                            ("pedestrian" in tr.class_name.lower() and "pedestrian" in d_class.lower()) or
                            ("group" in tr.class_name.lower() and "group" in d_class.lower())
                        )
                        
                        if dist < closest_dist and class_compatible:
                            closest_track = tr
                            closest_dist = dist
                        
                        if dist < MIN_TRACK_DISTANCE and class_compatible:
                            too_close = True
                            # Si la détection est très proche (< GATING_DIST), forcer l'association
                            # au lieu de simplement skip spawn (pour éviter de perdre la détection)
                            if dist < GATING_DIST:
                                # Forcer l'association au track le plus proche
                                log.debug("Force association: detection at dist=%.3f to track %d (was not matched, within gating)",
                                         dist, tr.id)
                                # Forcer l'update du track actuel (qui est le plus proche car on break après)
                                tr.kf.update(np.asarray(d_pos))
                                tr.hits += 1
                                tr.time_since_update = 0
                                tr.last_detection = np.asarray(d_pos)
                                if d_class:
                                    tr.class_name = d_class
                            else:
                                log.debug("Skip spawn: detection too close to track %d (dist=%.3f < %.3f, outside gating)",
                                         tr.id, dist, MIN_TRACK_DISTANCE)
                            break
                    
                    if not too_close:
                        self._spawn(d_pos, d_class)
        else:
            # No existing tracks, create new ones for all detections
            for d_pos, d_class in detections:
                self._spawn(d_pos, d_class)

        # Merge duplicate tracks (tracks that are too close to each other)
        self._merge_duplicate_tracks()

        # Remove old tracks (based on age: frames without update)
        self._remove_old_tracks()

    def _associate_hungarian(self, C: np.ndarray, detections: List[Tuple[Tuple[float, float, float], str]]) -> List[Tuple[int, int]]:
        """
        Associate detections to tracks using Hungarian algorithm (optimal assignment).
        
        Returns:
            List of (detection_idx, track_idx) pairs
        """
        # Check if there are any valid matches (finite values in cost matrix)
        has_valid_matches = np.any(np.isfinite(C))
        
        if not has_valid_matches:
            # No valid matches possible - all detections are too far or class mismatches
            log.debug("No valid matches: all costs are infinite")
            return []
        
        # Hungarian algorithm for optimal assignment
        # Vérifier si la matrice est vide (tous les coûts sont infinis)
        if not np.any(np.isfinite(C)):
            log.debug("No valid matches: all costs are infinite (all detections outside gating distance)")
            return []
        
        try:
            rows, cols = linear_sum_assignment(C)
        except ValueError as e:
            # Handle infeasible cost matrix (peut arriver avec certaines configurations)
            log.warning("linear_sum_assignment failed (infeasible matrix): %s. Returning empty matches.", e)
            return []
        
        if log.isEnabledFor(logging.DEBUG):
            log.debug("Cost matrix (showing non-inf):\n%s",
                     np.array2string(
                         np.where(np.isfinite(C), C, 0),
                         precision=3, floatmode="fixed"
                     ))

        # Process matches and collect valid pairs
        # Accept matches with reasonable cost (allow some class mismatch)
        # Threshold depends on distance metric (linearized for Mahalanobis, linear for Euclidean)
        cost_threshold = self._get_cost_threshold()
        match_pairs = []
        for i, j in zip(rows, cols):
            if np.isfinite(C[i, j]) and C[i, j] < cost_threshold:
                match_pairs.append((i, j))
            elif np.isfinite(C[i, j]) and C[i, j] >= cost_threshold:
                # Cost too high (likely class mismatch or too far) - don't match
                log.debug("Reject match det[%d] (%s) -> track[%d] (%s): cost too high (cost=%.2f >= threshold=%.2f)",
                         i, detections[i][1], self.tracks[j].id, self.tracks[j].class_name, C[i, j], cost_threshold)
        
        return match_pairs

    def _associate_nearest_neighbour(self, C: np.ndarray, detections: List[Tuple[Tuple[float, float, float], str]]) -> List[Tuple[int, int]]:
        """
        Associate detections to tracks using Nearest-Neighbour (greedy matching).
        As described in "Online Learning for Human Classification in 3D LiDAR-based Tracking".
        
        Returns:
            List of (detection_idx, track_idx) pairs
        """
        matched_d = set()
        matched_t = set()
        match_pairs = []  # List of (detection_idx, track_idx) pairs

        # Threshold depends on distance metric (linearized for Mahalanobis, linear for Euclidean)
        # Compute it once outside the loops for efficiency and consistency
        cost_threshold = self._get_cost_threshold()
        
        # Process detections in order (Nearest-Neighbour is greedy)
        for i, (d_pos, d_class) in enumerate(detections):
            if i in matched_d:
                continue
            
            best_track_idx = None
            best_cost = float('inf')
            
            # Find nearest track for this detection
            for j, tr in enumerate(self.tracks):
                if j in matched_t:
                    continue
                
                # Check if this is a valid match (within gating distance)
                # Accept matches with reasonable cost (allow some class mismatch)
                if np.isfinite(C[i, j]) and C[i, j] < cost_threshold:
                    if C[i, j] < best_cost:
                        best_cost = C[i, j]
                        best_track_idx = j
            
            # If found a valid match, associate detection to track
            if best_track_idx is not None:
                match_pairs.append((i, best_track_idx))
                matched_d.add(i)
                matched_t.add(best_track_idx)
        
        return match_pairs

    def _associate_nnjpda(self, C: np.ndarray, detections: List[Tuple[Tuple[float, float, float], str]]) -> List[Tuple[int, int]]:
        """
        Associate detections to tracks using Nearest-Neighbour Joint Probabilistic Data Association (NNJPDA).
        
        This is a simplified but correct implementation of NNJPDA:
        - Uses greedy Nearest-Neighbour matching (not full multi-hypothesis JPDA)
        - Applies probabilistic association weights based on distance (Euclidean or Mahalanobis)
        - Combines NN efficiency with probabilistic weighting
        
        Note: This is NOT full academic JPDA (which considers all possible associations),
        but rather "NN-based probabilistic data association" (NNJPDA-inspired).
        This approach is:
        - ✅ Coherent and stable
        - ✅ Comparable to other methods
        - ✅ Suitable for applied research papers
        - ✅ Computationally efficient
        
        The method:
        1. Computes association probabilities for all detection-track pairs
        2. Uses exponential decay model: prob = exp(-cost / threshold)
        3. Performs greedy matching selecting highest probability pairs
        
        Returns:
            List of (detection_idx, track_idx) pairs
        """
        matched_d = set()
        matched_t = set()
        match_pairs = []
        
        # Gate threshold based on distance metric
        if self.distance_metric == "mahalanobis":
            # Costs are linéaires (√d²), donc seuil en mètres
            gate_threshold = np.sqrt(cfg.MAHALANOBIS_GATING_THRESHOLD)
        else:
            gate_threshold = self.base_gating
        
        # Compute association probabilities for all pairs
        # Threshold depends on distance metric (linearized for Mahalanobis, linear for Euclidean)
        cost_threshold = self._get_cost_threshold()
        association_probs = np.zeros_like(C)
        for i in range(len(detections)):
            for j in range(len(self.tracks)):
                if np.isfinite(C[i, j]) and C[i, j] < cost_threshold:
                    # Normalize cost (distance)
                    normalized_cost = C[i, j]
                    
                    # Compute association probability
                    if normalized_cost > gate_threshold:
                        prob = 0.0
                    else:
                        # Simple exponential decay model
                        # Probability decreases with increasing cost
                        prob = np.exp(-normalized_cost / gate_threshold)
                    
                    association_probs[i, j] = prob
        
        # Greedy matching with probabilistic weights
        # Process detections in order, matching to highest probability track
        for i, (d_pos, d_class) in enumerate(detections):
            if i in matched_d:
                continue
            
            best_track_idx = None
            best_prob = 0.0
            
            # Find track with highest association probability
            for j, tr in enumerate(self.tracks):
                if j in matched_t:
                    continue
                
                # Check if this is a valid match
                if np.isfinite(C[i, j]) and C[i, j] < cost_threshold:
                    if association_probs[i, j] > best_prob:
                        best_prob = association_probs[i, j]
                        best_track_idx = j
            
            # If found a valid match with positive probability, associate detection to track
            if best_track_idx is not None and best_prob > 0.0:
                match_pairs.append((i, best_track_idx))
                matched_d.add(i)
                matched_t.add(best_track_idx)
        
        return match_pairs

    def _merge_duplicate_tracks(self) -> None:
        """
        Merge tracks that are too close to each other (likely the same object).
        This prevents duplicate tracks for the same physical object.
        
        Uses adaptive distance based on track confirmation status and also considers
        velocity similarity for better merging of tracks following similar trajectories.
        """
        if len(self.tracks) < 2:
            return
        
        to_remove_ids = set()  # Use set of track IDs to avoid duplicates
        merged_count = 0
        
        # Compare all pairs of tracks
        # Trier les tracks par ID pour garantir un ordre déterministe lors du merging
        sorted_tracks_with_indices = sorted(enumerate(self.tracks), key=lambda x: x[1].id)
        
        for idx1, (i, tr1) in enumerate(sorted_tracks_with_indices):
            if tr1.id in to_remove_ids:
                continue
            
            for idx2, (j, tr2) in enumerate(sorted_tracks_with_indices[idx1+1:], start=idx1+1):
                if tr2.id in to_remove_ids:
                    continue
                
                # Calculate distance between tracks (always use Euclidean for merging)
                dist = self._dist3(tr1.kf.pos, tr2.kf.pos)
                
                # Use adaptive merge distance: larger for unconfirmed tracks
                merge_threshold = MERGE_DISTANCE
                if not tr1.is_confirmed or not tr2.is_confirmed:
                    merge_threshold = MERGE_DISTANCE_UNCONFIRMED
                
                # Pas de vérification de vitesse : fusionner uniquement basé sur la distance
                # La vitesse peut varier à cause du bruit ou des erreurs d'estimation
                
                # Être plus agressif avec les tracks qui n'ont pas été mis à jour récemment
                time_since_update_both = max(tr1.time_since_update, tr2.time_since_update)
                if time_since_update_both > 3:  # Si au moins un track est "stale"
                    merge_threshold *= 1.3  # Augmenter la distance de fusion pour tracks stale
                
                # Fusionner si la distance est suffisamment petite
                if dist < merge_threshold:
                    # Check if classes are compatible
                    class_compatible = (
                        not tr1.class_name or not tr2.class_name or
                        tr1.class_name.lower() == tr2.class_name.lower() or
                        ("pedestrian" in tr1.class_name.lower() and "pedestrian" in tr2.class_name.lower()) or
                        ("group" in tr1.class_name.lower() and "group" in tr2.class_name.lower())
                    )
                    
                    if class_compatible:
                        # Keep the track with more hits (better quality)
                        # If equal hits, keep the one with lower uncertainty
                        # If equal uncertainty, use track ID for deterministic tie-breaking
                        if tr1.hits > tr2.hits:
                            keep_track, remove_track = tr1, tr2
                        elif tr2.hits > tr1.hits:
                            keep_track, remove_track = tr2, tr1
                        elif tr1.kf.uncertainty < tr2.kf.uncertainty:
                            keep_track, remove_track = tr1, tr2
                        elif tr2.kf.uncertainty < tr1.kf.uncertainty:
                            keep_track, remove_track = tr2, tr1
                        else:
                            # Tie-breaking déterministe : garder celui avec le plus petit ID
                            keep_track, remove_track = (tr1, tr2) if tr1.id < tr2.id else (tr2, tr1)
                        
                        # Merge hits: sum observations from both tracks to preserve total evidence
                        keep_track.hits = keep_track.hits + remove_track.hits
                        
                        # Merge history (keep the longer one)
                        if len(remove_track.history) > len(keep_track.history):
                            keep_track.history = remove_track.history.copy()
                        
                        # Use the more specific class name
                        if remove_track.class_name and (
                            not keep_track.class_name or 
                            len(remove_track.class_name) > len(keep_track.class_name)
                        ):
                            keep_track.class_name = remove_track.class_name
                        
                        # Reset time_since_update to prevent premature removal
                        keep_track.time_since_update = min(keep_track.time_since_update, remove_track.time_since_update)
                        
                        # Only add if not already marked for removal (avoid duplicates)
                        if remove_track.id not in to_remove_ids:
                            to_remove_ids.add(remove_track.id)
                            merged_count += 1
                            log.info("Merged duplicate tracks: %d (hits=%d, unc=%.3f, confirmed=%s) + %d (hits=%d, unc=%.3f, confirmed=%s) -> %d (dist=%.3f)",
                                    remove_track.id, remove_track.hits, remove_track.kf.uncertainty, remove_track.is_confirmed,
                                    keep_track.id, keep_track.hits, keep_track.kf.uncertainty, keep_track.is_confirmed,
                                    keep_track.id, dist)
        
        # Remove merged tracks (check if still in list to avoid errors)
        to_remove = [tr for tr in self.tracks if tr.id in to_remove_ids]
        for tr in to_remove:
            tr.clear()
            self.tracks.remove(tr)
        
        if merged_count > 0:
            log.info("Merged %d duplicate track(s), %d remaining", merged_count, len(self.tracks))
        elif len(self.tracks) > 5:  # Log warning if many tracks but no merging
            log.debug("No tracks merged (total tracks: %d, merge_dist: %.2f)", len(self.tracks), MERGE_DISTANCE)

    def _remove_old_tracks(self) -> None:
        """
        Remove tracks based on age (frames without update):
        - Unconfirmed tracks: removed after MAX_AGE frames without update
        - Confirmed tracks: removed after CLEAR_REMOVE_AGE frames without update
        """
        if not self.tracks:
            return
        
        to_remove = []
        
        # Remove tracks based on age (time since last update)
        for tr in self.tracks:
            # Remove unconfirmed tracks that are too old
            if not tr.is_confirmed and tr.time_since_update >= self.max_age:
                to_remove.append(tr)
                log.debug("Remove unconfirmed track %d: time_since_update=%d >= max_age=%d (hits=%d)",
                         tr.id, tr.time_since_update, self.max_age, tr.hits)
            # Remove confirmed tracks that are very old
            elif tr.is_confirmed and tr.time_since_update >= CLEAR_REMOVE_AGE:
                to_remove.append(tr)
                log.debug("Remove confirmed track %d: time_since_update=%d >= clear_age=%d (hits=%d)",
                         tr.id, tr.time_since_update, CLEAR_REMOVE_AGE, tr.hits)
        
        # Remove tracks
        for tr in to_remove:
            tr.clear()
            self.tracks.remove(tr)
        
        if to_remove:
            log.debug("Removed %d track(s), %d remaining", len(to_remove), len(self.tracks))
    
    def _spawn(self, pos: Tuple[float, float, float], class_name: str = "") -> None:
        """Create a new track from a detection."""
        # Initialize velocity for pedestrian tracks based on typical walking speed
        # Normally, the walking speed of the pedestrian is approximately 1.1–1.5 m/s.
        init_vel = None
        if class_name and "pedestrian" in class_name.lower():
            # For pedestrian tracks, initialize with typical walking speed and deterministic direction
            # Use a deterministic pseudo-random sequence based on track ID for reproducibility
            seed = 42 + self._next_id  # Different seed for each track but deterministic
            # Simple LCG (Linear Congruential Generator) for deterministic angles
            a, c, m = 1103515245, 12345, 1 << 31
            pseudo_random = (seed * a + c) % m
            normalized = pseudo_random / m
            theta = normalized * 2 * np.pi
            
            v = PEDESTRIAN_SPEED_TYPICAL
            init_vel = (v * np.cos(theta), v * np.sin(theta), 0.0)
        
        # Create Kalman Filter instance
        kf_instance = self.filter_class(self.dt, pos, init_vel=init_vel)
        
        # Set pedestrian speed constraints if this is a pedestrian track
        if class_name and "pedestrian" in class_name.lower():
            kf_instance.pedestrian_speed_min = PEDESTRIAN_SPEED_MIN
            kf_instance.pedestrian_speed_max = PEDESTRIAN_SPEED_MAX
        
        tr = Track(id=self._next_id, kf=kf_instance, class_name=class_name)
        tr.hits = 1
        tr.last_detection = np.asarray(pos)
        tr.total_distance = 0.0  # Initialize total distance
        tr.step_history()
        self._next_id += 1
        self.tracks.append(tr)
        log.debug("Spawn track id=%d (%s) at %s using %s", 
                 tr.id, class_name, np.asarray(pos, float), self.filter_class.__name__)

    def set_dt_all(self, dt: float) -> None:
        """Update time step for all tracks."""
        self.dt = float(dt)
        for tr in self.tracks:
            tr.kf.set_dt(self.dt)
        log.debug("set_dt_all: dt=%.6f for %d track(s)",
                  self.dt, len(self.tracks))

    def get_confirmed_tracks(self) -> List[Track]:
        """Get list of confirmed tracks only."""
        return [tr for tr in self.tracks if tr.is_confirmed]

    def reset(self) -> None:
        """Reset tracker to initial state (clear all tracks)."""
        for tr in self.tracks:
            tr.clear()
        self.tracks.clear()
        self._next_id = 0
        log.info("Tracker reset: all tracks cleared")

    def get_track_statistics(self) -> dict:
        """Get comprehensive statistics about current tracks."""
        if not self.tracks:
            return {
                "total": 0, "confirmed": 0, "tentative": 0, 
                "avg_quality": 0.0, "avg_age": 0.0, "avg_hits": 0.0,
                "avg_uncertainty": 0.0, "total_hits": 0, "max_age": 0
            }
        
        confirmed = sum(1 for tr in self.tracks if tr.is_confirmed)
        avg_quality = np.mean([tr.quality for tr in self.tracks])
        avg_age = np.mean([tr.age for tr in self.tracks])
        avg_hits = np.mean([tr.hits for tr in self.tracks])
        avg_uncertainty = np.mean([tr.kf.uncertainty for tr in self.tracks])
        total_hits = sum(tr.hits for tr in self.tracks)
        max_age = max(tr.age for tr in self.tracks) if self.tracks else 0
        
        return {
            "total": len(self.tracks),
            "confirmed": confirmed,
            "tentative": len(self.tracks) - confirmed,
            "avg_quality": float(avg_quality),
            "avg_age": float(avg_age),
            "avg_hits": float(avg_hits),
            "avg_uncertainty": float(avg_uncertainty),
            "total_hits": int(total_hits),
            "max_age": int(max_age)
        }