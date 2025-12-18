
# -*- coding: utf-8 -*-
import logging
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Type
from scipy.optimize import linear_sum_assignment
from filters import KF3D, EKF3D, UKF3D
from config import (get_logger, ASSOCIATION_METHOD, FILTER_TYPE, GATING_DIST)

log = get_logger("tracker")

# Track management parameters
# Paramètres ajustés pour tolérer les gaps dans les annotations GT
# D'après l'analyse : 44% des gaps sont ≤30 frames, donc ces valeurs protègent la majorité des cas réalistes
# Note: MAX_AGE est passé au constructeur MultiTracker, pas défini ici
CLEAR_REMOVE_AGE = 30  # Frames before removing confirmed track (should be > MAX_AGE) - tolère jusqu'à 30 frames sans annotations
MIN_HITS = 3           # Minimum detections before track is confirmed - augmenté pour réduire les fausses pistes (ghost tracks)
HISTORY_MAX_LEN = 200  # Maximum history length
CLASS_MISMATCH_PENALTY = 1000.0  # Large penalty for class mismatch (prevents cross-class matching)
MERGE_DISTANCE = 0.3   # Distance threshold for merging duplicate tracks (meters) - réduit pour indoor
MERGE_DISTANCE_UNCONFIRMED = 0.4  # Larger distance for unconfirmed tracks (more aggressive merging) - réduit pour indoor
MIN_TRACK_DISTANCE = 0.2  # Minimum distance between tracks to avoid duplicates (meters) - réduit pour être plus strict
MERGE_VELOCITY_THRESHOLD = 0.5  # Velocity similarity threshold for merging (m/s)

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
    Multi-object tracker using Standard Kalman Filter (KF) with configurable association method.
    
    Features:
    - Hungarian algorithm (optimal assignment) or Nearest-Neighbour association
    - Standard Kalman Filter (KF) only
    - Adaptive gating based on track uncertainty
    - Track quality metrics
    - Confirmed vs tentative tracks
    - Automatic merging of duplicate tracks
    - Tracks removed based on age (frames without update)
    
    Association methods:
    - "hungarian": Optimal assignment using Hungarian algorithm (default)
    - "nearest_neighbour" or "nn": Greedy Nearest-Neighbour matching (as in the paper)
    """
    
    def __init__(self, dt: float, gating: float = 1.0, max_age: int = 30,
                 adaptive_gating: bool = True, filter_type: str = None,
                 track_id_mapper = None):
        """
        Initialize tracker.
        
        Args:
            dt: Default time step
            gating: Base gating distance (meters)
            max_age: Maximum age before track removal (frames without update)
            adaptive_gating: Use adaptive gating based on uncertainty
            filter_type: Filter type ("KF", "EKF", or "UKF"). If None, uses FILTER_TYPE from config
            track_id_mapper: Optional TrackIDMapper pour utiliser les IDs du CSV
        """
        self.dt = float(dt)
        self.base_gating = float(gating)
        self.max_age = int(max_age)
        self.adaptive_gating = bool(adaptive_gating)
        self.track_id_mapper = track_id_mapper  # Pour utiliser les IDs du CSV
        self.current_frame_idx = -1  # Pour suivre la frame actuelle
        
        # Select filter type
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
        self.current_frame_idx = -1  # Pour suivre la frame actuelle
        
        # Parameters for association (max_distance used for gating in nearest_neighbour)
        self.max_distance = GATING_DIST  # Maximum distance for association (meters)
        
        # Determine association method
        self.association_method = (ASSOCIATION_METHOD or "hungarian").lower()
        if self.association_method in ["nn", "nearest_neighbour", "nearest-neighbour"]:
            self.association_method = "nearest_neighbour"
            association_name = "Nearest-Neighbour"
        elif self.association_method == "nnjpda":
            self.association_method = "nnjpda"
            association_name = "NNJPDA"
        else:
            self.association_method = "hungarian"
            association_name = "Hungarian"
        
        log.info("MultiTracker init: dt=%.3f gating=%.2f max_age=%d adaptive=%s filter=%s",
                 self.dt, self.base_gating, self.max_age, self.adaptive_gating, filter_name)
        log.info("Association: %s | max_distance=%.1fm (for association gating)",
                 association_name, self.max_distance)

    @staticmethod
    def _dist3(a: Tuple[float, float, float], 
               b: Tuple[float, float, float]) -> float:
        """Euclidean distance in 3D."""
        return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))

    def _get_gating_distance(self, track: Track) -> float:
        """Get gating distance for a track (adaptive or fixed)."""
        if not self.adaptive_gating:
            return self.base_gating
        # Adaptive: base + uncertainty contribution
        uncertainty_factor = min(np.sqrt(track.kf.uncertainty), 2.0)
        return self.base_gating + uncertainty_factor * 0.5

    def predict(self) -> None:
        """Predict next state for all tracks."""
        for tr in self.tracks:
            prev_pos = tr.kf.pos.copy()
            tr.kf.predict()
            tr.age += 1
            tr.time_since_update += 1
            
            # Update total distance traveled (for statistics)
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

    def update(self, detections: List[Tuple[Tuple[float, float, float], str]], 
               frame_idx: int = None) -> None:
        """
        Update tracks with new detections.
        
        Args:
            detections: List of (position, class_name) tuples
                       position is (x, y, z), class_name is "pedestrian", "group", etc.
            frame_idx: Index de la frame actuelle (pour utiliser les Track IDs du CSV)
        
        """
        detections = list(detections) if detections else []
        if frame_idx is not None:
            self.current_frame_idx = frame_idx
        
        log.debug("Update: %d det(s), %d track(s), frame_idx=%s",
                  len(detections), len(self.tracks), self.current_frame_idx)
        
        # Si on a un mapper de Track IDs, obtenir les IDs pour cette frame
        track_id_mapping = {}
        if self.track_id_mapper is not None and self.current_frame_idx >= 0:
            track_id_mapping = self.track_id_mapper.get_track_ids_for_frame(
                self.current_frame_idx, detections
            )
            if track_id_mapping:
                log.debug("Utilisation de %d Track IDs depuis CSV pour frame %d", 
                         len(track_id_mapping), self.current_frame_idx)

        # Important: Tracks can persist even without detections in current frame
        # This is normal behavior - tracks continue predicting position even when
        # objects are temporarily occluded or not detected.
        # Tracks are only removed after MAX_AGE frames without update.

        # Match detections to tracks using selected association method
        if len(detections) > 0 and len(self.tracks) > 0:
            # Build cost matrix with adaptive gating and class matching
            C = np.full((len(detections), len(self.tracks)), 
                       np.inf, dtype=np.float64)
            
            for i, (d_pos, d_class) in enumerate(detections):
                for j, tr in enumerate(self.tracks):
                    dist = self._dist3(d_pos, tr.kf.pos)
                    gating_dist = self._get_gating_distance(tr)
                    
                    # Check if within gating distance
                    if dist <= gating_dist:
                        # Base cost: distance + uncertainty
                        uncertainty_penalty = tr.kf.uncertainty * 0.1
                        base_cost = dist + uncertainty_penalty
                        
                        # Add large penalty if classes don't match
                        # But be more lenient with unconfirmed tracks (hits < MIN_HITS)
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
                            
                            # Penalize if classes don't match
                            # But allow class changes for unconfirmed tracks (they might be misclassified initially)
                            if not tr.is_confirmed:
                                # Unconfirmed tracks can change class (smaller penalty)
                                if (tr_is_ped and not det_is_ped) or (tr_is_group and not det_is_group):
                                    class_penalty = CLASS_MISMATCH_PENALTY * 0.5  # Reduced penalty
                                elif (det_is_ped and not tr_is_ped) or (det_is_group and not tr_is_group):
                                    class_penalty = CLASS_MISMATCH_PENALTY * 0.5  # Reduced penalty
                            else:
                                # Confirmed tracks: strict class matching
                                if (tr_is_ped and not det_is_ped) or (tr_is_group and not det_is_group):
                                    class_penalty = CLASS_MISMATCH_PENALTY
                                elif (det_is_ped and not tr_is_ped) or (det_is_group and not tr_is_group):
                                    class_penalty = CLASS_MISMATCH_PENALTY
                        # If track has no class yet, allow matching (will be set from detection)
                        
                        C[i, j] = base_cost + class_penalty
            
            # Use selected association method
            if self.association_method == "nearest_neighbour":
                match_pairs = self._associate_nearest_neighbour(C, detections)
            elif self.association_method == "nnjpda":
                match_pairs = self._associate_nnjpda(C, detections)
            else:  # hungarian (default)
                match_pairs = self._associate_hungarian(C, detections)
            
            # Process matches
            for i, j in match_pairs:
                d_pos, d_class = detections[i]
                tr = self.tracks[j]
                
                prev_pos = tr.kf.pos.copy()
                tr.kf.update(d_pos)
                tr.age = 0
                tr.time_since_update = 0
                tr.hits += 1
                
                # Update total distance traveled (for statistics)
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
                if self.association_method == "nearest_neighbour":
                    method_name = "NN"
                elif self.association_method == "nnjpda":
                    method_name = "NNJPDA"
                else:
                    method_name = "HUN"
                log.debug("%s Match det[%d] (%s) -> track[%d] (%s) (dist=%.3f, hits=%d, quality=%.2f, total_dist=%.2fm)",
                          method_name, i, d_class, tr.id, tr.class_name, C[i, j], tr.hits, tr.quality, tr.total_distance)

            # Create new tracks for unmatched detections
            matched_detection_indices = {i for i, _ in match_pairs}
            for i, (d_pos, d_class) in enumerate(detections):
                if i not in matched_detection_indices:
                    # Check if this detection is too close to an existing track
                    # to avoid creating duplicate tracks for the same object
                    too_close = False
                    for tr in self.tracks:
                        dist = self._dist3(d_pos, tr.kf.pos)
                        # Allow matching if classes are compatible and distance is reasonable
                        class_compatible = (
                            not tr.class_name or not d_class or
                            tr.class_name.lower() == d_class.lower() or
                            ("pedestrian" in tr.class_name.lower() and "pedestrian" in d_class.lower()) or
                            ("group" in tr.class_name.lower() and "group" in d_class.lower())
                        )
                        if dist < MIN_TRACK_DISTANCE and class_compatible:
                            too_close = True
                            log.debug("Skip spawn: detection too close to track %d (dist=%.3f < %.3f)",
                                     tr.id, dist, MIN_TRACK_DISTANCE)
                            break
                    
                    if not too_close:
                        # Utiliser le Track ID du CSV si disponible
                        track_id = None
                        if track_id_mapping:
                            # Chercher le Track ID correspondant à cette détection
                            for tid, (mapped_pos, mapped_class) in track_id_mapping.items():
                                if np.linalg.norm(np.array(d_pos) - np.array(mapped_pos)) < 0.01:
                                    track_id = tid
                                    break
                        self._spawn(d_pos, d_class, track_id=track_id)
        else:
            # No existing tracks, create new ones for all detections
            for d_pos, d_class in detections:
                # Utiliser le Track ID du CSV si disponible
                track_id = None
                if track_id_mapping:
                    for tid, (mapped_pos, mapped_class) in track_id_mapping.items():
                        if np.allclose(d_pos, mapped_pos, atol=0.01):
                            track_id = tid
                            break
                self._spawn(d_pos, d_class, track_id=track_id)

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
        try:
            rows, cols = linear_sum_assignment(C)
        except ValueError as e:
            # Handle infeasible cost matrix (can happen with certain configurations)
            log.warning("linear_sum_assignment failed (infeasible matrix): %s. Returning empty matches.", e)
            return []
        
        if log.isEnabledFor(logging.DEBUG):
            log.debug("Cost matrix (showing non-inf):\n%s",
                     np.array2string(
                         np.where(np.isfinite(C), C, 0),
                         precision=3, floatmode="fixed"
                     ))

        # Process matches and collect valid pairs
        # Accept matches with cost < CLASS_MISMATCH_PENALTY (includes reduced penalties for unconfirmed tracks)
        match_pairs = []
        for i, j in zip(rows, cols):
            if np.isfinite(C[i, j]) and C[i, j] < CLASS_MISMATCH_PENALTY:  # Valid match
                match_pairs.append((i, j))
            elif np.isfinite(C[i, j]) and C[i, j] >= CLASS_MISMATCH_PENALTY:
                # Strict class mismatch for confirmed tracks - don't match
                log.debug("Reject match det[%d] (%s) -> track[%d] (%s): class mismatch (cost=%.2f)",
                         i, detections[i][1], self.tracks[j].id, self.tracks[j].class_name, C[i, j])
        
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
                
                # Check if this is a valid match (within gating and max distance)
                if np.isfinite(C[i, j]) and C[i, j] < CLASS_MISMATCH_PENALTY:
                    # Also check maximum tracking distance constraint
                    dist = self._dist3(d_pos, tr.kf.pos)
                    if dist <= self.max_distance and C[i, j] < best_cost:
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
        - Applies probabilistic association weights based on Euclidean distance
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
        
        # Gate threshold based on gating distance
        gate_threshold = self.base_gating
        
        # Compute association probabilities for all pairs
        association_probs = np.zeros_like(C)
        for i in range(len(detections)):
            for j in range(len(self.tracks)):
                if np.isfinite(C[i, j]) and C[i, j] < CLASS_MISMATCH_PENALTY:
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
        for i, (_d_pos, _d_class) in enumerate(detections):
            if i in matched_d:
                continue
            
            best_track_idx = None
            best_prob = 0.0
            
            # Find track with highest association probability
            for j, _tr in enumerate(self.tracks):
                if j in matched_t:
                    continue
                
                # Check if this is a valid match
                if np.isfinite(C[i, j]) and C[i, j] < CLASS_MISMATCH_PENALTY:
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
        for i, tr1 in enumerate(self.tracks):
            if tr1.id in to_remove_ids:
                continue
            
            for j, tr2 in enumerate(self.tracks[i+1:], start=i+1):
                if tr2.id in to_remove_ids:
                    continue
                
                # Calculate distance between tracks
                dist = self._dist3(tr1.kf.pos, tr2.kf.pos)
                
                # Use adaptive merge distance: larger for unconfirmed tracks
                merge_threshold = MERGE_DISTANCE
                if not tr1.is_confirmed or not tr2.is_confirmed:
                    merge_threshold = MERGE_DISTANCE_UNCONFIRMED
                
                # Also check velocity similarity for tracks that are moving
                vel1 = tr1.kf.vel
                vel2 = tr2.kf.vel
                vel_similarity = True
                if vel1 is not None and vel2 is not None:
                    vel1_mag = np.linalg.norm(vel1)
                    vel2_mag = np.linalg.norm(vel2)
                    # If both tracks are moving, check if velocities are similar
                    if vel1_mag > 0.1 or vel2_mag > 0.1:  # At least one is moving
                        vel_diff = np.linalg.norm(vel1 - vel2)
                        vel_similarity = vel_diff < MERGE_VELOCITY_THRESHOLD
                
                # Check if tracks are close enough to be merged
                # Also consider velocity similarity for better merging
                # Be more aggressive with tracks that haven't been updated recently
                time_since_update_both = max(tr1.time_since_update, tr2.time_since_update)
                if time_since_update_both > 5:  # If at least one track is stale
                    merge_threshold *= 1.5  # Increase merge distance for stale tracks
                
                if dist < merge_threshold and vel_similarity:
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
                        if tr1.hits > tr2.hits:
                            keep_track, remove_track = tr1, tr2
                        elif tr2.hits > tr1.hits:
                            keep_track, remove_track = tr2, tr1
                        elif tr1.kf.uncertainty < tr2.kf.uncertainty:
                            keep_track, remove_track = tr1, tr2
                        else:
                            keep_track, remove_track = tr2, tr1
                        
                        # Merge hits (take maximum to preserve track quality)
                        keep_track.hits = max(keep_track.hits, remove_track.hits)
                        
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
                            log.info("Merged duplicate tracks: %d (hits=%d, unc=%.3f, confirmed=%s) + %d (hits=%d, unc=%.3f, confirmed=%s) -> %d (dist=%.3f, vel_sim=%s)",
                                    remove_track.id, remove_track.hits, remove_track.kf.uncertainty, remove_track.is_confirmed,
                                    keep_track.id, keep_track.hits, keep_track.kf.uncertainty, keep_track.is_confirmed,
                                    keep_track.id, dist, vel_similarity)
        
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

    def _spawn(self, pos: Tuple[float, float, float], class_name: str = "", 
               track_id: Optional[int] = None) -> None:
        """
        Create a new track from a detection.
        
        Args:
            pos: Position (x, y, z)
            class_name: Class name
            track_id: Track ID à utiliser (si None, génère un nouvel ID)
        """
        # Utiliser le Track ID fourni ou générer un nouveau
        if track_id is not None:
            # Vérifier si ce Track ID existe déjà
            existing_track = next((t for t in self.tracks if t.id == track_id), None)
            if existing_track:
                log.warning("Track ID %d existe déjà, utilisation d'un nouvel ID", track_id)
                track_id = None
        
        if track_id is None:
            track_id = self._next_id
            self._next_id += 1
        
        # Create Standard Kalman Filter instance
        kf_instance = self.filter_class(self.dt, pos)
        tr = Track(id=track_id, kf=kf_instance, class_name=class_name)
        tr.hits = 1
        tr.last_detection = np.asarray(pos)
        tr.total_distance = 0.0  # Initialize total distance
        tr.step_history()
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
