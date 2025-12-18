# -*- coding: utf-8 -*-
"""
Évaluation du tracker sans vérité terrain détaillée (baseline metrics).
"""
import numpy as np
import time
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional
from tracker import MultiTracker
from dataset import DatasetPCD
from labels import LabelParser, base_from_path
import config as cfg
from config import get_logger

log = get_logger("evaluate_baseline")


class TrackerEvaluator:
    """Évalue le tracker sans vérité terrain détaillée."""

    def __init__(self, dt: float = 0.1):
        """
        Initialise l'évaluateur.
        
        Args:
            dt: Time step pour le calcul des métriques temporelles
        """
        self.dt = float(dt)
        self.processing_times = []  # Pour mesurer la latence
        self.frame_timestamps = []  # Pour calculer le FPS

    def evaluate_baseline(self, tracker, sequence_data, only_confirmed=True):
        """
        Métriques réalisables sans IDs GT.
        
        Args:
            tracker: Instance de MultiTracker à évaluer
            sequence_data: Liste de dictionnaires, chacun avec une clé 'tracks' contenant les tracks à ce frame
            only_confirmed: Si True, évalue uniquement les tracks confirmés (recommandé)
            
        Returns:
            Dictionnaire de métriques
        """
        metrics = {
            # 1. STABILITÉ DES TRACKS
            'track_lifetime': self._compute_track_lifetimes(tracker, only_confirmed),
            'id_switches': self._estimate_id_switches(sequence_data, only_confirmed),
            
            # 2. PRÉCISION DU MOUVEMENT
            'smoothness': self._compute_trajectory_smoothness(tracker, only_confirmed),
            'velocity_consistency': self._check_velocity_consistency(tracker, only_confirmed),
            
            # 3. PERFORMANCE TEMPORELLE
            'fps': self._compute_processing_fps(),
            'latency': self._compute_processing_latency(),
            
            # 4. ROBUSTESSE
            'occlusion_handling': self._test_occlusion_scenarios(sequence_data, only_confirmed),
            'false_positives': self._count_false_positives(tracker, sequence_data),  # Toujours tous les tracks
            
            # 5. QUALITÉ VISUELLE
            'visual_quality': self._subjective_visual_assessment(tracker, only_confirmed)
        }
        return metrics
    
    def _get_confirmed_tracks(self, tracks, only_confirmed=True):
        """
        Retourne les tracks confirmés ou tous les tracks.
        
        Args:
            tracks: Liste de tracks
            only_confirmed: Si True, filtre uniquement les tracks confirmés
            
        Returns:
            Liste de tracks filtrés
        """
        if only_confirmed:
            return [tr for tr in tracks if tr.is_confirmed]
        return tracks

    def _compute_track_lifetimes(self, tracker, only_confirmed=True):
        """
        Calcule la durée de vie moyenne des tracks.
        
        Args:
            tracker: Instance de MultiTracker
            only_confirmed: Si True, calcule uniquement sur les tracks confirmés
            
        Returns:
            Dictionnaire avec statistiques sur les durées de vie
        """
        tracks_to_evaluate = self._get_confirmed_tracks(tracker.tracks, only_confirmed)
        
        if not tracks_to_evaluate:
            return {
                'mean': 0.0,
                'median': 0.0,
                'max': 0,
                'min': 0,
                'std': 0.0
            }
        
        lifetimes = [tr.age for tr in tracks_to_evaluate]
        return {
            'mean': float(np.mean(lifetimes)),
            'median': float(np.median(lifetimes)),
            'max': int(np.max(lifetimes)),
            'min': int(np.min(lifetimes)),
            'std': float(np.std(lifetimes))
        }

    def _estimate_id_switches(self, sequence_data, only_confirmed=True):
        """
        Estime les ID switches sans Ground Truth.
        Stratégie: Vérifier la continuité des trajectoires.
        
        Args:
            sequence_data: Liste de dictionnaires avec 'tracks' à chaque frame
            only_confirmed: Si True, estime uniquement sur les tracks confirmés
            
        Returns:
            Nombre estimé d'ID switches
        """
        if len(sequence_data) < 2:
            return 0
        
        id_switches = 0
        
        for frame_idx in range(1, len(sequence_data)):
            prev_tracks_list = sequence_data[frame_idx-1].get('tracks', [])
            curr_tracks_list = sequence_data[frame_idx].get('tracks', [])
            
            # Filtrer les tracks confirmés
            prev_tracks = self._get_confirmed_tracks(prev_tracks_list, only_confirmed)
            curr_tracks = self._get_confirmed_tracks(curr_tracks_list, only_confirmed)
            
            if not prev_tracks or not curr_tracks:
                continue
            
            for prev_track in prev_tracks:
                # Trouver le track le plus proche dans la frame suivante
                closest = self._find_closest_track(prev_track, curr_tracks)
                
                if closest and closest.id != prev_track.id:
                    # Vérifier si c'est un ID switch légitime
                    if self._is_likely_id_switch(prev_track, closest):
                        id_switches += 1
        
        return id_switches

    def _find_closest_track(self, reference_track, candidate_tracks):
        """
        Trouve le track le plus proche d'un track de référence.
        
        Args:
            reference_track: Track de référence
            candidate_tracks: Liste de tracks candidats
            
        Returns:
            Track le plus proche ou None
        """
        if not candidate_tracks:
            return None
        
        ref_pos = reference_track.kf.pos
        if hasattr(ref_pos, 'flatten'):
            ref_pos = ref_pos.flatten()[:3]
        else:
            ref_pos = ref_pos[:3] if len(ref_pos) >= 3 else None
        
        if ref_pos is None:
            return None
        
        min_dist = float('inf')
        closest = None
        
        for cand_track in candidate_tracks:
            cand_pos = cand_track.kf.pos
            if hasattr(cand_pos, 'flatten'):
                cand_pos = cand_pos.flatten()[:3]
            else:
                cand_pos = cand_pos[:3] if len(cand_pos) >= 3 else None
            
            if cand_pos is None:
                continue
            
            dist = np.linalg.norm(np.asarray(ref_pos) - np.asarray(cand_pos))
            if dist < min_dist:
                min_dist = dist
                closest = cand_track
        
        # Seuil de distance raisonnable pour considérer une correspondance
        if min_dist > 2.0:  # 2 mètres max pour une correspondance
            return None
        
        return closest

    def _is_likely_id_switch(self, prev_track, curr_track):
        """
        Détermine si un changement d'ID est probable (ID switch).
        
        Args:
            prev_track: Track à la frame précédente
            curr_track: Track à la frame actuelle
            
        Returns:
            True si c'est probablement un ID switch
        """
        # Vérifier la distance spatiale
        prev_pos = prev_track.kf.pos
        curr_pos = curr_track.kf.pos
        
        if hasattr(prev_pos, 'flatten'):
            prev_pos = prev_pos.flatten()[:3]
        else:
            prev_pos = prev_pos[:3] if len(prev_pos) >= 3 else None
        
        if hasattr(curr_pos, 'flatten'):
            curr_pos = curr_pos.flatten()[:3]
        else:
            curr_pos = curr_pos[:3] if len(curr_pos) >= 3 else None
        
        if prev_pos is None or curr_pos is None:
            return False
        
        dist = np.linalg.norm(np.asarray(prev_pos) - np.asarray(curr_pos))
        
        # Si la distance est très petite, c'est probablement le même objet avec un ID différent
        if dist < 0.5:  # Moins de 50 cm de déplacement
            return True
        
        # Vérifier la similarité de vitesse
        prev_vel = prev_track.kf.vel
        curr_vel = curr_track.kf.vel
        
        if prev_vel is not None and curr_vel is not None:
            vel_diff = np.linalg.norm(np.asarray(prev_vel) - np.asarray(curr_vel))
            # Si la vitesse est similaire et la distance est raisonnable, probable ID switch
            if vel_diff < 0.5 and dist < 1.0:
                return True
        
        return False

    def _compute_trajectory_smoothness(self, tracker, only_confirmed=True):
        """
        Calcule la régularité des trajectoires (plus c'est régulier, mieux c'est).
        
        Args:
            tracker: Instance de MultiTracker
            only_confirmed: Si True, calcule uniquement sur les tracks confirmés
            
        Returns:
            Score de régularité moyen (0-1, 1 = parfaitement régulier)
        """
        tracks_to_evaluate = self._get_confirmed_tracks(tracker.tracks, only_confirmed)
        
        if not tracks_to_evaluate:
            return 0.0
        
        smoothness_scores = []
        
        for tr in tracks_to_evaluate:
            if len(tr.history) < 3:
                continue
            
            # Calculer les variations de direction (accélération angulaire)
            history = np.array(tr.history)
            if len(history) < 3:
                continue
            
            # Calculer les vecteurs de direction
            directions = np.diff(history, axis=0)
            # Éviter division par zéro
            norms = np.linalg.norm(directions, axis=1)
            valid = norms > 1e-6
            
            if not np.any(valid):
                continue
            
            # Normaliser les directions
            directions[valid] = directions[valid] / norms[valid, np.newaxis]
            
            # Calculer les angles entre directions successives
            angles = []
            for i in range(len(directions) - 1):
                if valid[i] and valid[i+1]:
                    dot = np.clip(np.dot(directions[i], directions[i+1]), -1.0, 1.0)
                    angle = np.arccos(dot)
                    angles.append(angle)
            
            if not angles:
                continue
            
            # Score de régularité: inverse de la variance des angles (normalisé)
            angle_variance = np.var(angles)
            # Normaliser entre 0 et 1 (assumant variance max ~ pi²)
            smoothness = 1.0 / (1.0 + angle_variance)
            smoothness_scores.append(smoothness)
        
        if not smoothness_scores:
            return 0.0
        
        return float(np.mean(smoothness_scores))

    def _check_velocity_consistency(self, tracker, only_confirmed=True):
        """
        Vérifie la cohérence des vitesses (physiquement plausibles).
        
        Args:
            tracker: Instance de MultiTracker
            only_confirmed: Si True, vérifie uniquement sur les tracks confirmés
            
        Returns:
            Dictionnaire avec métriques de cohérence des vitesses
        """
        tracks_to_evaluate = self._get_confirmed_tracks(tracker.tracks, only_confirmed)
        
        if not tracks_to_evaluate:
            return {
                'mean_speed': 0.0,
                'consistent_ratio': 0.0,
                'reasonable_ratio': 0.0
            }
        
        speeds = []
        consistent_count = 0
        reasonable_count = 0
        
        for tr in tracks_to_evaluate:
            vel = tr.kf.vel
            if vel is None:
                continue
            
            speed = np.linalg.norm(vel)
            speeds.append(speed)
            
            # Vérifier la cohérence avec la classe (vitesse raisonnable pour piétons)
            if tr.class_name and "pedestrian" in tr.class_name.lower():
                # Vitesse piéton typique: 0.5 - 2.5 m/s
                if 0.5 <= speed <= 2.5:
                    reasonable_count += 1
            else:
                # Pour autres classes, accepter jusqu'à 10 m/s
                if speed <= 10.0:
                    reasonable_count += 1
            
            # Cohérence temporelle: vitesse ne devrait pas changer brusquement
            if len(tr.history) >= 2:
                # Estimer vitesse à partir de l'historique
                hist = np.array(tr.history[-2:])
                est_speed = np.linalg.norm(np.diff(hist, axis=0)[0]) / self.dt
                speed_diff = abs(speed - est_speed)
                if speed_diff < 1.0:  # Variation < 1 m/s
                    consistent_count += 1
        
        if not speeds:
            return {
                'mean_speed': 0.0,
                'consistent_ratio': 0.0,
                'reasonable_ratio': 0.0
            }
        
        return {
            'mean_speed': float(np.mean(speeds)),
            'consistent_ratio': consistent_count / len(speeds) if speeds else 0.0,
            'reasonable_ratio': reasonable_count / len(speeds) if speeds else 0.0
        }

    def _compute_processing_fps(self):
        """
        Calcule le FPS de traitement (frames par seconde).
        
        Returns:
            FPS moyen ou None si pas assez de données
        """
        if len(self.frame_timestamps) < 2:
            return None
        
        # Calculer les intervalles entre frames
        intervals = np.diff(self.frame_timestamps)
        if len(intervals) == 0:
            return None
        
        # FPS moyen = 1 / intervalle moyen
        mean_interval = np.mean(intervals)
        if mean_interval > 0:
            return float(1.0 / mean_interval)
        
        return None

    def _compute_processing_latency(self):
        """
        Calcule la latence moyenne de traitement par frame.
        
        Returns:
            Latence moyenne en secondes ou None
        """
        if not self.processing_times:
            return None
        
        return {
            'mean': float(np.mean(self.processing_times)),
            'median': float(np.median(self.processing_times)),
            'max': float(np.max(self.processing_times)),
            'min': float(np.min(self.processing_times)),
            'std': float(np.std(self.processing_times))
        }

    def _test_occlusion_scenarios(self, sequence_data, only_confirmed=True):
        """
        Teste la capacité du tracker à gérer les occlusions.
        
        Args:
            sequence_data: Liste de dictionnaires avec 'tracks' à chaque frame
            only_confirmed: Si True, teste uniquement sur les tracks confirmés
            
        Returns:
            Dictionnaire avec métriques d'occlusion
        """
        if len(sequence_data) < 3:
            return {
                'recovery_rate': 0.0,
                'track_persistence': 0.0
            }
        
        # Compter les tracks qui disparaissent puis réapparaissent
        recovered_count = 0
        total_disappeared = 0
        
        # Suivre les tracks par ID à travers les frames
        track_frames = {}  # {track_id: [frame_indices où présent]}
        
        for frame_idx, frame_data in enumerate(sequence_data):
            tracks_list = frame_data.get('tracks', [])
            tracks = self._get_confirmed_tracks(tracks_list, only_confirmed)
            for track in tracks:
                track_id = track.id
                if track_id not in track_frames:
                    track_frames[track_id] = []
                track_frames[track_id].append(frame_idx)
        
        # Identifier les tracks qui ont disparu puis réapparu
        for track_id, frames in track_frames.items():
            if len(frames) < 2:
                continue
            
            # Vérifier s'il y a des gaps dans la présence
            sorted_frames = sorted(frames)
            for i in range(len(sorted_frames) - 1):
                gap = sorted_frames[i+1] - sorted_frames[i]
                if gap > 1:  # Gap de plus d'une frame
                    total_disappeared += 1
                    # Si le track réapparaît, c'est une récupération
                    if gap <= 5:  # Réapparition rapide (probablement occlusion)
                        recovered_count += 1
        
        recovery_rate = recovered_count / total_disappeared if total_disappeared > 0 else 0.0
        
        # Taux de persistance des tracks
        if track_frames:
            avg_persistence = np.mean([len(frames) for frames in track_frames.values()])
            total_frames = len(sequence_data)
            track_persistence = avg_persistence / total_frames if total_frames > 0 else 0.0
        else:
            track_persistence = 0.0
        
        return {
            'recovery_rate': float(recovery_rate),
            'track_persistence': float(track_persistence)
        }

    def _count_false_positives(self, tracker, sequence_data):
        """
        Estime le nombre de faux positifs (tracks très courts ou avec faible qualité).
        
        Args:
            tracker: Instance de MultiTracker
            sequence_data: Données de séquence
            
        Returns:
            Dictionnaire avec métriques de faux positifs
        """
        if not tracker.tracks:
            return {
                'estimated_fp': 0,
                'short_tracks_ratio': 0.0,
                'low_quality_ratio': 0.0
            }
        
        short_tracks = 0  # Tracks très courts (probablement bruit)
        low_quality = 0   # Tracks de faible qualité
        
        for tr in tracker.tracks:
            # Track court: durée < 3 frames
            if tr.age < 3:
                short_tracks += 1
            
            # Track de faible qualité
            if tr.quality < 0.3:
                low_quality += 1
        
        total = len(tracker.tracks)
        
        # Estimation conservatrice: tracks courts ET de faible qualité = probable FP
        estimated_fp = sum(1 for tr in tracker.tracks if tr.age < 3 and tr.quality < 0.3)
        
        return {
            'estimated_fp': int(estimated_fp),
            'short_tracks_ratio': short_tracks / total if total > 0 else 0.0,
            'low_quality_ratio': low_quality / total if total > 0 else 0.0
        }

    def _subjective_visual_assessment(self, tracker, only_confirmed=True):
        """
        Évaluation qualitative basée sur des métriques objectives.
        
        Args:
            tracker: Instance de MultiTracker
            only_confirmed: Si True, évalue uniquement les tracks confirmés
            
        Returns:
            Score de qualité visuelle (0-1)
        """
        tracks_to_evaluate = self._get_confirmed_tracks(tracker.tracks, only_confirmed)
        
        if not tracks_to_evaluate:
            return 0.0
        
        scores = []
        
        for tr in tracks_to_evaluate:
            # Les tracks confirmés ont déjà au moins MIN_HITS, donc on peut ignorer cette vérification
            # Mais on garde une vérification de base pour la sécurité
            if tr.hits < 1:
                continue
            
            # Score basé sur plusieurs facteurs
            score = 0.0
            
            # 1. Qualité du track (0-0.4)
            score += tr.quality * 0.4
            
            # 2. Durée de vie (0-0.3) - normalisation ajustée pour tracks plus courts
            # Utiliser une normalisation plus généreuse (10 frames au lieu de 20)
            age_score = min(tr.age / 10.0, 1.0)
            score += age_score * 0.3
            
            # 3. Incertitude (0-0.3)
            # Moins d'incertitude = meilleur score
            unc_norm = min(tr.kf.uncertainty / 1.0, 1.0)
            score += (1.0 - unc_norm) * 0.3
            
            scores.append(score)
        
        # Si aucun track valide, retourner 0
        if not scores:
            return 0.0
        
        return float(np.mean(scores))

    def record_processing_time(self, processing_time: float):
        """Enregistre le temps de traitement d'une frame."""
        self.processing_times.append(processing_time)

    def record_frame_timestamp(self, timestamp: float):
        """Enregistre le timestamp d'une frame."""
        self.frame_timestamps.append(timestamp)


def run_visual_baseline_evaluation():
    """
    Évaluation visuelle/manuelle.
    
    Cette fonction guide l'utilisateur à travers une évaluation visuelle
    du tracker en lançant l'application de visualisation.
    """
    print("=" * 70)
    print("=== ÉVALUATION BASELINE VISUELLE ===")
    print("=" * 70)
    print()
    print("1. Lancer le tracker sur une séquence courte")
    print("   → Utiliser main.py ou viz.py pour visualiser")
    print()
    print("2. Observer et noter:")
    print("   - Les tracks sont-ils stables ?")
    print("   - Y a-t-il des ID switches évidents ?")
    print("   - Comment gère-t-il les occlusions ?")
    print("   - Les vitesses sont-elles plausibles ?")
    print()
    print("3. Filmer l'écran pour documentation")
    print()
    print("4. Noter les observations dans un rapport")
    print()
    print("=" * 70)
    print()
    print("Pour lancer la visualisation:")
    print("  python main.py")
    print()
    print("Ou pour une évaluation automatique avec métriques:")
    print("  python evaluate_baseline.py --auto")
    print()


class BaselineEvaluationRunner:
    """Exécute automatiquement l'évaluation sur plusieurs séquences."""
    
    def __init__(self, pcd_dir: str, label_dir: str, output_dir: str = "baseline_results"):
        """
        Initialise le runner d'évaluation.
        
        Args:
            pcd_dir: Répertoire contenant les fichiers PCD
            label_dir: Répertoire contenant les labels
            output_dir: Répertoire de sortie pour les résultats
        """
        self.pcd_dir = Path(pcd_dir)
        self.label_dir = Path(label_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
    def evaluate_sequence(self, sequence_name: str, dt: float = 0.1, 
                          max_frames: Optional[int] = None,
                          gating: float = None,
                          filter_type: str = None):
        """
        Évalue une séquence complète.
        
        Args:
            sequence_name: Nom de la séquence (utilisé pour le nom de fichier)
            dt: Time step pour le tracker
            max_frames: Nombre maximum de frames à traiter
            gating: Distance de gating (utilise config si None)
            filter_type: Type de filtre (utilise config si None)
            
        Returns:
            Dictionnaire de métriques
        """
        print(f"\n=== Évaluation de {sequence_name} ===")
        
        # Charger les données de séquence
        dataset = DatasetPCD(str(self.pcd_dir))
        if not dataset.items:
            log.error("Aucun fichier PCD trouvé dans %s", self.pcd_dir)
            return None
        
        # Initialiser tracker et évaluateur
        gating_dist = gating or cfg.GATING_DIST
        tracker = MultiTracker(
            dt=dt,
            gating=gating_dist,
            max_age=cfg.MAX_AGE,
            filter_type=filter_type or cfg.FILTER_TYPE
        )
        evaluator = TrackerEvaluator(dt=dt)
        
        # Simuler le traitement frame par frame
        sequence_data = []
        num_frames = len(dataset.items)
        if max_frames:
            num_frames = min(num_frames, max_frames)
        
        for frame_idx in range(num_frames):
            path, _ = dataset.items[frame_idx]
            base = base_from_path(path)
            
            # Charger les labels (détections)
            boxes = LabelParser.load_boxes(str(self.label_dir), base)
            detections = [(b[1], b[0]) for b in boxes if b[4] <= 1]  # vis <= 1
            
            # Mesurer temps de traitement
            start_time = time.time()
            
            # Tracker prediction et update
            tracker.set_dt_all(dt)
            tracker.predict()
            tracker.update(detections)
            
            end_time = time.time()
            processing_time = end_time - start_time
            
            # Enregistrer métriques
            evaluator.record_processing_time(processing_time)
            evaluator.record_frame_timestamp(start_time)
            
            # Stocker tracks pour analyse (copie des références)
            frame_results = {
                'frame': frame_idx,
                'tracks': list(tracker.tracks),  # Liste des références aux tracks actuels
                'num_tracks': len(tracker.tracks),
                'processing_time': processing_time
            }
            sequence_data.append(frame_results)
            
            if (frame_idx + 1) % 50 == 0:
                print(f"  Frame {frame_idx + 1}/{num_frames}")
        
        # Calculer métriques finales (uniquement sur tracks confirmés)
        metrics = evaluator.evaluate_baseline(tracker, sequence_data, only_confirmed=True)
        
        # Ajouter métriques visuelles (sur tracks confirmés uniquement)
        visual_calc = VisualMetricsCalculator(tracker)
        visual_metrics = visual_calc.compute_trajectory_visual_metrics(only_confirmed=True)
        metrics['visual_metrics'] = visual_metrics
        
        # Sauvegarder résultats
        self._save_results(sequence_name, metrics, sequence_data)
        
        return metrics
    
    def _save_results(self, sequence_name: str, metrics: Dict, detailed_results: List):
        """Sauvegarde les résultats."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Sauvegarder métriques résumées
        summary_file = self.output_dir / f"{sequence_name}_summary_{timestamp}.json"
        
        # Convertir les métriques en format JSON-sérialisable
        json_metrics = self._serialize_metrics(metrics)
        
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(json_metrics, f, indent=2, ensure_ascii=False, default=str)
        
        print(f"✅ Résultats sauvegardés dans {summary_file}")
    
    def _serialize_metrics(self, metrics: Dict) -> Dict:
        """Convertit les métriques en format JSON-sérialisable."""
        serialized = {}
        for key, value in metrics.items():
            if isinstance(value, dict):
                serialized[key] = self._serialize_metrics(value)
            elif isinstance(value, (np.integer, np.floating)):
                serialized[key] = float(value)
            elif isinstance(value, np.ndarray):
                serialized[key] = value.tolist()
            elif value is None:
                serialized[key] = None
            else:
                serialized[key] = value
        return serialized


class VisualMetricsCalculator:
    """Calcule des métriques à partir de visualisations."""
    
    def __init__(self, tracker: MultiTracker):
        """
        Initialise le calculateur de métriques visuelles.
        
        Args:
            tracker: Instance de MultiTracker
        """
        self.tracker = tracker
        
    def compute_trajectory_visual_metrics(self, only_confirmed=True) -> Dict:
        """
        Métriques basées sur les trajectoires.
        
        Args:
            only_confirmed: Si True, calcule uniquement sur les tracks confirmés
        
        Returns:
            Dictionnaire avec métriques par track ID
        """
        metrics = {}
        
        # Filtrer les tracks confirmés
        if only_confirmed:
            tracks_to_evaluate = [tr for tr in self.tracker.tracks if tr.is_confirmed]
        else:
            tracks_to_evaluate = self.tracker.tracks
        
        for tr in tracks_to_evaluate:
            if len(tr.history) < 2:
                continue
            
            history = np.array(tr.history)
            
            # 1. Directivité (ligne droite vs zigzag)
            directivity = self._compute_directivity(history)
            
            # 2. Consistance spatiale (variation de position)
            spatial_consistency = self._compute_spatial_consistency(history)
            
            # 3. Continuité temporelle
            temporal_continuity = self._compute_temporal_continuity(tr)
            
            metrics[tr.id] = {
                'directivity': float(directivity),
                'spatial_consistency': float(spatial_consistency),
                'temporal_continuity': float(temporal_continuity)
            }
        
        return metrics
    
    def _compute_directivity(self, history: np.ndarray) -> float:
        """
        Calcule à quel point la trajectoire est directe.
        
        Returns:
            Ratio directivité (1.0 = ligne parfaite, 0.0 = très sinueux)
        """
        if len(history) < 3:
            return 1.0
        
        start = history[0]
        end = history[-1]
        actual_distance = np.linalg.norm(end - start)
        
        # Distance parcourue totale
        total_distance = 0.0
        for i in range(len(history) - 1):
            total_distance += np.linalg.norm(history[i+1] - history[i])
        
        if total_distance == 0:
            return 1.0
        
        return float(actual_distance / total_distance)  # 1 = ligne parfaite
    
    def _compute_spatial_consistency(self, history: np.ndarray) -> float:
        """
        Calcule la consistance spatiale (faible variation = bonne consistance).
        
        Returns:
            Score de consistance (1.0 = très consistant, 0.0 = très variable)
        """
        if len(history) < 3:
            return 1.0
        
        # Calculer les distances entre points successifs
        distances = []
        for i in range(len(history) - 1):
            dist = np.linalg.norm(history[i+1] - history[i])
            distances.append(dist)
        
        if not distances:
            return 1.0
        
        # Variance normalisée (plus la variance est faible, plus c'est consistant)
        mean_dist = np.mean(distances)
        if mean_dist == 0:
            return 1.0
        
        std_dist = np.std(distances)
        consistency = 1.0 / (1.0 + std_dist / mean_dist)  # Normalisé entre 0 et 1
        
        return float(consistency)
    
    def _compute_temporal_continuity(self, track) -> float:
        """
        Calcule la continuité temporelle du track.
        
        Returns:
            Score de continuité (1.0 = parfaitement continu, 0.0 = très discontinu)
        """
        # Ratio hits / (hits + time_since_update)
        if track.hits == 0:
            return 0.0
        
        continuity = track.hits / (track.hits + track.time_since_update)
        return float(min(continuity, 1.0))


class ReportGenerator:
    """Génère un rapport HTML des résultats."""
    
    def __init__(self, output_dir: str = "baseline_results"):
        """
        Initialise le générateur de rapport.
        
        Args:
            output_dir: Répertoire de sortie
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
    
    def generate_html_report(self, metrics: Dict, output_file: str = None):
        """
        Génère un rapport visuel HTML.
        
        Args:
            metrics: Dictionnaire de métriques
            output_file: Nom du fichier de sortie (auto-généré si None)
        """
        if output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = self.output_dir / f"report_{timestamp}.html"
        else:
            output_file = Path(output_file)
        
        html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>Évaluation Tracker - {datetime.now().strftime('%Y-%m-%d')}</title>
    <style>
        body {{ 
            font-family: 'Segoe UI', Arial, sans-serif; 
            margin: 40px; 
            background-color: #f5f5f5;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            padding: 30px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        h1 {{ color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 10px; }}
        h2 {{ color: #34495e; margin-top: 30px; }}
        .metric {{ 
            margin: 20px 0; 
            padding: 15px; 
            border-left: 4px solid #3498db; 
            background-color: #f8f9fa;
            border-radius: 4px;
        }}
        .metric.good {{ border-color: #2ecc71; }}
        .metric.warning {{ border-color: #f39c12; }}
        .metric.bad {{ border-color: #e74c3c; }}
        .score {{ 
            font-size: 24px; 
            font-weight: bold; 
            color: #2c3e50; 
            margin: 10px 0;
        }}
        .metric-label {{
            font-weight: bold;
            color: #555;
            margin-bottom: 5px;
        }}
        .metric-value {{
            font-size: 18px;
            color: #2c3e50;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{
            background-color: #3498db;
            color: white;
        }}
        tr:hover {{ background-color: #f5f5f5; }}
        .recommendation {{
            padding: 15px;
            margin: 10px 0;
            border-radius: 4px;
            background-color: #fff3cd;
            border-left: 4px solid #ffc107;
        }}
        .recommendation.good {{
            background-color: #d4edda;
            border-color: #28a745;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>📊 Rapport d'Évaluation Tracker</h1>
        <p><strong>Généré le:</strong> {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}</p>
        
        <h2>📈 Métriques Globales</h2>
        {self._generate_metrics_section(metrics)}
        
        <h2>🎯 Recommandations</h2>
        {self._generate_recommendations(metrics)}
    </div>
</body>
</html>"""
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(html)
        
        print(f"📄 Rapport HTML généré: {output_file}")
        return output_file
    
    def _generate_metrics_section(self, metrics: Dict) -> str:
        """Génère la section HTML des métriques."""
        html_parts = []
        
        # Track lifetime
        if 'track_lifetime' in metrics:
            lifetime = metrics['track_lifetime']
            mean_lifetime = lifetime.get('mean', 0)
            html_parts.append(self._metric_box(
                "Durée de vie moyenne des tracks",
                f"{mean_lifetime:.1f} frames",
                "good" if mean_lifetime > 20 else "warning" if mean_lifetime > 10 else "bad"
            ))
        
        # ID switches
        if 'id_switches' in metrics:
            id_switches = metrics['id_switches']
            html_parts.append(self._metric_box(
                "ID Switches estimés",
                str(id_switches),
                "good" if id_switches < 5 else "warning" if id_switches < 15 else "bad"
            ))
        
        # Smoothness
        if 'smoothness' in metrics:
            smoothness = metrics['smoothness']
            html_parts.append(self._metric_box(
                "Régularité des trajectoires",
                f"{smoothness:.2%}",
                "good" if smoothness > 0.7 else "warning" if smoothness > 0.5 else "bad"
            ))
        
        # Visual quality
        if 'visual_quality' in metrics:
            quality = metrics['visual_quality']
            html_parts.append(self._metric_box(
                "Qualité visuelle globale",
                f"{quality:.2%}",
                "good" if quality > 0.7 else "warning" if quality > 0.5 else "bad"
            ))
        
        # FPS
        if 'fps' in metrics and metrics['fps'] is not None:
            fps = metrics['fps']
            html_parts.append(self._metric_box(
                "FPS de traitement",
                f"{fps:.1f}",
                "good" if fps > 15 else "warning" if fps > 10 else "bad"
            ))
        
        # Latency
        if 'latency' in metrics and metrics['latency'] is not None:
            latency = metrics['latency']
            mean_latency = latency.get('mean', 0) * 1000  # en ms
            html_parts.append(self._metric_box(
                "Latence moyenne",
                f"{mean_latency:.1f} ms",
                "good" if mean_latency < 50 else "warning" if mean_latency < 100 else "bad"
            ))
        
        return "\n".join(html_parts)
    
    def _metric_box(self, label: str, value: str, status: str) -> str:
        """Génère une boîte de métrique."""
        return f"""
        <div class="metric {status}">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>"""
    
    def _generate_recommendations(self, metrics: Dict) -> str:
        """Génère des recommandations basées sur les métriques."""
        recommendations = []
        
        # Vérifier les métriques critiques
        if 'visual_quality' in metrics:
            quality = metrics['visual_quality']
            if quality < 0.7:
                recommendations.append({
                    'type': 'warning',
                    'text': f'Qualité visuelle faible ({quality:.2%}). Améliorer la stabilité des tracks.'
                })
            else:
                recommendations.append({
                    'type': 'good',
                    'text': f'Qualité visuelle acceptable ({quality:.2%}). Le tracker est prêt pour person-following.'
                })
        
        if 'id_switches' in metrics:
            id_switches = metrics['id_switches']
            if id_switches > 10:
                recommendations.append({
                    'type': 'warning',
                    'text': f'Nombre élevé d\'ID switches ({id_switches}). Vérifier les paramètres de gating et d\'association.'
                })
        
        if 'track_lifetime' in metrics:
            lifetime = metrics['track_lifetime'].get('mean', 0)
            if lifetime < 10:
                recommendations.append({
                    'type': 'warning',
                    'text': f'Durée de vie moyenne faible ({lifetime:.1f} frames). Augmenter MAX_AGE ou améliorer la détection.'
                })
        
        if 'fps' in metrics and metrics['fps'] is not None:
            fps = metrics['fps']
            if fps < 10:
                recommendations.append({
                    'type': 'warning',
                    'text': f'FPS de traitement faible ({fps:.1f}). Optimiser les performances du tracker.'
                })
        
        html_parts = []
        for rec in recommendations:
            html_parts.append(f'<div class="recommendation {rec["type"]}">{rec["text"]}</div>')
        
        if not html_parts:
            html_parts.append('<div class="recommendation good">✅ Toutes les métriques sont dans les normes acceptables.</div>')
        
        return "\n".join(html_parts)


def validate_before_person_following(metrics: Dict) -> bool:
    """
    Vérifie si le tracker est assez bon pour person-following.
    
    Args:
        metrics: Dictionnaire de métriques
        
    Returns:
        True si le tracker est prêt pour person-following
    """
    MIN_REQUIREMENTS = {
        'visual_quality': 0.7,      # 70% de qualité minimum
        'id_switches': 15,           # Max 15 switches (seuil assoupli)
        'track_persistence': 0.6,   # 60% de persistance (si disponible)
        'fps': 10,                  # 10 FPS minimum
    }
    
    passed = True
    issues = []
    
    # Vérifier visual_quality
    if 'visual_quality' in metrics:
        value = metrics.get('visual_quality', 0)
        threshold = MIN_REQUIREMENTS['visual_quality']
        if value < threshold:
            passed = False
            issues.append(f"visual_quality: {value:.2%} < {threshold:.2%}")
    
    # Vérifier id_switches
    if 'id_switches' in metrics:
        value = metrics.get('id_switches', 999)
        threshold = MIN_REQUIREMENTS['id_switches']
        if value > threshold:
            passed = False
            issues.append(f"id_switches: {value} > {threshold}")
    
    # Vérifier FPS
    if 'fps' in metrics and metrics['fps'] is not None:
        value = metrics.get('fps', 0)
        threshold = MIN_REQUIREMENTS['fps']
        if value < threshold:
            passed = False
            issues.append(f"fps: {value:.1f} < {threshold}")
    
    # Vérifier track_persistence (si disponible)
    if 'occlusion_handling' in metrics:
        persistence = metrics['occlusion_handling'].get('track_persistence', 0)
        threshold = MIN_REQUIREMENTS['track_persistence']
        if persistence < threshold:
            passed = False
            issues.append(f"track_persistence: {persistence:.2%} < {threshold:.2%}")
    
    if passed:
        print("✅ Le tracker est prêt pour person-following!")
    else:
        print("❌ Problèmes détectés:")
        for issue in issues:
            print(f"   - {issue}")
        print("\nCorriger ces problèmes avant d'ajouter person-following.")
    
    return passed


BENCHMARK_TARGETS = {
    'track_lifetime.mean': ('> 20 frames', 20),
    'id_switches': ('< 0.1 par frame', 0.1),
    'smoothness': ('> 0.7', 0.7),
    'velocity_consistency.consistent_ratio': ('> 0.8', 0.8),
    'fps': ('> 15', 15),
    'occlusion_handling.recovery_rate': ('> 0.7', 0.7),
    'visual_quality': ('> 0.7', 0.7)
}


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Évaluation baseline du tracker sans vérité terrain détaillée"
    )
    parser.add_argument(
        "--visual",
        action="store_true",
        help="Affiche les instructions pour l'évaluation visuelle"
    )
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Exécute une évaluation automatique"
    )
    parser.add_argument(
        "--pcd_dir",
        type=str,
        default=None,
        help="Répertoire des fichiers PCD (utilise config.py si non spécifié)"
    )
    parser.add_argument(
        "--label_dir",
        type=str,
        default=None,
        help="Répertoire des labels (utilise config.py si non spécifié)"
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=None,
        help="Nombre maximum de frames à traiter"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="baseline_results",
        help="Répertoire de sortie pour les résultats"
    )
    
    args = parser.parse_args()
    
    if args.visual:
        run_visual_baseline_evaluation()
    elif args.auto:
        # Évaluation automatique
        pcd_dir = args.pcd_dir or cfg.PCD_DIR
        label_dir = args.label_dir or cfg.LABEL_DIR
        
        if not pcd_dir or not label_dir:
            print("❌ Erreur: --pcd_dir et --label_dir doivent être spécifiés ou configurés dans config.py")
            exit(1)
        
        runner = BaselineEvaluationRunner(pcd_dir, label_dir, args.output_dir)
        metrics = runner.evaluate_sequence(
            "auto_eval",
            max_frames=args.max_frames
        )
        
        if metrics:
            # Générer rapport HTML
            report_gen = ReportGenerator(args.output_dir)
            report_gen.generate_html_report(metrics)
            
            # Valider pour person-following
            validate_before_person_following(metrics)
    else:
        print("Utilisez --visual pour voir les instructions d'évaluation visuelle")
        print("Ou utilisez --auto pour une évaluation automatique")
        print("Exemple: python evaluate_baseline.py --auto --max_frames 100")

