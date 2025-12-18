#!/usr/bin/env python3
"""
Test de cohérence des paramètres entre config, tracker et evaluate.
"""
import sys
sys.path.insert(0, '.')

from config import *
from tracker import MultiTracker
import numpy as np

def test_parameter_consistency():
    """Test que tous les paramètres sont cohérents."""
    print("="*60)
    print("TEST DE COHÉRENCE DES PARAMÈTRES")
    print("="*60)
    
    # Créer un tracker avec les paramètres de config
    tracker = MultiTracker(
        dt=0.1,
        gating=GATING_DIST,
        max_age=MAX_AGE,
        adaptive_gating=ADAPTIVE_GATING,
        filter_type=FILTER_TYPE
    )
    
    # Vérifier les valeurs
    print(f"\n1. PARAMÈTRES DE CONFIG:")
    print(f"   GATING_DIST: {GATING_DIST:.3f} m")
    print(f"   MAX_DISTANCE: {MAX_DISTANCE:.3f} m")
    print(f"   CLASS_MISMATCH_PENALTY: {CLASS_MISMATCH_PENALTY:.3f}")
    print(f"   ASSOCIATION_METHOD: {ASSOCIATION_METHOD}")
    print(f"   FILTER_TYPE: {FILTER_TYPE}")
    
    print(f"\n2. PARAMÈTRES DU TRACKER:")
    print(f"   tracker.base_gating: {tracker.base_gating:.3f} m")
    print(f"   tracker.max_distance: {tracker.max_distance:.3f} m")
    print(f"   tracker.association_method: {tracker.association_method}")
    
    print(f"\n3. VÉRIFICATIONS:")
    
    # Vérification 1: GATING_DIST doit être utilisé
    if abs(tracker.base_gating - GATING_DIST) > 0.001:
        print(f"   ❌ INCOHÉRENCE: tracker.base_gating ({tracker.base_gating}) != GATING_DIST ({GATING_DIST})")
    else:
        print(f"   ✅ GATING_DIST cohérent")
    
    # Vérification 2: CLASS_MISMATCH_PENALTY ne doit pas être trop élevé
    if CLASS_MISMATCH_PENALTY > 10.0:
        print(f"   ⚠️  ATTENTION: CLASS_MISMATCH_PENALTY ({CLASS_MISMATCH_PENALTY}) est TROP ÉLEVÉ!")
        print(f"      Recommandation: réduire à < 1.0 pour permettre le tracking multi-classe")
    elif CLASS_MISMATCH_PENALTY <= 0.1:
        print(f"   ✅ CLASS_MISMATCH_PENALTY raisonnable")
    else:
        print(f"   ⚠️  CLASS_MISMATCH_PENALTY ({CLASS_MISMATCH_PENALTY}) peut être trop élevé")
    
    # Vérification 3: Méthode d'association
    expected_method = ASSOCIATION_METHOD.lower()
    if expected_method == "gnn":
        expected_method = "hungarian"
    elif expected_method in ["nn", "nearest_neighbour"]:
        expected_method = "nearest_neighbour"
    
    if tracker.association_method != expected_method:
        print(f"   ❌ INCOHÉRENCE: tracker.association_method ({tracker.association_method}) != config ({expected_method})")
    else:
        print(f"   ✅ Méthode d'association cohérente")
    
    # Vérification 4: Test avec des données simulées
    print(f"\n4. TEST FONCTIONNEL (simulation):")
    
    # Simuler quelques détections
    detections = [
        ((0.0, 0.0, 0.0), "pedestrian"),
        ((1.0, 0.0, 0.0), "group"),
        ((2.0, 0.0, 0.0), "pedestrian")
    ]
    
    tracker.predict()
    tracker.update(detections)
    
    print(f"   Tracks créés: {len(tracker.tracks)}")
    for tr in tracker.tracks:
        print(f"   - Track {tr.id}: classe='{tr.class_name}', hits={tr.hits}, confirmé={tr.is_confirmed}")
    
    print(f"\n" + "="*60)
    print("RECOMMANDATIONS FINALES:")
    print("="*60)
    print("1. CLASS_MISMATCH_PENALTY doit être réduit (actuel: {CLASS_MISMATCH_PENALTY})")
    print("2. Utilisez FILTER_TYPE='KF' pour meilleures performances")
    print("3. Assurez-vous que evaluate.py utilise la même méthode d'association")
    print("="*60)

if __name__ == "__main__":
    test_parameter_consistency()