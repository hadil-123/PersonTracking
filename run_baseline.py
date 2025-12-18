#!/usr/bin/env python3
"""
Script d'exécution de l'évaluation baseline.
"""
import sys
import time
from pathlib import Path

# Ajouter le répertoire courant au path
sys.path.insert(0, '.')

import numpy as np
from evaluate_baseline import (
    TrackerEvaluator, 
    BaselineEvaluationRunner,
    ReportGenerator,
    validate_before_person_following
)
from tracker import MultiTracker
import config as cfg
from config import get_logger

log = get_logger("baseline_runner")


def main():
    """Exécute l'évaluation baseline."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Script d'exécution de l'évaluation baseline"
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
    parser.add_argument(
        "--dt",
        type=float,
        default=0.1,
        help="Time step pour le tracker"
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Mode rapide: évaluation simplifiée"
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Valider si le tracker est prêt pour person-following"
    )
    
    args = parser.parse_args()
    
    log.info("Démarrage de l'évaluation baseline...")
    
    # Utiliser les chemins de config si non spécifiés
    pcd_dir = args.pcd_dir or cfg.PCD_DIR
    label_dir = args.label_dir or cfg.LABEL_DIR
    
    if not pcd_dir or not label_dir:
        log.error("PCD_DIR et LABEL_DIR doivent être spécifiés ou configurés dans config.py")
        print("❌ Erreur: PCD_DIR et LABEL_DIR doivent être spécifiés ou configurés dans config.py")
        print("   Utilisez --pcd_dir et --label_dir ou configurez config.py")
        return 1
    
    # Mode rapide: évaluation simplifiée
    if args.quick:
        log.info("Mode rapide activé")
        evaluator = TrackerEvaluator(dt=args.dt)
        
        # Simuler quelques frames pour test
        print("Mode rapide: simulation de traitement...")
        for frame_idx in range(min(100, args.max_frames or 100)):
            # Simuler temps de traitement
            processing_time = 0.05 + np.random.random() * 0.02  # 50-70ms
            
            evaluator.record_processing_time(processing_time)
            evaluator.record_frame_timestamp(time.time())
            
            time.sleep(0.01)  # Simuler acquisition frame
        
        # Créer un tracker fictif pour les métriques
        tracker = MultiTracker(dt=args.dt, gating=cfg.GATING_DIST)
        
        # Calculer métriques (avec données fictives)
        metrics = evaluator.evaluate_baseline(tracker, [])
        
        # Afficher résultats
        print("\n" + "="*60)
        print("RÉSULTATS ÉVALUATION BASELINE (MODE RAPIDE)")
        print("="*60)
        
        for category, values in metrics.items():
            if isinstance(values, dict):
                print(f"\n{category.upper()}:")
                for k, v in values.items():
                    print(f"  {k}: {v}")
            else:
                print(f"{category}: {values}")
        
        print("\n" + "="*60)
        print("Fin de l'évaluation (mode rapide - données simulées).")
        print("Utilisez sans --quick pour une évaluation réelle.")
        return 0
    
    # Mode complet: évaluation sur vraies données
    try:
        runner = BaselineEvaluationRunner(pcd_dir, label_dir, args.output_dir)
        
        # Nom de séquence basé sur le répertoire PCD
        sequence_name = Path(pcd_dir).stem if Path(pcd_dir).stem else "sequence"
        
        metrics = runner.evaluate_sequence(
            sequence_name,
            dt=args.dt,
            max_frames=args.max_frames
        )
        
        if metrics:
            # Générer rapport HTML
            report_gen = ReportGenerator(args.output_dir)
            report_file = report_gen.generate_html_report(metrics)
            
            # Afficher résultats
            print("\n" + "="*60)
            print("RÉSULTATS ÉVALUATION BASELINE")
            print("="*60)
            
            # Afficher métriques principales
            if 'visual_quality' in metrics:
                print(f"\n📊 Qualité visuelle: {metrics['visual_quality']:.2%}")
            if 'id_switches' in metrics:
                print(f"🔄 ID Switches estimés: {metrics['id_switches']}")
            if 'smoothness' in metrics:
                print(f"📈 Régularité trajectoires: {metrics['smoothness']:.2%}")
            if 'fps' in metrics and metrics['fps'] is not None:
                print(f"⏱️  FPS: {metrics['fps']:.1f}")
            if 'track_lifetime' in metrics:
                lifetime = metrics['track_lifetime']
                print(f"⏳ Durée de vie moyenne: {lifetime.get('mean', 0):.1f} frames")
            
            print("\n" + "="*60)
            
            # Validation pour person-following
            if args.validate:
                print("\n🔍 Validation pour person-following:")
                validate_before_person_following(metrics)
            
            print(f"\n📄 Rapport HTML: {report_file}")
            print("\n✅ Évaluation terminée avec succès!")
            return 0
        else:
            log.error("Échec de l'évaluation")
            return 1
            
    except Exception as e:
        log.exception("Erreur lors de l'évaluation: %s", e)
        print(f"\n❌ Erreur: {e}")
        return 1


if __name__ == "__main__":
    exit(main())

