# -*- coding: utf-8 -*-
"""
Script d'optimisation des hyperparamètres du tracker.
Teste différentes combinaisons de paramètres et affiche les résultats.
"""
import sys
from itertools import product
from config import PCD_DIR, LABEL_DIR, get_logger, ADAPTIVE_GATING
from dataset import DatasetPCD
from labels import LabelParser, base_from_path

log = get_logger("optimize_parameters")


def optimize_parameters(pcd_dir: str = None, label_dir: str = None,
                       distance_threshold: float = 0.5,
                       max_frames: int = None,
                       association_methods: list = None,
                       filter_types: list = None):
    """
    Teste différentes combinaisons de paramètres et affiche les résultats.
    
    Args:
        pcd_dir: Dossier des fichiers PCD
        label_dir: Dossier des labels
        distance_threshold: Seuil de distance pour l'évaluation
        max_frames: Nombre maximum de frames à évaluer (None = toutes)
        association_methods: Liste des méthodes d'association à tester (["hungarian", "nearest_neighbour", "nnjpda"] par défaut)
        filter_types: Liste des types de filtres à tester (["KF", "EKF", "UKF"] par défaut)
    """
    # Définir les valeurs à tester pour chaque paramètre
    max_age_values = [3, 5, 10, 15]
    clear_remove_age_values = [10, 15, 20, 25]
    gating_dist_values = [0.8, 1.0, 1.2]
    min_hits_values = [3, 4, 5]
    
    # Types de filtres à tester
    if filter_types is None:
        filter_types = ["KF", "EKF", "UKF"]
    
    # Méthodes d'association à tester
    if association_methods is None:
        association_methods = ["hungarian", "nearest_neighbour", "nnjpda"]
    
    print("="*80)
    print("OPTIMISATION DES HYPERPARAMÈTRES")
    print("="*80)
    print(f"\nParamètres à tester:")
    print(f"  FILTER_TYPE:        {filter_types}")
    print(f"  ASSOCIATION_METHOD:  {association_methods}")
    print(f"  MAX_AGE:            {max_age_values}")
    print(f"  CLEAR_REMOVE_AGE:   {clear_remove_age_values}")
    print(f"  GATING_DIST:        {gating_dist_values}")
    print(f"  MIN_HITS:           {min_hits_values}")
    print(f"\nDistance threshold:   {distance_threshold} m")
    print(f"Max frames:           {max_frames if max_frames else 'Toutes'}")
    
    total_combinations = len(filter_types) * len(association_methods) * len(max_age_values) * len(clear_remove_age_values) * len(gating_dist_values) * len(min_hits_values)
    print(f"\nTotal combinaisons:    {total_combinations}")
    print("="*80)
    
    results = []
    combination_num = 0
    
    # Tester toutes les combinaisons
    for filter_type, association_method, max_age, clear_remove_age, gating_dist, min_hits in product(
        filter_types, association_methods, max_age_values, clear_remove_age_values, gating_dist_values, min_hits_values
    ):
        # Vérifier que clear_remove_age > max_age
        if clear_remove_age <= max_age:
            continue
        
        combination_num += 1
        print(f"\n[{combination_num}/{total_combinations}] Test: FILTER={filter_type}, ASSOC={association_method}, "
              f"MAX_AGE={max_age}, CLEAR_REMOVE_AGE={clear_remove_age}, GATING_DIST={gating_dist}, MIN_HITS={min_hits}")
        
        # Modifier temporairement les paramètres dans config
        import config
        ORIG_MAX_AGE = config.MAX_AGE
        ORIG_CLEAR_REMOVE_AGE = config.CLEAR_REMOVE_AGE
        ORIG_GATING_DIST = config.GATING_DIST
        ORIG_MIN_HITS = config.MIN_HITS
        
        # Modifier les valeurs
        config.MAX_AGE = max_age
        config.CLEAR_REMOVE_AGE = clear_remove_age
        config.GATING_DIST = gating_dist
        config.MIN_HITS = min_hits
        
        # Réimporter les modules pour qu'ils utilisent les nouvelles valeurs
        import importlib
        import tracker
        importlib.reload(tracker)
        from tracker import MultiTracker
        from evaluate import evaluate_frame_detection
        
        try:
            # Évaluer avec ces paramètres (copie de la logique de evaluate_sequence_detection)
            pcd_dir_final = pcd_dir or PCD_DIR
            label_dir_final = label_dir or LABEL_DIR
            
            ds = DatasetPCD(pcd_dir_final)
            if not ds.items:
                raise ValueError("Aucun fichier .pcd trouvé")
            
            tracker_instance = MultiTracker(dt=0.1, gating=gating_dist, max_age=max_age, 
                                          adaptive_gating=ADAPTIVE_GATING, filter_type=filter_type)
            # Forcer la méthode d'association
            assoc_method_normalized = association_method.lower()
            if assoc_method_normalized in ["nn", "nearest_neighbour", "nearest-neighbour"]:
                assoc_method_normalized = "nearest_neighbour"
            tracker_instance.association_method = assoc_method_normalized
            
            total_tp = 0
            total_fp = 0
            total_fn = 0
            all_tp_distances = []
            num_frames_evaluated = 0
            
            for frame_idx, (path, _) in enumerate(ds.items):
                if max_frames and frame_idx >= max_frames:
                    break
                
                base = base_from_path(path)
                boxes = LabelParser.load_boxes(label_dir_final, base)
                
                # Compter les objets visibles ou partially visible (vis <= 1)
                visible_gt_count = sum(1 for b in boxes if b[4] <= 1)
                
                if visible_gt_count > 0:
                    # Détections depuis les labels (visibles + partially visible, vis<=1)
                    dets = [(b[1], b[0]) for b in boxes if b[4] <= 1]  # (centroid, class)
                    
                    # Mise à jour du tracker
                    tracker_instance.set_dt_all(0.1)
                    tracker_instance.predict()
                    tracker_instance.update(dets)
                    
                    # Évaluation de la frame
                    frame_result = evaluate_frame_detection(
                        boxes, tracker_instance.tracks, 
                        distance_threshold=distance_threshold,
                        association_method=assoc_method_normalized,
                        only_confirmed=True,
                        min_hits=min_hits
                    )
                    
                    total_tp += frame_result["tp"]
                    total_fp += frame_result["fp"]
                    total_fn += frame_result["fn"]
                    all_tp_distances.extend(frame_result["tp_distances"])
                    num_frames_evaluated += 1
                else:
                    # Frame avec labels mais aucun GT visible : mettre à jour tracker sans détections
                    tracker_instance.set_dt_all(0.1)
                    tracker_instance.predict()
                    tracker_instance.update([])
            
            # Calculer les métriques
            precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
            recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
            f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
            rmse = (sum(d**2 for d in all_tp_distances) / len(all_tp_distances))**0.5 if all_tp_distances else 0.0
            
            result = {
                'precision': precision,
                'recall': recall,
                'f1_score': f1_score,
                'rmse': rmse,
                'total_tp': total_tp,
                'total_fp': total_fp,
                'total_fn': total_fn
            }
            
            results.append({
                'filter_type': filter_type,
                'association_method': assoc_method_normalized,
                'max_age': max_age,
                'clear_remove_age': clear_remove_age,
                'gating_dist': gating_dist,
                'min_hits': min_hits,
                'precision': result['precision'],
                'recall': result['recall'],
                'f1_score': result['f1_score'],
                'rmse': result['rmse'],
                'tp': result['total_tp'],
                'fp': result['total_fp'],
                'fn': result['total_fn']
            })
            
            print(f"  → Precision: {result['precision']:.4f}, Recall: {result['recall']:.4f}, "
                  f"F1: {result['f1_score']:.4f}, RMSE: {result['rmse']:.4f}m")
            
        except Exception as e:
            log.error(f"Erreur avec FILTER={filter_type}, ASSOC={association_method}, MAX_AGE={max_age}, "
                     f"CLEAR_REMOVE_AGE={clear_remove_age}, GATING_DIST={gating_dist}, MIN_HITS={min_hits}: {e}")
            continue
        finally:
            # Restaurer les valeurs originales
            config.MAX_AGE = ORIG_MAX_AGE
            config.CLEAR_REMOVE_AGE = ORIG_CLEAR_REMOVE_AGE
            config.GATING_DIST = ORIG_GATING_DIST
            config.MIN_HITS = ORIG_MIN_HITS
            importlib.reload(tracker)
    
    # Afficher les résultats
    if not results:
        print("\n❌ Aucun résultat obtenu")
        return
    
    print("\n" + "="*80)
    print("RÉSULTATS - TRIÉS PAR F1-SCORE")
    print("="*80)
    
    # Trier par F1-score décroissant
    results_sorted = sorted(results, key=lambda x: x['f1_score'], reverse=True)
    
    print(f"\n{'Rang':<6} {'FILTER':<8} {'ASSOC':<12} {'MAX_AGE':<10} {'CLEAR_AGE':<12} {'GATING':<10} {'MIN_HITS':<10} "
          f"{'Precision':<12} {'Recall':<12} {'F1-score':<12} {'RMSE':<10} {'TP':<8} {'FP':<8} {'FN':<8}")
    print("-"*150)
    
    for rank, r in enumerate(results_sorted[:20], 1):  # Top 20
        print(f"{rank:<6} {r['filter_type']:<8} {r['association_method']:<12} {r['max_age']:<10} {r['clear_remove_age']:<12} "
              f"{r['gating_dist']:<10} {r['min_hits']:<10} {r['precision']:<12.4f} {r['recall']:<12.4f} "
              f"{r['f1_score']:<12.4f} {r['rmse']:<10.4f} {r['tp']:<8} {r['fp']:<8} {r['fn']:<8}")
    
    # Afficher les meilleures configurations par critère
    print("\n" + "="*80)
    print("MEILLEURES CONFIGURATIONS PAR CRITÈRE")
    print("="*80)
    
    best_f1 = max(results, key=lambda x: x['f1_score'])
    best_precision = max(results, key=lambda x: x['precision'])
    best_recall = max(results, key=lambda x: x['recall'])
    best_rmse = min(results, key=lambda x: x['rmse'])
    
    print(f"\n🏆 Meilleur F1-score (toutes combinaisons):")
    print(f"   FILTER={best_f1['filter_type']}, ASSOC={best_f1['association_method']}, "
          f"MAX_AGE={best_f1['max_age']}, CLEAR_REMOVE_AGE={best_f1['clear_remove_age']}, "
          f"GATING_DIST={best_f1['gating_dist']}, MIN_HITS={best_f1['min_hits']}")
    print(f"   F1={best_f1['f1_score']:.4f}, Precision={best_f1['precision']:.4f}, "
          f"Recall={best_f1['recall']:.4f}, RMSE={best_f1['rmse']:.4f}m")
    
    print(f"\n🎯 Meilleure Precision (toutes combinaisons):")
    print(f"   FILTER={best_precision['filter_type']}, ASSOC={best_precision['association_method']}, "
          f"MAX_AGE={best_precision['max_age']}, CLEAR_REMOVE_AGE={best_precision['clear_remove_age']}, "
          f"GATING_DIST={best_precision['gating_dist']}, MIN_HITS={best_precision['min_hits']}")
    print(f"   Precision={best_precision['precision']:.4f}, F1={best_precision['f1_score']:.4f}, "
          f"Recall={best_precision['recall']:.4f}")
    
    print(f"\n📈 Meilleur Recall (toutes combinaisons):")
    print(f"   FILTER={best_recall['filter_type']}, ASSOC={best_recall['association_method']}, "
          f"MAX_AGE={best_recall['max_age']}, CLEAR_REMOVE_AGE={best_recall['clear_remove_age']}, "
          f"GATING_DIST={best_recall['gating_dist']}, MIN_HITS={best_recall['min_hits']}")
    print(f"   Recall={best_recall['recall']:.4f}, F1={best_recall['f1_score']:.4f}, "
          f"Precision={best_recall['precision']:.4f}")
    
    print(f"\n📏 Meilleur RMSE (toutes combinaisons):")
    print(f"   FILTER={best_rmse['filter_type']}, ASSOC={best_rmse['association_method']}, "
          f"MAX_AGE={best_rmse['max_age']}, CLEAR_REMOVE_AGE={best_rmse['clear_remove_age']}, "
          f"GATING_DIST={best_rmse['gating_dist']}, MIN_HITS={best_rmse['min_hits']}")
    print(f"   RMSE={best_rmse['rmse']:.4f}m, F1={best_rmse['f1_score']:.4f}")
    
    # Afficher les meilleures configurations par type de filtre
    print("\n" + "="*80)
    print("MEILLEURES CONFIGURATIONS PAR TYPE DE FILTRE")
    print("="*80)
    
    for filter_type in filter_types:
        filter_results = [r for r in results if r['filter_type'] == filter_type]
        if not filter_results:
            continue
        
        best_f1_filter = max(filter_results, key=lambda x: x['f1_score'])
        print(f"\n🔹 {filter_type} - Meilleur F1-score:")
        print(f"   ASSOC={best_f1_filter['association_method']}, MAX_AGE={best_f1_filter['max_age']}, "
              f"CLEAR_REMOVE_AGE={best_f1_filter['clear_remove_age']}, GATING_DIST={best_f1_filter['gating_dist']}, "
              f"MIN_HITS={best_f1_filter['min_hits']}")
        print(f"   F1={best_f1_filter['f1_score']:.4f}, Precision={best_f1_filter['precision']:.4f}, "
              f"Recall={best_f1_filter['recall']:.4f}, RMSE={best_f1_filter['rmse']:.4f}m")
    
    # Afficher les meilleures configurations par méthode d'association
    print("\n" + "="*80)
    print("MEILLEURES CONFIGURATIONS PAR MÉTHODE D'ASSOCIATION")
    print("="*80)
    
    for assoc_method in association_methods:
        assoc_results = [r for r in results if r['association_method'] == assoc_method]
        if not assoc_results:
            continue
        
        best_f1_assoc = max(assoc_results, key=lambda x: x['f1_score'])
        print(f"\n🔹 {assoc_method.upper()} - Meilleur F1-score:")
        print(f"   FILTER={best_f1_assoc['filter_type']}, MAX_AGE={best_f1_assoc['max_age']}, "
              f"CLEAR_REMOVE_AGE={best_f1_assoc['clear_remove_age']}, GATING_DIST={best_f1_assoc['gating_dist']}, "
              f"MIN_HITS={best_f1_assoc['min_hits']}")
        print(f"   F1={best_f1_assoc['f1_score']:.4f}, Precision={best_f1_assoc['precision']:.4f}, "
              f"Recall={best_f1_assoc['recall']:.4f}, RMSE={best_f1_assoc['rmse']:.4f}m")
    
    # Afficher les meilleures configurations par combinaison filtre+association
    print("\n" + "="*80)
    print("MEILLEURES CONFIGURATIONS PAR COMBINAISON FILTRE+ASSOCIATION")
    print("="*80)
    
    for filter_type in filter_types:
        for assoc_method in association_methods:
            combo_results = [r for r in results if r['filter_type'] == filter_type and r['association_method'] == assoc_method]
            if not combo_results:
                continue
            
            best_f1_combo = max(combo_results, key=lambda x: x['f1_score'])
            print(f"\n🔹 {filter_type} + {assoc_method.upper()} - Meilleur F1-score:")
            print(f"   MAX_AGE={best_f1_combo['max_age']}, CLEAR_REMOVE_AGE={best_f1_combo['clear_remove_age']}, "
                  f"GATING_DIST={best_f1_combo['gating_dist']}, MIN_HITS={best_f1_combo['min_hits']}")
            print(f"   F1={best_f1_combo['f1_score']:.4f}, Precision={best_f1_combo['precision']:.4f}, "
                  f"Recall={best_f1_combo['recall']:.4f}, RMSE={best_f1_combo['rmse']:.4f}m")
    
    print("\n" + "="*80)
    print("CONFIGURATION RECOMMANDÉE (meilleur F1-score)")
    print("="*80)
    print(f"\nDans config.py, modifiez:")
    print(f"FILTER_TYPE = \"{best_f1['filter_type']}\"")
    print(f"ASSOCIATION_METHOD = \"{best_f1['association_method']}\"")
    print(f"MAX_AGE = {best_f1['max_age']}")
    print(f"CLEAR_REMOVE_AGE = {best_f1['clear_remove_age']}")
    print(f"GATING_DIST = {best_f1['gating_dist']}")
    print(f"MIN_HITS = {best_f1['min_hits']}")
    print("\n" + "="*80)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Optimise les hyperparamètres du tracker")
    parser.add_argument("--pcd_dir", type=str, default=None, help="Dossier des fichiers PCD")
    parser.add_argument("--label_dir", type=str, default=None, help="Dossier des labels")
    parser.add_argument("--distance_threshold", type=float, default=0.5,
                       help="Seuil de distance (m) pour l'évaluation")
    parser.add_argument("--association_methods", type=str, nargs="+", default=None,
                       choices=["hungarian", "nearest_neighbour", "nn", "nnjpda"],
                       help="Méthodes d'association à tester (par défaut: toutes)")
    parser.add_argument("--max_frames", type=int, default=None,
                       help="Nombre maximum de frames à évaluer (utile pour test rapide)")
    parser.add_argument("--filter_types", type=str, nargs="+", default=None,
                       choices=["KF", "EKF", "UKF"],
                       help="Types de filtres à tester (par défaut: tous)")
    
    args = parser.parse_args()
    
    # Normaliser les méthodes d'association
    if args.association_methods:
        normalized_assoc = []
        for m in args.association_methods:
            m_norm = m.lower()
            if m_norm in ["nn", "nearest_neighbour", "nearest-neighbour"]:
                m_norm = "nearest_neighbour"
            normalized_assoc.append(m_norm)
        args.association_methods = normalized_assoc
    
    try:
        optimize_parameters(
            pcd_dir=args.pcd_dir,
            label_dir=args.label_dir,
            distance_threshold=args.distance_threshold,
            max_frames=args.max_frames,
            association_methods=args.association_methods,
            filter_types=args.filter_types
        )
    except KeyboardInterrupt:
        print("\n\nInterrompu par l'utilisateur.")
        sys.exit(1)
    except Exception as e:
        log.exception("Erreur: %s", e)
        sys.exit(1)

