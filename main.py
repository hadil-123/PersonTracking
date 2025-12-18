# -*- coding: utf-8 -*-
import os, time, numpy as np
from config import (
    PCD_DIR, LABEL_DIR, FPS_FIXED,
    GATING_DIST, MAX_AGE, ADAPTIVE_GATING, FILTER_TYPE, ASSOCIATION_METHOD, get_logger
)
from dataset import DatasetPCD
from labels  import LabelParser, base_from_path
from tracker import MultiTracker
from viz     import Visualizer

log = get_logger("main")

def _next_labeled_index(items, cur_i):
    j = cur_i + 1
    while j < len(items):
        b = base_from_path(items[j][0])
        if os.path.isfile(os.path.join(LABEL_DIR, f"{b}.txt")):
            return j
        j += 1
    return None

def player():
    """Main player function - uses fixed FPS mode."""
    if not os.path.isdir(PCD_DIR) or not os.path.isdir(LABEL_DIR):
        raise SystemExit("Vérifie PCD_DIR et LABEL_DIR dans config.py")

    ds = DatasetPCD(PCD_DIR)
    if not ds.items:
        raise SystemExit("Aucun .pcd trouvé.")

    viz = Visualizer()

    state = {
        "i": 0,
        "playing": False,  # Start paused - user controls with arrow keys
        "last_wall": time.monotonic(),
        "skip_unlabeled": False,
        "class_filter": None,  # None=all, "pedestrian", "group"
        "last_processed_frame": -1,  # Track last processed frame for navigation detection
    }
    
    log.info("Starting player: FPS=%.1f, playing=%s (use SPACE to play/pause, arrows to navigate)", 
             FPS_FIXED, state["playing"])

    dt_default = 1.0 / max(FPS_FIXED, 1.0)
    tracker = MultiTracker(
        dt=dt_default, 
        gating=GATING_DIST, 
        max_age=MAX_AGE,
        adaptive_gating=ADAPTIVE_GATING,
        filter_type=FILTER_TYPE
    )
    
    pts0, _ = DatasetPCD.read_points_with_intensity(ds.items[0][0])
    viz.boot_camera_from_points(pts0)

    def draw(k: int):
        path, ts = ds.items[k]
        log.info("Frame %d/%d: %s (ts=%.3f)", k+1, len(ds.items), os.path.basename(path), ts)

        # Detect backward navigation and reset tracker if needed
        if k < state["last_processed_frame"]:
            log.info("Backward navigation detected: frame %d -> %d, resetting tracker", 
                    state["last_processed_frame"], k)
            tracker.reset()
            # Rebuild tracker from frame 0 to current frame
            for rebuild_k in range(0, k + 1):
                rebuild_path, rebuild_ts = ds.items[rebuild_k]
                rebuild_base = base_from_path(rebuild_path)
                rebuild_boxes = LabelParser.load_boxes(LABEL_DIR, rebuild_base)
                rebuild_dets = [(b[1], b[0]) for b in rebuild_boxes]
                tracker.set_dt_all(dt_default)
                tracker.predict()
                tracker.update(rebuild_dets)
            log.info("Tracker rebuilt from frame 0 to %d", k)

        # Don't lock camera - allow user interaction
        # viz.keep_camera()  # Commented out to allow zoom/pan

        pts, intensities = DatasetPCD.read_points_with_intensity(path)
        log.debug("Nuage: %d points, intensities=%s", 
                 pts.shape[0] if hasattr(pts, "shape") else -1,
                 "present" if intensities is not None else "none")
        
        # DEBUG: Detailed intensity diagnostics
        if intensities is not None:
            log.info("DEBUG INTENSITY: shape=%s, dtype=%s, min=%.3f, max=%.3f, mean=%.3f, unique=%d",
                     intensities.shape, intensities.dtype,
                     intensities.min(), intensities.max(), intensities.mean(),
                     len(np.unique(intensities)))
        else:
            log.warning("DEBUG INTENSITY: No intensity data!")
        viz.draw_cloud(pts, intensities)

        base = base_from_path(path)
        boxes = LabelParser.load_boxes(LABEL_DIR, base)
        
        # Filter boxes by class if filter is active
        boxes_to_draw = boxes
        if state["class_filter"]:
            filter_class = state["class_filter"].lower()
            boxes_to_draw = [
                b for b in boxes
                if b[0] and filter_class in b[0].lower()  # b[0] is the class name
            ]
        
        viz.draw_boxes(boxes_to_draw)

        # Pass detections with their class information: (position, class_name)
        dets = [(b[1], b[0]) for b in boxes]  # b[1] is centroid, b[0] is class
        
        # Only update tracker if moving forward (not rebuilding)
        if k >= state["last_processed_frame"]:
            tracker.set_dt_all(dt_default)
            tracker.predict()
            tracker.update(dets)
        
        # Update last processed frame
        state["last_processed_frame"] = k

        # Filter tracks by class if filter is active
        tracks_to_draw = tracker.tracks
        if state["class_filter"]:
            filter_class = state["class_filter"].lower()
            tracks_to_draw = [
                tr for tr in tracker.tracks
                if tr.class_name and filter_class in tr.class_name.lower()
            ]
        
        viz.draw_tracks(tracks_to_draw)
        # Don't restore camera - allow user interaction
        # viz.restore_camera()  # Commented out to allow zoom/pan

        # Get track statistics
        stats = tracker.get_track_statistics()
        
        # Check if current frame is labeled (base already defined above, reuse it)
        label_file_path = os.path.join(LABEL_DIR, f"{base}.txt")
        is_labeled = os.path.isfile(label_file_path)
        label_status = "YES" if is_labeled else "NO"
        if not is_labeled:
            log.debug("Label file not found: %s (base=%s)", label_file_path, base)
        
        # Build overlay text with better formatting
        filter_text = ""
        if state["class_filter"]:
            filtered_count = len(tracks_to_draw)
            filtered_confirmed = sum(1 for tr in tracks_to_draw if tr.is_confirmed)
            filter_text = f" | FILTER: {state['class_filter'].upper()} ({filtered_count}/{stats['total']})"
        
        play_status = "▶" if state["playing"] else "⏸"
        skip_status = "SKIP" if state["skip_unlabeled"] else ""
        
        # Display filter type and association method in overlay
        filter_display = f"Filter: {FILTER_TYPE}"
        # Format association method name nicely
        assoc_name = ASSOCIATION_METHOD.lower()
        if assoc_name in ["nn", "nearest_neighbour"]:
            assoc_display = "NN"
        elif assoc_name == "nnjpda":
            assoc_display = "NNJPDA"
        elif assoc_name == "hungarian":
            assoc_display = "Hungarian"
        else:
            assoc_display = ASSOCIATION_METHOD.upper()
        association_display = f"Association: {assoc_display}"
        
        # Simplified overlay with clearer explanations
        overlay_text = (
            f"Frame: {k+1}/{len(ds.items)} | {os.path.basename(path)} | Label: {label_status}\n"
            f"Detections: {len(boxes)} | Tracks: {stats['total']} (✓{stats['confirmed']} confirmed, {stats['tentative']} tentative)\n"
            f"{filter_display} | {association_display}\n"
            f"{play_status} | {skip_status}{filter_text}"
        )
        
        viz.set_overlay(overlay_text)
        viz.p.render()
        # Certaines versions exposent update()
        if hasattr(viz.p, "update"):
            try:
                viz.p.update()
            except Exception:
                pass

    # Première frame
    draw(state["i"])

    # --------- Contrôles clavier (avec try/except pour log) ----------
    def _reset_wall():
        state["last_wall"] = time.monotonic()

    def on_space():
        state["playing"] = not state["playing"]
        play_status = "▶ PLAYING" if state["playing"] else "⏸ PAUSED"
        status_msg = f"{play_status} (SPACE=toggle, ←→=navigate)"
        viz.set_overlay(status_msg)
        log.info("PLAY toggled -> %s", state["playing"])
        _reset_wall()  # Reset timer when toggling play
        # Redraw to update overlay
        draw(state["i"])

    def on_right():
        """Navigate to next frame manually."""
        try:
            # Pause automatic playback when manually navigating
            state["playing"] = False
            state["i"] = min(state["i"] + 1, len(ds.items) - 1)
            log.info("Right arrow -> frame %d/%d", state["i"] + 1, len(ds.items))
            draw(state["i"])
            _reset_wall()
        except Exception as e:
            log.exception("Erreur on_right: %r", e)

    def on_left():
        """Navigate to previous frame manually."""
        try:
            # Pause automatic playback when manually navigating
            state["playing"] = False
            state["i"] = max(state["i"] - 1, 0)
            log.info("Left arrow -> frame %d/%d", state["i"] + 1, len(ds.items))
            draw(state["i"])
            _reset_wall()
        except Exception as e:
            log.exception("Erreur on_left: %r", e)

    def on_f():
        state["skip_unlabeled"] = not state["skip_unlabeled"]
        status = "ON" if state["skip_unlabeled"] else "OFF"
        viz.set_overlay(f"Skip unlabeled: {status} (press 'F' to toggle)")
        log.info("Skip unlabeled -> %s", state["skip_unlabeled"])
        _reset_wall()
        # If skip is ON and current frame is not labeled, jump to next labeled
        if state["skip_unlabeled"]:
            base = base_from_path(ds.items[state["i"]][0])
            if not os.path.isfile(os.path.join(LABEL_DIR, f"{base}.txt")):
                j = _next_labeled_index(ds.items, state["i"])
                if j is not None:
                    state["i"] = j
                    viz.keep_camera()
                    draw(state["i"])
                    _reset_wall()


    def on_q():
        """Quit application."""
        log.info("Quit requested")
        viz.p.close()

    def on_p():
        """Filter to show only pedestrian tracks."""
        try:
            log.info("Key 'P' pressed - filtering to pedestrian only")
            state["class_filter"] = "pedestrian"
            viz.set_overlay("FILTER: Pedestrian only (press 'A' for all, 'G' for group)")
            log.info("Filter: Pedestrian only")
            # Redraw current frame with filter
            draw(state["i"])
            log.info("Frame redrawn with pedestrian filter")
        except Exception as e:
            log.exception("Error in on_p: %r", e)

    def on_g():
        """Filter to show only group tracks."""
        try:
            log.info("Key 'G' pressed - filtering to group only")
            state["class_filter"] = "group"
            viz.set_overlay("FILTER: Group only (press 'A' for all, 'P' for pedestrian)")
            log.info("Filter: Group only")
            # Redraw current frame with filter
            draw(state["i"])
            log.info("Frame redrawn with group filter")
        except Exception as e:
            log.exception("Error in on_g: %r", e)

    def on_a():
        """Show all tracks (remove filter)."""
        try:
            log.info("Key 'A' pressed - showing all tracks")
            state["class_filter"] = None
            viz.set_overlay("FILTER: All tracks (press 'P' for pedestrian, 'G' for group)")
            log.info("Filter: All tracks")
            # Redraw current frame without filter
            draw(state["i"])
            log.info("Frame redrawn without filter")
        except Exception as e:
            log.exception("Error in on_a: %r", e)

    # Register keyboard events - use both lowercase and uppercase for reliability
    viz.p.add_key_event("space", on_space)
    viz.p.add_key_event("Right", on_right)
    viz.p.add_key_event("Left", on_left)
    viz.p.add_key_event("f", on_f)
    viz.p.add_key_event("F", on_f)  # Also register uppercase
    viz.p.add_key_event("q", on_q)
    viz.p.add_key_event("Q", on_q)  # Also register uppercase
    viz.p.add_key_event("p", on_p)
    viz.p.add_key_event("P", on_p)  # Also register uppercase
    viz.p.add_key_event("g", on_g)
    viz.p.add_key_event("G", on_g)  # Also register uppercase
    viz.p.add_key_event("a", on_a)
    viz.p.add_key_event("A", on_a)  # Also register uppercase
    log.info("Keyboard events registered: P (pedestrian), G (group), A (all), Space (play/pause)")

    # Aller direct à la prochaine frame annotée
    def on_n():
        try:
            j = _next_labeled_index(ds.items, state["i"])
            if j is None:
                viz.set_overlay("No labeled frames ahead")
                log.info("No labeled frames ahead from i=%d", state["i"])
                return
            viz.keep_camera()
            state["i"] = j
            log.debug("Jump to next labeled -> i=%d", state["i"])
            draw(state["i"]); _reset_wall()
        except Exception as e:
            log.exception("Erreur on_n: %r", e)
    viz.p.add_key_event("n", on_n)

    # --------------- Avance automatique (timer robuste) ---------------
    def advance():
        if not state["playing"]:
            return
        
        i = state["i"]
        nxt = i + 1
        if nxt >= len(ds.items):
            state["playing"] = False
            viz.set_overlay("End of sequence - PLAY stopped")
            log.info("End of sequence reached")
            return

        # Handle skip unlabeled
        if state["skip_unlabeled"]:
            j = _next_labeled_index(ds.items, i)
            if j is None:
                state["skip_unlabeled"] = False
                state["playing"] = False
                viz.set_overlay("No labeled frames ahead → Skip OFF, PLAY=False")
                log.info("Skip deactivé (plus d'annotées), PLAY=False")
                return
            nxt = j

        # Fixed FPS mode
        dt = dt_default

        # Check if enough time has passed
        elapsed = time.monotonic() - state["last_wall"]
        if elapsed < dt:
            # Not time yet
            return

        # Advance to next frame
        log.debug("advance: frame %d -> %d (dt=%.3f, elapsed=%.3f)", i, nxt, dt, elapsed)
        state["i"] = nxt
        state["last_wall"] = time.monotonic()
        try:
            draw(nxt)
            # Force render to update display immediately
            try:
                viz.p.render()
            except:
                pass
        except Exception as e:
            log.exception("Error in advance/draw: %r", e)

    # Setup timer using PyVista's callback system
    # Try multiple methods for maximum compatibility
    
    # Méthode 1 : add_callback (méthode la plus fiable)
    if hasattr(viz.p, "add_callback"):
        def callback_wrapper():
            try:
                advance()
            except Exception as e:
                log.exception("Error in callback: %r", e)
        viz.p.add_callback(callback_wrapper, interval=max(10, int(dt_default * 1000)))
        log.info("Using add_callback for animation")
        viz.p.show()
        return

    # Méthode 2 : Utiliser RenderEvent pour animation (méthode la plus fiable)
    iren = viz.p.iren
    if iren is None:
        log.error("No interactor available, animation will not work")
        viz.p.show()
        return
    
    # Use RenderEvent to periodically check and advance
    # This works by calling advance() on each render, but throttled to avoid too frequent calls
    _last_advance_check = {"t": time.monotonic()}
    
    def render_handler(obj=None, evt=None):
        """Check if we should advance on each render."""
        if not state["playing"]:
            return
        now = time.monotonic()
        # Throttle: only check every 16ms (~60Hz) to avoid too frequent calls
        if now - _last_advance_check["t"] < 0.016:
            return
        _last_advance_check["t"] = now
        try:
            old_i = state["i"]
            advance()
            # If frame changed, force a render
            if state["i"] != old_i:
                try:
                    viz.p.render()
                except:
                    pass
        except Exception as e:
            log.exception("Error in render handler: %r", e)
    
    # Try different methods to add observer
    observer_added = False
    
    # Method 1: Try add_observer (Python-style)
    if hasattr(iren, "add_observer"):
        try:
            iren.add_observer("RenderEvent", render_handler)
            observer_added = True
            log.info("Using add_observer for RenderEvent-based animation")
        except Exception as e:
            log.debug("add_observer failed: %r", e)
    
    # Method 2: Try AddObserver (VTK-style, but may not exist)
    if not observer_added and hasattr(iren, "AddObserver"):
        try:
            iren.AddObserver("RenderEvent", render_handler)
            observer_added = True
            log.info("Using AddObserver for RenderEvent-based animation")
        except Exception as e:
            log.debug("AddObserver failed: %r", e)
    
    # Method 3: Access VTK object directly
    if not observer_added:
        try:
            vtk_iren = iren
            # Try to get the underlying VTK object
            if hasattr(iren, "_vtk_obj"):
                vtk_iren = iren._vtk_obj
            elif hasattr(iren, "GetVTKObject"):
                vtk_iren = iren.GetVTKObject()
            
            if hasattr(vtk_iren, "AddObserver"):
                vtk_iren.AddObserver("RenderEvent", render_handler)
                observer_added = True
                log.info("Using VTK object AddObserver for RenderEvent-based animation")
        except Exception as e:
            log.debug("VTK object access failed: %r", e)
    
    if not observer_added:
        log.error("Could not register RenderEvent observer, animation will not work")
    else:
        log.info("RenderEvent-based animation registered successfully")

    viz.p.show()

if __name__ == "__main__":
    player()
