# -*- coding: utf-8 -*-
from typing import List, Dict, Optional, Tuple
import numpy as np
import pyvista as pv
import colorsys

from tracker import Track
from config import WINDOW_SIZE, POINT_SIZE, get_logger

log = get_logger("viz")


TRACE_HIDE_AGE = 80  # même seuil que le tracker (CLEAR_REMOVE_AGE)

def _track_pos(tr: Track) -> Tuple[float, float, float]:
    """Get track position as a tuple of (x, y, z) coordinates."""
    if hasattr(tr.kf, "pos"):
        p = np.asarray(tr.kf.pos, dtype=float).flatten()
    else:
        p = np.asarray(getattr(tr.kf, "E")[0:3, 0], dtype=float).flatten()
    # Ensure we have exactly 3 values and return as tuple
    if len(p) >= 3:
        return (float(p[0]), float(p[1]), float(p[2]))
    else:
        log.warning("Track %d: invalid position shape %s", tr.id, p.shape)
        return (0.0, 0.0, 0.0)

def _color_for_id(tid: int) -> tuple:
    h = (tid * 0.61803398875) % 1.0
    s = 0.70; v = 1.00
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return (float(r), float(g), float(b))

class Visualizer:
    def __init__(self) -> None:
        pv.set_plot_theme("document")
        self.p = pv.Plotter(window_size=WINDOW_SIZE)
        self.p.set_background("black")

        self._cloud_poly: Optional[pv.PolyData] = None
        self._cloud_actor: Optional[object] = None

        self._box_actors: List[object] = []
        self._trace_actors: Dict[int, object] = {}
        self._sphere_actors: Dict[int, object] = {}
        self._id_label_actors: Dict[int, object] = {}
        self._overlay_actor: Optional[object] = None

        self._saved_camera: Optional[dict] = None

    def _snapshot_camera(self) -> dict:
        cam = self.p.camera
        return {
            "position": tuple(cam.position),
            "focal_point": tuple(cam.focal_point),
            "up": tuple(cam.up),
            "clipping_range": tuple(cam.clipping_range),
            "view_angle": float(cam.view_angle),
            "parallel_projection": bool(cam.parallel_projection),
            "parallel_scale": float(cam.parallel_scale),
        }

    def _apply_camera(self, st: Optional[dict]) -> None:
        if not st:
            return
        cam = self.p.camera
        try:
            cam.position = st["position"]
            cam.focal_point = st["focal_point"]
            cam.up = st["up"]
            cam.clipping_range = st["clipping_range"]
            cam.view_angle = st["view_angle"]
            cam.parallel_projection = st["parallel_projection"]
            cam.parallel_scale = st["parallel_scale"]
        except Exception as e:
            log.debug("apply_camera: %s", repr(e))

    def keep_camera(self) -> None:
        self._saved_camera = self._snapshot_camera()

    def restore_camera(self) -> None:
        self._apply_camera(self._saved_camera)

    def _safe_remove(self, actor: Optional[object]) -> None:
        if actor is None:
            return
        try:
            self.p.remove_actor(actor)
        except Exception:
            pass

    def set_overlay(self, text: str) -> None:
        """Set overlay text with improved styling."""
        self._safe_remove(self._overlay_actor)
        # Use a semi-transparent background for better readability
        self._overlay_actor = self.p.add_text(
            text, 
            font_size=11, 
            color="white", 
            position="upper_left",
            font="courier",  # Monospace font for better alignment
            shadow=True  # Add shadow for better visibility
        )

    def boot_camera_from_points(self, pts0: np.ndarray) -> None:
        pts0 = np.asarray(pts0, dtype=float)
        self._cloud_poly = pv.PolyData(pts0)
        self._cloud_actor = self.p.add_points(
            self._cloud_poly,
            color="white",
            point_size=POINT_SIZE,
            render_points_as_spheres=False,
            reset_camera=False,
        )
        self.p.view_isometric()
        self.p.camera.zoom(1.0)
        self.p.render()
        self.keep_camera()

    def draw_cloud(self, pts: np.ndarray, intensities: Optional[np.ndarray] = None) -> None:
        """Draw point cloud with optional intensity coloring."""
        pts_arr = np.asarray(pts, dtype=float)
        
        # DEBUG: Log intensity information
        if intensities is not None:
            log.debug("Intensity data received: shape=%s, dtype=%s, range=[%.3f, %.3f], mean=%.3f",
                     intensities.shape, intensities.dtype, 
                     intensities.min() if len(intensities) > 0 else 0,
                     intensities.max() if len(intensities) > 0 else 0,
                     intensities.mean() if len(intensities) > 0 else 0)
        
        # Check if intensities are valid
        valid_intensities = False
        if intensities is not None:
            # Make sure intensities is a 1D array with same length as points
            intensities_arr = np.asarray(intensities, dtype=np.float32).flatten()
            if len(intensities_arr) == len(pts_arr):
                # Check if intensities are not all zeros or all same value
                if not np.all(intensities_arr == 0) and not np.all(intensities_arr == intensities_arr[0]):
                    valid_intensities = True
                    log.info("Valid intensities: %d points, range=[%.3f, %.3f]", 
                            len(intensities_arr), intensities_arr.min(), intensities_arr.max())
                else:
                    log.warning("Invalid intensities: all zeros or constant value (value=%.3f)", 
                               intensities_arr[0] if len(intensities_arr) > 0 else 0)
            else:
                log.warning("Intensity length mismatch: %d intensities vs %d points", 
                           len(intensities_arr), len(pts_arr))
        
        # Initialize on first call
        if self._cloud_poly is None or self._cloud_actor is None:
            self.boot_camera_from_points(pts_arr)
            # If we have intensities on first call, we need to recreate with intensity
            if valid_intensities:
                self._safe_remove(self._cloud_actor)
                self._cloud_poly = pv.PolyData(pts_arr)
                
                # Apply robust normalization with outlier clipping
                intensities_norm = self._normalize_intensities(intensities_arr)
                self._cloud_poly["intensity"] = intensities_norm.astype(np.float32)
                
                self._cloud_actor = self.p.add_points(
                    self._cloud_poly,
                    scalars="intensity",
                    cmap="hot",  # More visible colormap: black -> red -> yellow -> white
                    point_size=POINT_SIZE,
                    render_points_as_spheres=False,
                    reset_camera=False,
                    clim=[0.0, 1.0],  # Explicit color limits
                    show_scalar_bar=False,  # Disable color bar
                )
                log.info("Initialized cloud WITH intensity coloring: %d points", len(pts_arr))
            return
        
        # Always recreate the cloud to ensure intensity is properly applied
        self._safe_remove(self._cloud_actor)
        self._cloud_poly = pv.PolyData(pts_arr)
        
        if valid_intensities:
            # Apply robust normalization with outlier clipping
            intensities_norm = self._normalize_intensities(intensities_arr)
            self._cloud_poly["intensity"] = intensities_norm.astype(np.float32)
            
            log.info("Drawing cloud WITH intensity: %d points, original range=[%.3f, %.3f], normalized range=[%.3f, %.3f]", 
                     len(pts_arr), 
                     intensities_arr.min(), intensities_arr.max(),
                     intensities_norm.min(), intensities_norm.max())
            
            # Use intensity for coloring
            self._cloud_actor = self.p.add_points(
                self._cloud_poly,
                scalars="intensity",
                cmap="hot",  # More visible: black -> red -> yellow -> white
                point_size=POINT_SIZE,
                render_points_as_spheres=False,
                reset_camera=False,
                clim=[0.0, 1.0],  # Explicit color limits
                show_scalar_bar=False,  # Disable color bar
            )
        else:
            # No intensity - use white
            log.debug("Drawing cloud without intensity: %d points", len(pts_arr))
            self._cloud_actor = self.p.add_points(
                self._cloud_poly,
                color="white",
                point_size=POINT_SIZE,
                render_points_as_spheres=False,
                reset_camera=False,
            )
        
        # Don't restore camera - allow user to zoom/pan freely
        # self._apply_camera(cam)  # Commented out
    
    def _normalize_intensities(self, intensities: np.ndarray) -> np.ndarray:
        """
        Normalize intensities robustly with outlier clipping.
        
        Args:
            intensities: Raw intensity values (1D array)
            
        Returns:
            Normalized intensities in range [0, 1]
        """
        if len(intensities) == 0:
            return intensities
        
        # Remove outliers using percentiles (more robust than min/max)
        low_percentile = np.percentile(intensities, 5)
        high_percentile = np.percentile(intensities, 95)
        
        # Clip extremes
        clipped = np.clip(intensities, low_percentile, high_percentile)
        
        # Normalize to [0, 1]
        if np.allclose(clipped, clipped[0]):
            # All values are the same
            normalized = np.full_like(clipped, 0.5, dtype=np.float32)
        else:
            normalized = (clipped - clipped.min()) / (clipped.max() - clipped.min())
        
        return normalized

    def draw_boxes(self, boxes: List[tuple]) -> None:
        """Draw bounding boxes with improved styling."""
        # Don't lock camera - allow user interaction
        # cam = self._snapshot_camera()  # Commented out
        for a in self._box_actors:
            self._safe_remove(a)
        self._box_actors.clear()
        for (_cls, _centroid, mn, mx, _vis, color) in boxes:
            mnx, mny, mnz = mn; mxx, mxy, mxz = mx
            cube = pv.Cube(bounds=[mnx, mxx, mny, mxy, mnz, mxz])
            # Use slightly thicker lines and better opacity
            a = self.p.add_mesh(
                cube, 
                style="wireframe", 
                color=color,
                line_width=2.5, 
                opacity=0.9, 
                reset_camera=False
            )
            self._box_actors.append(a)
        # Don't restore camera - allow user to zoom/pan freely
        # self._apply_camera(cam)  # Commented out

    def draw_tracks(self, tracks: List[Track]) -> None:
        """Draw tracks with optimized performance."""
        # Don't lock camera - allow user interaction
        # cam = self._snapshot_camera()  # Commented out

        # Remove actors for tracks that no longer exist
        alive = {t.id for t in tracks}
        for dct in (self._trace_actors, self._sphere_actors, self._id_label_actors):
            for tid in list(dct.keys()):
                if tid not in alive:
                    self._safe_remove(dct[tid])
                    dct.pop(tid, None)

        # Draw existing tracks
        for tr in tracks:
            pos = _track_pos(tr)
            color = _color_for_id(tr.id)
            
            # Show quality/confirmation status and class in label
            status = "✓" if tr.is_confirmed else "?"
            class_short = ""
            if tr.class_name:
                # Shorten class name for display
                if "pedestrian" in tr.class_name.lower():
                    class_short = "PED"
                elif "group" in tr.class_name.lower():
                    class_short = "GRP"
                else:
                    class_short = tr.class_name[:3].upper()
            label_text = f"ID {tr.id} {status}" + (f" [{class_short}]" if class_short else "")

            # TRACE: Show only if age < threshold and track is confirmed or has enough history
            if tr.age < TRACE_HIDE_AGE and len(tr.history) >= 2:
                # Limit history for performance (last 80 points)
                # Convert history to numpy array, ensuring each element is 1D
                hist_list = []
                for h in tr.history[-80:]:
                    h_arr = np.asarray(h, dtype=np.float32)
                    if h_arr.ndim > 1:
                        h_arr = h_arr.flatten()
                    if len(h_arr) >= 3:
                        hist_list.append(h_arr[:3])
                if len(hist_list) >= 2:
                    hist = np.asarray(hist_list, dtype=np.float32)
                    if hist.shape[0] >= 2 and hist.shape[1] == 3:
                        n = hist.shape[0]
                        # Build line cells more efficiently
                        cells = np.empty((n - 1, 3), dtype=np.int32)
                        cells[:, 0] = 2
                        cells[:, 1] = np.arange(0, n - 1, dtype=np.int32)
                        cells[:, 2] = np.arange(1, n, dtype=np.int32)
                        
                        pd = pv.PolyData(hist)
                        pd.lines = cells.reshape(-1)
                        
                        # Update or create trace actor
                        if tr.id in self._trace_actors:
                            # Remove old and create new (more reliable than updating)
                            self._safe_remove(self._trace_actors[tr.id])
                        self._trace_actors[tr.id] = self.p.add_mesh(
                            pd, color=color, line_width=2, reset_camera=False
                        )
                    else:
                        log.debug("Track %d: invalid history shape %s", tr.id, hist.shape if 'hist' in locals() else 'unknown')
            else:
                # Remove trace if track is too old or has insufficient history
                if tr.id in self._trace_actors:
                    self._safe_remove(self._trace_actors[tr.id])
                    self._trace_actors.pop(tr.id, None)

            # Sphere marker (always show for active tracks)
            # Sphere marker (always show for active tracks)
            # Always recreate sphere at exact position to ensure accuracy
            self._safe_remove(self._sphere_actors.get(tr.id))
            # Ensure pos is a tuple of 3 floats for PyVista
            pos_tuple = (float(pos[0]), float(pos[1]), float(pos[2]))
            # Adjust sphere size based on track confirmation status
            radius = 0.15 if tr.is_confirmed else 0.10
            sph = pv.Sphere(radius=radius, center=pos_tuple)
            # Use slightly transparent spheres for better visibility
            opacity = 0.8 if tr.is_confirmed else 0.6
            self._sphere_actors[tr.id] = self.p.add_mesh(
                sph, color=color, opacity=opacity, reset_camera=False
            )

            # ID label - ensure position is a list of tuples for PyVista
            self._safe_remove(self._id_label_actors.get(tr.id))
            pos_list = [pos]  # pos is already a tuple from _track_pos
            self._id_label_actors[tr.id] = self.p.add_point_labels(
                pos_list, [label_text], point_size=0, font_size=12,
                text_color=color, reset_camera=False
            )

        # Don't restore camera - allow user to zoom/pan freely
        # self._apply_camera(cam)  # Commented out
