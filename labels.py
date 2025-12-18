# -*- coding: utf-8 -*-
import os, re
from typing import List, Tuple
from config import COLOR_PED, COLOR_GRP, COLOR_DEF, get_logger

log = get_logger("labels")

def base_from_path(path: str) -> str:
    import os
    return os.path.splitext(os.path.basename(path))[0].replace("_", ".")

class LabelParser:
    """
    Lit les .txt (LCAS) et renvoie une liste d'annotations.
    
    Format LCAS:
    - Classes attendues: "pedestrian" (single-person) et "group" (human-group)
    - vis=0 = visible, vis=1 = partially visible
    
    Chaque item retourné = (cls, centroid(x,y,z), min(x,y,z), max(x,y,z), vis, color)
    """

    @staticmethod
    def parse_line(line: str):
        parts = re.split(r"[,\s]+", line.strip())
        if len(parts) < 11:
            return None
        try:
            cls = parts[0].lower()
            cx, cy, cz = map(float, parts[1:4])
            mnx, mny, mnz = map(float, parts[4:7])
            mxx, mxy, mxz = map(float, parts[7:10])
            vis = int(float(parts[10]))
            color = COLOR_PED if "pedestrian" in cls else (COLOR_GRP if "group" in cls else COLOR_DEF)
            return (cls, (cx,cy,cz), (mnx,mny,mnz), (mxx,mxy,mxz), vis, color)
        except Exception:
            log.exception("Ligne label illisible: %s", line[:120])
            return None

    @staticmethod
    def load_boxes(label_dir: str, base_ts: str) -> List[Tuple]:
        path = os.path.join(label_dir, f"{base_ts}.txt")
        if not os.path.isfile(path):
            log.debug("Pas de labels pour %s", base_ts)
            return []
        out = []
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if not ln.strip() or ln.lstrip().startswith("#"):
                    continue
                it = LabelParser.parse_line(ln)
                if it:
                    out.append(it)
        log.debug("Labels %s: %d boîte(s)", base_ts, len(out))
        return out
