"""
╔══════════════════════════════════════════════════════════════════╗
║          ADAS PERCEPTION PIPELINE  –  v2.0                      ║
║  Advanced Driver Assistance System  |  Perception & Visualization║
║  ─────────────────────────────────────────────────────────────── ║
║  Components:                                                     ║
║    • YOLOv8 + ByteTrack  → Object Detection & Tracking          ║
║    • MiDaS               → Monocular Depth Estimation           ║
║    • Hough + PolyFit     → Lane Detection                       ║
║    • TTC / Risk Engine   → Collision Risk Assessment            ║
║    • BEV Renderer        → Bird's-Eye View                      ║
║    • HUD Overlay         → Cinematic Dashboard                  ║
║                                                                  ║
║  ⚠  DISCLAIMER: This is a PERCEPTION DEMO, NOT a self-driving   ║
║     system. It performs no vehicle control whatsoever.          ║
╚══════════════════════════════════════════════════════════════════╝
"""

import sys
import subprocess
import importlib

# ─── Auto-install dependencies ────────────────────────────────────────────────
_REQUIRED = {
    "cv2":          "opencv-python",
    "numpy":        "numpy",
    "torch":        "torch",
    "torchvision":  "torchvision",
    "PIL":          "pillow",
    "scipy":        "scipy",
    "matplotlib":   "matplotlib",
    "ultralytics":  "ultralytics",
    "tqdm":         "tqdm",
}

def _auto_install():
    missing = []
    for module, package in _REQUIRED.items():
        try:
            importlib.import_module(module)
        except ImportError:
            missing.append(package)
    if missing:
        print(f"\n[SETUP] Installing: {', '.join(missing)}")
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--quiet"] + missing
        )
        print("[SETUP] Done.\n")

_auto_install()

# ─── Standard imports ─────────────────────────────────────────────────────────
import os, time, math, argparse, warnings
from pathlib import Path
from datetime import datetime
from collections import defaultdict, deque

import cv2
import numpy as np
import torch
import matplotlib.cm as cm
warnings.filterwarnings("ignore")

# ─── Global Configuration ─────────────────────────────────────────────────────
CFG = {
    # Detection / Tracking
    "yolo_model":       "yolov8n.pt",
    "yolo_conf":        0.35,
    "yolo_iou":         0.45,
    "yolo_classes":     [0, 1, 2, 3, 5, 7],  # person,bicycle,car,motorcycle,bus,truck
    "trail_len":        30,

    # Depth
    "depth_model":      "MiDaS_small",        # swap to DPT_Large for quality
    "depth_interval":   2,                    # run depth every N frames

    # Lane
    "lane_roi_top":     0.55,
    "lane_canny_lo":    50,
    "lane_canny_hi":    150,

    # Collision thresholds
    "ttc_critical":     3.0,   # seconds
    "ttc_warning":      6.0,
    "danger_dist_m":    8.0,

    # BEV panel
    "bev_w":    240,
    "bev_h":    320,
    "bev_scale": 12.0,

    # Point cloud panel
    "pc_w":     240,
    "pc_h":     200,
    "pc_pts":   1800,

    # Display
    "disp_w":   1280,
    "disp_h":   720,
    "font":     cv2.FONT_HERSHEY_SIMPLEX,
    "font_m":   cv2.FONT_HERSHEY_DUPLEX,

    # Misc
    "depth_interval": 2,
    "seg_interval":   4,
    "fp16":           True,
}

# BGR neon palette
COL = {
    "cyan":    (255, 220,   0),
    "green":   ( 60, 255,  60),
    "lime":    ( 30, 255, 180),
    "orange":  (  0, 160, 255),
    "red":     (  0,  40, 255),
    "magenta": (255,   0, 200),
    "blue":    (255, 100,   0),
    "white":   (240, 240, 240),
    "dark":    ( 10,  12,  16),
    "panel":   ( 18,  20,  26),
    "yellow":  (  0, 220, 255),
    "teal":    (200, 230,  50),
}

CLASS_NAMES  = {0:"PEDESTRIAN", 1:"CYCLIST", 2:"CAR", 3:"MOTORCYCLE", 5:"BUS", 7:"TRUCK"}
CLASS_COLORS = {0:COL["magenta"], 1:COL["teal"], 2:COL["cyan"],
                3:COL["lime"], 5:COL["orange"], 7:COL["red"]}

# ─── Device setup ─────────────────────────────────────────────────────────────
def get_device():
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory // (1024**2)
        print(f"[DEVICE] GPU: {name} ({vram} MB)")
        return torch.device("cuda"), True
    print("[DEVICE] CPU mode (GPU not found)")
    return torch.device("cpu"), False

DEVICE, USE_GPU = get_device()
USE_FP16 = USE_GPU and CFG["fp16"]

# ─── Utilities ────────────────────────────────────────────────────────────────
class FPSCounter:
    def __init__(self, window=30):
        self._t = deque(maxlen=window)
        self._last = time.perf_counter()

    def tick(self):
        now = time.perf_counter()
        self._t.append(now - self._last)
        self._last = now

    @property
    def fps(self):
        return 1.0 / (sum(self._t) / len(self._t)) if self._t else 0.0

    @property
    def latency_ms(self):
        return self._t[-1] * 1000 if self._t else 0.0


class ExpSmooth:
    """First-order exponential smoother."""
    def __init__(self, alpha=0.3):
        self.a = alpha
        self.v = None

    def update(self, x):
        self.v = x if self.v is None else self.a * x + (1 - self.a) * self.v
        return self.v

    @property
    def value(self):
        return self.v


# ─── Object Detector + Tracker ────────────────────────────────────────────────
class Detector:
    """YOLOv8 + ByteTrack via Ultralytics unified API."""

    def __init__(self):
        from ultralytics import YOLO
        print(f"[DETECTOR] Loading {CFG['yolo_model']} ...")
        self.model = YOLO(CFG["yolo_model"])
        self.model.to(DEVICE)
        self._trails:   dict[int, deque] = defaultdict(lambda: deque(maxlen=CFG["trail_len"]))
        self._smooth:   dict = defaultdict(lambda: {k: ExpSmooth(0.4) for k in "xywh"})
        self._prev_ctr: dict = {}
        self._spd:      dict = defaultdict(lambda: ExpSmooth(0.25))
        print("[DETECTOR] Ready.")

    def run(self, frame: np.ndarray) -> list:
        res = self.model.track(
            frame, persist=True,
            conf=CFG["yolo_conf"], iou=CFG["yolo_iou"],
            classes=CFG["yolo_classes"],
            tracker="bytetrack.yaml",
            verbose=False, half=USE_FP16,
        )
        tracks = []
        if res and res[0].boxes is not None:
            for box in res[0].boxes:
                if box.id is None:
                    continue
                tid = int(box.id.item())
                cls = int(box.cls.item())
                conf = float(box.conf.item())
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)

                sm = self._smooth[tid]
                bx = (int(sm["x"].update(x1)), int(sm["y"].update(y1)),
                      int(sm["w"].update(x2)), int(sm["h"].update(y2)))

                cx, cy = (bx[0]+bx[2])//2, (bx[1]+bx[3])//2
                self._trails[tid].append((cx, cy))

                prev = self._prev_ctr.get(tid, (cx, cy))
                spd  = self._spd[tid].update(math.hypot(cx-prev[0], cy-prev[1]))
                self._prev_ctr[tid] = (cx, cy)

                tracks.append({
                    "id": tid, "cls": cls, "conf": conf,
                    "box": bx, "center": (cx, cy),
                    "spd": spd, "trail": list(self._trails[tid]),
                })
        return tracks


# ─── Depth Estimator ─────────────────────────────────────────────────────────
class DepthEstimator:
    """MiDaS monocular depth — outputs normalised map (0=far, 1=close)."""

    def __init__(self):
        print(f"[DEPTH] Loading {CFG['depth_model']} ...")
        self.model = torch.hub.load(
            "intel-isl/MiDaS", CFG["depth_model"], pretrained=True, trust_repo=True
        )
        self.model.to(DEVICE).eval()
        if USE_FP16:
            self.model = self.model.half()
        tf = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
        self.xform = tf.dpt_transform if "DPT" in CFG["depth_model"] else tf.small_transform
        print("[DEPTH] Ready.")

    @torch.inference_mode()
    def run(self, rgb: np.ndarray) -> np.ndarray:
        inp = self.xform(rgb).to(DEVICE)
        if USE_FP16:
            inp = inp.half()
        pred = self.model(inp)
        pred = torch.nn.functional.interpolate(
            pred.unsqueeze(1), size=rgb.shape[:2],
            mode="bicubic", align_corners=False
        ).squeeze().float().cpu().numpy()
        mn, mx = pred.min(), pred.max()
        return (pred - mn) / (mx - mn + 1e-6)

    def false_color(self, d: np.ndarray) -> np.ndarray:
        rgb = (cm.inferno(d)[:, :, :3] * 255).astype(np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def estimate_dist_m(self, depth: np.ndarray, box: tuple) -> float:
        x1, y1, x2, y2 = box
        my = (y1 + y2) // 2
        roi = depth[my:y2, x1:x2]
        if roi.size == 0:
            return 99.9
        return round(2.0 + (1.0 - float(np.median(roi))) * 78.0, 1)


# ─── Lane Detector ────────────────────────────────────────────────────────────
class LaneDetector:
    """Canny + Hough + 2nd-order polynomial fit with temporal smoothing."""

    def __init__(self, fh: int, fw: int):
        self.fh, self.fw = fh, fw
        self._lsm = [ExpSmooth(0.3) for _ in range(3)]
        self._rsm = [ExpSmooth(0.3) for _ in range(3)]
        self._dep = "CENTERED"

    def _roi(self, edges):
        ry = int(self.fh * CFG["lane_roi_top"])
        pts = np.array([[(0,self.fh),(self.fw,self.fh),(self.fw,ry),(0,ry)]], dtype=np.int32)
        mask = np.zeros_like(edges)
        cv2.fillPoly(mask, pts, 255)
        return cv2.bitwise_and(edges, mask)

    def _fit(self, lines, side):
        if lines is None:
            return None
        xs, ys = [], []
        for ln in lines:
            x1, y1, x2, y2 = ln[0]
            slope = (y2 - y1) / (x2 - x1 + 1e-6)
            if side == "left"  and slope < -0.3: xs+=[x1,x2]; ys+=[y1,y2]
            if side == "right" and slope >  0.3: xs+=[x1,x2]; ys+=[y1,y2]
        return np.polyfit(ys, xs, 2) if len(xs) >= 2 else None

    def run(self, gray: np.ndarray):
        blur  = cv2.GaussianBlur(gray, (7, 7), 0)
        edges = cv2.Canny(blur, CFG["lane_canny_lo"], CFG["lane_canny_hi"])
        roi   = self._roi(edges)
        lines = cv2.HoughLinesP(roi, 1, np.pi/180, 40, minLineLength=60, maxLineGap=80)

        lp = self._fit(lines, "left")
        rp = self._fit(lines, "right")

        def smooth(coef, sm):
            if coef is not None:
                return np.array([s.update(v) for s, v in zip(sm, coef)])
            return np.array([s.value for s in sm]) if all(s.value is not None for s in sm) else None

        lp = smooth(lp, self._lsm)
        rp = smooth(rp, self._rsm)

        if lp is not None and rp is not None:
            off = ((np.polyval(lp, self.fh) + np.polyval(rp, self.fh)) / 2) - self.fw / 2
            self._dep = "LEFT DEPARTURE" if off < -50 else "RIGHT DEPARTURE" if off > 50 else "CENTERED"

        return lp, rp, self._dep


# ─── Segmentation (heuristic) ─────────────────────────────────────────────────
class Segmenter:
    """Fast HSV-based road / sky / vehicle labelling — no heavy model needed."""

    def run(self, frame_bgr: np.ndarray, tracks: list) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        seg  = np.zeros((h, w), dtype=np.uint8)
        hsv  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

        sky_y = int(h * 0.45)
        sky   = cv2.bitwise_or(
            cv2.inRange(hsv[:sky_y], (90, 20, 100), (140, 255, 255)),
            cv2.inRange(hsv[:sky_y], (0, 0, 160),   (180, 40, 255)),
        )
        seg[:sky_y][sky > 0] = 2

        rd_y = int(h * 0.55)
        rd   = cv2.inRange(hsv[rd_y:], (0, 0, 40), (180, 60, 200))
        seg[rd_y:][rd > 0] = 1

        for t in tracks:
            x1, y1, x2, y2 = t["box"]
            seg[y1:y2, x1:x2] = 3

        return seg

    def overlay(self, frame: np.ndarray, seg: np.ndarray) -> np.ndarray:
        out = frame.copy()
        out[seg==1] = (out[seg==1]*0.5 + np.array([80,60,10])*0.5).astype(np.uint8)
        out[seg==2] = (out[seg==2]*0.6 + np.array([60,10,10])*0.4).astype(np.uint8)
        out[seg==3] = (out[seg==3]*0.65+ np.array([60,0,80]) *0.35).astype(np.uint8)
        return cv2.addWeighted(out, 0.28, frame, 0.72, 0)


# ─── Risk Engine ─────────────────────────────────────────────────────────────
class RiskEngine:
    """Time-To-Collision estimation and 4-level risk classification."""

    def __init__(self):
        self._hist: dict[int, deque] = defaultdict(lambda: deque(maxlen=8))

    def assess(self, tracks, depth, fh, depth_eng) -> list:
        out = []
        for t in tracks:
            d = depth_eng.estimate_dist_m(depth, t["box"])
            self._hist[t["id"]].append(d)

            h = list(self._hist[t["id"]])
            v = float(np.mean(np.diff(h[-4:]))) if len(h) >= 3 else 0.0
            ttc = d / abs(v) if v < -0.05 else 999.0

            if d < CFG["danger_dist_m"] or ttc < CFG["ttc_critical"]:
                risk = "CRITICAL"
            elif ttc < CFG["ttc_warning"] or d < 15.0:
                risk = "WARNING"
            elif d < 25.0:
                risk = "CAUTION"
            else:
                risk = "SAFE"

            out.append({**t, "dist": d, "ttc": round(ttc, 1), "risk": risk})
        return out

    @staticmethod
    def color(risk):
        return {"CRITICAL": COL["red"], "WARNING": COL["orange"],
                "CAUTION": COL["yellow"], "SAFE": COL["green"]}.get(risk, COL["white"])


# ─── BEV Renderer ─────────────────────────────────────────────────────────────
class BEVRenderer:
    def __init__(self):
        self.W, self.H = CFG["bev_w"], CFG["bev_h"]

    def render(self, tracks, fw, fh) -> np.ndarray:
        c = np.zeros((self.H, self.W, 3), dtype=np.uint8)
        gs = int(CFG["bev_scale"] * 5)
        for gx in range(0, self.W, gs): cv2.line(c, (gx,0), (gx,self.H), (22,28,36), 1)
        for gy in range(0, self.H, gs): cv2.line(c, (0,gy), (self.W,gy), (22,28,36), 1)

        ex, ey = self.W//2, self.H - 20
        for rm in [5, 10, 20, 40]:
            rp = int(rm * CFG["bev_scale"] * 0.6)
            cv2.ellipse(c, (ex,ey), (rp, rp//3), 0, 180, 360, (30,45,55), 1)
            cv2.putText(c, f"{rm}m", (ex+rp+2, ey), CFG["font"], 0.3, (50,70,80), 1)

        ego = np.array([[ex, ey-14],[ex-8, ey],[ex+8, ey]], np.int32)
        cv2.fillPoly(c, [ego], COL["lime"])
        cv2.putText(c, "EGO", (ex-12, ey+12), CFG["font"], 0.28, COL["lime"], 1)

        for t in tracks:
            bx = (t["box"][0]+t["box"][2])/2
            rx = (bx/fw - 0.5) * 2.0
            px = int(ex + rx * self.W * 0.45)
            py = max(5, int(ey - t["dist"] * CFG["bev_scale"] * 0.6))
            color = RiskEngine.color(t["risk"])
            hw = max(6, int(12*(1-t["dist"]/80)))
            hh = max(4, int(8 *(1-t["dist"]/80)))
            cv2.rectangle(c, (px-hw,py-hh), (px+hw,py+hh), color, -1)
            cv2.putText(c, CLASS_NAMES.get(t["cls"],"OBJ")[:3], (px-hw,py-hh-2),
                        CFG["font"], 0.25, color, 1)

        cv2.rectangle(c, (0,0), (self.W-1,self.H-1), COL["blue"], 1)
        cv2.putText(c, "BEV POINT CLOUD", (4,12), CFG["font"], 0.33, COL["blue"], 1)
        return c


# ─── Point Cloud Panel ────────────────────────────────────────────────────────
class PointCloud:
    def __init__(self):
        self.W, self.H = CFG["pc_w"], CFG["pc_h"]

    def render(self, depth: np.ndarray, seg: np.ndarray | None) -> np.ndarray:
        c = np.zeros((self.H, self.W, 3), dtype=np.uint8)
        h, w = depth.shape
        ys, xs = np.meshgrid(
            np.linspace(int(h*0.3), h-1, 60, dtype=int),
            np.linspace(0, w-1, 60, dtype=int), indexing="ij"
        )
        ys, xs = ys.ravel(), xs.ravel()
        if seg is not None:
            ok = seg[ys, xs] != 2
            ys, xs = ys[ok], xs[ok]
        if len(ys) == 0:
            return c

        idx = np.random.choice(len(ys), min(CFG["pc_pts"], len(ys)), replace=False)
        ys, xs = ys[idx], xs[idx]
        ds = depth[ys, xs]
        px = np.clip((xs/w * self.W).astype(int), 0, self.W-1)
        py = np.clip(((1-ds)*(self.H*0.9)).astype(int)+int(self.H*0.05), 0, self.H-1)
        cols = (cm.plasma(ds)[:,:3]*255).astype(np.uint8)[:,::-1]
        for i in range(len(px)):
            cv2.circle(c, (px[i], py[i]), 1, tuple(int(x) for x in cols[i]), -1)

        cv2.rectangle(c, (0,0),(self.W-1,self.H-1), COL["blue"], 1)
        cv2.putText(c, "3D POINT CLOUD", (4,11), CFG["font"], 0.3, COL["blue"], 1)
        return c


# ─── HUD Renderer ────────────────────────────────────────────────────────────
class HUD:
    def __init__(self, fw, fh):
        self.fw, self.fh = fw, fh
        self._fc = 0

    @staticmethod
    def _arect(img, p1, p2, col, alpha, border=None, bt=1):
        x1,y1 = max(0,p1[0]), max(0,p1[1])
        x2,y2 = min(img.shape[1]-1,p2[0]), min(img.shape[0]-1,p2[1])
        if x2<=x1 or y2<=y1: return
        roi = img[y1:y2, x1:x2]
        img[y1:y2,x1:x2] = cv2.addWeighted(np.full_like(roi, col), alpha, roi, 1-alpha, 0)
        if border: cv2.rectangle(img, (x1,y1),(x2,y2), border, bt)

    @staticmethod
    def _txt(img, s, pos, sc=0.45, col=COL["white"], th=1, font=None):
        font = font or CFG["font"]
        cv2.putText(img, s, (pos[0]+1,pos[1]+1), font, sc, (0,0,0), th+1, cv2.LINE_AA)
        cv2.putText(img, s, pos, font, sc, col, th, cv2.LINE_AA)

    def draw_lanes(self, img, lp, rp, dep):
        if lp is None and rp is None: return
        h, w = img.shape[:2]
        ys = np.linspace(int(h*CFG["lane_roi_top"]), h-1, 60)

        def pts(coef):
            xs = np.polyval(coef, ys).astype(int)
            v  = (xs>=0) & (xs<w)
            return list(zip(xs[v], ys[v].astype(int)))

        lpts = pts(lp) if lp is not None else []
        rpts = pts(rp) if rp is not None else []

        if lpts and rpts:
            fill = np.array(lpts + list(reversed(rpts)), np.int32)
            ov   = img.copy()
            cv2.fillPoly(ov, [fill], (0,180,60))
            cv2.addWeighted(ov, 0.18, img, 0.82, 0, img)

        col = COL["yellow"] if "DEPARTURE" in dep else COL["lime"]
        for pts_list in [lpts, rpts]:
            for i in range(len(pts_list)-1):
                cv2.line(img, pts_list[i], pts_list[i+1], col, 2, cv2.LINE_AA)

        dc = COL["red"] if "DEPARTURE" in dep else COL["green"]
        self._arect(img, (w//2-90, h-40),(w//2+90, h-14), COL["dark"], 0.7, dc)
        self._txt(img, f"LANE: {dep}", (w//2-82, h-22), 0.38, dc)

    def draw_tracks(self, img, tracks):
        for t in tracks:
            x1,y1,x2,y2 = t["box"]
            col  = CLASS_COLORS.get(t["cls"], COL["white"])
            rcol = RiskEngine.color(t["risk"])
            cr   = 12

            for (px,py),(dx,dy) in [((x1,y1),(cr,cr)),((x2,y1),(-cr,cr)),
                                     ((x1,y2),(cr,-cr)),((x2,y2),(-cr,-cr))]:
                cv2.line(img,(px,py),(px+dx,py),col,2)
                cv2.line(img,(px,py),(px,py+dy),col,2)
            cv2.rectangle(img,(x1,y1),(x2,y2),(*col,),1)

            lines = [
                (f"{CLASS_NAMES.get(t['cls'],'OBJ')} #{t['id']}  {t['conf']:.0%}", col),
                (f"Dist: {t['dist']:.1f}m", COL["white"]),
                (f"TTC:  {t['ttc'] if t['ttc']<99 else '--'}s", rcol),
                (f"Risk: {t['risk']}", rcol),
            ]
            py1 = max(0, y1-72)
            self._arect(img,(x1,py1),(x1+150,y1), COL["panel"], 0.78, rcol)
            by = py1 + 14
            for txt, c in lines:
                self._txt(img, txt, (x1+4, by), 0.34, c); by+=15

            dt = f"{t['dist']:.1f}m"
            tw = cv2.getTextSize(dt, CFG["font"], 0.45, 1)[0][0]
            bx = (x1+x2)//2 - tw//2
            self._arect(img,(bx-3,y2),(bx+tw+3,y2+16), rcol, 0.6)
            self._txt(img, dt, (bx, y2+13), 0.45, COL["dark"])

            if len(t["trail"]) > 1:
                for i in range(1, len(t["trail"])):
                    a = i / len(t["trail"])
                    c = tuple(int(v*a) for v in col)
                    cv2.line(img, t["trail"][i-1], t["trail"][i], c, 2, cv2.LINE_AA)

    def draw_top(self, img, fps, lat, fidx, n_obj, mode):
        self._arect(img,(0,0),(self.fw,30), COL["dark"], 0.88, COL["blue"])
        ts = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
        self._txt(img, "ADAS PERCEPTION PIPELINE",  (8,20),  0.48, COL["cyan"],  font=CFG["font_m"])
        self._txt(img, f"FPS:{fps:5.1f}",            (300,20), 0.42, COL["lime"])
        self._txt(img, f"LAT:{lat:5.1f}ms",          (400,20), 0.42, COL["lime"])
        self._txt(img, f"OBJ:{n_obj:02d}",           (515,20), 0.42, COL["yellow"])
        self._txt(img, f"FRAME:{fidx:05d}",           (590,20), 0.42, COL["white"])
        self._txt(img, mode,                          (self.fw-240,20), 0.40, COL["orange"])
        self._txt(img, ts,                            (self.fw-190,20), 0.36, COL["white"])

    def draw_bottom(self, img, dep, rc, depth_on):
        by = self.fh - 24
        self._arect(img,(0,by),(self.fw,self.fh), COL["dark"], 0.88, COL["blue"])
        items = [
            (f"LANE:{dep}", COL["red"] if "DEPARTURE" in dep else COL["green"]),
            (f"CRIT:{rc.get('CRITICAL',0)}", COL["red"]),
            (f"WARN:{rc.get('WARNING',0)}",  COL["orange"]),
            (f"SAFE:{rc.get('SAFE',0)}",     COL["green"]),
            (f"DEPTH:{'ON' if depth_on else 'OFF'}", COL["cyan"]),
            (f"MODE:{'GPU FP16' if USE_FP16 else 'GPU' if USE_GPU else 'CPU'}", COL["magenta"]),
        ]
        x = 8
        for txt, c in items:
            self._txt(img, txt, (x, self.fh-7), 0.35, c)
            x += len(txt)*8 + 12

    def draw_banner(self, img, tracks):
        crit = [t for t in tracks if t.get("risk")=="CRITICAL"]
        if not crit: return
        if (self._fc//15) % 2 == 0:
            bw,bh = 320,50
            bx = (self.fw-bw)//2
            self._arect(img,(bx,36),(bx+bw,86), COL["red"], 0.85, COL["orange"], 2)
            self._txt(img,"⚠  COLLISION WARNING",(bx+40,54),0.60,COL["white"],2)
            c = crit[0]
            self._txt(img,f"Dist:{c['dist']:.1f}m  TTC:{c['ttc']:.1f}s",
                      (bx+60,74),0.42,COL["yellow"])
        self._fc += 1

    def draw_depth(self, img, dcol):
        ph,pw = 140,200
        px,py = self.fw-pw-4, 36
        img[py:py+ph, px:px+pw] = cv2.resize(dcol,(pw,ph))
        cv2.rectangle(img,(px,py),(px+pw,py+ph),COL["blue"],1)
        self._txt(img,"DEPTH MAP",(px+4,py+11),0.3,COL["cyan"])

    def draw_panels(self, img, bev, pc):
        bh,bw = bev.shape[:2]
        by = self.fh-bh-30
        img[by:by+bh, 4:4+bw] = bev
        ph,pw = pc.shape[:2]
        img[by-ph-4:by-4, 4:4+pw] = pc


# ─── Main Pipeline ────────────────────────────────────────────────────────────
def banner():
    print("\n" + "═"*60)
    print("  ADAS PERCEPTION PIPELINE  v2.0")
    print("  YOLOv8 + ByteTrack + MiDaS + Lane Detection")
    print("  ⚠  Perception demo — NO vehicle control")
    print("═"*60 + "\n")


def main():
    parser = argparse.ArgumentParser(description="ADAS Perception Pipeline")
    parser.add_argument("source",  nargs="?", default="0",
                        help="Video file / webcam index / RTSP URL")
    parser.add_argument("--output", default="adas_output.mp4")
    parser.add_argument("--no-depth", action="store_true",
                        help="Skip MiDaS (faster on CPU)")
    args = parser.parse_args()

    banner()

    # Init modules
    detector  = Detector()
    depth_eng = None if args.no_depth else DepthEstimator()
    risk_eng  = RiskEngine()
    segmenter = Segmenter()
    bev       = BEVRenderer()
    pc        = PointCloud()
    fps_ctr   = FPSCounter()

    # Open source
    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open: {args.source}")

    DW, DH = CFG["disp_w"], CFG["disp_h"]
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    mode    = "GPU FP16" if USE_FP16 else ("GPU" if USE_GPU else "CPU")

    lane_det = LaneDetector(DH, DW)
    hud      = HUD(DW, DH)
    writer   = cv2.VideoWriter(
        args.output, cv2.VideoWriter_fourcc(*"mp4v"),
        src_fps, (DW, DH)
    )

    print(f"  Source : {args.source}")
    print(f"  Output : {args.output}")
    print(f"  Mode   : {mode}")
    print(f"  Controls: Q=quit  P=pause  S=screenshot\n")

    frame_idx  = 0
    paused     = False
    depth_map  = depth_col = seg = None
    lp = rp    = None
    dep        = "CENTERED"
    tracks_r   = []

    try:
        while True:
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"): break
            if key == ord("p"):
                paused = not paused
                print("[PAUSE]" if paused else "[RESUME]")
            if paused:
                cv2.waitKey(50); continue

            ret, raw = cap.read()
            if not ret: break

            frame_idx += 1
            t0    = time.perf_counter()
            frame = cv2.resize(raw, (DW, DH))
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            tracks = detector.run(frame)

            if depth_eng and frame_idx % CFG["depth_interval"] == 0:
                depth_map = depth_eng.run(rgb)
                depth_col = depth_eng.false_color(depth_map)

            if frame_idx % CFG["seg_interval"] == 0:
                seg = segmenter.run(frame, tracks)

            lp, rp, dep = lane_det.run(gray)

            if depth_map is not None:
                tracks_r = risk_eng.assess(tracks, depth_map, DH, depth_eng)
            else:
                tracks_r = [{**t,"dist":99.9,"ttc":999.0,"risk":"SAFE"} for t in tracks]

            bev_img = bev.render(tracks_r, DW, DH)
            pc_img  = pc.render(depth_map, seg) if depth_map is not None \
                      else np.zeros((CFG["pc_h"],CFG["pc_w"],3),dtype=np.uint8)

            canvas = segmenter.overlay(frame, seg) if seg is not None else frame.copy()
            hud.draw_lanes(canvas, lp, rp, dep)
            hud.draw_tracks(canvas, tracks_r)
            hud.draw_panels(canvas, bev_img, pc_img)
            if depth_col is not None:
                hud.draw_depth(canvas, depth_col)
            hud.draw_banner(canvas, tracks_r)

            fps_ctr.tick()
            lat = (time.perf_counter() - t0) * 1000
            rc  = defaultdict(int)
            for t in tracks_r: rc[t["risk"]] += 1

            hud.draw_top(canvas, fps_ctr.fps, lat, frame_idx, len(tracks_r), mode)
            hud.draw_bottom(canvas, dep, rc, depth_map is not None)

            if key == ord("s"):
                fn = f"screenshot_{frame_idx:05d}.jpg"
                cv2.imwrite(fn, canvas)
                print(f"[SHOT] Saved {fn}")

            writer.write(canvas)
            cv2.imshow("ADAS Pipeline  |  Q=Quit  P=Pause  S=Screenshot", canvas)

            if frame_idx % 30 == 0:
                pct = frame_idx/total*100 if total>0 else 0
                print(f"\r[{frame_idx:05d}] FPS:{fps_ctr.fps:4.1f}  "
                      f"Lat:{lat:5.1f}ms  Obj:{len(tracks_r):02d}  {pct:4.1f}%",
                      end="", flush=True)

    except KeyboardInterrupt:
        print("\n[INTERRUPT]")
    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()
        print(f"\n[DONE] Processed {frame_idx} frames → {args.output}")


if __name__ == "__main__":
    main()
