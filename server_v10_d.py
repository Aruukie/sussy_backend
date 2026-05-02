"""
Exam Proctoring Backend  —  v10
Local multi-model inference stack:
  PHONE.pt            — cell phone detection          (yolo11n, 1 class)
  yolo11n-pose.pt     — person detection + body-shift (no skeleton overlay)
  pose_classifier.pkl — body-normal vs body-shift-sus (sklearn, torso keypoints)
  HEADHAND_nano.pt    — head/hand behaviour           (yolo11n, 4 classes)
  (yolo11n removed — pose model covers person detection, saving one model load)

Incident trigger (two-tier):
  Tier A — IMMEDIATE:  conf >= CONF_IMMEDIATE (0.75) on any frame
  Tier B — SUSTAINED:  conf >= CONF_SUSTAINED (0.60) for 1.5s continuously
Per-student, per-class cooldown prevents log spam.

v10 changes — local-first incident pipeline:
  • log_incident() writes to _local_incidents immediately (zero network wait).
  • Appwrite upload runs in a background thread — never blocks alert processing.
  • /incidents reads from _local_incidents directly — no Appwrite query needed.
  • /notifications — new SSE endpoint; frontend receives each incident in real-time
    via EventSource instead of polling.
  • review_incident() updates local store first, syncs to Appwrite async.
"""
import os, cv2, numpy as np, time, threading, subprocess, urllib.request, urllib.parse, urllib.error, queue, json, base64, asyncio
from collections import deque
from datetime import datetime
from fastapi import FastAPI, Query as FQuery, Request, UploadFile
from fastapi.responses import StreamingResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from appwrite.client import Client
try:
    from appwrite.services.tablesdb import TablesDB as TablesDB
except ImportError:
    from appwrite.services.tables_db import TablesDB
from appwrite.services.databases import Databases
from appwrite.services.storage import Storage
from appwrite.input_file import InputFile
from appwrite.id import ID
from appwrite.query import Query
import requests
import uvicorn


app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])

# ─── CONFIG ───────────────────────────────────────────────────────────────────
def _env_first(*keys: str, default: str = "") -> str:
    for k in keys:
        v = os.getenv(k)
        if v:
            return v
    return default

def _normalize_endpoint(url: str) -> str:
    u = (url or "").strip()
    if not u:
        return u
    if "://" not in u:
        u = f"http://{u}"
    return u.rstrip("/")

def _endpoint_candidates(base: str) -> list:
    b = (base or "").rstrip("/")
    out = []
    for c in (b, b[:-3] if b.endswith("/v1") else f"{b}/v1"):
        if c and c not in out:
            out.append(c)
    return out


APPWRITE_PROJECT  = _env_first("APPWRITE_PROJECT", "APPWRITE_PROJECT_ID", default="proctorio-exams")
APPWRITE_DB       = _env_first("APPWRITE_DB", "APPWRITE_DATABASE_ID", default="proctorio")
APPWRITE_TABLE    = _env_first("APPWRITE_TABLE", "APPWRITE_TABLE_ID", default="incidents")
APPWRITE_BUCKET   = _env_first("APPWRITE_BUCKET", "APPWRITE_BUCKET_ID", default="recordings")
APPWRITE_ENDPOINT = _normalize_endpoint(
    _env_first("APPWRITE_ENDPOINT", "APPWRITE_URL", default="http://100.127.119.50:980/v1")
)
APPWRITE_API_KEY  = os.getenv(
    "APPWRITE_API_KEY",
    "standard_f41175623ec95625358553802aea34a4dee210ccc16c32eb18566f38dbef14f9679960acb4b668d730516f0f25a6d42105d1974a3d140d09c4c64a3a57e6f1bf3732823027600b65f332f1c092d130404110c04c870e4a88d66d0d99b0277ceb7fb8cd16638c0388bbd7d77f57c4b25b4480074a5815b5572426e25fb4c186d2",
)
SERVER_HOST = os.getenv("SERVER_HOST", "0.0.0.0")
SERVER_PORT = int(os.getenv("SERVER_PORT", "8000"))
PROXY_CHUNK_SIZE = max(64 * 1024, int(os.getenv("PROXY_CHUNK_SIZE", str(512 * 1024))))
PROXY_TIMEOUT = max(10, int(os.getenv("PROXY_TIMEOUT", "60")))
STREAM_FPS = max(1, int(os.getenv("STREAM_FPS", "8")))
STREAM_JPEG_QUALITY = max(30, min(95, int(os.getenv("STREAM_JPEG_QUALITY", "55"))))
CV2_NUM_THREADS = max(1, int(os.getenv("CV2_NUM_THREADS", "1")))
TORCH_NUM_THREADS = max(1, int(os.getenv("TORCH_NUM_THREADS", "1")))
RTSP_TRANSPORT = os.getenv("RTSP_TRANSPORT", "udp").strip().lower()  # udp | tcp | auto

# Detection thresholds
CONF_SUSTAINED    = 0.60   # raised from 0.40 — reduces false positive spam
CONF_IMMEDIATE    = 0.75   # conf at which one frame alone triggers an incident
SUSTAINED_SECONDS = 1.5    # sustained time before Tier-B incident
COOLDOWN_SECONDS  = 30.0   # per-student cooldown between logged incidents
MAX_INCIDENTS_PER_CLASS = int(os.getenv("MAX_INCIDENTS_PER_CLASS", "20"))  # caps how many times the same student can trigger the same class in one session; set to 0 to disable

# Per-class overrides — body movements fire at same priority as phones
CONF_IMMEDIATE_BODY = 0.75   # immediate threshold for Head/Hand suspicious classes
CONF_SUSTAINED_BODY = 0.60   # raised from 0.40 — matches CONF_SUSTAINED

# Recording — continuous per-session, local disk only
RECORDINGS_DIR     = "recordings_sessions"   # where session recordings are saved
# BUFFER_SECONDS and POST_EVENT_SECONDS removed — continuous recording replaces clip model
CAMERA_FPS         = max(1, int(os.getenv("CAMERA_FPS", "12")))  # lower fps reduces load; raise for smoother local cam
RTSP_WIDTH         = int(os.getenv("RTSP_WIDTH", "1280"))  # set 0 to keep native
RTSP_HEIGHT        = int(os.getenv("RTSP_HEIGHT", "720"))  # set 0 to keep native
LOCALCAM_WIDTH     = int(os.getenv("LOCALCAM_WIDTH", "1280"))  # set 0 to keep native
LOCALCAM_HEIGHT    = int(os.getenv("LOCALCAM_HEIGHT", "720"))  # set 0 to keep native
os.makedirs(RECORDINGS_DIR, exist_ok=True)

# Model
INFER_IMGSZ  = 640           # inference resolution (must match TensorRT engine max size)
INFER_EVERY  =  1   # run inference every N frames — raise to reduce CPU load
CONF_INFER   = 0.35          # lower bound — filter below this
JPEG_QUALITY = 65
INFER_QUEUE_SIZE = 16   # small queue — drop stale frames fast
INFER_MAX_FPS = 8    # cap inference rate — 3fps is enough for sustained detection
INFER_FRAME_SCALE = 0.5  # downscale before inference
LOCAL_GRAB_MAX_FPS = max(1.0, float(os.getenv("LOCAL_GRAB_MAX_FPS", "30")))

# Keep YOLO config inside project to avoid ~/.config permission issues.
_SERVER_DIR  = os.path.dirname(os.path.abspath(__file__))
YOLO_CONFIG_DIR = os.path.join(_SERVER_DIR, ".ultralytics")
os.makedirs(YOLO_CONFIG_DIR, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", YOLO_CONFIG_DIR)
cv2.setNumThreads(CV2_NUM_THREADS)

# ─── APPWRITE ─────────────────────────────────────────────────────────────────
# The Appwrite server uses a self-signed TLS certificate (Tailscale funnel).
# set_self_signed() may not be wired into verify=False on all SDK versions, so
# we also monkey-patch the requests Session that the SDK uses internally, and
# suppress the urllib3 InsecureRequestWarning globally for this process.
import warnings
import urllib3
warnings.filterwarnings("ignore", category=urllib3.exceptions.InsecureRequestWarning)

try:
    import requests as _requests
    _orig_request = _requests.Session.request
    def _patched_request(self, method, url, **kwargs):
        # Only suppress SSL verification for calls to the Appwrite endpoint
        if APPWRITE_ENDPOINT and APPWRITE_ENDPOINT.split("/v1")[0] in url:
            kwargs.setdefault("verify", False)
        return _orig_request(self, method, url, **kwargs)
    _requests.Session.request = _patched_request
    print("[Appwrite] requests.Session patched — SSL verify=False for Appwrite calls")
except Exception as _patch_err:
    print(f"[Appwrite] Session patch failed (non-fatal): {_patch_err}")

client = Client()
client.set_endpoint(APPWRITE_ENDPOINT)
client.set_project(APPWRITE_PROJECT)
client.set_key(APPWRITE_API_KEY)
client.set_self_signed(status=True)
tables_db = TablesDB(client)
storage   = Storage(client)
print(f"[Appwrite] endpoint={APPWRITE_ENDPOINT} project={APPWRITE_PROJECT}")

# ─── MODEL PATHS ──────────────────────────────────────────────────────────────
PHONE_MODEL_PATH          = os.path.join(_SERVER_DIR, "PHONE_S.engine")
POSE_MODEL_PATH           = os.path.join(_SERVER_DIR, "yolo11n-pose.engine")
HEADHAND_MODEL_PATH       = os.path.join(_SERVER_DIR, "HEADHAND_S.engine")
POSE_CLASSIFIER_PATH      = os.path.join(_SERVER_DIR, "pose_classifier.pkl")

MODELS = {
    "phones":   PHONE_MODEL_PATH,
    "pose":     POSE_MODEL_PATH,
    "headhand": HEADHAND_MODEL_PATH,
}

# Class name sets
# PHONE_S.engine      : {0: "cell phone"}
# yolo11n-pose.pt : person detection + keypoints → pose_classifier.pkl
#                   person bbox used for student anchoring (replaces yolo11n)
#                   keypoints used only for body-shift classifier, not drawn
# HEADHAND_nano.pt: {0: "Hand-Normalrotation",   1: "Hand-Suspiciousrotation",
#                    2: "Head-Normalrotation",    3: "Head-Suspiciousrotation"}
# NOTE: yolo11n removed — pose model covers person detection
DETECT_NORMAL = os.getenv("DETECT_NORMAL", "0") == "1"
SUSPICIOUS_CLASSES: set = {
    "body-shift-sus",            # pose_classifier via yolo11n-pose.pt
    "Hand-Suspiciousrotation",   # HEADHAND_S.engine
    "Head-Suspiciousrotation",   # HEADHAND_S.engine
    "cell phone",                # PHONE_S.engine
}
_NORMAL_CLASSES_ALL: set = {
    "body-normal",               # pose_classifier
    "Hand-Normalrotation",       # HEADHAND_S.engine
    "Head-Normalrotation",       # HEADHAND_S.engine
}
NORMAL_CLASSES: set = _NORMAL_CLASSES_ALL if DETECT_NORMAL else set()
PERSON_CLASSES: set = {
    "person",
}

# ─── YOLO MODELS ──────────────────────────────────────────────────────────────
torch = None
_yolo_phone      = None
_yolo_pose       = None   # yolo11n-pose — person detection + body-shift classifier
_yolo_headhand   = None   # HEADHAND.pt  — head/hand behaviour
_pose_clf        = None   # sklearn pipeline: body-normal vs body-shift-sus
_pose_threshold  = 0.5    # overwritten from pose_classifier.pkl meta
_models_ready    = False
_model_error     = ""
_device = "cpu"
_half   = False
_CLASS_NAMES: dict = {i: n for i, n in enumerate(SUSPICIOUS_CLASSES | NORMAL_CLASSES | PERSON_CLASSES)}

try:
    import torch
    from ultralytics import YOLO

    _device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(TORCH_NUM_THREADS)
    if _device == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32  = True
        torch.backends.cudnn.allow_tf32 = True
        try: torch.set_float32_matmul_precision("high")
        except Exception: pass
    # Enable FP16 on CUDA — halves VRAM and speeds up inference on GTX series
    # pose model uses standard weights so FP16 is safe; pkl classifier is CPU-only
    _half = torch.cuda.is_available()

    def _resolve_model_path(path: str):
        """Prefer TensorRT .engine if present; fall back to original path."""
        if path.endswith(".engine"):
            return path, True
        if path.endswith(".pt"):
            eng = path[:-3] + ".engine"
            if os.path.isfile(eng):
                return eng, True
        return path, False

    def _load_yolo(path: str, label: str):
        """Load a YOLO model and run a warmup pass."""
        path, is_engine = _resolve_model_path(path)
        kind = "TensorRT" if is_engine else "PT"
        print(f"[YOLO] Loading {label}: {path} ({kind}) on {_device} …")
        m = YOLO(path)
        if not is_engine:
            m.model.float()
            for mod in m.model.modules():
                for nm, p in list(mod.named_parameters(recurse=False)):
                    if p.dtype != torch.float32:
                        setattr(mod, nm, torch.nn.Parameter(p.float(), requires_grad=p.requires_grad))
                for nm, b in list(mod.named_buffers(recurse=False)):
                    if b is not None and b.dtype != torch.float32:
                        mod.register_buffer(nm, b.float())
        dummy = np.zeros((INFER_IMGSZ, INFER_IMGSZ, 3), dtype=np.uint8)
        m.predict(dummy, device=_device, imgsz=INFER_IMGSZ, conf=CONF_INFER,
                  verbose=False, stream=False, half=False)
        print(f"[YOLO] {label} ready | classes={m.names}")
        return m

    _yolo_phone    = _load_yolo(PHONE_MODEL_PATH,    "phones")
    _yolo_pose     = _load_yolo(POSE_MODEL_PATH,     "pose")
    _yolo_headhand = _load_yolo(HEADHAND_MODEL_PATH, "headhand")

    # Build unified class name table
    _CLASS_NAMES = {}
    for _m in (_yolo_phone, _yolo_pose, _yolo_headhand):
        for _cls_id, _cls_name in _m.names.items():
            if _cls_name not in _CLASS_NAMES.values():
                _CLASS_NAMES[len(_CLASS_NAMES)] = _cls_name
    # Add classifier output labels
    for _cn in ("body-normal", "body-shift-sus"):
        if _cn not in _CLASS_NAMES.values():
            _CLASS_NAMES[len(_CLASS_NAMES)] = _cn

    # Load pose classifier (sklearn)
    import joblib as _joblib
    if os.path.isfile(POSE_CLASSIFIER_PATH):
        try:
            _clf_data       = _joblib.load(POSE_CLASSIFIER_PATH)
            _pose_clf       = _clf_data["pipe"]
            _pose_threshold = float(_clf_data.get("meta", {}).get("threshold", 0.5))
            print(f"[Pose] Classifier loaded | threshold={_pose_threshold:.2f}")
        except Exception as _ce:
            print(f"[Pose] Classifier load failed: {_ce}")
    else:
        print(f"[Pose] WARNING: pose_classifier.pkl not found at {POSE_CLASSIFIER_PATH}")

    _models_ready = True
    if _device == "cuda":
        print(f"[YOLO] CUDA device: {torch.cuda.get_device_name(0)}")
    print(f"[YOLO] All models ready | suspicious={SUSPICIOUS_CLASSES}")
    print(f"[YOLO] Tuning: every={INFER_EVERY}, queue={INFER_QUEUE_SIZE}, max_fps={INFER_MAX_FPS}, scale={INFER_FRAME_SCALE}")

except Exception as e:
    _model_error = str(e)
    print(f"[YOLO] Disabled: {_model_error}")

# ─── LOCAL CAMERA GRABBER ─────────────────────────────────────────────────────
# A webcam's OS buffer fills up when nobody is reading it continuously.
# Lazy reads (once per 33ms) return stale or black frames on most platforms.
# LocalCamGrabber runs a dedicated thread that drains the webcam at full speed
# and caches only the latest frame.  The HTTP stream reads from that cache.

class LocalCamGrabber:
    """
    Background frame-grabber for local/USB webcams.
    Continuously reads from a VideoCapture and stores the most recent frame.
    Thread-safe via a lock; the grab thread never sleeps between reads so the
    OS buffer never backs up.
    """
    def __init__(self, index: int = 0):
        self.index   = index
        self._cap    = None
        self._frame  = None
        self._ok     = False
        self._lock   = threading.Lock()
        self._alive  = False
        self._thread = None
        self._interval = (1.0 / LOCAL_GRAB_MAX_FPS) if LOCAL_GRAB_MAX_FPS > 0 else 0.0

    def start(self) -> bool:
        """Open the webcam and start the grab thread. Returns True if connected."""
        cap = cv2.VideoCapture(self.index)
        # Do NOT set CAP_PROP_BUFFERSIZE for local cams — causes black frames
        if LOCALCAM_WIDTH > 0 and LOCALCAM_HEIGHT > 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, LOCALCAM_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, LOCALCAM_HEIGHT)
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            print(f"[LocalCam] Resolution {w}x{h}")
        if not cap.isOpened():
            cap.release()
            return False
        # Drain warmup frames (auto-exposure / auto-WB settling)
        for _ in range(20):
            cap.read()
        self._cap   = cap
        self._alive = True
        self._thread = threading.Thread(target=self._grab_loop, daemon=True,
                                         name=f"local-cam-{self.index}")
        self._thread.start()
        print(f"[LocalCam] Grabber started for device {self.index}")
        return True

    def _grab_loop(self):
        """Tight read loop — never sleeps so the buffer never stagnates."""
        while self._alive:
            t0 = time.monotonic()
            ok, frame = self._cap.read()
            if ok:
                # Mirror horizontally (natural selfie orientation)
                frame = cv2.flip(frame, 1)
                with self._lock:
                    self._frame = frame
                    self._ok    = True
            else:
                with self._lock:
                    self._ok = False
                time.sleep(0.02)   # brief pause only on failure
            if self._interval > 0:
                wait = self._interval - (time.monotonic() - t0)
                if wait > 0:
                    time.sleep(wait)

    def get_frame(self):
        """Return (ok, frame) — frame is a BGR ndarray or None."""
        with self._lock:
            if self._ok and self._frame is not None:
                return True, self._frame.copy()
            return False, None

    def is_opened(self) -> bool:
        return self._alive and self._cap is not None and self._cap.isOpened()

    def release(self):
        self._alive = False
        if self._cap:
            self._cap.release()
            self._cap = None


class RtspCamGrabber:
    """
    Background frame-grabber for RTSP sources.
    Uses grab/retrieve to aggressively drain decoder/network buffers and keep
    only the newest frame, preventing stale-frame latency accumulation.
    """
    def __init__(self, cap: cv2.VideoCapture, camera_id: str):
        self.camera_id = camera_id
        self._cap = cap
        self._frame = None
        self._ok = False
        self._lock = threading.Lock()
        self._alive = False
        self._thread = None

    def start(self) -> bool:
        if self._cap is None or not self._cap.isOpened():
            return False
        self._alive = True
        self._thread = threading.Thread(
            target=self._grab_loop, daemon=True, name=f"rtsp-grab-{self.camera_id}"
        )
        self._thread.start()
        print(f"[RTSP:{self.camera_id}] Grabber started")
        return True

    def _grab_loop(self):
        while self._alive:
            cap = self._cap
            if cap is None or not cap.isOpened():
                with self._lock:
                    self._ok = False
                time.sleep(0.02)
                continue

            # Drain quickly; if one packet/frame is bad, keep trying.
            if not cap.grab():
                with self._lock:
                    self._ok = False
                time.sleep(0.005)
                continue

            ok, frame = cap.retrieve()
            if ok and frame is not None:
                with self._lock:
                    self._frame = frame
                    self._ok = True
            else:
                with self._lock:
                    self._ok = False
                time.sleep(0.005)

    def get_frame(self):
        with self._lock:
            if self._ok and self._frame is not None:
                return True, self._frame.copy()
            return False, None

    def is_opened(self) -> bool:
        return self._alive and self._cap is not None and self._cap.isOpened()

    def release(self):
        self._alive = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._cap:
            self._cap.release()
            self._cap = None


# Registry of active local-cam grabbers: camera_id -> LocalCamGrabber
_local_grabbers: dict[str, LocalCamGrabber] = {}


# ─── CAMERA REGISTRY ──────────────────────────────────────────────────────────────────────────
cameras_lock     = threading.Lock()
view_cam_lock    = threading.Lock()
cameras: dict    = {}
view_camera_id: str = ""

# ─── SESSION ──────────────────────────────────────────────────────────────────
session_lock         = threading.Lock()
active_session: dict = {}

# ─── INCIDENT QUEUE (for notifying camera_agent to save clips) ────────────────
# When log_incident fires, it pushes to this queue so /detections can return it
_incident_queue: dict = {}   # { camera_id: [{"label": str, "session_id": str}] }
_incident_queue_lock = threading.Lock()

# ─── LOCAL INCIDENT STORE (primary — Appwrite is async backup only) ──────────
# All incidents are written here immediately on the hot path.
# /incidents reads from here directly; Appwrite upload happens in a background
# thread so the UI never waits on the network.
_local_incidents: deque = deque(maxlen=2000)
_local_incidents_lock = threading.Lock()

# ─── SSE NOTIFICATION BUS ─────────────────────────────────────────────────────
# Each connected SSE client gets its own queue.  When an incident fires,
# _push_notification() puts a copy into every registered queue so the frontend
# receives it instantly without polling Appwrite.
_sse_clients: list = []          # list of queue.Queue instances
_sse_clients_lock = threading.Lock()

# ─── RECORDING STATE ──────────────────────────────────────────────────────────
# Per-camera recording states so multiple cameras can record concurrently.
recording_states: dict[str, dict] = {}
recording_lock = threading.Lock()

# ─── FFMPEG ───────────────────────────────────────────────────────────────────
def _find_ffmpeg():
    import shutil
    p = shutil.which("ffmpeg")
    if p: return p
    for path in ["/usr/bin/ffmpeg", "/usr/local/bin/ffmpeg",
                 r"C:\ffmpeg\bin\ffmpeg.exe", r"C:\Program Files\ffmpeg\bin\ffmpeg.exe"]:
        if os.path.isfile(path): return path
    return None

FFMPEG = _find_ffmpeg()
print(f"[Codec] ffmpeg={'found: ' + FFMPEG if FFMPEG else 'NOT FOUND — install it!'}")


class FfmpegWriter:
    """Pipes BGR frames → ffmpeg → H.264 MP4. Tries NVENC (GPU) first, falls back to libx264."""
    _QUEUE_MAX = 64

    def __init__(self, path, w, h, fps):
        if not FFMPEG: raise RuntimeError("ffmpeg not found")
        self._closed = False
        base_input = [FFMPEG, "-y",
                      "-f", "rawvideo", "-vcodec", "rawvideo",
                      "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps),
                      "-i", "pipe:0"]
        nvenc_cmd = base_input + [
            "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "26",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", path]
        cpu_cmd = base_input + [
            "-vcodec", "libx264", "-preset", "ultrafast", "-crf", "26",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", path]

        # Try NVENC first; if the process dies within 0.3 s the GPU is unavailable
        proc = subprocess.Popen(nvenc_cmd, stdin=subprocess.PIPE,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(0.3)
        if proc.poll() is None:
            self.proc = proc
            print(f"[FfmpegWriter] Using NVENC (GPU) encoder → {path}")
        else:
            proc = subprocess.Popen(cpu_cmd, stdin=subprocess.PIPE,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.proc = proc
            print(f"[FfmpegWriter] NVENC unavailable, using libx264 (CPU) → {path}")

        self._queue = queue.Queue(maxsize=self._QUEUE_MAX)
        self._write_thread = threading.Thread(target=self._write_loop, daemon=True)
        self._write_thread.start()

    def _write_loop(self):
        while True:
            data = self._queue.get()
            if data is None:
                break
            try:
                self.proc.stdin.write(data)
            except BrokenPipeError:
                pass

    def write(self, frame):
        if self._closed or not self.isOpened():
            return
        try:
            self._queue.put_nowait(frame.tobytes())
        except queue.Full:
            pass

    def release(self):
        self._closed = True
        try:
            self._queue.put(None)
        except Exception:
            pass
        self._write_thread.join(timeout=10)
        if self.proc:
            try: self.proc.stdin.close()
            except Exception: pass
            self.proc.wait(timeout=30); self.proc = None

    def isOpened(self): return self.proc is not None and self.proc.poll() is None


class Cv2Writer:
    def __init__(self, path, w, h, fps):
        self._w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    def write(self, f): self._w.write(f)
    def release(self):  self._w.release()
    def isOpened(self): return self._w.isOpened()


def _make_writer(path, w, h, fps):
    if FFMPEG:
        try:
            wr = FfmpegWriter(path, w, h, fps)
            if wr.isOpened(): return wr, "h264"
            wr.release()
        except Exception as e:
            print(f"[Codec] FfmpegWriter failed ({e}), falling back to mp4v")
    return Cv2Writer(path, w, h, fps), "mp4v"


def _transcode_to_h264(src_path: str, src_codec: str = ""):
    """
    Produce a browser-ready H.264 MP4 at <src>.browser.mp4.
    Strategy:
      - H.264 source  → fast container copy + faststart (nearly instant)
      - Other source  → try NVENC (GPU) first, fall back to libx264 (CPU)
    """
    if not FFMPEG or not os.path.isfile(src_path):
        return
    dst_path = src_path[:-4] + ".browser.mp4"
    tmp_path = dst_path + ".tmp"

    def _run(cmd):
        try:
            r = subprocess.run(cmd, capture_output=True, timeout=7200)
            return r.returncode == 0
        except Exception as exc:
            print(f"[Transcode] cmd error: {exc}")
            return False

    def _cleanup_tmp():
        if os.path.isfile(tmp_path):
            try: os.remove(tmp_path)
            except Exception: pass

    try:
        if src_codec == "h264":
            # NVENC already writes faststart-compatible H.264 — plain file copy is enough.
            print(f"[Transcode] H.264 source, copying directly to browser path: {src_path}")
            import shutil
            shutil.copy2(src_path, dst_path)
            print(f"[Transcode] Done (copy) → {dst_path}")
            return
        else:
            # Try NVIDIA NVENC (GPU) first
            print(f"[Transcode] Trying GPU (NVENC): {src_path}")
            gpu_cmd = [
                FFMPEG, "-y",
                "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
                "-i", src_path,
                "-c:v", "h264_nvenc", "-preset", "p2", "-tune", "hq", "-b:v", "5M",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                "-an", tmp_path,
            ]
            ok = _run(gpu_cmd)
            if not ok or not os.path.isfile(tmp_path) or os.path.getsize(tmp_path) < 4096:
                _cleanup_tmp()
                print(f"[Transcode] GPU failed, falling back to CPU: {src_path}")
                ok = _run([
                    FFMPEG, "-y", "-i", src_path,
                    "-c:v", "libx264", "-preset", "fast", "-crf", "23",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    "-an", tmp_path,
                ])

        if ok and os.path.isfile(tmp_path) and os.path.getsize(tmp_path) > 4096:
            os.replace(tmp_path, dst_path)
            print(f"[Transcode] Done → {dst_path}")
        else:
            print(f"[Transcode] Failed for {src_path}")
            _cleanup_tmp()
    except Exception as e:
        print(f"[Transcode] Unexpected error: {e}")
        _cleanup_tmp()


# ─── HELPERS ──────────────────────────────────────────────────────────────────
def _session_id() -> str:
    with session_lock: return active_session.get("session_id", "no_session")

def _student_id(track_id: int, det: dict) -> str:
    """Map a YOLO track_id to a stable student label for a specific camera."""
    m = det["student_id_map"]; n = det["next_student_num"]
    if track_id not in m: m[track_id] = n[0]; n[0] += 1
    return f"S{m[track_id]}"

def _reset_detection_for(cam_id: str):
    with cameras_lock: det = cameras.get(cam_id, {}).get("det")
    if det is None: return
    with det["lock"]:
        det["student_id_map"].clear(); det["next_student_num"][0] = 1
        det["per_student"].clear();   det["last_dets"] = []
        det["frame_buffer"].clear()
    print(f"[Detection] State reset for {cam_id}")

def _reset_all_detection():
    with cameras_lock: cids = list(cameras.keys())
    for cid in cids: _reset_detection_for(cid)
    print("[Detection] All states reset")

def _make_cam_det_state() -> dict:
    """Create a fresh per-camera detection state dict."""
    return {
        "student_id_map":    {},
        "next_student_num":  [1],
        "per_student":       {},
        "last_dets":         [],
        "lock":              threading.Lock(),
        "frame_buffer":      deque(maxlen=300),   # kept for overlay rendering only
        "latest_frame":      b"",
        "latest_frame_lock": threading.Lock(),
        "thread_alive":      False,
        "infer_pending":     False,
        "last_infer_ts":     0.0,
    }

def _conf_color(label: str, conf: float) -> tuple:
    """Blue for person, green for normal, orange→red for suspicious scaled by confidence."""
    if label in PERSON_CLASSES:
        return (200, 120, 0)   # blue-ish (BGR) for person detections
    if label not in SUSPICIOUS_CLASSES:
        return (0, 200, 0)
    # Gradient: yellow-orange (low conf) → red (high conf)
    # Lower bound anchored at CONF_INFER (0.35) to avoid div-by-zero when
    # CONF_SUSTAINED == 0.6 (the old hardcoded 0.6 boundary caused 0/0).
    low, mid, high = CONF_INFER, 0.6, 1.0
    if conf < mid:
        span = mid - low
        t = (conf - low) / span if span > 0 else 1.0
        g = int(255 * (1 - t))          # green channel fades out → orange
        return (0, max(g, 0), 255)
    span = high - mid
    t = (conf - mid) / span if span > 0 else 1.0
    g = int(255 * (1 - t))              # green drops further → red
    return (0, max(g, 0), 255)


# ─── APPWRITE LOGGING (local-first; Appwrite upload is async background task) ──
_missing_cols: set = set()


def _push_notification(incident: dict):
    """Broadcast a new incident to all connected SSE clients."""
    payload = "data: " + json.dumps(incident) + "\n\n"
    with _sse_clients_lock:
        dead = []
        for q in _sse_clients:
            try:
                q.put_nowait(payload)
            except Exception:
                dead.append(q)
        for q in dead:
            _sse_clients.remove(q)


def _appwrite_upload(rid: str, core: dict, opt: dict):
    """
    Upload a single incident to Appwrite in a background thread.

    Tier 1 — TablesDB.create_row  with full payload (core + session_id / timestamp_offset).
              If the schema is missing optional columns they are stripped and cached in
              _missing_cols so future calls skip them from the start.
    Tier 2 — TablesDB.create_row  with core-only payload.
    Tier 3 — Databases.create_document — the standard Appwrite Databases API.
              This is the proven working path on most self-hosted instances.

    Each tier is retried up to MAX_RETRIES times with exponential back-off before
    falling through to the next tier.  The local store is always written before
    this function is called so the incident is never lost.
    """
    global _missing_cols

    MAX_RETRIES  = 3
    BACKOFF_BASE = 1.5   # wait = BACKOFF_BASE ** attempt  -> 1.5 / 2.25 / 3.4 s

    def _retry(fn, label):
        """Call fn() up to MAX_RETRIES times; return True on success."""
        for attempt in range(MAX_RETRIES):
            try:
                fn()
                return True
            except Exception as e:
                suffix = (f" — retrying in {BACKOFF_BASE**attempt:.1f}s"
                          if attempt < MAX_RETRIES - 1 else "")
                print(f"[DB {label} attempt={attempt+1}/{MAX_RETRIES}] {e}{suffix}")
                if attempt < MAX_RETRIES - 1:
                    time.sleep(BACKOFF_BASE ** attempt)
        return False

    # ── Tier 1: TablesDB full payload ─────────────────────────────────────────
    if opt:
        payload = {**core, **opt}
        if _retry(lambda: tables_db.create_row(APPWRITE_DB, APPWRITE_TABLE, rid, payload),
                  "T1-full"):
            print(f"[DB ✓ T1] {core['student_id']} | {core['incident_type']} | id={rid[:8]}")
            return
        # Schema mismatch — strip all optional cols for this and future calls
        for col in ("session_id", "timestamp_offset"):
            _missing_cols.add(col)

    # ── Tier 2: TablesDB core-only ────────────────────────────────────────────
    if _retry(lambda: tables_db.create_row(APPWRITE_DB, APPWRITE_TABLE, rid, core),
              "T2-core"):
        print(f"[DB ✓ T2] {core['student_id']} | {core['incident_type']} | id={rid[:8]}")
        return

    # ── Tier 3: Databases.create_document (standard Appwrite Databases API) ───
    if _retry(lambda: Databases(client).create_document(
                  database_id=APPWRITE_DB, collection_id=APPWRITE_TABLE,
                  document_id=rid, data=core),
              "T3-document"):
        print(f"[DB ✓ T3] {core['student_id']} | {core['incident_type']} | id={rid[:8]}")
        return

    print(f"[DB ALL FAIL] {core['student_id']} | {core['incident_type']} | "
          f"id={rid[:8]} — stored locally only")


def log_incident(camera_id: str, incident_type: str, student_id: str, confidence: float):
    # Push to incident queue so /detections can notify camera_agent
    with _incident_queue_lock:
        q = _incident_queue.setdefault(camera_id, [])
        q.append({"label": incident_type, "session_id": _session_id()})
        if len(q) > 10:
            q.pop(0)

    # Calculate timestamp offset into the session recording
    with recording_lock:
        rec = recording_states.get(camera_id, {})
        rec_start = rec.get("rec_start_time", 0.0)
    offset = round(time.time() - rec_start, 1) if rec_start else 0.0

    rid        = ID.unique()
    sess       = _session_id()
    created_at = datetime.utcnow().isoformat() + "Z"

    incident_record = {
        "id":               rid,
        "incident_type":    incident_type,
        "camera_id":        camera_id,
        "student_id":       student_id,
        "confidence":       round(confidence, 4),
        "session_id":       sess,
        "timestamp_offset": offset,
        "status":           "UNREVIEWED",
        "created_at":       created_at,
    }

    # ── Step 1: write to local store immediately (zero-latency) ──────────────
    with _local_incidents_lock:
        _local_incidents.append(incident_record)

    # ── Step 2: push to SSE bus so the frontend gets it instantly ────────────
    _push_notification(incident_record)

    # ── Step 3: upload to Appwrite in the background (non-blocking) ──────────
    core = {
        "camera_id":     camera_id,
        "student_id":    student_id,
        "incident_type": incident_type,
        "confidence":    round(confidence, 4),
        "status":        "UNREVIEWED",
    }
    opt = {k: v for k, v in {
        "session_id":       sess,
        "timestamp_offset": offset,
    }.items() if k not in _missing_cols}

    threading.Thread(target=_appwrite_upload, args=(rid, core, opt),
                     daemon=True, name=f"appwrite-{rid[:8]}").start()

    return rid


# ─── RECORDING — continuous per-session, local disk only ─────────────────────
def _blank_record_state() -> dict:
    return {
        "is_recording":      False,
        "writer":            None,
        "filepath":          None,
        "filename":          None,
        "codec":             None,
        "rec_start_time":    0.0,   # wall-clock time when recording started
        "finalize_scheduled": False,
    }


def start_session_recording(cam_id: str):
    """
    Start a continuous session recording for cam_id.
    Called when POST /session fires. Records until stop_session_recording().
    File stays on local disk — never uploaded to Appwrite.
    """
    with recording_lock:
        state = recording_states.setdefault(cam_id, _blank_record_state())
        if state["is_recording"]:
            print(f"[REC:{cam_id}] Already recording, skipping start")
            return

    sess     = _session_id()
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_cam = cam_id.replace(" ", "_").replace("/", "-")
    fn       = f"{sess}__{ts}__{safe_cam}.mp4"
    fp       = os.path.join(RECORDINGS_DIR, fn)

    # Get frame dimensions from the latest frame if available
    w, h = 1280, 720
    with cameras_lock:
        det = cameras.get(cam_id, {}).get("det")
    if det:
        with det["latest_frame_lock"]:
            fb = det.get("latest_frame", b"")
        if fb:
            arr = np.frombuffer(fb, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None:
                h, w = img.shape[:2]

    wr, codec = _make_writer(fp, w, h, CAMERA_FPS)
    if not wr.isOpened():
        print(f"[REC:{cam_id}] Writer failed: {fp}")
        wr.release()
        return

    with recording_lock:
        state = recording_states.setdefault(cam_id, _blank_record_state())
        state["is_recording"]   = True
        state["writer"]         = wr
        state["filepath"]       = fp
        state["filename"]       = fn
        state["codec"]          = codec
        state["rec_start_time"] = time.time()
        state["finalize_scheduled"] = False

    print(f"[REC:{cam_id}] Session recording started -> {fp} [{codec}]")


def _finalize_recording_bg(cam_id: str, wr, fp: str, codec: str):
    """
    Background finalizer: flush the writer then kick off the browser transcode.
    Runs in its own daemon thread so stop_session_recording returns instantly.
    """
    if wr:
        try:
            wr.release()
        except Exception as e:
            print(f"[REC:{cam_id}] Release warning: {e}")

    if fp and os.path.exists(fp):
        sz = os.path.getsize(fp)
        print(f"[REC:{cam_id}] Recording finalised: {fp} ({sz//1024} KB)")
        if FFMPEG:
            print(f"[Transcode] Queuing post-session transcode for {cam_id}: {fp} (src={codec})")
            threading.Thread(target=_transcode_to_h264, args=(fp, codec), daemon=True).start()
    else:
        print(f"[REC:{cam_id}] Recording stopped (no file found)")


def stop_session_recording(cam_id: str):
    """
    Stop the continuous session recording for cam_id and return immediately.
    Writer flushing and transcoding happen in a background thread.
    """
    with recording_lock:
        state = recording_states.get(cam_id)
        if not state:
            return
        wr    = state.get("writer")
        fp    = state.get("filepath")
        codec = state.get("codec", "")
        recording_states[cam_id] = _blank_record_state()

    threading.Thread(target=_finalize_recording_bg,
                     args=(cam_id, wr, fp, codec), daemon=True).start()


def _start_all_session_recordings():
    """Start recording on all currently connected cameras."""
    with cameras_lock:
        cam_ids = [cid for cid, c in cameras.items()
                   if c.get("status") == "CONNECTED"]
    for cid in cam_ids:
        threading.Thread(target=start_session_recording,
                         args=(cid,), daemon=True).start()


def _stop_all_session_recordings():
    """Stop recording on all cameras."""
    with cameras_lock:
        cam_ids = list(cameras.keys())
    for cid in cam_ids:
        threading.Thread(target=stop_session_recording,
                         args=(cid,), daemon=True).start()


# ─── ROBOFLOW PARSE ───────────────────────────────────────────────────────────
def _parse_roboflow_results(raw_preds: list, det: dict) -> list:
    """
    Parse flat prediction dicts into the detection format used by alerts, draw, recording.
    raw_preds: [{"bbox": [x,y,w,h], "label": str, "conf": float, "model": str}, ...]

    Student ID assignment:
      1. Person boxes (yolo11s-pose) are sorted left-to-right and assigned S1, S2, S3 …
         These are the ground-truth student anchors.
      2. Every other detection (suspicious/normal) is matched to the person box it
         overlaps most (by IoD).  It inherits that person's student ID.
      3. Detections that don't overlap any person box get a temporary SX id and
         are flagged so alert logic can still gate them out.
    """
    if not raw_preds:
        return []

    def _to_xyxy(p):
        x, y, w, h = p["bbox"]
        return int(x - w / 2), int(y - h / 2), int(x + w / 2), int(y + h / 2)

    # ── Step 1: split predictions by category ─────────────────────────────────
    person_preds = [p for p in raw_preds if p["label"] in PERSON_CLASSES]
    other_preds  = [p for p in raw_preds if p["label"] not in PERSON_CLASSES]

    # ── Step 2: assign stable student IDs to person boxes (left-to-right) ─────
    person_preds_sorted = sorted(person_preds, key=lambda p: p["bbox"][0])
    person_entries = []   # list of (x1, y1, x2, y2, sid, conf)
    for i, p in enumerate(person_preds_sorted):
        x1, y1, x2, y2 = _to_xyxy(p)
        tid = i + 1
        sid = _student_id(tid, det)
        person_entries.append((x1, y1, x2, y2, sid, p["conf"]))

    # ── Step 3: match each non-person detection to the best-overlapping person ─
    def _best_person_sid(x1, y1, x2, y2) -> str | None:
        """Return the student ID of the most-overlapping person box, or None."""
        best_sid   = None
        best_ratio = 0.0
        d_area = max(1, (x2 - x1) * (y2 - y1))
        for px1, py1, px2, py2, psid, _ in person_entries:
            ix1 = max(x1, px1); iy1 = max(y1, py1)
            ix2 = min(x2, px2); iy2 = min(y2, py2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            ratio = inter / d_area
            if ratio > best_ratio:
                best_ratio = ratio
                best_sid   = psid
        return best_sid if best_ratio >= 0.05 else None

    # ── Step 4: build final detection list ────────────────────────────────────
    dets = []

    # Person detections first
    for x1, y1, x2, y2, sid, conf in person_entries:
        dets.append({
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "label": "person", "conf": conf,
            "student_id": sid,
            "color": _conf_color("person", conf),
            "suspicious": False,
            "is_person": True,
            "model": "persons",
            "no_person_anchor": False,
        })

    # Non-person detections — inherit student ID from overlapping person box
    for p in other_preds:
        x1, y1, x2, y2 = _to_xyxy(p)
        label = p["label"]
        conf  = p["conf"]
        susp  = label in SUSPICIOUS_CLASSES
        sid   = _best_person_sid(x1, y1, x2, y2)
        no_anchor = sid is None
        if no_anchor:
            sid = "SX"   # unanchored — alert logic will gate these out
        dets.append({
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "label": label, "conf": conf,
            "student_id": sid,
            "color": _conf_color(label, conf),
            "suspicious": susp and conf >= CONF_INFER and not no_anchor,
            "is_person": False,
            "model": p.get("model", ""),
            "no_person_anchor": no_anchor,
        })

    return dets


# ─── INFERENCE QUEUE (GPU WORKER) ────────────────────────────────────────────
infer_queue: "queue.Queue[tuple[str, np.ndarray]]" = queue.Queue(maxsize=INFER_QUEUE_SIZE)
_infer_worker_started = False
_infer_worker_lock = threading.Lock()


def _enqueue_inference(cam_id: str, frame: np.ndarray):
    """
    Submit newest frame for inference if there is no pending job for this camera.
    Drops work under pressure to keep latency low.
    """
    with cameras_lock:
        det = cameras.get(cam_id, {}).get("det")
    if not det:
        return

    now = time.monotonic()
    min_interval = 1.0 / INFER_MAX_FPS
    with det["lock"]:
        if det["infer_pending"]:
            return
        if (now - det["last_infer_ts"]) < min_interval:
            return
        det["infer_pending"] = True
        det["last_infer_ts"] = now

    infer_frame = frame
    if INFER_FRAME_SCALE < 1.0:
        try:
            infer_frame = cv2.resize(
                frame,
                None,
                fx=INFER_FRAME_SCALE,
                fy=INFER_FRAME_SCALE,
                interpolation=cv2.INTER_AREA,
            )
        except Exception:
            infer_frame = frame

    try:
        infer_queue.put_nowait((cam_id, infer_frame.copy()))
    except queue.Full:
        with det["lock"]:
            det["infer_pending"] = False


# ── Pose feature extractor — mirrors pose_trainer_v2.ipynb exactly ───────────
def _extract_pose_features(keypoints: list, confs: list,
                            min_conf: float = 0.4) -> "np.ndarray":
    """18-element torso+arm+hip+knee feature vector for body-shift classification."""
    kp = np.array(keypoints, dtype=float)
    cf = np.array(confs, dtype=float)
    L_SH, R_SH   = 5,  6
    L_EL, R_EL   = 7,  8
    L_WR, R_WR   = 9,  10
    L_HP, R_HP   = 11, 12
    L_KN, R_KN   = 13, 14
    def ok(i): return i < len(cf) and cf[i] >= min_conf
    def pt(i): return kp[i].copy() if i < len(kp) else np.zeros(2)
    feats = np.zeros(18, dtype=float)
    if not (ok(L_SH) and ok(R_SH)): return feats
    l_sh = pt(L_SH); r_sh = pt(R_SH)
    sh_mid   = (l_sh + r_sh) / 2
    sh_width = np.linalg.norm(r_sh - l_sh) + 1e-6
    sh_vec   = r_sh - l_sh
    feats[0] = np.degrees(np.arctan2(sh_vec[1], sh_vec[0]))
    feats[1] = abs(feats[0])
    if ok(L_EL) and ok(R_EL):
        l_el = pt(L_EL); r_el = pt(R_EL); el_mid = (l_el + r_el) / 2
        feats[2] = (el_mid[0] - sh_mid[0]) / sh_width
        feats[3] = (el_mid[1] - sh_mid[1]) / sh_width
        feats[4] = np.linalg.norm(r_el - l_el) / sh_width
        feats[5] = (l_el[1] - r_el[1]) / sh_width
        feats[6] = (l_el[0] - sh_mid[0]) / sh_width
        feats[7] = (r_el[0] - sh_mid[0]) / sh_width
    if ok(L_WR) and ok(R_WR):
        l_wr = pt(L_WR); r_wr = pt(R_WR); wr_mid = (l_wr + r_wr) / 2
        feats[8]  = (wr_mid[0] - sh_mid[0]) / sh_width
        feats[9]  = (wr_mid[1] - sh_mid[1]) / sh_width
        feats[10] = np.linalg.norm(l_wr - sh_mid) / sh_width
        feats[11] = np.linalg.norm(r_wr - sh_mid) / sh_width
    if ok(L_HP) and ok(R_HP):
        l_hp = pt(L_HP); r_hp = pt(R_HP); hp_mid = (l_hp + r_hp) / 2
        hp_vec    = r_hp - l_hp
        feats[12] = np.degrees(np.arctan2(hp_vec[1], hp_vec[0]))
        feats[13] = (hp_mid[0] - sh_mid[0]) / sh_width
        feats[14] = (l_hp[0] - sh_mid[0]) / sh_width
        feats[15] = (r_hp[0] - sh_mid[0]) / sh_width
    if ok(L_KN) and ok(R_KN):
        l_kn = pt(L_KN); r_kn = pt(R_KN); kn_mid = (l_kn + r_kn) / 2
        if ok(L_HP) and ok(R_HP):
            hp_mid    = (pt(L_HP) + pt(R_HP)) / 2
            feats[16] = (kn_mid[0] - hp_mid[0]) / sh_width
        feats[17] = (l_kn[1] - r_kn[1]) / sh_width
    return feats


def _inference_worker_loop():
    print("[Infer] Worker started (PHONE[n] + POSE[n] + HEADHAND[n] — 3 nano models)")
    _hh_cycle = 0   # stagger headhand: run every other frame to halve its load
    while True:
        cam_id, frame = infer_queue.get()
        _hh_cycle += 1
        try:
            if not _models_ready or torch is None:
                with cameras_lock:
                    det = cameras.get(cam_id, {}).get("det")
                if det:
                    with det["lock"]:
                        det["last_dets"]    = []
                        det["infer_pending"] = False
                continue

            raw_preds: list = []

            with torch.inference_mode():
                # ── Phone model ───────────────────────────────────────────────
                res_phone = _yolo_phone.predict(
                    frame, device=_device, imgsz=INFER_IMGSZ,
                    conf=CONF_INFER, half=_half, verbose=False, stream=False,
                )
                for box in (res_phone[0].boxes or []):
                    raw_preds.append({
                        "bbox":  list(map(float, [
                            (box.xyxy[0][0] + box.xyxy[0][2]) / 2,
                            (box.xyxy[0][1] + box.xyxy[0][3]) / 2,
                            box.xyxy[0][2] - box.xyxy[0][0],
                            box.xyxy[0][3] - box.xyxy[0][1],
                        ])),
                        "label": _yolo_phone.names[int(box.cls[0])],
                        "conf":  float(box.conf[0]),
                        "model": "phones",
                    })

                # ── Pose model — person detection + skeleton + body-shift ──
                res_pose = _yolo_pose.predict(
                    frame, device=_device, imgsz=INFER_IMGSZ,
                    conf=CONF_INFER, half=_half, verbose=False, stream=False,
                )
                for idx, box in enumerate(res_pose[0].boxes or []):
                    cx = float((box.xyxy[0][0] + box.xyxy[0][2]) / 2)
                    cy = float((box.xyxy[0][1] + box.xyxy[0][3]) / 2)
                    bw = float(box.xyxy[0][2] - box.xyxy[0][0])
                    bh = float(box.xyxy[0][3] - box.xyxy[0][1])
                    person_conf = float(box.conf[0])

                    # Extract keypoints for body-shift classifier only (not drawn)
                    kpts, kconfs = [], []
                    if res_pose[0].keypoints is not None:
                        kpts   = res_pose[0].keypoints.xy[idx].tolist()
                        kconfs = (res_pose[0].keypoints.conf[idx].tolist()
                                  if res_pose[0].keypoints.conf is not None
                                  else [0.0] * len(kpts))

                    # Emit person detection for student anchoring
                    raw_preds.append({
                        "bbox":  [cx, cy, bw, bh],
                        "label": "person",
                        "conf":  person_conf,
                        "model": "persons",
                    })

                    # Body-shift classification — runs inline, keypoints not stored
                    if _pose_clf is not None and kpts:
                        try:
                            feats    = _extract_pose_features(kpts, kconfs)
                            prob_sus = float(_pose_clf.predict_proba([feats])[0][1])
                            label    = ("body-shift-sus"
                                        if prob_sus >= _pose_threshold
                                        else "body-normal")
                            if DETECT_NORMAL or label == "body-shift-sus":
                                raw_preds.append({
                                    "bbox":  [cx, cy, bw, bh],
                                    "label": label,
                                    "conf":  prob_sus if label == "body-shift-sus"
                                             else 1.0 - prob_sus,
                                    "model": "pose",
                                })
                        except Exception as _pe:
                            print(f"[Pose][{cam_id}] Classify error: {_pe}")

                # ── Head/Hand model — runs every 2nd cycle to reduce load ──
                if _yolo_headhand is not None:
                    res_hh = _yolo_headhand.predict(
                        frame, device=_device, imgsz=INFER_IMGSZ,
                        conf=CONF_INFER, half=_half, verbose=False, stream=False,
                    )
                    for box in (res_hh[0].boxes or []):
                        label = _yolo_headhand.names[int(box.cls[0])]
                        if not DETECT_NORMAL and label in _NORMAL_CLASSES_ALL:
                            continue
                        raw_preds.append({
                            "bbox":  list(map(float, [
                                (box.xyxy[0][0] + box.xyxy[0][2]) / 2,
                                (box.xyxy[0][1] + box.xyxy[0][3]) / 2,
                                box.xyxy[0][2] - box.xyxy[0][0],
                                box.xyxy[0][3] - box.xyxy[0][1],
                            ])),
                            "label": label,
                            "conf":  float(box.conf[0]),
                            "model": "headhand",
                        })

                # NOTE: yolo11n removed — yolo11s-pose already provides
                # person boxes above, used directly for student anchoring.

            with cameras_lock:
                det = cameras.get(cam_id, {}).get("det")
            if det:
                # Scale bboxes back to full-res coordinates if frame was downscaled
                if INFER_FRAME_SCALE < 1.0:
                    scale_inv = 1.0 / INFER_FRAME_SCALE
                    for p in raw_preds:
                        cx, cy, bw, bh = p["bbox"]
                        p["bbox"] = [cx * scale_inv, cy * scale_inv,
                                     bw * scale_inv, bh * scale_inv]
                parsed = _parse_roboflow_results(raw_preds, det)
                with det["lock"]:
                    det["last_dets"]    = parsed
                    det["infer_pending"] = False

        except Exception as e:
            print(f"[Infer][{cam_id}] Error: {e}")
            with cameras_lock:
                det = cameras.get(cam_id, {}).get("det")
            if det:
                with det["lock"]:
                    det["infer_pending"] = False
        finally:
            infer_queue.task_done()


def _start_inference_worker():
    global _infer_worker_started
    with _infer_worker_lock:
        if _infer_worker_started:
            return
        if not _models_ready:
            print("[Infer] Worker not started: models not ready")
            return
        threading.Thread(target=_inference_worker_loop, daemon=True, name="infer-worker").start()
        _infer_worker_started = True


# ─── ALERT LOGIC ──────────────────────────────────────────────────────────────
def _process_alerts(cam_id: str, dets: list, frame: np.ndarray, now: float, det: dict):
    """
    Two-tier incident detection per student per class.
    Tier A: conf >= CONF_IMMEDIATE  → fire immediately (one frame is enough)
    Tier B: conf >= CONF_SUSTAINED  → fire after SUSTAINED_SECONDS of continuous detection
    Both are subject to per-(student, class) COOLDOWN_SECONDS.

    Person context: suspicious/phone detections are validated against nearby person
    detections — reduces false positives from empty seats or background noise.
    """
    triggered = []
    per_student  = det["per_student"]
    frame_buffer = det["frame_buffer"]

    # Collect person bboxes from yolo11s-pose this frame.
    # Suspicious behaviour is ONLY processed when at least one student box
    # is confirmed.  No person box → no alerts, no timer progress.
    person_boxes = [
        (d["x1"], d["y1"], d["x2"], d["y2"])
        for d in dets if d.get("is_person")
    ]

    if not person_boxes:
        # No student confirmed this frame — reset all sustained timers so
        # detections don't accumulate across frames where nobody is visible.
        with det["lock"]:
            for sid_state in per_student.values():
                for st in sid_state.values():
                    st["start"]     = None
                    st["peak_conf"] = 0.0
            timer_snap = {
                sid: {lbl: dict(st) for lbl, st in classes.items()}
                for sid, classes in per_student.items()
            }
        return timer_snap

    # Build {student_id: {label: peak_conf}} from detections already anchored to
    # a person box by _parse_roboflow_results.  Unanchored (SX) are already
    # marked suspicious=False so they won't appear here.
    susp_now: dict = {}
    for d in dets:
        if not d["suspicious"]: continue
        sid, lbl, conf = d["student_id"], d["label"], d["conf"]
        susp_now.setdefault(sid, {})[lbl] = max(
            susp_now.get(sid, {}).get(lbl, 0.0), conf
        )

    with det["lock"]:
        # Clear students no longer suspicious
        for sid in list(per_student):
            for lbl in list(per_student[sid]):
                if sid not in susp_now or lbl not in susp_now[sid]:
                    per_student[sid][lbl]["start"] = None
                    per_student[sid][lbl]["peak_conf"] = 0.0

        # Process active suspicious detections
        for sid, class_confs in susp_now.items():
            per_student.setdefault(sid, {})
            for lbl, conf in class_confs.items():
                st = per_student[sid].setdefault(
                    lbl, {"start": None, "last_log": 0.0, "peak_conf": 0.0, "incident_count": 0}
                )
                # Update peak confidence
                st["peak_conf"] = max(st["peak_conf"], conf)

                # Use body threshold for pose and headhand suspicious classes
                body_class = lbl in {
                    "body-shift-sus",
                    "Hand-Suspiciousrotation",
                    "Head-Suspiciousrotation",
                }
                imm_thresh = CONF_IMMEDIATE_BODY if body_class else CONF_IMMEDIATE

                at_cap = (MAX_INCIDENTS_PER_CLASS > 0 and
                          st["incident_count"] >= MAX_INCIDENTS_PER_CLASS)

                # --- Tier A: immediate high-confidence ---
                if (conf >= imm_thresh and
                        (now - st["last_log"]) >= COOLDOWN_SECONDS):
                    if not at_cap:
                        st["last_log"] = now
                        st["start"]    = None
                        peak           = st["peak_conf"]
                        st["peak_conf"] = 0.0
                        st["incident_count"] += 1
                        triggered.append((sid, lbl, peak, "IMMEDIATE"))
                    continue

                # --- Tier B: sustained ---
                sust_thresh = CONF_SUSTAINED_BODY if body_class else CONF_SUSTAINED
                if conf >= sust_thresh:
                    if st["start"] is None:
                        st["start"] = now
                    elapsed = now - st["start"]
                    if (elapsed >= SUSTAINED_SECONDS and
                            (now - st["last_log"]) >= COOLDOWN_SECONDS):
                        if not at_cap:
                            st["last_log"] = now
                            st["start"]    = None
                            peak           = st["peak_conf"]
                            st["peak_conf"] = 0.0
                            st["incident_count"] += 1
                            triggered.append((sid, lbl, peak, "SUSTAINED"))
                else:
                    # Below sustained threshold — reset timer so only high-conf
                    # frames count toward the sustained window.
                    st["start"] = None

        # Snapshot of timer state for overlay rendering (still under lock)
        timer_snap = {
            sid: {lbl: dict(st) for lbl, st in classes.items()}
            for sid, classes in per_student.items()
        }

    # Fire incidents outside the lock — log to Appwrite with timestamp only
    for sid, lbl, peak_conf, tier in triggered:
        print(f"[Alert:{cam_id}] {tier} | {sid} | {lbl} | conf={peak_conf:.2f}")
        threading.Thread(target=log_incident,
                         args=(cam_id, lbl, sid, peak_conf), daemon=True).start()

    return timer_snap


# ─── DRAW OVERLAY ─────────────────────────────────────────────────────────────
def _draw(frame: np.ndarray, dets: list, timer_snap: dict, now: float) -> np.ndarray:
    for d in dets:
        x1, y1, x2, y2 = d["x1"], d["y1"], d["x2"], d["y2"]
        sid, lbl, conf  = d["student_id"], d["label"], d["conf"]
        color           = d["color"]
        no_anchor       = d.get("no_person_anchor", False)

        # Unanchored detections drawn dim — suppressed from alerts
        draw_color = (80, 80, 80) if no_anchor else color
        thickness  = 1 if no_anchor else 2

        cv2.rectangle(frame, (x1, y1), (x2, y2), draw_color, thickness)
        tag = f"{sid} | {lbl} {conf:.2f}" + (" [?]" if no_anchor else "")
        cv2.putText(frame, tag, (x1, max(y1 - 8, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, draw_color, 2)

        if d["suspicious"] and not no_anchor:
            classes = timer_snap.get(sid, {})
            st      = classes.get(lbl, {})
            start   = st.get("start")
            if start is not None:
                elapsed = now - start
                fill    = min(elapsed / SUSTAINED_SECONDS, 1.0)
                bw      = x2 - x1
                by      = max(y1 - 20, 14)
                cv2.rectangle(frame, (x1, by), (x2, by + 5), (40, 40, 40), -1)
                cv2.rectangle(frame, (x1, by), (x1 + int(bw * fill), by + 5), (0, 0, 255), -1)
                remain = max(0.0, SUSTAINED_SECONDS - elapsed)
                cv2.putText(frame, f"{remain:.1f}s", (x1, by - 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)
    return frame


# ─── PER-CAMERA DETECTION LOOP ─────────────────────────────────────────────────────────────
# Each camera gets its own detection thread, YOLO state, and latest_frame.

def _camera_detection_loop(cam_id: str):
    print(f"[Detection:{cam_id}] Thread started")
    frame_counter = 0
    fail_streak   = 0
    MAX_FAIL_STREAK = 20
    interval = (1.0 / CAMERA_FPS) if CAMERA_FPS > 0 else 0.0

    with cameras_lock: det = cameras.get(cam_id, {}).get("det")
    if det is None: print(f"[Detection:{cam_id}] No det state"); return
    det["thread_alive"] = True

    while det["thread_alive"]:
        t0 = time.monotonic()
        with cameras_lock:
            cam_entry = cameras.get(cam_id, {})
            cap      = cam_entry.get("cap")
            grabber  = cam_entry.get("grabber")
            cam_type = cam_entry.get("type", "")
            url      = cam_entry.get("url", "")

        if grabber is not None:
            ok, frame = grabber.get_frame()
            if not ok or frame is None:
                fail_streak += 1
                if cam_type == "rtsp" and fail_streak >= MAX_FAIL_STREAK and url.startswith("rtsp://"):
                    print(f"[Detection:{cam_id}] RTSP grabber stalled, reconnecting…")
                    new_cap = _open_rtsp_cap(url)  # open outside lock
                    if new_cap.isOpened():
                        new_grabber = RtspCamGrabber(cap=new_cap, camera_id=cam_id)
                        if new_grabber.start():
                            with cameras_lock:
                                old_grabber = cameras.get(cam_id, {}).get("grabber")
                                cameras[cam_id]["grabber"] = new_grabber
                                cameras[cam_id]["cap"] = None
                                cameras[cam_id]["status"] = "CONNECTED"
                            if old_grabber:
                                old_grabber.release()
                            print(f"[Detection:{cam_id}] Reconnected (grabber)")
                        else:
                            new_cap.release()
                            with cameras_lock:
                                if cam_id in cameras:
                                    cameras[cam_id]["status"] = "ERROR"
                    else:
                        new_cap.release()
                        with cameras_lock:
                            if cam_id in cameras:
                                cameras[cam_id]["status"] = "ERROR"
                    fail_streak = 0
                time.sleep(0.05)
                continue
        elif cap is not None and cap.isOpened():
            ok, frame = cap.read()
        else:
            ok, frame = False, None

        if not ok or frame is None:
            if grabber is None:
                fail_streak += 1
                if fail_streak >= MAX_FAIL_STREAK:
                    if url.startswith("rtsp://"):
                        print(f"[Detection:{cam_id}] Reconnecting…")
                        new_cap = _open_rtsp_cap(url)   # low-latency open, outside lock
                        if new_cap.isOpened():
                            with cameras_lock:
                                old_cap = cameras[cam_id].get("cap")
                                if old_cap: old_cap.release()
                                cameras[cam_id]["cap"]    = new_cap
                                cameras[cam_id]["status"] = "CONNECTED"
                            print(f"[Detection:{cam_id}] Reconnected")
                        else:
                            new_cap.release()
                            with cameras_lock: cameras[cam_id]["status"] = "ERROR"
                    fail_streak = 0
            time.sleep(0.05); continue

        fail_streak   = 0
        frame_counter += 1
        now = time.time()

        if frame_counter % INFER_EVERY == 0:
            _enqueue_inference(cam_id, frame)

        with det["lock"]: dets = list(det["last_dets"])
        timer_snap = _process_alerts(cam_id, dets, frame, now, det)
        annotated  = _draw(frame.copy(), dets, timer_snap, now)

        det["frame_buffer"].append(annotated.copy())

        # ── Continuous session recording — write every frame ──────────────────
        with recording_lock:
            rec = recording_states.get(cam_id)
            is_rec  = rec and rec.get("is_recording") and rec.get("writer")
            rec_ref = rec  # keep reference outside lock for OSD

        if is_rec:
            try:
                rec["writer"].write(annotated)
            except Exception as _re:
                print(f"[REC:{cam_id}] Write error: {_re}")

        # OSD — show REC indicator and elapsed time
        if rec_ref and rec_ref.get("is_recording"):
            elapsed = max(0.0, now - rec_ref.get("rec_start_time", now))
            mins    = int(elapsed) // 60
            secs    = int(elapsed) % 60
            cv2.circle(annotated, (annotated.shape[1] - 28, 22), 9, (0, 0, 255), -1)
            cv2.putText(annotated, f"REC {mins:02d}:{secs:02d}",
                        (annotated.shape[1] - 130, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 255), 1)

        ret, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, STREAM_JPEG_QUALITY])
        if ret:
            with det["latest_frame_lock"]: det["latest_frame"] = buf.tobytes()

        if interval > 0:
            wait = interval - (time.monotonic() - t0)
            if wait > 0:
                time.sleep(wait)

    print(f"[Detection:{cam_id}] Thread stopped")


def _start_detection_thread(cam_id: str):
    """Spawn a detection thread for cam_id if not already running."""
    with cameras_lock: det = cameras.get(cam_id, {}).get("det")
    if det is None or det.get("thread_alive"): return
    t = threading.Thread(target=_camera_detection_loop, args=(cam_id,),
                         daemon=True, name=f"det-{cam_id}")
    t.start()


def _ensure_detection_running(cam_id: str) -> bool:
    """
    Ensure detection is active for cam_id.
    Returns True when camera exists and is connected.
    """
    with cameras_lock:
        cam = cameras.get(cam_id)
        if not cam or cam.get("status") != "CONNECTED":
            return False
        det = cam.get("det")
        alive = bool(det and det.get("thread_alive"))
    if not alive:
        _start_detection_thread(cam_id)
    return True


_start_inference_worker()


# ─── CAMERA HELPERS ───────────────────────────────────────────────────────────
# _get_view_cap removed — per-camera annotated streams now used

def _open_rtsp_cap(url: str) -> cv2.VideoCapture:
    """
    Open an RTSP stream with low-latency settings.
    MUST be called outside cameras_lock — RTSP negotiation can block for seconds.
    - Forces TCP transport (reliable on LANs, no UDP packet reordering delay)
    - Disables RTSP reorder queue so frames are delivered immediately
    - Short probesize/analyzeduration so ffmpeg stops analysing the stream fast
    - Flushes buffered frames accumulated during negotiation so we start live
    """
    def _open_with_transport(transport: str) -> cv2.VideoCapture:
        # Set options per attempt; don't use setdefault so fallback can change transport.
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            f"rtsp_transport;{transport}|reorder_queue_size;0|buffer_size;65536"
            "|max_delay;0|analyzeduration;1000000|probesize;1000000"
        )
        c = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        c.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if RTSP_WIDTH > 0 and RTSP_HEIGHT > 0:
            c.set(cv2.CAP_PROP_FRAME_WIDTH, RTSP_WIDTH)
            c.set(cv2.CAP_PROP_FRAME_HEIGHT, RTSP_HEIGHT)
        return c

    preferred = RTSP_TRANSPORT if RTSP_TRANSPORT in {"udp", "tcp"} else "udp"
    fallback = "tcp" if preferred == "udp" else "udp"

    # auto: try UDP first for latency, then TCP for reliability fallback.
    transports = [preferred]
    if RTSP_TRANSPORT == "auto":
        transports = ["udp", "tcp"]
    else:
        transports.append(fallback)

    last_cap = None
    for t in transports:
        print(f"[RTSP] Opening {url} via {t.upper()} …")
        cap = _open_with_transport(t)
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            print(f"[RTSP] Connected via {t.upper()} | resolution {w}x{h}")
            for _ in range(5):   # flush frames buffered during negotiation
                cap.grab()
            return cap
        if last_cap is not None:
            last_cap.release()
        last_cap = cap
        print(f"[RTSP] {t.upper()} failed, trying fallback…")

    # Return last failed cap for existing caller logic.
    return last_cap if last_cap is not None else cv2.VideoCapture()


def _register_rtsp(ip: str, url: str, camera_id: str | None = None) -> str:
    # Deduplicate and allocate ID while holding the lock (fast, no I/O)
    with cameras_lock:
        for c in cameras.values():
            if c.get("url") == url: return c["camera_id"]
        if camera_id is None:
            n = sum(1 for c in cameras.values() if c["type"] == "rtsp")
            camera_id = f"rtsp_cam_{n + 1:02d}"
        # Register as CONNECTING immediately so the UI shows progress
        cameras[camera_id] = {
            "camera_id": camera_id, "type": "rtsp", "url": url,
            "ip": ip, "cap": None, "grabber": None,
            "status": "CONNECTING", "viewing": True,
            "det": _make_cam_det_state(),
        }
        cid_return = camera_id

    # Open OUTSIDE the lock — RTSP negotiation can take several seconds
    print(f"[RTSP] Connecting {cid_return} -> {url}")
    cap = _open_rtsp_cap(url)
    status = "CONNECTED" if cap.isOpened() else "ERROR"
    rtsp_grabber = None
    if status == "CONNECTED":
        rtsp_grabber = RtspCamGrabber(cap=cap, camera_id=cid_return)
        if not rtsp_grabber.start():
            status = "ERROR"
            rtsp_grabber = None
    if status != "CONNECTED":
        try:
            cap.release()
        except Exception:
            pass

    with cameras_lock:
        if cid_return in cameras:
            cameras[cid_return]["cap"] = None  # RTSP frames come from grabber
            cameras[cid_return]["grabber"] = rtsp_grabber
            cameras[cid_return]["status"] = status
    print(f"[RTSP] {status} {cid_return} -> {url}")

    global view_camera_id
    with view_cam_lock:
        if not view_camera_id and status == "CONNECTED":
            view_camera_id = cid_return
    if status == "CONNECTED":
        _start_detection_thread(cid_return)
        # If a session is already active when this camera connects, start recording
        with session_lock:
            has_session = bool(active_session.get("session_id"))
        if has_session:
            threading.Thread(target=start_session_recording,
                             args=(cid_return,), daemon=True).start()
    return cid_return


# ─── STREAM GENERATORS ────────────────────────────────────────────────────────
def _annotated_stream(cam_id: str):
    """
    Yields annotated MJPEG for a specific camera (YOLO overlay included).
    Sends a placeholder frame immediately so the browser <img> connects right
    away instead of hanging on an empty response.
    While the detection thread hasn't produced a frame yet, keeps re-sending
    the placeholder so the connection stays alive.
    """
    interval  = 1.0 / STREAM_FPS
    last_sent: bytes = b""

    # Placeholder sent while detection thread warms up
    ph_h = RTSP_HEIGHT if RTSP_HEIGHT > 0 else 480
    ph_w = RTSP_WIDTH if RTSP_WIDTH > 0 else 640
    ph = np.zeros((ph_h, ph_w, 3), dtype=np.uint8)
    if cam_id:
        cv2.putText(ph, "CONNECTING...", (140, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 80), 2)
    else:
        cv2.putText(ph, "NO CAMERA", (160, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    _, ph_buf = cv2.imencode(".jpg", ph, [cv2.IMWRITE_JPEG_QUALITY, 60])
    placeholder = ph_buf.tobytes()

    # Send placeholder immediately so the HTTP boundary is established
    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + placeholder + b"\r\n"

    while True:
        t0 = time.monotonic()
        with cameras_lock:
            det = cameras.get(cam_id, {}).get("det") if cam_id else None
        fb = b""
        if det:
            with det["latest_frame_lock"]: fb = det["latest_frame"]
        frame_to_send = fb if fb else placeholder
        if frame_to_send is not last_sent:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame_to_send + b"\r\n"
            last_sent = frame_to_send
        wait = interval - (time.monotonic() - t0)
        if wait > 0: time.sleep(wait)


def _raw_stream(cap: cv2.VideoCapture, mirror: bool = False):
    """Raw MJPEG from a VideoCapture cap — no inference overlay."""
    interval = 1.0 / STREAM_FPS
    while True:
        t0 = time.monotonic()
        ok, frame = cap.read()
        if not ok: time.sleep(0.05); continue
        if mirror: frame = cv2.flip(frame, 1)
        ret, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, STREAM_JPEG_QUALITY])
        if ret:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
        wait = interval - (time.monotonic() - t0)
        if wait > 0: time.sleep(wait)


# _local_cam_stream removed — grabber frames served via _annotated_stream

# ─── ROUTES ───────────────────────────────────────────────────────────────────
@app.get("/video_feed")
def video_feed(cam: str | None = FQuery(default=None)):
    """Annotated stream — cam= query param overrides server view_camera_id."""
    vcid = cam
    if not vcid:
        with view_cam_lock: vcid = view_camera_id
    if not vcid:
        with cameras_lock: vcid = next(iter(cameras), "")
    if vcid:
        _ensure_detection_running(vcid)
    return StreamingResponse(_annotated_stream(vcid),
                             media_type="multipart/x-mixed-replace;boundary=frame")


@app.get("/view_feed")
def view_feed(cam: str | None = FQuery(default=None)):
    """Annotated stream — cam= query param overrides server view_camera_id."""
    vcid = cam
    if not vcid:
        with view_cam_lock: vcid = view_camera_id
    if not vcid:
        with cameras_lock: vcid = next(iter(cameras), "")
    if vcid:
        _ensure_detection_running(vcid)
    return StreamingResponse(_annotated_stream(vcid),
                             media_type="multipart/x-mixed-replace;boundary=frame")


@app.get("/snapshot")
def snapshot(cam: str | None = FQuery(default=None)):
    """Single JPEG — iOS Safari fallback."""
    vcid = cam
    if not vcid:
        with view_cam_lock: vcid = view_camera_id
    if not vcid:
        with cameras_lock: vcid = next(iter(cameras), "")
    if vcid:
        _ensure_detection_running(vcid)
    with cameras_lock: det = cameras.get(vcid, {}).get("det")
    if det:
        with det["latest_frame_lock"]: fb = det["latest_frame"]
        if fb: return Response(content=fb, media_type="image/jpeg",
                               headers={"Cache-Control": "no-store"})
    ph = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(ph, "NO CAMERA", (200, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    _, buf = cv2.imencode(".jpg", ph)
    return Response(content=buf.tobytes(), media_type="image/jpeg",
                    headers={"Cache-Control": "no-store"})


@app.get("/proxy/file/{file_id}")
def proxy_file(file_id: str, request: Request):
    """Proxy Appwrite recordings — phones can't reach localhost:980 directly."""
    # Recordings are local — this proxy is no longer used
    return Response(status_code=404, content="Recordings are stored locally on the server")
    url = (f"{APPWRITE_ENDPOINT}/storage/buckets/{APPWRITE_BUCKET}"
           f"/files/{file_id}/view?project={APPWRITE_PROJECT}")
    headers = {"X-Appwrite-Project": APPWRITE_PROJECT}
    if APPWRITE_API_KEY:
        headers["X-Appwrite-Key"] = APPWRITE_API_KEY
    range_header = request.headers.get("range")
    if range_header:
        headers["Range"] = range_header
    try:
        req = urllib.request.Request(url, headers=headers)
        resp = urllib.request.urlopen(req, timeout=PROXY_TIMEOUT)
        ct = resp.headers.get("Content-Type", "video/mp4")
        status = getattr(resp, "status", 200)
        out_headers = {
            "Accept-Ranges": resp.headers.get("Accept-Ranges", "bytes"),
            "Cache-Control": "no-store",
        }
        cl = resp.headers.get("Content-Length")
        if cl:
            out_headers["Content-Length"] = cl
        cr = resp.headers.get("Content-Range")
        if cr:
            out_headers["Content-Range"] = cr

        def _iter_upstream():
            try:
                while True:
                    chunk = resp.read(PROXY_CHUNK_SIZE)
                    if not chunk:
                        break
                    yield chunk
            finally:
                try:
                    resp.close()
                except Exception:
                    pass

        return StreamingResponse(_iter_upstream(), status_code=status, media_type=ct, headers=out_headers)
    except urllib.error.HTTPError as e:
        msg = e.read().decode("utf-8", errors="ignore")
        return Response(status_code=e.code, content=f"Proxy upstream error: {msg or e.reason}")
    except Exception as e:
        return Response(status_code=502, content=f"Proxy error: {e}")


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.get("/readyz")
def readyz():
    return {
        "ok": _models_ready,
        "appwrite_endpoint": APPWRITE_ENDPOINT,
        "appwrite_project": APPWRITE_PROJECT,
        "camera_fps": CAMERA_FPS,
        "models_ready": _models_ready,
        "model_error": _model_error,
        "device": _device,
    }


# ── Camera routes ─────────────────────────────────────────────────────────────
@app.get("/cameras")
def list_cameras():
    with cameras_lock:
        cam_list = [
            {"camera_id": c["camera_id"], "type": c["type"], "url": c["url"],
             "ip": c.get("ip", ""), "status": c["status"],
             "detecting": True,
             "viewing": True}
            for c in cameras.values()
        ]
    with view_cam_lock: vcid = view_camera_id
    return {"cameras": cam_list, "view_camera_id": vcid}


@app.post("/cameras/{camera_id}/set_view")
def set_view(camera_id: str):
    global view_camera_id
    with cameras_lock: cam = cameras.get(camera_id)
    if not cam:                  return {"ok": False, "error": "Not found"}
    if cam["status"] != "CONNECTED": return {"ok": False, "error": "Not connected"}
    _ensure_detection_running(camera_id)
    with cameras_lock:
        for c in cameras.values(): c["viewing"] = False
        cameras[camera_id]["viewing"] = True
    with view_cam_lock: view_camera_id = camera_id
    return {"ok": True, "view_camera_id": camera_id}


# set_detection removed — all cameras detect simultaneously

class AddCameraBody(BaseModel):
    rtsp_url:  str
    camera_id: str = ""


@app.post("/cameras/add")
def add_camera(body: AddCameraBody):
    url = body.rtsp_url.strip()
    if not url.startswith("rtsp://"):
        return {"ok": False, "error": "URL must start with rtsp://"}
    try:    ip = urllib.parse.urlparse(url).hostname or "unknown"
    except: ip = "unknown"
    cid = _register_rtsp(ip=ip, url=url, camera_id=body.camera_id.strip() or None)
    with cameras_lock: cam = cameras.get(cid, {})
    ok  = cam.get("status") == "CONNECTED"
    return {"ok": ok, "camera_id": cid, "status": cam.get("status"), "url": url,
            "error": None if ok else "Stream could not be opened — check URL/credentials"}


@app.post("/cameras/add_local")
def add_local_camera():
    """
    Register the host machine's built-in webcam (index 0) as a local camera.
    Uses LocalCamGrabber — a dedicated background thread that continuously drains
    the webcam buffer so the HTTP stream always gets a fresh frame.
    """
    CAM_ID = "laptop_cam"

    # If already running, just return success
    with cameras_lock:
        if CAM_ID in cameras and cameras[CAM_ID].get("status") == "CONNECTED":
            return {"ok": True, "camera_id": CAM_ID, "status": "CONNECTED",
                    "message": "Already registered"}

    # Start the grabber (does warmup reads internally, outside the lock)
    grabber = LocalCamGrabber(index=0)
    connected = grabber.start()

    with cameras_lock:
        _local_grabbers[CAM_ID] = grabber
        cameras[CAM_ID] = {
            "camera_id": CAM_ID, "type": "local",
            "url": "local://0", "ip": "localhost",
            # No 'cap' stored — stream reads from the grabber, not from cap directly
            "cap":     None,
            "grabber": grabber,
            "status":  "CONNECTED" if connected else "ERROR",
            "viewing": True,
            "mirror":  True,
            "det":     _make_cam_det_state(),
        }
        print(f"[LocalCam] {'CONNECTED' if connected else 'ERROR'} laptop_cam")
    if connected:
        global view_camera_id
        with view_cam_lock:
            if not view_camera_id:
                view_camera_id = CAM_ID
        _start_detection_thread(CAM_ID)

    if not connected:
        return {"ok": False, "camera_id": CAM_ID, "status": "ERROR",
                "error": "Could not open webcam — check that no other app is using it"}

    return {"ok": True, "camera_id": CAM_ID, "status": "CONNECTED",
            "message": "Laptop webcam registered as laptop_cam"}


# ── Session routes ────────────────────────────────────────────────────────────
class SessionBody(BaseModel):
    session_id:   str
    session_name: str = ""


@app.get("/session")
def get_session():
    with session_lock:
        return dict(active_session) if active_session else {"session_id": None, "session_name": None}


@app.post("/session")
def create_session(body: SessionBody):
    global active_session
    with session_lock:
        active_session = {"session_id": body.session_id,
                          "session_name": body.session_name or body.session_id,
                          "created_at": datetime.utcnow().isoformat()}
    _reset_all_detection()
    # Stop any existing recordings before starting fresh ones
    _stop_all_session_recordings()
    time.sleep(0.3)   # brief pause to let writers close cleanly
    _start_all_session_recordings()
    print(f"[Session] -> {body.session_id}")
    return active_session


@app.post("/session/end")
def end_session():
    """
    End the active session:
      1. Stop all recordings (non-blocking — finalization runs in background threads).
      2. Signal every detection thread to exit (thread_alive = False).
      3. Release all grabbers / caps and clear the cameras registry.
      4. Reset view_camera_id so the next session starts clean.
    """
    global view_camera_id

    _stop_all_session_recordings()

    # Snapshot cameras under lock, then clear the registry atomically.
    with cameras_lock:
        cam_snapshot = dict(cameras)
        cameras.clear()
        _local_grabbers.clear()

    stopped_ids = []
    for cam_id, cam in cam_snapshot.items():
        # 1. Tell detection thread to exit its loop.
        det = cam.get("det")
        if det:
            det["thread_alive"] = False

        # 2. Release I/O resources (grabber takes priority over raw cap).
        grabber = cam.get("grabber")
        cap     = cam.get("cap")
        try:
            if grabber:
                grabber.release()
            elif cap:
                cap.release()
        except Exception as e:
            print(f"[Session:End] Release warning for {cam_id}: {e}")

        print(f"[Session:End] Stopped camera {cam_id}")
        stopped_ids.append(cam_id)

    # 3. Reset active view camera.
    with view_cam_lock:
        view_camera_id = ""

    print(f"[Session] Ended — {len(stopped_ids)} camera(s) stopped, recordings saved locally")
    return {
        "ok": True,
        "recordings_dir": os.path.abspath(RECORDINGS_DIR),
        "stopped_cameras": stopped_ids,
    }


@app.post("/session/start")
def start_session():
    """
    Start recording and detection on all currently connected cameras.
    Safe to call mid-session (e.g. after adding cameras post-session-create).
    """
    with cameras_lock:
        cam_ids = [cid for cid, c in cameras.items() if c.get("status") == "CONNECTED"]

    started_recording = []
    started_detection = []

    for cid in cam_ids:
        # Recording — skip cameras that are already recording
        with recording_lock:
            already = recording_states.get(cid, {}).get("is_recording", False)
        if not already:
            threading.Thread(target=start_session_recording, args=(cid,), daemon=True).start()
            started_recording.append(cid)

        # Detection — skip cameras whose thread is already alive
        with cameras_lock:
            det = cameras.get(cid, {}).get("det")
        if det and not det.get("thread_alive"):
            _start_detection_thread(cid)
            started_detection.append(cid)

    print(f"[Session:Start] recording={started_recording} detection={started_detection}")
    return {
        "ok": True,
        "started_recording": started_recording,
        "started_detection": started_detection,
        "cameras": cam_ids,
    }


# ── Status ────────────────────────────────────────────────────────────────────
@app.get("/status")
def get_status():
    with recording_lock:
        active_recs = [
            (cid, st) for cid, st in recording_states.items()
            if st.get("is_recording")
        ]
    now = time.time()
    if active_recs:
        cid_lead, lead = active_recs[0]
        elapsed         = round(now - lead.get("rec_start_time", now), 1)
        recording_label = cid_lead
        is_recording    = True
    else:
        elapsed         = 0.0
        recording_label = None
        is_recording    = False
    with view_cam_lock: vcid = view_camera_id
    with session_lock:  sess = dict(active_session) if active_session else {}
    total_students = 0
    connected_count = 0
    with cameras_lock:
        connected_count = sum(1 for c in cameras.values() if c.get("status") == "CONNECTED")
        for cam in cameras.values():
            det = cam.get("det")
            if det:
                with det["lock"]:
                    live_students = {
                        d.get("student_id")
                        for d in det.get("last_dets", [])
                        if d.get("is_person")
                        and d.get("student_id")
                        and d.get("student_id") != "SX"   # exclude unanchored
                    }
                    total_students += len(live_students)
    # recording_label must contain "{cam_id}:" prefix so VideoWall can match per-camera
    rec_label_out = f"{cid_lead}: Session Recording" if is_recording else None
    return {
        "is_recording":          is_recording,
        "recording_label":       rec_label_out,
        "recording_elapsed":     elapsed,
        "recording_remaining":   elapsed,   # alias — continuous recording, shows elapsed
        "recording_camera_id":   cid_lead if is_recording else None,
        "view_camera_id":        vcid,
        "session_id":            sess.get("session_id"),
        "session_name":          sess.get("session_name"),
        "students_tracked":      total_students,
        "students_tracked_live": total_students,
        "students_registered":   total_students,
        "connected_cameras":     connected_count,
        "models":                {k: os.path.basename(v) for k, v in MODELS.items()},
        "models_ready":          _models_ready,
        "model_error":           _model_error,
        "device":                _device,
    }


# ── Incidents ─────────────────────────────────────────────────────────────────
@app.get("/incidents")
def get_incidents(session_id: str | None = FQuery(default=None)):
    """
    Return incidents from the local in-memory store.
    This is the primary source — incidents are written here instantly when
    they fire.  Appwrite is an async backup and is NOT queried here.
    """
    with _local_incidents_lock:
        items = list(_local_incidents)
    if session_id:
        items = [i for i in items if i.get("session_id") == session_id]
    items.sort(key=lambda x: x.get("created_at", ""), reverse=True)
    return items


@app.patch("/incidents/{incident_id}/review")
def review_incident(incident_id: str):
    """
    Mark an incident as REVIEWED.
    Updates the local store immediately, then syncs to Appwrite in the background.
    """
    # Update local store first — always authoritative
    found = False
    with _local_incidents_lock:
        for it in _local_incidents:
            if it.get("id") == incident_id:
                it["status"] = "REVIEWED"
                found = True
                break

    if not found:
        return {"ok": False, "error": "Incident not found"}

    # Async Appwrite sync — try TablesDB first, fall back to Databases API
    def _sync_review():
        try:
            tables_db.update_row(APPWRITE_DB, APPWRITE_TABLE, incident_id, {"status": "REVIEWED"})
            print(f"[review ✓ T1] {incident_id[:8]}")
            return
        except Exception as e:
            print(f"[review T1 FAIL] {e}")
        try:
            Databases(client).update_document(database_id=APPWRITE_DB,
                                               collection_id=APPWRITE_TABLE,
                                               document_id=incident_id,
                                               data={"status": "REVIEWED"})
            print(f"[review ✓ T2] {incident_id[:8]}")
        except Exception as e:
            print(f"[review ALL FAIL — updated locally only] {e}")

    threading.Thread(target=_sync_review, daemon=True).start()
    return {"ok": True}


@app.get("/notifications")
async def notifications_sse(request: Request):
    """
    Server-Sent Events stream for real-time incident notifications.

    The frontend can connect once and receive every new incident as it fires —
    no polling required.  Each event is a JSON-encoded incident record matching
    the /incidents response shape.

    Usage (JavaScript):
        const es = new EventSource('/notifications');
        es.onmessage = (e) => {
            const incident = JSON.parse(e.data);
            // update UI immediately
        };
    """
    client_queue: queue.Queue = queue.Queue(maxsize=50)

    with _sse_clients_lock:
        _sse_clients.append(client_queue)

    async def event_generator():
        try:
            # Send a hello/keepalive comment so the browser connection is confirmed
            yield ": connected\n\n"
            while True:
                # Check if the client disconnected
                if await request.is_disconnected():
                    break
                # Drain any pending events — non-blocking
                try:
                    while True:
                        payload = client_queue.get_nowait()
                        yield payload
                except queue.Empty:
                    pass
                # Keepalive ping every 15 s so proxies don't drop idle connections
                await asyncio.sleep(0.5)
        finally:
            with _sse_clients_lock:
                try:
                    _sse_clients.remove(client_queue)
                except ValueError:
                    pass

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control":   "no-cache",
            "X-Accel-Buffering": "no",   # tell nginx not to buffer SSE
        },
    )


@app.delete("/cameras/{camera_id}")
def close_camera(camera_id: str):
    """
    Close and remove a camera from active registry.
    Stops detection for that camera and releases cap/grabber resources.
    """
    global view_camera_id

    cam = None
    with cameras_lock:
        cam = cameras.get(camera_id)
        if not cam:
            return {"ok": False, "error": "Not found"}
        det = cam.get("det")
        if det:
            det["thread_alive"] = False
        cameras.pop(camera_id, None)
        remaining_connected = [
            cid for cid, c in cameras.items() if c.get("status") == "CONNECTED"
        ]

    # Release I/O resources outside lock.
    grabber = cam.get("grabber")
    cap = cam.get("cap")
    try:
        if grabber:
            grabber.release()
        elif cap:
            cap.release()
    except Exception as e:
        print(f"[Camera:{camera_id}] Release warning: {e}")

    with recording_lock:
        rec = recording_states.pop(camera_id, None)
    if rec and rec.get("writer"):
        try:
            rec["writer"].release()
        except Exception:
            pass

    with cameras_lock:
        _local_grabbers.pop(camera_id, None)

    with view_cam_lock:
        if view_camera_id == camera_id:
            view_camera_id = remaining_connected[0] if remaining_connected else ""

    with cameras_lock:
        for c in cameras.values():
            c["viewing"] = c["camera_id"] == view_camera_id

    print(f"[Camera] Closed {camera_id}")
    return {
        "ok": True,
        "camera_id": camera_id,
        "remaining_cameras": len(remaining_connected),
        "view_camera_id": view_camera_id,
    }


@app.post("/cameras/{camera_id}/close")
def close_camera_post(camera_id: str):
    """
    Alias for close_camera for clients/proxies where DELETE may be blocked.
    """
    return close_camera(camera_id)


# ── Recordings ────────────────────────────────────────────────────────────────
@app.get("/recordings")
def get_recordings(session_id: str | None = FQuery(default=None)):
    """List local session recording files."""
    try:
        recs = []
        if not os.path.isdir(RECORDINGS_DIR):
            return recs
        for fname in sorted(os.listdir(RECORDINGS_DIR), reverse=True):
            if not fname.endswith(".mp4") or fname.endswith(".browser.mp4"):
                continue
            fpath = os.path.join(RECORDINGS_DIR, fname)
            clean = fname.replace(".mp4", "")
            parts = clean.split("__", 2)
            sess  = parts[0] if len(parts) >= 2 else ""
            cam   = parts[2] if len(parts) == 3 else fname
            mtime = os.path.getmtime(fpath)
            sz    = os.path.getsize(fpath)
            # browser_ready once the .browser.mp4 transcode is complete.
            # No ffprobe needed — just check for the output file.
            browser_path = fpath[:-4] + ".browser.mp4"
            browser_ready = os.path.isfile(browser_path) and os.path.getsize(browser_path) > 4096
            recs.append({
                "id":            fname,
                "file_id":       fname,
                "name":          fname,
                "label":         f"{cam} · session recording",
                "display_label": f"Session Recording · {cam}",
                "session_id":    sess,
                "camera_id":     cam,
                "camera":        cam.replace("_", " "),
                "size_mb":       round(sz / 1024 / 1024, 1),
                "created_at":    datetime.fromtimestamp(mtime).isoformat(),
                "recorded_at":   datetime.fromtimestamp(mtime).isoformat(),
                "local_path":    fpath,
                "url":           f"/recordings/{fname}/video",
                "status":        "AVAILABLE",
                "browser_ready": browser_ready,
            })
        if session_id:
            recs = [r for r in recs if r.get("session_id") == session_id]
        return {"recordings": recs}
    except Exception as e:
        print(f"[API] /recordings: {e}"); return {"recordings": []}


def _ffprobe_codec(fpath: str) -> str:
    """Return the video codec name of fpath (e.g. 'h264', 'mpeg4'). Empty on failure."""
    import shutil
    ffprobe = shutil.which("ffprobe")
    if not ffprobe and FFMPEG:
        candidate = os.path.join(os.path.dirname(os.path.abspath(FFMPEG)), "ffprobe")
        if os.path.isfile(candidate):
            ffprobe = candidate
        candidate_exe = candidate + ".exe"
        if not ffprobe and os.path.isfile(candidate_exe):
            ffprobe = candidate_exe
    if not ffprobe:
        return ""
    try:
        r = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=codec_name",
             "-of", "default=noprint_wrappers=1:nokey=1", fpath],
            capture_output=True, text=True, timeout=8,
        )
        return r.stdout.strip().lower()
    except Exception:
        return ""


@app.get("/recordings/{filename}/video")
def serve_recording_video(filename: str):
    """
    Serve a session recording for browser playback.
    The .browser.mp4 is produced by _transcode_to_h264() at session end.
    Returns 503 while the transcode is still running so the frontend loading
    screen keeps polling instead of receiving a broken stream.
    """
    from fastapi.responses import FileResponse
    safe = os.path.basename(filename)
    if not safe.endswith(".mp4"):
        return Response(status_code=400, content="Invalid file type")
    fpath = os.path.join(RECORDINGS_DIR, safe)
    if not os.path.isfile(fpath):
        return Response(status_code=404, content="Recording not found")

    # ── 1. Preferred: serve the fully-processed browser copy ────────────────
    browser_path = fpath[:-4] + ".browser.mp4"
    if os.path.isfile(browser_path) and os.path.getsize(browser_path) > 4096:
        return FileResponse(browser_path, media_type="video/mp4",
                            headers={"Cache-Control": "no-store", "Accept-Ranges": "bytes"})

    # ── 2. ffmpeg missing — serve the raw file as last resort ───────────────
    if not FFMPEG:
        return FileResponse(fpath, media_type="video/mp4",
                            headers={"Cache-Control": "no-store", "Accept-Ranges": "bytes"})

    # ── 3. Transcode is still in progress — tell the frontend to keep waiting
    return Response(
        status_code=503,
        content="Recording is being processed. Please wait.",
        headers={"Retry-After": "3"},
    )


# ── Debug ─────────────────────────────────────────────────────────────────────
@app.get("/debug/model_info")
def debug_model_info():
    return {
        "models": {
            "phones":          {"path": PHONE_MODEL_PATH,       "exists": os.path.exists(PHONE_MODEL_PATH)},
            "pose":            {"path": POSE_MODEL_PATH,        "exists": os.path.exists(POSE_MODEL_PATH)},
            "headhand_nano":   {"path": HEADHAND_MODEL_PATH,    "exists": os.path.exists(HEADHAND_MODEL_PATH)},
            "pose_classifier": {"path": POSE_CLASSIFIER_PATH,   "exists": os.path.exists(POSE_CLASSIFIER_PATH),
                                "threshold": _pose_threshold},
        },
        "models_ready":       _models_ready,
        "model_error":        _model_error,
        "device":             _device,
        "half_precision":     _half,
        "class_names":        _CLASS_NAMES,
        "suspicious_classes": list(SUSPICIOUS_CLASSES),
        "normal_classes":     list(NORMAL_CLASSES),
        "person_classes":     list(PERSON_CLASSES),
        "conf_immediate":     CONF_IMMEDIATE,
        "conf_sustained":     CONF_SUSTAINED,
        "sustained_seconds":  SUSTAINED_SECONDS,
        "infer_every_n":      INFER_EVERY,
        "infer_imgsz":        INFER_IMGSZ,
    }


@app.get("/debug/test_db")
def debug_test_db():
    """
    Test all three DB write paths and report which ones succeed.
    Visit /debug/test_db in the browser to diagnose upload issues.
    Also intercepts the outgoing HTTP request to show the exact URL being hit.
    """
    full = {"session_id": "__debug__", "camera_id": "debug_cam", "student_id": "S1",
            "incident_type": "DEBUG", "confidence": 0.0, "status": "UNREVIEWED"}
    core = {k: v for k, v in full.items() if k != "session_id"}
    report = {
        "appwrite_endpoint": APPWRITE_ENDPOINT,
        "appwrite_db":       APPWRITE_DB,
        "appwrite_table":    APPWRITE_TABLE,
        "missing_cols":      list(_missing_cols),
        "urls_attempted":    [],
    }

    # Intercept outgoing requests to capture the exact URL
    import requests as _req
    _orig = _req.Session.request
    def _spy(self, method, url, **kwargs):
        report["urls_attempted"].append(f"{method} {url}")
        return _orig(self, method, url, **kwargs)
    _req.Session.request = _spy

    try:
        # T1 — TablesDB.create_row positional, full payload
        tid1 = f"__test__{ID.unique()}"
        try:
            r = tables_db.create_row(APPWRITE_DB, APPWRITE_TABLE, tid1, full)
            rid = r.get("$id") if isinstance(r, dict) else getattr(r, "id", tid1)
            report["T1_tablesdb_full"] = {"ok": True, "id": rid}
            try: tables_db.delete_row(APPWRITE_DB, APPWRITE_TABLE, tid1)
            except: pass
        except Exception as e:
            report["T1_tablesdb_full"] = {"ok": False, "error": str(e)}

        # T2 — TablesDB.create_row positional, core only
        tid2 = f"__test__{ID.unique()}"
        try:
            r = tables_db.create_row(APPWRITE_DB, APPWRITE_TABLE, tid2, core)
            rid = r.get("$id") if isinstance(r, dict) else getattr(r, "id", tid2)
            report["T2_tablesdb_core"] = {"ok": True, "id": rid}
            try: tables_db.delete_row(APPWRITE_DB, APPWRITE_TABLE, tid2)
            except: pass
        except Exception as e:
            report["T2_tablesdb_core"] = {"ok": False, "error": str(e)}

        # T3 — Databases.create_document (legacy path)
        tid3 = f"__test__{ID.unique()}"
        try:
            r = Databases(client).create_document(APPWRITE_DB, APPWRITE_TABLE, tid3, core)
            rid = r.get("$id") if isinstance(r, dict) else getattr(r, "id", tid3)
            report["T3_databases_document"] = {"ok": True, "id": rid}
            try: Databases(client).delete_document(APPWRITE_DB, APPWRITE_TABLE, tid3)
            except: pass
        except Exception as e:
            report["T3_databases_document"] = {"ok": False, "error": str(e)}

    finally:
        # Restore original request method
        _req.Session.request = _orig

    return report
    return report


@app.get("/debug/setup_table")
def debug_setup_table():
    try:
        tables_db.create_string_attribute(
            database_id=APPWRITE_DB, collection_id=APPWRITE_TABLE,
            key="session_id", size=128, required=False, default="")
        _missing_cols.discard("session_id")
        return {"ok": True, "message": "session_id created. Wait ~5s then retry."}
    except Exception as e:
        err = str(e)
        if "already exists" in err.lower() or "duplicate" in err.lower():
            _missing_cols.discard("session_id")
            return {"ok": True, "message": "Already exists."}
        return {"ok": False, "error": err}


# ── Seat Zone Config ──────────────────────────────────────────────────────────
SEAT_ZONES_FILE = "seat_zones.json"
seat_zones_lock = threading.Lock()
# Structure: { camera_id: { zone_id: { id, label, x, y, w, h } } }
seat_zones: dict = {}

def _load_seat_zones():
    global seat_zones
    if os.path.isfile(SEAT_ZONES_FILE):
        try:
            with open(SEAT_ZONES_FILE) as f:
                data = json.load(f)
            with seat_zones_lock:
                seat_zones = data.get("zones", {})
            print(f"[Zones] Loaded {sum(len(v) for v in seat_zones.values())} zones across {len(seat_zones)} cameras")
        except Exception as e:
            print(f"[Zones] Failed to load {SEAT_ZONES_FILE}: {e}")

def _save_seat_zones():
    try:
        with open(SEAT_ZONES_FILE, "w") as f:
            json.dump({"zones": seat_zones}, f, indent=2)
    except Exception as e:
        print(f"[Zones] Failed to save: {e}")

def _det_status(label: str) -> str:
    """Return seat status string for a detection label.
    Priority (highest->lowest): phone > suspicious > occupied > normal > empty
    """
    if label == "cell phone":
        return "phone"
    if label in SUSPICIOUS_CLASSES:
        return "suspicious"
    if label in PERSON_CLASSES:
        return "occupied"
    if label in NORMAL_CLASSES:
        return "normal"
    return "empty"

def _point_in_zone(cx: float, cy: float, zone: dict) -> bool:
    """Check if point (cx, cy) falls inside a zone rect."""
    return (zone["x"] <= cx <= zone["x"] + zone["w"] and
            zone["y"] <= cy <= zone["y"] + zone["h"])

def _match_dets_to_zones(cam_id: str, dets: list) -> dict:
    """
    For a given camera, match each detection to a seat zone by bbox center.
    Returns { zone_id: status } for all zones of this camera.
    """
    with seat_zones_lock:
        cam_zones = dict(seat_zones.get(cam_id, {}))

    result = {zid: "empty" for zid in cam_zones}
    PRIORITY = {"phone": 4, "suspicious": 3, "occupied": 2, "normal": 1, "empty": 0}

    for det in dets:
        cx = (det.get("x1", 0) + det.get("x2", 0)) / 2
        cy = (det.get("y1", 0) + det.get("y2", 0)) / 2
        label = det.get("label", "")
        status = _det_status(label)
        if status == "empty":
            continue
        for zid, zone in cam_zones.items():
            if _point_in_zone(cx, cy, zone):
                if PRIORITY.get(status, 0) > PRIORITY.get(result[zid], 0):
                    result[zid] = status
                break

    return result


@app.get("/seat_zones")
def get_seat_zones():
    """Return all saved seat zone configs."""
    with seat_zones_lock:
        return {"zones": dict(seat_zones)}


class SeatZonesBody(BaseModel):
    zones: dict  # { camera_id: { zone_id: { id, label, x, y, w, h } } }


@app.post("/seat_zones")
def save_seat_zones(body: SeatZonesBody):
    """Save seat zone config from frontend ZoneEditor."""
    global seat_zones
    with seat_zones_lock:
        seat_zones = body.zones
    _save_seat_zones()
    total = sum(len(v) for v in seat_zones.values())
    print(f"[Zones] Saved {total} zones across {len(seat_zones)} cameras")
    return {"ok": True, "total_zones": total}


@app.get("/seat_statuses")
def get_seat_statuses(session_id: str | None = FQuery(default=None)):
    """
    Returns per-seat detection status using zone matching.
    Falls back to position-based mapping if no zones are configured.
    """
    with seat_zones_lock:
        has_zones = bool(seat_zones)

    statuses = {}

    with cameras_lock:
        cam_items = list(cameras.items())

    for cam_id, cam in cam_items:
        det = cam.get("det")
        if not det:
            continue
        with det["lock"]:
            dets = list(det.get("last_dets", []))

        if has_zones:
            zone_statuses = _match_dets_to_zones(cam_id, dets)
            with seat_zones_lock:
                cam_zones = seat_zones.get(cam_id, {})
            for zid, status in zone_statuses.items():
                label = cam_zones.get(zid, {}).get("label", zid)
                statuses[label] = status
        else:
            sorted_dets = sorted(dets, key=lambda d: (d.get("x1", 0), d.get("y1", 0)))
            PRIORITY = {"phone": 4, "suspicious": 3, "occupied": 2, "normal": 1, "empty": 0}
            for i, d in enumerate(sorted_dets):
                r = (i // 4) + 1
                c = (i %  4) + 1
                key = f"{r}-{c}"
                new_status = _det_status(d.get("label", ""))
                existing = statuses.get(key, "empty")
                if PRIORITY.get(new_status, 0) > PRIORITY.get(existing, 0):
                    statuses[key] = new_status

    return {"statuses": statuses}


# ─── CAMERA AGENT ENDPOINTS ───────────────────────────────────────────────────

@app.get("/cameras/config")
def get_camera_config():
    """Called by camera_agent.py on startup to get the list of cameras."""
    with cameras_lock:
        cam_list = [
            {"camera_id": c["camera_id"], "url": c["url"]}
            for c in cameras.values()
            if c.get("type") == "rtsp" and c.get("url", "").startswith("rtsp://")
        ]
    return {"cameras": cam_list}


@app.post("/upload_clip")
async def upload_clip(
    file:       UploadFile,
    session_id: str = "",
    camera_id:  str = "",
    label:      str = "",
):
    """
    Receives a video clip from camera_agent.py on the Windows laptop
    and uploads it to Appwrite storage.
    """
    try:
        contents = await file.read()
        if not contents:
            return {"ok": False, "error": "Empty file"}
        ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
        fn  = file.filename or f"{session_id}__{ts}__{camera_id}_{label}.mp4"
        tmp = os.path.join(RECORDINGS_DIR, fn)
        with open(tmp, "wb") as f:
            f.write(contents)
        print(f"[Clip] Received {fn} ({len(contents)//1024} KB) — saved locally")
        return {"ok": True, "filename": fn}
    except Exception as e:
        print(f"[Clip] Upload error: {e}")
        return {"ok": False, "error": str(e)}


class DetectionsBody(BaseModel):
    camera_id:  str
    timestamp:  str
    detections: list
    frame:      str | None = None  # base64 encoded JPEG (unused in server mode)


@app.post("/detections")
def receive_detections(body: DetectionsBody):
    """
    Called by camera_agent.py on the Windows laptop every ~50ms per camera.
    Accepts detections and runs alert logic. Video stays on the laptop.
    """
    cam_id = body.camera_id
    now    = time.time()

    # Auto-register camera if not in registry
    with cameras_lock:
        if cam_id not in cameras:
            cameras[cam_id] = {
                "camera_id": cam_id, "type": "rtsp",
                "url":    f"agent://{cam_id}",
                "ip":     "agent", "cap": None,
                "status": "CONNECTED",
                "viewing": True,
                "det":    _make_cam_det_state(),
            }
            print(f"[Agent] Auto-registered camera: {cam_id}")
        else:
            cameras[cam_id]["status"] = "CONNECTED"
        cam = cameras[cam_id]

    det = cam.get("det")
    if not det:
        return {"ok": False, "error": "No det state"}

    # Frame field is ignored — video streams directly from camera_agent.py
    # Kept in body for API compatibility only.

    # Normalise incoming detections to raw_preds format and run through the
    # same parse pipeline as local inference so student IDs are anchored to
    # person boxes consistently.
    raw_preds = []
    for p in body.detections:
        bbox = p.get("bbox") or [0, 0, 0, 0]
        if len(bbox) == 4:
            x, y, w, h = bbox
        else:
            x1r = float(p.get("x1", 0)); y1r = float(p.get("y1", 0))
            x2r = float(p.get("x2", 0)); y2r = float(p.get("y2", 0))
            w = x2r - x1r; h = y2r - y1r
            x = x1r + w / 2; y = y1r + h / 2
        raw_preds.append({
            "bbox":  [float(x), float(y), float(w), float(h)],
            "label": p.get("label", ""),
            "conf":  float(p.get("conf", 0)),
            "model": p.get("model", "agent"),
        })

    parsed = _parse_roboflow_results(raw_preds, det)

    # Inject detections into state
    with det["lock"]:
        det["last_dets"]     = parsed
        det["infer_pending"] = False

    # Run alert logic — blank frame since video lives on the laptop
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    _process_alerts(cam_id, parsed, blank, now, det)

    # Set as view camera if none set yet
    global view_camera_id
    with view_cam_lock:
        if not view_camera_id:
            view_camera_id = cam_id

    # Return any pending incident so camera_agent can save a clip
    response = {"ok": True, "camera_id": cam_id, "detections": len(parsed)}
    with _incident_queue_lock:
        if cam_id in _incident_queue and _incident_queue[cam_id]:
            inc = _incident_queue[cam_id].pop(0)
            response["incident"]       = True
            response["incident_label"] = inc["label"]
            response["session_id"]     = inc["session_id"]
    return response


if __name__ == "__main__":
    _load_seat_zones()
    uvicorn.run(app, host=SERVER_HOST, port=SERVER_PORT)
else:
    # When run via `uvicorn server:app`, load zones at import time
    _load_seat_zones()
