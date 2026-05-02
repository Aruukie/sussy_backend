"""
backend.py — Proctorio Cloud Backend
─────────────────────────────────────
Runs on Google Cloud VM. Handles:
- Camera registry (with bridge_id partitioning)
- Alert logic (receives detections from bridge.py)
- MySQL logging via SQLAlchemy connection pool
- Session management
- SSE real-time push to frontend
- Web Push / VAPID notifications
- API key authentication (X-API-Key header; permissive when API_KEY env var is empty)

Run:
  pip install -r requirements.txt
  python backend.py
  # or: uvicorn backend:app --host 0.0.0.0 --port 8000
"""

import os, time, threading, json, uuid, base64, asyncio
from datetime import datetime, timezone
from fastapi import FastAPI, Query as FQuery, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel
from sqlalchemy import create_engine, text
from sqlalchemy.pool import QueuePool
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import (
    Encoding, PublicFormat, PrivateFormat, NoEncryption, load_pem_private_key,
)
from pywebpush import webpush, WebPushException

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv optional — env vars can be set via systemd/shell

# ─── APP ──────────────────────────────────────────────────────────────────────
app = FastAPI(title="Proctorio Backend")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

# ─── CONFIG ───────────────────────────────────────────────────────────────────
CONF_SUSTAINED      = 0.60
CONF_IMMEDIATE      = 0.75
CONF_IMMEDIATE_BODY = 0.75
CONF_SUSTAINED_BODY = 0.60
SUSTAINED_SECONDS   = 1.5
COOLDOWN_SECONDS    = 10.0

SUSPICIOUS_CLASSES = {
    "body-shift-sus", "hand-sus", "head-lookover-forward-sus",
    "head-lookover-left-sus", "head-lookover-right-sus", "cell phone"
}

# ─── DATABASE ─────────────────────────────────────────────────────────────────
DB_HOST         = os.environ.get("DB_HOST",         "localhost")
DB_USER         = os.environ.get("DB_USER",         "root")
DB_PASS         = os.environ.get("DB_PASS",         "Admin123")
DB_NAME         = os.environ.get("DB_NAME",         "proctorio")
DB_POOL_SIZE    = int(os.environ.get("DB_POOL_SIZE",    "5"))
DB_MAX_OVERFLOW = int(os.environ.get("DB_MAX_OVERFLOW", "10"))
DB_POOL_RECYCLE = int(os.environ.get("DB_POOL_RECYCLE", "1800"))

_engine = create_engine(
    f"mysql+pymysql://{DB_USER}:{DB_PASS}@{DB_HOST}/{DB_NAME}",
    poolclass=QueuePool,
    pool_size=DB_POOL_SIZE,
    max_overflow=DB_MAX_OVERFLOW,
    pool_recycle=DB_POOL_RECYCLE,
    pool_pre_ping=True,
)

def db_execute(sql: str, args: dict = None):
    """Run any SQL statement; returns list of row dicts (empty list for non-SELECT)."""
    with _engine.begin() as conn:
        result = conn.execute(text(sql), args or {})
        try:
            return [dict(row._mapping) for row in result]
        except Exception:
            return []

def db_insert(sql: str, args: dict = None) -> int:
    """Run INSERT; returns lastrowid."""
    with _engine.begin() as conn:
        result = conn.execute(text(sql), args or {})
        return result.lastrowid

# ─── AUTH ─────────────────────────────────────────────────────────────────────
API_KEY = os.environ.get("API_KEY", "")  # empty = permissive (dev mode)

@app.middleware("http")
async def _auth(request: Request, call_next):
    # Always allow CORS preflight
    if request.method == "OPTIONS":
        return await call_next(request)
    # SSE uses ?key= query param (EventSource API doesn't support custom headers)
    if request.url.path == "/events":
        if API_KEY and request.query_params.get("key") != API_KEY:
            return Response("Unauthorized", status_code=401)
        return await call_next(request)
    # All other endpoints: X-API-Key header
    if API_KEY and request.headers.get("X-API-Key") != API_KEY:
        return Response("Unauthorized", status_code=401)
    return await call_next(request)

# ─── SSE BROADCAST ────────────────────────────────────────────────────────────
_sse_clients: list = []
_sse_lock = threading.Lock()

def _broadcast(event_type: str, data: dict):
    """Push an SSE event to all connected frontend clients. Thread-safe."""
    msg = f"event: {event_type}\ndata: {json.dumps(data)}\n\n"
    with _sse_lock:
        for q in list(_sse_clients):
            try:
                q.put_nowait(msg)
            except Exception:
                pass  # QueueFull or already closed — skip

@app.get("/events")
async def sse_events(request: Request):
    """
    Server-Sent Events stream.
    Frontend connects once; backend pushes events in real-time.
    API key passed as ?key= query param (EventSource limitation).

    Events: incident, recording_ready, camera_status, session_status, system_status
    """
    q: asyncio.Queue = asyncio.Queue(maxsize=64)
    with _sse_lock:
        _sse_clients.append(q)
    print(f"[SSE] Client connected ({len(_sse_clients)} total)")

    async def gen():
        try:
            yield "event: connected\ndata: {}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=15.0)
                    yield msg
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"  # prevent proxy/CDN timeout
        finally:
            with _sse_lock:
                if q in _sse_clients:
                    _sse_clients.remove(q)
            print(f"[SSE] Client disconnected ({len(_sse_clients)} remaining)")

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control":    "no-cache",
            "X-Accel-Buffering": "no",  # disable nginx buffering
        },
    )

# ─── STATE ────────────────────────────────────────────────────────────────────
cameras: dict        = {}
cameras_lock         = threading.Lock()
active_session: dict = {}
session_lock         = threading.Lock()

_incident_queue: dict = {}
_incident_queue_lock  = threading.Lock()

_removed_cameras: set = set()  # persisted to removed_cameras table

# ─── VAPID / WEB PUSH ─────────────────────────────────────────────────────────
_VAPID_KEY_FILE = os.environ.get(
    "VAPID_KEY_FILE",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "vapid_private.pem"),
)
_VAPID_CLAIMS   = {"sub": os.environ.get("VAPID_SUBJECT", "mailto:admin@proctorio.local")}
_push_subs: list  = []  # loaded from push_subscriptions table on startup
_push_subs_lock   = threading.Lock()

def _load_or_generate_vapid():
    if os.path.exists(_VAPID_KEY_FILE):
        with open(_VAPID_KEY_FILE, "rb") as f:
            priv = load_pem_private_key(f.read(), password=None)
    else:
        priv = ec.generate_private_key(ec.SECP256R1())
        pem  = priv.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption())
        os.makedirs(os.path.dirname(_VAPID_KEY_FILE) or ".", exist_ok=True)
        with open(_VAPID_KEY_FILE, "wb") as f:
            f.write(pem)
        print(f"[Push] Generated VAPID key → {_VAPID_KEY_FILE}")
    pub_raw = priv.public_key().public_bytes(Encoding.X962, PublicFormat.UncompressedPoint)
    pub_b64 = base64.urlsafe_b64encode(pub_raw).rstrip(b"=").decode()
    return _VAPID_KEY_FILE, pub_b64

_vapid_key_path, VAPID_PUBLIC_KEY = _load_or_generate_vapid()
print(f"[Push] VAPID public key: {VAPID_PUBLIC_KEY[:24]}...")

def _send_push(title: str, body: str, data: dict = None):
    payload = json.dumps({"title": title, "body": body, "data": data or {}})
    with _push_subs_lock:
        subs = list(_push_subs)
    dead_endpoints = []
    for sub in subs:
        try:
            webpush(
                subscription_info=sub,
                data=payload,
                vapid_private_key=_vapid_key_path,
                vapid_claims=_VAPID_CLAIMS,
            )
        except WebPushException as e:
            if e.response and e.response.status_code in (404, 410):
                ep = sub.get("endpoint")
                dead_endpoints.append(ep)
                try:
                    db_execute("DELETE FROM push_subscriptions WHERE endpoint=:ep", {"ep": ep})
                except Exception:
                    pass
            else:
                print(f"[Push] Send error: {e}")
        except Exception as e:
            print(f"[Push] Error: {e}")
    if dead_endpoints:
        with _push_subs_lock:
            _push_subs[:] = [s for s in _push_subs if s.get("endpoint") not in dead_endpoints]

# ─── RECORDING STATE ──────────────────────────────────────────────────────────
POST_EVENT_SECONDS   = 30.0
_last_incident: dict = {}
_rec_lock            = threading.Lock()

# ─── HELPERS ──────────────────────────────────────────────────────────────────
def _session_id() -> str:
    with session_lock:
        return active_session.get("session_id", "")

def _make_alert_state() -> dict:
    return {"lock": threading.Lock(), "per_student": {}}

# ─── DB LOGGING ───────────────────────────────────────────────────────────────
def log_incident(camera_id: str, incident_type: str, student_id: str, confidence: float):
    sess   = _session_id()
    doc_id = uuid.uuid4().hex[:32]

    with _incident_queue_lock:
        _incident_queue.setdefault(camera_id, []).append({
            "label":      incident_type,
            "session_id": sess,
        })

    try:
        db_insert(
            """INSERT INTO incidents
               (id, session_id, camera_id, incident_type, student_id,
                confidence, status, created_at, updated_at)
               VALUES (:id,:sess,:cam,:itype,:sid,:conf,'UNREVIEWED',NOW(),NOW())""",
            {"id": doc_id, "sess": sess, "cam": camera_id,
             "itype": incident_type, "sid": student_id,
             "conf": round(confidence, 4)}
        )
        print(f"[DB] Incident logged {doc_id} | {incident_type} | {student_id}")
    except Exception as e:
        print(f"[DB] Log error: {e}")

    now_t = time.time()
    with _rec_lock:
        _last_incident[camera_id] = now_t
    rec_remaining = round(POST_EVENT_SECONDS, 1)

    # Broadcast to all SSE clients immediately
    _broadcast("incident", {
        "id":            doc_id,
        "camera_id":     camera_id,
        "incident_type": incident_type,
        "student_id":    student_id,
        "confidence":    round(confidence, 4),
        "session_id":    sess,
        "timestamp":     datetime.now(timezone.utc).isoformat(),
    })
    _broadcast("system_status", {
        "is_recording":        True,
        "recording_label":     camera_id,
        "recording_remaining": rec_remaining,
    })

    conf_pct = f"{round(confidence * 100)}%" if confidence else ""
    threading.Thread(
        target=_send_push,
        args=(f"⚠ Incident – {student_id or 'Student'}",
              f"{incident_type} {conf_pct} · {camera_id}",
              {"incident_type": incident_type, "camera_id": camera_id}),
        daemon=True,
    ).start()

# ─── ALERT LOGIC ──────────────────────────────────────────────────────────────
def _process_alerts(cam_id: str, dets: list, now: float, alert_state: dict):
    triggered = []
    with alert_state["lock"]:
        per_student = alert_state["per_student"]
        for d in dets:
            sid  = d.get("student_id", "S0")
            lbl  = d.get("label", "")
            conf = float(d.get("conf", 0))
            if lbl not in SUSPICIOUS_CLASSES:
                continue

            is_body  = lbl in {"hand-sus", "head-lookover-forward-sus",
                                "head-lookover-left-sus", "head-lookover-right-sus",
                                "body-shift-sus"}
            conf_imm = CONF_IMMEDIATE_BODY if is_body else CONF_IMMEDIATE
            conf_sus = CONF_SUSTAINED_BODY if is_body else CONF_SUSTAINED
            if conf < conf_sus:
                continue

            classes = per_student.setdefault(sid, {})
            st = classes.setdefault(lbl, {"start": None, "last_log": 0.0, "peak_conf": 0.0})
            st["peak_conf"] = max(st["peak_conf"], conf)

            if conf >= conf_imm and (now - st["last_log"]) >= COOLDOWN_SECONDS:
                st["last_log"] = now; st["start"] = None
                peak = st["peak_conf"]; st["peak_conf"] = 0.0
                triggered.append((sid, lbl, peak, "IMMEDIATE"))
                continue

            if st["start"] is None:
                st["start"] = now
            if (now - st["start"]) >= SUSTAINED_SECONDS and \
               (now - st["last_log"]) >= COOLDOWN_SECONDS:
                st["last_log"] = now; st["start"] = None
                peak = st["peak_conf"]; st["peak_conf"] = 0.0
                triggered.append((sid, lbl, peak, "SUSTAINED"))

    for sid, lbl, peak_conf, tier in triggered:
        print(f"[Alert:{cam_id}] {tier} | {sid} | {lbl} | conf={peak_conf:.2f}")
        threading.Thread(
            target=log_incident,
            args=(cam_id, lbl, sid, peak_conf),
            daemon=True,
        ).start()

# ─── ROUTES — STATUS ──────────────────────────────────────────────────────────
@app.get("/status")
def get_status():
    with cameras_lock:
        cam_list = [{"camera_id": c["camera_id"], "status": c["status"],
                     "url": c.get("url", "")} for c in cameras.values()]
    with session_lock:
        sess = dict(active_session)
    now = time.time()
    with _rec_lock:
        active_recs = [(cid, t) for cid, t in _last_incident.items()
                       if (now - t) < POST_EVENT_SECONDS]
    is_recording = bool(active_recs)
    if active_recs:
        lead_cam, lead_t = max(active_recs, key=lambda x: x[1])
        recording_remaining = round(POST_EVENT_SECONDS - (now - lead_t), 1)
        recording_label     = lead_cam
    else:
        recording_remaining = 0
        recording_label     = ""

    return {
        "ok":                  True,
        "cameras":             cam_list,
        "session":             sess,
        "uptime":              round(now - _start_time, 1),
        "is_recording":        is_recording,
        "recording_remaining": recording_remaining,
        "recording_label":     recording_label,
        "students_tracked":    0,
        "system_status":       "LIVE",
        "sse_clients":         len(_sse_clients),
    }

# ─── ROUTES — CAMERAS ─────────────────────────────────────────────────────────
@app.get("/cameras")
def list_cameras():
    with cameras_lock:
        cam_list = [
            {"camera_id": c["camera_id"], "type": c["type"],
             "url": c.get("url", ""), "ip": c.get("ip", ""),
             "status": c["status"], "bridge_id": c.get("bridge_id", ""),
             "detecting": True, "viewing": True}
            for c in cameras.values()
        ]
    return {"cameras": cam_list,
            "view_camera_id": cam_list[0]["camera_id"] if cam_list else ""}

@app.get("/cameras/config")
def get_camera_config(bridge_id: str = FQuery(default="")):
    """Polled by bridge.py — returns RTSP cameras assigned to this bridge."""
    with cameras_lock:
        cam_list = [
            {"camera_id": c["camera_id"], "url": c["url"]}
            for c in cameras.values()
            if c.get("type") == "rtsp" and c.get("url", "").startswith("rtsp://")
            and (not bridge_id or c.get("bridge_id", "") == bridge_id)
        ]
    return {"cameras": cam_list}

class AddCameraBody(BaseModel):
    rtsp_url:  str
    camera_id: str = ""
    bridge_id: str = ""

@app.post("/cameras/add")
def add_camera(body: AddCameraBody):
    import urllib.parse
    url = body.rtsp_url.strip()
    if not url.startswith("rtsp://"):
        return {"ok": False, "error": "URL must start with rtsp://"}
    try:    ip = urllib.parse.urlparse(url).hostname or "unknown"
    except: ip = "unknown"
    cid = body.camera_id.strip() or None
    bid = body.bridge_id.strip()
    with cameras_lock:
        for c in cameras.values():
            if c.get("url") == url:
                return {"ok": True, "camera_id": c["camera_id"],
                        "status": c["status"], "url": url}
        if cid is None:
            n   = sum(1 for c in cameras.values() if c["type"] == "rtsp")
            cid = f"rtsp_cam_{n + 1:02d}"
        cameras[cid] = {
            "camera_id": cid, "type": "rtsp", "url": url,
            "ip": ip, "status": "PENDING", "bridge_id": bid,
            "alert": _make_alert_state(),
        }
    try:
        db_insert(
            "INSERT INTO cameras (camera_id,type,url,ip,status,bridge_id) "
            "VALUES (:cid,'rtsp',:url,:ip,'PENDING',:bid) "
            "ON DUPLICATE KEY UPDATE url=:url, status='PENDING', bridge_id=:bid",
            {"cid": cid, "url": url, "ip": ip, "bid": bid}
        )
    except Exception as e:
        print(f"[DB] Camera insert error: {e}")
    print(f"[Camera] Registered {cid} → {url}")
    return {"ok": True, "camera_id": cid, "status": "PENDING", "url": url}

class AddLocalCameraBody(BaseModel):
    camera_id: str = "webcam_local"
    bridge_id: str = ""

@app.post("/cameras/add_local")
def add_local_camera(body: AddLocalCameraBody = AddLocalCameraBody()):
    cid = body.camera_id or "webcam_local"
    bid = body.bridge_id or ""
    with cameras_lock:
        if cid not in cameras:
            cameras[cid] = {
                "camera_id": cid, "type": "webcam",
                "url": f"webcam://{cid}", "ip": "local",
                "status": "CONNECTED", "bridge_id": bid,
                "alert": _make_alert_state(),
            }
    try:
        db_insert(
            "INSERT INTO cameras (camera_id,type,url,ip,status,bridge_id) "
            "VALUES (:cid,'webcam',:url,'local','CONNECTED',:bid) "
            "ON DUPLICATE KEY UPDATE status='CONNECTED', bridge_id=:bid",
            {"cid": cid, "url": f"webcam://{cid}", "bid": bid}
        )
    except Exception as e:
        print(f"[DB] add_local error: {e}")
    print(f"[Camera] Local webcam registered: {cid}")
    _broadcast("camera_status", {"camera_id": cid, "status": "CONNECTED"})
    return {"ok": True, "camera_id": cid, "status": "CONNECTED"}

@app.post("/cameras/{camera_id}/set_view")
def set_view(camera_id: str):
    with cameras_lock:
        if camera_id not in cameras:
            return {"ok": False, "error": "Not found"}
    return {"ok": True, "view_camera_id": camera_id}

@app.delete("/cameras/{camera_id}")
def remove_camera(camera_id: str):
    with cameras_lock:
        cam = cameras.pop(camera_id, None)
    if cam is None:
        return {"ok": False, "error": f"Camera '{camera_id}' not found"}
    _removed_cameras.add(camera_id)
    try:
        db_execute("DELETE FROM cameras WHERE camera_id=:cid", {"cid": camera_id})
        db_insert(
            "INSERT INTO removed_cameras (camera_id) VALUES (:cid) "
            "ON DUPLICATE KEY UPDATE removed_at=NOW()",
            {"cid": camera_id}
        )
    except Exception as e:
        print(f"[DB] Camera delete error: {e}")
    with _rec_lock:
        _last_incident.pop(camera_id, None)
    _broadcast("camera_status", {"camera_id": camera_id, "status": "REMOVED"})
    print(f"[Camera] Removed {camera_id}")
    return {"ok": True, "camera_id": camera_id}

# ─── ROUTES — PUSH ────────────────────────────────────────────────────────────
@app.get("/push/vapid-public-key")
def get_vapid_public_key():
    return {"key": VAPID_PUBLIC_KEY}

@app.post("/push/subscribe")
async def push_subscribe(request: Request):
    body = await request.json()
    sub  = body.get("subscription") or body
    if not sub or not sub.get("endpoint"):
        return {"ok": False, "error": "Missing subscription"}
    with _push_subs_lock:
        endpoints = {s.get("endpoint") for s in _push_subs}
        if sub["endpoint"] not in endpoints:
            _push_subs.append(sub)
    try:
        db_insert(
            "INSERT INTO push_subscriptions (endpoint, sub_json) VALUES (:ep, :js) "
            "ON DUPLICATE KEY UPDATE sub_json=:js",
            {"ep": sub["endpoint"], "js": json.dumps(sub)}
        )
    except Exception as e:
        print(f"[Push] DB subscribe error: {e}")
    print(f"[Push] Subscribed: {sub['endpoint'][:40]}... ({len(_push_subs)} total)")
    return {"ok": True}

@app.post("/push/unsubscribe")
async def push_unsubscribe(request: Request):
    body     = await request.json()
    endpoint = (body.get("subscription") or {}).get("endpoint") or body.get("endpoint")
    if endpoint:
        with _push_subs_lock:
            _push_subs[:] = [s for s in _push_subs if s.get("endpoint") != endpoint]
        try:
            db_execute("DELETE FROM push_subscriptions WHERE endpoint=:ep", {"ep": endpoint})
        except Exception as e:
            print(f"[Push] DB unsubscribe error: {e}")
    return {"ok": True}

# ─── ROUTES — SESSION ─────────────────────────────────────────────────────────
class SessionBody(BaseModel):
    examiner: str = ""
    subject:  str = ""
    room:     str = ""
    notes:    str = ""

@app.get("/session")
def get_session():
    with session_lock:
        return dict(active_session)

@app.post("/session")
def create_session(body: SessionBody):
    sid = f"SESS-{datetime.now().strftime('%Y%m%d')}-{uuid.uuid4().hex[:4].upper()}"
    with session_lock:
        active_session.update({
            "session_id": sid, "examiner": body.examiner,
            "subject": body.subject, "room": body.room,
            "notes": body.notes,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "active": True,
        })
    try:
        db_insert(
            "INSERT INTO sessions (id,examiner,subject,room,notes,started_at,active) "
            "VALUES (:id,:ex,:sub,:room,:notes,NOW(),TRUE)",
            {"id": sid, "ex": body.examiner, "sub": body.subject,
             "room": body.room, "notes": body.notes}
        )
    except Exception as e:
        print(f"[DB] Session insert error: {e}")
    _broadcast("session_status", {
        "session_id": sid, "active": True,
        "started_at": active_session["started_at"],
    })
    print(f"[Session] Started {sid}")
    return dict(active_session)

@app.delete("/session")
def end_session():
    with session_lock:
        active_session["active"] = False
        sid = active_session.get("session_id", "")
    try:
        db_execute("UPDATE sessions SET active=FALSE, ended_at=NOW() WHERE id=:id", {"id": sid})
    except Exception as e:
        print(f"[DB] Session end error: {e}")
    _broadcast("session_status", {
        "session_id": sid, "active": False,
        "ended_at": datetime.now(timezone.utc).isoformat(),
    })
    return {"ok": True}

# ─── ROUTES — INCIDENTS ───────────────────────────────────────────────────────
@app.get("/incidents")
def get_incidents(session_id: str = FQuery(default="")):
    try:
        if session_id:
            rows = db_execute(
                "SELECT * FROM incidents WHERE session_id=:sid ORDER BY created_at DESC",
                {"sid": session_id}
            )
        else:
            rows = db_execute("SELECT * FROM incidents ORDER BY created_at DESC LIMIT 100")
        return [{
            "id":            r["id"],
            "camera_id":     r["camera_id"],
            "incident_type": r["incident_type"],
            "student_id":    r["student_id"],
            "confidence":    r["confidence"],
            "status":        r["status"],
            "session_id":    r["session_id"],
            "created_at":    str(r["created_at"]),
            "timestamp":     str(r["created_at"]),
        } for r in (rows or [])]
    except Exception as e:
        print(f"[DB] Incidents fetch error: {e}")
        return []

@app.patch("/incidents/{incident_id}/review")
def mark_reviewed(incident_id: str):
    try:
        db_execute(
            "UPDATE incidents SET status='REVIEWED', updated_at=NOW() WHERE id=:id",
            {"id": incident_id}
        )
        return {"ok": True}
    except Exception as e:
        return {"ok": False, "error": str(e)}

# ─── ROUTES — RECORDINGS ──────────────────────────────────────────────────────
@app.get("/recordings")
def get_recordings(session_id: str = FQuery(default="")):
    try:
        if session_id:
            rows = db_execute(
                "SELECT * FROM recordings WHERE session_id=:sid ORDER BY created_at DESC",
                {"sid": session_id}
            )
        else:
            rows = db_execute(
                "SELECT * FROM recordings ORDER BY created_at DESC LIMIT 100"
            )
        return {"recordings": [{
            "id":           r["id"],
            "session_id":   r["session_id"],
            "camera_id":    r["camera_id"],
            "label":        r["incident_type"],
            "url":          r.get("gcs_url") or "",
            "gcs_url":      r.get("gcs_url") or "",
            "filename":     r.get("filename") or "",
            "created_at":   str(r["created_at"]),
            "timestamp":    str(r["created_at"]),
        } for r in (rows or [])]}
    except Exception as e:
        print(f"[DB] Recordings fetch error: {e}")
        return {"recordings": []}

class RegisterClipBody(BaseModel):
    camera_id:     str
    incident_type: str
    student_id:    str   = "S0"
    confidence:    float = 0.0
    gcs_url:       str   = ""
    filename:      str   = ""

@app.post("/recordings/register")
def register_recording(body: RegisterClipBody):
    """Called by bridge.py after a clip is uploaded to GCS."""
    sess   = _session_id()
    doc_id = uuid.uuid4().hex[:32]
    try:
        db_insert(
            """INSERT INTO recordings
               (id, session_id, camera_id, incident_type, student_id,
                confidence, gcs_url, filename, created_at)
               VALUES (:id,:sess,:cam,:itype,:sid,:conf,:gcs,:fname,NOW())""",
            {"id": doc_id, "sess": sess, "cam": body.camera_id,
             "itype": body.incident_type, "sid": body.student_id,
             "conf": round(body.confidence, 4),
             "gcs": body.gcs_url, "fname": body.filename}
        )
        print(f"[DB] Clip registered {doc_id} | gcs={body.gcs_url or '—'}")
        _broadcast("recording_ready", {
            "id":           doc_id,
            "session_id":   sess,
            "camera_id":    body.camera_id,
            "incident_type": body.incident_type,
            "gcs_url":      body.gcs_url,
            "filename":     body.filename,
            "timestamp":    datetime.now(timezone.utc).isoformat(),
        })
        return {"ok": True, "id": doc_id}
    except Exception as e:
        print(f"[DB] Clip register error: {e}")
        return {"ok": False, "error": str(e)}

# ─── ROUTES — DETECTIONS ──────────────────────────────────────────────────────
class DetectionsBody(BaseModel):
    camera_id:  str
    timestamp:  str
    detections: list
    frame:      str | None = None

@app.post("/detections")
def receive_detections(body: DetectionsBody):
    cam_id = body.camera_id
    now    = time.time()

    if cam_id in _removed_cameras:
        return {"ok": True, "camera_id": cam_id, "detections": 0, "ignored": True}

    status_changed = False
    with cameras_lock:
        if cam_id not in cameras:
            cameras[cam_id] = {
                "camera_id": cam_id, "type": "rtsp",
                "url": f"agent://{cam_id}", "ip": "agent",
                "status": "CONNECTED", "bridge_id": "",
                "alert": _make_alert_state(),
            }
            print(f"[Agent] Auto-registered: {cam_id}")
            status_changed = True
        elif cameras[cam_id]["status"] != "CONNECTED":
            cameras[cam_id]["status"] = "CONNECTED"
            status_changed = True
        alert_state = cameras[cam_id]["alert"]

    if status_changed:
        _broadcast("camera_status", {"camera_id": cam_id, "status": "CONNECTED"})

    parsed = []
    for i, p in enumerate(body.detections):
        bbox    = p.get("bbox") or [0, 0, 0, 0]
        x, y, w, h = bbox if len(bbox) == 4 else (0, 0, 0, 0)
        label   = p.get("label", "")
        conf    = float(p.get("conf", 0))
        parsed.append({
            "label":      label,
            "conf":       conf,
            "student_id": f"S{i+1}",
            "suspicious": label in SUSPICIOUS_CLASSES and conf >= CONF_SUSTAINED,
        })

    _process_alerts(cam_id, parsed, now, alert_state)

    response = {"ok": True, "camera_id": cam_id, "detections": len(parsed)}
    with _incident_queue_lock:
        if cam_id in _incident_queue and _incident_queue[cam_id]:
            inc = _incident_queue[cam_id].pop(0)
            response["incident"]       = True
            response["incident_label"] = inc["label"]
            response["session_id"]     = inc["session_id"]
    return response

# ─── ROUTES — SEAT ZONES ──────────────────────────────────────────────────────
@app.get("/seat_zones")
def get_seat_zones():
    try:
        rows = db_execute("SELECT * FROM seat_zones")
        return {"zones": list(rows or [])}
    except Exception:
        return {"zones": []}

@app.post("/seat_zones")
def save_seat_zones(payload: dict):
    zones = payload.get("zones", [])
    try:
        db_execute("DELETE FROM seat_zones")
        for z in zones:
            db_insert(
                "INSERT INTO seat_zones (id,label,x,y,w,h,student_num,student_name) "
                "VALUES (:id,:lbl,:x,:y,:w,:h,:snum,:sname)",
                {"id": z.get("id", ""), "lbl": z.get("label", ""),
                 "x": z.get("x", 0), "y": z.get("y", 0),
                 "w": z.get("w", 0), "h": z.get("h", 0),
                 "snum": z.get("student_num", ""), "sname": z.get("student_name", "")}
            )
        return {"ok": True, "count": len(zones)}
    except Exception as e:
        return {"ok": False, "error": str(e)}

@app.get("/seat_statuses")
def get_seat_statuses():
    try:
        rows = db_execute("SELECT * FROM seat_zones")
        statuses = {r["id"]: {
            "status":       "normal",
            "student_id":   r.get("student_num", ""),
            "student_name": r.get("student_name", ""),
        } for r in (rows or [])}
        return {"statuses": statuses}
    except Exception:
        return {"statuses": {}}

# ─── STARTUP ──────────────────────────────────────────────────────────────────
_start_time = time.time()

def _init_db():
    """Create all tables idempotently. Runs once at startup."""
    table_stmts = [
        """CREATE TABLE IF NOT EXISTS cameras (
            camera_id  VARCHAR(64)  PRIMARY KEY,
            type       VARCHAR(16)  NOT NULL DEFAULT 'rtsp',
            url        VARCHAR(512) NOT NULL,
            ip         VARCHAR(64)  NOT NULL DEFAULT '',
            status     VARCHAR(32)  NOT NULL DEFAULT 'PENDING',
            bridge_id  VARCHAR(64)  NOT NULL DEFAULT '',
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
        )""",
        """CREATE TABLE IF NOT EXISTS sessions (
            id          VARCHAR(64) PRIMARY KEY,
            examiner    VARCHAR(128) DEFAULT '',
            subject     VARCHAR(128) DEFAULT '',
            room        VARCHAR(64)  DEFAULT '',
            notes       TEXT,
            started_at  DATETIME DEFAULT CURRENT_TIMESTAMP,
            ended_at    DATETIME,
            active      BOOLEAN NOT NULL DEFAULT TRUE
        )""",
        """CREATE TABLE IF NOT EXISTS incidents (
            id            VARCHAR(32)  PRIMARY KEY,
            session_id    VARCHAR(64)  NOT NULL,
            camera_id     VARCHAR(64)  NOT NULL,
            incident_type VARCHAR(128) NOT NULL,
            student_id    VARCHAR(64)  DEFAULT '',
            confidence    FLOAT        DEFAULT 0.0,
            status        VARCHAR(32)  NOT NULL DEFAULT 'UNREVIEWED',
            recording_id  VARCHAR(32)  DEFAULT NULL,
            created_at    DATETIME DEFAULT CURRENT_TIMESTAMP,
            updated_at    DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
        )""",
        """CREATE TABLE IF NOT EXISTS recordings (
            id            VARCHAR(32)  PRIMARY KEY,
            session_id    VARCHAR(64)  NOT NULL,
            camera_id     VARCHAR(64)  NOT NULL,
            incident_type VARCHAR(128) DEFAULT '',
            student_id    VARCHAR(64)  DEFAULT '',
            confidence    FLOAT        DEFAULT 0.0,
            gcs_url       TEXT,
            filename      VARCHAR(256) DEFAULT '',
            created_at    DATETIME DEFAULT CURRENT_TIMESTAMP
        )""",
        """CREATE TABLE IF NOT EXISTS seat_zones (
            id           VARCHAR(64)  PRIMARY KEY,
            label        VARCHAR(128) DEFAULT '',
            x FLOAT, y FLOAT, w FLOAT, h FLOAT,
            student_num  VARCHAR(64)  DEFAULT '',
            student_name VARCHAR(128) DEFAULT ''
        )""",
        """CREATE TABLE IF NOT EXISTS removed_cameras (
            camera_id  VARCHAR(64) PRIMARY KEY,
            removed_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )""",
        """CREATE TABLE IF NOT EXISTS push_subscriptions (
            endpoint   VARCHAR(512) PRIMARY KEY,
            sub_json   TEXT NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )""",
    ]
    for sql in table_stmts:
        try:
            db_execute(sql)
        except Exception as e:
            print(f"[DB] Table init error: {e}")

    # Add indexes — MySQL silently fails if they already exist; catch and ignore
    for idx, tbl, col in [
        ("idx_inc_session",  "incidents",  "session_id"),
        ("idx_inc_camera",   "incidents",  "camera_id"),
        ("idx_rec_session",  "recordings", "session_id"),
    ]:
        try:
            db_execute(f"CREATE INDEX {idx} ON {tbl} ({col})")
        except Exception:
            pass  # already exists

    # Migrate: add bridge_id column to cameras if missing (for existing DBs)
    try:
        db_execute("ALTER TABLE cameras ADD COLUMN bridge_id VARCHAR(64) NOT NULL DEFAULT ''")
    except Exception:
        pass  # already exists

    print("[DB] All tables ready")


def _load_startup_state():
    # Cameras
    try:
        rows = db_execute("SELECT * FROM cameras")
        with cameras_lock:
            for r in (rows or []):
                cameras[r["camera_id"]] = {
                    "camera_id": r["camera_id"],
                    "type":      r["type"],
                    "url":       r["url"],
                    "ip":        r["ip"],
                    "status":    "PENDING",
                    "bridge_id": r.get("bridge_id", ""),
                    "alert":     _make_alert_state(),
                }
        print(f"[DB] Loaded {len(rows or [])} cameras")
    except Exception as e:
        print(f"[DB] Camera load error: {e}")

    # Removed cameras (persistent tombstone set)
    try:
        rows = db_execute("SELECT camera_id FROM removed_cameras")
        _removed_cameras.update(r["camera_id"] for r in (rows or []))
        print(f"[DB] Loaded {len(_removed_cameras)} removed cameras")
    except Exception as e:
        print(f"[DB] Removed cameras load error: {e}")

    # Push subscriptions
    try:
        rows = db_execute("SELECT sub_json FROM push_subscriptions")
        with _push_subs_lock:
            for r in (rows or []):
                try:
                    _push_subs.append(json.loads(r["sub_json"]))
                except Exception:
                    pass
        print(f"[DB] Loaded {len(_push_subs)} push subscriptions")
    except Exception as e:
        print(f"[DB] Push subs load error: {e}")


_init_db()
_load_startup_state()
print("[Server] Proctorio Backend ready")

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")
