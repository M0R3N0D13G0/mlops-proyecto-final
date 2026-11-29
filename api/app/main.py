"""
API de inferencia - Proyecto Final MLOps.
MLflow es la fuente de verdad: se carga el modelo con alias @production y se
recarga sin redespliegue cuando el alias cambia (sondeo periodico o /admin/reload).
"""
import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Optional

import pandas as pd
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("inference-api")

MODEL_NAME = os.getenv("MODEL_NAME", "house-price")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "production")
RELOAD_INTERVAL = int(os.getenv("RELOAD_INTERVAL_SECONDS", "60"))
NUM_COLS = ["bed", "bath", "acre_lot", "house_size"]
CAT_COLS = ["status", "state", "city"]
FEATURES = NUM_COLS + CAT_COLS

# ---------------- Metricas Prometheus ----------------
REQUESTS = Counter("predict_requests_total", "Peticiones de inferencia", ["status"])
LATENCY = Histogram("predict_latency_seconds", "Latencia de inferencia (s)",
                    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5))
MODEL_VERSION = Gauge("model_version_loaded", "Version del modelo cargado")
MODEL_LOADED = Gauge("model_loaded", "1 si hay un modelo cargado")
RELOADS = Counter("model_reloads_total", "Intentos de recarga del modelo", ["result"])


# ---------------- Gestion del modelo ----------------
class ModelHolder:
    """Guarda el modelo activo. La recarga descarga el nuevo modelo FUERA del lock
    y solo hace el intercambio (swap) bajo el lock: las peticiones en curso
    siguen usando su referencia y nunca ven un estado intermedio. Si la descarga
    falla, se conserva el modelo anterior (fallback)."""

    def __init__(self):
        self.model = None
        self.version = None
        self.lock = threading.Lock()

    def get(self):
        with self.lock:
            return self.model, self.version

    def refresh(self, force=False):
        import mlflow.pyfunc
        from mlflow import MlflowClient
        try:
            mv = MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
        except Exception as e:
            RELOADS.labels("error").inc()
            log.warning("No se pudo consultar el alias @%s: %s", MODEL_ALIAS, e)
            return False
        if not force and mv.version == self.version:
            return False
        try:
            # Se carga por numero de version (resuelto desde el alias) para evitar
            # carreras si el alias cambia durante la descarga.
            new_model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{mv.version}")
        except Exception as e:
            RELOADS.labels("error").inc()
            log.error("Fallo la descarga de la version %s; se mantiene la %s: %s",
                      mv.version, self.version, e)
            return False
        with self.lock:
            self.model, self.version = new_model, mv.version
        MODEL_VERSION.set(int(mv.version))
        MODEL_LOADED.set(1)
        RELOADS.labels("success").inc()
        log.info("Modelo %s version %s cargado (@%s)", MODEL_NAME, mv.version, MODEL_ALIAS)
        return True


holder = ModelHolder()


def _watcher():
    while True:
        holder.refresh()
        time.sleep(RELOAD_INTERVAL)


# ---------------- Registro de inferencias en RAW_DATA ----------------
_pool = None
_pool_lock = threading.Lock()


def _get_pool():
    global _pool
    with _pool_lock:
        if _pool is None:
            from psycopg2.pool import ThreadedConnectionPool
            _pool = ThreadedConnectionPool(
                1, 5, host=os.getenv("POSTGRES_HOST", "postgres"), dbname="raw_data",
                user=os.environ["POSTGRES_USER"], password=os.environ["POSTGRES_PASSWORD"],
                connect_timeout=5)
        return _pool


def _log_inference(payload, pred, version, latency_ms, status, error):
    try:
        pool = _get_pool()
        conn = pool.getconn()
        try:
            with conn, conn.cursor() as cur:
                cur.execute(
                    """INSERT INTO inference_logs (input_payload, predicted_price, model_version,
                           model_alias, latency_ms, status, error_message)
                       VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                    (json.dumps(payload), pred, version, MODEL_ALIAS, latency_ms, status, error))
        finally:
            pool.putconn(conn)
    except Exception as e:
        log.warning("No se pudo registrar la inferencia: %s", e)


# ---------------- API ----------------
@asynccontextmanager
async def lifespan(app):
    threading.Thread(target=_watcher, daemon=True).start()
    yield


app = FastAPI(title="API de inferencia - precio de propiedades", lifespan=lifespan)


class PropertyIn(BaseModel):
    bed: Optional[float] = Field(None, ge=0, le=30, description="Habitaciones")
    bath: Optional[float] = Field(None, ge=0, le=30, description="Banos")
    acre_lot: Optional[float] = Field(None, ge=0, le=1000, description="Terreno en acres")
    house_size: Optional[float] = Field(None, ge=100, le=50000, description="Area en pies cuadrados")
    status: str = Field("for_sale", min_length=1)
    state: str = Field(..., min_length=1)
    city: str = Field(..., min_length=1)

    model_config = {"json_schema_extra": {"example": {
        "bed": 3, "bath": 2, "acre_lot": 0.25, "house_size": 1600,
        "status": "for_sale", "state": "Connecticut", "city": "East Windsor"}}}


@app.get("/live")
def live():
    return {"status": "alive"}


@app.get("/health")
def health():
    model, version = holder.get()
    if model is None:
        raise HTTPException(status_code=503, detail="Modelo aun no cargado")
    return {"status": "ok", "model_name": MODEL_NAME, "model_alias": MODEL_ALIAS, "model_version": version}


@app.get("/model-info")
def model_info():
    _, version = holder.get()
    return {"model_name": MODEL_NAME, "model_alias": MODEL_ALIAS, "model_version": version,
            "reload_interval_seconds": RELOAD_INTERVAL}


@app.post("/predict")
def predict(item: PropertyIn, background: BackgroundTasks):
    model, version = holder.get()  # referencia local: inmune a recargas concurrentes
    payload = item.model_dump()
    if model is None:
        REQUESTS.labels("unavailable").inc()
        background.add_task(_log_inference, payload, None, None, 0.0, "error", "modelo no disponible")
        raise HTTPException(status_code=503, detail="Modelo no disponible todavia")
    t0 = time.perf_counter()
    try:
        df = pd.DataFrame([payload])[FEATURES]
        df[NUM_COLS] = df[NUM_COLS].astype(float)
        df[CAT_COLS] = df[CAT_COLS].fillna("missing").astype(str)
        pred = float(model.predict(df)[0])
    except Exception as e:
        elapsed = time.perf_counter() - t0
        LATENCY.observe(elapsed)
        REQUESTS.labels("error").inc()
        background.add_task(_log_inference, payload, None, version, elapsed * 1000, "error", str(e))
        raise HTTPException(status_code=500, detail=f"Error en la inferencia: {e}")
    elapsed = time.perf_counter() - t0
    LATENCY.observe(elapsed)
    REQUESTS.labels("success").inc()
    background.add_task(_log_inference, payload, pred, version, elapsed * 1000, "success", None)
    return {"predicted_price": round(pred, 2), "model_name": MODEL_NAME, "model_alias": MODEL_ALIAS,
            "model_version": version, "latency_ms": round(elapsed * 1000, 2)}


@app.post("/admin/reload")
def admin_reload(x_admin_token: str = Header(None)):
    if not x_admin_token or x_admin_token != os.getenv("API_ADMIN_TOKEN"):
        raise HTTPException(status_code=401, detail="Token administrativo invalido")
    changed = holder.refresh(force=True)
    _, version = holder.get()
    return {"reloaded": changed, "model_version": version}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
