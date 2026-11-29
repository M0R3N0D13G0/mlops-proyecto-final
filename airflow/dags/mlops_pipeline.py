"""
DAG principal - Proyecto Final MLOps (Nivel 4)
Ingesta incremental -> validaciones -> CLEAN_DATA -> decision de entrenamiento
-> MLflow -> comparacion con produccion -> promocion condicionada -> auditoria.
"""
import hashlib
import json
import logging
import os
import re
from datetime import datetime, timedelta
from urllib.parse import quote_plus

import numpy as np
import pandas as pd
import pendulum
from airflow.decorators import dag, task
from airflow.exceptions import AirflowFailException, AirflowSkipException
from airflow.operators.empty import EmptyOperator

log = logging.getLogger(__name__)

# ---------------- Configuracion ----------------
DATA_API_URL = os.getenv("DATA_API_URL", "http://data-api:80")
GROUP = int(os.getenv("GROUP_NUMBER", "1"))
MODEL_NAME = os.getenv("MODEL_NAME", "house-price")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "production")
EXPERIMENT = "house-price-training"

EXPECTED_COLS = ["brokered_by", "status", "price", "bed", "bath", "acre_lot",
                 "street", "city", "state", "zip_code", "house_size", "prev_sold_date"]
NUM_COLS = ["bed", "bath", "acre_lot", "house_size"]
CAT_COLS = ["status", "state", "city"]
FEATURES = NUM_COLS + CAT_COLS

# ---------------- Reglas de decision ----------------
MIN_NEW_ROWS = 1000      # minimo de filas limpias para considerar reentrenar
VOLUME_GROWTH = 0.20     # el lote aumenta el historico en >= 20 %
NEW_CAT_RATIO = 0.05     # > 5 % de filas con categorias nuevas
KS_THRESHOLD = 0.10      # estadistico KS a partir del cual hay drift
MAE_IMPROVEMENT = 0.03   # el candidato debe bajar el MAE al menos 3 %
RMSE_TOLERANCE = 0.01    # y no empeorar el RMSE mas de 1 %
MAX_TRAIN_ROWS = 200_000
MAX_TEST_ROWS = 60_000


# ---------------- Utilidades ----------------
def _engine(db):
    from sqlalchemy import create_engine
    user = os.environ["POSTGRES_USER"]
    pwd = quote_plus(os.environ["POSTGRES_PASSWORD"])
    return create_engine(f"postgresql+psycopg2://{user}:{pwd}@postgres:5432/{db}")


def _git_commit():
    m = re.search(r"[0-9a-f]{40}", os.path.realpath(__file__))
    return m.group(0) if m else "unknown"


def _batch_df(batch_id):
    from sqlalchemy import text
    with _engine("raw_data").connect() as c:
        payload = c.execute(
            text("SELECT raw_payload FROM raw_batches WHERE batch_id = :b ORDER BY id DESC LIMIT 1"),
            {"b": batch_id}).scalar()
    return pd.DataFrame(payload["data"])


def _clean_df(df):
    df = df.copy()
    for c in EXPECTED_COLS:
        if c not in df.columns:
            df[c] = None
    df = df[EXPECTED_COLS]
    for c in NUM_COLS + ["price"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.drop_duplicates()
    df = df[df["price"].between(10_000, 20_000_000)]
    df = df[df["bed"].isna() | df["bed"].between(0, 30)]
    df = df[df["bath"].isna() | df["bath"].between(0, 30)]
    df = df[df["house_size"].isna() | df["house_size"].between(100, 50_000)]
    df = df[df["acre_lot"].isna() | df["acre_lot"].between(0, 1_000)]
    for c in ["brokered_by", "street", "zip_code"]:
        df[c] = df[c].apply(lambda v: None if pd.isna(v) else str(int(v)) if isinstance(v, float) else str(v))
    for c in CAT_COLS + ["prev_sold_date"]:
        df[c] = df[c].apply(lambda v: None if pd.isna(v) else str(v).strip())
    return df


def _champion():
    from mlflow import MlflowClient
    try:
        return MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    except Exception:
        return None


def _load_split():
    df = pd.read_sql(f"SELECT id, price, {', '.join(FEATURES)} FROM clean_properties",
                     _engine("clean_data"))
    df[CAT_COLS] = df[CAT_COLS].fillna("missing").astype(str)
    test = df[df["id"] % 5 == 0]
    train = df[df["id"] % 5 != 0]
    if len(train) > MAX_TRAIN_ROWS:
        train = train.sample(MAX_TRAIN_ROWS, random_state=42)
    if len(test) > MAX_TEST_ROWS:
        test = test.sample(MAX_TEST_ROWS, random_state=42)
    return train[FEATURES], train["price"], test[FEATURES], test["price"]


def _metrics(y, p):
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    return {"mae": float(mean_absolute_error(y, p)),
            "rmse": float(np.sqrt(mean_squared_error(y, p))),
            "mape": float(np.mean(np.abs((y - p) / y))),
            "r2": float(r2_score(y, p))}


def _build_model():
    from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    pre = ColumnTransformer([
        ("num", "passthrough", NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50,
                              max_categories=40, sparse_output=False), CAT_COLS),
    ])
    reg = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08,
                                        max_leaf_nodes=63, random_state=42)
    return Pipeline([("pre", pre),
                     ("model", TransformedTargetRegressor(regressor=reg, func=np.log1p,
                                                          inverse_func=np.expm1))])


# ---------------- DAG ----------------
@dag(
    dag_id="mlops_pipeline_inmobiliario",
    schedule="*/15 * * * *",
    start_date=pendulum.datetime(2026, 11, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=1)},
    tags=["mlops", "proyecto-final"],
)
def mlops_pipeline():
    start = EmptyOperator(task_id="start")
    end = EmptyOperator(task_id="end", trigger_rule="none_failed_min_one_success")

    @task
    def fetch_batch_from_api():
        import requests
        resp = requests.get(f"{DATA_API_URL}/data", params={"group_number": GROUP}, timeout=180)
        if resp.status_code != 200:
            if 400 <= resp.status_code < 500:
                raise AirflowSkipException(f"La API no entrego lote ({resp.status_code}): {resp.text[:300]}")
            resp.raise_for_status()  # 5xx -> error -> reintento
        payload = resp.json()
        data = payload.get("data") or []
        if not data:
            raise AirflowSkipException("La API respondio sin registros: no hay mas lotes")
        batch_id = f"g{GROUP}-b{payload.get('batch_number')}"
        path = f"/tmp/{batch_id}-{datetime.utcnow():%Y%m%d%H%M%S}.json"
        with open(path, "w") as f:
            json.dump(payload, f)
        log.info("Lote %s recibido con %d registros", batch_id, len(data))
        return {"batch_id": batch_id, "path": path, "records": len(data)}

    @task
    def store_raw_batch(info):
        from sqlalchemy import text
        with open(info["path"]) as f:
            payload = json.load(f)
        data = payload["data"]
        payload_hash = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
        schema = {k: type(v).__name__ for k, v in data[0].items()}
        with _engine("raw_data").begin() as c:
            row = c.execute(text("""
                INSERT INTO raw_batches (group_id, batch_id, payload_hash, status, record_count,
                                         schema_snapshot, raw_payload)
                VALUES (:g, :b, :h, 'INGESTED', :n, CAST(:s AS JSONB), CAST(:p AS JSONB))
                ON CONFLICT (payload_hash) DO NOTHING RETURNING id"""),
                dict(g=GROUP, b=info["batch_id"], h=payload_hash, n=len(data),
                     s=json.dumps(schema), p=json.dumps(payload))).fetchone()
        os.remove(info["path"])
        if row is None:
            raise AirflowSkipException(f"El lote {info['batch_id']} ya existe (hash repetido); no se reprocesa")
        return info["batch_id"]

    @task
    def validate_schema(batch_id):
        df = _batch_df(batch_id)
        missing = [c for c in EXPECTED_COLS if c not in df.columns]
        extra = [c for c in df.columns if c not in EXPECTED_COLS]
        if "price" in missing:
            raise AirflowFailException("Falta la variable objetivo 'price': lote invalido")
        type_issues = []
        for c in NUM_COLS + ["price"]:
            if c in df.columns:
                parsed = pd.to_numeric(df[c], errors="coerce").notna().sum()
                if parsed < 0.95 * df[c].notna().sum():
                    type_issues.append(c)
        res = {"missing": missing, "extra": extra, "type_issues": type_issues}
        log.info("Validacion de esquema: %s", res)
        return res

    @task
    def validate_data_quality(batch_id):
        df = _batch_df(batch_id)
        price = pd.to_numeric(df["price"], errors="coerce")
        res = {
            "rows": int(len(df)),
            "duplicates": int(df.duplicated().sum()),
            "invalid_price": int((price.isna() | (price <= 0)).sum()),
            "extreme_price": int((price > 20_000_000).sum()),
            "null_pct": {c: round(float(v), 4) for c, v in df.isna().mean().items()},
        }
        valid_ratio = 1 - res["invalid_price"] / max(res["rows"], 1)
        res["quality_ok"] = bool(res["rows"] > 0 and valid_ratio >= 0.8)
        log.info("Calidad del lote: %s", res)
        return res

    @task
    def detect_new_categories(batch_id):
        df = _batch_df(batch_id)
        eng = _engine("clean_data")
        affected = pd.Series(False, index=df.index)
        new_by_col = {}
        for c in CAT_COLS:
            known = set(pd.read_sql(f"SELECT DISTINCT {c} FROM clean_properties", eng)[c].dropna())
            if not known or c not in df.columns:
                new_by_col[c] = 0
                continue
            vals = df[c].dropna().astype(str).str.strip()
            new_by_col[c] = int(len(set(vals) - known))
            affected |= df[c].notna() & ~df[c].astype(str).str.strip().isin(known)
        res = {"new_by_col": new_by_col, "new_count": int(sum(new_by_col.values())),
               "affected_ratio": round(float(affected.mean()) if len(df) else 0.0, 4)}
        log.info("Categorias nuevas: %s", res)
        return res

    @task
    def detect_data_drift(batch_id):
        from scipy.stats import ks_2samp
        new_df = _clean_df(_batch_df(batch_id))
        eng = _engine("clean_data")
        hist_rows = int(pd.read_sql("SELECT COUNT(*) AS n FROM clean_properties", eng)["n"][0])
        if hist_rows == 0:
            return {"hist_rows": 0, "ks": {}, "drift_cols": []}
        cols = NUM_COLS + ["price"]
        hist = pd.read_sql(f"SELECT {', '.join(cols)} FROM clean_properties ORDER BY random() LIMIT 50000", eng)
        ks = {}
        for c in cols:
            new, old = new_df[c].dropna(), hist[c].dropna()
            if len(new) > 100 and len(old) > 100:
                ks[c] = round(float(ks_2samp(new, old).statistic), 4)
        drift_cols = [c for c, s in ks.items() if s > KS_THRESHOLD]
        res = {"hist_rows": hist_rows, "ks": ks, "drift_cols": drift_cols}
        log.info("Drift: %s", res)
        return res

    @task
    def preprocess_data(batch_id):
        from sqlalchemy import text
        clean = _clean_df(_batch_df(batch_id))
        clean["batch_id"] = batch_id
        eng = _engine("clean_data")
        with eng.begin() as c:  # idempotente ante reintentos
            c.execute(text("DELETE FROM clean_properties WHERE batch_id = :b"), {"b": batch_id})
        clean.to_sql("clean_properties", eng, if_exists="append", index=False,
                     method="multi", chunksize=5000)
        total = int(pd.read_sql("SELECT COUNT(*) AS n FROM clean_properties", eng)["n"][0])
        with _engine("raw_data").begin() as c:
            c.execute(text("UPDATE raw_batches SET status = 'PROCESSED' WHERE batch_id = :b"), {"b": batch_id})
        res = {"clean_rows": int(len(clean)), "total_clean": total}
        log.info("Preprocesamiento: %s", res)
        return res

    @task.branch
    def decide_training(quality, cats, drift, prep, **context):
        new_rows = prep["clean_rows"]
        hist_rows = prep["total_clean"] - new_rows
        reasons = []
        skip_reason = "sin cambios relevantes de distribucion, categorias ni volumen"
        if not quality["quality_ok"]:
            skip_reason = "el lote no paso la validacion de calidad"
        elif _champion() is None:
            reasons.append("linea base inicial: no existe modelo productivo")
        elif new_rows < MIN_NEW_ROWS:
            skip_reason = f"lote pequeno ({new_rows} filas limpias < {MIN_NEW_ROWS})"
        else:
            if drift["drift_cols"]:
                reasons.append(f"drift en {', '.join(drift['drift_cols'])} (KS > {KS_THRESHOLD})")
            if cats["affected_ratio"] > NEW_CAT_RATIO:
                reasons.append(f"categorias nuevas en {cats['affected_ratio']:.1%} de las filas")
            growth = new_rows / max(hist_rows, 1)
            if growth >= VOLUME_GROWTH:
                reasons.append(f"el volumen acumulado crece {growth:.0%}")
        train = bool(reasons)
        reason = "; ".join(reasons) if train else skip_reason
        context["ti"].xcom_push(key="decision", value={"train": train, "reason": reason})
        log.info("Decision de entrenamiento: %s -> %s", train, reason)
        return "train_candidate_model" if train else "skip_training"

    @task
    def skip_training(**context):
        d = context["ti"].xcom_pull(task_ids="decide_training", key="decision")
        log.info("No se entrena: %s", d["reason"])
        return d["reason"]

    @task
    def train_candidate_model(**context):
        import mlflow
        import mlflow.sklearn
        ti = context["ti"]
        decision = ti.xcom_pull(task_ids="decide_training", key="decision")
        batch_id = ti.xcom_pull(task_ids="store_raw_batch")
        batches = pd.read_sql("SELECT DISTINCT batch_id FROM clean_properties",
                              _engine("clean_data"))["batch_id"].tolist()
        X_train, y_train, _, _ = _load_split()
        model = _build_model()
        mlflow.set_experiment(EXPERIMENT)
        with mlflow.start_run(run_name=f"candidate-{batch_id}") as run:
            mlflow.set_tags({"batch_id": batch_id, "batches_used": ",".join(sorted(batches)),
                             "git_commit": _git_commit(), "train_reason": decision["reason"],
                             "dag_run_id": context["run_id"]})
            mlflow.log_params({"model": "HistGradientBoostingRegressor", "target_transform": "log1p",
                               "max_iter": 300, "learning_rate": 0.08, "max_leaf_nodes": 63,
                               "onehot_min_frequency": 50, "onehot_max_categories": 40,
                               "features": ",".join(FEATURES), "train_rows": len(X_train)})
            model.fit(X_train, y_train)
            mlflow.log_metrics({f"train_{k}": v for k, v in _metrics(y_train, model.predict(X_train)).items()})
            mlflow.sklearn.log_model(model, "model", input_example=X_train.head(3))
        return run.info.run_id

    @task
    def evaluate_candidate_model(cand_run_id):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import mlflow
        import mlflow.sklearn
        _, _, X_test, y_test = _load_split()
        model = mlflow.sklearn.load_model(f"runs:/{cand_run_id}/model")
        pred = np.clip(model.predict(X_test), 1, None)
        m = _metrics(y_test, pred)
        with mlflow.start_run(run_id=cand_run_id):
            mlflow.log_metrics({f"test_{k}": v for k, v in m.items()})
            fig, ax = plt.subplots(1, 2, figsize=(11, 4))
            ax[0].scatter(y_test, pred, s=2, alpha=0.3)
            ax[0].set_xscale("log"); ax[0].set_yscale("log")
            ax[0].set_title("Real vs predicho"); ax[0].set_xlabel("real"); ax[0].set_ylabel("predicho")
            ax[1].hist(np.log(pred) - np.log(y_test), bins=60)
            ax[1].set_title("Error (escala log)")
            mlflow.log_figure(fig, "evaluation/pred_vs_real.png")
            plt.close(fig)
        log.info("Metricas de prueba del candidato: %s", m)
        return m

    @task
    def register_candidate_in_mlflow(cand_run_id, test_metrics, **context):
        import mlflow
        from mlflow import MlflowClient
        ti = context["ti"]
        decision = ti.xcom_pull(task_ids="decide_training", key="decision")
        mv = mlflow.register_model(f"runs:/{cand_run_id}/model", MODEL_NAME)
        client = MlflowClient()
        client.set_model_version_tag(MODEL_NAME, mv.version, "batch_id", ti.xcom_pull(task_ids="store_raw_batch"))
        client.set_model_version_tag(MODEL_NAME, mv.version, "train_reason", decision["reason"])
        client.set_model_version_tag(MODEL_NAME, mv.version, "test_mae", f"{test_metrics['mae']:.2f}")
        return mv.version

    @task
    def compare_with_production(test_metrics, version):
        import mlflow
        champ = _champion()
        res = {"candidate_version": version, "candidate": test_metrics, "has_production": champ is not None}
        if champ is None:
            log.info("No existe modelo productivo previo")
            return res
        _, _, X_test, y_test = _load_split()
        prod = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}")
        res["production_version"] = champ.version
        res["production"] = _metrics(y_test, prod.predict(X_test))
        log.info("Comparacion: %s", res)
        return res

    @task.branch
    def decide_promotion(cmp, **context):
        cand = cmp["candidate"]
        if not cmp["has_production"]:
            promote, reason = True, "se promueve: no existia modelo productivo previo"
        else:
            prod = cmp["production"]
            d_mae = cand["mae"] / prod["mae"] - 1
            d_rmse = cand["rmse"] / prod["rmse"] - 1
            promote = d_mae <= -MAE_IMPROVEMENT and d_rmse <= RMSE_TOLERANCE
            reason = (("se promueve: " if promote else "no se promueve: ")
                      + f"MAE {d_mae:+.1%} y RMSE {d_rmse:+.1%} frente a la version {cmp['production_version']} "
                      + f"(regla: MAE <= -{MAE_IMPROVEMENT:.0%} y RMSE <= +{RMSE_TOLERANCE:.0%})")
        context["ti"].xcom_push(key="promotion", value={"promote": promote, "reason": reason})
        log.info("Decision de promocion: %s", reason)
        return "promote_model" if promote else "reject_model"

    @task
    def promote_model(**context):
        from mlflow import MlflowClient
        ti = context["ti"]
        version = ti.xcom_pull(task_ids="register_candidate_in_mlflow")
        reason = ti.xcom_pull(task_ids="decide_promotion", key="promotion")["reason"]
        client = MlflowClient()
        client.set_registered_model_alias(MODEL_NAME, MODEL_ALIAS, version)
        client.set_model_version_tag(MODEL_NAME, version, "status", "promoted")
        client.set_model_version_tag(MODEL_NAME, version, "promotion_reason", reason)
        log.info("Version %s promovida a @%s", version, MODEL_ALIAS)
        return version

    @task
    def reject_model(**context):
        from mlflow import MlflowClient
        ti = context["ti"]
        version = ti.xcom_pull(task_ids="register_candidate_in_mlflow")
        reason = ti.xcom_pull(task_ids="decide_promotion", key="promotion")["reason"]
        client = MlflowClient()
        client.set_model_version_tag(MODEL_NAME, version, "status", "rejected")
        client.set_model_version_tag(MODEL_NAME, version, "promotion_reason", reason)
        log.info("Version %s rechazada: %s", version, reason)
        return version

    @task(trigger_rule="none_failed_min_one_success")
    def notify_or_log_result(**context):
        from sqlalchemy import text
        ti = context["ti"]

        def pull(tid, key="return_value"):
            return ti.xcom_pull(task_ids=tid, key=key)

        decision = pull("decide_training", "decision") or {}
        promo = pull("decide_promotion", "promotion") or {}
        cmp = pull("compare_with_production") or {}
        prep = pull("preprocess_data") or {}
        drift = pull("detect_data_drift") or {}
        cats = pull("detect_new_categories") or {}
        trained = bool(decision.get("train"))
        row = dict(
            batch_id=pull("store_raw_batch"), group_id=GROUP,
            new_records=prep.get("clean_rows", 0), total_clean_records=prep.get("total_clean", 0),
            drift_detected=bool(drift.get("drift_cols")), new_categories_count=cats.get("new_count", 0),
            trained=trained, train_reason=decision.get("reason", "sin decision"),
            promoted=bool(promo.get("promote")) if trained else False,
            promotion_reason=promo.get("reason", "no aplica: no se entreno"),
            candidate_mae=(cmp.get("candidate") or {}).get("mae"),
            production_mae=(cmp.get("production") or {}).get("mae"),
            candidate_rmse=(cmp.get("candidate") or {}).get("rmse"),
            production_rmse=(cmp.get("production") or {}).get("rmse"),
            mlflow_run_id=pull("train_candidate_model"),
            model_version=str(cmp["candidate_version"]) if cmp.get("candidate_version") else None,
        )
        with _engine("raw_data").begin() as c:
            c.execute(text("""
                INSERT INTO dag_audit_log (batch_id, group_id, new_records, total_clean_records,
                    drift_detected, new_categories_count, trained, train_reason, promoted,
                    promotion_reason, candidate_mae, production_mae, candidate_rmse,
                    production_rmse, mlflow_run_id, model_version)
                VALUES (:batch_id, :group_id, :new_records, :total_clean_records,
                    :drift_detected, :new_categories_count, :trained, :train_reason, :promoted,
                    :promotion_reason, :candidate_mae, :production_mae, :candidate_rmse,
                    :production_rmse, :mlflow_run_id, :model_version)"""), row)
        log.info("Resultado del lote: %s", row)

    # ---------------- Dependencias ----------------
    batch = fetch_batch_from_api()
    batch_id = store_raw_batch(batch)
    schema = validate_schema(batch_id)
    quality = validate_data_quality(batch_id)
    cats = detect_new_categories(batch_id)
    drift = detect_data_drift(batch_id)
    prep = preprocess_data(batch_id)
    start >> batch
    schema >> quality >> cats >> drift >> prep

    branch = decide_training(quality, cats, drift, prep)
    skipped = skip_training()
    run_id = train_candidate_model()
    branch >> [run_id, skipped]

    test_metrics = evaluate_candidate_model(run_id)
    version = register_candidate_in_mlflow(run_id, test_metrics)
    comparison = compare_with_production(test_metrics, version)
    promo_branch = decide_promotion(comparison)
    promoted = promote_model()
    rejected = reject_model()
    promo_branch >> [promoted, rejected]

    result = notify_or_log_result()
    [skipped, promoted, rejected] >> result >> end


mlops_pipeline()
