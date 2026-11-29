import os

import pandas as pd
import psycopg2
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://inference-api:8000")

st.set_page_config(page_title="MLOps - Precio de propiedades", layout="wide")
st.title("Estimación de precio de propiedades")
st.caption("Proyecto Final MLOps · modelo servido desde MLflow (@production)")


@st.cache_data(ttl=20)
def load_audit():
    conn = psycopg2.connect(host=os.getenv("POSTGRES_HOST", "postgres"), dbname="raw_data",
                            user=os.environ["POSTGRES_USER"], password=os.environ["POSTGRES_PASSWORD"],
                            connect_timeout=5)
    try:
        return pd.read_sql("SELECT * FROM dag_audit_log ORDER BY id", conn)
    finally:
        conn.close()


def describe(r):
    text = f"**{r.batch_id}** · {pd.to_datetime(r.executed_at):%Y-%m-%d %H:%M} UTC — "
    if r.trained:
        text += f"entrenó porque {r.train_reason}. "
        text += ("✅ " if r.promoted else "❌ ") + f"{r.promotion_reason}."
        if r.model_version:
            text += f" (versión candidata v{r.model_version}, run `{r.mlflow_run_id}`)"
    else:
        text += f"⏭️ no entrenó: {r.train_reason}."
    return text


tab_pred, tab_hist = st.tabs(["🔮 Inferencia", "📜 Historial de entrenamiento y despliegue"])

with tab_pred:
    try:
        info = requests.get(f"{API_URL}/health", timeout=5).json()
        st.success(f"Modelo en producción: **{info['model_name']} v{info['model_version']}** (@{info['model_alias']})")
    except Exception:
        st.warning("La API de inferencia no está disponible o aún no tiene modelo cargado.")

    with st.form("prediccion"):
        c1, c2, c3 = st.columns(3)
        bed = c1.number_input("Habitaciones", 0.0, 30.0, 3.0, 1.0)
        bath = c1.number_input("Baños", 0.0, 30.0, 2.0, 1.0)
        house_size = c2.number_input("Área habitable (pies²)", 100.0, 50000.0, 1600.0, 50.0)
        acre_lot = c2.number_input("Terreno (acres)", 0.0, 1000.0, 0.25, 0.05)
        status = c3.selectbox("Estado de la vivienda", ["for_sale", "ready_to_build", "sold"])
        state = c3.text_input("Estado / región", "Connecticut")
        city = c3.text_input("Ciudad", "East Windsor")
        submitted = st.form_submit_button("Predecir precio")

    if submitted:
        body = {"bed": bed, "bath": bath, "acre_lot": acre_lot, "house_size": house_size,
                "status": status, "state": state, "city": city}
        try:
            r = requests.post(f"{API_URL}/predict", json=body, timeout=30)
            if r.ok:
                d = r.json()
                st.metric("Precio estimado", f"${d['predicted_price']:,.0f}")
                st.caption(f"Modelo **{d['model_name']}** versión **{d['model_version']}** "
                           f"(@{d['model_alias']}) · latencia {d['latency_ms']} ms")
            else:
                st.error(f"Error {r.status_code}: {r.text}")
        except Exception as e:
            st.error(f"No se pudo contactar la API: {e}")

with tab_hist:
    if st.button("🔄 Actualizar"):
        load_audit.clear()
    try:
        df = load_audit()
    except Exception as e:
        st.error(f"No se pudo leer la tabla de auditoría: {e}")
        df = pd.DataFrame()

    if df.empty:
        st.info("Aún no hay lotes procesados.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Lotes procesados", len(df))
        c2.metric("Entrenamientos", int(df["trained"].sum()))
        c3.metric("Promociones", int(df["promoted"].sum()))
        c4.metric("Registros limpios", f"{int(df['total_clean_records'].iloc[-1]):,}")

        st.subheader("Resultado por lote")
        for r in df.itertuples():
            st.markdown("- " + describe(r))

        trained = df[df["trained"]]
        if not trained.empty:
            st.subheader("MAE del candidato vs. modelo productivo")
            chart = trained.set_index("batch_id")[["candidate_mae", "production_mae"]]
            st.bar_chart(chart.rename(columns={"candidate_mae": "Candidato", "production_mae": "Producción"}))

        st.subheader("Detalle")
        cols = ["batch_id", "executed_at", "new_records", "total_clean_records", "drift_detected",
                "new_categories_count", "trained", "train_reason", "promoted", "promotion_reason",
                "candidate_mae", "production_mae", "candidate_rmse", "production_rmse",
                "model_version", "mlflow_run_id"]
        st.dataframe(df[cols], use_container_width=True, hide_index=True)
