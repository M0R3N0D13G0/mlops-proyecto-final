[README.md](https://github.com/user-attachments/files/35566002/README.md)
# Proyecto Final MLOps – Nivel 4

### Automatización, decisión de reentrenamiento y despliegue GitOps

**Pontificia Universidad Javeriana** · Operaciones de Machine Learning · 2026-2

| | |
|---|---|
| **Integrantes** | Luz Andrea Garcia Trujjillo | Dierick Salvador Brochero Niebles | Diego Alexander Moreno Quintana |
| **Repositorio** | `github.com/M0R3N0D13G0/mlops-proyecto-final` |
| **Imágenes** | `hub.docker.com/u/d13go89` |
| **Grupo de datos** | 7 |
| **Entorno** | VM Rocky Linux · Kubernetes k3s · Podman (solo para pruebas locales) |

---

## Tabla de contenido

1. [Resumen](#1-resumen)
2. [Problema y dataset](#2-problema-y-dataset)
3. [Arquitectura](#3-arquitectura)
4. [Componentes, tecnología y acceso](#4-componentes-tecnología-y-acceso)
5. [Estructura del repositorio](#5-estructura-del-repositorio)
6. [Diseño de datos: RAW y CLEAN](#6-diseño-de-datos-raw-y-clean)
7. [Pipeline de Airflow](#7-pipeline-de-airflow)
8. [Criterios de reentrenamiento](#8-criterios-de-reentrenamiento)
9. [Modelo, métricas y regla de promoción](#9-modelo-métricas-y-regla-de-promoción)
10. [API de inferencia](#10-api-de-inferencia)
11. [Interfaz en Streamlit](#11-interfaz-en-streamlit)
12. [CI/CD con GitHub Actions](#12-cicd-con-github-actions)
13. [GitOps con Argo CD](#13-gitops-con-argo-cd)
14. [Observabilidad y prueba de carga](#14-observabilidad-y-prueba-de-carga)
15. [Recursos, probes y seguridad](#15-recursos-probes-y-seguridad)
16. [Bitácora de implementación](#16-bitácora-de-implementación)
17. [Problemas encontrados y soluciones](#17-problemas-encontrados-y-soluciones)
18. [Decisiones técnicas](#18-decisiones-técnicas)
19. [Cumplimiento de requisitos](#19-cumplimiento-de-requisitos)
20. [Limitaciones y trabajo futuro](#20-limitaciones-y-trabajo-futuro)
21. [Evidencias](#21-evidencias)
22. [Guía de despliegue](#22-guía-de-despliegue)

---

## 1. Resumen

Construimos un sistema MLOps de punta a punta que estima el precio de propiedades inmobiliarias. El objetivo no fue solo entrenar un modelo. Buscamos que el sistema **tome decisiones técnicas por sí mismo** a lo largo del ciclo de vida del modelo:

- **Consume datos por lotes** desde una API externa, uno por ejecución.
- **Valida cada lote** (esquema, calidad, categorías nuevas y drift) y lo guarda en dos niveles separados: datos crudos y datos limpios.
- **Decide con reglas explícitas** si vale la pena reentrenar.
- **Registra todo en MLflow** y compara el modelo nuevo contra el que está en producción.
- **Promueve un modelo solo si mejora** el desempeño según una regla definida.
- **Sirve las predicciones** con una API que toma el modelo productivo desde MLflow **sin redespliegue**.
- **Expone la operación** en una interfaz web, métricas en Grafana y pruebas de carga con Locust.

Todos los componentes corren en **Kubernetes**. Se despliegan con **Argo CD** desde este repositorio, y las imágenes propias las construye **GitHub Actions** y las publica en **DockerHub**.

**Estado final:** todos los componentes están desplegados y funcionando. Se procesaron varios lotes de forma automática, se registraron y promovieron dos versiones del modelo, la API cambió de la versión 1 a la 2 sin reiniciarse, y la prueba de carga mostró con claridad el efecto del límite de CPU sobre la latencia.

---

## 2. Problema y dataset

El problema es de **regresión**: estimar el precio (`price`) de una propiedad a partir de sus características. Los datos provienen de listados inmobiliarios de Estados Unidos y llegan **por partes**, a través de la API del curso (`cristiandiaz13/mlops-puj:data-api-pf-v2`). Cada petición entrega un lote nuevo de unos **73.000 registros**.

| Variable | Tipo | Uso en el modelo |
|---|---|---|
| `price` | numérica | **Variable objetivo** |
| `bed`, `bath` | numéricas | Variables de entrada |
| `acre_lot` | numérica | Variable de entrada |
| `house_size` | numérica | Variable de entrada |
| `status` | categórica | Variable de entrada |
| `state`, `city` | categóricas | Variables de entrada |
| `brokered_by`, `street`, `zip_code` | códigos | Se guardan, pero no se usan (cardinalidad muy alta) |
| `prev_sold_date` | fecha | Se guarda, pero no se usa (muchos nulos) |

Características de la API observadas durante el desarrollo:

| Endpoint | Función |
|---|---|
| `GET /data?group_number=1` | Entrega el siguiente lote (`group_number`, `batch_number`, `data`) |
| `GET /restart_data_generation?group_number=1` | Reinicia la secuencia de lotes |
| `GET /health`, `GET /metrics` | Salud y métricas de la API externa |

---

## 3. Arquitectura

mermaid
flowchart LR
    DEV([Equipo]) -->|git push| GH[GitHub<br/>código · DAGs · manifiestos]
    GH -->|dispara| GHA[GitHub Actions]
    GHA -->|construye y publica| DH[(DockerHub)]
    GH -->|lee estado deseado| ARGO[Argo CD]
    ARGO -->|sincroniza| K8S

subgraph K8S[Kubernetes k3s]
      direction LR
      subgraph NS1[namespace mlops]
        DATAAPI[API de datos<br/>externa] -->|lotes| AF[Airflow<br/>DAG]
        AF -->|crudos| RAW[(raw_data)]
        AF -->|limpios| CLEAN[(clean_data)]
        AF -->|experimentos y modelos| MLF[MLflow]
        MLF --> MLDB[(mlflow_db)]
        MLF --> MINIO[(MinIO<br/>artefactos)]
        API[FastAPI<br/>inferencia] -->|modelo @production| MLF
        API -->|registro de inferencias| RAW
        ST[Streamlit] --> API
        ST -->|historial| RAW
        LOC[Locust] -->|carga| API
      end
      subgraph NS2[namespace monitoring]
        PROM[Prometheus] -->|/metrics| API
        GRAF[Grafana] --> PROM
      end
    end
    DH -.->|imágenes| K8S


**Cómo fluye la información:**

1. El código, los DAGs y los manifiestos viven en **GitHub**, que es la fuente de verdad del sistema.
2. Cada cambio en el código de un componente dispara un workflow de **GitHub Actions**, que construye la imagen y la publica en **DockerHub**.
3. **Argo CD** compara el clúster con el repositorio y aplica las diferencias de forma automática.
4. **Airflow** consume un lote, lo valida y lo guarda en **RAW** y **CLEAN**, y decide si se entrena.
5. Si entrena, registra el candidato en **MLflow**, cuyos metadatos van a Postgres y los artefactos a MinIO, y lo compara contra el modelo productivo.
6. Si el candidato gana, Airflow mueve el alias **`@production`** en MLflow.
7. **FastAPI** detecta el cambio de alias y carga el nuevo modelo sin reiniciarse.
8. **Streamlit** permite hacer predicciones y consultar el historial de decisiones.
9. **Prometheus** recolecta las métricas de la API, **Grafana** las visualiza y **Locust** genera la carga.

---

## 4. Componentes, tecnología y acceso

| Componente | Tecnología / versión | Tipo en K8s | Acceso desde la VM |
|---|---|---|---|
| Orquestador de clúster | k3s (Kubernetes ligero) | — | `kubectl` en la VM |
| GitOps | Argo CD 3.6.3 | Deployments | `https://<IP-VM>:32017` |
| Orquestación de datos | Apache Airflow 2.10.5 (Helm chart oficial 1.16.0), LocalExecutor | StatefulSet + Deployment | `http://<IP-VM>:32504` |
| Seguimiento de experimentos | MLflow 2.17.2 | Deployment | `port-forward` al puerto 5050 |
| Almacenamiento de artefactos | MinIO (`bitnamilegacy/minio`) | StatefulSet + PVC | Interno, `minio:9000` |
| Base de datos | PostgreSQL (4 bases) | StatefulSet + PVC | Interno, `postgres:5432` |
| Fuente de datos | API del curso (`data-api-pf-v2`) | Deployment | Interno, `data-api:80` |
| API de inferencia | FastAPI + Uvicorn | Deployment | `http://<IP-VM>:30800/docs` |
| Interfaz de usuario | Streamlit 1.40 | Deployment | `http://<IP-VM>:30850` |
| Métricas | Prometheus (kube-prometheus-stack 66.3.1) | StatefulSet | `http://<IP-VM>:30090` |
| Dashboards | Grafana (kube-prometheus-stack 66.3.1) | Deployment | `http://<IP-VM>:30300` |
| Pruebas de carga | Locust | Deployment | `http://<IP-VM>:30089` |
| CI | GitHub Actions | — | Pestaña *Actions* del repositorio |
| Registro de imágenes | DockerHub | — | `hub.docker.com/u/d13go89` |

> En el laboratorio, la IP de la VM es `10.43.97.103`. Los servicios que deben verse desde fuera usan **NodePort** con un puerto fijo, para que las URLs sean estables.

---

## 5. Estructura del repositorio

| Ruta | Contenido |
|---|---|
| `.github/workflows/` | Tres workflows de CI: imagen de Airflow, de la API y de Streamlit |
| `airflow/` | Dockerfile de la imagen personalizada de Airflow y sus dependencias |
| `airflow/dags/` | DAG `mlops_pipeline_inmobiliario`, sincronizado a Airflow con git-sync |
| `api/` | API de inferencia (FastAPI), su Dockerfile y dependencias |
| `streamlit/` | Interfaz de usuario, su Dockerfile y dependencias |
| `argocd/` | Las tres Applications de Argo CD: `mlops-infra`, `airflow` y `monitoring` |
| `k8s/bootstrap/` | Plantilla del Secret, sin valores reales |
| `k8s/infrastructure/` | Manifiestos de Postgres (con su script de inicialización), MinIO, MLflow, la API de datos, la API de inferencia, Streamlit y Locust |
| `k8s/airflow/` | Valores del Helm chart de Airflow |
| `k8s/monitoring/` | Valores de kube-prometheus-stack |
| `k8s/monitoring/manifests/` | ServiceMonitor de la API y dashboard de Grafana versionado como ConfigMap |
| `docs/` | Capturas de evidencia y reporte de Locust |
| `locust/`, `mlflow/` | Reservadas para mejoras futuras (ver sección 20) |

---

## 6. Diseño de datos: RAW y CLEAN

Usamos **un solo motor PostgreSQL con cuatro bases de datos separadas**. Así cada dominio queda aislado (datos crudos, datos limpios, metadatos de MLflow y metadatos de Airflow) sin desplegar cuatro servidores, algo importante con los recursos limitados de una VM.

| Base | Tabla | Qué guarda | Por qué |
|---|---|---|---|
| `raw_data` | `raw_batches` | El lote **tal como llegó** (JSON completo), su identificador, un hash SHA-256 **único**, el esquema recibido, la cantidad de registros y su estado (`INGESTED` → `PROCESSED`) | Auditoría y reproducibilidad: se puede reconstruir qué datos había en cada ejecución |
| `raw_data` | `inference_logs` | Cada petición a la API: fecha, entrada, predicción, versión y alias del modelo, latencia, estado y error | RF8: insumo para monitoreo y futuros entrenamientos |
| `raw_data` | `dag_audit_log` | Una fila por lote con la decisión de entrenar y su razón, la decisión de promover y su razón, las métricas de candidato y producción, el run de MLflow y la versión | RF4 y RF9: historial visible en Streamlit |
| `clean_data` | `clean_properties` | Registros transformados y listos para entrenar, **con el `batch_id` de origen** | Trazabilidad de cada fila limpia hasta su lote crudo |
| `mlflow_db` | (interna de MLflow) | Experimentos, runs, métricas y Model Registry | Requisito: MLflow sin SQLite |
| `airflow_db` | (interna de Airflow) | Estado de DAGs y tareas | Evita depender de imágenes retiradas (ver sección 17) |

**Protección contra el reprocesamiento:** si llega un lote con un hash ya registrado, el DAG lo omite de forma explícita. Además, el preprocesamiento borra e inserta por `batch_id`, así que un reintento nunca duplica filas.

**Reglas de limpieza aplicadas en CLEAN:**

| Regla | Criterio |
|---|---|
| Precio válido | Entre 10.000 y 20.000.000 USD |
| Habitaciones y baños | Entre 0 y 30 (o nulo) |
| Área habitable | Entre 100 y 50.000 pies² (o nulo) |
| Terreno | Entre 0 y 1.000 acres (o nulo) |
| Duplicados | Se eliminan |
| Códigos (`zip_code`, `street`, `brokered_by`) | Se normalizan de decimal a texto |

En el primer lote, de 73.784 registros crudos quedaron **73.636 limpios**.

---

## 7. Pipeline de Airflow

El DAG **`mlops_pipeline_inmobiliario`** se ejecuta cada 15 minutos. Tiene **19 tareas** y **dos bifurcaciones**, y cada ejecución procesa **un solo lote**.

mermaid
flowchart TD
    S([start]) --> F[fetch_batch_from_api]
    F --> R[store_raw_batch]
    R --> V1[validate_schema]
    V1 --> V2[validate_data_quality]
    V2 --> C[detect_new_categories]
    C --> D[detect_data_drift]
    D --> P[preprocess_data]
    P --> DT{decide_training}
    DT -->|no| SK[skip_training]
    DT -->|sí| T[train_candidate_model]
    T --> E[evaluate_candidate_model]
    E --> RG[register_candidate_in_mlflow]
    RG --> CP[compare_with_production]
    CP --> DP{decide_promotion}
    DP -->|mejora| PR[promote_model]
    DP -->|no mejora| RJ[reject_model]
    SK --> N[notify_or_log_result]
    PR --> N
    RJ --> N
    N --> END([end])

| Tarea | Responsabilidad |
|---|---|
| `fetch_batch_from_api` | Pide un lote con timeout. Los errores de red o 5xx se reintentan; un lote vacío o un 4xx se interpretan como **fin de datos** y se omiten sin marcar falsos éxitos |
| `store_raw_batch` | Guarda la respuesta original en `raw_batches` con su hash y esquema |
| `validate_schema` | Detecta columnas faltantes o nuevas y tipos inválidos. Si falta el objetivo `price`, falla de forma explícita |
| `validate_data_quality` | Mide nulos, duplicados y precios inválidos o extremos. El lote es válido si al menos el 80 % de las filas tiene precio válido |
| `detect_new_categories` | Compara `status`, `state` y `city` contra el histórico y calcula el porcentaje de filas afectadas |
| `detect_data_drift` | Prueba de Kolmogórov-Smirnov entre el lote y una muestra del histórico, en cinco variables numéricas |
| `preprocess_data` | Aplica la limpieza y actualiza CLEAN |
| `decide_training` | **Bifurcación 1:** entrenar o no (sección 8) |
| `skip_training` | Registra por qué no se entrenó |
| `train_candidate_model` | Entrena y registra el run en MLflow |
| `evaluate_candidate_model` | Calcula las métricas en el conjunto de prueba y genera la gráfica real vs. predicho |
| `register_candidate_in_mlflow` | Crea una nueva versión en el Model Registry |
| `compare_with_production` | Evalúa el modelo productivo sobre **el mismo** conjunto de prueba |
| `decide_promotion` | **Bifurcación 2:** promover o rechazar (sección 9) |
| `promote_model` / `reject_model` | Mueve el alias `@production` o etiqueta la versión como rechazada, con la razón |
| `notify_or_log_result` | Escribe la fila del historial que consulta Streamlit |

**Resiliencia:** cada tarea tiene 2 reintentos, `max_active_runs=1` evita que dos ejecuciones compitan por lotes, y los estados finales son interpretables (éxito, omitido por regla o fallo real). Los lotes grandes no viajan por XCom, sino por la base de datos.

---

## 8. Criterios de reentrenamiento

La decisión **no depende de un calendario ni de contar lotes**; depende de lo que trae cada lote. Las reglas se evalúan en este orden:

| # | Condición | Decisión | Justificación |
|---|---|---|---|
| 1 | El lote no pasa la validación de calidad | **No entrenar** | No se entrena con datos inválidos |
| 2 | No existe modelo productivo | **Entrenar** | Línea base inicial |
| 3 | El lote aporta menos de 1.000 filas limpias | **No entrenar** | Muy poca información nueva |
| 4a | Estadístico KS > 0,10 en alguna variable | **Entrenar** | La distribución cambió de forma relevante |
| 4b | Más del 5 % de las filas trae categorías no vistas | **Entrenar** | El modelo necesita aprender las nuevas zonas |
| 4c | El lote aumenta el histórico en un 20 % o más | **Entrenar** | Volumen suficiente para mejorar |
| 5 | Ninguna de las anteriores | **No entrenar** | Sin cambios relevantes |

**Categorías nuevas sin romper el pipeline:** el codificador agrupa las categorías poco frecuentes o desconocidas en una categoría *infrequent* (`handle_unknown="infrequent_if_exist"`). Una ciudad nunca vista no hace fallar ni el entrenamiento ni la inferencia.

**Comportamiento esperado con los lotes:** los primeros lotes duplican o aumentan mucho el volumen, así que entrenan. A medida que el histórico crece, cada lote nuevo representa una fracción menor (por debajo del 20 %) y el sistema empieza a **no entrenar**, salvo que detecte drift o categorías nuevas. Así aparecen de forma natural los casos "entrena y promueve", "entrena y no promueve" y "no entrena".

---

## 9. Modelo, métricas y regla de promoción

| Aspecto | Decisión | Por qué |
|---|---|---|
| Algoritmo | Histogram Gradient Boosting | Rápido, robusto y maneja valores nulos de forma nativa |
| Transformación del objetivo | Logaritmo del precio | El precio tiene una cola larga; el logaritmo estabiliza el error |
| Codificación | One-hot con agrupación de categorías raras (máx. 40 por variable) | Controla la memoria y tolera categorías nuevas |
| Partición | Prueba = filas cuyo `id` es múltiplo de 5 | Partición estable, la misma para el candidato y para producción |
| Tamaño de entrenamiento | Hasta 200.000 filas | Limita la memoria del scheduler |
| Métrica prioritaria | **MAE** | Se expresa en dólares y es fácil de interpretar para el negocio. Es menos sensible que el RMSE a unas pocas mansiones |
| Métrica de control | RMSE | Vigila que no empeoren los errores grandes |
| Otras métricas registradas | MAPE y R² | Contexto adicional |

> **Regla de promoción:** el candidato reemplaza al modelo productivo **solo si reduce el MAE al menos un 3 % y el RMSE no empeora más de un 1 %**, medidos sobre el mismo conjunto de prueba.

Si no se promueve, la versión queda en MLflow etiquetada como `rejected` con la razón, y la API sigue usando el modelo anterior.

**Información registrada en MLflow por cada candidato:**

| Categoría | Contenido |
|---|---|
| Trazabilidad | Lote que lo originó, lotes usados para entrenar, commit de Git y razón del entrenamiento |
| Parámetros | Hiperparámetros del modelo y del preprocesamiento, variables y filas de entrenamiento |
| Métricas | MAE, RMSE, MAPE y R², de entrenamiento y de prueba |
| Artefactos | Gráfica real vs. predicho, histograma del error y modelo en formato MLflow Models con firma |
| Registro | Versión en `house-price`, etiquetas de estado y razón de promoción o rechazo |

**Resultados observados:**

| Lote | Filas limpias | ¿Entrenó? | Razón | ¿Promovió? | Versión |
|---|---|---|---|---|---|
| `g1-b0` | 73.636 | Sí | Línea base inicial | Sí, no existía modelo previo | v1 (MAE ≈ 44.669 USD) |
| `g1-b1` | ≈ 73.000 | Sí | El volumen acumulado creció ~100 % | Sí, superó la regla de promoción | v2 |
| Siguientes | — | _completar con el historial de Streamlit_ | | | |

---

## 10. API de inferencia

| Endpoint | Método | Función |
|---|---|---|
| `/predict` | POST | Recibe las características (validadas con Pydantic) y devuelve el precio estimado, la versión del modelo y la latencia |
| `/health` | GET | Devuelve el modelo cargado; responde 503 si aún no hay modelo (readiness) |
| `/live` | GET | Comprueba que el proceso vive (liveness) |
| `/model-info` | GET | Nombre, alias y versión del modelo |
| `/admin/reload` | POST | Recarga forzada, protegida con un token guardado en un Secret |
| `/metrics` | GET | Métricas para Prometheus |

**MLflow como fuente de verdad.** La API no tiene rutas, archivos ni versiones fijas en el código. Un proceso en segundo plano consulta cada 60 segundos qué versión tiene el alias `@production`; si cambió, la descarga y la activa. Durante el proyecto la API pasó de la **v1 a la v2 sin redespliegue**, apenas el DAG promovió la nueva versión.

**Concurrencia y fallos:**

| Riesgo | Cómo se maneja |
|---|---|
| Una petición llega durante una recarga | El modelo nuevo se descarga aparte; solo el intercambio de referencia es atómico (con un lock). Cada petición trabaja con la referencia que tomó al empezar |
| El alias cambia mientras se descarga | El alias se resuelve primero a un número de versión, y se descarga exactamente esa versión |
| La descarga falla | Se conserva el modelo anterior (fallback) y se cuenta el error en la métrica de recargas |
| El registro en la base es lento | Se escribe en segundo plano con un pool de conexiones, sin sumar latencia a la respuesta |

**Prueba de humo:** una vivienda de 3 habitaciones, 2 baños y 1.600 pies² en East Windsor (Connecticut) obtuvo un precio estimado de **230.232 USD** con la **versión 2**, en **40 ms**, y quedó registrada en `inference_logs`.

---

## 11. Interfaz en Streamlit

| Sección | Contenido |
|---|---|
| **Inferencia** | Muestra el modelo en producción y su versión, un formulario con las características de la propiedad, el precio estimado, y la versión y latencia del modelo usado |
| **Historial de entrenamiento y despliegue** | Indicadores (lotes procesados, entrenamientos, promociones, registros limpios), un resumen en lenguaje natural por lote (si entrenó, por qué y si se promovió o rechazó), un gráfico del MAE del candidato frente al de producción, y la tabla completa con los identificadores de MLflow |

---

## 12. CI/CD con GitHub Actions

| Workflow | Se dispara con cambios en | Imagen publicada |
|---|---|---|
| Build Airflow image | `airflow/Dockerfile`, `airflow/requirements.txt` | `d13go89/mlops-pf-airflow` |
| Build API image | `api/` | `d13go89/mlops-pf-api` |
| Build Streamlit image | `streamlit/` | `d13go89/mlops-pf-streamlit` |

- Cada imagen se publica con **dos etiquetas**: el SHA del commit, que permite trazar la imagen hasta su código, y `latest`.
- **No se construye ninguna imagen en la VM**: Kubernetes siempre las descarga de DockerHub.
- Las credenciales de DockerHub están guardadas como **secrets del repositorio** en GitHub.
- Los workflows también se pueden ejecutar a mano (`workflow_dispatch`).

**Versiones alineadas:** la imagen de Airflow (donde se entrena) y la de la API (donde se predice) usan las **mismas versiones** de scikit-learn, numpy, pandas y MLflow. Así el modelo serializado carga sin incompatibilidades.

---

## 13. GitOps con Argo CD

| Application | Origen | Destino | Contenido |
|---|---|---|---|
| `mlops-infra` | `k8s/infrastructure` | `mlops` | Postgres, MinIO, MLflow, API de datos, API de inferencia, Streamlit y Locust |
| `airflow` | Helm chart oficial de Airflow + valores en este repositorio | `mlops` | Scheduler, webserver, migraciones y git-sync de DAGs |
| `monitoring` | Chart kube-prometheus-stack + valores y manifiestos en este repositorio | `monitoring` | Prometheus, Grafana, operador, kube-state-metrics, node-exporter, ServiceMonitor y dashboard |

Las tres aplicaciones tienen **sincronización automática**, **prune** (borra lo que ya no está en Git) y **self-heal** (revierte cambios manuales en el clúster).

**Pruebas de GitOps realizadas:**

| Prueba | Cambio en Git | Resultado en el clúster |
|---|---|---|
| Etiqueta en MinIO | Se agregó `version: v1` al manifiesto | Argo sincronizó y recreó el pod con la nueva etiqueta, sin `kubectl` |
| Memoria del log-groomer de Airflow | Límite de 128 Mi → 512 Mi | Argo aplicó el cambio y el contenedor dejó de reiniciarse |
| Nuevos componentes | Se agregaron los manifiestos de la API, Streamlit y Locust | Argo los desplegó automáticamente |

Los DAGs llegan a Airflow por **git-sync**: un cambio en `airflow/dags/` aparece en Airflow en unos 60 segundos, sin reconstruir imágenes.

---

## 14. Observabilidad y prueba de carga

### Métricas expuestas por la API

| Métrica | Tipo | Qué mide |
|---|---|---|
| `predict_requests_total{status}` | Contador | Peticiones de inferencia por estado (éxito, error, no disponible) |
| `predict_latency_seconds` | Histograma | Latencia de inferencia |
| `model_version_loaded` | Gauge | Versión del modelo en memoria |
| `model_loaded` | Gauge | Si hay un modelo cargado |
| `model_reloads_total{result}` | Contador | Recargas del modelo, exitosas o fallidas |

### Dashboard "API de inferencia - MLOps"

Está versionado en Git y Grafana lo carga de forma automática.

| Panel | Pregunta que responde |
|---|---|
| Peticiones por segundo | ¿Cuánta carga recibe la API? |
| Latencia p50 / p95 / p99 | ¿Qué tan rápido responde y cómo se comporta la cola de latencia? |
| Tasa de errores | ¿Falla bajo carga? |
| Versión del modelo cargado | ¿Qué modelo está sirviendo? |
| Recargas del modelo | ¿Se actualizó el modelo sin redespliegue? |
| CPU del contenedor vs. límite | ¿Está saturado el procesador? |
| Memoria del contenedor vs. límite | ¿Hay riesgo de quedarse sin memoria? |

### Resultados de la prueba con Locust

Los usuarios simulados envían propiedades aleatorias a `/predict` y, en menor proporción, consultan `/health`. Se ejecutó una rampa progresiva de usuarios contra la API, limitada a **1 core de CPU y 1 GiB de memoria**.

| Métrica (`/predict`, 15 usuarios) | Valor |
|---|---|
| Throughput agregado | **23,2 peticiones por segundo** |
| Fallos | **0 %** |
| Latencia mediana | 400 ms |
| Latencia promedio | 386 ms |
| Latencia p95 | 670 ms |
| Latencia p99 | 820 ms |
| Latencia máxima | 978 ms |
| Uso de CPU | ~0,85 cores (límite: 1 core) |
| Memoria | Estable, muy por debajo de 1 GiB |

**Análisis:**

- **Escalabilidad:** el número de peticiones por segundo sube en escalones con cada aumento de usuarios, lo que confirma que la API atiende la carga sin errores.
- **Cuello de botella:** al acercarse al **límite de 1 core**, las peticiones empiezan a hacer fila. Por eso la latencia p99 salta de unos 200 ms a casi 1 segundo, aunque la mediana sigue relativamente estable. Es el efecto esperado de definir límites de recursos: el sistema degrada su latencia de forma observable en lugar de consumir recursos sin control.
- **Memoria:** se mantiene estable durante toda la prueba; no hay fugas al cargar ni al usar el modelo.
- **Estabilidad del modelo:** la versión 2 permaneció cargada durante la prueba, con una sola recarga exitosa registrada.
- **Errores:** no hubo errores, por eso el panel de tasa de errores no muestra series. Se puede ajustar para que muestre 0 % de forma explícita.
- **Cómo escalar:** aumentar réplicas de la API, agregar un autoescalador horizontal (HPA) por CPU o subir el límite de CPU. Con una sola réplica, el límite de 1 core define la capacidad máxima.

---

## 15. Recursos, probes y seguridad

### Recursos por componente

| Componente | CPU (solicitud / límite) | Memoria (solicitud / límite) | Probes |
|---|---|---|---|
| API de inferencia | 250m / 1 | 512 Mi / 1 Gi | Readiness `/health`, liveness `/live` |
| Streamlit | 100m / 500m | 256 Mi / 512 Mi | Readiness y liveness |
| Locust | 200m / 1 | 256 Mi / 512 Mi | Readiness y liveness |
| MinIO | 200m / 800m | 256 Mi / 1 Gi | Readiness y liveness |
| Airflow scheduler | 500m / 2 | 1 Gi / 3 Gi | Del chart |
| Airflow webserver | 250m / 1 | 1 Gi / 2 Gi | Del chart |
| Airflow git-sync | 50m / 200m | 64 Mi / 256 Mi | — |
| Airflow log-groomer | 50m / 200m | 64 Mi / 512 Mi | — |
| Prometheus | 200m / 1 | 512 Mi / 1,5 Gi | Del chart |
| Grafana | 100m / 500m | 128 Mi / 512 Mi | Del chart |
| Postgres, MLflow, API de datos | Definidos en sus manifiestos | | |

> El scheduler de Airflow tiene más recursos porque, con LocalExecutor, las tareas (incluido el entrenamiento) corren dentro de él.

### Seguridad

| Práctica | Implementación |
|---|---|
| Sin credenciales en Git | El repositorio solo contiene una **plantilla** del Secret, con valores de ejemplo |
| Secretos de Kubernetes | `mlops-secrets` (Postgres, MinIO y token admin de la API), `airflow-metadata`, `airflow-webserver-secret`, `airflow-fernet` y `grafana-admin` |
| Claves que no se regeneran | Las claves de Airflow (Fernet y webserver) se crearon como Secrets fijos, para que Argo CD no las regenere en cada sincronización |
| Endpoint administrativo | `/admin/reload` exige un token |
| CI | Credenciales de DockerHub como secrets cifrados de GitHub |

---

## 16. Bitácora de implementación

```mermaid
timeline
    title Construcción del sistema
    Infraestructura : Rocky Linux + k3s : Postgres con 4 bases : MinIO y bucket de artefactos : MLflow (Postgres + MinIO) : API de datos
    Repositorio y GitOps : Reorganización del proyecto : Separación de secretos : Repositorio en GitHub : Argo CD y primera Application
    CI : Token de DockerHub : Imagen custom de Airflow
    Orquestación : Airflow con Helm vía Argo CD : DAG de 19 tareas : Primer lote, línea base v1 : Segundo lote, v2 promovida
    Servicio : FastAPI con recarga en caliente : Streamlit con historial
    Observabilidad : Prometheus y Grafana : Dashboard versionado : Prueba de carga con Locust
```

| Fase | Resultado |
|---|---|
| 1. Infraestructura base | Postgres, MinIO, MLflow y la API de datos corriendo. Prueba de humo en MLflow: run en Postgres y artefacto en MinIO |
| 2. Repositorio | Proyecto reorganizado en una carpeta única, secretos fuera de Git, código en GitHub |
| 3. GitOps | Argo CD instalado y gestionando la infraestructura; primera prueba de sincronización exitosa |
| 4. CI | Primera imagen (Airflow) construida y publicada automáticamente |
| 5. Orquestación | Airflow desplegado por Argo CD; DAG funcionando de punta a punta; versiones 1 y 2 registradas y promovidas |
| 6. Servicio | API sirviendo la v2 con registro de inferencias; Streamlit mostrando predicciones e historial |
| 7. Observabilidad | Métricas en Prometheus, dashboard en Grafana y prueba de carga analizada |

---

## 17. Problemas encontrados y soluciones

Esta sección documenta los obstáculos reales que encontramos y cómo los resolvimos. Muchos no eran errores de configuración, sino cambios del ecosistema o restricciones de la red del laboratorio.

### Imágenes y dependencias externas

| Problema | Causa | Solución | Aprendizaje |
|---|---|---|---|
| MinIO no descargaba (`bitnami/minio:latest` *not found*) | Bitnami retiró su catálogo gratuito de Docker Hub y lo movió a `bitnamilegacy` | Usar `bitnamilegacy/minio` con un tag fijo | Fijar versiones exactas; `latest` puede desaparecer |
| Seguía fallando con el nuevo repositorio | Error de tipeo en el tag (`12r5` en vez de `12-r5`) | Corregir el tag y verificarlo con `podman pull` antes de desplegar | Probar la descarga de la imagen antes de editar el manifiesto |
| El Job que creaba el bucket no descargaba `minio/mc` | MinIO retiró sus imágenes comunitarias de Docker Hub en 2026 | Eliminar el Job y crear el bucket con la opción `MINIO_DEFAULT_BUCKETS` de la propia imagen | Reducir dependencias externas cuando la imagen ya cubre la necesidad |
| MinIO no arrancaba con la imagen nueva | El manifiesto tenía argumentos y rutas de la imagen oficial, no de la de Bitnami | Quitar los argumentos, montar el volumen en la ruta de Bitnami y ajustar permisos (`fsGroup`) | Cada imagen tiene su propio contrato de arranque |
| El Postgres del chart de Airflow no habría arrancado | El subchart depende de imágenes de Bitnami retiradas | Usar el Postgres del proyecto con una base `airflow_db` | Revisar las dependencias transitivas de los charts |

### Red del laboratorio

| Problema | Causa | Solución |
|---|---|---|
| No se podía instalar Argo CD desde su URL oficial | La red bloquea `raw.githubusercontent.com` (corta la conexión TLS) | Descargar los manifiestos con un `git clone` parcial a través de `github.com`, que sí está permitido |
| No abría la interfaz de Argo CD | Se usaba la IP sin puerto ni `https` | Exponer el servicio por NodePort y usar `https://IP:puerto` (firewalld no estaba activo, no hacía falta abrir puertos) |
| Se veía un MLflow distinto (3.1.4, runs de hace un mes) | El puerto 5000 de la VM lo ocupaba un MLflow de un taller anterior | Exponer el MLflow del proyecto en el puerto 5050 |

### Seguridad y repositorio

| Problema | Causa | Solución |
|---|---|---|
| Contraseñas en texto plano dentro de un manifiesto | El Secret estaba en el mismo archivo que el script de inicialización de Postgres | Separar el Secret, dejarlo fuera del repositorio y subir solo una plantilla |
| Riesgo de sobrescribir las contraseñas reales | La plantilla y el Secret real tenían el mismo nombre y estaban en la carpeta que sincroniza Argo CD | Mover la plantilla a `k8s/bootstrap/`, que Argo no sincroniza, y el Secret real fuera del repositorio |
| Carpeta de DAGs dentro de `.github` | Organización inicial incorrecta | Reestructurar: `.github` solo para workflows y `airflow/dags` para los DAGs |
| GitHub rechazaba el `push` | GitHub no acepta contraseñas para operaciones Git | Usar un Personal Access Token con permisos `repo` y `workflow` |

### Operación diaria

| Problema | Causa | Solución |
|---|---|---|
| Archivos YAML incompletos y comandos "fantasma" | Al pegar bloques largos en la terminal de Windows, el texto se cortaba y parte se ejecutaba como comandos | Crear los archivos largos desde el editor web de GitHub o con `nano`, y luego sincronizar con `git pull` |
| Un `push` usó un comando como nombre de usuario | Se pegaron varios comandos a la vez y el siguiente llenó el prompt de credenciales | Ejecutar los comandos de autenticación de a uno |
| Pods de Argo CD en error al instalarse | Arrancaron antes de que existieran sus ConfigMaps | Error transitorio: se recuperaron solos en segundos |
| El contenedor log-groomer de Airflow se reiniciaba (`OOMKilled`) | Límite de memoria de 128 Mi insuficiente | Subirlo a 512 Mi **mediante Git**, como segunda prueba de GitOps |
| El DAG no aparecía en Airflow | Un parámetro se llamaba `run_id`, palabra reservada del contexto de Airflow | Renombrarlo a `cand_run_id` y validar con `airflow dags list-import-errors` |
| Locust no aparecía tras subir su manifiesto | Argo CD revisa el repositorio cada ~3 minutos | Forzar la actualización (*hard refresh*) de la Application |
| El panel de errores de Grafana mostraba "No data" | No hubo ningún error durante la prueba | Es el comportamiento esperado; se puede ajustar la consulta para mostrar 0 % |

---

## 18. Decisiones técnicas

| Decisión | Alternativa descartada | Motivo |
|---|---|---|
| k3s como clúster | kind o minikube sobre Podman | Más estable en Rocky Linux; trae almacenamiento local y su propio runtime, sin problemas de Podman rootless |
| Podman solo para pruebas | Construir imágenes en la VM | El enunciado exige construir con CI; Podman sirvió para validar imágenes y explorar la API |
| Un Postgres con cuatro bases | Un servidor por dominio | Aislamiento lógico con menos consumo de recursos |
| Helm charts oficiales vía Argo CD | Manifiestos escritos a mano para Airflow y monitoreo | Configuración probada por la comunidad, versionada y sincronizada por GitOps |
| LocalExecutor | KubernetesExecutor o CeleryExecutor | Menos componentes y menos memoria; suficiente para una ejecución por lote |
| git-sync para los DAGs | Copiar los DAGs dentro de la imagen | Cambiar un DAG no requiere reconstruir ni redesplegar |
| Alias `@production` en MLflow | Stages (deprecados) o rutas fijas | Mecanismo actual de MLflow; la API solo conoce el alias |
| Sondeo periódico + endpoint admin | Solo recarga manual | Actualización automática con opción de forzarla |
| Logaritmo del precio + boosting | Regresión lineal | Mejor ajuste a una variable de cola larga y con nulos |
| MAE como métrica prioritaria | RMSE | Interpretable en dólares y robusto a valores extremos |
| Dashboard como ConfigMap | Dashboard creado a mano en la interfaz | Versionado y reproducible |
| Imagen oficial de Locust + script en ConfigMap | Imagen propia de Locust | Menos mantenimiento; el script sigue versionado en Git |

---

## 19. Cumplimiento de requisitos

### Requerimientos funcionales

| Requisito | Estado | Dónde se evidencia |
|---|---|---|
| RF1 – Recolección incremental | ✅ | Un lote por ejecución; hash único contra el reprocesamiento |
| RF2 – RAW y CLEAN separados | ✅ | Bases `raw_data` y `clean_data`, con trazabilidad por `batch_id` |
| RF3 – Validación y control de cambios | ✅ | Esquema, calidad, volumen, drift (KS), categorías nuevas y suficiencia |
| RF4 – Decisión automática de entrenamiento | ✅ | Bifurcación `decide_training` con reglas explícitas y auditoría |
| RF5 – Entrenamiento y registro en MLflow | ✅ | Lotes, commit, parámetros, métricas, artefactos, modelo y razón |
| RF6 – Comparación contra producción | ✅ | Mismo conjunto de prueba; regla MAE −3 % / RMSE +1 % |
| RF7 – Actualización sin redespliegue | ✅ | Paso de v1 a v2 sin reinicio; manejo de concurrencia y fallback |
| RF8 – Registro de inferencias | ✅ | Tabla `inference_logs` en RAW |
| RF9 – Streamlit | ✅ | Pestañas de inferencia y de historial |
| RF10 – Observabilidad y carga | ✅ | Prometheus, Grafana y prueba con Locust analizada |

### Entregables

| Entregable | Estado |
|---|---|
| Repositorio con todo el código | ✅ |
| DAGs funcionales y documentados | ✅ |
| Workflows de GitHub Actions → DockerHub | ✅ |
| Manifiestos y charts versionados | ✅ |
| Argo CD configurado | ✅ |
| MLflow con backend de metadatos y almacenamiento de artefactos | ✅ |
| RAW y CLEAN con evidencia de uso | ✅ |
| FastAPI consumiendo el modelo desde MLflow | ✅ |
| Streamlit con inferencia e historial | ✅ |
| Prometheus y Grafana | ✅ |
| Locust con evidencia de prueba | ✅ |
| Documentación técnica | ✅ Este documento |
| Video de sustentación | ⏳ Pendiente |

---

## 20. Limitaciones y trabajo futuro

| Limitación actual | Mejora propuesta |
|---|---|
| MLflow instala sus dependencias al arrancar el contenedor | Construir una imagen propia de MLflow con GitHub Actions |
| Los manifiestos usan la etiqueta `latest` de las imágenes propias | Que el workflow actualice el manifiesto con el SHA de la imagen, para desplegar versiones exactas por GitOps |
| Los pods del propio Argo CD no declaran recursos | Instalar Argo CD con Helm y definir sus `resources` |
| La imagen de MinIO está congelada y no recibe parches | Migrar a una distribución de MinIO mantenida |
| Una sola réplica de la API | Agregar un autoescalador horizontal (HPA) por CPU |
| La base `airflow_db` se creó a mano | Incluirla en el script de inicialización de Postgres |
| Las alertas de Prometheus están desactivadas para ahorrar recursos | Activar alertas de latencia, errores y fallos del DAG |
| El drift solo se mide en variables numéricas | Agregar pruebas de distribución sobre variables categóricas (por ejemplo, PSI o chi cuadrado) |

---

## 21. Evidencias

Las capturas están en la carpeta [`docs/`](docs/).

| # | Evidencia | Archivo |
|---|---|---|
| 1 | Argo CD con las tres aplicaciones en *Synced / Healthy* | `docs/01-argocd.png` |
| 2 | Workflows de GitHub Actions en verde | `docs/02-github-actions.png` |
| 3 | Repositorios de imágenes en DockerHub | `docs/03-dockerhub.png` |
| 4 | Grafo del DAG con sus bifurcaciones | `docs/04-airflow-dag.png` |
| 5 | Runs del experimento en MLflow | `docs/05-mlflow-runs.png` |
| 6 | Modelo `house-price` con sus versiones y el alias `@production` | `docs/06-mlflow-models.png` |
| 7 | Consulta a la tabla de auditoría | `docs/07-auditoria.png` |
| 8 | Documentación interactiva de la API y una predicción | `docs/08-api-docs.png` |
| 9 | Streamlit: inferencia | `docs/09-streamlit-inferencia.png` |
| 10 | Streamlit: historial | `docs/10-streamlit-historial.png` |
| 11 | Target de la API en Prometheus | `docs/11-prometheus-targets.png` |
| 12 | Estadísticas de Locust | `docs/12-locust.png` |
| 13 | Dashboard de Grafana durante la carga | `docs/13-grafana-carga.png` |
| 14 | Reporte HTML de Locust | `docs/locust-report.html` |

![Argo CD](docs/01-argocd.png)
![Grafo del DAG](docs/04-airflow-dag.png)
![MLflow – modelos](docs/06-mlflow-models.png)
![Streamlit – historial](docs/10-streamlit-historial.png)
![Locust](docs/12-locust.png)
![Grafana durante la carga](docs/13-grafana-carga.png)

---

## 22. Guía de despliegue

Pasos para reconstruir el sistema desde cero en una VM nueva:

1. **Preparar el clúster.** Instalar k3s en la VM y verificar que el nodo esté listo.
2. **Crear los secretos de la aplicación.** Crear el namespace `mlops`. Copiar la plantilla de `k8s/bootstrap/` fuera del repositorio, reemplazar los valores de ejemplo por contraseñas reales y aplicarla.
3. **Instalar Argo CD.** Obtener sus manifiestos oficiales (en redes que bloquean `raw.githubusercontent.com`, mediante un clon parcial de su repositorio) y aplicarlos en el namespace `argocd`. Exponer su interfaz por NodePort.
4. **Desplegar la infraestructura.** Aplicar la Application `mlops-infra`. Desde ese momento, Argo CD crea Postgres (con sus bases y tablas), MinIO (con su bucket), MLflow, la API de datos, la API de inferencia, Streamlit y Locust.
5. **Preparar Airflow y Grafana.** Crear la base `airflow_db` y los Secrets de Airflow (conexión, clave del webserver y clave Fernet). Crear el namespace `monitoring` y el Secret con la clave de Grafana.
6. **Desplegar Airflow y el monitoreo.** Aplicar las Applications `airflow` y `monitoring`.
7. **Configurar CI.** En GitHub, registrar los secrets `DOCKERHUB_USERNAME` y `DOCKERHUB_TOKEN`. Cualquier cambio en `airflow/`, `api/` o `streamlit/` publicará una nueva imagen.
8. **Ejecutar el pipeline.** Reiniciar la generación de datos de la API del curso, activar el DAG `mlops_pipeline_inmobiliario` en Airflow y lanzar la primera ejecución. El primer lote crea la línea base y la API la carga sola.
9. **Verificar.** Comprobar el estado de las Applications en Argo CD, los experimentos en MLflow, una predicción en la API o en Streamlit, el target en Prometheus y el dashboard en Grafana.
10. **Prueba de carga.** Abrir Locust y Grafana a la vez y aumentar progresivamente los usuarios.

A partir del paso 4, **ningún componente se despliega con `kubectl apply`**: todo cambio se hace con un commit en este repositorio y Argo CD lo aplica.
