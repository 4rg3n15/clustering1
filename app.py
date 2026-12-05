import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="AndesRetail · Segmentación", page_icon="🛍️", layout="wide")

VARIABLES = ["Recencia_Dias", "Frecuencia_Compras", "Gasto_Total_USD"]  # mismas del entrenamiento
EJES = ["Recencia_Dias", "Frecuencia_Compras", "Gasto_Total_USD", "Antiguedad_Meses",
        "Articulos_Por_Orden", "Descuento_Promedio_Pct", "Puntaje_Satisfaccion"]

st.markdown("""
<style>
.banner {background: linear-gradient(120deg, #0F2A36 0%, #1D4E4F 55%, #2E7D6B 100%);
         padding: 1.8rem 2.2rem; border-radius: 16px; margin-bottom: 1.2rem;
         box-shadow: 0 6px 18px rgba(0,0,0,.18);}
.banner h1 {color: #FFFFFF; font-size: 1.9rem; margin: 0 0 .7rem 0; padding: 0;}
.banner p {color: #DCEBE8; font-size: 1rem; margin: 0;}
div[data-testid="stMetric"] {background: #FFFFFF; border: 1px solid #E3E8EE; border-radius: 12px;
                             padding: 1rem 1.2rem; box-shadow: 0 1px 4px rgba(0,0,0,.06);}
div[data-testid="stMetricValue"] {font-size: 1.75rem;}
span[data-baseweb="tag"] {background-color: #2E6F62 !important;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def cargar_modelo():
    return joblib.load("scaler.joblib"), joblib.load("kmeans.joblib")


@st.cache_data
def cargar_datos():
    return (pd.read_csv("clientes_segmentados.csv"), pd.read_csv("perfiles_clusters.csv"),
            pd.read_csv("auditoria.csv"), pd.read_csv("evaluacion_k.csv"),
            pd.read_csv("comparacion_algoritmos.csv"))


scaler, kmeans = cargar_modelo()
clientes, perfiles, auditoria, evaluacion_k, comparacion = cargar_datos()
orden = {"Segmento": list(perfiles["Segmento"])}

# ---------------- Panel lateral de filtros globales ----------------
st.sidebar.markdown("## 🎛️ Filtros Globales")
st.sidebar.caption("Aplica filtros dinámicos sobre las pestañas de Resumen y Exploración Visual.")


def multiselect(etiqueta, columna, opciones=None):
    opciones = opciones or sorted(clientes[columna].unique())
    return st.sidebar.multiselect(etiqueta, opciones, default=opciones)


segmentos = multiselect("Segmento / Clúster", "Segmento", orden["Segmento"])
paises = multiselect("País", "Pais")
categorias = multiselect("Categoría Favorita", "Categoria_Favorita")
canales = multiselect("Canal Principal", "Canal_Principal")

g_min, g_max = float(clientes["Gasto_Total_USD"].min()), float(clientes["Gasto_Total_USD"].max())
gasto = st.sidebar.slider("Gasto Total (USD)", g_min, g_max, (g_min, g_max))
r_min, r_max = int(clientes["Recencia_Dias"].min()), int(clientes["Recencia_Dias"].max())
recencia = st.sidebar.slider("Recencia (Días)", r_min, r_max, (r_min, r_max))

filtro = clientes[
    clientes["Segmento"].isin(segmentos)
    & clientes["Pais"].isin(paises)
    & clientes["Categoria_Favorita"].isin(categorias)
    & clientes["Canal_Principal"].isin(canales)
    & clientes["Gasto_Total_USD"].between(*gasto)
    & clientes["Recencia_Dias"].between(*recencia)
]

st.sidebar.download_button("⬇️ Descargar base filtrada (CSV)",
                           data=filtro.to_csv(index=False).encode("utf-8-sig"),
                           file_name="clientes_filtrados.csv", mime="text/csv")

# ---------------- Encabezado ----------------
st.markdown(f"""
<div class="banner">
  <h1>🛍️ AndesRetail — Inteligencia Comercial y Segmentación de Clientes</h1>
  <p>Plataforma interactiva de analítica descriptiva, clustering RFM (Yeo-Johnson + K-Means, k = {kmeans.n_clusters})
  y clasificación en tiempo real para estrategias de retención y fidelización en Latinoamérica.</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["📊 1. Resumen Ejecutivo y KPIs", "🔍 2. Exploración Visual de Clústeres",
                                  "🎯 3. Simulador de Nuevos Clientes", "🧪 4. Metodología y Auditoría"])
sin_datos = "Ningún cliente cumple los filtros seleccionados. Amplía la selección en el panel lateral."

# ---------------- 1. Resumen ejecutivo ----------------
with tab1:
    if filtro.empty:
        st.warning(sin_datos)
    else:
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Clientes Seleccionados", f"{len(filtro):,}",
                  f"{len(filtro) / len(clientes):.1%} de cartera", delta_color="off")
        k2.metric("Gasto Promedio (USD)", f"${filtro['Gasto_Total_USD'].mean():,.2f}",
                  f"{filtro['Gasto_Total_USD'].mean() - clientes['Gasto_Total_USD'].mean():+,.2f} vs. global")
        k3.metric("Recencia Media (Días)", f"{filtro['Recencia_Dias'].mean():.1f} días",
                  f"{filtro['Recencia_Dias'].mean() - clientes['Recencia_Dias'].mean():+.1f} d vs. global",
                  delta_color="inverse")
        k4.metric("Satisfacción Promedio", f"{filtro['Puntaje_Satisfaccion'].mean():.2f} / 5.0",
                  f"{filtro['Puntaje_Satisfaccion'].mean() - clientes['Puntaje_Satisfaccion'].mean():+.2f} vs. global")
        k5.metric("Ingresos Acumulados", f"${filtro['Gasto_Total_USD'].sum():,.0f}",
                  f"{filtro['Gasto_Total_USD'].sum() / clientes['Gasto_Total_USD'].sum():.1%} del total",
                  delta_color="off")

        st.subheader("📋 Tabla Comparativa por Segmento y Estrategia Comercial")
        resumen = filtro.groupby("Segmento").agg(
            Clientes=("CustomerID", "count"), Ingresos=("Gasto_Total_USD", "sum"),
            Gasto_Prom=("Gasto_Total_USD", "mean"), Frecuencia=("Frecuencia_Compras", "mean"),
            Recencia=("Recencia_Dias", "mean"), Satisfaccion=("Puntaje_Satisfaccion", "mean"),
        )
        resumen["% Clientes"] = resumen["Clientes"] / resumen["Clientes"].sum() * 100
        resumen["% Ingresos"] = resumen["Ingresos"] / resumen["Ingresos"].sum() * 100
        resumen = resumen.join(perfiles.set_index("Segmento")[["Descripcion", "Oferta"]])
        resumen = resumen.reindex([s for s in orden["Segmento"] if s in resumen.index]).reset_index()
        st.dataframe(
            resumen[["Segmento", "Clientes", "% Clientes", "% Ingresos", "Gasto_Prom", "Frecuencia",
                     "Recencia", "Satisfaccion", "Descripcion", "Oferta"]],
            hide_index=True,
            column_config={
                "% Clientes": st.column_config.NumberColumn(format="%.1f%%"),
                "% Ingresos": st.column_config.NumberColumn(format="%.1f%%"),
                "Gasto_Prom": st.column_config.NumberColumn("Gasto Prom. (USD)", format="dollar"),
                "Frecuencia": st.column_config.NumberColumn(format="%.1f"),
                "Recencia": st.column_config.NumberColumn("Recencia (Días)", format="%.1f"),
                "Satisfaccion": st.column_config.NumberColumn("Satisfacción", format="%.2f"),
                "Descripcion": st.column_config.TextColumn("Descripción del Perfil", width="large"),
                "Oferta": st.column_config.TextColumn("Oferta Comercial", width="large"),
            },
        )

        st.subheader("🌎 Composición de la Cartera y Participación de Valor")
        dimension = st.radio("Ver composición por", ["Pais", "Categoria_Favorita"], horizontal=True,
                             format_func=lambda c: "País" if c == "Pais" else "Categoría Favorita")
        c1, c2 = st.columns([2, 1])
        c1.plotly_chart(px.histogram(filtro, x=dimension, color="Segmento", barmode="stack",
                                     category_orders=orden, labels={dimension: ""},
                                     title="Clientes por segmento"))
        c2.plotly_chart(px.pie(filtro, names="Segmento", values="Gasto_Total_USD", hole=0.45,
                               category_orders=orden, title="Participación en ingresos"))

# ---------------- 2. Exploración visual ----------------
with tab2:
    if filtro.empty:
        st.warning(sin_datos)
    else:
        c1, c2, c3, c4 = st.columns(4)
        modo = c1.radio("Tipo de gráfico", ["3D", "2D"], horizontal=True)
        eje_x = c2.selectbox("Eje X", EJES, index=0)
        eje_y = c3.selectbox("Eje Y", EJES, index=1)
        eje_z = c4.selectbox("Eje Z", EJES, index=2, disabled=(modo == "2D"))
        detalle = ["CustomerID", "Pais", "Canal_Principal", "Categoria_Favorita"]
        if modo == "3D":
            fig = px.scatter_3d(filtro, x=eje_x, y=eje_y, z=eje_z, color="Segmento",
                                category_orders=orden, hover_data=detalle, opacity=0.7, height=650)
        else:
            fig = px.scatter(filtro, x=eje_x, y=eje_y, color="Segmento",
                             category_orders=orden, hover_data=detalle, opacity=0.7, height=600)
        st.plotly_chart(fig)

# ---------------- 3. Simulador ----------------
with tab3:
    st.subheader("🎯 Clasificación de un nuevo cliente")
    st.write("El modelo usa las tres variables RFM con las que fue entrenado. "
             "Se aplican el mismo escalado (Yeo-Johnson) y el mismo K-Means del entrenamiento.")
    with st.form("nuevo_cliente"):
        c1, c2, c3 = st.columns(3)
        n_recencia = c1.number_input("Recencia (días desde la última compra)", min_value=0, max_value=400, value=30)
        n_frecuencia = c2.number_input("Frecuencia (número de pedidos)", min_value=1, max_value=60, value=8)
        n_gasto = c3.number_input("Gasto total (USD)", min_value=1.0, max_value=10000.0, value=600.0, step=10.0)
        enviado = st.form_submit_button("Clasificar cliente", type="primary")

    if enviado:
        nuevo = pd.DataFrame([[n_recencia, n_frecuencia, n_gasto]], columns=VARIABLES)
        cluster = int(kmeans.predict(scaler.transform(nuevo))[0])
        perfil = perfiles.set_index("Cluster").loc[cluster]

        st.success(f"Segmento asignado: **{perfil['Segmento']}**")
        st.markdown(f"**Perfil del segmento:** {perfil['Descripcion']}")
        st.info(f"**Oferta comercial recomendada:** {perfil['Oferta']}")

        promedio = clientes.loc[clientes["Cluster"] == cluster, VARIABLES].mean()
        m1, m2, m3 = st.columns(3)
        m1.metric("Recencia", f"{n_recencia} días",
                  f"{n_recencia - promedio['Recencia_Dias']:+.0f} vs. segmento", delta_color="inverse")
        m2.metric("Frecuencia", f"{n_frecuencia} pedidos",
                  f"{n_frecuencia - promedio['Frecuencia_Compras']:+.1f} vs. segmento")
        m3.metric("Gasto", f"${n_gasto:,.0f}", f"{n_gasto - promedio['Gasto_Total_USD']:+,.0f} vs. segmento")

# ---------------- 4. Metodología y auditoría ----------------
with tab4:
    st.subheader("🧹 Auditoría de la preparación de datos")
    st.dataframe(auditoria, hide_index=True)

    st.subheader("📐 Selección del número de segmentos")
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.line(evaluacion_k, x="k", y="Inercia", markers=True, title="Método del codo"))
    c2.plotly_chart(px.line(evaluacion_k, x="k", y="Silueta", markers=True, title="Coeficiente de silueta"))
    mejor = evaluacion_k.loc[evaluacion_k["Silueta"].idxmax()]
    st.write(f"Se eligió **k = {kmeans.n_clusters}**: la silueta máxima ({mejor['Silueta']:.3f}) está en "
             f"k = {int(mejor['k'])} y coincide con el codo de la inercia.")

    st.subheader("⚖️ Comparación de algoritmos (k = 4)")
    st.dataframe(comparacion, hide_index=True)

    st.subheader("🧠 Modelo")
    st.markdown(
        "- **Variables:** Recencia, Frecuencia y Gasto (RFM). La antigüedad es redundante con la frecuencia "
        "(r ≈ 0.91); los artículos por orden y el descuento bajan la silueta a la mitad.\n"
        "- **Transformación:** Yeo-Johnson + estandarización (`scaler.joblib`), por el sesgo de la recencia y el gasto.\n"
        "- **Algoritmo:** K-Means (`kmeans.joblib`). Gana en silueta, Calinski-Harabasz y Davies-Bouldin, "
        "y permite asignar clientes nuevos con `predict`.\n"
        "- **Etiquetas de negocio:** asignadas por reglas sobre los promedios (mayor recencia → En Riesgo; "
        "mayor gasto → VIP; menor frecuencia → Nuevos; resto → Leales)."
    )
