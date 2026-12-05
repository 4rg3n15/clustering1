import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="AndesRetail · Segmentación", page_icon="🛍️", layout="wide")

VARIABLES = ["Recencia_Dias", "Frecuencia_Compras", "Gasto_Total_USD"]  # mismas del entrenamiento
EJES = ["Recencia_Dias", "Frecuencia_Compras", "Gasto_Total_USD", "Antiguedad_Meses",
        "Articulos_Por_Orden", "Descuento_Promedio_Pct", "Puntaje_Satisfaccion"]


@st.cache_resource
def cargar_modelo():
    return joblib.load("scaler.joblib"), joblib.load("kmeans.joblib")


@st.cache_data
def cargar_datos():
    return pd.read_csv("clientes_segmentados.csv"), pd.read_csv("perfiles_clusters.csv")


scaler, kmeans = cargar_modelo()
clientes, perfiles = cargar_datos()
orden = {"Segmento": list(perfiles["Segmento"])}

st.title("🛍️ AndesRetail — Segmentación de clientes")
st.caption(f"Clustering RFM (Yeo-Johnson + K-Means, k = {kmeans.n_clusters}) sobre {len(clientes):,} clientes.")

tab1, tab2 = st.tabs(["🔍 Exploración visual de los clústeres", "🎯 Clasificación de nuevos clientes"])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    modo = c1.radio("Tipo de gráfico", ["3D", "2D"], horizontal=True)
    eje_x = c2.selectbox("Eje X", EJES, index=0)
    eje_y = c3.selectbox("Eje Y", EJES, index=1)
    eje_z = c4.selectbox("Eje Z", EJES, index=2, disabled=(modo == "2D"))

    detalle = ["CustomerID", "Pais", "Canal_Principal", "Categoria_Favorita"]
    if modo == "3D":
        fig = px.scatter_3d(clientes, x=eje_x, y=eje_y, z=eje_z, color="Segmento",
                            category_orders=orden, hover_data=detalle, opacity=0.7, height=650)
    else:
        fig = px.scatter(clientes, x=eje_x, y=eje_y, color="Segmento",
                         category_orders=orden, hover_data=detalle, opacity=0.7, height=600)
    st.plotly_chart(fig)

    st.subheader("Perfiles de los segmentos")
    st.dataframe(perfiles[["Segmento", "Descripcion", "Oferta"]], hide_index=True)

with tab2:
    st.write("Ingresa los datos de compra del cliente. El modelo usa las tres variables RFM con las que fue entrenado.")
    with st.form("nuevo_cliente"):
        c1, c2, c3 = st.columns(3)
        recencia = c1.number_input("Recencia (días desde la última compra)", min_value=0, max_value=400, value=30)
        frecuencia = c2.number_input("Frecuencia (número de pedidos)", min_value=1, max_value=60, value=8)
        gasto = c3.number_input("Gasto total (USD)", min_value=1.0, max_value=10000.0, value=600.0, step=10.0)
        enviado = st.form_submit_button("Clasificar cliente", type="primary")

    if enviado:
        nuevo = pd.DataFrame([[recencia, frecuencia, gasto]], columns=VARIABLES)
        cluster = int(kmeans.predict(scaler.transform(nuevo))[0])  # mismas transformaciones del entrenamiento
        perfil = perfiles.set_index("Cluster").loc[cluster]

        st.success(f"Segmento asignado: **{perfil['Segmento']}**")
        st.markdown(f"**Perfil del segmento:** {perfil['Descripcion']}")
        st.info(f"**Oferta comercial recomendada:** {perfil['Oferta']}")

        promedio = clientes.loc[clientes["Cluster"] == cluster, VARIABLES].mean()
        m1, m2, m3 = st.columns(3)
        m1.metric("Recencia", f"{recencia} días", f"{recencia - promedio['Recencia_Dias']:+.0f} vs. segmento", delta_color="inverse")
        m2.metric("Frecuencia", f"{frecuencia} pedidos", f"{frecuencia - promedio['Frecuencia_Compras']:+.1f} vs. segmento")
        m3.metric("Gasto", f"${gasto:,.0f}", f"{gasto - promedio['Gasto_Total_USD']:+,.0f} vs. segmento")
