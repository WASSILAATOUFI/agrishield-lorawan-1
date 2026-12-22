import os
import time
import random
from datetime import datetime
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import tensorflow as tf
from lorawan_phy_mac import SENSORS, simulate_air_transmission

# ---------------------------------------------------------
# 1. Configuration Streamlit
# ---------------------------------------------------------
st.set_page_config(
    page_title="AgriShield LoRaWAN | SOC & AI Jamming IDS",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 1.5rem;
    }
    [data-stale="true"] {
        opacity: 1 !important;
        transition: none !important;
    }
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-left: 4px solid #38bdf8;
        padding: 12px 16px;
        border-radius: 10px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }
    div[data-testid="stMetric"] label {
        color: #94a3b8 !important;
        font-size: 0.85rem !important;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #f8fafc !important;
        font-size: 1.45rem !important;
    }
    .hero-banner {
        background: linear-gradient(90deg, #0f172a 0%, #1e3a8a 50%, #065f46 100%);
        padding: 16px 22px;
        border-radius: 12px;
        color: white;
        margin-bottom: 16px;
        border: 1px solid rgba(255,255,255,0.12);
    }
    .hero-banner h2 {
        margin: 0;
        font-size: 1.45rem;
        font-weight: 700;
        color: #ffffff;
    }
    .hero-banner p {
        margin: 4px 0 0 0;
        font-size: 0.9rem;
        color: #cbd5e1;
    }
</style>
""", unsafe_allow_html=True)

TIME_STEPS = 10

# ---------------------------------------------------------
# 2. Chargement du modèle LSTM & Scaler (mis en cache)
# ---------------------------------------------------------
@st.cache_resource
def load_ids_artifacts():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model = tf.keras.models.load_model(os.path.join(base_dir, "lstm_jamming_model.keras"))
    scaler = joblib.load(os.path.join(base_dir, "scaler.pkl"))
    return model, scaler

model, scaler = load_ids_artifacts()

# ---------------------------------------------------------
# 3. Initialisation de l'état de session
# ---------------------------------------------------------
if "frames_log" not in st.session_state:
    st.session_state.frames_log = []
if "running" not in st.session_state:
    st.session_state.running = False
if "jamming_active" not in st.session_state:
    st.session_state.jamming_active = False
if "jamming_type" not in st.session_state:
    st.session_state.jamming_type = "none"
if "jammer_power_dbm" not in st.session_state:
    st.session_state.jammer_power_dbm = 22.0
if "fcnt" not in st.session_state:
    st.session_state.fcnt = 1
if "crc_window" not in st.session_state:
    st.session_state.crc_window = [1] * TIME_STEPS
if "history" not in st.session_state:
    st.session_state.history = [[-95.0, 8.5, 1.0, 10.0] for _ in range(TIME_STEPS)]
if "metrics" not in st.session_state:
    st.session_state.metrics = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}


def receive_and_analyze_frame():
    t0 = time.time()
    sensor = random.choice(SENSORS)

    pkt = simulate_air_transmission(
        sensor=sensor,
        fcnt=st.session_state.fcnt,
        jamming_active=st.session_state.jamming_active,
        jamming_type=st.session_state.jamming_type,
        jammer_power_dbm=st.session_state.jammer_power_dbm
    )
    st.session_state.fcnt += 1

    st.session_state.crc_window.append(1 if pkt["crc_ok"] else 0)
    if len(st.session_state.crc_window) > TIME_STEPS:
        st.session_state.crc_window.pop(0)
    rolling_pdr = sum(st.session_state.crc_window) / len(st.session_state.crc_window)

    features_vec = [pkt["rssi_dbm"], pkt["snr_db"], rolling_pdr, pkt["iat"]]
    st.session_state.history.append(features_vec)
    if len(st.session_state.history) > TIME_STEPS:
        st.session_state.history.pop(0)

    seq_scaled = scaler.transform(np.array(st.session_state.history))
    prob = float(model.predict(np.expand_dims(seq_scaled, axis=0), verbose=0)[0][0])
    pred = 1 if prob > 0.5 else 0
    latency_ms = round((time.time() - t0) * 1000, 2)

    gt = pkt["is_jammed_ground_truth"]
    if gt == 1 and pred == 1:
        st.session_state.metrics["tp"] += 1
    elif gt == 0 and pred == 0:
        st.session_state.metrics["tn"] += 1
    elif gt == 0 and pred == 1:
        st.session_state.metrics["fp"] += 1
    elif gt == 1 and pred == 0:
        st.session_state.metrics["fn"] += 1

    pkt["timestamp"] = datetime.now().strftime("%H:%M:%S")
    pkt["rolling_pdr_pct"] = round(rolling_pdr * 100, 1)

    return {
        "frame": pkt,
        "ids_verdict": {
            "jamming_detected": bool(pred),
            "confidence_pct": round(prob * 100, 2),
            "latency_ms": latency_ms
        },
        "metrics": st.session_state.metrics
    }


# ---------------------------------------------------------
# 4. Interface & Panneau de Contrôle
# ---------------------------------------------------------
st.markdown("""
<div class="hero-banner">
    <h2>🌾 AgriShield LoRaWAN — Centre de Supervision Cybersécurité & Détection LSTM</h2>
    <p>Protection des réseaux IoT agricoles (Bande EU 868 MHz) • Simulation PHY/MAC & Détection d'Attaques Jamming en Temps Réel</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### 🎛️ Panneau de Contrôle")

    col_s1, col_s2 = st.columns(2)
    if col_s1.button("▶️ Démarrer", use_container_width=True, type="primary" if not st.session_state.running else "secondary"):
        st.session_state.running = True
    if col_s2.button("⏸️ Pause", use_container_width=True):
        st.session_state.running = False

    st.divider()
    st.markdown("### ☠️ Simulateur d'Attaque")
    st.caption("Configurez le brouilleur radio (Jammer) sur la bande 868 MHz :")

    attack_mode = st.radio(
        "Mode d'attaque :",
        ["🟢 Aucun (Canal Sain)", "🔴 Constant Jamming (Continu)", "🟠 Reactive Jamming (Intelligent)"],
        index=0
    )

    jammer_power = st.slider("Puissance du Jammer (dBm)", min_value=10, max_value=30, value=22)

    if st.button("⚡ Appliquer le scénario", use_container_width=True, type="primary"):
        if "Aucun" in attack_mode:
            st.session_state.jamming_active = False
            st.session_state.jamming_type = "none"
        elif "Constant" in attack_mode:
            st.session_state.jamming_active = True
            st.session_state.jamming_type = "constant"
        else:
            st.session_state.jamming_active = True
            st.session_state.jamming_type = "reactive"
        st.session_state.jammer_power_dbm = float(jammer_power)
        st.toast("Configuration radio mise à jour !", icon="📡")

    st.divider()
    if st.button("🔄 Réinitialiser la session", use_container_width=True):
        st.session_state.metrics = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
        st.session_state.crc_window = [1] * TIME_STEPS
        st.session_state.history = [[-95.0, 8.5, 1.0, 10.0] for _ in range(TIME_STEPS)]
        st.session_state.frames_log = []
        st.toast("Logs et métriques réinitialisés", icon="🧹")


def build_farm_topology_fig(last_sensor, jamming_on, detected):
    fig = go.Figure()
    nodes = [
        {"name": "Gateway LoRaWAN (Base)", "x": 0.0, "y": 0.0, "color": "#38bdf8", "size": 22, "symbol": "diamond"},
        {"name": "Capteur_Sol_Nord", "x": -0.8, "y": 0.9, "color": "#10b981", "size": 14, "symbol": "circle"},
        {"name": "Capteur_Humidite_Sud", "x": 1.4, "y": -1.8, "color": "#10b981", "size": 14, "symbol": "circle"},
        {"name": "Station_Meteo_Est", "x": 2.6, "y": 2.1, "color": "#10b981", "size": 14, "symbol": "circle"},
        {"name": "Capteur_Irrigation_Ouest", "x": -1.5, "y": -0.9, "color": "#10b981", "size": 14, "symbol": "circle"},
    ]

    for n in nodes[1:]:
        is_active_sender = (n["name"] == last_sensor)
        line_color = "#f43f5e" if (is_active_sender and detected) else ("#38bdf8" if is_active_sender else "rgba(148,163,184,0.25)")
        line_width = 3.5 if is_active_sender else 1.2
        fig.add_trace(go.Scatter(
            x=[n["x"], 0], y=[n["y"], 0],
            mode="lines",
            line=dict(color=line_color, width=line_width, dash="solid" if is_active_sender else "dot"),
            hoverinfo="none", showlegend=False
        ))

    for n in nodes:
        fig.add_trace(go.Scatter(
            x=[n["x"]], y=[n["y"]],
            mode="markers+text",
            text=[n["name"].replace("_", " ")],
            textposition="top center",
            textfont=dict(size=10, color="#e2e8f0"),
            marker=dict(size=n["size"], color=n["color"], symbol=n["symbol"], line=dict(width=2, color="#0f172a")),
            name=n["name"], showlegend=False
        ))

    if jamming_on:
        fig.add_trace(go.Scatter(
            x=[0.6], y=[0.5],
            mode="markers+text",
            text=["☠️ JAMMER 868 MHz"],
            textposition="bottom center",
            textfont=dict(size=11, color="#fda4af"),
            marker=dict(size=20, color="#f43f5e", symbol="x", line=dict(width=2, color="white")),
            showlegend=False
        ))
        fig.add_shape(
            type="circle", xref="x", yref="y",
            x0=-0.6, y0=-0.7, x1=1.8, y1=1.7,
            line=dict(color="rgba(244, 63, 94, 0.7)", width=2, dash="dash"),
            fillcolor="rgba(244, 63, 94, 0.15)"
        )

    fig.update_layout(
        title=dict(text="🗺️ Topologie Radio de la Ferme (Temps Réel)", font=dict(size=13, color="#f8fafc")),
        xaxis=dict(range=[-3.2, 3.4], showgrid=True, gridcolor="rgba(148,163,184,0.1)", zeroline=False, title="Distance Est-Ouest (km)"),
        yaxis=dict(range=[-2.6, 2.8], showgrid=True, gridcolor="rgba(148,163,184,0.1)", zeroline=False, title="Distance Nord-Sud (km)"),
        height=340,
        margin=dict(l=10, r=10, t=38, b=10),
        paper_bgcolor="#0f172a",
        plot_bgcolor="#1e293b"
    )
    return fig


def render_dashboard_content(data):
    f = data["frame"]
    ids = data["ids_verdict"]
    m = data["metrics"]

    if ids["jamming_detected"]:
        st.error(
            f"🚨 **ALERTE INTRUSION DÉTECTÉE PAR LSTM** — Brouillage radio actif sur `{f['freq_mhz']} MHz` "
            f"| Confiance IA : **{ids['confidence_pct']}%** | Latence : **{ids['latency_ms']} ms**"
        )
    else:
        st.success(
            f"✅ **RÉSEAU AGRICOLE SÉCURISÉ** — Dernière trame reçue de **{f['sensor_name']}** (`CRC_OK`) "
            f"| Risque : **{ids['confidence_pct']}%** | Latence : **{ids['latency_ms']} ms**"
        )

    total = m["tp"] + m["tn"] + m["fp"] + m["fn"]
    acc = ((m["tp"] + m["tn"]) / total * 100) if total > 0 else 0
    prec = (m["tp"] / (m["tp"] + m["fp"]) * 100) if (m["tp"] + m["fp"]) > 0 else 100
    rec = (m["tp"] / (m["tp"] + m["fn"]) * 100) if (m["tp"] + m["fn"]) > 0 else 100
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("📶 RSSI Canal", f"{f['rssi_dbm']} dBm")
    k2.metric("🔊 SINR (Qualité)", f"{f['snr_db']} dB")
    k3.metric("📦 Intégrité CRC", f"{f['rolling_pdr_pct']} %")
    k4.metric("🎯 Accuracy IDS", f"{acc:.1f} %")
    k5.metric("⚖️ F1-Score IDS", f"{f1:.1f} %")

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    df_all = pd.DataFrame(st.session_state.frames_log[-50:])
    col_map, col_charts = st.columns([1.0, 1.35])

    with col_map:
        topo_fig = build_farm_topology_fig(f["sensor_name"], bool(f["is_jammed_ground_truth"]), ids["jamming_detected"])
        st.plotly_chart(topo_fig, use_container_width=True, key=f"topo_{f['fcnt']}")

    with col_charts:
        fig = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            subplot_titles=("Évolution Physique : RSSI (dBm) & SINR (dB)", "Détection Temporelle LSTM (0 = Sain, 1 = Attaque)"),
            vertical_spacing=0.16
        )
        fig.add_trace(go.Scatter(x=df_all["FCnt"], y=df_all["RSSI"], name="RSSI (dBm)", line=dict(color="#38bdf8", width=2.2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=df_all["FCnt"], y=df_all["SINR"], name="SINR (dB)", line=dict(color="#fb923c", width=2.2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=df_all["FCnt"], y=df_all["Jamming_Reel"], name="Attaque Réelle", line=dict(color="#94a3b8", dash="dash")), row=2, col=1)
        fig.add_trace(go.Scatter(x=df_all["FCnt"], y=df_all["Verdict_LSTM"], name="Prédiction LSTM", line=dict(color="#f43f5e", width=3)), row=2, col=1)
        fig.update_layout(
            height=340,
            paper_bgcolor="#0f172a",
            plot_bgcolor="#1e293b",
            font=dict(color="#e2e8f0", size=11),
            margin=dict(l=15, r=15, t=38, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1)
        )
        st.plotly_chart(fig, use_container_width=True, key=f"signals_{f['fcnt']}")

    with st.expander("🔍 Inspecteur de Trames LoRaWAN (Sniffer PHY/MAC & Décodage Hexadécimal)", expanded=True):
        cols_show = ["FCnt", "Heure", "Capteur", "Freq", "Trame_Hex_Recue", "Statut_CRC", "Donnees_Decodees"]
        df_sniff = df_all[cols_show].iloc[::-1].head(6)
        st.dataframe(df_sniff, use_container_width=True, hide_index=True)


@st.fragment(run_every=1.0 if st.session_state.running else None)
def live_simulation_fragment():
    if st.session_state.running:
        res = receive_and_analyze_frame()
        st.session_state.last_data = res
        f = res["frame"]
        ids = res["ids_verdict"]

        decoded_str = (
            f"🌡️ {f['decoded_payload']['temp_c']}°C  |  💧 {f['decoded_payload']['hum_pct']}%"
            if f["decoded_payload"]
            else "❌ CORROMPU (Bits altérés)"
        )

        st.session_state.frames_log.append({
            "FCnt": f["fcnt"],
            "Heure": f["timestamp"],
            "Capteur": f"{f['sensor_name']} ({f['dev_addr']})",
            "Freq": f"{f['freq_mhz']} MHz • {f['sf']}",
            "Trame_Hex_Recue": f["rx_hex"],
            "Statut_CRC": "✅ CRC_OK" if f["crc_ok"] else "🚨 CRC_FAIL",
            "Donnees_Decodees": decoded_str,
            "RSSI": f["rssi_dbm"],
            "SINR": f["snr_db"],
            "Jamming_Reel": f["is_jammed_ground_truth"],
            "Verdict_LSTM": int(ids["jamming_detected"])
        })
        render_dashboard_content(res)
    elif "last_data" in st.session_state and len(st.session_state.frames_log) > 0:
        st.info("⏸️ **Simulation en pause** — Cliquez sur **▶️ Démarrer** à gauche pour reprendre.")
        render_dashboard_content(st.session_state.last_data)
    else:
        st.info("👈 Cliquez sur **▶️ Démarrer** dans le panneau à gauche pour lancer la supervision en temps réel.")


live_simulation_fragment()
