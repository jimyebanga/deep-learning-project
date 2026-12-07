
# ============================================================
# APPLICATION DE PREVISION BOURSIERE - GENERAL ELECTRIC
# Deep Learning : BiLSTM - PyTorch
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import joblib
import matplotlib.pyplot as plt

from pathlib import Path


# ============================================================
# 1. CONFIGURATION ET CHEMINS
# ============================================================

st.set_page_config(
    page_title="GE | Prévisions boursières",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent.parent

STOCK_DIR = (
    BASE_DIR
    / "03_STOCK_PREDICTION"
    / "01_DATA"
    / "stock"
)

DATA_PATH = STOCK_DIR / "GE_historical.csv"

MODEL_PATH = (
    BASE_DIR
    / "03_STOCK_PREDICTION"
    / "models"
    / "bilstm_ge.pth"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

LOOKBACK = 60
HORIZON = 20


# ============================================================
# 2. STYLE CSS
# ============================================================

st.markdown("""
<style>

.stApp {
    background-color: #F4F7FB;
    color: #172B4D;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

[data-testid="stSidebar"] {
    background-color: #10243A;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #10243A;
    margin-bottom: 3px;
}

.subtitle {
    color: #718096;
    font-size: 15px;
    margin-bottom: 25px;
}

.section-title {
    font-size: 21px;
    font-weight: 700;
    color: #10243A;
    margin-top: 25px;
    margin-bottom: 15px;
}

.metric-card {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #E6ECF2;
    box-shadow: 0 3px 12px rgba(16,36,58,0.04);
    min-height: 125px;
}

.metric-label {
    color: #718096;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #10243A;
    font-size: 25px;
    font-weight: 800;
    margin-top: 9px;
}

.metric-caption {
    color: #8492A6;
    font-size: 12px;
    margin-top: 5px;
}

div.stButton > button {
    background-color: #1769AA;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 12px 25px;
    font-weight: 700;
    min-height: 45px;
}

div.stButton > button:hover {
    background-color: #105487;
    color: white;
    border: none;
}

div[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
}

.footer {
    text-align: center;
    color: #8492A6;
    font-size: 12px;
    padding-top: 35px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. BARRE LATERALE
# ============================================================

with st.sidebar:

    st.markdown("# 📈 GE FINANCE")

    st.caption("PLATEFORME DE PRÉVISION BOURSIÈRE")

    st.divider()

    st.markdown("### À propos du projet")

    st.write(
        "Application de prévision du cours de clôture "
        "de General Electric à l'aide du Deep Learning."
    )

    st.markdown("### Technologie")

    st.write("• PyTorch")
    st.write("• Réseau BiLSTM")
    st.write("• MinMaxScaler")
    st.write("• Streamlit")

    st.divider()

    st.markdown("### Paramètres du modèle")

    st.write(f"Historique utilisé : {LOOKBACK} séances")
    st.write(f"Horizon : {HORIZON} séances")

    st.divider()

    st.caption("Projet académique de Deep Learning")


# ============================================================
# 4. ARCHITECTURE BiLSTM
# ============================================================

class BiLSTM(nn.Module):

    def __init__(
        self,
        input_size=1,
        hidden_size=32,
        num_layers=1,
        dropout=0.2
    ):
        super(BiLSTM, self).__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(dropout)

        self.fc = nn.Linear(hidden_size * 2, 1)

    def forward(self, x):

        output, (hidden, cell) = self.lstm(x)

        forward_hidden = hidden[-2]
        backward_hidden = hidden[-1]

        combined = torch.cat(
            (forward_hidden, backward_hidden),
            dim=1
        )

        combined = self.dropout(combined)

        return self.fc(combined)


# ============================================================
# 5. CHARGEMENT DU MODELE
# ============================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Modèle introuvable : {MODEL_PATH}"
        )

    model = BiLSTM().to(DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:

        state_dict = checkpoint["model_state_dict"]

    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:

        state_dict = checkpoint["state_dict"]

    else:

        state_dict = checkpoint

    model.load_state_dict(state_dict)

    model.eval()

    return model


# ============================================================
# 6. CHARGEMENT DU SCALER
# ============================================================

@st.cache_resource
def load_scaler():

    search_dirs = [
        STOCK_DIR,
        BASE_DIR / "01_DATA",
        BASE_DIR
    ]

    for directory in search_dirs:

        if directory.exists():

            matches = list(
                directory.rglob("GE_scaler.pkl")
            )

            if matches:

                return joblib.load(matches[0])

    raise FileNotFoundError(
        "Le fichier GE_scaler.pkl est introuvable. "
        "Vérifiez sa présence dans 01_DATA/processed."
    )


# ============================================================
# 7. CHARGEMENT DES DONNEES
# ============================================================

@st.cache_data
def load_data():

    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Fichier CSV introuvable : {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    date_col = next(
        (
            col for col in df.columns
            if col.lower() == "date"
        ),
        None
    )

    close_col = next(
        (
            col for col in df.columns
            if col.lower() == "close"
        ),
        None
    )

    if close_col is None:
        raise ValueError(
            "La colonne Close est absente du fichier CSV."
        )

    if date_col is not None:

        df[date_col] = pd.to_datetime(
            df[date_col],
            errors="coerce"
        )

        df = df.dropna(subset=[date_col])

        df = df.sort_values(date_col)

        df = df.rename(
            columns={date_col: "Date"}
        )

    else:

        df["Date"] = pd.bdate_range(
            end=pd.Timestamp.today(),
            periods=len(df)
        )

    df["Close"] = pd.to_numeric(
        df[close_col],
        errors="coerce"
    )

    df = df.dropna(
        subset=["Close"]
    )

    return df[
        ["Date", "Close"]
    ].reset_index(drop=True)


# ============================================================
# 8. PREVISION RECURSIVE
# ============================================================

def forecast_future(model, scaler, data, horizon=20):

    if len(data) < LOOKBACK:
        raise ValueError(
            f"Au moins {LOOKBACK} observations sont nécessaires."
        )

    scaled_data = scaler.transform(
        data.reshape(-1, 1)
    )

    current_sequence = scaled_data[-LOOKBACK:].copy()

    predictions_scaled = []

    model.eval()

    with torch.no_grad():

        for _ in range(horizon):

            input_tensor = torch.tensor(
                current_sequence,
                dtype=torch.float32
            ).reshape(
                1,
                LOOKBACK,
                1
            ).to(DEVICE)

            prediction = model(input_tensor)

            predicted_value = (
                prediction.cpu().numpy()[0, 0]
            )

            predictions_scaled.append(
                predicted_value
            )

            current_sequence = np.vstack([
                current_sequence[1:],
                [[predicted_value]]
            ])

    predictions = scaler.inverse_transform(
        np.array(
            predictions_scaled
        ).reshape(-1, 1)
    ).flatten()

    return predictions


# ============================================================
# 9. CHARGEMENT DES RESSOURCES
# ============================================================

try:

    model = load_model()

    scaler = load_scaler()

    df = load_data()

except Exception as e:

    st.error(
        f"Impossible de charger les ressources : {e}"
    )

    st.stop()


# ============================================================
# 10. EN-TETE
# ============================================================

st.markdown(
    '<div class="main-title">Tableau de bord boursier</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Analyse historique et prévision du cours '
    'de clôture de General Electric (GE)</div>',
    unsafe_allow_html=True
)


# ============================================================
# 11. INDICATEURS FINANCIERS
# ============================================================

if len(df) < 2:
    st.error(
        "Le fichier historique doit contenir au moins deux observations."
    )
    st.stop()

last_price = df["Close"].iloc[-1]

previous_price = df["Close"].iloc[-2]

variation = (
    (last_price - previous_price) / previous_price
) * 100

highest_price = df["Close"].tail(252).max()

lowest_price = df["Close"].tail(252).min()

st.markdown(
    '<div class="section-title">Vue d’ensemble du marché</div>',
    unsafe_allow_html=True
)

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Dernier cours de clôture</div>
        <div class="metric-value">{last_price:.2f} $</div>
        <div class="metric-caption">Dernière observation disponible</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    color = "#15966A" if variation >= 0 else "#D64545"

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Variation journalière</div>
        <div class="metric-value" style="color:{color}">
            {variation:+.2f} %
        </div>
        <div class="metric-caption">Par rapport à la séance précédente</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Plus haut récent</div>
        <div class="metric-value">{highest_price:.2f} $</div>
        <div class="metric-caption">Sur les 252 dernières observations</div>
    </div>
    """, unsafe_allow_html=True)

with c4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Plus bas récent</div>
        <div class="metric-value">{lowest_price:.2f} $</div>
        <div class="metric-caption">Sur les 252 dernières observations</div>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# 12. GRAPHIQUE HISTORIQUE
# ============================================================

st.markdown(
    '<div class="section-title">Évolution historique du cours</div>',
    unsafe_allow_html=True
)

fig, ax = plt.subplots(figsize=(13, 5))

fig.patch.set_facecolor("white")
ax.set_facecolor("white")

ax.plot(
    df["Date"],
    df["Close"],
    color="#1769AA",
    linewidth=1.8,
    label="Cours de clôture"
)

ax.fill_between(
    df["Date"],
    df["Close"],
    alpha=0.08,
    color="#1769AA"
)

ax.set_ylabel("Prix (USD)")
ax.set_xlabel("Date")
ax.grid(alpha=0.2)
ax.legend(frameon=False)

for spine in ax.spines.values():
    spine.set_visible(False)

plt.tight_layout()

st.pyplot(fig, use_container_width=True)

plt.close(fig)


# ============================================================
# 13. PREVISIONS
# ============================================================

st.markdown(
    '<div class="section-title">Prévisions du cours boursier</div>',
    unsafe_allow_html=True
)

st.write(
    "Le modèle BiLSTM utilise les 60 dernières observations "
    "pour estimer le cours de clôture des 20 prochaines séances."
)

if st.button(
    "Générer les prévisions",
    use_container_width=True
):

    try:

        with st.spinner("Calcul des prévisions..."):

            historical_values = df["Close"].values

            predictions = forecast_future(
                model,
                scaler,
                historical_values,
                HORIZON
            )

        last_date = df["Date"].iloc[-1]

        future_dates = pd.bdate_range(
            start=last_date + pd.offsets.BDay(1),
            periods=HORIZON
        )

        forecast_df = pd.DataFrame({
            "Date": future_dates,
            "Cours prédit (USD)": predictions
        })

        st.markdown("#### Résultats des prévisions")

        st.dataframe(
            forecast_df.style.format({
                "Cours prédit (USD)": "{:.2f}"
            }),
            use_container_width=True,
            hide_index=True
        )

        # Graphique des prévisions

        fig, ax = plt.subplots(figsize=(13, 5))

        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")

        historical = df.tail(120)

        ax.plot(
            historical["Date"],
            historical["Close"],
            color="#1769AA",
            linewidth=2,
            label="Cours historique"
        )

        ax.plot(
            future_dates,
            predictions,
            color="#F39C12",
            linewidth=2.5,
            linestyle="--",
            marker="o",
            markersize=4,
            label="Prévisions BiLSTM"
        )

        ax.axvline(
            last_date,
            color="#8492A6",
            linestyle=":",
            label="Début des prévisions"
        )

        ax.set_title(
            "Cours historique et prévisions futures",
            fontsize=14,
            fontweight="bold"
        )

        ax.set_ylabel("Prix (USD)")
        ax.set_xlabel("Date")
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)

        for spine in ax.spines.values():
            spine.set_visible(False)

        plt.tight_layout()

        st.pyplot(fig, use_container_width=True)

        plt.close(fig)

        # Résumé

        final_prediction = predictions[-1]

        forecast_variation = (
            (final_prediction - last_price) / last_price
        ) * 100

        st.markdown("#### Synthèse à 20 séances")

        r1, r2, r3 = st.columns(3)

        r1.metric(
            "Cours actuel",
            f"{last_price:.2f} USD"
        )

        r2.metric(
            "Cours prédit",
            f"{final_prediction:.2f} USD"
        )

        r3.metric(
            "Variation estimée",
            f"{forecast_variation:+.2f} %",
            delta=f"{forecast_variation:+.2f}%"
        )

    except Exception as e:

        st.error(
            f"Une erreur est survenue pendant la prévision : {e}"
        )


# ============================================================
# 14. PIED DE PAGE
# ============================================================

st.markdown("""
<div class="footer">
    Projet académique de Deep Learning | Prévision boursière avec BiLSTM
    <br>
    Les prévisions sont des estimations du modèle et ne garantissent
    pas l'évolution future du marché.
</div>
""", unsafe_allow_html=True)
