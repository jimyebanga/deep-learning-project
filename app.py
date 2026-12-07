
from pathlib import Path
import streamlit as st

ROOT = Path("/mount/src")

st.write("### Vérification des modèles")

for chemin in [
    ROOT / "05_MODELS",
    ROOT / "05_MODELS" / "cnn_initial.pth",
    ROOT / "03_STOCK_PREDICTION",
    ROOT / "03_STOCK_PREDICTION" / "models",
    ROOT / "03_STOCK_PREDICTION" / "models" / "bilstm_ge.pth",
]:
    st.write(
        str(chemin),
        "Existe :", chemin.exists(),
        "Est un fichier :", chemin.is_file()
    )

if (ROOT / "05_MODELS").exists():
    st.write("Contenu de 05_MODELS :",
             [f.name for f in (ROOT / "05_MODELS").iterdir()])

if (ROOT / "03_STOCK_PREDICTION" / "models").exists():
    st.write("Contenu de models :",
             [f.name for f in (ROOT / "03_STOCK_PREDICTION" / "models").iterdir()])

# ============================================================
# APPLICATION PRINCIPALE - PROJET DEEP LEARNING
# Classification d'images et prévisions financières
# ============================================================

import streamlit as st


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Deep Learning | Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. STYLE CSS
# ============================================================

st.html("""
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
    font-size: 38px;
    font-weight: 800;
    color: #10243A;
    margin-bottom: 5px;
}

.subtitle {
    font-size: 16px;
    color: #718096;
    margin-bottom: 30px;
}

.section-title {
    font-size: 22px;
    font-weight: 750;
    color: #10243A;
    margin-top: 30px;
    margin-bottom: 15px;
}

.hero-card {
    background: linear-gradient(120deg, #10243A, #194D75);
    padding: 35px;
    border-radius: 18px;
    color: white;
    margin-bottom: 30px;
}

.hero-title {
    font-size: 28px;
    font-weight: 800;
    color: white;
    margin-bottom: 12px;
}

.hero-description {
    font-size: 15px;
    color: #DCE7F2;
    line-height: 1.8;
}

.module-card {
    background: white;
    border: 1px solid #E6ECF2;
    border-radius: 16px;
    padding: 25px;
    min-height: 235px;
    box-shadow: 0 4px 15px rgba(16,36,58,0.04);
}

.module-icon {
    font-size: 32px;
    margin-bottom: 15px;
}

.module-title {
    color: #10243A;
    font-size: 21px;
    font-weight: 800;
    margin-bottom: 10px;
}

.module-description {
    color: #718096;
    font-size: 14px;
    line-height: 1.7;
}

.module-tag {
    display: inline-block;
    background: #EAF2FA;
    color: #1769AA;
    padding: 6px 12px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 700;
    margin-top: 15px;
}

.info-card {
    background: white;
    border: 1px solid #E6ECF2;
    border-radius: 14px;
    padding: 22px;
    min-height: 140px;
}

.info-title {
    font-size: 16px;
    font-weight: 750;
    color: #10243A;
    margin-bottom: 8px;
}

.info-description {
    font-size: 13px;
    color: #718096;
    line-height: 1.7;
}

div[data-testid="stAlert"] {
    border-radius: 10px;
}

.footer {
    text-align: center;
    color: #8492A6;
    font-size: 12px;
    padding-top: 40px;
    line-height: 1.8;
}

</style>
""")


# ============================================================
# 3. BARRE LATERALE
# ============================================================

with st.sidebar:

    st.markdown("# 🧠 DEEP LEARNING")

    st.caption("PLATEFORME D'ANALYSE INTELLIGENTE")

    st.divider()

    st.markdown("### Accueil")

    st.write(
        "Bienvenue sur la plateforme principale "
        "de notre projet de Deep Learning."
    )

    st.divider()

    st.markdown("### Modules disponibles")

    st.write("🖼️ Classification d'images")

    st.write("📈 Prévisions boursières")

    st.divider()

    st.markdown("### Technologies")

    st.write("• Python")
    st.write("• PyTorch")
    st.write("• Streamlit")
    st.write("• Deep Learning")

    st.divider()

    st.caption("Projet académique - Master Data Science")


# ============================================================
# 4. EN-TETE PRINCIPAL
# ============================================================

st.html("""
<div class="main-title">
    Deep Learning Dashboard
</div>

<div class="subtitle">
    Une plateforme dédiée à l’application des réseaux de neurones
    profonds à différents problèmes de données.
</div>
""")


# ============================================================
# 5. SECTION DE PRESENTATION
# ============================================================

st.html("""
<div class="hero-card">

    <div class="hero-title">
        Bienvenue sur notre plateforme
    </div>

    <div class="hero-description">
        Cette application regroupe deux travaux pratiques de
        Deep Learning : la classification expérimentale d'images
        et la prévision de séries temporelles financières.

        <br><br>

        Explorez les différents modules à partir du menu latéral
        pour importer des images, consulter les résultats de
        classification ou générer des prévisions boursières.
    </div>

</div>
""")


# ============================================================
# 6. PRESENTATION DES MODULES
# ============================================================

st.html("""
<div class="section-title">
    Nos modules
</div>
""")

col1, col2 = st.columns(2, gap="large")


with col1:

    st.html("""
    <div class="module-card">

        <div class="module-icon">🖼️</div>

        <div class="module-title">
            Classification d'images
        </div>

        <div class="module-description">
            Un système basé sur les réseaux de neurones
            convolutifs (CNN), intégrant un filtre préalable
            et un modèle de classification d'images.
            <br><br>
            Importez une image pour effectuer une analyse
            expérimentale à partir des catégories du dataset.
        </div>

        <div class="module-tag">
            CNN · PyTorch · Computer Vision
        </div>

    </div>
    """)

    if st.button(
        "Accéder à la classification →",
        key="classification",
        use_container_width=True
    ):
        st.switch_page("pages/1_Classification_images.py")


with col2:

    st.html("""
    <div class="module-card">

        <div class="module-icon">📈</div>

        <div class="module-title">
            Prévisions financières
        </div>

        <div class="module-description">
            Un modèle Bidirectional Long Short-Term Memory
            (BiLSTM) dédié à l'analyse des séries temporelles
            financières et à la prévision du cours de clôture
            de General Electric.
            <br><br>
            Consultez les données historiques et générez
            des prévisions sur les prochaines séances.
        </div>

        <div class="module-tag">
            BiLSTM · PyTorch · Time Series
        </div>

    </div>
    """)

    if st.button(
        "Accéder aux prévisions →",
        key="previsions",
        use_container_width=True
    ):
        st.switch_page("pages/2_Previsions_boursiere.py")


# ============================================================
# 7. ENVIRONNEMENT TECHNOLOGIQUE
# ============================================================

st.html("""
<div class="section-title">
    Environnement technologique
</div>
""")

t1, t2, t3, t4 = st.columns(4)

with t1:
    st.html("""
    <div class="info-card">
        <div class="info-title">Python</div>
        <div class="info-description">
            Langage de programmation utilisé pour le développement.
        </div>
    </div>
    """)

with t2:
    st.html("""
    <div class="info-card">
        <div class="info-title">PyTorch</div>
        <div class="info-description">
            Entraînement et exploitation des modèles de Deep Learning.
        </div>
    </div>
    """)

with t3:
    st.html("""
    <div class="info-card">
        <div class="info-title">Streamlit</div>
        <div class="info-description">
            Création des interfaces interactives de l'application.
        </div>
    </div>
    """)

with t4:
    st.html("""
    <div class="info-card">
        <div class="info-title">Deep Learning</div>
        <div class="info-description">
            Application des réseaux de neurones aux données.
        </div>
    </div>
    """)


# ============================================================
# 8. PRESENTATION ACADEMIQUE
# ============================================================

st.html("""
<div class="section-title">
    À propos du projet
</div>
""")

st.html("""
<div class="info-card">

    <div class="info-title">
        Projet académique en Data Science
    </div>

    <div class="info-description">
        Cette plateforme a été développée dans le cadre
        d'un projet de Master en Data Science.

        <br><br>

        Elle met en application différentes techniques de
        Deep Learning à travers deux domaines :
        la vision par ordinateur et l'analyse des séries
        temporelles financières.
    </div>

</div>
""")


# ============================================================
# 9. PIED DE PAGE
# ============================================================

st.html("""
<div class="footer">
    DEEP LEARNING PROJECT
    <br>
    Classification d'images et prévision financière
    <br>
    Python · PyTorch · Streamlit
</div>
""")
