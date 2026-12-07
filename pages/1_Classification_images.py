
# ============================================================
# CLASSIFICATION D'IMAGES - DEEP LEARNING
# FaceFilterCNN + CNNInitial - PyTorch
# ============================================================

import streamlit as st
import torch
import torch.nn as nn
import pandas as pd

from torchvision import transforms
from PIL import Image
from pathlib import Path


# ============================================================
# 1. CONFIGURATION ET CHEMINS
# ============================================================

st.set_page_config(
    page_title="Classification d'images | Deep Learning",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Racine réelle du projet :
# /mount/src/deep-learning-project

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "05_MODELS" / "cnn_initial.pth"
FILTER_PATH = BASE_DIR / "05_MODELS" / "face_filter.pth"


# ============================================================
# 2. STYLE PROFESSIONNEL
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
    min-height: 120px;
}

.metric-label {
    color: #718096;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #10243A;
    font-size: 23px;
    font-weight: 800;
    margin-top: 10px;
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

div[data-testid="stFileUploader"] {
    background: white;
    border: 1px dashed #AAB9CA;
    border-radius: 12px;
    padding: 15px;
}

.result-card {
    background: white;
    padding: 25px;
    border-radius: 14px;
    border: 1px solid #E6ECF2;
    box-shadow: 0 3px 12px rgba(16,36,58,0.04);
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

    st.markdown("# 🧠 IMAGE AI")

    st.caption("PLATEFORME DE CLASSIFICATION")

    st.divider()

    st.markdown("### Présentation")

    st.write(
        "Application de classification expérimentale "
        "d'images utilisant des réseaux de neurones convolutifs."
    )

    st.markdown("### Architecture")

    st.write("• FaceFilterCNN")
    st.write("• CNNInitial")
    st.write("• PyTorch")
    st.write("• Traitement d'images")

    st.divider()

    st.markdown("### Prétraitement")

    st.write("Format : 48 × 48 pixels")
    st.write("Canaux : niveaux de gris")
    st.write("Normalisation : 0.5")

    st.divider()

    st.caption("Projet académique de Deep Learning")


# ============================================================
# 4. ARCHITECTURE DU CNN INITIAL
# ============================================================

class CNNInitial(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ============================================================
# 5. ARCHITECTURE DU FILTRE BINAIRE
# ============================================================

class FaceFilterCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ============================================================
# 6. PRETRAITEMENT
# ============================================================

filter_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

cnn_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])


# ============================================================
# 7. CHARGEMENT DES MODELES
# ============================================================

@st.cache_resource
def load_models():

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Modèle CNN introuvable : {MODEL_PATH}"
        )

    if not FILTER_PATH.is_file():
        raise FileNotFoundError(
            f"Filtre introuvable : {FILTER_PATH}"
        )

    # Chargement du filtre
    filter_checkpoint = torch.load(
        FILTER_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    filter_model = FaceFilterCNN().to(DEVICE)

    filter_model.load_state_dict(
        filter_checkpoint["model_state_dict"]
    )

    filter_classes = filter_checkpoint["class_names"]

    filter_model.eval()

    # Chargement du CNN initial
    cnn_checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    cnn_model = CNNInitial().to(DEVICE)

    cnn_model.load_state_dict(
        cnn_checkpoint["model_state_dict"]
    )

    cnn_classes = cnn_checkpoint["class_names"]

    cnn_model.eval()

    return (
        filter_model,
        filter_classes,
        cnn_model,
        cnn_classes
    )


# ============================================================
# 8. VERIFICATION DU DOMAINE
# ============================================================

def verify_image(image, model, class_names):

    tensor = filter_transform(image)
    tensor = tensor.unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        outputs = model(tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        predicted_index = probabilities.argmax(dim=1).item()

    predicted_class = class_names[predicted_index]

    confidence = probabilities[0][predicted_index].item()

    return predicted_class, confidence


# ============================================================
# 9. CLASSIFICATION
# ============================================================

def classify_image(image, model, class_names):

    tensor = cnn_transform(image)
    tensor = tensor.unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        outputs = model(tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        predicted_index = probabilities.argmax(dim=1).item()

    predicted_class = class_names[predicted_index]

    confidence = probabilities[0][predicted_index].item()

    return (
        predicted_class,
        confidence,
        probabilities[0].cpu().numpy()
    )


# ============================================================
# 10. CHARGEMENT DES MODELES
# ============================================================

try:

    (
        filter_model,
        filter_classes,
        cnn_model,
        cnn_classes
    ) = load_models()

except Exception as e:

    st.error(f"Impossible de charger les modèles : {e}")
    st.stop()


# ============================================================
# 11. EN-TETE
# ============================================================

st.markdown(
    '<div class="main-title">Classification intelligente d’images</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Vérification du domaine et classification '
    'expérimentale par réseaux de neurones convolutifs</div>',
    unsafe_allow_html=True
)


# ============================================================
# 12. PRESENTATION DU PROCESSUS
# ============================================================

st.markdown(
    '<div class="section-title">Pipeline de classification</div>',
    unsafe_allow_html=True
)

p1, p2 = st.columns(2)

with p1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">ÉTAPE 01</div>
        <div class="metric-value">Filtrage du domaine</div>
        <div class="metric-caption">
            FaceFilterCNN vérifie si l'image appartient
            au domaine attendu.
        </div>
    </div>
    """, unsafe_allow_html=True)

with p2:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">ÉTAPE 02</div>
        <div class="metric-value">Classification CNN</div>
        <div class="metric-caption">
            CNNInitial prédit la classe de l'image
            si elle est acceptée par le filtre.
        </div>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# 13. IMPORTATION DE L'IMAGE
# ============================================================

st.markdown(
    '<div class="section-title">Analyser une image</div>',
    unsafe_allow_html=True
)

left, right = st.columns([1, 1.2], gap="large")

with left:

    uploaded_file = st.file_uploader(
        "Importer une image",
        type=["jpg", "jpeg", "png"],
        help="Formats acceptés : JPG, JPEG et PNG."
    )

    if uploaded_file is not None:

        try:
            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                image,
                caption="Image sélectionnée",
                use_container_width=True
            )

        except Exception:
            st.error("Impossible de lire cette image.")
            image = None

    else:
        image = None

        st.markdown("""
        <div class="result-card">
            <h4>Zone d'importation</h4>
            <p>
                Sélectionnez une image pour lancer
                le processus de classification.
            </p>
            <p style="color:#8492A6;font-size:13px;">
                Formats pris en charge : JPG, JPEG, PNG
            </p>
        </div>
        """, unsafe_allow_html=True)


# ============================================================
# 14. ANALYSE DE L'IMAGE
# ============================================================

with right:

    st.markdown("#### Résultats de l'analyse")

    if image is None:

        st.markdown("""
        <div class="result-card">
            <h4>En attente d'une image</h4>
            <p>
                Les résultats de la vérification et de la
                classification apparaîtront ici.
            </p>
        </div>
        """, unsafe_allow_html=True)

    else:

        if st.button(
            "Lancer l'analyse",
            use_container_width=True
        ):

            try:

                with st.spinner("Analyse de l'image..."):

                    filter_result, filter_confidence = verify_image(
                        image,
                        filter_model,
                        filter_classes
                    )

                    st.markdown("##### 1. Vérification du domaine")

                    f1, f2 = st.columns(2)

                    f1.metric(
                        "Classe détectée",
                        str(filter_result)
                    )

                    f2.metric(
                        "Confiance du filtre",
                        f"{filter_confidence:.2%}"
                    )

                    if str(filter_result).strip().lower() != "visage":

                        st.warning(
                            "Image rejetée : le filtre n'a pas "
                            "reconnu une image appartenant au "
                            "domaine attendu."
                        )

                        st.info(
                            "La classification finale n'a pas été effectuée."
                        )

                    else:

                        st.success(
                            "Image acceptée par le filtre."
                        )

                        predicted_class, confidence, probabilities = classify_image(
                            image,
                            cnn_model,
                            cnn_classes
                        )

                        st.markdown("---")

                        st.markdown(
                            "##### 2. Résultat de la classification"
                        )

                        st.markdown(f"""
                        <div class="result-card">
                            <div class="metric-label">CLASSE PRÉDITE</div>
                            <div class="metric-value">
                                {predicted_class}
                            </div>
                            <div class="metric-caption">
                                Probabilité associée à la classe prédite
                            </div>
                            <div style="font-size:30px;font-weight:800;
                                        color:#1769AA;margin-top:8px;">
                                {confidence:.2%}
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                        st.markdown("##### Probabilités par classe")

                        probability_data = pd.DataFrame({
                            "Classe": cnn_classes,
                            "Probabilité": probabilities
                        })

                        st.bar_chart(
                            probability_data.set_index("Classe"),
                            y="Probabilité",
                            color="#1769AA"
                        )

                        st.caption(
                            "Résultat expérimental basé sur les catégories "
                            "du jeu de données. Il ne constitue pas un "
                            "diagnostic médical."
                        )

            except Exception as e:

                st.error(
                    f"Une erreur est survenue pendant l'analyse : {e}"
                )


# ============================================================
# 15. PIED DE PAGE
# ============================================================

st.markdown("""
<div class="footer">
    Projet académique de Deep Learning
    <br>
    Classification d'images par CNN avec PyTorch
    <br>
    Résultats expérimentaux - Ne constitue pas un diagnostic médical
</div>
""", unsafe_allow_html=True)
