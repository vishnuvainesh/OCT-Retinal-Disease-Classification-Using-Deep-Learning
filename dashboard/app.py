import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image, ImageOps
from pathlib import Path
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="OCT Intelligence Dashboard",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
    :root { color-scheme: light; }

    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stMainBlockContainer"] {
        background: #f3f6fb !important;
        color: #172b4d !important;
    }

    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2.5rem;
        max-width: 1500px;
    }

    .main, .main p, .main label, .main li,
    .main [data-testid="stMarkdownContainer"],
    .main [data-testid="stCaptionContainer"],
    .main [data-testid="stText"],
    .main [data-testid="stMetricLabel"],
    .main [data-testid="stMetricValue"],
    .main [data-testid="stMetricDelta"] {
        color: #24364b !important;
        opacity: 1 !important;
    }

    h1, h2, h3, h4, h5, h6,
    .main h1, .main h2, .main h3,
    .main [data-testid="stHeader"] {
        color: #14213d !important;
        opacity: 1 !important;
        font-weight: 750 !important;
    }

    .main-title {
        font-size: 32px;
        line-height: 1.25;
        font-weight: 800;
        color: #14213d !important;
        margin-bottom: 6px;
    }

    .subtitle {
        color: #52647a !important;
        font-size: 15px;
    }

    .main [data-testid="stCaptionContainer"] p,
    .main small {
        color: #64748b !important;
        opacity: 1 !important;
    }

    /* Keep the preprocessing selector readable on the light dashboard. */
    .main [data-testid="stRadio"] label,
    .main [data-testid="stRadio"] label *,
    .main [data-testid="stRadio"] p {
        color: #000000 !important;
        opacity: 1 !important;
    }

    [data-testid="stSidebar"] {
        background: #14213d !important;
        border-right: 1px solid #263a5b;
    }

    [data-testid="stSidebar"] * {
        color: #f8fafc !important;
        opacity: 1 !important;
    }

    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: #cbd5e1 !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        background: transparent;
        border-radius: 8px;
        padding: 5px 8px;
    }

    div[data-testid="stMetric"] {
        background: #ffffff !important;
        border: 1px solid #e2e8f0 !important;
        padding: 18px 20px !important;
        border-radius: 14px !important;
        box-shadow: 0 3px 12px rgba(15, 23, 42, 0.06) !important;
    }

    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] [data-testid="stMetricLabel"] {
        color: #64748b !important;
    }

    div[data-testid="stMetric"] [data-testid="stMetricValue"],
    div[data-testid="stMetric"] [data-testid="stMetricValue"] * {
        color: #14213d !important;
        font-weight: 750 !important;
    }

    .insight {
        background: #e8f0ff !important;
        padding: 16px 18px;
        border-radius: 12px;
        border-left: 5px solid #2563eb;
        color: #1e293b !important;
        line-height: 1.65;
    }

    .insight b, .insight strong {
        color: #14213d !important;
    }

    [data-testid="stDataFrame"],
    [data-testid="stTable"] {
        background: #ffffff !important;
        border-radius: 12px;
    }

    .stButton button, .stDownloadButton button {
        border-radius: 9px;
        font-weight: 600;
    }

    [data-testid="stFileUploader"] {
        background: #ffffff !important;
        border: 1px dashed #94a3b8 !important;
        border-radius: 12px !important;
        padding: 12px !important;
    }

    [data-testid="stFileUploader"] * {
        opacity: 1 !important;
    }

    [data-testid="stAlert"] {
        border-radius: 12px !important;
    }

    hr { border-color: #d8e0eb !important; }

    .js-plotly-plot, .plot-container {
        background: #ffffff !important;
        border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# PROJECT PATHS AND CONSTANTS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "vgg16_best.pth"
OUTPUT_DIR = BASE_DIR / "outputs"

CLASS_NAMES = ["CNV", "DME", "DRUSEN", "NORMAL"]

TRAIN_COUNTS = {
    "CNV": 37205,
    "DME": 11348,
    "DRUSEN": 8616,
    "NORMAL": 51140
}

TEST_COUNTS = {
    "CNV": 250,
    "DME": 250,
    "DRUSEN": 250,
    "NORMAL": 250
}

MODEL_ACCURACY = {
    "Custom CNN": 37.2,
    "ResNet18": 77.1,
    "VGG16": 92.6,
    "MobileNetV2": 85.3,
    "DenseNet121": 86.0
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

# Original preprocessing used during VGG16 training.
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def preserve_aspect_ratio(image):
    """
    Resize an image to fit inside 224x224 while preserving
    its aspect ratio. Empty areas are filled with black.
    """
    image = ImageOps.contain(image, (224, 224))

    canvas = Image.new("RGB", (224, 224), (0, 0, 0))

    x = (224 - image.width) // 2
    y = (224 - image.height) // 2

    canvas.paste(image, (x, y))

    return canvas


def preprocess_uploaded_image(image, preprocessing_method):
    """
    Apply the selected preprocessing method and return both
    the model input tensor and the image used for visualization.
    """
    image = image.convert("RGB")

    if preprocessing_method.startswith("Preserve aspect ratio"):
        processed_image = preserve_aspect_ratio(image)
    else:
        processed_image = image.resize((224, 224))

    # Convert once to grayscale. This same 224x224 image is used for the
    # model tensor, the preview, and the Grad-CAM overlay.
    processed_image = processed_image.convert("L")

    input_tensor = IMAGE_TRANSFORM(processed_image).unsqueeze(0)

    return input_tensor, processed_image


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource(show_spinner="Loading trained VGG16 model...")
def load_vgg16():

    model = models.vgg16(weights=None)

    model.classifier = nn.Sequential(
        nn.Linear(512 * 7 * 7, 256),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(256, 4)
    )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"VGG16 checkpoint was not found at: {MODEL_PATH}"
        )

    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    return model


# --------------------------------------------------
# IMAGE PREDICTION
# --------------------------------------------------

def predict_oct_image(model, image, preprocessing_method):

    input_tensor, processed_image = preprocess_uploaded_image(
        image,
        preprocessing_method
    )

    input_tensor = input_tensor.to(DEVICE)

    with torch.inference_mode():
        logits = model(input_tensor)
        probabilities = torch.softmax(logits, dim=1)[0]

    predicted_index = int(torch.argmax(probabilities).item())

    confidence = float(
        probabilities[predicted_index].item() * 100
    )

    return (
        input_tensor,
        processed_image,
        predicted_index,
        confidence,
        probabilities.detach().cpu().numpy()
    )


# --------------------------------------------------
# GRAD-CAM FUNCTION
# --------------------------------------------------

def create_gradcam(model, input_tensor, processed_image, predicted_index):

    target_layers = [model.features[28]]

    cam = GradCAM(
        model=model,
        target_layers=target_layers
    )

    targets = [ClassifierOutputTarget(predicted_index)]

    grayscale_cam = cam(
        input_tensor=input_tensor,
        targets=targets
    )[0]

    # Use the exact grayscale preprocessing output used for prediction.
    # Convert only the display representation to RGB for show_cam_on_image.
    display_image = processed_image.convert("RGB")

    rgb_image = (
        np.asarray(display_image).astype(np.float32) / 255.0
    )

    return show_cam_on_image(
        rgb_image,
        grayscale_cam,
        use_rgb=True
    )


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("🔬 OCT Intelligence")
st.sidebar.caption("Retinal Image Classification & Analysis")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Project Overview",
        "Dataset Analysis",
        "Model Comparison",
        "Grad-CAM Explainability",
        "Real-Time Prediction",
        "About Project"
    ]
)

st.sidebar.markdown("---")
st.sidebar.subheader("Project Information")
st.sidebar.write("**Dataset:** Kermany2017-OCT")
st.sidebar.write("**Classes:** 4")
st.sidebar.write("**Best Model:** VGG16")
st.sidebar.write("**Best Test Accuracy:** 92.6%")
st.sidebar.markdown("---")
st.sidebar.caption(f"Running on: {DEVICE}")


# --------------------------------------------------
# COMMON HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">OCT Intelligence Dashboard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Deep Learning-Based Retinal OCT '
    'Classification and Explainability</div>',
    unsafe_allow_html=True
)

st.markdown("---")


# ==================================================
# PAGE 1: PROJECT OVERVIEW
# ==================================================

if page == "Project Overview":

    st.header("Project Overview")
    st.caption(
        "Summary of the OCT dataset, model experiments and project outcomes."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Training Images", "108,309")
    c2.metric("Testing Images", "1,000")
    c3.metric("Disease Classes", "4")
    c4.metric("Best Test Accuracy", "92.6%")

    st.markdown("---")

    left, right = st.columns(2)

    with left:
        st.subheader("OCT Classification Categories")

        class_df = pd.DataFrame({
            "Class": list(TRAIN_COUNTS.keys()),
            "Training Images": list(TRAIN_COUNTS.values())
        })

        fig = px.pie(
            class_df,
            names="Class",
            values="Training Images",
            hole=0.55,
            title="Training Dataset Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Model Accuracy Overview")

        accuracy_df = pd.DataFrame({
            "Model": list(MODEL_ACCURACY.keys()),
            "Test Accuracy (%)": list(MODEL_ACCURACY.values())
        }).sort_values("Test Accuracy (%)", ascending=False)

        fig = px.bar(
            accuracy_df,
            x="Model",
            y="Test Accuracy (%)",
            text="Test Accuracy (%)",
            title="Five-Model Test Accuracy Comparison"
        )

        fig.update_traces(
            texttemplate="%{text:.1f}%",
            textposition="outside"
        )
        fig.update_layout(yaxis_range=[0, 105])

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Project Summary")

    st.markdown("""
    <div class="insight">
    <b>Project Objective</b><br>
    Classify retinal Optical Coherence Tomography (OCT) images into
    CNV, DME, DRUSEN and NORMAL categories using deep learning.
    The project compares five architectures and uses Grad-CAM
    to visualize image regions influencing model predictions.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("Implemented Models")

    model_cols = st.columns(5)

    for column, model_name in zip(model_cols, MODEL_ACCURACY.keys()):
        column.metric(model_name, f"{MODEL_ACCURACY[model_name]:.1f}%")


# ==================================================
# PAGE 2: DATASET ANALYSIS
# ==================================================

elif page == "Dataset Analysis":

    st.header("Dataset Analysis")
    st.caption("Class distribution of the Kermany2017-OCT dataset.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Original Training Split", "108,309")
    c2.metric("Original Testing Split", "1,000")
    c3.metric("Total Images", "109,309")

    st.markdown("---")
    st.subheader("Training Class Distribution")

    train_df = pd.DataFrame({
        "Class": list(TRAIN_COUNTS.keys()),
        "Images": list(TRAIN_COUNTS.values())
    })

    train_df["Percentage"] = (
        train_df["Images"] / train_df["Images"].sum() * 100
    )

    left, right = st.columns(2)

    with left:
        fig = px.bar(
            train_df,
            x="Class",
            y="Images",
            text="Images",
            title="Training Images by Class"
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        fig = px.pie(
            train_df,
            names="Class",
            values="Images",
            hole=0.5,
            title="Training Class Proportions"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        train_df.round(2),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")
    st.subheader("Testing Dataset Distribution")

    test_df = pd.DataFrame({
        "Class": list(TEST_COUNTS.keys()),
        "Testing Images": list(TEST_COUNTS.values())
    })

    fig = px.bar(
        test_df,
        x="Class",
        y="Testing Images",
        text="Testing Images",
        title="Balanced Test Set"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "The original test split contains 250 images per class. "
        "Transfer-learning experiments used a stratified subset of "
        "21,661 training images; the Custom CNN used 5,415 images."
    )


# ==================================================
# PAGE 3: MODEL COMPARISON
# ==================================================

elif page == "Model Comparison":

    st.header("Model Performance Comparison")
    st.caption(
        "Test-set accuracy of the five implemented architectures."
    )

    results_df = pd.DataFrame({
        "Model": list(MODEL_ACCURACY.keys()),
        "Test Accuracy (%)": list(MODEL_ACCURACY.values())
    }).sort_values("Test Accuracy (%)", ascending=False)

    best_name = results_df.iloc[0]["Model"]
    best_score = results_df.iloc[0]["Test Accuracy (%)"]

    c1, c2, c3 = st.columns(3)
    c1.metric("Best Model", best_name)
    c2.metric("Best Test Accuracy", f"{best_score:.1f}%")
    c3.metric("Models Compared", "5")

    st.markdown("---")
    st.subheader("Test Accuracy Comparison")

    fig = px.bar(
        results_df,
        x="Model",
        y="Test Accuracy (%)",
        color="Model",
        text="Test Accuracy (%)",
        title="Model Accuracy on the 1,000-Image Test Set"
    )

    fig.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="outside"
    )
    fig.update_layout(yaxis_range=[0, 105], showlegend=False)

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Accuracy Results")
    st.dataframe(results_df, use_container_width=True, hide_index=True)

    st.markdown("""
    <div class="insight">
    <b>Best Model Selection</b><br>
    VGG16 achieved the highest recorded test accuracy of 92.6%
    and is selected for the dashboard's image-upload prediction page.
    </div>
    """, unsafe_allow_html=True)

    st.warning(
        "The training sample sizes were not identical. Custom CNN used "
        "5,415 training images, while the transfer-learning models used "
        "21,661. Interpret this comparison with that limitation in mind."
    )

    st.markdown("---")
    st.subheader("VGG16 Classification Report")

    vgg_report = pd.DataFrame({
        "Class": CLASS_NAMES,
        "Precision": [0.90, 0.96, 0.95, 0.91],
        "Recall": [0.97, 0.94, 0.82, 0.97],
        "F1-Score": [0.93, 0.95, 0.88, 0.94],
        "Support": [250, 250, 250, 250]
    })

    st.dataframe(vgg_report, use_container_width=True, hide_index=True)

    st.caption(
        "Precision, recall and F1-score are rounded from the recorded "
        "VGG16 classification report."
    )


# ==================================================
# PAGE 4: GRAD-CAM EXPLAINABILITY
# ==================================================

elif page == "Grad-CAM Explainability":

    st.header("Grad-CAM Explainability")
    st.caption(
        "Compare five deep learning models using the same four OCT "
        "test images: CNV, DME, DRUSEN and NORMAL."
    )

    st.markdown("---")

    GRADCAM_COMPARISON_FILES = {
        "ResNet18": "resnet18_gradcam_all_classes.png",
        "VGG16": "vgg16_gradcam_all_classes.png",
        "MobileNetV2": "mobilenetv2_gradcam_all_classes.png",
        "DenseNet121": "densenet121_gradcam_all_classes.png",
        "Custom CNN": "customcnn_gradcam_all_classes.png"
    }

    GRADCAM_INDIVIDUAL_FOLDERS = {
        "ResNet18": "resnet18_gradcam",
        "VGG16": "vgg16_gradcam",
        "MobileNetV2": "mobilenetv2_gradcam",
        "DenseNet121": "densenet121_gradcam",
        "Custom CNN": "customcnn_gradcam"
    }

    disease_classes = ["CNV", "DME", "DRUSEN", "NORMAL"]

    st.subheader("Five-Model Grad-CAM Comparison")
    st.write(
        "Each model is evaluated using the same four selected OCT test "
        "images. Each comparison contains the original OCT scan and its "
        "corresponding Grad-CAM heatmap."
    )

    selected_model = st.selectbox(
        "Select model to view",
        list(GRADCAM_COMPARISON_FILES.keys()),
        key="gradcam_comparison_model"
    )

    comparison_path = OUTPUT_DIR / GRADCAM_COMPARISON_FILES[selected_model]

    if comparison_path.is_file():
        st.subheader(f"{selected_model} - Four-Class Comparison")
        st.image(
            str(comparison_path),
            caption=(
                f"{selected_model}: CNV, DME, DRUSEN and NORMAL "
                "OCT Grad-CAM comparison"
            ),
            width=650
        )
    else:
        st.warning(
            f"Combined image not found: {comparison_path}. "
            "Run the corresponding model comparison cell in "
            "09_GradCAM_Explainability.ipynb and save the image "
            "inside the project's outputs folder."
        )

    st.markdown("---")
    st.subheader("Individual Disease Grad-CAM Results")

    individual_model = st.selectbox(
        "Select model for individual disease images",
        list(GRADCAM_INDIVIDUAL_FOLDERS.keys()),
        key="gradcam_individual_model"
    )

    individual_folder = OUTPUT_DIR / GRADCAM_INDIVIDUAL_FOLDERS[individual_model]

    for row_start in range(0, len(disease_classes), 2):
        columns = st.columns(2)

        for column_index in range(2):
            disease_index = row_start + column_index

            if disease_index >= len(disease_classes):
                continue

            disease = disease_classes[disease_index]
            image_path = individual_folder / f"{disease.lower()}_gradcam.png"

            with columns[column_index]:
                st.markdown(f"**{disease}**")

                if image_path.is_file():
                    st.image(
                        str(image_path),
                        caption=f"{individual_model} - {disease} Grad-CAM",
                        width=400
                    )
                else:
                    st.warning(
                        f"Image not found: {image_path}. "
                        "Run the individual Grad-CAM saving cell "
                        "for this model."
                    )

    st.markdown("---")
    st.info(
        "Grad-CAM highlights image regions that influence model "
        "predictions. These visualizations provide qualitative "
        "explanations and do not establish clinical validity."
    )


# ==================================================
# PAGE 5: REAL-TIME PREDICTION
# ==================================================

elif page == "Real-Time Prediction":

    st.header("Real-Time OCT Image Prediction")
    st.caption(
        "Upload an OCT image for inference using the trained VGG16 model."
    )

    st.markdown("---")

    try:
        model = load_vgg16()
        st.success(f"VGG16 model loaded successfully on {DEVICE}.")
    except Exception as error:
        st.error(f"Unable to load VGG16: {error}")
        st.stop()

    st.markdown(
        "<p style='color: black;'>Upload an OCT retinal scan</p>",
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Upload OCT image",
        type=["jpg", "jpeg", "png"],
        key="oct_realtime_upload",
        label_visibility="collapsed"
    )

    # Keep the original training preprocessing as the default.
    preprocessing_method = st.radio(
        "Image preprocessing",
        [
            "Original resize (training method)",
            "Preserve aspect ratio (experimental)"
        ],
        index=0,
        help=(
            "Default: original direct 224x224 resize, matching the "
            "VGG16 training method. Preserve aspect ratio is experimental "
            "and may change model performance."
        )
    )

    if uploaded_file is not None:

        try:
            image = Image.open(uploaded_file).convert("RGB")

            st.markdown("---")

            image_col, result_col = st.columns([1.1, 1])

            with image_col:
                st.subheader("Uploaded OCT Image")
                st.image(
                    image,
                    caption="Input retinal OCT scan",
                    use_container_width=True
                )

            with st.spinner("VGG16 is analyzing the OCT image..."):

                (
                    input_tensor,
                    processed_image,
                    predicted_index,
                    confidence,
                    probabilities
                ) = predict_oct_image(
                    model,
                    image,
                    preprocessing_method
                )

            predicted_class = CLASS_NAMES[predicted_index]

            with result_col:
                st.subheader("Prediction Result")

                st.metric("Predicted Class", predicted_class)
                st.metric("Prediction Confidence", f"{confidence:.2f}%")

                st.progress(min(max(confidence / 100, 0.0), 1.0))

                st.markdown(
                    f"""
                    <div class="insight">
                    <b>Model Result</b><br>
                    VGG16 predicted <b>{predicted_class}</b>
                    with a confidence score of <b>{confidence:.2f}%</b>.
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            st.markdown("---")
            st.subheader("Preprocessed Image Used by VGG16")

            st.image(
                processed_image,
                caption=f"Grayscale model input: {preprocessing_method}",
                width=300
            )

            st.markdown("---")
            st.subheader("Class Probability Distribution")

            probability_df = pd.DataFrame({
                "Class": CLASS_NAMES,
                "Probability (%)": [
                    float(value) * 100 for value in probabilities
                ]
            }).sort_values("Probability (%)", ascending=False)

            fig = px.bar(
                probability_df,
                x="Class",
                y="Probability (%)",
                color="Class",
                text="Probability (%)",
                title="VGG16 Probability for Each Class"
            )

            fig.update_traces(
                texttemplate="%{text:.2f}%",
                textposition="outside"
            )
            fig.update_layout(yaxis_range=[0, 110], showlegend=False)

            st.plotly_chart(fig, use_container_width=True)

            st.dataframe(
                probability_df.round(2),
                use_container_width=True,
                hide_index=True
            )

            st.markdown("---")
            st.subheader("Grad-CAM Explainability")

            with st.spinner("Generating Grad-CAM heatmap..."):
                visualization = create_gradcam(
                    model,
                    input_tensor,
                    processed_image,
                    predicted_index
                )

            st.image(
                visualization,
                caption=f"VGG16 Grad-CAM - Predicted {predicted_class}",
                width=550
            )

            st.markdown("---")
            st.subheader("Prediction Details")

            detail_col1, detail_col2, detail_col3 = st.columns(3)

            detail_col1.metric("Architecture", "VGG16")
            detail_col2.metric("Input Size", "224 × 224")
            detail_col3.metric("Device", str(DEVICE).upper())

            if preprocessing_method.startswith("Preserve aspect ratio"):
                st.warning(
                    "This is an experimental preprocessing option. "
                    "The existing VGG16 checkpoint was trained using "
                    "direct resizing, and aspect-ratio preservation "
                    "reduced its accuracy on the original test set "
                    "in our initial experiment. Validate this method "
                    "on a larger external dataset before adopting it."
                )

        except Exception as error:
            st.error(f"Unable to process this image: {error}")

    else:
        st.markdown("""
        <div class="insight">
        <b>How to use this page</b><br>
        1. Select an OCT image in JPG, JPEG or PNG format.<br>
        2. Choose the image preprocessing method.<br>
        3. View the predicted class and class probabilities.<br>
        4. Inspect the Grad-CAM visualization.
        </div>
        """, unsafe_allow_html=True)


# ==================================================
# PAGE 6: ABOUT PROJECT
# ==================================================

elif page == "About Project":

    st.header("About the Project")
    st.caption(
        "Project background, classes, architectures and technologies."
    )

    st.subheader("OCT Image Classification Using Deep Learning")

    st.write(
        "This project investigates deep learning methods for classifying "
        "retinal Optical Coherence Tomography images into four categories."
    )

    left, right = st.columns(2)

    with left:
        st.subheader("Classification Categories")
        st.write("""
        - **CNV:** Choroidal Neovascularization
        - **DME:** Diabetic Macular Edema
        - **DRUSEN:** Drusen
        - **NORMAL:** Normal retinal OCT scan
        """)

    with right:
        st.subheader("Deep Learning Models")
        for model_name in MODEL_ACCURACY:
            st.write(f"- {model_name}")

    st.markdown("---")
    st.subheader("Technologies Used")

    technologies = [
        "Python",
        "PyTorch",
        "Torchvision",
        "Hugging Face Datasets",
        "Streamlit",
        "Plotly",
        "Grad-CAM"
    ]

    tech_cols = st.columns(4)

    for index, technology in enumerate(technologies):
        tech_cols[index % 4].info(technology)

    st.markdown("---")
    st.subheader("Project Limitations")

    st.write("""
    - Training sample sizes differed between the Custom CNN and
      transfer-learning experiments.
    - Grad-CAM provides qualitative model explanations and is not a
      clinical validation method.
    """)

    st.info(
        "The dashboard is intended for academic research and demonstration."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")
st.caption("OCT Disease Classification")
