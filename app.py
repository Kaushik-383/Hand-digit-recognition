
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from PIL import Image, ImageOps
from streamlit_drawable_canvas import st_canvas
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)
from pathlib import Path

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Handwritten Digit Recognition | CNN",
    page_icon="🔢",
    layout="wide"
)

DATA_DIR = Path("data")
MODEL_PATH = Path("handwritten_digit_cnn.keras")
TRAIN_CSV = DATA_DIR / "train.csv"
HISTORY_CSV = DATA_DIR / "training_history.csv"

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>
.main {
    background-color: #0e1117;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}
.metric-card {
    background: #1c2333;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #30394d;
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# LOAD MODEL
# =========================================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

try:
    model = load_model()
except Exception as e:
    st.error(f"Could not load model: {e}")
    st.stop()

# =========================================================
# IMAGE PREPROCESSING
# =========================================================

def preprocess_image(image):

    image = image.convert("L")
    image_array = np.array(image)

    if image_array.mean() > 127:
        image = ImageOps.invert(image)

    image_array = np.array(image)
    coords = np.argwhere(image_array > 30)

    if len(coords) == 0:
        return None

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)

    image = image.crop(
        (x_min, y_min, x_max + 1, y_max + 1)
    )

    image.thumbnail((20, 20), Image.Resampling.LANCZOS)

    canvas = Image.new("L", (28, 28), 0)

    x_offset = (28 - image.width) // 2
    y_offset = (28 - image.height) // 2

    canvas.paste(image, (x_offset, y_offset))

    array = np.array(canvas).astype("float32") / 255.0

    return array.reshape(1, 28, 28, 1)

# =========================================================
# PREDICTION FUNCTION
# =========================================================

def predict_digit(image):

    processed = preprocess_image(image)

    if processed is None:
        return None, None

    probabilities = model.predict(
        processed,
        verbose=0
    )[0]

    digit = int(np.argmax(probabilities))

    return digit, probabilities

# =========================================================
# LOAD ANALYTICS DATA
# =========================================================

@st.cache_data
def load_history():
    return pd.read_csv(HISTORY_CSV)

@st.cache_data
def load_training_data():
    df = pd.read_csv(TRAIN_CSV)

    X = df.drop("label", axis=1).values.astype("float32")
    y = df["label"].values.astype("int64")

    X = X.reshape(-1, 28, 28, 1) / 255.0

    return X, y, df

@st.cache_data
def calculate_validation_metrics():

    X, y, _ = load_training_data()

    _, X_val, _, y_val = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    predictions = model.predict(
        X_val,
        batch_size=128,
        verbose=0
    )

    y_pred = np.argmax(predictions, axis=1)

    cm = confusion_matrix(
        y_val,
        y_pred,
        labels=list(range(10))
    )

    report = classification_report(
        y_val,
        y_pred,
        labels=list(range(10)),
        output_dict=True,
        zero_division=0
    )

    return y_val, y_pred, cm, report

# =========================================================
# HEADER
# =========================================================

st.title("Handwritten Digit Recognition")
st.caption("Convolutional Neural Network | MNIST Digit Classification")

# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

page = st.sidebar.radio(
    "Navigation",
    [
        "Digit Recognition",
        "Model Analytics",
        "About Model"
    ]
)

st.sidebar.divider()
st.sidebar.success("CNN Model Loaded")
st.sidebar.write("Model: Custom CNN")
st.sidebar.write("Input: 28 × 28 Grayscale")
st.sidebar.write("Classes: 0–9")

# =========================================================
# PAGE 1: DIGIT RECOGNITION
# =========================================================

if page == "Digit Recognition":

    st.header("Digit Prediction")
    st.write("Draw a digit or upload an image to recognize it.")

    tab1, tab2 = st.tabs([
        "Draw Digit",
        "Upload Image"
    ])

    with tab1:

        st.subheader("Draw your handwritten digit")

        canvas_result = st_canvas(
            fill_color="rgba(255,255,255,0)",
            stroke_width=18,
            stroke_color="#FFFFFF",
            background_color="#000000",
            height=280,
            width=280,
            drawing_mode="freedraw",
            key="digit_canvas",
            return_image_data=True
        )

        if st.button("Predict Drawn Digit", key="draw_predict"):

            if canvas_result.image_data is not None:

                image = Image.fromarray(
                    canvas_result.image_data.astype("uint8")
                )

                digit, probabilities = predict_digit(image)

                if digit is not None:

                    st.success(f"Predicted Digit: {digit}")

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Predicted Digit",
                        digit
                    )

                    col2.metric(
                        "Confidence",
                        f"{probabilities[digit] * 100:.2f}%"
                    )

                    st.subheader("Class Probabilities")

                    probability_df = pd.DataFrame({
                        "Digit": list(range(10)),
                        "Probability": probabilities * 100
                    }).set_index("Digit")

                    st.bar_chart(probability_df)

                else:
                    st.warning("Please draw a digit first.")

    with tab2:

        st.subheader("Upload handwritten digit")

        uploaded_file = st.file_uploader(
            "Upload PNG, JPG or JPEG",
            type=["png", "jpg", "jpeg"]
        )

        if uploaded_file:

            image = Image.open(uploaded_file)

            st.image(
                image,
                caption="Uploaded Image",
                width=250
            )

            if st.button("Predict Uploaded Image"):

                digit, probabilities = predict_digit(image)

                if digit is not None:

                    st.success(f"Predicted Digit: {digit}")

                    st.metric(
                        "Confidence",
                        f"{probabilities[digit] * 100:.2f}%"
                    )

                    probability_df = pd.DataFrame({
                        "Digit": list(range(10)),
                        "Probability": probabilities * 100
                    }).set_index("Digit")

                    st.bar_chart(probability_df)

                else:
                    st.warning("No digit detected.")

# =========================================================
# PAGE 2: MODEL ANALYTICS
# =========================================================

elif page == "Model Analytics":

    st.header("Model Performance Dashboard")

    if not TRAIN_CSV.exists() or not HISTORY_CSV.exists():

        st.error(
            "Required files missing. Check data/train.csv "
            "and data/training_history.csv."
        )
        st.stop()

    try:
        history_df = load_history()

        y_val, y_pred, cm, report = calculate_validation_metrics()

    except Exception as e:
        st.error(f"Analytics calculation failed: {e}")
        st.stop()

    accuracy = accuracy_score(y_val, y_pred)

    # -----------------------------------------------------
    # KPI CARDS
    # -----------------------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Validation Accuracy",
        f"{accuracy * 100:.2f}%"
    )

    col2.metric(
        "Correct Predictions",
        f"{int(np.trace(cm)):,}"
    )

    col3.metric(
        "Incorrect Predictions",
        f"{int(len(y_val) - np.trace(cm)):,}"
    )

    col4.metric(
        "Validation Samples",
        f"{len(y_val):,}"
    )

    st.divider()

    # -----------------------------------------------------
    # CONFUSION MATRIX
    # -----------------------------------------------------

    st.subheader("Confusion Matrix")

    fig, ax = plt.subplots(figsize=(10, 7))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=range(10),
        yticklabels=range(10),
        ax=ax
    )

    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    ax.set_title("CNN Confusion Matrix")

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # -----------------------------------------------------
    # ACCURACY GRAPH
    # -----------------------------------------------------

    st.subheader("Training vs Validation Accuracy")

    fig, ax = plt.subplots(figsize=(10, 5))

    epochs = range(1, len(history_df) + 1)

    ax.plot(
        epochs,
        history_df["accuracy"] * 100,
        marker="o",
        label="Training Accuracy"
    )

    ax.plot(
        epochs,
        history_df["val_accuracy"] * 100,
        marker="o",
        label="Validation Accuracy"
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy over Training Epochs")
    ax.legend()
    ax.grid(True, alpha=0.3)

    st.pyplot(fig)
    plt.close(fig)

    # -----------------------------------------------------
    # LOSS GRAPH
    # -----------------------------------------------------

    st.subheader("Training vs Validation Loss")

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        epochs,
        history_df["loss"],
        marker="o",
        label="Training Loss"
    )

    ax.plot(
        epochs,
        history_df["val_loss"],
        marker="o",
        label="Validation Loss"
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Loss over Training Epochs")
    ax.legend()
    ax.grid(True, alpha=0.3)

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # -----------------------------------------------------
    # PRECISION RECALL F1
    # -----------------------------------------------------

    st.subheader("Classification Metrics by Digit")

    metrics_df = pd.DataFrame({
        "Precision": [
            report[str(i)]["precision"] * 100
            for i in range(10)
        ],
        "Recall": [
            report[str(i)]["recall"] * 100
            for i in range(10)
        ],
        "F1-Score": [
            report[str(i)]["f1-score"] * 100
            for i in range(10)
        ]
    }, index=[str(i) for i in range(10)])

    st.bar_chart(metrics_df)

    st.dataframe(
        metrics_df.round(2),
        use_container_width=True
    )

    st.divider()

    # -----------------------------------------------------
    # DIGIT DISTRIBUTION
    # -----------------------------------------------------

    st.subheader("Training Dataset Digit Distribution")

    _, _, original_df = load_training_data()

    distribution = (
        original_df["label"]
        .value_counts()
        .sort_index()
    )

    distribution_df = pd.DataFrame({
        "Digit": distribution.index.astype(str),
        "Samples": distribution.values
    }).set_index("Digit")

    st.bar_chart(distribution_df)

    # -----------------------------------------------------
    # LEARNING RATE GRAPH
    # -----------------------------------------------------

    st.subheader("Learning Rate Schedule")

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.plot(
        epochs,
        history_df["learning_rate"],
        marker="o"
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning Rate")
    ax.set_title("Learning Rate over Epochs")
    ax.grid(True, alpha=0.3)

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # -----------------------------------------------------
    # CLASSIFICATION REPORT
    # -----------------------------------------------------

    st.subheader("Classification Report")

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(
        report_df.round(4),
        use_container_width=True
    )

    st.download_button(
        "Download Classification Report CSV",
        report_df.to_csv().encode("utf-8"),
        file_name="classification_report.csv",
        mime="text/csv"
    )

# =========================================================
# PAGE 3: ABOUT MODEL
# =========================================================

elif page == "About Model":

    st.header("About the CNN Model")

    st.write("""
    This project uses a Convolutional Neural Network (CNN)
    for handwritten digit classification.

    **Dataset:** Kaggle Digit Recognizer

    **Training samples:** 42,000

    **Validation samples:** 8,400

    **Input shape:** 28 × 28 × 1

    **Output classes:** 10 (digits 0–9)

    **Optimizer:** Adam

    **Loss function:** Sparse Categorical Crossentropy

    **Architecture:**
    - Convolutional layers
    - Batch normalization
    - Max pooling
    - Dropout
    - Fully connected dense layer
    - Softmax output layer
    """)

    st.subheader("Model Architecture")

    st.code("""
Input: 28 × 28 × 1

Conv2D (32 filters)
BatchNormalization
Conv2D (32 filters)
MaxPooling2D
Dropout (0.25)

Conv2D (64 filters)
BatchNormalization
Conv2D (64 filters)
MaxPooling2D
Dropout (0.25)

Flatten
Dense (128)
BatchNormalization
Dropout (0.40)

Dense (10, Softmax)
    """)

    st.subheader("Model Summary")

    st.write(f"Total parameters: {model.count_params():,}")
    st.write("Training epochs: 15")
    st.write("Best recorded validation accuracy: 99.38%")
