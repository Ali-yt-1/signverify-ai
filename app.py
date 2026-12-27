
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import os

from PIL import Image

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="SignVerify AI",
    page_icon="✍️",
    layout="wide"
)

# -------------------------------
# PROJECT CONFIGURATION
# -------------------------------

MODEL_PATH = "signverify_encoder.keras"
THRESHOLD_PATH = "threshold.json"
IMG_SIZE = 128

# -------------------------------
# LOAD TRAINED MODEL
# -------------------------------

@st.cache_resource
def load_model():

    encoder = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    with open(THRESHOLD_PATH, "r") as f:
        threshold_data = json.load(f)

    threshold = float(
        threshold_data["optimal_threshold"]
    )

    return encoder, threshold


# -------------------------------
# IMAGE PREPROCESSING
# -------------------------------

def preprocess_signature(image):

    image = image.convert("L")

    image.thumbnail((IMG_SIZE, IMG_SIZE))

    canvas = Image.new(
        "L",
        (IMG_SIZE, IMG_SIZE),
        255
    )

    x = (IMG_SIZE - image.width) // 2
    y = (IMG_SIZE - image.height) // 2

    canvas.paste(image, (x, y))

    image_array = np.array(
        canvas,
        dtype=np.float32
    )

    image_array = image_array / 255.0

    image_array = np.expand_dims(
        image_array,
        axis=-1
    )

    return image_array


# -------------------------------
# SIGNATURE VERIFICATION
# -------------------------------

def verify_signatures(encoder, image1, image2):

    img1 = preprocess_signature(image1)
    img2 = preprocess_signature(image2)

    img1 = np.expand_dims(img1, axis=0)
    img2 = np.expand_dims(img2, axis=0)

    embedding1 = encoder.predict(
        img1,
        verbose=0
    )

    embedding2 = encoder.predict(
        img2,
        verbose=0
    )

    distance = float(
        np.linalg.norm(embedding1 - embedding2)
    )

    return distance


# -------------------------------
# APPLICATION INTERFACE
# -------------------------------

st.title("✍️ SignVerify AI")

st.subheader(
    "AI-Powered Signature Verification System"
)

st.write(
    "Upload two signature images to check "
    "whether they match using our trained "
    "Siamese Neural Network."
)

st.divider()

try:

    encoder, threshold = load_model()

    st.success("AI Model Loaded Successfully")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("First Signature")

        file1 = st.file_uploader(
            "Upload First Signature",
            type=["png", "jpg", "jpeg"],
            key="signature1"
        )

        if file1:
            image1 = Image.open(file1)
            st.image(
                image1,
                caption="First Signature",
                use_container_width=True
            )

    with col2:

        st.subheader("Second Signature")

        file2 = st.file_uploader(
            "Upload Second Signature",
            type=["png", "jpg", "jpeg"],
            key="signature2"
        )

        if file2:
            image2 = Image.open(file2)
            st.image(
                image2,
                caption="Second Signature",
                use_container_width=True
            )

    st.divider()

    if st.button(
        "VERIFY SIGNATURES",
        type="primary",
        use_container_width=True
    ):

        if file1 is None or file2 is None:

            st.warning(
                "Please upload both signature images."
            )

        else:

            with st.spinner(
                "Analyzing signatures..."
            ):

                distance = verify_signatures(
                    encoder,
                    image1,
                    image2
                )

            st.subheader("Verification Results")

            if distance <= threshold:

                st.success("MATCH")

                st.write(
                    "The signatures are similar "
                    "according to the trained model."
                )

            else:

                st.error("NOT MATCH")

                st.write(
                    "The signatures are different "
                    "according to the trained model."
                )

            col3, col4 = st.columns(2)

            col3.metric(
                "Euclidean Distance",
                f"{distance:.6f}"
            )

            col4.metric(
                "Verification Threshold",
                f"{threshold:.8f}"
            )

except Exception as e:

    st.error(
        "Application Error: " + str(e)
    )

    st.info(
        "Please check the model files "
        "and application dependencies."
    )

st.divider()

st.caption(
    "SignVerify AI | Python | TensorFlow | "
    "Siamese Neural Network"
)
