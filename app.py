import streamlit as st
import tensorflow as tf
import numpy as np
import json
import cv2

from PIL import Image

st.set_page_config(
    page_title="Plant Disease Detection AI",
    page_icon="🌱",
    layout="wide"
)

@st.cache_resource
def load_model():

    model = tf.keras.models.load_model(
        "models/plant_disease_model.keras"
    )

    with open("models/class_names.json") as f:
        classes = json.load(f)

    return model, classes


model, classes = load_model()

st.title("🌱 Plant Disease Detection AI")

st.subheader(
    "Deep Learning Powered Agricultural Disease Detection"
)

st.markdown("""
Upload a plant leaf image to identify its predicted
disease category using an EfficientNetB0 model.
""")

uploaded_file = st.file_uploader(
    "Upload Leaf Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:

        st.image(
            image,
            caption="Uploaded Leaf",
            use_container_width=True
        )

    if st.button("Detect Plant Disease"):

        resized = image.resize((224, 224))

        img_array = np.array(resized)

        img_array = np.expand_dims(
            img_array,
            axis=0
        )

        predictions = model.predict(
            img_array,
            verbose=0
        )[0]

        index = np.argmax(predictions)

        disease = classes[index]

        confidence = predictions[index] * 100

        with col2:

            st.success("Prediction Completed")

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

            st.subheader("Detected Disease")

            st.write(disease)

            if "healthy" in disease.lower():

                st.success(
                    "The model classified this leaf as healthy."
                )

            else:

                st.warning(
                    "The model detected a possible disease. "
                    "Consult an agricultural expert for confirmation."
                )

            st.info(
                "This is an AI prediction, not a confirmed diagnosis."
            )

st.divider()

st.markdown("""
### About Project

**Developed by Shreyas Rastogi**

Automated Plant Disease Detection using Deep Learning,
EfficientNetB0 and Streamlit.
""")
