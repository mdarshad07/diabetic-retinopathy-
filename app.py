import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
from utils.preprocess import preprocess_image

CLASS_NAMES = ['No_DR', 'Mild', 'Moderate', 'Severe', 'Proliferate_DR']

@st.cache_resource
def load_model_once():
    return load_model("model/inceptionv3_dr_multiclass_model.h5")

model = load_model_once()

st.title("Diabetic Retinopathy Detection (5-Class)")
st.write("Upload a retinal image to predict the DR stage.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", width=400)

    if st.button("Predict"):
        image_array = preprocess_image(image, target_size=(299, 299))
        image_array = np.expand_dims(image_array, axis=0)

        prediction = model.predict(image_array)
        predicted_class = CLASS_NAMES[np.argmax(prediction)]
        confidence = np.max(prediction)

        st.subheader(f"Prediction: {predicted_class}")
        st.write(f"Confidence: {confidence:.2f}")
