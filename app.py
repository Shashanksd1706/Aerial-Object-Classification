import streamlit as st
from predict import predict
from PIL import Image

st.title("Aerial Object Classification (Bird vs Drone)")

# File uploader for images
uploaded_file = st.file_uploader("Upload an image", type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    # Use the updated Streamlit image display parameter
    st.image(image, caption='Uploaded Image', use_container_width=True)
    pred_class, confidence = predict(uploaded_file)
    st.write(f"Prediction: {pred_class}, Confidence: {confidence:.2f}")
