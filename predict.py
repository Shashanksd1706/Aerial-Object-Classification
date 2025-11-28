import tensorflow as tf
from PIL import Image
import numpy as np

def load_model():
    return tf.keras.models.load_model('models/best_model.h5')

def preprocess_image(image_input):
    """Accepts a file path or file-like object (for Streamlit, etc.)"""
    if isinstance(image_input, str):
        img = Image.open(image_input).convert('RGB').resize((224,224))
    else:
        img = Image.open(image_input).convert('RGB').resize((224,224))
    img_array = np.array(img) / 255.0
    return np.expand_dims(img_array, axis=0)

def predict(image_input):
    model = load_model()
    processed_image = preprocess_image(image_input)
    prediction = model.predict(processed_image)
    class_names = ['Bird', 'Drone']
    predicted_class = class_names[int(tf.argmax(prediction[0]))]
    confidence = float(tf.reduce_max(prediction[0]).numpy())
    return predicted_class, confidence

if __name__ == "__main__":
    image_path = "D:\\c_documents\\Desktop\\Deep Learning\\Aerial Object Classification\\data\\test\\drone\\foto02756_png.rf.accedf811afd3d36b45039c672fbe626.jpg"  # Update with your image
    pred_class, conf = predict(image_path)
    print(f"Predicted: {pred_class}, Confidence: {conf:.2f}")
