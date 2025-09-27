import streamlit as st
import tensorflow as tf
import os
import numpy as np
from PIL import Image

# ----------------------------------------------------------------------
# 1. SETUP PATHS AND CONFIGURATION (CRITICAL CORRECTION)
# ----------------------------------------------------------------------

# Get the directory of the current Python script (fish.py)
# This assumes fish.py is in the 'fish image' folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) 
MODEL_FILE_NAME = r'C:\Users\deepika\OneDrive\Desktop\fish image\cnn_scratch_model.h5'

# Construct the full, absolute path to the model file
MODEL_PATH = os.path.join(BASE_DIR, MODEL_FILE_NAME) 

# 💡 IMPORTANT: Replace this list with the ACTUAL class names 
# and ensure they are in the same order your model was trained with.
CLASS_LABELS = [
    'Black Sea Sprat', 
    'Bream', 
    'Gilt-Head Bream', 
    'Red Sea Bream', 
    'Sea Bass' 
    # Add all your fish classes here...
]
IMAGE_SIZE = (224, 224) # Ensure this matches your model's expected input

# ----------------------------------------------------------------------
# 2. MODEL LOADING FUNCTION
# ----------------------------------------------------------------------

# Use st.cache_resource for models/large objects that should only load once
@st.cache_resource
def load_best_model():
    """Loads the pre-trained Keras model using the robust absolute path."""
    st.write(f"Attempting to load model from: `{MODEL_PATH}`")
    
    if not os.path.exists(MODEL_PATH):
        # Stop the app and raise an informative error if the file isn't found
        st.error(f"❌ MODEL NOT FOUND. Expected path: `{MODEL_PATH}`")
        st.markdown("Please ensure `efficientnetb0_finetuned_model.h5` is directly in the `fish image` folder.")
        st.stop()
        
    try:
        # Load the model
        model = tf.keras.models.load_model(MODEL_PATH)
        return model
    except Exception as e:
        st.error(f"❌ Error loading model (file found but content failed): {e}")
        st.stop() 

# Load the model once
model = load_best_model()
st.success("✅ Model loaded successfully!")

# ----------------------------------------------------------------------
# 3. STREAMLIT APP LOGIC
# ----------------------------------------------------------------------

st.title("🐟 Fish Image Classification")
st.markdown("---")


# File uploader
uploaded_file = st.file_uploader("Upload a fish image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    try:
        # 1. Load and display the image
        image = Image.open(uploaded_file).convert('RGB')
        st.image(image, caption='Uploaded Image.', use_column_width=True)
        st.write("")
        st.write("Classifying...")

        # 2. Preprocess the image
        # Resize to the model's required input size (e.g., 224x224)
        img_array = np.array(image.resize(IMAGE_SIZE)) 
        
        # Normalize: Scale pixel values to 0-1 (as done during training)
        img_array = img_array / 255.0  
        
        # Add batch dimension (model expects shape: (1, H, W, 3))
        img_array = np.expand_dims(img_array, axis=0)           

        # 3. Make prediction
        predictions = model.predict(img_array)
        
        # Apply softmax if your model output is logits (raw scores),
        # but if your model already ends with a Softmax layer, this is redundant.
        # Since transfer learning models usually end with softmax, we'll proceed 
        # by finding the max index.
        
        score = predictions[0] # Get the predictions for the single image
        
        # 4. Display results
        predicted_class_index = np.argmax(score)
        confidence = np.max(score)

        st.subheader("Prediction Result:")
        st.markdown(f"**Predicted Class:** **{CLASS_LABELS[predicted_class_index]}**")
        st.markdown(f"**Confidence:** **{confidence:.2%}**")

    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")