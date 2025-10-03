# streamlit_app.py - Simple Material Classification App
import streamlit as st
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import onnxruntime as ort
import json
import time
import os

# Page configuration
st.set_page_config(
    page_title="Material Classifier",
    page_icon="🔄",
    layout="wide"
)

# Load model and class names
@st.cache_resource
def load_model():
    """Load ONNX model and class names"""
    try:
        # Load model info
        with open('models/model_info.json', 'r') as f:
            model_info = json.load(f)
        
        # Load class names
        with open('models/class_names.json', 'r') as f:
            class_names = json.load(f)
        
        # Create ONNX session
        session = ort.InferenceSession(model_info['model_path'])
        
        return session, class_names, model_info
        
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, None

# Preprocess image
def preprocess_image(image):
    """Preprocess image for model inference"""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    # Convert to RGB if necessary
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Apply transforms
    image_tensor = transform(image).unsqueeze(0)
    return image_tensor.numpy()

# Make prediction
def predict(session, image_array):
    """Make prediction using ONNX model"""
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: image_array})
    return outputs[0]

# Main app
def main():
    st.title("🔄 Material Classification System")
    st.markdown("Upload an image to classify the material type")
    
    # Load model
    session, class_names, model_info = load_model()
    
    if session is None:
        st.error("❌ Could not load the model. Please make sure the model files are in the 'models' directory.")
        return
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose an image...", 
        type=['jpg', 'jpeg', 'png']
    )
    
    if uploaded_file is not None:
        # Display image
        col1, col2 = st.columns(2)
        
        with col1:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)
        
        with col2:
            # Make prediction
            with st.spinner("🔍 Analyzing image..."):
                start_time = time.time()
                
                # Preprocess image
                image_array = preprocess_image(image)
                
                # Make prediction
                predictions = predict(session, image_array)
                
                # Get results
                probabilities = np.exp(predictions) / np.sum(np.exp(predictions))
                predicted_class_idx = np.argmax(probabilities)
                predicted_class = class_names[predicted_class_idx]
                confidence = probabilities[0][predicted_class_idx]
                
                inference_time = (time.time() - start_time) * 1000
            
            # Display results
            st.subheader("🎯 Prediction Results")
            
            # Confidence color
            if confidence > 0.9:
                color = "green"
            elif confidence > 0.7:
                color = "orange"
            else:
                color = "red"
            
            st.markdown(f"""
            <div style='background-color: #f0f2f6; padding: 20px; border-radius: 10px; text-align: center;'>
                <h2 style='color: {color}; margin: 0;'>{predicted_class.upper()}</h2>
                <p style='font-size: 1.2rem; margin: 10px 0;'>{confidence:.1%} confidence</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Show inference time
            st.metric("Inference Time", f"{inference_time:.1f} ms")
            
            # Show all probabilities
            st.subheader("📊 Confidence Distribution")
            for i, (class_name, prob) in enumerate(zip(class_names, probabilities[0])):
                st.write(f"**{class_name.title()}**: {prob:.1%}")
                st.progress(float(prob))
    
    # Model information
    with st.expander("📋 Model Information"):
        if model_info:
            st.json(model_info)
        else:
            st.write("No model information available")

# Run the app
if __name__ == "__main__":
    main()