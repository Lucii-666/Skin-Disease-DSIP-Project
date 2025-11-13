"""
Skin Disease Classification Web Application
Flask-based web interface for HAM10000 skin disease classifier
"""

from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
import os
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras
import base64
from io import BytesIO
import json

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'bmp', 'gif'}

# Create upload folder if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('models', exist_ok=True)

# Disease class mapping
DISEASE_CLASSES = {
    0: 'Actinic keratoses',
    1: 'Basal cell carcinoma',
    2: 'Benign keratosis-like lesions',
    3: 'Dermatofibroma',
    4: 'Melanoma',
    5: 'Melanocytic nevi',
    6: 'Vascular lesions'
}

# Disease descriptions and recommendations
DISEASE_INFO = {
    'Actinic keratoses': {
        'description': 'Precancerous skin growths caused by sun damage. They appear as rough, scaly patches.',
        'severity': 'Medium',
        'recommendation': 'Consult a dermatologist. Early treatment is important to prevent progression to skin cancer.',
        'color': '#FFA726'
    },
    'Basal cell carcinoma': {
        'description': 'The most common form of skin cancer. Usually appears as a slightly transparent bump on the skin.',
        'severity': 'High',
        'recommendation': 'Urgent: Consult a dermatologist immediately. This requires medical treatment.',
        'color': '#EF5350'
    },
    'Benign keratosis-like lesions': {
        'description': 'Non-cancerous skin growths that are usually harmless. Common in older adults.',
        'severity': 'Low',
        'recommendation': 'Generally harmless. Monitor for changes and consult a doctor if concerned.',
        'color': '#66BB6A'
    },
    'Dermatofibroma': {
        'description': 'A common benign skin growth that feels like a hard lump. Usually harmless.',
        'severity': 'Low',
        'recommendation': 'Usually harmless. Consult a doctor if it changes or causes discomfort.',
        'color': '#66BB6A'
    },
    'Melanoma': {
        'description': 'The most serious type of skin cancer. Can spread to other parts of the body if not treated early.',
        'severity': 'Critical',
        'recommendation': 'URGENT: See a dermatologist immediately. Early detection and treatment are crucial.',
        'color': '#D32F2F'
    },
    'Melanocytic nevi': {
        'description': 'Common moles that are usually benign. Most people have 10-40 moles.',
        'severity': 'Low',
        'recommendation': 'Generally harmless. Monitor for changes in size, color, or shape (ABCDE rule).',
        'color': '#42A5F5'
    },
    'Vascular lesions': {
        'description': 'Lesions related to blood vessels in the skin, such as cherry angiomas.',
        'severity': 'Low',
        'recommendation': 'Usually harmless. Consult a doctor if concerned or if it bleeds.',
        'color': '#AB47BC'
    }
}

# Load the trained model
model = None

def load_model_file():
    """Load the trained CNN model"""
    global model
    try:
        model_path = 'models/skin_disease_cnn_best.h5'
        if not os.path.exists(model_path):
            model_path = 'models/skin_disease_cnn_final.h5'
        
        if os.path.exists(model_path):
            model = keras.models.load_model(model_path)
            print(f"✓ Model loaded successfully from {model_path}")
            return True
        else:
            print("✗ Model file not found. Please train the model first.")
            return False
    except Exception as e:
        print(f"✗ Error loading model: {str(e)}")
        return False

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def preprocess_image(image_path):
    """Preprocess image for model prediction"""
    try:
        # Load and resize image to match training size (125x100)
        img = Image.open(image_path).convert('RGB')
        img = img.resize((125, 100))
        
        # Convert to numpy array
        img_array = np.asarray(img)
        
        # Normalize (same as training)
        img_array = img_array.astype('float32')
        img_mean = np.mean(img_array)
        img_std = np.std(img_array)
        img_array = (img_array - img_mean) / img_std
        
        # Reshape for model input (1, 100, 125, 3)
        img_array = img_array.reshape(1, 100, 125, 3)
        
        return img_array
    except Exception as e:
        print(f"Error preprocessing image: {str(e)}")
        return None

def predict_disease(image_path):
    """Predict disease from image"""
    if model is None:
        return None
    
    try:
        # Preprocess image
        processed_image = preprocess_image(image_path)
        if processed_image is None:
            return None
        
        # Make prediction
        predictions = model.predict(processed_image, verbose=0)
        predicted_class = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class]) * 100
        
        # Get all class probabilities
        all_probabilities = {
            DISEASE_CLASSES[i]: float(predictions[0][i]) * 100 
            for i in range(len(DISEASE_CLASSES))
        }
        
        # Sort by probability
        sorted_probs = sorted(all_probabilities.items(), key=lambda x: x[1], reverse=True)
        
        disease_name = DISEASE_CLASSES[predicted_class]
        disease_data = DISEASE_INFO[disease_name]
        
        return {
            'success': True,
            'predicted_class': disease_name,
            'confidence': round(confidence, 2),
            'description': disease_data['description'],
            'severity': disease_data['severity'],
            'recommendation': disease_data['recommendation'],
            'color': disease_data['color'],
            'all_probabilities': sorted_probs
        }
    except Exception as e:
        print(f"Error during prediction: {str(e)}")
        return {
            'success': False,
            'error': str(e)
        }

@app.route('/')
def index():
    """Home page"""
    model_loaded = model is not None
    return render_template('index.html', model_loaded=model_loaded)

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload and prediction"""
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No file provided'})
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No file selected'})
    
    if not allowed_file(file.filename):
        return jsonify({'success': False, 'error': 'Invalid file type. Please upload an image file.'})
    
    if model is None:
        return jsonify({'success': False, 'error': 'Model not loaded. Please train the model first.'})
    
    try:
        # Save uploaded file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Get prediction
        result = predict_disease(filepath)
        
        # Convert image to base64 for display
        with open(filepath, 'rb') as img_file:
            img_data = base64.b64encode(img_file.read()).decode('utf-8')
            result['image_data'] = f"data:image/jpeg;base64,{img_data}"
        
        # Clean up uploaded file
        os.remove(filepath)
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/about')
def about():
    """About page with model information"""
    return render_template('about.html')

@app.route('/api/model-info')
def model_info():
    """API endpoint for model information"""
    if model is None:
        return jsonify({
            'loaded': False,
            'message': 'Model not loaded'
        })
    
    return jsonify({
        'loaded': True,
        'classes': len(DISEASE_CLASSES),
        'disease_types': list(DISEASE_CLASSES.values()),
        'input_shape': '100x125x3',
        'accuracy': '~75%'
    })

if __name__ == '__main__':
    print("="*70)
    print("SKIN DISEASE CLASSIFICATION WEB APPLICATION")
    print("="*70)
    print("\nLoading model...")
    
    if load_model_file():
        print("\n✓ Application ready!")
        print("\n" + "="*70)
        print("Open your browser and go to: http://localhost:5000")
        print("="*70 + "\n")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("\n✗ Failed to load model. Please train the model first using the notebook.")
        print("   Expected model location: models/skin_disease_cnn_best.h5")
        print("\nStarting application anyway (for testing UI)...")
        app.run(debug=True, host='0.0.0.0', port=5000)
