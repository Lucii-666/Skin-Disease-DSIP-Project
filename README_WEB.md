# Skin Disease Classifier - Web Application

A beautiful, user-friendly web interface for the HAM10000 skin disease classification model.

## 🌟 Features

- **Drag & Drop Upload**: Easy image upload with drag-and-drop support
- **Real-time Analysis**: Instant AI-powered disease classification
- **Visual Results**: Beautiful confidence bars and probability charts
- **7 Disease Classes**: Melanoma, Melanocytic nevi, Basal cell carcinoma, and more
- **Detailed Information**: Disease descriptions, severity levels, and medical recommendations
- **Responsive Design**: Works on desktop, tablet, and mobile devices
- **Professional UI**: Modern, gradient design with smooth animations

## 🚀 Quick Start

### Method 1: Using Launch Script (Easiest)
1. Double-click `launch_web_app.bat`
2. Wait for the application to start
3. Open your browser to `http://localhost:5000`

### Method 2: Manual Launch
```bash
# Activate virtual environment
.venv\Scripts\activate

# Install Flask (if not already installed)
pip install Flask Werkzeug

# Run the application
python app.py
```

## 📋 Prerequisites

- Trained model must exist at `models/skin_disease_cnn_best.h5` or `models/skin_disease_cnn_final.h5`
- Python 3.13+ with virtual environment
- TensorFlow, NumPy, Pillow (should already be installed from notebook training)

## 🎯 How to Use

1. **Launch the Application**
   - Use `launch_web_app.bat` or run `python app.py`
   - Wait for "Application ready!" message

2. **Upload an Image**
   - Click the upload area or drag & drop an image
   - Supported formats: JPG, PNG, JPEG, BMP, GIF
   - Max file size: 16MB

3. **Analyze**
   - Click "Analyze Image" button
   - Wait for AI processing (takes 2-3 seconds)
   - View results with confidence scores

4. **Understand Results**
   - **Primary Diagnosis**: The most likely disease
   - **Confidence Score**: Model's certainty (percentage)
   - **Severity Level**: Risk classification (Low/Medium/High/Critical)
   - **All Predictions**: Complete probability breakdown
   - **Recommendations**: Medical advice and next steps

## 🎨 User Interface

### Homepage
- Clean, modern design with gradient background
- Model status indicator (loaded/not loaded)
- Large upload area with visual feedback
- Instant error handling

### Results Page
- Split-screen layout with image and analysis
- Animated confidence bars
- Color-coded severity badges
- Complete probability distribution
- Medical recommendations
- Disclaimer notice

### About Page
- Project information
- Technology stack details
- Disease class descriptions
- Usage guidelines

## 🔧 Technical Details

### Backend (Flask)
- **File**: `app.py`
- **Routes**: 
  - `/` - Homepage
  - `/upload` - Image processing and prediction
  - `/about` - Information page
  - `/api/model-info` - Model status API

### Frontend
- **Templates**: HTML5 with embedded CSS and JavaScript
- **Design**: Responsive grid layout
- **Animations**: CSS transitions and keyframes
- **Interactions**: Drag-drop, file selection, dynamic updates

### Image Processing
1. Upload and save file temporarily
2. Resize to 125x100 pixels (model input size)
3. Normalize pixel values
4. Reshape to (1, 100, 125, 3)
5. Run through CNN model
6. Return predictions with probabilities

### Disease Information
Each disease includes:
- **Description**: Medical explanation
- **Severity**: Risk level (Low/Medium/High/Critical)
- **Recommendation**: Action to take
- **Color**: Visual identification

## 📊 Model Performance

- **Test Accuracy**: ~75%
- **Validation Accuracy**: ~76%
- **Training Data**: 10,015 images
- **Classes**: 7 skin disease types
- **Architecture**: CNN with 3 convolutional blocks

## ⚠️ Important Notes

### Medical Disclaimer
This application is for **EDUCATIONAL PURPOSES ONLY**. It should NEVER be used for:
- Actual medical diagnosis
- Self-treatment decisions
- Replacing professional medical advice

Always consult a qualified dermatologist for:
- Proper diagnosis
- Treatment recommendations
- Medical concerns about skin conditions

### Limitations
- Model accuracy is ~75% (not medical-grade)
- May produce false positives/negatives
- Trained on specific image types (dermoscopic)
- Not validated for clinical use

## 🐛 Troubleshooting

### Model Not Loading
**Problem**: "Model Not Loaded" message
**Solution**: 
- Ensure you've trained the model using the Jupyter notebook
- Check that `models/skin_disease_cnn_best.h5` exists
- Run all cells in `skin_disease.ipynb` to train the model

### Flask Not Found
**Problem**: `ModuleNotFoundError: No module named 'flask'`
**Solution**: 
```bash
pip install Flask Werkzeug
```

### Port Already in Use
**Problem**: `Address already in use`
**Solution**:
- Close other applications on port 5000
- Or change port in `app.py`: `app.run(port=5001)`

### Image Upload Fails
**Problem**: Upload error or no response
**Solution**:
- Check file size (must be < 16MB)
- Verify file format (JPG, PNG, JPEG only)
- Ensure `uploads/` folder exists

### Slow Predictions
**Problem**: Analysis takes too long
**Solution**:
- First prediction is slower (model loading)
- Subsequent predictions are faster
- Consider reducing image size before upload

## 🔄 Updates and Improvements

### Potential Enhancements
- [ ] Add batch processing for multiple images
- [ ] Implement user authentication
- [ ] Save prediction history
- [ ] Add LIME explainability visualizations
- [ ] Export results as PDF reports
- [ ] Add comparison with previous scans
- [ ] Implement mobile app version

## 📁 Project Structure

```
E:\Napari\
├── app.py                      # Flask application
├── templates/
│   ├── index.html             # Main page
│   └── about.html             # About page
├── uploads/                   # Temporary upload folder
├── models/
│   ├── skin_disease_cnn_best.h5      # Trained model
│   └── skin_disease_cnn_final.h5     # Final model
├── launch_web_app.bat         # Windows launcher
├── requirements_web.txt       # Web app dependencies
└── README_WEB.md             # This file
```

## 🎓 Learning Resources

- **HAM10000 Dataset**: https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000
- **Flask Documentation**: https://flask.palletsprojects.com/
- **TensorFlow**: https://www.tensorflow.org/
- **Dermatology**: https://www.aad.org/

## 📝 License

Educational and research use only. Not for commercial or clinical use.

## 👨‍💻 Support

For issues or questions:
1. Check the troubleshooting section
2. Review the console output for errors
3. Ensure all dependencies are installed
4. Verify model file exists

---

**Built with ❤️ using Flask, TensorFlow, and the HAM10000 Dataset**
