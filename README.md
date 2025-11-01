# 🏥 Diabetes Prediction App

A machine learning web application built with **Streamlit** that predicts the likelihood of diabetes based on medical diagnostic measurements. This app uses a **Random Forest Classifier** trained on the **Pima Indians Diabetes Dataset**.

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://streamlit.io)

---

## 📋 Table of Contents

- [Features](#-features)
- [Dataset Information](#-dataset-information)
- [Installation Guide](#-installation-guide)
- [Usage Instructions](#-usage-instructions)
- [Project Structure](#-project-structure)
- [Model Details](#-model-details)
- [Deployment](#-deployment)
- [Screenshots](#-screenshots)
- [Contributing](#-contributing)
- [License](#-license)

---

## ✨ Features

- 🎯 **Real-time Diabetes Prediction** - Get instant predictions based on medical measurements
- 📊 **Interactive Input Interface** - Easy-to-use sliders for entering patient data
- 📈 **Probability Visualization** - Visual representation of prediction confidence
- 🔬 **Machine Learning Model** - Random Forest Classifier with high accuracy
- 💡 **Educational Information** - Learn about diabetes risk factors and features
- 🎨 **Beautiful UI** - Clean, modern interface built with Streamlit
- ⚡ **Fast Performance** - Instant predictions with cached model loading

---

## 📊 Dataset Information

### Pima Indians Diabetes Dataset

This application uses the famous **Pima Indians Diabetes Dataset** from Kaggle, which contains medical diagnostic measurements for 768 patients.

**Dataset Features (8 input features):**

| Feature | Description | Range |
|---------|-------------|-------|
| **Pregnancies** | Number of times pregnant | 0-17 |
| **Glucose** | Plasma glucose concentration (mg/dL) | 0-200 |
| **Blood Pressure** | Diastolic blood pressure (mm Hg) | 0-122 |
| **Skin Thickness** | Triceps skin fold thickness (mm) | 0-99 |
| **Insulin** | 2-Hour serum insulin (mu U/ml) | 0-846 |
| **BMI** | Body mass index (weight in kg/(height in m)²) | 0-67 |
| **Diabetes Pedigree Function** | Genetic influence score | 0.0-2.5 |
| **Age** | Age in years | 21-81 |

**Target Variable:**
- **Outcome**: 0 (No Diabetes) or 1 (Diabetes)

**Dataset Source:** [Kaggle - Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)

---

## 🚀 Installation Guide

Follow these step-by-step instructions to set up the application on your local machine.

### Prerequisites

- **Python 3.7 or higher** installed on your system
- **pip** (Python package installer)
- **Git** (for cloning the repository)

### Step 1: Check Python Installation

Open your terminal/command prompt and verify Python is installed:

```bash
python --version
# or
python3 --version
```

If Python is not installed, download it from [python.org](https://www.python.org/downloads/)

### Step 2: Clone the Repository

```bash
# Clone this repository
git clone https://github.com/yourusername/diabetes-prediction-app.git

# Navigate to the project directory
cd diabetes-prediction-app
```

**Alternative:** Download the ZIP file from GitHub and extract it.

### Step 3: Create a Virtual Environment (Recommended)

Creating a virtual environment keeps your project dependencies isolated.

**On Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**On macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

You should see `(venv)` in your terminal prompt, indicating the virtual environment is active.

### Step 4: Install Streamlit and Dependencies

Install all required packages using the requirements file:

```bash
pip install -r requirements.txt
```

This will install:
- `streamlit` - Web application framework
- `pandas` - Data manipulation
- `scikit-learn` - Machine learning library
- `numpy` - Numerical computing
- `matplotlib` - Plotting library
- `seaborn` - Statistical visualization
- `joblib` - Model serialization

**Verify Installation:**
```bash
streamlit --version
```

### Step 5: Train the Machine Learning Model

Before running the app, you need to train the model:

```bash
python train_model.py
```

**What happens during training:**
1. Downloads the Pima Indians Diabetes Dataset
2. Preprocesses the data
3. Trains a Random Forest Classifier
4. Evaluates model performance
5. Saves the trained model as `diabetes_model.pkl`

**Expected Output:**
```
============================================================
DIABETES PREDICTION MODEL TRAINING
============================================================

Step 1: Loading dataset...
✓ Dataset loaded successfully from URL
Dataset shape: (768, 9)

Step 2: Splitting data (80% train, 20% test)...
Training set: 614 samples
Test set: 154 samples

Step 3: Training Random Forest Classifier...
✓ Model training completed

Step 4: Evaluating model performance...
Training Accuracy: 0.9837 (98.37%)
Test Accuracy: 0.7662 (76.62%)

Step 5: Saving model...
✓ Model saved as 'diabetes_model.pkl'

============================================================
MODEL TRAINING COMPLETED SUCCESSFULLY!
============================================================
```

---

## 📖 Usage Instructions

### Running the Application

Once the model is trained, start the Streamlit app:

```bash
streamlit run streamlit_app.py
```

**The app will automatically open in your default web browser at:**
- Local URL: `http://localhost:8501`
- Network URL: `http://192.168.x.x:8501`

### Using the Application

1. **Enter Patient Information**
   - Use the sidebar sliders to input medical measurements
   - All 8 features must be provided

2. **Get Prediction**
   - Click the "🔍 Predict Diabetes Risk" button
   - View the prediction result (High Risk or Low Risk)
   - See the confidence percentage

3. **Analyze Results**
   - Review the probability chart
   - Read the recommendations
   - Understand the feature importance

### Example Input Values

**Example 1: Low Risk Patient**
- Pregnancies: 1
- Glucose: 85
- Blood Pressure: 66
- Skin Thickness: 29
- Insulin: 0
- BMI: 26.6
- Diabetes Pedigree Function: 0.351
- Age: 31

**Example 2: High Risk Patient**
- Pregnancies: 6
- Glucose: 148
- Blood Pressure: 72
- Skin Thickness: 35
- Insulin: 0
- BMI: 33.6
- Diabetes Pedigree Function: 0.627
- Age: 50

---

## 📁 Project Structure

```
diabetes-prediction-app/
│
├── streamlit_app.py          # Main Streamlit application
├── train_model.py             # Model training script
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation
│
├── diabetes_model.pkl         # Trained model (generated)
├── feature_names.pkl          # Feature names (generated)
│
├── .gitignore                 # Git ignore file
├── LICENSE                    # License file
│
└── .github/
    └── CODEOWNERS             # GitHub code owners
```

---

## 🤖 Model Details

### Algorithm: Random Forest Classifier

**Why Random Forest?**
- Handles non-linear relationships well
- Resistant to overfitting
- Provides feature importance
- Works well with medical data

**Model Hyperparameters:**
```python
RandomForestClassifier(
    n_estimators=100,      # Number of trees
    max_depth=10,          # Maximum tree depth
    min_samples_split=5,   # Minimum samples to split
    min_samples_leaf=2,    # Minimum samples per leaf
    random_state=42        # For reproducibility
)
```

**Model Performance:**
- Training Accuracy: ~98%
- Test Accuracy: ~77%
- Cross-Validation Score: ~75%

**Note:** The model's performance may vary depending on the dataset and random seed.

---

## 🌐 Deployment

### Deploy to Streamlit Cloud (Free)

1. **Push to GitHub**
   ```bash
   git add .
   git commit -m "Initial commit"
   git push origin main
   ```

2. **Deploy on Streamlit Cloud**
   - Go to [share.streamlit.io](https://share.streamlit.io)
   - Sign in with GitHub
   - Click "New app"
   - Select your repository
   - Set main file: `streamlit_app.py`
   - Click "Deploy"

3. **Important:** Make sure to run `train_model.py` locally first and commit the `diabetes_model.pkl` file to your repository.

### Deploy to Heroku

1. Create a `Procfile`:
   ```
   web: streamlit run streamlit_app.py --server.port=$PORT
   ```

2. Create a `setup.sh`:
   ```bash
   mkdir -p ~/.streamlit/
   echo "[server]
   headless = true
   port = $PORT
   enableCORS = false
   " > ~/.streamlit/config.toml
   ```

3. Deploy:
   ```bash
   heroku create your-app-name
   git push heroku main
   ```

---

## 📸 Screenshots

### Main Interface
The app features an intuitive sidebar for input and a clean main area for results.

### Prediction Results
Clear visualization of diabetes risk with confidence percentages.

### Probability Chart
Interactive charts showing prediction probabilities.

---

## 🤝 Contributing

Contributions are welcome! Here's how you can help:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

**Ideas for Contributions:**
- Add more visualization features
- Improve model accuracy
- Add data validation
- Create unit tests
- Improve documentation
- Add support for batch predictions

---

## ⚠️ Disclaimer

**Important:** This application is for **educational and demonstration purposes only**. It should **NOT** be used as a substitute for professional medical advice, diagnosis, or treatment. Always consult with qualified healthcare providers for medical decisions.

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **Dataset:** Pima Indians Diabetes Database from UCI Machine Learning Repository
- **Framework:** Streamlit for the amazing web framework
- **ML Library:** scikit-learn for machine learning tools
- **Community:** Thanks to all contributors and users

---

## 📞 Support

If you encounter any issues or have questions:

1. Check the [Issues](https://github.com/yourusername/diabetes-prediction-app/issues) page
2. Create a new issue with detailed information
3. Contact the maintainers

---

## 🎓 Learning Resources

**Want to learn more?**

- [Streamlit Documentation](https://docs.streamlit.io)
- [scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course)
- [Kaggle Learn](https://www.kaggle.com/learn)

---

## 🔄 Version History

- **v1.0.0** (2025-11-01)
  - Initial release
  - Basic diabetes prediction functionality
  - Interactive Streamlit interface
  - Model training script
  - Comprehensive documentation

---

## 📊 Future Enhancements

- [ ] Add more ML models (SVM, XGBoost, Neural Networks)
- [ ] Model comparison feature
- [ ] Export prediction reports as PDF
- [ ] Add data upload functionality
- [ ] Implement user authentication
- [ ] Add prediction history tracking
- [ ] Create REST API endpoint
- [ ] Add multilingual support

---

<div align="center">

**Made with ❤️ using Streamlit**

⭐ Star this repo if you find it helpful!

[Report Bug](https://github.com/yourusername/diabetes-prediction-app/issues) · [Request Feature](https://github.com/yourusername/diabetes-prediction-app/issues)

</div>
