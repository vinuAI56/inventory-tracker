"""
Diabetes Prediction Web Application

A Streamlit app that predicts the likelihood of diabetes based on medical diagnostic measurements.
Uses a trained Random Forest Classifier on the Pima Indians Diabetes Dataset.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set page configuration
st.set_page_config(
    page_title="Diabetes Prediction App",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .positive {
        background-color: #ffebee;
        border-left: 5px solid #f44336;
    }
    .negative {
        background-color: #e8f5e9;
        border-left: 5px solid #4caf50;
    }
    .info-box {
        background-color: #e3f2fd;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Load the trained model
@st.cache_resource
def load_model():
    """Load the trained diabetes prediction model."""
    model_path = Path(__file__).parent / "diabetes_model.pkl"
    
    if not model_path.exists():
        return None
    
    try:
        model = joblib.load(model_path)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

# Feature information
FEATURE_INFO = {
    'Pregnancies': {
        'description': 'Number of times pregnant',
        'range': (0, 17),
        'default': 1
    },
    'Glucose': {
        'description': 'Plasma glucose concentration (mg/dL) - 2 hours in an oral glucose tolerance test',
        'range': (0, 200),
        'default': 120
    },
    'BloodPressure': {
        'description': 'Diastolic blood pressure (mm Hg)',
        'range': (0, 122),
        'default': 70
    },
    'SkinThickness': {
        'description': 'Triceps skin fold thickness (mm)',
        'range': (0, 99),
        'default': 20
    },
    'Insulin': {
        'description': '2-Hour serum insulin (mu U/ml)',
        'range': (0, 846),
        'default': 80
    },
    'BMI': {
        'description': 'Body mass index (weight in kg/(height in m)^2)',
        'range': (0.0, 67.0),
        'default': 25.0
    },
    'DiabetesPedigreeFunction': {
        'description': 'Diabetes pedigree function (genetic influence)',
        'range': (0.0, 2.5),
        'default': 0.5
    },
    'Age': {
        'description': 'Age in years',
        'range': (21, 81),
        'default': 30
    }
}

def main():
    """Main application function."""
    
    # Header
    st.markdown('<h1 class="main-header">🏥 Diabetes Prediction App</h1>', unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
    <b>Welcome!</b> This application uses machine learning to predict the likelihood of diabetes 
    based on diagnostic measurements. Enter your medical information in the sidebar to get a prediction.
    </div>
    """, unsafe_allow_html=True)
    
    # Load model
    model = load_model()
    
    if model is None:
        st.error("⚠️ Model not found! Please train the model first by running: `python train_model.py`")
        st.info("After training the model, refresh this page.")
        
        # Show instructions
        with st.expander("📖 How to train the model"):
            st.code("""
# Step 1: Install dependencies
pip install -r requirements.txt

# Step 2: Train the model
python train_model.py

# Step 3: Run the app
streamlit run streamlit_app.py
            """, language="bash")
        return
    
    # Sidebar for user input
    st.sidebar.header("📋 Patient Information")
    st.sidebar.markdown("Enter the patient's medical measurements below:")
    
    # Collect user input
    user_input = {}
    
    for feature, info in FEATURE_INFO.items():
        st.sidebar.subheader(feature)
        
        if isinstance(info['default'], float):
            user_input[feature] = st.sidebar.slider(
                info['description'],
                min_value=float(info['range'][0]),
                max_value=float(info['range'][1]),
                value=float(info['default']),
                step=0.1
            )
        else:
            user_input[feature] = st.sidebar.slider(
                info['description'],
                min_value=int(info['range'][0]),
                max_value=int(info['range'][1]),
                value=int(info['default'])
            )
    
    # Create prediction button
    st.sidebar.markdown("---")
    predict_button = st.sidebar.button("🔍 Predict Diabetes Risk", type="primary", use_container_width=True)
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📊 Input Summary")
        
        # Display input as a dataframe
        input_df = pd.DataFrame([user_input])
        st.dataframe(input_df, use_container_width=True)
        
        # Make prediction
        if predict_button:
            with st.spinner("Analyzing data..."):
                # Prepare input for prediction
                input_array = np.array(list(user_input.values())).reshape(1, -1)
                
                # Get prediction and probability
                prediction = model.predict(input_array)[0]
                probability = model.predict_proba(input_array)[0]
                
                # Display results
                st.markdown("---")
                st.subheader("🎯 Prediction Results")
                
                if prediction == 1:
                    st.markdown(f"""
                    <div class="prediction-box positive">
                        <h2>⚠️ High Risk of Diabetes</h2>
                        <p style="font-size: 1.2rem;">
                            The model predicts a <b>HIGH RISK</b> of diabetes based on the provided measurements.
                        </p>
                        <p style="font-size: 1.5rem; margin-top: 1rem;">
                            <b>Confidence: {probability[1]*100:.1f}%</b>
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.warning("⚠️ **Important:** This is a prediction tool and should not replace professional medical advice. Please consult with a healthcare provider for proper diagnosis and treatment.")
                else:
                    st.markdown(f"""
                    <div class="prediction-box negative">
                        <h2>✅ Low Risk of Diabetes</h2>
                        <p style="font-size: 1.2rem;">
                            The model predicts a <b>LOW RISK</b> of diabetes based on the provided measurements.
                        </p>
                        <p style="font-size: 1.5rem; margin-top: 1rem;">
                            <b>Confidence: {probability[0]*100:.1f}%</b>
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.info("ℹ️ While the risk appears low, maintaining a healthy lifestyle is important for diabetes prevention.")
                
                # Probability chart
                st.markdown("---")
                st.subheader("📈 Prediction Probability")
                
                prob_df = pd.DataFrame({
                    'Outcome': ['No Diabetes', 'Diabetes'],
                    'Probability': [probability[0] * 100, probability[1] * 100]
                })
                
                fig, ax = plt.subplots(figsize=(10, 4))
                colors = ['#4caf50', '#f44336']
                bars = ax.barh(prob_df['Outcome'], prob_df['Probability'], color=colors)
                ax.set_xlabel('Probability (%)', fontsize=12)
                ax.set_xlim(0, 100)
                ax.set_title('Prediction Confidence', fontsize=14, fontweight='bold')
                
                # Add percentage labels on bars
                for i, bar in enumerate(bars):
                    width = bar.get_width()
                    ax.text(width + 2, bar.get_y() + bar.get_height()/2, 
                           f'{width:.1f}%', 
                           ha='left', va='center', fontsize=12, fontweight='bold')
                
                plt.tight_layout()
                st.pyplot(fig)
    
    with col2:
        st.subheader("ℹ️ About the Model")
        
        st.markdown("""
        **Model Type:** Random Forest Classifier
        
        **Dataset:** Pima Indians Diabetes Database
        
        **Features Used:**
        - Pregnancies
        - Glucose Level
        - Blood Pressure
        - Skin Thickness
        - Insulin Level
        - BMI
        - Diabetes Pedigree Function
        - Age
        
        **Note:** This model is trained on the Pima Indians Diabetes Dataset and may not generalize to all populations.
        """)
        
        with st.expander("📚 Understanding the Features"):
            st.markdown("""
            **Glucose:** Higher glucose levels indicate potential diabetes. Normal fasting glucose is 70-100 mg/dL.
            
            **BMI:** Body Mass Index. Values over 25 indicate overweight, over 30 indicate obesity.
            
            **Blood Pressure:** Normal diastolic pressure is around 60-80 mm Hg.
            
            **Diabetes Pedigree Function:** Represents genetic influence. Higher values indicate stronger family history.
            
            **Insulin:** Measures insulin levels. Abnormal levels may indicate insulin resistance.
            """)
    
    # Additional information section
    st.markdown("---")
    st.subheader("📖 About This Application")
    
    col3, col4, col5 = st.columns(3)
    
    with col3:
        st.markdown("""
        **🎯 Purpose**
        
        This app demonstrates machine learning for healthcare predictions. It uses historical medical data to identify patterns associated with diabetes.
        """)
    
    with col4:
        st.markdown("""
        **⚠️ Disclaimer**
        
        This tool is for educational purposes only. Always consult healthcare professionals for medical advice and diagnosis.
        """)
    
    with col5:
        st.markdown("""
        **🔬 Technology**
        
        Built with Streamlit, scikit-learn, and trained on the Pima Indians Diabetes Dataset from Kaggle.
        """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 2rem;">
        <p>Made with ❤️ using Streamlit | Data Science & Machine Learning</p>
        <p style="font-size: 0.8rem;">For educational purposes only - Not for medical diagnosis</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
