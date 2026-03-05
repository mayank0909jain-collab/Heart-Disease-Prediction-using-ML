import streamlit as st
import pandas as pd
import numpy as np
import pickle

from numpy.ma.core import min_val, max_val


# Load model
with open('heart_model.pkl','rb') as f:
    model = pickle.load(f)

st.title('Heart Disease Prediction web 💗')


st.sidebar.header('User Input Features')
st.sidebar.header("Before filling column read the tips:")

def user_input_features():
    age = st.sidebar.slider("Select your Age ",29,77)
    sex = st.sidebar.selectbox('Sex ', [0, 1])
    cp = st.sidebar.slider('Chest Pain Type (0-3) ', 0, 3, 1)
    trestbps = st.sidebar.slider('Resting Blood Pressure ', 90, 200, 120)
    chol = st.sidebar.slider('Cholesterol', 100, 600, 200)
    fbs = st.sidebar.selectbox('Fasting Blood Sugar > 120 mg/dl', [0, 1])
    restecg = st.sidebar.slider('Rest ECG (0-2)', 0, 2, 1)
    thalach = st.sidebar.slider('Max Heart Rate Achieved', 70, 210, 150)
    exang = st.sidebar.selectbox('Exercise Induced Angina', [0, 1])
    oldpeak = st.sidebar.slider('ST Depression', 0.0, 6.0, 1.0)
    slope = st.sidebar.slider('Slope of ST Segment', 0, 2, 1)
    ca = st.sidebar.slider('Major Vessels Colored', 0, 4, 0)
    thal = st.sidebar.slider('Thalassemia (1 = normal; 2 = fixed; 3 = reversible)', 0, 3, 2)

    data = {
        'age': age,
        'sex': sex,
        'cp': cp,
        'trestbps': trestbps,
        'chol': chol,
        'fbs': fbs,
        'restecg': restecg,
        'thalach': thalach,
        'exang': exang,
        'oldpeak': oldpeak,
        'slope': slope,
        'ca': ca,
        'thal': thal
    }
    features = pd.DataFrame(data, index=[0])
    return features


input_df = user_input_features()

st.subheader('User Input parameters')
st.write(input_df)

# Prediction
prediction = model.predict(input_df)
prediction_proba = model.predict_proba(input_df)

if st.button("Click for prediction"):
   st.subheader('Prediction')
   heart_disease = np.array(['No Heart Disease 🫂', 'Heart Disease 😭'])
   st.write(heart_disease[prediction][0])

if st.button("Check Prediction Probability "):
   st.subheader('Prediction Probability')
   st.write(prediction_proba)

st.header('Before filling the column read the Tips:')
st.header("📝 Tips for Filling the Form")

st.markdown("""
### 👤 1. Age & Sex
- **Sex:**  
  `0` → Female  
  `1` → Male  

### ❤️ 2. Chest Pain Type (`cp`)
- `0` → Typical angina  
- `1` → Atypical angina  
- `2` → Non-anginal pain  
- `3` → Asymptomatic

### 🩺 3. Resting Blood Pressure (`trestbps`)
- Enter resting blood pressure (in mm Hg)

### 🧪 4. Serum Cholesterol (`chol`)
- Enter cholesterol level (in mg/dL)

### 🍬 5. Fasting Blood Sugar (`fbs`)
- `1` → Yes (greater than 120 mg/dL)  
- `0` → No

### 📊 6. Resting ECG (`restecg`)
- `0` → Normal  
- `1` → ST-T wave abnormality  
- `2` → Left ventricular hypertrophy

### 🏃 7. Max Heart Rate (`thalach`)
- Enter the maximum heart rate achieved

### 💪 8. Exercise-Induced Angina (`exang`)
- `1` → Yes  
- `0` → No

### 📉 9. Oldpeak
- ST depression induced by exercise (e.g., 1.4)

### 📈 10. Slope of ST Segment (`slope`)
- `0` → Upsloping  
- `1` → Flat  
- `2` → Downsloping

### 🩸 11. Number of Major Vessels (`ca`)
- Enter number of vessels (0 to 3)

### 🧬 12. Thalassemia (`thal`)
- `1` → Normal  
- `2` → Fixed defect  
- `3` → Reversible defect
""")


