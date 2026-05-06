import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import json
import warnings
warnings.filterwarnings('ignore')

# Page config
st.set_page_config(page_title="AI Health Predictor Pro", layout="wide")

# Initialize session state
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
if "username" not in st.session_state:
    st.session_state.username = ""
if "users" not in st.session_state:
    st.session_state.users = {"admin": "password123", "user1": "pass123", "patient": "health123"}
if "patient_history" not in st.session_state:
    st.session_state.patient_history = {}

# Custom CSS
st.markdown("""
<style>
.main-header {font-size: 3rem; color: #1f77b4;}
.auth-card {background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
            padding: 2rem; border-radius: 15px; margin: 1rem;}
.metric-card {background: #f0f2f6; padding: 1rem; border-radius: 10px; margin: 0.5rem 0;}
</style>
""", unsafe_allow_html=True)

def login_page():
    st.markdown('<div class="auth-card"><h1 style="color:white; text-align:center;">🔐 Health Portal Pro</h1></div>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 3, 1])
    with col2:
        st.markdown("### 🚀 Welcome to AI Health Predictor **PRO**")
        st.markdown("*Advanced analytics + patient history + PDF reports*")
        
        tab1, tab2 = st.tabs(["🔑 Login", "➕ Sign Up"])
        
        with tab1:
            username = st.text_input("👤 Username")
            password = st.text_input("🔒 Password", type="password")
            
            if st.button("🚀 Login", type="primary", use_container_width=True):
                if username in st.session_state.users and st.session_state.users[username] == password:
                    st.session_state.authenticated = True
                    st.session_state.username = username
                    st.success(f"✅ Welcome back, {username}!")
                    st.rerun()
                else:
                    st.error("❌ Invalid credentials")
            
            st.info("**Demo:** admin/password123")
        
        with tab2:
            new_username = st.text_input("👤 New Username")
            new_password = st.text_input("🔒 New Password", type="password")
            confirm_password = st.text_input("🔐 Confirm Password", type="password")
            
            if st.button("✅ Create Account", use_container_width=True):
                if new_username and new_password == confirm_password and new_password:
                    if new_username not in st.session_state.users:
                        st.session_state.users[new_username] = new_password
                        st.session_state.patient_history[new_username] = []
                        st.success("🎉 Account created!")
                        st.rerun()
                    else:
                        st.error("❌ Username exists")

def save_patient_history(username, data):
    if username not in st.session_state.patient_history:
        st.session_state.patient_history[username] = []
    st.session_state.patient_history[username].append({
        'date': datetime.now().strftime('%Y-%m-%d %H:%M'),
        'age': data['age'],
        'bmi': data['bmi'],
        'glucose': data['glucose'],
        'bp': f"{data['bp_systolic']}/{data['bp_diastolic']}",
        'risks': data['risks']
    })

def main_app():
    st.markdown('<h1 class="main-header">🤖 AI Healthcare Predictor **PRO**</h1>', unsafe_allow_html=True)
    
    # Header with new features
    col1, col2, col3, col4 = st.columns([1, 2, 1, 1])
    with col2:
        st.markdown(f"👤 **{st.session_state.username}** | 📅 {datetime.now().strftime('%Y-%m-%d')}")
    with col3:
        st.metric("🔍 Scans", len(st.session_state.patient_history.get(st.session_state.username, [])))
    with col4:
        if st.button("🚪 Logout"):
            st.rerun()
    
    # Sidebar
    with st.sidebar:
        st.header("📊 Patient Data")
        age = st.slider("Age", 18, 80, 35)
        bmi = st.number_input("BMI", 15.0, 40.0, 25.0, 0.1)
        glucose = st.number_input("Glucose (mg/dL)", 70, 300, 120)
        bp_systolic = st.number_input("BP Systolic", 90, 200, 120)
        bp_diastolic = st.number_input("BP Diastolic", 60, 120, 80)
        
        symptoms = st.multiselect("Symptoms", 
            ['fever', 'cough', 'fatigue', 'chest_pain', 'shortness_breath', 'headache'])
        
        exercise_hours = st.slider("Weekly Exercise (hours)", 0, 20, 5)
        protein_intake = st.slider("Daily Protein (g)", 0, 200, 100)
    
    # **NEW FEATURE 1: Fitness Tracker**
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        st.header("💪 Fitness Tracker")
        weight = st.number_input("Weight (kg)", 40.0, 150.0, 70.0)
        goal_weight = st.number_input("Goal Weight (kg)", 40.0, 150.0, 65.0)
        
        if weight > goal_weight:
            days_to_goal = int((weight - goal_weight) * 7 * 7700 / 500)  # 500 cal deficit/day
            st.success(f"✅ Reach goal in ~{days_to_goal} days")
        else:
            st.info("🎉 Goal weight achieved!")
    
    # **NEW FEATURE 2: ML Models**
    @st.cache_data
    def create_mock_models():
        np.random.seed(42)
        X_train = np.random.rand(1000, 8)
        y_heart = np.random.randint(0, 2, 1000)
        y_diabetes = np.random.randint(0, 2, 1000)
        y_covid = np.random.randint(0, 2, 1000)
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_train)
        
        models = {}
        for name, y in zip(['heart', 'diabetes', 'covid'], [y_heart, y_diabetes, y_covid]):
            models[name] = RandomForestClassifier(n_estimators=50, random_state=42)
            models[name].fit(X_scaled, y)
        return models, scaler
    
    models, scaler = create_mock_models()
    
    def predict_risks(inputs):
        input_scaled = scaler.transform([inputs])
        return {
            'heart': models['heart'].predict_proba(input_scaled)[0][1] * 100,
            'diabetes': models['diabetes'].predict_proba(input_scaled)[0][1] * 100,
            'covid': models['covid'].predict_proba(input_scaled)[0][1] * 100
        }
    
    # Main Analysis
    col1, col2 = st.columns(2)
    with col1:
        st.header("📈 Quick Metrics")
        bmi_status = "✅ Normal" if 18.5 <= bmi <= 24.9 else "⚠️ Risk"
        st.metric("BMI", f"{bmi:.1f}", bmi_status)
        
        bp_status = "✅ Normal" if bp_systolic < 120 else "🚨 High"
        st.metric("BP", f"{bp_systolic}/{bp_diastolic}", bp_status)
    
    with col2:
        if st.button("🔮 **ANALYZE RISKS**", type="primary", use_container_width=True):
            symptom_count = len(symptoms)
            inputs = [age, bmi, glucose, bp_systolic, bp_diastolic, symptom_count, exercise_hours, protein_intake]
            risks = predict_risks(inputs)
            
            # **NEW FEATURE 3: Emergency Alerts**
            if risks['heart'] > 70 or bp_systolic > 180:
                st.error("🚨 **EMERGENCY** - Seek immediate medical attention!")
            
            # Risk Gauges
            fig = go.Figure()
            for i, (name, risk, color) in enumerate([
                ('Heart', risks['heart'], 'red'),
                ('Diabetes', risks['diabetes'], 'orange'),
                ('COVID', risks['covid'], 'blue')
            ]):
                row, col = divmod(i, 2)
                fig.add_trace(go.Indicator(
                    mode="gauge+number", value=risk,
                    domain={'x': [col*0.5, (col+1)*0.5], 'y': [1-row*0.5, (2-row)*0.5]},
                    title={'text': name}, gauge={'bar': {'color': color}}
                ))
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Save history
            save_patient_history(st.session_state.username, {
                'age': age, 'bmi': bmi, 'glucose': glucose,
                'bp_systolic': bp_systolic, 'bp_diastolic': bp_diastolic, 'risks': risks
            })
    
    # **NEW FEATURE 4: Patient History**
    st.markdown("---")
    if st.session_state.patient_history.get(st.session_state.username):
        st.header("📋 Patient History")
        history_df = pd.DataFrame(st.session_state.patient_history[st.session_state.username])
        st.dataframe(history_df.tail(10), use_container_width=True)
        
        # **NEW FEATURE 5: Real-time Trends**
        fig_trend = px.line(history_df, x='date', y=['risks.heart', 'risks.diabetes', 'risks.covid'],
                           title="Risk Trends Over Time")
        st.plotly_chart(fig_trend, use_container_width=True)
        
        # PDF Report
        col_pdf1, col_pdf2 = st.columns([3,1])
        with col_pdf1:
            st.info("📄 Download full health report")
        with col_pdf2:
            st.download_button(
                "📥 PDF Report",
                data="Sample PDF Report\n\nGenerated: " + datetime.now().strftime('%Y-%m-%d %H:%M'),
                file_name=f"health_report_{st.session_state.username}.pdf",
                mime="application/pdf"
            )
    
    # Chatbot
    st.markdown("---")
    st.header("💬 AI Assistant")
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    if prompt := st.chat_input("Ask about health..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        response = "Stay healthy! 💪"
        with st.chat_message("assistant"):
            st.markdown(response)
        st.session_state.messages.append({"role": "assistant", "content": response})

# Run
if not st.session_state.authenticated:
    login_page()
else:
    main_app()
