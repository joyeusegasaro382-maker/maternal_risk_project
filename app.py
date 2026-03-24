import streamlit as st
import joblib
import numpy as np

st.set_page_config(page_title="Maternal Risk Predictor", page_icon="🤰")

st.title("🤰 Maternal Health Risk Predictor")
st.markdown("### AI-Powered Decision Support for Maternal Care")

# Load model
model = joblib.load('model.pkl')
encoder = joblib.load('encoder.pkl')

# Input fields
col1, col2 = st.columns(2)

with col1:
    st.markdown("**Blood Pressure**")
    systolic = st.number_input("Systolic BP (mmHg)", 80, 200, 110)
    diastolic = st.number_input("Diastolic BP (mmHg)", 50, 130, 70)
    age = st.number_input("Age (years)", 15, 50, 25)

with col2:
    st.markdown("**Other Vitals**")
    sugar = st.number_input("Blood Sugar (mg/dL)", 50.0, 200.0, 85.0)
    temp = st.number_input("Body Temperature (°F)", 96.0, 104.0, 98.6)
    hr = st.number_input("Heart Rate (bpm)", 50, 150, 80)

st.markdown("---")

# Predict button
if st.button("🔍 Predict Risk Level", type="primary"):
    input_data = np.array([[age, systolic, diastolic, sugar, temp, hr]])
    pred = model.predict(input_data)[0]
    risk = encoder.inverse_transform([pred])[0]
    proba = model.predict_proba(input_data)[0]
    
    st.markdown("---")
    st.subheader("📋 Results")
    
    # ============================================
    # HIGH RISK
    # ============================================
    if risk == "high risk":
        st.error("⚠️ RISK LEVEL: HIGH ⚠️")
        
        st.markdown("""
        ### 🚨 IMMEDIATE ACTIONS:
        - **Refer to hospital immediately**
        - **Do not wait or delay**
        - **Patient should not be left alone**
        - **Call emergency services if needed**
        
        ### ⚠️ DANGER SIGNS TO WATCH FOR:
        - Severe headache
        - Blurred vision or seeing spots
        - Severe abdominal pain
        - Difficulty breathing
        - Vaginal bleeding
        - Decreased fetal movement
        """)
        
        with st.expander("📋 Detailed Recommendations"):
            st.markdown("""
            **What to do immediately:**
            1. Call the nearest hospital and inform them you are bringing a high-risk patient
            2. Transport the patient safely to the hospital
            3. Keep the patient calm and lying on left side
            4. Do not give any medication without doctor's order
            5. Bring all prenatal records to the hospital
            
            **What to avoid:**
            - Do not delay transport
            - Do not let the patient eat heavy meals
            - Do not give traditional medicine
            - Do not ignore any symptoms
            """)
    
    # ============================================
    # MID RISK
    # ============================================
    elif risk == "mid risk":
        st.warning("⚠️ RISK LEVEL: MODERATE ⚠️")
        
        st.markdown("""
        ### 📋 RECOMMENDED ACTIONS:
        - **Schedule follow-up appointment within 1 week**
        - **Monitor blood pressure daily at home**
        - **Reduce salt intake**
        - **Drink plenty of water**
        
        ### 👀 WARNING SIGNS TO MONITOR:
        - Blood pressure above 140/90
        - Persistent headache
        - Swelling in hands, feet, or face
        - Blurred vision
        - Blood sugar above 120 mg/dL
        """)
        
        with st.expander("📋 Detailed Recommendations"):
            st.markdown("""
            **What to do this week:**
            1. Visit the health center within 7 days for re-evaluation
            2. Check blood pressure every morning and evening
            3. Keep a log of your readings
            4. Reduce salt in your cooking
            5. Drink at least 2 liters of water daily
            6. Do light exercise like walking for 20-30 minutes daily
            
            **When to go to hospital immediately:**
            - Blood pressure rises above 140/90
            - You experience severe headache
            - You notice vision changes
            - You have difficulty breathing
            - You feel the baby moving less than usual
            """)
    
    # ============================================
    # LOW RISK
    # ============================================
    else:
        st.success("✅ RISK LEVEL: LOW ✅")
        
        st.markdown("""
        ### ✅ RECOMMENDED ACTIONS:
        - **Continue routine antenatal care**
        - **Attend regular check-ups every 4 weeks**
        - **Eat a balanced, healthy diet**
        - **Stay physically active with light exercise**
        - **Drink plenty of water**
        
        ### 📋 HEALTHY PREGNANCY TIPS:
        - Take prenatal vitamins as prescribed
        - Get enough rest (at least 8 hours of sleep)
        - Eat fruits, vegetables, and whole grains
        - Avoid alcohol, tobacco, and smoking
        """)
        
        with st.expander("📋 Detailed Recommendations"):
            st.markdown("""
            **For a healthy pregnancy:**
            
            **Nutrition:**
            - Eat small, frequent meals throughout the day
            - Include iron-rich foods: beans, spinach, lean meat
            - Eat fruits and vegetables daily
            - Drink milk or eat dairy products for calcium
            
            **Exercise:**
            - Walk for 20-30 minutes daily
            - Do gentle stretching exercises
            - Avoid heavy lifting or strenuous activities
            
            **Rest:**
            - Sleep on your left side to improve blood flow
            - Take short breaks during the day
            - Avoid standing for long periods
            
            **Next Steps:**
            - Schedule your next antenatal visit in 4 weeks
            - Keep all your scheduled appointments
            - Contact your healthcare provider if you have any concerns
            """)
    
    # ============================================
    # Confidence Score
    # ============================================
    st.markdown("---")
    st.subheader("📊 Confidence Score")
    
    confidence = max(proba) * 100
    st.progress(confidence / 100)
    st.write(f"**Model confidence:** {confidence:.1f}%")
    
    # Show all confidence levels
    st.markdown("**Risk breakdown:**")
    for i, level in enumerate(['Low Risk', 'Moderate Risk', 'High Risk']):
        percent = proba[i] * 100
        if i == pred:
            st.markdown(f"- ✅ **{level}**: {percent:.1f}%")
        else:
            st.markdown(f"- {level}: {percent:.1f}%")
    
    # ============================================
    # Patient Vitals Summary
    # ============================================
    st.markdown("---")
    st.subheader("📋 Patient Vitals Summary")
    
    summary = {
        'Vital Sign': ['Age', 'Systolic BP', 'Diastolic BP', 'Blood Sugar', 'Temperature', 'Heart Rate'],
        'Value': [age, systolic, diastolic, sugar, temp, hr],
        'Unit': ['years', 'mmHg', 'mmHg', 'mg/dL', '°F', 'bpm'],
        'Normal Range': ['15-45', '90-120', '60-80', '70-100', '97.7-99.5', '60-100']
    }
    
    st.dataframe(summary, use_container_width=True, hide_index=True)
    
    # ============================================
    # Emergency Contact
    # ============================================
    st.markdown("---")
    st.info("""
    **📞 Emergency Contacts:**
    
    - **Ambulance / Emergency Services:** 114
    - **Nearest Hospital:** [Insert hospital name and number]
    - **Your Healthcare Provider:** [Insert contact]
    
    **⚠️ Remember:**
    If you experience any unusual symptoms, do not delay seeking medical care.
    """)

st.markdown("---")
st.caption("⚠️ This tool is for decision support only. Always consult with a qualified healthcare provider for clinical decisions.")