import streamlit as st
import pandas as pd
import joblib
import numpy as np

st.set_page_config(page_title="Jamboree Predictor", layout="wide")
@st.cache_resource
def load_model():
    return joblib.load('jamboree_model.pkl')

model = load_model()


st.title("🎓 Jamboree Admission Predictor")
st.write("Enter your stats to see your estimated probability of getting in!")

# We use columns to keep the form from looking too long
col1, col2 = st.columns(2)

with col1:
    gre = st.number_input("GRE Score (out of 340)", 290, 340, 316) # 316 is your mean [cite: 48]
    toefl = st.number_input("TOEFL Score (out of 120)", 92, 120, 107) # 107 is your mean [cite: 48]
    uni_rating = st.select_slider("University Rating", options=[1, 2, 3, 4, 5], value=3)

with col2:
    cgpa = st.number_input("CGPA (out of 10)", 0.0, 10.0, 8.5, step=0.01)
    sop = st.slider("SOP Strength", 1.0, 5.0, 3.5, 0.5)
    lor = st.slider("LOR Strength", 1.0, 5.0, 3.5, 0.5)

research = st.radio("Do you have Research Experience?", ["No", "Yes"])
research_val = 1 if research == "Yes" else 0




    # The order MUST match your training data: GRE, TOEFL, Rating, SOP, LOR, CGPA, Research 
input_data = np.array([[gre, toefl, uni_rating, sop, lor, cgpa, research_val]])
prediction = model.predict(input_data)[0]
probability = max(0, min(1, prediction)) * 100

# Now the button just handles the "Display"
if st.button("Predict My Chance"):
    st.markdown("---")
    st.header(f"Result: **{probability:.2f}%** Chance")
    st.info(f"**Insight:** Your CGPA is the strongest factor here. A small boost there makes the biggest impact!")

# --- 4. THE WHAT-IF OPTIMIZER ---
st.markdown("---")
st.subheader("Admission Booster (What-If Analysis)")

with st.expander("See how much your score changes with a CGPA boost"):
    st.write("Since CGPA is your strongest driver, let's see what happens if you improve it.")
    
    # Moving this slider triggers a rerun, but 'probability' is safely defined above!
    cgpa_boost = st.select_slider("Hypothetical CGPA Increase:", options=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    
    new_cgpa = min(10.0, cgpa + cgpa_boost)
    hypo_input = np.array([[gre, toefl, uni_rating, sop, lor, new_cgpa, research_val]])
    
    hypo_prediction = model.predict(hypo_input)[0]
    hypo_chance = max(0, min(1, hypo_prediction)) * 100
    
    # This line is now safe! 
    impact = hypo_chance - probability 
    
    st.metric(label=f"New Chance (at {new_cgpa:.2f} CGPA)", 
              value=f"{hypo_chance:.2f}%", 
              delta=f"+{impact:.2f}% improvement")

    st.write(f"**Insight:** This {cgpa_boost} boost in CGPA accounts for a **{impact:.2f}%** total increase in your probability.")