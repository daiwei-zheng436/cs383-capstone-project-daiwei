import streamlit as st
import joblib
import pandas as pd

# Load your trained model
model = joblib.load("model.joblib")

# Rule codes the model saw in training (0 = account type, 1 = borough, 2 = rule code)
encoder = model.named_steps["prep"].named_transformers_["cat"]
rule_opts = list(encoder.categories_[2])

st.title("My Capstone: [Early Settlement for Violation Issued]")
st.write("Enter values below to get a prediction from my trained model.")

# feature inputs

account = st.selectbox("Account type", ["Unlicensed", "CL2 - Exempt", "License", "CL1", "CL2 - Broker", "OTHER"])
borough = st.selectbox("Borough of violation", ["MANHATTAN", "BROOKLYN", "BRONX", "QUEENS", "STATEN ISLAND", "UNKNOWN", "OTHER"])
rule = st.selectbox("Rule code", rule_opts)
max_fine = st.number_input("Maximum fine ($)", min_value=0.0, value=0.0, step=50.0)
counts = st.number_input("Number of counts", min_value=1, value=1, step=1)
# -------------------------------------------------

if st.button("Predict"):
    input_df = pd.DataFrame([{
            "ACCOUNT TYPE": account,
            "BOROUGH OF VIOLATION": borough,
            "MAXIMUM FINE": max_fine,
            "RULE CODE": rule,
            "NUMBER OF COUNTS": counts
         }])

    prob = model.predict_proba(input_df)[0, 1]
    st.metric("Probability of early settlement", f"{prob:.0%}")
    if prob >= 0.5:
        st.success("Likely to settle early")
    else:
        st.warning("Unlikely to settle early")