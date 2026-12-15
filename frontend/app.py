import os

import requests
import streamlit as st

def get_backend_url():
    try:
        if "BACKEND_URL" in st.secrets:
            return st.secrets["BACKEND_URL"]
    except Exception:
        pass
    return os.getenv("BACKEND_URL", "http://localhost:7860/predict")

BACKEND_URL = get_backend_url()

st.set_page_config(page_title="ExtraaLearn Lead Conversion", page_icon="🎓")
st.title("ExtraaLearn: Lead Conversion Predictor")
st.write("Enter a lead's details to estimate how likely they are to become a paid customer.")

YES_NO = ["No", "Yes"]

with st.form("lead_form"):
    left, right = st.columns(2)
    with left:
        age = st.number_input("Age", min_value=18, max_value=100, value=35)
        current_occupation = st.selectbox("Current occupation", ["Professional", "Unemployed", "Student"])
        first_interaction = st.selectbox("First interaction", ["Website", "Mobile App"])
        profile_completed = st.selectbox("Profile completed", ["Low", "Medium", "High"], index=2)
        last_activity = st.selectbox("Last activity", ["Email Activity", "Phone Activity", "Website Activity"])
    with right:
        website_visits = st.number_input("Website visits", min_value=0, max_value=100, value=3)
        time_spent = st.number_input("Time spent on website (seconds)", min_value=0, max_value=20000, value=500)
        page_views = st.number_input("Page views per visit", min_value=0.0, max_value=50.0, value=3.0, step=0.1)
        print_media_type1 = st.selectbox("Saw newspaper ad?", YES_NO)
        print_media_type2 = st.selectbox("Saw magazine ad?", YES_NO)
        digital_media = st.selectbox("Saw digital ad?", YES_NO)
        educational_channels = st.selectbox("Heard via education channels?", YES_NO)
        referral = st.selectbox("Came by referral?", YES_NO)
    submitted = st.form_submit_button("Predict conversion")

if submitted:
    payload = {
        "age": age,
        "current_occupation": current_occupation,
        "first_interaction": first_interaction,
        "profile_completed": profile_completed,
        "website_visits": website_visits,
        "time_spent_on_website": time_spent,
        "page_views_per_visit": page_views,
        "last_activity": last_activity,
        "print_media_type1": print_media_type1,
        "print_media_type2": print_media_type2,
        "digital_media": digital_media,
        "educational_channels": educational_channels,
        "referral": referral,
    }
    try:
        resp = requests.post(BACKEND_URL, json=payload, timeout=15)
        body = resp.json()
        if resp.status_code != 200:
            st.error(f"The API rejected the input: {body.get('details', body.get('error'))}")
        else:
            st.metric("Conversion probability", f"{body['conversion_probability']:.1%}")
            if body["converted"] == 1:
                st.success("Likely to convert: prioritise this lead for a call.")
            else:
                st.info("Less likely to convert: nurture through email and brochures.")
    except (requests.RequestException, ValueError) as exc:
        st.error(f"Could not get a prediction from {BACKEND_URL}: {exc}")
