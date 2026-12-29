import streamlit as st

from patient import show_patient_page
from doctor import show_doctor_page

st.set_page_config(
    page_title="SLEEPY",
    page_icon="🛌",
    layout="wide"
)

st.title("🛌 SLEEPY")

role = st.sidebar.selectbox(
    "Choisir votre espace",
    ["Accueil", "Patient", "Médecin"]
)

if role == "Patient":
    show_patient_page()

elif role == "Médecin":
    show_doctor_page()

else:
    st.write("Bienvenue sur SLEEPY. Choisir espace medecin ou client")