
import streamlit as st
import pandas as pd

def show_patient_page():

    st.title("🛌 SLEEPY - Espace Patient")

    st.subheader("Informations personnelles")

    # Identité du patient
    nom = st.text_input("Nom")
    prenom = st.text_input("Prénom")
    age = st.number_input("Âge", min_value=1, max_value=120, value=25)
    sexe = st.selectbox("Sexe", ["Homme", "Femme"])

    st.divider()

    st.subheader("Questionnaire sur le sommeil")

    sleep_duration = st.number_input(
        "Durée de sommeil (heures)",
        min_value=0.0,
        max_value=24.0,
        value=7.0
    )

    sleep_quality = st.slider(
        "Qualité du sommeil",
        min_value=1,
        max_value=10,
        value=5
    )

    stress_level = st.slider(
        "Niveau de stress",
        min_value=1,
        max_value=10,
        value=5
    )

    physical_activity = st.number_input(
        "Activité physique (minutes par jour)",
        min_value=0,
        max_value=1440,
        value=30
    )

    st.divider()

    if st.button("Enregistrer mes réponses"):

        if not nom.strip() or not prenom.strip():
            st.error("Veuillez renseigner votre nom et prénom.")

        else:
            patient_data = {
                "nom": nom,
                "prenom": prenom,
                "age": age,
                "sexe": sexe,
                "sleep_duration": sleep_duration,
                "sleep_quality": sleep_quality,
                "stress_level": stress_level,
                "physical_activity": physical_activity
            }

            st.session_state["patient_data"] = patient_data

            st.success("Questionnaire enregistré en session.")
            st.json(patient_data)
