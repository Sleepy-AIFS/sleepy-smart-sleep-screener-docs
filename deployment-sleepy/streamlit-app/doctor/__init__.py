import os
import requests
import streamlit as st
import pandas as pd

from datetime import datetime


# =====================================================
# CONFIGURATION
# =====================================================

API_URL = os.getenv(
    "FASTAPI_URL",
    "http://fastapi:7860"
).rstrip("/")

TIMEOUT = 15


# =====================================================
# API CLIENT
# =====================================================

def api_request(method, endpoint, token=None, data=None):

    headers = {
        "Content-Type": "application/json"
    }

    if token:
        headers["Authorization"] = f"Bearer {token}"

    try:
        response = requests.request(
            method=method,
            url=f"{API_URL}{endpoint}",
            headers=headers,
            json=data,
            timeout=TIMEOUT
        )

        if response.status_code == 401:
            st.session_state.pop("doctor_token", None)
            st.session_state.pop("doctor_info", None)
            st.session_state["doctor_authenticated"] = False
            st.error("Session expirée. Veuillez vous reconnecter.")
            st.rerun()

        response.raise_for_status()

        if response.status_code == 204:
            return {}

        return response.json()

    except requests.exceptions.ConnectionError:
        st.error("Impossible de contacter le serveur FastAPI.")
        return None

    except requests.exceptions.Timeout:
        st.error("Le serveur FastAPI ne répond pas.")
        return None

    except requests.exceptions.HTTPError as error:
        if error.response is not None:
            try:
                message = error.response.json().get(
                    "detail",
                    "Erreur API"
                )
            except ValueError:
                message = "Erreur API"

            st.error(f"Erreur : {message}")

        return None

    except requests.exceptions.RequestException:
        st.error("Une erreur de communication est survenue.")
        return None


# =====================================================
# AUTHENTIFICATION
# =====================================================

def doctor_login():

    st.title("🩺 SLEEPY")
    st.subheader("Connexion médecin")

    with st.form("doctor_login_form"):

        email = st.text_input(
            "Adresse email",
            placeholder="medecin@exemple.fr"
        )

        password = st.text_input(
            "Mot de passe",
            type="password"
        )

        submitted = st.form_submit_button(
            "Se connecter",
            use_container_width=True
        )

    if submitted:

        if not email.strip() or not password:
            st.warning("Veuillez remplir tous les champs.")
            return

        result = api_request(
            "POST",
            "/auth/practitioner/login",
            data={
                "email": email.strip(),
                "password": password
            }
        )

        if result:

            token = result.get("access_token")
            doctor = result.get("practitioner")

            if not token or not doctor:
                st.error("Réponse d'authentification invalide.")
                return

            st.session_state["doctor_token"] = token
            st.session_state["doctor_info"] = doctor
            st.session_state["doctor_authenticated"] = True

            st.rerun()


# =====================================================
# RECUPERATION DES PATIENTS
# =====================================================

def get_patients():

    token = st.session_state.get("doctor_token")

    return api_request(
        "GET",
        "/practitioners/me/patients",
        token=token
    )


# =====================================================
# RECUPERATION DES INTERACTIONS
# =====================================================

def get_patient_interactions(patient_id):

    token = st.session_state.get("doctor_token")

    return api_request(
        "GET",
        f"/patients/{patient_id}/interactions",
        token=token
    )


# =====================================================
# RECUPERATION DES INVITATIONS
# =====================================================

def get_invitations():

    token = st.session_state.get("doctor_token")

    return api_request(
        "GET",
        "/practitioners/me/invitations",
        token=token
    )


# =====================================================
# TABLEAU DE BORD
# =====================================================

def show_dashboard():

    doctor = st.session_state["doctor_info"]

    st.title("📊 Tableau de bord")

    st.write(
        f"Bienvenue Dr {doctor.get('full_name', '')}"
    )

    patients = get_patients()

    if patients is None:
        return

    if isinstance(patients, dict):
        patients = patients.get("patients", [])

    if not isinstance(patients, list):
        st.error("Format des patients invalide.")
        return

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Nombre de patients", len(patients))

    with col2:
        st.metric(
            "Patients avec dossier",
            sum(1 for p in patients if p.get("id") is not None)
        )

    st.divider()

    st.subheader("👥 Mes patients")

    if not patients:
        st.info("Aucun patient associé à votre compte.")
        return

    df = pd.DataFrame(patients)

    columns = [
        col for col in [
            "id",
            "patient_reference",
            "email",
            "created_at"
        ]
        if col in df.columns
    ]

    st.dataframe(
        df[columns],
        use_container_width=True,
        hide_index=True
    )


# =====================================================
# DOSSIERS PATIENTS
# =====================================================

def show_patient_records():

    st.title("📁 Dossiers patients")

    patients = get_patients()

    if patients is None:
        return

    if isinstance(patients, dict):
        patients = patients.get("patients", [])

    if not patients:
        st.info("Aucun patient disponible.")
        return

    patient_options = {
        f"{p.get('patient_reference', 'Patient')} - "
        f"{p.get('email', '')}": p["id"]
        for p in patients
    }

    selected_patient = st.selectbox(
        "Sélectionner un patient",
        list(patient_options.keys())
    )

    patient_id = patient_options[selected_patient]

    if st.button("Consulter le dossier"):

        interactions = get_patient_interactions(patient_id)

        if interactions is None:
            return

        if isinstance(interactions, dict):
            interactions = interactions.get("interactions", [])

        st.session_state["selected_interactions"] = interactions
        st.session_state["selected_patient_name"] = selected_patient

    interactions = st.session_state.get(
        "selected_interactions"
    )

    if interactions is not None:

        st.subheader(
            st.session_state.get("selected_patient_name", "Dossier")
        )

        if not interactions:
            st.info("Aucune interaction enregistrée.")
            return

        for interaction in interactions:

            with st.expander(
                f"Interaction du {interaction.get('created_at', 'Date inconnue')}"
            ):

                st.write("**Prédiction :**")
                st.write(
                    interaction.get("prediction", "Non disponible")
                )

                st.write("**Confiance du modèle :**")

                confidence = interaction.get("confidence")

                if confidence is not None:
                    st.write(f"{confidence * 100:.2f} %")

                st.write("**Questionnaire :**")

                st.json(
                    interaction.get("questionnaire") or {}
                )

                st.write("**Réponse de l'assistant :**")

                st.write(
                    interaction.get("llm_answer") or "Aucune réponse"
                )


# =====================================================
# INVITATIONS
# =====================================================

def show_invitations():

    st.title("✉️ Invitations")

    invitations = get_invitations()

    if invitations is None:
        return

    if isinstance(invitations, dict):
        invitations = invitations.get("invitations", [])

    if not invitations:
        st.info("Aucune invitation disponible.")
        return

    df = pd.DataFrame(invitations)

    columns = [
        col for col in [
            "id",
            "patient_id",
            "expires_at",
            "used_at",
            "revoked_at",
            "email_sent_at",
            "created_at"
        ]
        if col in df.columns
    ]

    st.dataframe(
        df[columns],
        use_container_width=True,
        hide_index=True
    )


# =====================================================
# ESPACE MEDECIN
# =====================================================

def show_doctor_page():

    if not st.session_state.get(
        "doctor_authenticated", False
    ):

        doctor_login()
        return

    doctor = st.session_state["doctor_info"]

    st.sidebar.title("🩺 SLEEPY")

    st.sidebar.write(
        f"Dr {doctor.get('full_name', '')}"
    )

    page = st.sidebar.radio(
        "Navigation",
        [
            "Tableau de bord",
            "Dossiers patients",
            "Invitations"
        ]
    )

    st.sidebar.divider()

    if st.sidebar.button("Déconnexion", use_container_width=True):

        st.session_state.pop("doctor_token", None)
        st.session_state.pop("doctor_info", None)
        st.session_state["doctor_authenticated"] = False

        st.rerun()

    if page == "Tableau de bord":
        show_dashboard()

    elif page == "Dossiers patients":
        show_patient_records()

    elif page == "Invitations":
        show_invitations()
