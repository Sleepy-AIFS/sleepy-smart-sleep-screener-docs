import streamlit as st
import pandas as pd
import os
import psycopg2

# Configuration de la page
st.set_page_config(page_title="Sleepy Dashboard", layout="wide")

# Configuration RDS
RDS_HOST = "sleepy-db.cpgee68s4yng.eu-north-1.rds.amazonaws.com"
RDS_PORT = 5432
RDS_DBNAME = "sleepy"
RDS_USER = "postgres"
RDS_PASSWORD = os.environ.get("RDS_PASSWORD")

query = """
SELECT *
FROM sleepy_gold.sleep_health;
"""

# Chargement des données
@st.cache_data
def load_data():
    if not RDS_PASSWORD:
        raise ValueError("RDS_PASSWORD environment variable is missing.")

    with psycopg2.connect(
        host=RDS_HOST,
        port=RDS_PORT,
        dbname=RDS_DBNAME,
        user=RDS_USER,
        password=RDS_PASSWORD,
        connect_timeout=10
    ) as conn:
        df = pd.read_sql_query(query, conn)

    return df

# Affichage
try:
    df = load_data()
    st.success("Connected to RDS PostgreSQL.")

    st.title("Sleepy Dashboard")
    st.dataframe(df)

except Exception as e:
    st.error(f"Database connection error: {e}")
