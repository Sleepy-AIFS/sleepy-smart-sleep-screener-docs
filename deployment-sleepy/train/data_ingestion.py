import boto3
import requests
import os
import io
import pyreadstat
import gzip
import traceback
import json
import psycopg2
import pyarrow
import sqlalchemy 
import s3fs
import warnings
import pandas as pd

from sqlalchemy import create_engine
from sqlalchemy.engine import URL

from urllib.parse import urlparse
from pathlib import Path
from botocore.exceptions import ClientError
from dotenv import load_dotenv
from getpass import getpass

warnings.filterwarnings("ignore")


# 1. Chargergement des variables d'environnement 
for _dir in (Path.cwd(), *Path.cwd().parents):
    _env_path = _dir / ".env"
    if _env_path.is_file():
        load_dotenv(_env_path)
        break
else:
    load_dotenv()

if not os.environ.get("AWS_ACCESS_KEY_ID") or not os.environ.get("AWS_SECRET_ACCESS_KEY"):
    raise RuntimeError(
        "Missing AWS_ACCESS_KEY_ID or AWS_SECRET_ACCESS_KEY. "
        "Add a .env file at the repo root, or export both variables in your shell, then re-run this cell."
    )

RDS_HOST = os.environ.get("RDS_HOST")
RDS_PORT = os.environ.get("RDS_PORT")
RDS_DBNAME = os.environ.get("RDS_DBNAME")
RDS_USER = os.environ.get("RDS_USER")
RDS_PASSWORD = os.environ.get("RDS_PASSWORD")

# 2. Connection au service S3 de AWS
session = boto3.Session(
    aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
    aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
    region_name=os.environ.get("AWS_DEFAULT_REGION", "eu-north-1"),
)

client = session.client("s3")

response = client.list_buckets()
[b["Name"] for b in response["Buckets"]]

bucket = response["Buckets"][-1]["Name"]


# 3. Chargement des fichiers NHANES en format xpt d'origine dans la raw de S3
urls = [
    "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_SLQ.xpt",
    "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_DEMO.xpt",
    "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_BMX.xpt",
    "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_DPQ.xpt",
    #"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/SLQ_L.xpt",
    #"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/DEMO_L.xpt",
    # "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/BMX_L.xpt",
    # "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/DPQ_L.xpt",

]

for url in urls:
    filename = os.path.basename(urlparse(url).path)

    if "SLQ" in filename:
        folder = "sleep_disorder"
    elif "DEMO" in filename:
        folder = "demographics"
    elif "BMX" in filename:
        folder = "body_measures"
    elif "DPQ" in filename:
        folder = "mental_health"
    else:
        raise ValueError(f"Unrecognized file: {filename}")

    key = f"raw/nhanes/{folder}/{filename}"

    try:
        client.head_object(Bucket=bucket, Key=key)
        continue
    except ClientError as e:
        if e.response["Error"]["Code"] not in {"404", "NoSuchKey"}:
            raise

    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        client.upload_fileobj(response.raw, bucket, key)

# 4. Chargement des fichiers NHANES en format parquet d'origine dans la silver de S3

files = [
    ("sleep_disorder", "P_SLQ"),
    ("demographics", "P_DEMO"),
    ("body_measures", "P_BMX"),
    ("mental_health", "P_DPQ")
]

success = []
skipped = []
errors = []

for folder, filename in files:

    raw_key = f"raw/nhanes/{folder}/{filename}.xpt"
    silver_key = f"silver/nhanes/{folder}/{filename}.parquet"

    try:
        # 1. Check if Parquet already exists in Silver
        try:
            client.head_object(
                Bucket=bucket,
                Key=silver_key
            )

            skipped.append(filename)
            continue

        except client.exceptions.ClientError as e:
            if e.response["Error"]["Code"] not in ["404", "NoSuchKey"]:
                raise

        # 2. Download XPT from Raw
        response = client.get_object(
            Bucket=bucket,
            Key=raw_key
        )

        xpt_data = response["Body"].read()

        # 3. Decompress if GZIP
        if xpt_data[:2] == b"\x1f\x8b":
            xpt_data = gzip.decompress(xpt_data)


        # 4. Read XPT
        df = pd.read_sas(
            io.BytesIO(xpt_data),
            format="xport"
        )

        # 5. Standardize column names
        df.columns = df.columns.str.upper().str.strip()

        # 6. Convert to Parquet
        parquet_buffer = io.BytesIO()

        df.to_parquet(
            parquet_buffer,
            engine="pyarrow",
            index=False
        )

        parquet_buffer.seek(0)

        # 7. Upload to Silver
        client.upload_fileobj(
            parquet_buffer,
            bucket,
            silver_key
        )

        success.append(filename)

    except Exception as e:
        errors.append((filename, str(e)))


# Chargement des fichier S3 vers RDS

df_bmx = pd.read_parquet("s3://nhanes-sleepy-datalake/silver/nhanes/body_measures/P_BMX.parquet")
df_demo = pd.read_parquet("s3://nhanes-sleepy-datalake/silver/nhanes/demographics/P_DEMO.parquet")
df_dpq = pd.read_parquet("s3://nhanes-sleepy-datalake/silver/nhanes/mental_health/P_DPQ.parquet")
df_slq = pd.read_parquet("s3://nhanes-sleepy-datalake/silver/nhanes/sleep_disorder/P_SLQ.parquet")

df_demo["NOM_FICHIER"] = "P_2017"
df_bmx["NOM_FICHIER"] = "P_2017"
df_dpq["NOM_FICHIER"] = "P_2017"
df_slq["NOM_FICHIER"] = "P_2017"

# DATA CLEANING AVANT INSERTI


# Ouverture de la connexion RDS
pg_conn = psycopg2.connect(
    host=RDS_HOST,
    port=RDS_PORT,
    dbname=RDS_DBNAME,
    user=RDS_USER,
    password=RDS_PASSWORD,
)

pg_cursor = pg_conn.cursor()


# Creation des schemas  sleepy_silver et sleepy_golden
pg_cursor.execute("""
CREATE SCHEMA IF NOT EXISTS sleepy_silver;
CREATE SCHEMA IF NOT EXISTS sleepy_golden;
""")

pg_conn.commit()

# Creation  des tables de la silver

pg_cursor.execute("DROP TABLE IF EXISTS sleepy_silver.demographics;")
pg_cursor.execute("DROP TABLE IF EXISTS sleepy_silver.body_measures;")
pg_cursor.execute("DROP TABLE IF EXISTS sleepy_silver.mental_health;")
pg_cursor.execute("DROP TABLE IF EXISTS sleepy_silver.sleep_disorder;")


create_table_sql = """
CREATE TABLE sleepy_silver.sleep_disorder (
    "SEQN" BIGINT NOT NULL,
    "SLQ300" VARCHAR(50),
    "SLQ310" VARCHAR(50),
    "SLD012" NUMERIC(10,2),
    "SLQ320" VARCHAR(50),
    "SLQ330" VARCHAR(50),
    "SLD013" NUMERIC(10,2),
    "SLQ030" NUMERIC(10,2),
    "SLQ040" NUMERIC(10,2),
    "SLQ050" NUMERIC(10,2),
    "SLQ120" NUMERIC(10,2),
    "NOM_FICHIER" VARCHAR(50) NOT NULL,
    "DATE_INSERT" TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT pk_sleep_disorder PRIMARY KEY ("SEQN", "NOM_FICHIER")
);

CREATE TABLE sleepy_silver.demographics (
    "SEQN" BIGINT NOT NULL,
    "SDDSRVYR" NUMERIC(10,2),
    "RIDSTATR" NUMERIC(10,2),
    "RIAGENDR" NUMERIC(10,2),
    "RIDAGEYR" NUMERIC(10,2),
    "RIDAGEMN" NUMERIC(10,2),
    "RIDRETH1" NUMERIC(10,2),
    "RIDRETH3" NUMERIC(10,2),
    "RIDEXMON" NUMERIC(10,2),
    "DMDBORN4" NUMERIC(10,2),
    "DMDYRUSZ" NUMERIC(10,2),
    "DMDEDUC2" NUMERIC(10,2),
    "DMDMARTZ" NUMERIC(10,2),
    "RIDEXPRG" NUMERIC(10,2),
    "SIALANG" NUMERIC(10,2),
    "SIAPROXY" NUMERIC(10,2),
    "SIAINTRP" NUMERIC(10,2),
    "FIALANG" NUMERIC(10,2),
    "FIAPROXY" NUMERIC(10,2),
    "FIAINTRP" NUMERIC(10,2),
    "MIALANG" NUMERIC(10,2),
    "MIAPROXY" NUMERIC(10,2),
    "MIAINTRP" NUMERIC(10,2),
    "AIALANGA" NUMERIC(10,2),
    "WTINTPRP" NUMERIC(15,5),
    "WTMECPRP" NUMERIC(15,5),
    "SDMVPSU" NUMERIC(10,2),
    "SDMVSTRA" NUMERIC(10,2),
    "INDFMPIR" NUMERIC(10,5),
    "NOM_FICHIER" VARCHAR(50) NOT NULL,
    "DATE_INSERT" TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT pk_demographics PRIMARY KEY ("SEQN", "NOM_FICHIER")
);

CREATE TABLE sleepy_silver.body_measures (
    "SEQN" BIGINT NOT NULL,
    "BMDSTATS" SMALLINT,
    "BMXWT" NUMERIC(10,2),
    "BMIWT" NUMERIC(10,2),
    "BMXRECUM" NUMERIC(10,2),
    "BMIRECUM" NUMERIC(10,2),
    "BMXHEAD" NUMERIC(10,2),
    "BMIHEAD" NUMERIC(10,2),
    "BMXHT" NUMERIC(10,2),
    "BMIHT" NUMERIC(10,2),
    "BMXBMI" NUMERIC(10,2),
    "BMDBMIC" SMALLINT,
    "BMXLEG" NUMERIC(10,2),
    "BMILEG" NUMERIC(10,2),
    "BMXARML" NUMERIC(10,2),
    "BMIARML" NUMERIC(10,2),
    "BMXARMC" NUMERIC(10,2),
    "BMIARMC" NUMERIC(10,2),
    "BMXWAIST" NUMERIC(10,2),
    "BMIWAIST" NUMERIC(10,2),
    "BMXHIP" NUMERIC(10,2),
    "BMIHIP" NUMERIC(10,2),
    "NOM_FICHIER" VARCHAR(50) NOT NULL,
    "DATE_INSERT" TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT pk_body_measures PRIMARY KEY ("SEQN", "NOM_FICHIER")
);

CREATE TABLE sleepy_silver.mental_health (
    "SEQN" BIGINT NOT NULL,
    "DPQ010" SMALLINT,
    "DPQ020" SMALLINT,
    "DPQ030" SMALLINT,
    "DPQ040" SMALLINT,
    "DPQ050" SMALLINT,
    "DPQ060" SMALLINT,
    "DPQ070" SMALLINT,
    "DPQ080" SMALLINT,
    "DPQ090" SMALLINT,
    "DPQ100" SMALLINT,
    "NOM_FICHIER" VARCHAR(50) NOT NULL,
    "DATE_INSERT" TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT pk_mental_health PRIMARY KEY ("SEQN", "NOM_FICHIER")
);
"""

pg_cursor.execute(create_table_sql)
pg_conn.commit()

# Alimentation des tables de la silver

connection_url = URL.create(
    drivername="postgresql+psycopg2",
    username=RDS_USER,
    password=RDS_PASSWORD,
    host=RDS_HOST,
    port=RDS_PORT,
    database=RDS_DBNAME
)

engine = create_engine(connection_url)

df_demo.to_sql(
    name="demographics",
    con=engine,
    schema="sleepy_silver",
    if_exists="append",
    index=False,
    chunksize=1000
)

df_bmx.to_sql(
    name="body_measures",
    con=engine,
    schema="sleepy_silver",
    if_exists="append",
    index=False,
    chunksize=1000
)

df_dpq.to_sql(
    name="mental_health",
    con=engine,
    schema="sleepy_silver",
    if_exists="append",
    index=False,
    chunksize=1000
)

df_slq.to_sql(
    name="sleep_disorder",
    con=engine,
    schema="sleepy_silver",
    if_exists="append",
    index=False,
    chunksize=1000
)

# Creation du golden dataset

create_gold_table_sql = """
DROP TABLE IF EXISTS sleepy_gold.sleep_health;

CREATE TABLE sleepy_gold.sleep_health AS

SELECT
    -- SLEEP DISORDER (TABLE PRINCIPALE)
    S."SEQN",
    CONVERT_FROM(DECODE(SUBSTRING(S."SLQ300", 3), 'hex'), 'UTF8') AS "SLQ300",
    CONVERT_FROM(DECODE(SUBSTRING(S."SLQ310", 3), 'hex'), 'UTF8') AS "SLQ310",
    S."SLD012",
    CONVERT_FROM(DECODE(SUBSTRING(S."SLQ320", 3), 'hex'), 'UTF8') AS "SLQ320",
    CONVERT_FROM(DECODE(SUBSTRING(S."SLQ330", 3), 'hex'), 'UTF8') AS "SLQ330",
    S."SLD013",
    S."SLQ030",
    S."SLQ040",
    S."SLQ050",
    S."SLQ120",

    -- DEMOGRAPHICS
    D."SDDSRVYR",
    D."RIDSTATR",
    D."RIAGENDR",
    D."RIDAGEYR",
    D."RIDAGEMN",
    D."RIDRETH1",
    D."RIDRETH3",
    D."RIDEXMON",
    D."DMDBORN4",
    D."DMDYRUSZ",
    D."DMDEDUC2",
    D."DMDMARTZ",
    D."RIDEXPRG",
    D."SIALANG",
    D."SIAPROXY",
    D."SIAINTRP",
    D."FIALANG",
    D."FIAPROXY",
    D."FIAINTRP",
    D."MIALANG",
    D."MIAPROXY",
    D."MIAINTRP",
    D."AIALANGA",
    D."WTINTPRP",
    D."WTMECPRP",
    D."SDMVPSU",
    D."SDMVSTRA",
    D."INDFMPIR",

    -- BODY MEASURES
    B."BMDSTATS",
    B."BMXWT",
    B."BMIWT",
    B."BMXRECUM",
    B."BMIRECUM",
    B."BMXHEAD",
    B."BMIHEAD",
    B."BMXHT",
    B."BMIHT",
    B."BMXBMI",
    B."BMDBMIC",
    B."BMXLEG",
    B."BMILEG",
    B."BMXARML",
    B."BMIARML",
    B."BMXARMC",
    B."BMIARMC",
    B."BMXWAIST",
    B."BMIWAIST",
    B."BMXHIP",
    B."BMIHIP",

    -- MENTAL HEALTH
    M."DPQ010",
    M."DPQ020",
    M."DPQ030",
    M."DPQ040",
    M."DPQ050",
    M."DPQ060",
    M."DPQ070",
    M."DPQ080",
    M."DPQ090",
    M."DPQ100",

    -- METADATA
    S."NOM_FICHIER",
    CURRENT_TIMESTAMP AS "DATE_INSERT"

FROM sleepy_silver.sleep_disorder S

INNER JOIN sleepy_silver.demographics D
    ON S."SEQN" = D."SEQN"

INNER JOIN sleepy_silver.body_measures B
    ON S."SEQN" = B."SEQN"

INNER JOIN sleepy_silver.mental_health M
    ON S."SEQN" = M."SEQN";
"""

pg_cursor.execute(create_gold_table_sql)
pg_conn.commit()

# Deconnexion de la base RDS
pg_cursor.close()
pg_conn.close()