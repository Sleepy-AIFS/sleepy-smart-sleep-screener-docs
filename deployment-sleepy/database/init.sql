-- ==========================================
-- SLEEPY APPLICATION DATABASE
-- Database: sleepy
-- Schema: sleepy_app
-- ==========================================

CREATE SCHEMA IF NOT EXISTS sleepy_app;

-- ==========================================
-- 1. PRACTITIONERS
-- ==========================================

CREATE TABLE IF NOT EXISTS sleepy_app.practitioners (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    full_name VARCHAR(150) NOT NULL,
    email VARCHAR(255) NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    is_verified BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- ==========================================
-- 2. PATIENTS
-- ==========================================

CREATE TABLE IF NOT EXISTS sleepy_app.patients (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    patient_reference VARCHAR(100) NOT NULL UNIQUE,
    email VARCHAR(255),
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- ==========================================
-- 3. PRACTITIONER - PATIENT RELATIONSHIP
-- ==========================================

CREATE TABLE IF NOT EXISTS sleepy_app.practitioner_patients (
    practitioner_id BIGINT NOT NULL,
    patient_id BIGINT NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW(),

    PRIMARY KEY (practitioner_id, patient_id),

    FOREIGN KEY (practitioner_id)
        REFERENCES sleepy_app.practitioners(id)
        ON DELETE CASCADE,

    FOREIGN KEY (patient_id)
        REFERENCES sleepy_app.patients(id)
        ON DELETE CASCADE
);

-- ==========================================
-- 4. INVITATIONS
-- ==========================================

CREATE TABLE IF NOT EXISTS sleepy_app.invitations (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    practitioner_id BIGINT NOT NULL,
    patient_id BIGINT NOT NULL,
    token_hash VARCHAR(64) NOT NULL UNIQUE,
    expires_at TIMESTAMPTZ NOT NULL,
    used_at TIMESTAMPTZ,
    revoked_at TIMESTAMPTZ,
    email_sent_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ DEFAULT NOW(),

    FOREIGN KEY (practitioner_id, patient_id)
        REFERENCES sleepy_app.practitioner_patients(
            practitioner_id, patient_id
        )
        ON DELETE CASCADE
);

-- ==========================================
-- 5. PATIENT INTERACTIONS
-- ==========================================

CREATE TABLE IF NOT EXISTS sleepy_app.patient_interactions (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    patient_id BIGINT NOT NULL,
    invitation_id BIGINT NOT NULL UNIQUE,
    questionnaire JSONB NOT NULL,
    prediction VARCHAR(100),
    confidence FLOAT,
    llm_answer TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW(),

    FOREIGN KEY (patient_id)
        REFERENCES sleepy_app.patients(id),

    FOREIGN KEY (invitation_id)
        REFERENCES sleepy_app.invitations(id),

    CHECK (confidence IS NULL OR confidence BETWEEN 0 AND 1)
);

-- ==========================================
-- INDEXES
-- ==========================================

CREATE INDEX IF NOT EXISTS idx_invitations_patient
ON sleepy_app.invitations(patient_id);

CREATE INDEX IF NOT EXISTS idx_invitations_practitioner
ON sleepy_app.invitations(practitioner_id);

CREATE INDEX IF NOT EXISTS idx_interactions_patient
ON sleepy_app.patient_interactions(patient_id);

CREATE INDEX IF NOT EXISTS idx_interactions_created
ON sleepy_app.patient_interactions(created_at);

-- ==========================================
-- DONE
-- ==========================================

SELECT table_name
FROM information_schema.tables
WHERE table_schema = 'sleepy_app'
ORDER BY table_name;
