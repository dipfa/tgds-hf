import os 

import numpy as np
import pandas as pd 

from odyssey.configs import load_params
from odyssey.configs.config import base_parser
from odyssey.configs.config import get_data_path

def generate_patients(
    n_patients,
    reference_date,
    seed=42):
    """ # Constraints
    - patients are between 18 and 120 years old given the reference date
    - patients are either male (0) or female (1)
    """
    rng = np.random.default_rng(seed)

    age_min, age_max = 18, 120

    deceased_ratio = 0.1 # 10 % deceased

    reference_date = pd.Timestamp(reference_date)

    patients = []
    for patient_id in range(1, n_patients + 1):
        # Sex: 0 = M, 1 = F
        sex = rng.integers(0, 2)

        # Random age between min and max age
        age = rng.integers(age_min, age_max + 1)

        # Random birthday within that age year
        latest_birth = reference_date - pd.DateOffset(years=age)
        birth_date = (
            latest_birth 
            - pd.Timedelta(days=int(rng.integers(0, 365)))
        ).normalize()

        # deceased patients
        if rng.random() < deceased_ratio:
            # Death sometime after birth and before reference date
            days_alive = (reference_date - birth_date).days

            deceased_date = (
                birth_date
                + pd.Timedelta(days=int(rng.integers(1, days_alive)))
            ).normalize()

        else:
            deceased_date = pd.NaT

        patients.append({
            "patient_id": patient_id,
            "sex": sex,
            "birth_date": birth_date,
            "deceased_date": deceased_date
        })

    patients = pd.DataFrame(patients)

    # Sort
    patients = patients.sort_values(by='patient_id').reset_index(drop=True)

    return patients

def generate_visits(
    patients,
    max_visits=10,
    num_hosp=6,
    seed=42
):
    """ # constraints
    - Visits only between 2010-01-01 and 2023-12-31
    - One hospital per patient trajectory (H1–H6)
    - hospitals H1-H6 is replaced with one assigned hospital (because patients cannot change hospital)
    - No visits scheduled after death
    - Sequential hospitalizations (no overlap between consecutive visits)
    - Next admission starts after previous discharge
    - Minimum stay: 12 hours (except terminal hospitalization ending at death)
    - Death during hospitalization truncates end_datetime
    """
    rng = np.random.default_rng(seed)

    # min age for inclusion
    age_min = 18

    # study period
    min_date = pd.Timestamp("2010-01-01 00:00:00")
    max_date = pd.Timestamp("2023-12-31 23:59:59")

    # length of stay duration
    min_hours = 12
    max_days = 14

    # number of hopsitals
    hospitals = [f"H{i}" for i in range(1, num_hosp+1)]

    activity_id = 10000

    visits = []
    for _, patient in patients.iterrows():
        patient_id = patient["patient_id"]
        birth_date = patient["birth_date"]
        deceased_date = patient["deceased_date"]

        # -------------------------------------------------
        # Each patient belongs to ONE hospital trajectory
        # -------------------------------------------------
        hospital = rng.choice(hospitals)

        # Earliest possible visit:
        # - after min_date
        # - after min_age
        start_limit = max(min_date, birth_date + pd.DateOffset(years=age_min))

        # Latest possible visit:
        # - before end of dataset
        # - before death
        end_limit = max_date

        if pd.notna(deceased_date):
            end_limit = min(end_limit, pd.Timestamp(deceased_date))

        if start_limit >= end_limit:
            continue

        # Number of hospitalizations
        n_visits = rng.integers(0, max_visits + 1)

        previous_end = start_limit

        for _ in range(n_visits):
            # ---------------------------------------------
            # Next admission must start after previous stay
            # ---------------------------------------------
            if previous_end >= end_limit:
                break

            available_seconds = int((end_limit - previous_end).total_seconds())

            if available_seconds <= 0:
                break

            start_datetime = (
                previous_end
                + pd.Timedelta(seconds=int(rng.integers(0, available_seconds)))
            )

            # ---------------------------------------------
            # Generate length of stay
            # ---------------------------------------------
            stay_hours = int(rng.integers(min_hours, max_days * 24 + 1))

            end_datetime = (
                start_datetime
                + pd.Timedelta(hours=stay_hours)
            )

            terminal_admission = False

            # ---------------------------------------------
            # Death during hospitalization
            # ---------------------------------------------
            if pd.notna(deceased_date):
                death_datetime = pd.Timestamp(deceased_date)

                if (start_datetime < death_datetime and end_datetime > death_datetime):
                    end_datetime = death_datetime
                    terminal_admission = True

            # Do not allow discharge after dataset end/death
            if end_datetime > end_limit:
                end_datetime = end_limit

            # Safety check
            if end_datetime <= start_datetime:
                continue

            visits.append({
                    "patient_id": patient_id,
                    "activity_id": activity_id,
                    "activity_type": "Slutenvårdsvistelse",
                    "hospital": hospital,
                    "start_datetime": start_datetime,
                    "end_datetime": end_datetime,
            })

            activity_id += 1

            # Next admission must start after this discharge
            previous_end = end_datetime

            # Stop trajectory after death
            if terminal_admission:
                break

    visits = pd.DataFrame(visits)

    # Format dates
    visits['start_date'] = pd.to_datetime(visits['start_datetime'].dt.date)
    visits['end_date'] = pd.to_datetime(visits['end_datetime'].dt.date)

    # Add missing information
    visits['division'] = None
    visits['care_giver'] = '-'
    visits['from_site'] = None
    visits['to_site'] = None

    # Sort
    visits = visits.sort_values(by=['patient_id', 'start_datetime']).reset_index(drop=True)

    return visits

def generate_visit_codes(
    visits,
    code_prefix,
    code_column,
    min_codes=1,
    max_codes=1,
    time_point="start_datetime",
    corpus_size=100,
    seed=42
):
    rng = np.random.default_rng(seed)

    corpus = [f"{code_prefix}{i:03d}" for i in range(1, corpus_size + 1)]

    if code_prefix == "C":
        col_prefix = "cause"
    elif code_prefix == "D":
        col_prefix = "diagnosis"

    records = []
    for _, visit in visits.iterrows():
        timestamp = pd.Timestamp(visit[time_point])

        n_codes = rng.integers(min_codes, max_codes + 1)

        sampled_codes = rng.choice(corpus, size=n_codes, replace=False)

        for code in sampled_codes:
            records.append({
                "patient_id": visit["patient_id"],
                "activity_id": visit["activity_id"],
                f"{col_prefix}_date": timestamp.date(),
                f"{col_prefix}_time": timestamp.time(),
                code_column: code
            })

    records = pd.DataFrame(records)

    # Format date
    records[f"{col_prefix}_date"] = pd.to_datetime(records[f"{col_prefix}_date"])

    # Sort
    records = records.sort_values(by=['patient_id', f"{col_prefix}_date", f"{col_prefix}_time"]).reset_index(drop=True)

    return records

def generate_procedures(
    visits,
    max_procedures=3,
    procedure_probability=0.7,
    corpus_size=100,
    seed=42
):
    rng = np.random.default_rng(seed)

    procedure_corpus = [f"P{i:04d}" for i in range(1, corpus_size + 1)]

    procedures = []
    for _, visit in visits.iterrows():
        patient_id = visit["patient_id"]
        activity_id = visit["activity_id"]

        start_datetime = pd.Timestamp(visit["start_datetime"])

        end_datetime = pd.Timestamp(visit["end_datetime"])

        # 0 procedures possible
        if rng.random() > procedure_probability:
            continue

        # Number of procedures
        n_procedures = rng.integers(1, max_procedures + 1)

        # Sample unique procedure codes
        sampled_codes = rng.choice(
            procedure_corpus,
            size=n_procedures,
            replace=False
        )

        # Available time window
        seconds_available = int((end_datetime - start_datetime).total_seconds())

        for procedure_code in sampled_codes:
            procedure_datetime = (
                start_datetime
                + pd.Timedelta(seconds=int(rng.integers(0, seconds_available + 1)))
            )

            procedures.append({
                "patient_id": patient_id,
                "activity_id": activity_id,
                "procedure_date": procedure_datetime.date(),
                "procedure_time": procedure_datetime.time(),
                "procedure_code": procedure_code,
            })

    procedures = pd.DataFrame(procedures)

    # Format date
    procedures["procedure_date"] = pd.to_datetime(procedures["procedure_date"])

    # Sort
    procedures = procedures.sort_values(by=['patient_id', 'procedure_date', 'procedure_time']).reset_index(drop=True)

    return procedures

def generate_measurements(
    visits,
    groups,
    group_column,
    date_column,
    time_column,
    value_column,
    min_measurements=1,
    max_measurements=20,
    probability=0.7,
    value_min=1.0,
    value_max=100.0,
    seed=42
):
    """
    Generic generator for vitals/labs.

    Generates measurements occurring during hospitalizations.
    """
    rng = np.random.default_rng(seed)

    records = []
    for _, visit in visits.iterrows():

        patient_id = visit["patient_id"]
        activity_id = visit["activity_id"]

        start_datetime = pd.Timestamp(visit["start_datetime"])

        end_datetime = pd.Timestamp(visit["end_datetime"])

        # Some visits have no measurements
        if rng.random() > probability:
            continue

        n_measurements = rng.integers(min_measurements, max_measurements + 1)

        available_seconds = int((end_datetime - start_datetime).total_seconds())

        for _ in range(n_measurements):
            measurement_datetime = (
                start_datetime
                + pd.Timedelta(seconds=int(rng.integers(0, available_seconds + 1)))
            )

            group = rng.choice(groups)

            value = round(rng.uniform(value_min, value_max), 1)

            records.append({
                "patient_id": patient_id,
                "activity_id": activity_id,
                date_column: measurement_datetime.date(),
                time_column: measurement_datetime.time(),
                value_column: value,
                group_column: group,
            })

    records = pd.DataFrame(records)

    # Format date
    records[date_column] = pd.to_datetime(records[date_column])

    # Sort
    records = records.sort_values(by=['patient_id', date_column, time_column]).reset_index(drop=True)

    return records

def generate_medications(
    visits,
    max_medications_per_visit=10,
    max_atc_codes=1000,
    max_adm_codes=18,
    probability=0.7,
    seed=42
):
    rng = np.random.default_rng(seed)

    max_total_amount = 100

    atc_codes = [f"X{i:05d}" for i in range(1, max_atc_codes+1)]

    administrations = [f"A{i}" for i in range(1, max_adm_codes)]

    prescription_id = 1

    medications = []
    for _, visit in visits.iterrows():
        patient_id = visit["patient_id"]

        start_datetime = pd.Timestamp(visit["start_datetime"])

        end_datetime = pd.Timestamp(visit["end_datetime"])

        # Some visits have no medication
        if rng.random() > probability:
            continue

        n_medications = rng.integers(1, max_medications_per_visit + 1)

        available_seconds = int((end_datetime - start_datetime).total_seconds())

        for _ in range(n_medications):
            signed_datetime = (
                start_datetime
                + pd.Timedelta(seconds=int(rng.integers(0, available_seconds + 1)))
            )

            medications.append({
                "patient_id": patient_id,
                "prescription_id": prescription_id,
                "signed_date": signed_datetime,
                "atc_code": rng.choice(atc_codes),
                "administration": rng.choice(administrations),
                "total_amount": int(rng.integers(1, max_total_amount + 1)),
            })

            prescription_id += 1

    medications = pd.DataFrame(medications)

    # Format date
    medications['signed_date'] = pd.to_datetime(medications['signed_date'])

    # Sort
    medications = medications.sort_values(by=['patient_id', 'signed_date']).reset_index(drop=True)

    return medications

def generate_body_measurements(
    visits,
    probability=0.5,
    max_measurements_per_visit=5,
    seed=42
):
    rng = np.random.default_rng(seed)

    height_min, height_max = 140, 220
    weight_min, weight_max = 40, 230

    measurements = []
    for _, visit in visits.iterrows():
        patient_id = visit["patient_id"]
        activity_id = visit["activity_id"]

        start_datetime = pd.Timestamp(visit["start_datetime"])
        end_datetime = pd.Timestamp(visit["end_datetime"])

        # Some visits have no body measurements
        if rng.random() > probability:
            continue

        n_measurements = rng.integers(1, max_measurements_per_visit + 1)

        available_seconds = int((end_datetime - start_datetime).total_seconds())

        for _ in range(n_measurements):
            measurement_datetime = (
                start_datetime + pd.Timedelta(seconds=int(rng.integers(0, available_seconds + 1)))
            )

            # Generate height/weight measurements
            height = int(rng.integers(height_min, height_max+1)) # [cm]
            weight = int(rng.integers(weight_min, weight_max+1)) # [kg]

            # Calculate BMI
            bmi = round(weight / (height / 100 ** 2), 2)

            measurements.append({
                "patient_id": patient_id,
                "activity_id": activity_id,
                "start_date": measurement_datetime.date(),
                "weight": weight,
                "height": height,
                "BMI": bmi
            })

    measurements = pd.DataFrame(measurements)

    # Format date
    measurements["start_date"] = pd.to_datetime(measurements["start_date"])

    # Sort
    measurements = measurements.sort_values(by=['patient_id', 'start_date']).reset_index(drop=True)

    return measurements

def add_dx_trajectory(
    diagnoses,
    visits,
    dx_code,
    seed=42
):
    rng = np.random.default_rng(seed)

    new_records = []
    # Process each patient trajectory
    for patient_id, patient_visits in visits.groupby("patient_id"):
        patient_visits = patient_visits.sort_values("start_datetime")

        activity_ids = patient_visits["activity_id"].tolist()

        # Pick where I50 starts
        # index 0 means all visits get I50
        # last index means only final visit onwards
        start_idx = rng.integers(0, len(activity_ids))

        i50_visits = activity_ids[start_idx:]
        for activity_id in i50_visits:
            visit = patient_visits[patient_visits.activity_id == activity_id].iloc[0]

            end_time = pd.Timestamp(visit["end_datetime"])

            new_records.append({
                "patient_id": patient_id,
                "activity_id": activity_id,
                "diagnosis": dx_code,
                "diagnosis_date": end_time.date(),
                "diagnosis_time": end_time.time()
            })

    i50_df = pd.DataFrame(new_records)

    # Append to existing diagnoses
    diagnoses_updated = pd.concat([diagnoses, i50_df], ignore_index=True)

    # Format date
    diagnoses_updated["diagnosis_date"] = pd.to_datetime(diagnoses_updated["diagnosis_date"])

    # Sort
    diagnoses_updated = diagnoses_updated.sort_values(by=['patient_id', 'diagnosis_date', 'diagnosis_time'])

    return diagnoses_updated

if __name__ == '__main__':
    # ---------------------
    # 0. Preparation
    # ---------------------
    # Load arguments
    parser = base_parser()
    parser.add_argument("-n", "--n", type=int, dest="n_syn", default=128, help="Number of synthetic patients.")
    args = parser.parse_args()
    print(args)

    params = load_params()

    # Load data
    DATA_DIR = get_data_path(args)

    df_patients = pd.read_parquet(os.path.join(DATA_DIR, "patients.parquet"))
    df_caus = pd.read_parquet(os.path.join(DATA_DIR, "causes.parquet"))
    df_dxs = pd.read_parquet(os.path.join(DATA_DIR, "diagnosis.parquet"))
    df_visits = pd.read_parquet(os.path.join(DATA_DIR, "visits.parquet"))
    df_procs = pd.read_parquet(os.path.join(DATA_DIR, "procedures.parquet"))
    df_vitals = pd.read_parquet(os.path.join(DATA_DIR, "vital_parameters.parquet"))
    df_labs = pd.read_parquet(os.path.join(DATA_DIR, "lab_results.parquet"))
    df_meds = pd.read_parquet(os.path.join(DATA_DIR, "medications.parquet"))
    df_bmis = pd.read_parquet(os.path.join(DATA_DIR, "body_measurements.parquet"))
    
    # Set up arguments
    reference_date = pd.to_datetime(params['STUDY_END']) + pd.DateOffset(days=1)

    vit_codes = params['abbreviations']['vital_parameters'].values()
    lab_codes = params['abbreviations']['lab_results'].values()
    adm_mapping = params['abbreviations']['medications']['administrations']

    # Create data dir
    SYN_DIR = os.path.join(args.root, "data", "synthetic")
    os.makedirs(SYN_DIR, exist_ok=True)

    # ---------------------
    # 1. Synthesise pipeline
    # ---------------------
    # Generate patients
    patients = generate_patients(n_patients=args.n_syn, reference_date=params['STUDY_END'])

    # Generate visits
    visits = generate_visits(patients)

    # Generate diagnoses
    diagnoses = generate_visit_codes(
        visits,
        code_prefix="D",
        code_column="diagnosis",
        time_point="end_datetime",
    )

    # Generate causes
    causes = generate_visit_codes(
        visits,
        code_prefix="C",
        code_column="cause_code",
        min_codes=1,
        max_codes=1,
        time_point="start_datetime",
    )

    # Generate procedures
    procedures = generate_procedures(visits)

    # Generate vitals
    vitals = generate_measurements(
        visits,
        groups=[f"V{i}" for i in range(1, len(vit_codes))],
        group_column="vital_parameter_group",
        date_column="measure_date",
        time_column="measure_time",
        value_column="value",
        min_measurements=1,
        max_measurements=20,
        probability=0.7
    )

    # Generate labs
    labs = generate_measurements(
        visits,
        groups=[f"L{i}" for i in range(1, len(lab_codes))],
        group_column="substance_group",
        date_column="test_date",
        time_column="test_time",
        value_column="result",
        min_measurements=1,
        max_measurements=20,
        probability=0.7
    )

    # Generate medications
    medications = generate_medications(visits, max_adm_codes=len(adm_mapping))

    # Generate body measurements
    body_measurements = generate_body_measurements(visits)

    # ---------------------
    # 2. Post-processing
    # ---------------------
    # Add heart failure diagnosis
    diagnoses = add_dx_trajectory(diagnoses, visits, dx_code='I50')

    # Adjust code keywords
    vit_mapper = {f"V{i}": c for i, c in enumerate(vit_codes, 1)}
    lab_mapper = {f"L{i}": c for i, c in enumerate(lab_codes, 1)}
    adm_mapper = {f"A{i}": c for i, c in enumerate(adm_mapping, 1)} # adminstration route

    vitals['vital_parameter_group'] = vitals['vital_parameter_group'].map(vit_mapper)
    labs['substance_group'] = labs['substance_group'].map(lab_mapper)
    medications['administration'] = medications['administration'].map(adm_mapper)

    # ---------------------
    # 3. Store files
    # ---------------------
    patients.to_parquet(os.path.join(SYN_DIR, "patients.parquet"))
    causes.to_parquet(os.path.join(SYN_DIR, "causes.parquet"))
    diagnoses.to_parquet(os.path.join(SYN_DIR, "diagnosis.parquet"))
    visits.to_parquet(os.path.join(SYN_DIR, "visits.parquet"))
    procedures.to_parquet(os.path.join(SYN_DIR, "procedures.parquet"))
    vitals.to_parquet(os.path.join(SYN_DIR, "vital_parameters.parquet"))
    labs.to_parquet(os.path.join(SYN_DIR, "lab_results.parquet"))
    medications.to_parquet(os.path.join(SYN_DIR, "medications.parquet"))
    body_measurements.to_parquet(os.path.join(SYN_DIR, "body_measurements.parquet"))
