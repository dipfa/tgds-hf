# Modified by dipfa

import os
import pickle
from typing import List
import argparse

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm
from scipy.sparse import (
    csr_matrix,
    hstack,
    load_npz,
    save_npz,
    vstack
)
from sklearn.metrics import (
    average_precision_score,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score
)
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from odyssey.models.model_utils import split_patient_wise, progressive_stratified_split

def get_feature_event_tokens(dataset, max_len, special_tokens):
    # Find the unique set of all possible tokens, including special tokens
    unique_event_tokens = set()
    
    for patient_event_tokens in tqdm(
        dataset[f"event_tokens_{max_len}"].values,
        desc="Loading Tokens",
        unit=" Patients",
    ):
        for event_token in patient_event_tokens:  # patient_event_tokens.split(" "):
            unique_event_tokens.add(event_token)
    
    unique_event_tokens = list(unique_event_tokens)
    unique_event_tokens.sort(reverse=True)
    
    print(
        f"Complete list of unique event tokens\nLength: {len(unique_event_tokens)}\nHead: {unique_event_tokens[:30]}...",
    )
    
    feature_event_tokens = ["id"] + [
        token for token in unique_event_tokens if token not in special_tokens
    ]

    return feature_event_tokens

def get_patient_frequency_matrix(
    data: pd.DataFrame,
    feature_event_tokens: List[str],
    special_tokens: List[str],
    max_len: int,
    output_path: str,
    buffer_size: int = 50000,
    ) -> None:
    """
    # Generate feature frequency matrix for each feature token in the patient data
    # Since this will be saved to disk, you need only do it once
    
    Calculate and save the patient frequency matrix.
    """
    patient_freq_matrix = None
    matrix_buffer = []

    for idx, patient in tqdm(
        data.iterrows(),
        desc="Loading Tokens",
        unit=" Patients",
        total=len(data),
    ):
        patient_history = {token: 0 for token in feature_event_tokens}
        patient_history["id"] = idx

        for event_token in patient[f"event_tokens_{max_len}"]:  # .split(" "):
            if event_token not in special_tokens:
                patient_history[event_token] += 1

        matrix_buffer.append(list(patient_history.values()))

        if len(matrix_buffer) >= buffer_size:
            current_matrix = csr_matrix(
                matrix_buffer,
                shape=(len(matrix_buffer), len(feature_event_tokens)),
            )

            if patient_freq_matrix is None:
                patient_freq_matrix = current_matrix
            else:
                patient_freq_matrix = vstack(
                    [patient_freq_matrix, current_matrix],
                    format="csr",
                )

            matrix_buffer = []

    if matrix_buffer:
        current_matrix = csr_matrix(
            matrix_buffer,
            shape=(len(matrix_buffer), len(feature_event_tokens)),
        )

        if patient_freq_matrix is None:
            patient_freq_matrix = current_matrix
        else:
            patient_freq_matrix = vstack(
                [patient_freq_matrix, current_matrix],
                format="csr",
            )

    save_npz(output_path, patient_freq_matrix)
    print(f"Save & Done! Final Matrix Shape: {patient_freq_matrix.shape}\n")

def find_min_greater_than_zero(lst: List[int]) -> int:
    """Return the minimum positive number in the given list"""
    positive_numbers = np.array(lst)[np.array(lst) > 0]

    if len(positive_numbers) == 0:
        return 0

    min_positive = np.min(positive_numbers)
    return min_positive

def add_demographic_to_freq_matrix(
    data: pd.DataFrame,
    patient_freq_matrix: np.ndarray,
    max_len: int
    ) -> np.ndarray:
    """Add demographic feature to patient frequency matrix."""
    num_visits = data["num_visits"].values
    sex = [d[1] for d in data[f"sex_tokens_{max_len}"]]
    
    min_age = [
        find_min_greater_than_zero(patient_age_tokens)
        for patient_age_tokens in data[f"age_tokens_{max_len}"]
    ]
    max_age = [
        np.max(patient_age_tokens) for patient_age_tokens in data[f"age_tokens_{max_len}"]
    ]
    
    min_bmi = [
        find_min_greater_than_zero(patient_bmi_tokens)
        for patient_bmi_tokens in data[f"bmi_tokens_{max_len}"]
    ]
    max_bmi = [
        np.max(patient_bmi_tokens) for patient_bmi_tokens in data[f"bmi_tokens_{max_len}"]
    ]
    
    # Add extra features to the frequency dataset
    patient_freq_matrix = hstack(
        [patient_freq_matrix, csr_matrix([num_visits, sex, min_age, max_age, min_bmi, max_bmi]).T],
        format="csr",
    )
    
    return patient_freq_matrix[:, 1:]

def report_feature_frequncy(patient_freq_matrix, report_threshold=1):
    """Get intuition about the frequency of different features in the training dataset."""
    features_above_threshold = np.sum(
        (patient_freq_matrix.getnnz(axis=0) >= report_threshold).astype(int),
    )
    
    print(
        f"How many features have been reported for at least {report_threshold} patients?\n"
        f"{features_above_threshold} Features",
    )

def generate_predictions(model, X):
    """
    Generate both class predictions and probabilities.
    """
    pred = model.predict(X)
    prob = model.predict_proba(X)[:, 1]
    return pred, prob

def calculate_metrics(y_true, y_pred, y_prob):
    """
    Calculate and return performance metrics.
    """
    metrics = {
        "AUROC": roc_auc_score(y_true, y_prob),
        "AP": average_precision_score(y_true, y_prob),
        "Accuracy": accuracy_score(y_true, y_pred),
        "F1 Score": f1_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
    }

    return pd.DataFrame([metrics]).round(4)

def assess_model_performance(
    model,
    X_train,
    y_train,
    X_test,
    y_test,
    X_all,
    Y_all,
    return_test_metrics=True,
):
    """
    Assess model performance across training, testing, and all data.
    """
    # Generate Predictions
    y_train_pred, y_train_prob = generate_predictions(model, X_train)
    y_test_pred, y_test_prob = generate_predictions(model, X_test)
    all_data_pred, all_data_prob = generate_predictions(model, X_all)

    # Calculate Metrics
    # train_metrics = calculate_metrics(y_train, y_train_pred, y_train_prob)
    test_metrics = calculate_metrics(y_test, y_test_pred, y_test_prob)
    # all_data_metrics = calculate_metrics(Y_all, all_data_pred, all_data_prob)

    if return_test_metrics:
        return test_metrics

def parse_args():
    parser = argparse.ArgumentParser(description="Arguments for the model")

    # Adding arguments for model configuration
    parser.add_argument('--dataset', type=str, help='Dataset name')
    parser.add_argument('--model-type', type=str, help='Model type to use')
    parser.add_argument('--exp-name', type=str, help='Name of experiment')
    parser.add_argument('--config-file', type=str, help='Directory for config files')
    parser.add_argument('--data-dir', type=str, help='Directory for data')
    parser.add_argument('--id-file', type=str, help='Patient ids file')
    parser.add_argument('--sequence-file', type=str, help='Sequence ids file')
    parser.add_argument('--labels-file', type=str, help='Task labels file')
    parser.add_argument('--tasks', type=str, help='Tasks to perform')
    parser.add_argument('--vocab-dir', type=str, help='Directory for vocabulary')
    parser.add_argument('--val-size', type=float, help='Validation size')
    parser.add_argument('--checkpoint-dir', type=str, help='Checkpoint directory')
    parser.add_argument('--test-output-dir', type=str, help='Test set directory')
    parser.add_argument('--seed', type=int, help='Random seed')
    parser.add_argument('--max_len', type=int, help='Maximum sequence length')
    parser.add_argument('--n_chunk', type=int, default=0, help='Number of chunks to split train data into')
    parser.add_argument('--idx_chunk', type=int, default=1, help='Chunk index after split')
    parser.add_argument('--use_finetune', action='store_true', help='If True, use only patients from fine-tune stage')
    parser.add_argument('--use_finetune_train', action='store_true', help='If True, use only patients from trainset of fine-tune stage')

    args = parser.parse_args()

    return args

if __name__ == '__main__':
    # Load parser arguments
    args = parse_args()
    print(args)

    params = yaml.safe_load(open(args.config_file))

    ID_PATH = os.path.join(args.id_file)
    SEQ_PATH = os.path.join(args.sequence_file)
    LABELS_PATH = os.path.join(args.labels_file)
    OUTPUT_DIR = os.path.join(args.checkpoint_dir, args.exp_name, args.test_output_dir)

    FREQ_PATH = f"{args.data_dir}/parquet_files/patient_freq_matrix/{args.exp_name}"
    FREQ_MATRIX_TRAIN = f"{FREQ_PATH}/patient_freq_matrix_finetune_{args.tasks}.npz"
    FREQ_MATRIX_TEST = f"{FREQ_PATH}/patient_freq_matrix_test_{args.tasks}.npz"
    
    os.makedirs(FREQ_PATH, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Define the list of tokens being used as features for the ML model
    # Note that feature 'id' will be dropped later on
    special_tokens = [
        "[CLS]",
        "[PAD]",
        "[REG]",
        "[UNK]",
        "[VS]",
        "[VE]",
        *[f"[W_{i}]" for i in range(0, 4)],
        *[f"[M_{i}]" for i in range(0, 13)],
        *[f"[Y_{i}]" for i in range(0, 2)],
        "[LT]",
    ]

    # =====
    # Prepare train and test data
    # =====
    dataset = pd.read_parquet(SEQ_PATH)
    labels = pd.read_parquet(LABELS_PATH)
    dataset = dataset.merge(labels, on='patient_id')
    dataset.rename(columns={f"label_{args.tasks}": "label"}, inplace=True)
    print(f"# Unique patients: {dataset['patient_id'].nunique()}")

    patient_ids = pickle.load(open(ID_PATH, "rb"))
    # Use only patients used in fine-tune stage
    # Use only patients used in pre-train and fine-tune stage
    if args.use_finetune:
        train_data = dataset.loc[
            dataset["patient_id"].isin(patient_ids["finetune"]["few_shot"]["all"])
        ]
        if args.use_finetune_train:
            train_data, _ = split_patient_wise(train_data, args, "label")
    else:
        train_data = dataset.loc[
            ~dataset["patient_id"].isin(patient_ids["test"])
        ]

    # If args.n_chunk is greater than 1, the train set is splitted progressively
    if args.n_chunk > 1:
        assert args.idx_chunk <= (args.n_chunk-1), "Can't access an `idx_chunk` that is greater than `n_chunk`-1"
        # Reduce size of train set progressively
        pre_train, pre_val = split_patient_wise(train_data, args, "label")
        pre_train = progressive_stratified_split(pre_train, args, "label")
        train_data = pd.concat([pre_train, pre_val], axis=0)
        
    test_data = dataset.loc[dataset["patient_id"].isin(patient_ids["test"])]
    print(f"N_train: {train_data['patient_id'].nunique()} | len: {len(train_data)}")
    print(f"N_test: {test_data['patient_id'].nunique()} | len: {len(test_data)}")

    # =====
    # Frequency matrix for train and test data
    # =====
    feature_event_tokens = get_feature_event_tokens(dataset, args.max_len, special_tokens)

    get_patient_frequency_matrix(
        train_data, feature_event_tokens, special_tokens, args.max_len, output_path=FREQ_MATRIX_TRAIN
    )
    get_patient_frequency_matrix(
        test_data, feature_event_tokens, special_tokens, args.max_len, output_path=FREQ_MATRIX_TEST
    )

    # Load feature frequency matrix from disk, generated by above code cell
    patient_freq_matrix = load_npz(FREQ_MATRIX_TRAIN)
    patient_freq_matrix_test = load_npz(FREQ_MATRIX_TEST)
    num_patients = patient_freq_matrix.shape[0] + patient_freq_matrix_test.shape[0]

    # Add demographics
    patient_freq_matrix = add_demographic_to_freq_matrix(train_data, patient_freq_matrix, args.max_len)
    patient_freq_matrix_test = add_demographic_to_freq_matrix(test_data, patient_freq_matrix_test, args.max_len)

    for th in [1, 5, 25, 100]:
        report_feature_frequncy(patient_freq_matrix, report_threshold=th)

    # ===
    # ML Development: Train and test set
    # ===
    # Prepare data for model training
    X = vstack([patient_freq_matrix, patient_freq_matrix_test])
    Y = np.hstack(
        [np.array(train_data["label"].tolist()), np.array(test_data["label"].tolist())]
    )
    
    # Split data into train and test based on original dataset definitions
    X_train = patient_freq_matrix
    X_test = patient_freq_matrix_test
    y_train = np.array(train_data["label"].tolist())
    y_test = np.array(test_data["label"].tolist())
    
    patient_indices_train = y_train != -1
    patient_indices_test = y_test != -1
    
    X_train = X_train[patient_indices_train]
    X_test = X_test[patient_indices_test]
    y_train = y_train[patient_indices_train]
    y_test = y_test[patient_indices_test]
    
    # ===
    # ML Development: Classifier
    # ===
    if args.model_type == 'LR':
        model = LogisticRegression(
            penalty=params[args.model_type]["penalty"],
            C=params[args.model_type]["C"],
            solver=params[args.model_type]["solver"],
            max_iter=params[args.model_type]["max_iter"],
            random_state=params["random_state"],
            n_jobs=params["n_jobs"]
        )

    elif args.model_type == 'XGB':
        model = XGBClassifier(
            objective="binary:logistic",
            learning_rate=params[args.model_type]["learning_rate"],
            max_depth=params[args.model_type]["max_depth"],
            n_estimators=params[args.model_type]["n_estimators"],
            random_state=params["random_state"],
            n_jobs=params["n_jobs"]
        )
    model.fit(X_train, y_train)

    df_metrics = assess_model_performance(model, X_train, y_train, X_test, y_test, X, Y)
    df_metrics.to_csv(os.path.join(OUTPUT_DIR, "metrics.csv"), index=False)
    print(f"Test results: AUROC={df_metrics['AUROC'].iloc[0]:.4f}, AP={df_metrics['AP'].iloc[0]:.4f}")
    
    # Create a dictionary to hold the predictions, labels, and probabilities
    data_dict = {
        'labels': y_test,
        'preds': model.predict(X_test),
        'probas': model.predict_proba(X_test)
    }
    
    # Save the dictionary to a pickle file
    with open(os.path.join(OUTPUT_DIR, "test_outputs.pkl"), 'wb') as f:
        pickle.dump(data_dict, f)

    # ===
    # ML Development: Feature importance
    # ===
    # Get feature importance scores
    if args.model_type == 'XGB':
        feature_event_tokens_comb = feature_event_tokens + ['Number visits', 'Sex', 'Age (min)', 'Age (max)', 'BMI (min)', 'BMI (max)']
        
        importance = model.get_booster().get_score(importance_type='weight') # weight
        
        if 'id' == feature_event_tokens[0]:
            g = lambda feat: feature_event_tokens_comb[int(''.join([n for n in feat if n.isdigit()]))+1] # +1 due to id
        
        # Convert to DataFrame and sort
        importance_df = pd.DataFrame(importance.items(), columns=['Feature', 'Importance'])
        importance_df = importance_df.sort_values(by='Importance', ascending=False)
        
        if 'id' == feature_event_tokens[0]:
            importance_df['Feature'] = importance_df['Feature'].apply(g)
        
        importance_df.to_csv(os.path.join(OUTPUT_DIR, "feature_importance.csv"), index=False)

    print(">> ML model successfully run!")
    