"""
Data loading & preprocessing.

Primary benchmark: NSL-KDD (official KDDTrain+ / KDDTest+ split).
Secondary benchmark: CICIDS2017 (merged CSV, random split since it has
no official train/test partition).

Both loaders return:
    X_train, X_val, X_test : np.ndarray (float32, already scaled)
    y_train, y_val, y_test : np.ndarray (int labels)
    class_names            : list[str]

SMOTE is applied to the TRAIN split only, after the train/val/test split,
to avoid any leakage of synthetic samples into validation/test data.
"""
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

from src import config

# ---------------------------------------------------------------------
# NSL-KDD
# ---------------------------------------------------------------------
NSLKDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty",
]

# Mapping from the ~39 raw NSL-KDD attack labels down to the 5 standard
# coarse categories used throughout the paper / this codebase.
NSLKDD_ATTACK_MAP = {
    "normal": "Normal",
    # DoS
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS", "smurf": "DoS",
    "teardrop": "DoS", "apache2": "DoS", "udpstorm": "DoS", "processtable": "DoS",
    "worm": "DoS", "mailbomb": "DoS",
    # Probe
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe", "satan": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # R2L
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L", "multihop": "R2L",
    "phf": "R2L", "spy": "R2L", "warezclient": "R2L", "warezmaster": "R2L",
    "sendmail": "R2L", "named": "R2L", "snmpgetattack": "R2L", "snmpguess": "R2L",
    "xlock": "R2L", "xsnoop": "R2L", "httptunnel": "R2L",
    # U2R
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R", "rootkit": "U2R",
    "ps": "U2R", "sqlattack": "U2R", "xterm": "U2R",
}

CLASS_ORDER = ["Normal", "DoS", "Probe", "R2L", "U2R"]


def _coarsen_label(raw_label: str) -> str:
    raw_label = raw_label.strip().lower().rstrip(".")
    return NSLKDD_ATTACK_MAP.get(raw_label, "DoS")  # unseen labels default-bucketed to DoS


def load_nslkdd(data_dir=None, verbose=True):
    """Loads the official NSL-KDD Train+/Test+ split, applies coarse
    5-class labeling, one-hot encodes categoricals, min-max scales
    numeric features, and further splits Train+ into train/val (the
    official Test+ is kept untouched as the held-out test set)."""
    data_dir = data_dir or os.path.join(config.DATA_DIR, "nslkdd")
    train_path = os.path.join(data_dir, config.NSLKDD_TRAIN_FILE)
    test_path = os.path.join(data_dir, config.NSLKDD_TEST_FILE)
    for pth in [train_path, test_path]:
        if not os.path.exists(pth):
            raise FileNotFoundError(
                f"Expected NSL-KDD file at {pth}.\n"
                f"Download KDDTrain+.txt / KDDTest+.txt (see README) and place them in {data_dir}/"
            )

    df_train = pd.read_csv(train_path, names=NSLKDD_COLUMNS, header=None)
    df_test = pd.read_csv(test_path, names=NSLKDD_COLUMNS, header=None)
    if verbose:
        print(f"[data] raw NSL-KDD train={df_train.shape}, test={df_test.shape}")

    for df in (df_train, df_test):
        df.drop(columns=["difficulty"], inplace=True)
        df["label"] = df["label"].apply(_coarsen_label)

    # One-hot encode the 3 categorical columns; align columns between train/test
    cat_cols = ["protocol_type", "service", "flag"]
    combined = pd.concat([df_train.drop(columns=["label"]), df_test.drop(columns=["label"])],
                          keys=["train", "test"])
    combined = pd.get_dummies(combined, columns=cat_cols)
    X_train_full = combined.xs("train").values.astype(np.float32)
    X_test = combined.xs("test").values.astype(np.float32)

    le = LabelEncoder()
    le.fit(CLASS_ORDER)
    y_train_full = le.transform(df_train["label"].values)
    y_test = le.transform(df_test["label"].values)

    # Scale using train statistics only
    scaler = MinMaxScaler()
    X_train_full = scaler.fit_transform(X_train_full)
    X_test = scaler.transform(X_test)

    # Carve a validation split out of the official training partition
    val_fraction = config.VAL_SPLIT / (config.TRAIN_SPLIT + config.VAL_SPLIT)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=val_fraction,
        random_state=config.SEED, stratify=y_train_full,
    )

    if verbose:
        print(f"[data] processed shapes -> train={X_train.shape}, val={X_val.shape}, test={X_test.shape}")
        print(f"[data] classes: {list(le.classes_)}")

    return X_train, X_val, X_test, y_train, y_val, y_test, list(le.classes_)


def apply_smote(X_train, y_train, verbose=True):
    from imblearn.over_sampling import SMOTE
    if verbose:
        counts_before = pd.Series(y_train).value_counts().sort_index().to_dict()
        print(f"[smote] class counts before: {counts_before}")
    sm = SMOTE(random_state=config.SEED, k_neighbors=config.SMOTE_K_NEIGHBORS)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    if verbose:
        counts_after = pd.Series(y_res).value_counts().sort_index().to_dict()
        print(f"[smote] class counts after:  {counts_after}")
    return X_res, y_res


# ---------------------------------------------------------------------
# CICIDS2017 (secondary benchmark)
# ---------------------------------------------------------------------
def load_cicids2017(data_dir=None, sample_frac=None, verbose=True):
    """Loads a merged CICIDS2017 CSV (concatenation of the 8 daily CSVs
    from MachineLearningCSV.zip, see README for the exact merge step),
    coarsens the ~15 attack labels to a 5-class scheme comparable to
    NSL-KDD (Normal / DoS-DDoS / Probe-PortScan / WebAttack-Botnet-Infil
    grouped as R2L-like / Heartbleed-rare grouped as U2R-like), and
    returns a random stratified 70/15/15 split (CICIDS2017 has no
    official train/test partition)."""
    data_dir = data_dir or os.path.join(config.DATA_DIR, "cicids2017")
    merged_path = os.path.join(data_dir, "cicids2017_merged.csv")
    if not os.path.exists(merged_path):
        raise FileNotFoundError(
            f"Expected merged CICIDS2017 CSV at {merged_path}.\n"
            f"See README section 'CICIDS2017 setup' for the merge script."
        )

    df = pd.read_csv(merged_path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    if sample_frac:
        df = df.sample(frac=sample_frac, random_state=config.SEED)

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)

    label_map = {
        "BENIGN": "Normal",
        "DoS Hulk": "DoS", "DoS GoldenEye": "DoS", "DoS slowloris": "DoS",
        "DoS Slowhttptest": "DoS", "DDoS": "DoS", "Heartbleed": "U2R",
        "PortScan": "Probe", "FTP-Patator": "R2L", "SSH-Patator": "R2L",
        "Bot": "R2L", "Infiltration": "U2R",
        "Web Attack \x96 Brute Force": "R2L", "Web Attack \x96 XSS": "R2L",
        "Web Attack \x96 Sql Injection": "R2L",
    }
    df["Label"] = df["Label"].map(lambda x: label_map.get(x, "DoS"))

    y_raw = df["Label"].values
    X_raw = df.drop(columns=["Label"]).select_dtypes(include=[np.number]).values.astype(np.float32)

    le = LabelEncoder()
    le.fit(CLASS_ORDER)
    y = le.transform(y_raw)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X_raw, y, test_size=(config.VAL_SPLIT + config.TEST_SPLIT),
        random_state=config.SEED, stratify=y)
    rel_test = config.TEST_SPLIT / (config.VAL_SPLIT + config.TEST_SPLIT)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=rel_test, random_state=config.SEED, stratify=y_temp)

    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    if verbose:
        print(f"[data] CICIDS2017 processed -> train={X_train.shape}, val={X_val.shape}, test={X_test.shape}")

    return X_train, X_val, X_test, y_train, y_val, y_test, list(le.classes_)


def load_dataset(name="nslkdd", **kwargs):
    if name == "nslkdd":
        return load_nslkdd(**kwargs)
    elif name == "cicids2017":
        return load_cicids2017(**kwargs)
    else:
        raise ValueError(f"Unknown dataset '{name}'. Use 'nslkdd' or 'cicids2017'.")
