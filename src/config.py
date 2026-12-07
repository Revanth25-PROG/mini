"""
Central configuration for the Hybrid CNN-Transformer NIDS project.
Edit paths/hyperparameters here; every script imports from this file.
"""
import os

# ---------------------------------------------------------------------
# Paths (edit DATA_DIR to wherever you place the downloaded CSVs)
# ---------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("NIDS_DATA_DIR", os.path.join(PROJECT_ROOT, "data"))
OUTPUT_DIR = os.environ.get("NIDS_OUTPUT_DIR", os.path.join(PROJECT_ROOT, "outputs"))
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")

for d in [DATA_DIR, OUTPUT_DIR, CHECKPOINT_DIR, RESULTS_DIR, FIGURES_DIR]:
    os.makedirs(d, exist_ok=True)

# NSL-KDD file names expected inside DATA_DIR/nslkdd/
NSLKDD_TRAIN_FILE = "KDDTrain+.txt"
NSLKDD_TEST_FILE = "KDDTest+.txt"

# CICIDS2017 folder expected inside DATA_DIR/cicids2017/ containing the
# MachineLearningCSV.zip contents (8 daily CSV files) OR a single merged CSV
# named "cicids2017_merged.csv" (see src/data_utils.py::load_cicids2017).

# ---------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------
SEED = 42

# ---------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------
TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15
USE_SMOTE = True
SMOTE_K_NEIGHBORS = 5

# ---------------------------------------------------------------------
# Model hyperparameters (Hybrid CNN-Transformer)
# ---------------------------------------------------------------------
CNN_CHANNELS = [64, 128]
CNN_KERNEL_SIZE = 3
CNN_DROPOUT = 0.3

TRANSFORMER_LAYERS = 4
TRANSFORMER_HEADS = 8
TRANSFORMER_FF_DIM = 256
TRANSFORMER_DROPOUT = 0.1

FC_HIDDEN = 128
FC_DROPOUT = 0.4

# ---------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------
BATCH_SIZE = 128
MAX_EPOCHS = 50
EARLY_STOP_PATIENCE = 8
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
NUM_WORKERS = 2

DEVICE = "cuda"  # falls back to "cpu" automatically in src/utils.py if unavailable
