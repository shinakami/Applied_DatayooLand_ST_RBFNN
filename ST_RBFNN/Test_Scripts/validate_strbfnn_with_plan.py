import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


# =========================================================
# Config
# =========================================================
INPUT_PATH = Path("./st_rbfnn_temp_data/st_rbfnn_input_long.parquet")
WEIGHTS_DIR = Path("./st_rbfnn_results/20260327_165417/weights")
OUTPUT_ROOT = Path("./st_rbfnn_plan_validation_results")

FEATURE_COLS = ["lon", "lat", "sinDOY", "cosDOY"]
WEIGHT_PREFIX = "st_rbfnn_weight_"

PLAN_MAPPING = {
    2: "PRO",
    4: "PRO+",
}


# =========================================================
# Output / Logging
# =========================================================
run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_DIR = OUTPUT_ROOT / run_tag
RUN_DIR.mkdir(parents=True, exist_ok=True)

LOG_PATH = RUN_DIR / f"plan_validation_{run_tag}.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH, encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# =========================================================
# ST-RBFNN
# =========================================================
def rbf_kernel(x, centers, gamma):
    distance = cdist(x, centers, "euclidean")
    return np.exp(-gamma * (distance ** 2))


class ST_RBFNN:
    def __init__(self, num_centers, gamma=1.0, activation="relu"):
        self.num_centers = num_centers
        self.gamma = gamma
        self.centers = None
        self.weights = None
        self.activation = activation
        self.activation_func = self._get_activation(activation)

    def _get_activation(self, activation):
        if activation == "relu":
            return lambda x: np.maximum(0, x)
        elif activation == "sigmoid":
            return lambda x: 1 / (1 + np.exp(-x))
        elif activation == "tanh":
            return lambda x: np.tanh(x)
        else:
            raise ValueError(f"Unsupported activation: {activation}")

    def predict(self, X):
        R = rbf_kernel(X, self.centers, self.gamma)
        R = self.activation_func(R)
        return R @ self.weights

    @classmethod
    def load(cls, path: Path):
        data = np.load(path, allow_pickle=True)
        model = cls(
            num_centers=int(data["num_centers"][0]),
            gamma=float(data["gamma"][0]),
            activation=str(data["activation"][0]),
        )
        model.centers = data["centers"]
        model.weights = data["weights"]
        return model


# =========================================================
# Metrics
# =========================================================
def calc_rmse(y_true, y_pred):
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    if valid.sum() == 0:
        return np.nan
    return float(np.sqrt(np.mean((y_pred[valid] - y_true[valid]) ** 2)))


def calc_bias(y_true, y_pred):
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    if valid.sum() == 0:
        return np.nan
    return float(np.mean(y_pred[valid] - y_true[valid]))


def ape_acc_calc_v2(y_true, y_pred):
    valid = np.isfinite(y_true) & np.isfinite(y_pred) & (np.abs(y_true) > 1e-12)
    if valid.sum() == 0:
        return np.nan

    ape = np.abs((y_pred[valid] - y_true[valid]) / y_true[valid])
    return float((1.0 - np.mean(ape)) * 100.0)


def calc_max_error(y_true, y_pred):
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    if valid.sum() == 0:
        return np.nan
    return float(np.max(y_pred[valid] - y_true[valid]))


def calc_min_error(y_true, y_pred):
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    if valid.sum() == 0:
        return np.nan
    return float(np.min(y_pred[valid] - y_true[valid]))


# =========================================================
# Utility
# =========================================================
def collect_weight_files(weights_dir: Path):
    files = sorted(weights_dir.glob(f"{WEIGHT_PREFIX}*.npz"))
    if not files:
        raise FileNotFoundError(f"找不到權重檔")

    mapping = {}
    for f in files:
        index_name = f.stem.replace(WEIGHT_PREFIX, "")
        mapping[index_name] = f

    return mapping


# =========================================================
# Main
# =========================================================
def main():

    logger.info("讀取 parquet")
    df = pd.read_parquet(INPUT_PATH)

    df["index_date"] = pd.to_datetime(df["index_date"])

    df = df[df["plan_id_fk"].isin(PLAN_MAPPING.keys())].copy()
    df["plan_name"] = df["plan_id_fk"].map(PLAN_MAPPING)

    logger.info(f"資料筆數: {len(df):,}")

    weight_files = collect_weight_files(WEIGHTS_DIR)

    valid_indices = sorted(
        set(df["index_name"].unique()) &
        set(weight_files.keys())
    )

    logger.info(f"可用指數: {valid_indices}")

    models = {}
    for idx in valid_indices:
        models[idx] = ST_RBFNN.load(weight_files[idx])

    metrics_rows = []

    # =====================================================
    # 逐方案計算誤差
    # =====================================================
    for plan_id, plan_name in PLAN_MAPPING.items():

        logger.info(f"處理方案: {plan_name}")

        plan_df = df[df["plan_id_fk"] == plan_id]

        for idx in valid_indices:

            idx_df = plan_df[plan_df["index_name"] == idx]

            if len(idx_df) == 0:
                continue

            valid_mask = (
                idx_df["index_value"].notna() &
                idx_df[FEATURE_COLS].notna().all(axis=1)
            )

            if valid_mask.sum() == 0:
                continue

            X = idx_df.loc[valid_mask, FEATURE_COLS].to_numpy(dtype=float)
            y_true = idx_df.loc[valid_mask, "index_value"].to_numpy(dtype=float)

            model = models[idx]
            y_pred = model.predict(X)

            metrics_rows.append({
                "plan_id_fk": plan_id,
                "plan_name": plan_name,
                "index_name": idx,
                "n_eval": len(y_true),
                "RMSE": calc_rmse(y_true, y_pred),
                "BIAS": calc_bias(y_true, y_pred),
                "APE_ACC": ape_acc_calc_v2(y_true, y_pred),
                "MAX_ERROR": calc_max_error(y_true, y_pred),
                "MIN_ERROR": calc_min_error(y_true, y_pred),
            })

    metrics_df = pd.DataFrame(metrics_rows)

    # =====================================================
    # 輸出 index 級別誤差
    # =====================================================
    metrics_path = RUN_DIR / "plan_index_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig")

    logger.info(f"輸出: {metrics_path}")

    # =====================================================
    # summary
    # =====================================================
    summary_rows = []

    for plan_id, plan_name in PLAN_MAPPING.items():

        sub = metrics_df[metrics_df["plan_id_fk"] == plan_id]

        if len(sub) == 0:
            continue

        summary_rows.append({
            "plan_id_fk": plan_id,
            "plan_name": plan_name,
            "weighted_RMSE": np.average(sub["RMSE"], weights=sub["n_eval"]),
            "weighted_BIAS": np.average(sub["BIAS"], weights=sub["n_eval"]),
            "weighted_APE_ACC": np.average(sub["APE_ACC"], weights=sub["n_eval"]),
            "MAX_ERROR": sub["MAX_ERROR"].max(),
            "MIN_ERROR": sub["MIN_ERROR"].min(),
        })

    summary_df = pd.DataFrame(summary_rows)

    summary_path = RUN_DIR / "plan_summary_metrics.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    logger.info(f"輸出: {summary_path}")

    logger.info("完成")


if __name__ == "__main__":
    main()