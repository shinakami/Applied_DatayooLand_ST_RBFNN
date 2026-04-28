import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Tuple, Optional, List, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error


# =========================================================
# Fixed Config
# =========================================================
INPUT_PATH = "./st_rbfnn_temp_data/st_rbfnn_input_long.parquet"

RUN_TAG = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR = Path(f"./st_rbfnn_results/{RUN_TAG}")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WEIGHTS_DIR = OUTPUT_DIR / "weights"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

# 單一指數: 例如 "NDVI"
# 多個指數: list[str]
# 全部指數: None
TARGET_INDEX: Optional[Union[str, List[str]]] = [
    'CCCI', 'MSAVI2', 'NDRE', 'NDVI', 'NDWI', 'NDWI2',
    'SMMRS', 'SM_AI_15', 'SM_AI_30', 'SOC_AI_15', 'SOC_REG', 'TOSAI'
]
# TARGET_INDEX = "NDVI"
# TARGET_INDEX = None

NUM_CENTERS = 512
GAMMA = 1.0
ACTIVATION = "relu"

VAL_RATIO = 0.2
RANDOM_SEED = 42

TR_RATE_LOW = 5
TR_RATE_HIGH = 95

LOG_PATH = OUTPUT_DIR / f"run_strbfnn_{RUN_TAG}.log"


# =========================================================
# Logging
# =========================================================
def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("run_strbfnn")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)

    sh = logging.StreamHandler()
    sh.setLevel(logging.INFO)
    sh.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


logger = setup_logger(LOG_PATH)


# =========================================================
# Metrics
# =========================================================
def max_min_error_calc(
    y_pred: np.ndarray,
    y_test: np.ndarray,
    tr_rate_low: float = None,
    tr_rate_high: float = None
) -> Tuple[float, float]:
    pe_array = y_pred - y_test

    if tr_rate_low is not None or tr_rate_high is not None:
        pe_array = pe_array.tolist()
        pe_array.sort()
        n_low, n_high, n_total = 0, len(pe_array), len(pe_array)

        if tr_rate_low is not None:
            n_low = int(np.round(n_total * tr_rate_low / 100))
        if tr_rate_high is not None:
            n_high = int(np.round(n_total * tr_rate_high / 100))

        pe_array = pe_array[n_low:n_high]

    return float(np.max(pe_array)), float(np.min(pe_array))


def ape_acc_calc_v2(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    tr_rate_low: float = None,
    tr_rate_high: float = None
) -> float:
    pe_df = pd.DataFrame({"y_test": y_test, "y_pred": y_pred})
    pe_df["y_test"] = pe_df["y_test"].apply(lambda x: 0.0001 if x == 0.0 else x)
    pe_df["pe_array"] = pe_df["y_pred"] - pe_df["y_test"]
    pe_df = pe_df.sort_values(by="pe_array").reset_index(drop=True)

    if tr_rate_low is not None and tr_rate_high is not None:
        n_total = pe_df.shape[0]
        n_low = int(np.round(n_total * tr_rate_low / 100))
        n_high = int(np.round(n_total * tr_rate_high / 100))
        pe_df = pe_df[n_low:n_high].reset_index(drop=True)

    pe_df["error_rate"] = np.abs(pe_df["pe_array"]) / pe_df["y_test"]
    pe_df["acc_rate"] = pe_df["error_rate"].apply(lambda x: 1.0 - x)
    return float(np.mean(pe_df["acc_rate"]) * 100)


def calc_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true_safe = np.where(y_true == 0, 1e-8, y_true)
    return float(np.mean(np.abs((y_true - y_pred) / y_true_safe)) * 100)


def calc_bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_pred - y_true))


# =========================================================
# Plot
# =========================================================
def save_error_distribution_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metrics: dict,
    target_index: str,
    output_dir: Path
):
    error = y_pred - y_true

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(error, bins=50, alpha=0.8)
    ax.axvline(0.0, linestyle="--", linewidth=1.5, label="Zero Error")
    ax.axvline(metrics["BIAS"], linestyle=":", linewidth=1.5, label="Bias")

    ax.set_title(f"Error Distribution - {target_index}")
    ax.set_xlabel("Prediction Error (y_pred - y_true)")
    ax.set_ylabel("Count")
    ax.legend()

    metric_text = (
        f"RMSE: {metrics['RMSE']:.6f}\n"
        f"MAPE: {metrics['MAPE']:.6f}\n"
        f"APE_ACC: {metrics['APE_ACC']:.6f}\n"
        f"Bias: {metrics['BIAS']:.6f}\n"
        f"MAX_ERROR: {metrics['MAX_ERROR']:.6f}\n"
        f"MIN_ERROR: {metrics['MIN_ERROR']:.6f}"
    )

    ax.text(
        0.98, 0.98, metric_text,
        transform=ax.transAxes,
        ha="right", va="top",
        bbox=dict(boxstyle="round", alpha=0.8)
    )

    fig.tight_layout()

    plot_path = output_dir / f"error_distribution_{target_index}.png"
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)

    return plot_path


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

    def fit(self, X, y):
        n_clusters = min(self.num_centers, len(X))
        if n_clusters < 1:
            raise ValueError("有效訓練樣本不足，無法建立中心點")

        kmeans = KMeans(
            n_clusters=n_clusters,
            random_state=RANDOM_SEED,
            n_init="auto"
        )
        kmeans.fit(X)
        self.centers = kmeans.cluster_centers_

        R = rbf_kernel(X, self.centers, self.gamma)
        R = self.activation_func(R)

        self.weights = np.linalg.pinv(R) @ y

    def predict(self, X):
        R = rbf_kernel(X, self.centers, self.gamma)
        R = self.activation_func(R)
        return R @ self.weights

    def save(self, path: Path):
        np.savez_compressed(
            path,
            centers=self.centers,
            weights=self.weights,
            gamma=np.array([self.gamma]),
            num_centers=np.array([self.num_centers]),
            activation=np.array([self.activation], dtype=object),
        )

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
# Utilities
# =========================================================
def validate_required_columns(df: pd.DataFrame):
    required = [
        "land_id", "lon", "lat", "index_date",
        "sinDOY", "cosDOY", "index_name", "index_value"
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"輸入 parquet 缺少必要欄位: {missing}")


def prepare_data(df: pd.DataFrame, target_index: Optional[str] = None) -> pd.DataFrame:
    df = df.copy()
    validate_required_columns(df)

    if target_index is not None:
        df = df[df["index_name"].astype(str) == str(target_index)].copy()
        if df.empty:
            raise ValueError(f"找不到 index_name = {target_index} 的資料")

    if "plan_id_fk" not in df.columns:
        df["plan_id_fk"] = pd.NA

    df["land_id"] = pd.to_numeric(df["land_id"], errors="coerce").astype("Int64")
    df["plan_id_fk"] = pd.to_numeric(df["plan_id_fk"], errors="coerce").astype("Int64")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["sinDOY"] = pd.to_numeric(df["sinDOY"], errors="coerce")
    df["cosDOY"] = pd.to_numeric(df["cosDOY"], errors="coerce")
    df["index_value"] = pd.to_numeric(df["index_value"], errors="coerce")
    df["index_date"] = pd.to_datetime(df["index_date"], errors="coerce")
    df["index_name"] = df["index_name"].astype("string")

    if "cloud" in df.columns:
        df["cloud"] = pd.to_numeric(df["cloud"], errors="coerce").astype("Int64")
    else:
        df["cloud"] = pd.NA

    df = df.dropna(subset=["lon", "lat", "sinDOY", "cosDOY"])

    if df.empty:
        raise ValueError("資料在清理後為空")

    return df


def make_target_suffix(target_index: Optional[Union[str, List[str]]]) -> str:
    if target_index is None:
        return "all_indices"
    if isinstance(target_index, str):
        return target_index
    if isinstance(target_index, (list, tuple, set)):
        return f"{len(target_index)}indices"
    return "selected_indices"


def run_one_index(df_all: pd.DataFrame, target_index: str):
    logger.info(f"===== 開始處理 index: {target_index} =====")

    df = prepare_data(df_all, target_index)

    X = df[["lon", "lat", "sinDOY", "cosDOY"]].to_numpy(dtype=np.float64)
    y = df["index_value"].to_numpy(dtype=np.float64)

    mask_valid = ~np.isnan(y)
    n_total = len(y)
    n_valid = int(mask_valid.sum())
    n_missing = int((~mask_valid).sum())

    logger.info(f"{target_index} total rows = {n_total:,}")
    logger.info(f"{target_index} valid rows = {n_valid:,}")
    logger.info(f"{target_index} missing rows = {n_missing:,}")
    logger.info(
        f"{target_index} missing ratio = {n_missing / n_total:.4f}"
        if n_total > 0 else f"{target_index} missing ratio = N/A"
    )

    if n_valid < 10:
        logger.warning(f"{target_index} 可用樣本太少，跳過")
        return None, None, None

    X_valid = X[mask_valid]
    y_valid = y[mask_valid]

    indices = np.random.permutation(len(X_valid))
    split_idx = int(len(indices) * (1 - VAL_RATIO))

    if split_idx <= 0 or split_idx >= len(indices):
        logger.warning(f"{target_index} train/val split 不合理，跳過")
        return None, None, None

    train_idx = indices[:split_idx]
    val_idx = indices[split_idx:]

    X_train, y_train = X_valid[train_idx], y_valid[train_idx]
    X_val, y_val = X_valid[val_idx], y_valid[val_idx]

    logger.info(f"{target_index} train size = {len(X_train):,}")
    logger.info(f"{target_index} val size = {len(X_val):,}")

    model = ST_RBFNN(
        num_centers=NUM_CENTERS,
        gamma=GAMMA,
        activation=ACTIVATION
    )
    model.fit(X_train, y_train)

    weight_path = WEIGHTS_DIR / f"st_rbfnn_weight_{target_index}.npz"
    model.save(weight_path)
    logger.info(f"{target_index} 權重已輸出: {weight_path.resolve()}")

    y_pred = model.predict(X_val)

    rmse = float(np.sqrt(mean_squared_error(y_val, y_pred)))
    mape = calc_mape(y_val, y_pred)
    bias = calc_bias(y_val, y_pred)
    ape_acc = ape_acc_calc_v2(
        y_test=y_val,
        y_pred=y_pred,
        tr_rate_low=TR_RATE_LOW,
        tr_rate_high=TR_RATE_HIGH
    )
    max_err, min_err = max_min_error_calc(
        y_pred=y_pred,
        y_test=y_val,
        tr_rate_low=TR_RATE_LOW,
        tr_rate_high=TR_RATE_HIGH
    )

    metrics = {
        "index_name": target_index,
        "RMSE": rmse,
        "MAPE": mape,
        "BIAS": bias,
        "APE_ACC": float(ape_acc),
        "MAX_ERROR": float(max_err),
        "MIN_ERROR": float(min_err),
        "total_rows": int(n_total),
        "valid_rows": int(n_valid),
        "missing_rows": int(n_missing),
        "missing_ratio": float(n_missing / n_total) if n_total > 0 else None,
        "train_size": int(len(X_train)),
        "val_size": int(len(X_val)),
        "num_centers": int(min(NUM_CENTERS, len(X_train))),
        "gamma": float(GAMMA),
        "activation": ACTIVATION,
        "weight_path": str(weight_path.resolve()),
    }

    logger.info(
        f"{target_index} metrics | "
        f"RMSE={rmse:.6f}, MAPE={mape:.6f}, BIAS={bias:.6f}, "
        f"APE_ACC={ape_acc:.6f}, MAX_ERROR={max_err:.6f}, MIN_ERROR={min_err:.6f}"
    )

    plot_path = save_error_distribution_plot(
        y_true=y_val,
        y_pred=y_pred,
        metrics=metrics,
        target_index=target_index,
        output_dir=OUTPUT_DIR
    )
    logger.info(f"{target_index} 誤差分布圖已輸出: {plot_path.resolve()}")

    y_filled = y.copy()
    if n_missing > 0:
        X_missing = X[~mask_valid]
        y_missing_pred = model.predict(X_missing)
        y_filled[~mask_valid] = y_missing_pred
        logger.info(f"{target_index} 已補值筆數 = {len(y_missing_pred):,}")
    else:
        logger.info(f"{target_index} 沒有 NaN，無需補值")

    df_out = df.copy()
    df_out["filled_value"] = y_filled
    df_out["is_inputed"] = ~mask_valid

    keep_cols = [
        "land_id", "plan_id_fk", "cloud", "lon", "lat",
        "index_date", "sinDOY", "cosDOY",
        "index_name", "index_value", "filled_value", "is_inputed"
    ]
    keep_cols = [c for c in keep_cols if c in df_out.columns]
    df_out = df_out[keep_cols].copy()

    logger.info(f"===== 完成處理 index: {target_index} =====")
    return df_out, metrics, str(plot_path.resolve())


def get_target_indices(
    df_all: pd.DataFrame,
    target_index: Optional[Union[str, List[str]]]
) -> List[str]:
    available = (
        df_all["index_name"]
        .dropna()
        .astype(str)
        .sort_values()
        .unique()
        .tolist()
    )

    if not available:
        raise ValueError("找不到任何 index_name")

    if target_index is None:
        return available

    if isinstance(target_index, str):
        if target_index not in available:
            raise ValueError(f"找不到 index_name = {target_index} 的資料")
        return [target_index]

    if isinstance(target_index, (list, tuple, set)):
        target_list = [str(x) for x in target_index]
        missing = [x for x in target_list if x not in available]
        if missing:
            raise ValueError(f"以下 index_name 不存在於資料中: {missing}")
        return target_list

    raise ValueError("TARGET_INDEX 必須是 None、str、或 list/tuple/set of str")


# =========================================================
# Main
# =========================================================
def main():
    logger.info("======================================")
    logger.info("RUN ST-RBFNN START")
    logger.info("======================================")
    logger.info(f"INPUT_PATH = {Path(INPUT_PATH).resolve()}")
    logger.info(f"OUTPUT_DIR = {OUTPUT_DIR.resolve()}")
    logger.info(f"WEIGHTS_DIR = {WEIGHTS_DIR.resolve()}")
    logger.info(f"TARGET_INDEX = {TARGET_INDEX}")
    logger.info(f"NUM_CENTERS = {NUM_CENTERS}")
    logger.info(f"GAMMA = {GAMMA}")
    logger.info(f"ACTIVATION = {ACTIVATION}")
    logger.info(f"VAL_RATIO = {VAL_RATIO}")
    logger.info(f"RANDOM_SEED = {RANDOM_SEED}")
    logger.info(f"TR_RATE_LOW = {TR_RATE_LOW}")
    logger.info(f"TR_RATE_HIGH = {TR_RATE_HIGH}")
    logger.info(f"LOG_PATH = {LOG_PATH.resolve()}")

    np.random.seed(RANDOM_SEED)

    logger.info("讀取 parquet")
    df_all = pd.read_parquet(INPUT_PATH)
    logger.info(f"raw shape = {df_all.shape}")

    validate_required_columns(df_all)

    if "plan_id_fk" not in df_all.columns:
        logger.warning("輸入 parquet 不含 plan_id_fk，將以空欄位處理")
        df_all["plan_id_fk"] = pd.NA

    if "cloud" not in df_all.columns:
        logger.warning("輸入 parquet 不含 cloud，將以空欄位處理")
        df_all["cloud"] = pd.NA

    target_indices = get_target_indices(df_all, TARGET_INDEX)
    logger.info(f"target indices = {target_indices}")

    all_results = []
    all_metrics = []
    all_plots = []
    failed_indices = []

    for idx_name in target_indices:
        try:
            df_result, metrics, plot_path = run_one_index(df_all, idx_name)

            if df_result is not None:
                all_results.append(df_result)

            if metrics is not None:
                all_metrics.append(metrics)

            if plot_path is not None:
                all_plots.append({"index_name": idx_name, "plot_path": plot_path})

        except Exception as e:
            logger.exception(f"處理 {idx_name} 失敗: {e}")
            failed_indices.append({"index_name": idx_name, "error": str(e)})

    if not all_results:
        raise ValueError("沒有任何 index 成功完成補值")

    logger.info("合併所有 index 結果")
    df_final = pd.concat(all_results, ignore_index=True)

    sort_cols = ["land_id", "index_date", "index_name"]
    if "plan_id_fk" in df_final.columns:
        sort_cols.insert(1, "plan_id_fk")

    df_final = df_final.sort_values(sort_cols).reset_index(drop=True)

    target_suffix = make_target_suffix(TARGET_INDEX)
    parquet_path = OUTPUT_DIR / f"filled_{target_suffix}.parquet"
    metrics_path = OUTPUT_DIR / f"metrics_{target_suffix}.json"
    summary_path = OUTPUT_DIR / f"summary_{target_suffix}.json"

    df_final.to_parquet(parquet_path, index=False)

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2, ensure_ascii=False)

    summary = {
        "run_tag": RUN_TAG,
        "input_path": str(Path(INPUT_PATH).resolve()),
        "output_dir": str(OUTPUT_DIR.resolve()),
        "weights_dir": str(WEIGHTS_DIR.resolve()),
        "output_parquet": str(parquet_path.resolve()),
        "target_index": TARGET_INDEX,
        "target_indices_count": len(target_indices),
        "successful_indices_count": len(all_metrics),
        "failed_indices_count": len(failed_indices),
        "failed_indices": failed_indices,
        "plots": all_plots,
        "num_centers": NUM_CENTERS,
        "gamma": GAMMA,
        "activation": ACTIVATION,
        "val_ratio": VAL_RATIO,
        "random_seed": RANDOM_SEED,
        "tr_rate_low": TR_RATE_LOW,
        "tr_rate_high": TR_RATE_HIGH,
        "final_rows": int(len(df_final)),
        "final_missing_original": int(df_final["index_value"].isna().sum()),
        "final_missing_filled_value": int(df_final["filled_value"].isna().sum()),
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    logger.info("======================================")
    logger.info("FINAL OUTPUT")
    logger.info("======================================")
    logger.info(f"filled parquet = {parquet_path.resolve()}")
    logger.info(f"metrics json = {metrics_path.resolve()}")
    logger.info(f"summary json = {summary_path.resolve()}")
    logger.info(f"weights dir = {WEIGHTS_DIR.resolve()}")
    logger.info(f"successful indices = {len(all_metrics)}")
    logger.info(f"failed indices = {len(failed_indices)}")
    logger.info(f"final rows = {len(df_final):,}")
    logger.info("RUN ST-RBFNN END")


if __name__ == "__main__":
    main()