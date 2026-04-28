import json
import logging
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist


# =========================================================
# Config
# =========================================================
INPUT_PATH = Path("./st_rbfnn_temp_data/st_rbfnn_input_long.parquet")
WEIGHTS_DIR = Path("./st_rbfnn_results/20260327_165417/weights")
OUTPUT_ROOT = Path("./st_rbfnn_validation_results")

RANDOM_SEED = 42
FEATURE_COLS = ["lon", "lat", "sinDOY", "cosDOY"]
MASK_MONTHS = [1, 2, 3, 4]

MIN_POINTS_PER_WINDOW = 5
MIN_EXISTING_POINTS_PER_INDEX = 20
MIN_DATE_SPAN_DAYS = 120

WEIGHT_PREFIX = "st_rbfnn_weight_"


# =========================================================
# Output / Logging
# =========================================================
run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_DIR = OUTPUT_ROOT / run_tag
FIG_TS_DIR = RUN_DIR / "timeseries_plots"

RUN_DIR.mkdir(parents=True, exist_ok=True)
FIG_TS_DIR.mkdir(parents=True, exist_ok=True)

LOG_PATH = RUN_DIR / f"validation_{run_tag}.log"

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
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    if valid.sum() == 0:
        return np.nan
    return float(np.sqrt(np.mean((y_pred[valid] - y_true[valid]) ** 2)))


def calc_bias(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    if valid.sum() == 0:
        return np.nan
    return float(np.mean(y_pred[valid] - y_true[valid]))


def ape_acc_calc_v2(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    valid = np.isfinite(y_true) & np.isfinite(y_pred) & (np.abs(y_true) > 1e-12)
    if valid.sum() == 0:
        return np.nan

    ape = np.abs((y_pred[valid] - y_true[valid]) / y_true[valid])
    return float((1.0 - np.mean(ape)) * 100.0)


def calc_max_error(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    if valid.sum() == 0:
        return np.nan
    err = y_pred[valid] - y_true[valid]
    return float(np.max(err))


def calc_min_error(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    if valid.sum() == 0:
        return np.nan
    err = y_pred[valid] - y_true[valid]
    return float(np.min(err))


# =========================================================
# Utility
# =========================================================
def collect_weight_files(weights_dir: Path):
    files = sorted(weights_dir.glob(f"{WEIGHT_PREFIX}*.npz"))
    if not files:
        raise FileNotFoundError(f"在 {weights_dir} 找不到權重檔")

    mapping = {}
    for f in files:
        index_name = f.stem.replace(WEIGHT_PREFIX, "")
        mapping[index_name] = f
    return mapping


def choose_random_land(df, valid_indices):
    candidate_land_ids = []

    for land_id, g_land in df.groupby("land_id"):
        ok = True

        for idx in valid_indices:
            g_idx = g_land[
                (g_land["index_name"] == idx) &
                (g_land["index_value"].notna())
            ].copy()

            if len(g_idx) < MIN_EXISTING_POINTS_PER_INDEX:
                ok = False
                break

            span_days = (g_idx["index_date"].max() - g_idx["index_date"].min()).days
            if span_days < MIN_DATE_SPAN_DAYS:
                ok = False
                break

        if ok:
            candidate_land_ids.append(land_id)

    if not candidate_land_ids:
        raise RuntimeError("找不到符合條件的 land_id")

    return random.choice(candidate_land_ids)


def pick_mask_window(existing_dates, months, min_points=5):
    existing_dates = pd.to_datetime(
        pd.Series(existing_dates).dropna().sort_values().unique()
    )
    if len(existing_dates) == 0:
        return None, None, None

    max_date = existing_dates.max()
    candidates = []

    for start_d in existing_dates:
        end_d = pd.Timestamp(start_d) + pd.DateOffset(months=months)
        if end_d <= max_date:
            mask_dates = existing_dates[
                (existing_dates >= start_d) & (existing_dates < end_d)
            ]
            if len(mask_dates) >= min_points:
                candidates.append((pd.Timestamp(start_d), pd.Timestamp(end_d), mask_dates))

    if not candidates:
        return None, None, None

    return random.choice(candidates)


# =========================================================
# Plotting
# =========================================================
def make_timeseries_plot(
    full_df,
    eval_df,
    y_pred,
    index_name,
    mask_months,
    land_id,
    mask_start,
    mask_end,
    save_path
):
    """
    只顯示挖空區間內的日期範圍
    """
    full_df = full_df.sort_values("index_date").copy()
    eval_df = eval_df.sort_values("index_date").copy()

    plot_start = pd.Timestamp(mask_start)
    plot_end = pd.Timestamp(mask_end)

    plot_df = full_df[
        (full_df["index_date"] >= plot_start) &
        (full_df["index_date"] < plot_end)
    ].copy()

    pred_df = eval_df[["index_date"]].copy()
    pred_df["y_pred"] = np.asarray(y_pred, dtype=float)
    pred_df = pred_df[
        (pred_df["index_date"] >= plot_start) &
        (pred_df["index_date"] < plot_end)
    ].copy()

    plt.figure(figsize=(12, 5))

    plt.scatter(
        plot_df["index_date"],
        plot_df["index_value"],
        s=24,
        alpha=0.9,
        label="True Value"
    )

    plt.axvspan(plot_start, plot_end, alpha=0.18, label="Masked Period")

    plt.scatter(
        pred_df["index_date"],
        pred_df["y_pred"],
        s=34,
        alpha=0.95,
        label="Predicted Value"
    )

    plt.xlim(plot_start, plot_end)
    plt.xlabel("Date")
    plt.ylabel(index_name)
    plt.title(
        f"Land {land_id} | {index_name} | Mask {mask_months} month(s)\n"
        f"Masked: {plot_start.date()} to {(plot_end - pd.Timedelta(days=1)).date()}"
    )
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()


# =========================================================
# Main
# =========================================================
def main():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    logger.info("讀取 parquet...")
    df = pd.read_parquet(INPUT_PATH)

    required_cols = {
        "land_id", "lon", "lat", "index_date",
        "sinDOY", "cosDOY", "index_name", "index_value"
    }
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"parquet 缺少必要欄位: {missing}")

    df["index_date"] = pd.to_datetime(df["index_date"])
    df = df.sort_values(["land_id", "index_name", "index_date"]).reset_index(drop=True)

    if not WEIGHTS_DIR.exists():
        raise FileNotFoundError(f"權重資料夾不存在: {WEIGHTS_DIR}")

    logger.info(f"使用權重資料夾: {WEIGHTS_DIR}")
    weight_files = collect_weight_files(WEIGHTS_DIR)

    parquet_indices = set(df["index_name"].dropna().unique())
    model_indices = set(weight_files.keys())
    valid_indices = sorted(parquet_indices & model_indices)

    if not valid_indices:
        raise RuntimeError("parquet 裡的指數名稱和權重檔沒有交集")

    logger.info(f"可驗證指數: {valid_indices}")

    models = {}
    for idx in valid_indices:
        models[idx] = ST_RBFNN.load(weight_files[idx])
        logger.info(
            f"載入模型: {idx} | centers={models[idx].centers.shape}, "
            f"weights={models[idx].weights.shape}, gamma={models[idx].gamma}, "
            f"activation={models[idx].activation}"
        )

    land_id = choose_random_land(df, valid_indices)
    logger.info(f"隨機選到 land_id = {land_id}")

    land_df = df[df["land_id"] == land_id].copy()
    results = []

    for idx in valid_indices:
        logger.info(f"開始處理 index: {idx}")
        idx_df = land_df[land_df["index_name"] == idx].copy()
        idx_df = idx_df.sort_values("index_date").reset_index(drop=True)

        existing_df = idx_df[idx_df["index_value"].notna()].copy()
        if len(existing_df) < MIN_EXISTING_POINTS_PER_INDEX:
            logger.warning(f"{idx}: 非空資料不足，跳過")
            continue

        model = models[idx]

        for months in MASK_MONTHS:
            picked = pick_mask_window(
                existing_df["index_date"],
                months=months,
                min_points=MIN_POINTS_PER_WINDOW
            )

            if picked[0] is None:
                logger.warning(f"{idx} | {months} 個月: 找不到可挖空區間，跳過")
                continue

            start_d, end_d, _ = picked

            sim_df = idx_df.copy()

            eval_mask = (
                sim_df["index_value"].notna() &
                (sim_df["index_date"] >= start_d) &
                (sim_df["index_date"] < end_d)
            )

            eval_df = sim_df[eval_mask].copy()
            if len(eval_df) < MIN_POINTS_PER_WINDOW:
                logger.warning(f"{idx} | {months} 個月: 挖空後可評估點數不足，跳過")
                continue

            sim_df.loc[eval_mask, "index_value"] = np.nan

            X_eval = eval_df[FEATURE_COLS].to_numpy(dtype=float)
            y_true = eval_df["index_value"].to_numpy(dtype=float)
            y_pred = model.predict(X_eval)

            rmse = calc_rmse(y_true, y_pred)
            bias = calc_bias(y_true, y_pred)
            ape_acc = ape_acc_calc_v2(y_true, y_pred)
            max_err = calc_max_error(y_true, y_pred)
            min_err = calc_min_error(y_true, y_pred)

            result = {
                "land_id": int(land_id),
                "index_name": idx,
                "mask_months": int(months),
                "mask_start": str(start_d.date()),
                "mask_end": str((end_d - pd.Timedelta(days=1)).date()),
                "n_eval": int(len(eval_df)),
                "RMSE": float(rmse),
                "BIAS": float(bias),
                "APE_ACC": None if pd.isna(ape_acc) else float(ape_acc),
                "MAX_ERROR": float(max_err),
                "MIN_ERROR": float(min_err),
            }
            results.append(result)

            logger.info(
                f"{idx} | {months}個月 | n={len(eval_df)} | "
                f"RMSE={rmse:.6f}, BIAS={bias:.6f}, "
                f"APE_ACC={ape_acc}, MAX_ERROR={max_err:.6f}, MIN_ERROR={min_err:.6f}"
            )

            ts_path = FIG_TS_DIR / f"timeseries_land{land_id}_{idx}_{months}months.png"
            make_timeseries_plot(
                full_df=idx_df,
                eval_df=eval_df,
                y_pred=y_pred,
                index_name=idx,
                mask_months=months,
                land_id=land_id,
                mask_start=start_d,
                mask_end=end_d,
                save_path=ts_path
            )

    if not results:
        raise RuntimeError("沒有產生任何驗證結果")

    result_df = pd.DataFrame(results).sort_values(
        ["index_name", "mask_months"]
    ).reset_index(drop=True)

    csv_path = RUN_DIR / "validation_metrics.csv"
    json_path = RUN_DIR / "validation_metrics.json"
    summary_path = RUN_DIR / "summary.json"

    result_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    result_df.to_json(json_path, orient="records", force_ascii=False, indent=2)

    summary = {
        "input_path": str(INPUT_PATH),
        "weights_dir": str(WEIGHTS_DIR),
        "selected_land_id": int(land_id),
        "valid_indices": valid_indices,
        "mask_months": MASK_MONTHS,
        "n_results": int(len(result_df)),
        "timeseries_plot_dir": str(FIG_TS_DIR),
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logger.info(f"已輸出 CSV: {csv_path}")
    logger.info(f"已輸出 JSON: {json_path}")
    logger.info(f"已輸出 Summary: {summary_path}")
    logger.info(f"已輸出 時間序列圖資料夾: {FIG_TS_DIR}")
    logger.info("完成")


if __name__ == "__main__":
    main()