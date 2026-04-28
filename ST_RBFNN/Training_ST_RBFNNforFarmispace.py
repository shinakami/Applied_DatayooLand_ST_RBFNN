import logging
import pickle
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pymysql
import rasterio
from pymysql.cursors import Cursor
from rasterio.transform import xy
from scipy.spatial.distance import cdist
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


# =========================================================
# User Config
# =========================================================
DB_CONFIG = {
    "host": "192.168.1.106",
    "port": 6627,
    "user": "farmi-space-user",
    "password": "fs82910273",
    "database": "farmi_space",
    "charset": "utf8mb4",
    "cursorclass": Cursor,
    "connect_timeout": 10,
    "read_timeout": 60,
    "write_timeout": 60,
    "autocommit": True,
}

ROOT_DIR = Path("/mnt/layer_data_68/farmispace")
OUTPUT_ROOT = Path("./st_rbfnn_pixel_outputs")
RUN_TAG = datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_DIR = OUTPUT_ROOT / RUN_TAG

INDEX_DATA_DIR = RUN_DIR / "index_data_chunks"
WEIGHTS_DIR = RUN_DIR / "weights"
RESULTS_DIR = RUN_DIR / "results"
LOG_PATH = RUN_DIR / "run.log"

TARGET_INDICES = [
    "CCCI", "MSAVI2", "NDRE", "NDVI", "NDWI", "NDWI2",
    "SMMRS", "SM_AI_15", "SM_AI_30", "SOC_AI_15", "SOC_REG", "TOSAI"
]

SAT_PRIORITY = ["sen2", "planet"]

# DB chunking
LAND_CHUNK_SIZE = 500
DATE_START = None

USE_TODAY = True
if USE_TODAY:
    DATE_END = datetime.now().strftime("%Y-%m-%d")
else:
    DATE_END = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")

DB_MAX_RETRY = 3
DB_RETRY_SLEEP_SEC = 5

# Pixel-level controls
MAX_PIXELS_PER_TIF = 100
MAX_ROWS_PER_INDEX = 5000
MIN_ROWS_PER_INDEX = 200

VALID_MIN = None
VALID_MAX = None
NODATA_FALLBACK = [-9999, -32768, 32767]

# ST-RBFNN controls
TEST_SIZE = 0.2
RANDOM_STATE = 42
NUM_CENTERS = 30
RIDGE_LAMBDA = 1e-6
USE_KMEANS_CENTERS = True
PHI_BATCH_SIZE = 2000

# Logging frequency
PRINT_EVERY_DB_ROWS = 5000
PRINT_EVERY_TIFFS = 200


# =========================================================
# Setup
# =========================================================
def setup_dirs() -> None:
    INDEX_DATA_DIR.mkdir(parents=True, exist_ok=True)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("st_rbfnn_pixel_train")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s")

    fh = logging.FileHandler(LOG_PATH, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)

    sh = logging.StreamHandler()
    sh.setLevel(logging.INFO)
    sh.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


# =========================================================
# SQL
# =========================================================
def build_common_filters() -> str:
    index_list_sql = ", ".join(f"'{idx}'" for idx in TARGET_INDICES)

    filters = f"""
      AND fli.out_of_service = 0
      AND fli.partial = 0
      AND fli.deleted_tag = 0
      AND sgi.index_name IN ({index_list_sql})
      AND CAST(sgi.cloud AS UNSIGNED) = 0
    """

    if DATE_START is not None:
        filters += f"\n      AND sgi.index_date >= '{DATE_START}'"
    if DATE_END is not None:
        filters += f"\n      AND sgi.index_date <= '{DATE_END}'"

    return filters


def get_land_id_range() -> Tuple[int, int]:
    sql = """
    SELECT
        MIN(land_id) AS min_land_id,
        MAX(land_id) AS max_land_id
    FROM farmi_space.field_land_info
    WHERE out_of_service = 0
      AND partial = 0
      AND deleted_tag = 0
    """
    with pymysql.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cursor:
            cursor.execute(sql)
            row = cursor.fetchone()

    if not row or row[0] is None or row[1] is None:
        raise RuntimeError("No valid land_id range found.")

    return int(row[0]), int(row[1])


def build_land_range_sql(land_start: int, land_end: int) -> str:
    filters = build_common_filters()

    sql = f"""
    SELECT
        fli.land_id,
        sgi.index_date,
        sgi.index_name
    FROM farmi_space.field_land_info AS fli
    JOIN farmi_space.satellite_grid_index_and_date AS sgi
        ON fli.land_id = sgi.land_id_fk
    WHERE fli.land_id BETWEEN {land_start} AND {land_end}
    {filters}
    ORDER BY fli.land_id, sgi.index_name, sgi.index_date
    """
    return sql


def fetch_rows_with_retry(
    sql: str,
    logger: logging.Logger,
    max_retry: int = DB_MAX_RETRY,
    sleep_sec: int = DB_RETRY_SLEEP_SEC,
):
    for attempt in range(1, max_retry + 1):
        try:
            with pymysql.connect(**DB_CONFIG) as conn:
                with conn.cursor() as cursor:
                    cursor.execute(sql)
                    rows = cursor.fetchall()
            return rows
        except pymysql.err.OperationalError as e:
            logger.warning(
                "DB fetch failed attempt %s/%s | error=%s",
                attempt, max_retry, e
            )
            if attempt == max_retry:
                raise
            time.sleep(sleep_sec)


# =========================================================
# TIF path resolver
# =========================================================
def resolve_tif_path(root: Path, land_id: int, index_name: str, index_date) -> Optional[Path]:
    """
    依既定資料夾結構直接組路徑，不建立全域 tif 索引。
    優先順序：sen2 > planet
    """
    date_str = str(index_date)
    filename = f"{date_str}_1m.tif"

    for sat_name in SAT_PRIORITY:
        tif_path = root / f"land_{land_id}" / index_name / sat_name / filename
        if tif_path.is_file():
            return tif_path

    return None


# =========================================================
# TIF helpers
# =========================================================
def sample_valid_pixels_from_tif(
    tif_path: Path,
    land_id: int,
    index_name: str,
    index_date,
    max_pixels_per_tif: Optional[int],
    random_state: int,
) -> Optional[Dict[str, np.ndarray]]:
    """
    回傳 numpy arrays dict，而不是小 DataFrame
    """
    with rasterio.open(tif_path) as src:
        arr = src.read(1).astype(np.float32)

        mask = np.isfinite(arr)

        if src.nodata is not None:
            mask &= arr != src.nodata

        for bad in NODATA_FALLBACK:
            mask &= arr != bad

        if VALID_MIN is not None:
            mask &= arr >= VALID_MIN
        if VALID_MAX is not None:
            mask &= arr <= VALID_MAX

        rows, cols = np.where(mask)
        if len(rows) == 0:
            return None

        values = arr[rows, cols]

        if max_pixels_per_tif is not None and len(rows) > max_pixels_per_tif:
            rng = np.random.default_rng(
                abs(hash((str(tif_path), random_state))) % (2**32)
            )
            choose_idx = rng.choice(len(rows), size=max_pixels_per_tif, replace=False)
            rows = rows[choose_idx]
            cols = cols[choose_idx]
            values = values[choose_idx]

        xs, ys = xy(src.transform, rows, cols, offset="center")
        xs = np.asarray(xs, dtype=np.float32)
        ys = np.asarray(ys, dtype=np.float32)

        date_str = str(index_date)
        dt = pd.to_datetime(date_str)
        doy = np.float32(dt.dayofyear)
        sin_doy = np.float32(np.sin(2 * np.pi * doy / 365.25))
        cos_doy = np.float32(np.cos(2 * np.pi * doy / 365.25))

        n = len(rows)

        return {
            "land_id": np.full(n, land_id, dtype=np.int32),
            "index_date": np.full(n, date_str, dtype=object),
            "index_name": np.full(n, index_name, dtype=object),
            "pixel_row": rows.astype(np.int32),
            "pixel_col": cols.astype(np.int32),
            "x": xs,
            "y": ys,
            "index_value": values.astype(np.float32),
            "file_path": np.full(n, str(tif_path), dtype=object),
            "sinDOY": np.full(n, sin_doy, dtype=np.float32),
            "cosDOY": np.full(n, cos_doy, dtype=np.float32),
        }


def merge_array_dicts(items: List[Dict[str, np.ndarray]]) -> pd.DataFrame:
    merged = {
        key: np.concatenate([item[key] for item in items])
        for key in items[0].keys()
    }
    return pd.DataFrame(merged)


# =========================================================
# Disk writing by index
# =========================================================
def append_index_chunk(df: pd.DataFrame, index_name: str, chunk_id: int) -> None:
    out_path = INDEX_DATA_DIR / f"{index_name}_chunk_{chunk_id:06d}.parquet"
    df.to_parquet(out_path, index=False)


def build_pixel_training_files(logger: logging.Logger) -> None:
    logger.info("Start building pixel-level training chunk files (WITH chunk cache)...")

    min_land_id, max_land_id = get_land_id_range()
    total_span = max_land_id - min_land_id + 1
    total_chunks = (total_span + LAND_CHUNK_SIZE - 1) // LAND_CHUNK_SIZE

    logger.info(
        "land_id range: min=%s, max=%s, total_chunks=%s",
        min_land_id, max_land_id, total_chunks
    )

    processed_db_rows = 0
    found_tifs = 0
    missing_tifs = 0
    empty_tifs = 0
    total_pixel_rows = 0
    chunk_file_counter = 0

    t0 = time.time()

    for chunk_idx in range(total_chunks):
        land_start = min_land_id + chunk_idx * LAND_CHUNK_SIZE
        land_end = min(land_start + LAND_CHUNK_SIZE - 1, max_land_id)

        logger.info(
            "Chunk %s/%s | land_id %s ~ %s",
            chunk_idx + 1, total_chunks, land_start, land_end
        )

        sql = build_land_range_sql(land_start, land_end)

        try:
            rows = fetch_rows_with_retry(sql, logger)
        except Exception as e:
            logger.error(
                "Skip chunk %s/%s because DB fetch failed | land_id %s ~ %s | error=%s",
                chunk_idx + 1, total_chunks, land_start, land_end, e
            )
            continue

        logger.info(
            "Chunk %s/%s fetched DB rows = %s",
            chunk_idx + 1, total_chunks, len(rows)
        )

        # chunk-level path cache
        path_cache: Dict[Tuple[int, str, str], Optional[Path]] = {}
        cache_hit = 0
        cache_miss = 0

        index_buffers: Dict[str, List[Dict[str, np.ndarray]]] = {
            idx: [] for idx in TARGET_INDICES
        }

        for row in rows:
            land_id, index_date, index_name = row
            processed_db_rows += 1

            cache_key = (land_id, index_name, str(index_date))

            if cache_key in path_cache:
                tif_path = path_cache[cache_key]
                cache_hit += 1
            else:
                tif_path = resolve_tif_path(ROOT_DIR, land_id, index_name, index_date)
                path_cache[cache_key] = tif_path
                cache_miss += 1

            if tif_path is None:
                missing_tifs += 1
                continue

            found_tifs += 1

            try:
                pixel_dict = sample_valid_pixels_from_tif(
                    tif_path=tif_path,
                    land_id=land_id,
                    index_name=index_name,
                    index_date=index_date,
                    max_pixels_per_tif=MAX_PIXELS_PER_TIF,
                    random_state=RANDOM_STATE,
                )
            except Exception as e:
                logger.warning("Failed reading tif: %s | error=%s", tif_path, e)
                continue

            if pixel_dict is None:
                empty_tifs += 1
                continue

            index_buffers[index_name].append(pixel_dict)
            total_pixel_rows += len(pixel_dict["index_value"])

            if found_tifs % PRINT_EVERY_TIFFS == 0:
                elapsed = time.time() - t0
                rate = total_pixel_rows / elapsed if elapsed > 0 else 0
                logger.info(
                    "tifs_found=%s | pixel_rows=%s | missing_tifs=%s | empty_tifs=%s | speed=%.1f pixel_rows/s | cache_hit=%s | cache_miss=%s",
                    found_tifs, total_pixel_rows, missing_tifs, empty_tifs, rate, cache_hit, cache_miss
                )

            if processed_db_rows % PRINT_EVERY_DB_ROWS == 0:
                logger.info(
                    "processed_db_rows=%s | found_tifs=%s | missing_tifs=%s | total_pixel_rows=%s | cache_hit=%s | cache_miss=%s",
                    processed_db_rows, found_tifs, missing_tifs, total_pixel_rows, cache_hit, cache_miss
                )

        for index_name, items in index_buffers.items():
            if not items:
                continue
            merged = merge_array_dicts(items)
            append_index_chunk(merged, index_name, chunk_file_counter)
            chunk_file_counter += 1

        logger.info(
            "Chunk %s/%s done | cache_size=%s | cache_hit=%s | cache_miss=%s",
            chunk_idx + 1, total_chunks, len(path_cache), cache_hit, cache_miss
        )

        del index_buffers
        del path_cache

    logger.info("Finished building parquet chunk files.")


def load_index_dataframe(index_name: str, logger: logging.Logger) -> pd.DataFrame:
    files = sorted(INDEX_DATA_DIR.glob(f"{index_name}_chunk_*.parquet"))
    if not files:
        return pd.DataFrame()

    logger.info("Loading %s chunk files for index=%s", len(files), index_name)
    dfs = [pd.read_parquet(fp) for fp in files]
    df = pd.concat(dfs, ignore_index=True)
    return df


# =========================================================
# ST-RBFNN
# =========================================================
@dataclass
class STRBFNNModel:
    centers: np.ndarray
    gamma: float
    weights: np.ndarray
    feature_mean: np.ndarray
    feature_std: np.ndarray
    feature_cols: List[str]


def standardize_fit(X: np.ndarray):
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    Xs = (X - mean) / std
    return Xs, mean, std


def standardize_transform(X: np.ndarray, mean: np.ndarray, std: np.ndarray):
    std_safe = std.copy()
    std_safe[std_safe == 0] = 1.0
    return (X - mean) / std_safe


def select_centers(X: np.ndarray, num_centers: int, random_state: int) -> np.ndarray:
    num_centers = min(num_centers, len(X))
    if num_centers <= 0:
        raise ValueError("num_centers must be > 0")

    if USE_KMEANS_CENTERS and len(X) >= num_centers:
        kmeans_input_size = min(len(X), 50000)
        if len(X) > kmeans_input_size:
            rng = np.random.default_rng(random_state)
            pick = rng.choice(len(X), size=kmeans_input_size, replace=False)
            X_fit = X[pick]
        else:
            X_fit = X

        km = MiniBatchKMeans(
            n_clusters=num_centers,
            random_state=random_state,
            batch_size=min(4096, len(X_fit)),
            n_init=3,
        )
        km.fit(X_fit)
        return km.cluster_centers_.astype(np.float32)

    rng = np.random.default_rng(random_state)
    idx = rng.choice(len(X), size=num_centers, replace=False)
    return X[idx].astype(np.float32)


def estimate_gamma(centers: np.ndarray) -> float:
    if len(centers) < 2:
        return 1.0

    dists = cdist(centers, centers, metric="euclidean")
    dists = dists[np.triu_indices_from(dists, k=1)]
    dists = dists[np.isfinite(dists)]
    dists = dists[dists > 0]

    if dists.size == 0:
        return 1.0

    median_dist = np.median(dists)
    gamma = 1.0 / (2.0 * (median_dist ** 2))
    if not np.isfinite(gamma) or gamma <= 0:
        gamma = 1.0
    return float(gamma)


def rbf_design_matrix_batched(
    X: np.ndarray,
    centers: np.ndarray,
    gamma: float,
    batch_size: int = PHI_BATCH_SIZE,
) -> np.ndarray:
    parts = []
    for start in range(0, len(X), batch_size):
        end = min(start + batch_size, len(X))
        d2 = cdist(X[start:end], centers, metric="sqeuclidean")
        phi = np.exp(-gamma * d2).astype(np.float32)
        phi = np.hstack([np.ones((phi.shape[0], 1), dtype=np.float32), phi])
        parts.append(phi)
    return np.vstack(parts)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))

    if len(y_true) > 1 and np.std(y_true) > 0 and np.std(y_pred) > 0:
        pearson_r = float(np.corrcoef(y_true, y_pred)[0, 1])
    else:
        pearson_r = np.nan

    bias = float(np.mean(y_pred - y_true))
    mean_true = float(np.mean(np.abs(y_true)))
    rrmse = float(rmse / mean_true) if mean_true != 0 else np.nan

    return {
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
        "Pearson_r": pearson_r,
        "Bias": bias,
        "rRMSE": rrmse,
        "N": int(len(y_true)),
    }


def fit_strbfnn(
    df_index: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    num_centers: int,
    ridge_lambda: float,
    random_state: int,
):
    df_index = df_index.copy().reset_index(drop=True)

    if MAX_ROWS_PER_INDEX is not None and len(df_index) > MAX_ROWS_PER_INDEX:
        df_index = df_index.sample(
            n=MAX_ROWS_PER_INDEX,
            random_state=random_state
        ).reset_index(drop=True)

    if len(df_index) < MIN_ROWS_PER_INDEX:
        raise ValueError(f"Rows too few for training: {len(df_index)}")

    X = df_index[feature_cols].to_numpy(dtype=np.float32)
    y = df_index[target_col].to_numpy(dtype=np.float32)

    X_train, X_val, y_train, y_val, _, df_val = train_test_split(
        X, y, df_index,
        test_size=TEST_SIZE,
        random_state=random_state,
        shuffle=True
    )

    X_train_s, mean, std = standardize_fit(X_train)
    X_val_s = standardize_transform(X_val, mean, std)

    centers = select_centers(X_train_s, num_centers, random_state)
    gamma = estimate_gamma(centers)

    Phi_train = rbf_design_matrix_batched(X_train_s, centers, gamma)
    Phi_val = rbf_design_matrix_batched(X_val_s, centers, gamma)

    I = np.eye(Phi_train.shape[1], dtype=np.float32)
    A = Phi_train.T @ Phi_train + ridge_lambda * I
    b = Phi_train.T @ y_train
    weights = np.linalg.solve(A, b).astype(np.float32)

    y_pred = Phi_val @ weights
    metrics = compute_metrics(y_val, y_pred)

    model = STRBFNNModel(
        centers=centers.astype(np.float32),
        gamma=float(gamma),
        weights=weights.astype(np.float32),
        feature_mean=mean.astype(np.float32),
        feature_std=std.astype(np.float32),
        feature_cols=feature_cols,
    )

    val_result = df_val.copy()
    val_result["y_true"] = y_val.astype(np.float32)
    val_result["y_pred"] = y_pred.astype(np.float32)
    val_result["error"] = (val_result["y_pred"] - val_result["y_true"]).astype(np.float32)

    return model, val_result, metrics


def save_model(model: STRBFNNModel, out_path: Path) -> None:
    payload = {
        "centers": model.centers,
        "gamma": model.gamma,
        "weights": model.weights,
        "feature_mean": model.feature_mean,
        "feature_std": model.feature_std,
        "feature_cols": model.feature_cols,
    }
    with open(out_path, "wb") as f:
        pickle.dump(payload, f)


# =========================================================
# Main
# =========================================================
def main() -> None:
    setup_dirs()
    logger = setup_logger()

    logger.info("RUN_DIR = %s", RUN_DIR)
    logger.info("ROOT_DIR = %s", ROOT_DIR)
    logger.info("TARGET_INDICES = %s", TARGET_INDICES)
    logger.info("LAND_CHUNK_SIZE = %s", LAND_CHUNK_SIZE)
    logger.info("MAX_PIXELS_PER_TIF = %s", MAX_PIXELS_PER_TIF)
    logger.info("MAX_ROWS_PER_INDEX = %s", MAX_ROWS_PER_INDEX)
    logger.info("NUM_CENTERS = %s", NUM_CENTERS)
    logger.info("DATE_START = %s", DATE_START)
    logger.info("DATE_END = %s", DATE_END)

    build_pixel_training_files(logger)

    feature_cols = ["x", "y", "sinDOY", "cosDOY"]
    target_col = "index_value"

    metrics_records = []

    for index_name in TARGET_INDICES:
        df_idx = load_index_dataframe(index_name, logger)

        if df_idx.empty:
            logger.warning("Skip %s because no rows available.", index_name)
            continue

        logger.info("Training index=%s | rows=%s", index_name, len(df_idx))

        try:
            model, val_result, metrics = fit_strbfnn(
                df_index=df_idx,
                feature_cols=feature_cols,
                target_col=target_col,
                num_centers=NUM_CENTERS,
                ridge_lambda=RIDGE_LAMBDA,
                random_state=RANDOM_STATE,
            )

            weight_path = WEIGHTS_DIR / f"st_rbfnn_weight_{index_name}.pkl"
            val_path = RESULTS_DIR / f"validation_predictions_{index_name}.parquet"

            save_model(model, weight_path)
            val_result.to_parquet(val_path, index=False)

            metrics_row = {
                "index_name": index_name,
                "rows_total": len(df_idx),
                "num_centers": int(model.centers.shape[0]),
                "gamma": model.gamma,
                **metrics,
                "weight_path": str(weight_path),
                "validation_path": str(val_path),
            }
            metrics_records.append(metrics_row)

            logger.info(
                "Finished %s | RMSE=%.6f | MAE=%.6f | R2=%.6f | r=%.6f",
                index_name,
                metrics["RMSE"],
                metrics["MAE"],
                metrics["R2"],
                metrics["Pearson_r"],
            )

        except Exception as e:
            logger.exception("Training failed for index=%s | error=%s", index_name, e)

        del df_idx

    metrics_df = pd.DataFrame(metrics_records)
    metrics_csv = RESULTS_DIR / "validation_metrics_summary.csv"
    metrics_parquet = RESULTS_DIR / "validation_metrics_summary.parquet"

    metrics_df.to_csv(metrics_csv, index=False, encoding="utf-8-sig")
    metrics_df.to_parquet(metrics_parquet, index=False)

    logger.info("Saved metrics summary to: %s", metrics_csv)
    logger.info("All done.")


if __name__ == "__main__":
    main()