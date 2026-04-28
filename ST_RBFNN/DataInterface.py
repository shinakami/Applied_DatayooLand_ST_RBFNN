import json
import math
import ast
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd
import pymysql
import pyarrow as pa
import pyarrow.parquet as pq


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
    "cursorclass": pymysql.cursors.Cursor,
}

# 每批從 satellite 大表讀取的 row 數
SAT_CHUNK_ROWS = 2000

# 指標篩選：None = 全部
TARGET_INDEX_NAMES = ['CCCI', 'MSAVI2', 'NDRE', 'NDVI', 'NDWI', 'NDWI2', 'SMMRS', 'SM_AI_15', 'SM_AI_30', 'SOC_AI_15', 'SOC_REG', 'TOSAI']
# TARGET_INDEX_NAMES = ["NDVI", "NDWI", "NDRE"]

# 日期篩選：None = 不限制
DATE_START = None
# DATE_START = "2024-01-01"

# land_id 篩選模式
# None             -> 全部 land
# int              -> 單一 land
# list[int]        -> 多個 land
LAND_ID_FILTER = None
# LAND_ID_FILTER = 12345
# LAND_ID_FILTER = [12345, 67890, 88888]

# 暫存資料夾
TEMP_DIR = Path("./st_rbfnn_temp_data")
TEMP_DIR.mkdir(parents=True, exist_ok=True)

# 輸出 parquet
OUTPUT_PARQUET = TEMP_DIR / "st_rbfnn_input_long.parquet"

# log 檔
RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_PATH = TEMP_DIR / f"st_rbfnn_etl_{RUN_TIMESTAMP}.log"


# =========================================================
# Logging
# =========================================================
def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("st_rbfnn_etl")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


logger = setup_logger(LOG_PATH)


# =========================================================
# Helpers
# =========================================================
def normalize_land_filter(land_filter):
    """
    回傳:
    - mode: 'all' / 'single' / 'multi'
    - values: list[int]
    """
    if land_filter is None:
        return "all", []

    if isinstance(land_filter, int):
        return "single", [land_filter]

    if isinstance(land_filter, (list, tuple, set)):
        values = [int(x) for x in land_filter]
        if len(values) == 1:
            return "single", values
        return "multi", values

    raise ValueError("LAND_ID_FILTER 必須是 None、int、或 list/tuple/set of int")


def parse_coordinates(coord_text):
    if coord_text is None or pd.isna(coord_text):
        return None

    if isinstance(coord_text, (list, tuple)):
        return coord_text

    try:
        return json.loads(coord_text)
    except Exception:
        try:
            return ast.literal_eval(coord_text)
        except Exception:
            return None


def flatten_points(coords):
    points = []

    def _walk(x):
        if isinstance(x, (list, tuple)):
            if len(x) == 2 and all(isinstance(v, (int, float)) for v in x):
                points.append((float(x[0]), float(x[1])))
            else:
                for item in x:
                    _walk(item)

    _walk(coords)
    return points


def coordinates_to_centroid(coord_text):
    coords = parse_coordinates(coord_text)
    pts = flatten_points(coords)

    if not pts:
        return pd.Series([None, None], index=["lon", "lat"])

    lon = sum(p[0] for p in pts) / len(pts)
    lat = sum(p[1] for p in pts) / len(pts)
    return pd.Series([lon, lat], index=["lon", "lat"])


def add_doy_features(df, date_col="index_date"):
    dt = pd.to_datetime(df[date_col], errors="coerce")
    doy = dt.dt.dayofyear.astype("float32")
    radians = 2.0 * math.pi * doy / 365.0

    df[date_col] = dt
    df["sinDOY"] = radians.map(math.sin).astype("float32")
    df["cosDOY"] = radians.map(math.cos).astype("float32")
    return df


def normalize_output_dtypes(df):
    df["land_id"] = pd.to_numeric(df["land_id"], errors="coerce").astype("Int64")
    df["plan_id_fk"] = pd.to_numeric(df["plan_id_fk"], errors="coerce").astype("Int64")
    df["cloud"] = pd.to_numeric(df["cloud"], errors="coerce").astype("Int64")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce").astype("float32")
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce").astype("float32")
    df["index_value"] = pd.to_numeric(df["index_value"], errors="coerce").astype("float32")
    df["index_name"] = df["index_name"].astype("string")
    df["sinDOY"] = pd.to_numeric(df["sinDOY"], errors="coerce").astype("float32")
    df["cosDOY"] = pd.to_numeric(df["cosDOY"], errors="coerce").astype("float32")
    df["index_date"] = pd.to_datetime(df["index_date"], errors="coerce")
    return df


# =========================================================
# SQL Builders
# =========================================================
def build_land_sql():
    land_mode, land_values = normalize_land_filter(LAND_ID_FILTER)

    sql = """
    SELECT
        fli.land_id,
        vcl.coordinates,
        wi.plan_id_fk
    FROM farmi_space.field_land_info AS fli
    JOIN farmi_space.v_calc_land_list AS vcl
        ON fli.land_id = vcl.land_id
    JOIN farmi_space.land_workspace AS lw
        ON fli.land_id = lw.land_id
    JOIN farmi_space.workspace_info AS wi
        ON lw.workspace_id = wi.workspace_id
    WHERE fli.out_of_service = 0
      AND fli.partial = 0
      AND fli.deleted_tag = 0
    """

    params = []

    if land_mode in ("single", "multi"):
        placeholders = ",".join(["%s"] * len(land_values))
        sql += f" AND fli.land_id IN ({placeholders})"
        params.extend(land_values)

    sql += " ORDER BY fli.land_id"
    return sql, params


def build_satellite_sql():
    land_mode, land_values = normalize_land_filter(LAND_ID_FILTER)

    sql = """
    SELECT
        sgi.land_id_fk AS land_id,
        sgi.index_date,
        sgi.index_name,
        CAST(sgi.cloud AS UNSIGNED) AS cloud,
        sgi.index_value
    FROM farmi_space.satellite_grid_index_and_date AS sgi
    JOIN farmi_space.field_land_info AS fli
        ON sgi.land_id_fk = fli.land_id
    WHERE fli.out_of_service = 0
      AND fli.partial = 0
      AND fli.deleted_tag = 0
    """

    params = []

    if land_mode in ("single", "multi"):
        placeholders = ",".join(["%s"] * len(land_values))
        sql += f" AND sgi.land_id_fk IN ({placeholders})"
        params.extend(land_values)

    if TARGET_INDEX_NAMES:
        placeholders = ",".join(["%s"] * len(TARGET_INDEX_NAMES))
        sql += f" AND sgi.index_name IN ({placeholders})"
        params.extend(TARGET_INDEX_NAMES)

    if DATE_START:
        sql += " AND sgi.index_date >= %s"
        params.append(DATE_START)

    sql += " ORDER BY sgi.land_id_fk, sgi.index_date, sgi.index_name"
    return sql, params


# =========================================================
# ETL
# =========================================================
def build_land_table(conn):
    query_land, land_params = build_land_sql()

    logger.info("開始查詢 land 基本資料")
    logger.info(f"LAND SQL: {query_land}")
    logger.info(f"LAND params: {land_params}")

    df_land = pd.read_sql(query_land, conn, params=land_params)
    logger.info(f"[land] raw shape = {df_land.shape}")

    df_land[["lon", "lat"]] = df_land["coordinates"].apply(coordinates_to_centroid)
    df_land = df_land[["land_id", "plan_id_fk", "lon", "lat"]].drop_duplicates()

    df_land["land_id"] = pd.to_numeric(df_land["land_id"], errors="coerce").astype("Int64")
    df_land["plan_id_fk"] = pd.to_numeric(df_land["plan_id_fk"], errors="coerce").astype("Int64")
    df_land["lon"] = pd.to_numeric(df_land["lon"], errors="coerce").astype("float32")
    df_land["lat"] = pd.to_numeric(df_land["lat"], errors="coerce").astype("float32")

    df_land = df_land.dropna(subset=["land_id"])
    logger.info(f"[land] final shape = {df_land.shape}")

    if len(df_land) > 0:
        logger.info(f"[land] sample:\n{df_land.head(10).to_string(index=False)}")
    else:
        logger.warning("[land] 查無資料")

    return df_land


def stream_to_single_parquet(conn, df_land, output_path):
    sat_sql, sat_params = build_satellite_sql()

    logger.info("開始串流查詢 satellite 資料")
    logger.info(f"SAT SQL: {sat_sql}")
    logger.info(f"SAT params: {sat_params}")

    total_rows = 0
    total_nan = 0
    chunk_idx = 0
    writer = None

    if output_path.exists():
        logger.info(f"舊輸出檔存在，刪除: {output_path}")
        output_path.unlink()

    land_map = df_land.copy()

    sat_iter = pd.read_sql(
        sat_sql,
        conn,
        params=sat_params,
        chunksize=SAT_CHUNK_ROWS,
    )

    try:
        for sat_chunk in sat_iter:
            if sat_chunk.empty:
                continue

            sat_chunk["land_id"] = pd.to_numeric(sat_chunk["land_id"], errors="coerce").astype("Int64")
            sat_chunk["index_value"] = pd.to_numeric(sat_chunk["index_value"], errors="coerce").astype("float32")

            merged = sat_chunk.merge(land_map, on="land_id", how="inner")
            merged = add_doy_features(merged, date_col="index_date")

            df_out = merged[
                [
                    "land_id",
                    "plan_id_fk",
                    "cloud",
                    "lon",
                    "lat",
                    "index_date",
                    "sinDOY",
                    "cosDOY",
                    "index_name",
                    "index_value",
                ]
            ].copy()

            df_out = normalize_output_dtypes(df_out)

            chunk_rows = len(df_out)
            chunk_nan = df_out["index_value"].isna().sum()

            total_rows += chunk_rows
            total_nan += chunk_nan

            table = pa.Table.from_pandas(df_out, preserve_index=False)

            if writer is None:
                writer = pq.ParquetWriter(output_path, table.schema, compression="snappy")

            writer.write_table(table)

            logger.info(
                f"[chunk {chunk_idx}] "
                f"rows={chunk_rows:,}, "
                f"nan={chunk_nan:,}, "
                f"nan_ratio={(chunk_nan / chunk_rows if chunk_rows else 0):.4f}"
            )

            if chunk_idx == 0 and chunk_rows > 0:
                logger.info(f"[chunk {chunk_idx}] sample:\n{df_out.head(10).to_string(index=False)}")

            chunk_idx += 1

            del sat_chunk
            del merged
            del df_out
            del table

    finally:
        if writer is not None:
            writer.close()

    return total_rows, total_nan, chunk_idx


# =========================================================
# Main
# =========================================================
def main():
    logger.info("======================================")
    logger.info("ST-RBFNN ETL START")
    logger.info("======================================")
    logger.info(f"TEMP_DIR = {TEMP_DIR.resolve()}")
    logger.info(f"OUTPUT_PARQUET = {OUTPUT_PARQUET.resolve()}")
    logger.info(f"LOG_PATH = {LOG_PATH.resolve()}")
    logger.info(f"SAT_CHUNK_ROWS = {SAT_CHUNK_ROWS}")
    logger.info(f"TARGET_INDEX_NAMES = {TARGET_INDEX_NAMES}")
    logger.info(f"DATE_START = {DATE_START}")
    logger.info(f"LAND_ID_FILTER = {LAND_ID_FILTER}")

    land_mode, land_values = normalize_land_filter(LAND_ID_FILTER)
    logger.info(f"LAND filter mode = {land_mode}")
    logger.info(f"LAND filter values = {land_values}")

    conn = pymysql.connect(**DB_CONFIG)

    try:
        # 1) land 小表
        df_land = build_land_table(conn)

        if df_land.empty:
            logger.warning("land 小表為空，停止執行")
            return

        # 2) satellite 串流寫入單一 parquet
        total_rows, total_nan, total_chunks = stream_to_single_parquet(
            conn=conn,
            df_land=df_land,
            output_path=OUTPUT_PARQUET
        )

        nan_ratio = (total_nan / total_rows) if total_rows else 0.0

        logger.info("======================================")
        logger.info("FINAL SUMMARY")
        logger.info("======================================")
        logger.info(f"輸出檔案: {OUTPUT_PARQUET}")
        logger.info(f"處理 chunk 數: {total_chunks}")
        logger.info(f"總筆數: {total_rows:,}")
        logger.info(f"NaN 數量: {total_nan:,}")
        logger.info(f"NaN 比例: {nan_ratio:.4f} ({nan_ratio * 100:.2f}%)")
        logger.info("ST-RBFNN ETL END")

    except Exception as e:
        logger.exception(f"執行失敗: {e}")
        raise
    finally:
        conn.close()
        logger.info("DB connection closed.")


if __name__ == "__main__":
    main()