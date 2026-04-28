import time
from datetime import datetime
from pathlib import Path
from collections import defaultdict

import pymysql
from pymysql.cursors import Cursor, SSCursor


# =========================================================
# User Config
# =========================================================
DB_CONFIG_NORMAL = {
    "host": "192.168.1.106",
    "port": 6627,
    "user": "farmi-space-user",
    "password": "fs82910273",
    "database": "farmi_space",
    "charset": "utf8mb4",
    "cursorclass": Cursor,
}

DB_CONFIG_STREAM = {
    "host": "192.168.1.106",
    "port": 6627,
    "user": "farmi-space-user",
    "password": "fs82910273",
    "database": "farmi_space",
    "charset": "utf8mb4",
    "cursorclass": SSCursor,
}

SHINA_ROOT = Path("/mnt/layer_data_68/farmispace")

TARGET_INDICES = [
    "CCCI", "MSAVI2", "NDRE", "NDVI", "NDWI", "NDWI2",
    "SMMRS", "SM_AI_15", "SM_AI_30", "SOC_AI_15", "SOC_REG", "TOSAI"
]

LAND_CHUNK_SIZE = 500      # 每次查多少個 land_id 範圍，可改 200 / 500 / 1000
FETCH_BATCH_SIZE = 2000    # 每次從 DB 抓多少列
PRINT_EVERY = 1000         # 每處理幾筆印一次摘要
PRINT_EACH_ROW = False     # True 會印每一筆 FOUND / MISSING
SLEEP_BETWEEN_CHUNKS = 0.0 # 若要更溫和可設 0.1
DATE_START = None          # 例如 "2022-01-01"
DATE_END = None            # 例如 "2024-12-31"
LIMIT_PER_CHUNK = None     # 測試時可設 5000


# =========================================================
# Utils
# =========================================================
def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def build_common_filters() -> str:
    index_list_sql = ", ".join(f"'{idx}'" for idx in TARGET_INDICES)

    filters = f"""
      AND fli.out_of_service = 0
      AND fli.partial = 0
      AND fli.deleted_tag = 0
      AND sgi.index_name IN ({index_list_sql})
      AND CAST(sgi.cloud AS UNSIGNED) = 1
    """

    if DATE_START is not None:
        filters += f"\n      AND sgi.index_date >= '{DATE_START}'"
    if DATE_END is not None:
        filters += f"\n      AND sgi.index_date <= '{DATE_END}'"

    return filters


def build_land_range_sql(land_start: int, land_end: int) -> str:
    filters = build_common_filters()

    sql = f"""
    SELECT
        fli.land_id,
        sgi.index_date,
        sgi.index_name,
        CASE
            WHEN sgi.cloud IS NULL THEN NULL
            ELSE CAST(sgi.cloud AS UNSIGNED)
        END AS cloud
    FROM farmi_space.field_land_info AS fli
    JOIN farmi_space.satellite_grid_index_and_date AS sgi
        ON fli.land_id = sgi.land_id_fk
    WHERE fli.land_id BETWEEN {land_start} AND {land_end}
    {filters}
    ORDER BY fli.land_id, sgi.index_name, sgi.index_date
    """

    if LIMIT_PER_CHUNK is not None:
        sql += f"\nLIMIT {LIMIT_PER_CHUNK}"

    return sql


def get_land_id_range():
    sql = """
    SELECT
        MIN(land_id) AS min_land_id,
        MAX(land_id) AS max_land_id
    FROM farmi_space.field_land_info
    WHERE out_of_service = 0
      AND partial = 0
      AND deleted_tag = 0
    """

    with pymysql.connect(**DB_CONFIG_NORMAL) as conn:
        with conn.cursor() as cursor:
            cursor.execute(sql)
            row = cursor.fetchone()

    if not row or row[0] is None or row[1] is None:
        raise RuntimeError("No valid land_id range found in field_land_info.")

    return int(row[0]), int(row[1])


def find_tiff_paths(root: Path, land_id: int, index_name: str, index_date):
    date_str = str(index_date)
    filename = f"{date_str}_1m.tif"

    candidates = [
        root / f"land_{land_id}" / index_name / "sen2" / filename,
        root / f"land_{land_id}" / index_name / "planet" / filename,
    ]
    return [p for p in candidates if p.exists()]


# =========================================================
# Main
# =========================================================
def main():
    print("=" * 100, flush=True)
    print(f"[{now_str()}] Start", flush=True)
    print(f"SHINA_ROOT = {SHINA_ROOT}", flush=True)
    print(f"SHINA_ROOT exists = {SHINA_ROOT.exists()}", flush=True)
    print(f"LAND_CHUNK_SIZE = {LAND_CHUNK_SIZE}", flush=True)
    print(f"FETCH_BATCH_SIZE = {FETCH_BATCH_SIZE}", flush=True)
    print(f"PRINT_EVERY = {PRINT_EVERY}", flush=True)
    print(f"PRINT_EACH_ROW = {PRINT_EACH_ROW}", flush=True)
    print(f"DATE_START = {DATE_START}", flush=True)
    print(f"DATE_END = {DATE_END}", flush=True)
    print("=" * 100, flush=True)

    min_land_id, max_land_id = get_land_id_range()
    print(
        f"[{now_str()}] land_id range: min={min_land_id}, max={max_land_id}",
        flush=True
    )

    total_land_span = max_land_id - min_land_id + 1
    total_chunks = (total_land_span + LAND_CHUNK_SIZE - 1) // LAND_CHUNK_SIZE

    print(
        f"[{now_str()}] Total land chunks = {total_chunks}",
        flush=True
    )

    found_counter = defaultdict(int)
    missing_counter = defaultdict(int)

    total_rows = 0
    found_rows = 0
    missing_rows = 0

    t0 = time.time()

    for chunk_idx in range(total_chunks):
        land_start = min_land_id + chunk_idx * LAND_CHUNK_SIZE
        land_end = min(land_start + LAND_CHUNK_SIZE - 1, max_land_id)

        sql = build_land_range_sql(land_start, land_end)

        print(
            f"\n[{now_str()}] Chunk {chunk_idx + 1}/{total_chunks} "
            f"| land_id {land_start} ~ {land_end}",
            flush=True
        )

        chunk_rows = 0
        chunk_found = 0
        chunk_missing = 0
        chunk_t0 = time.time()

        with pymysql.connect(**DB_CONFIG_STREAM) as conn:
            with conn.cursor() as cursor:
                cursor.execute(sql)

                while True:
                    batch = cursor.fetchmany(FETCH_BATCH_SIZE)
                    if not batch:
                        break

                    print(
                        f"[{now_str()}]   fetched batch = {len(batch)} rows "
                        f"(chunk processed so far = {chunk_rows})",
                        flush=True
                    )

                    for row in batch:
                        land_id, index_date, index_name, cloud = row
                        total_rows += 1
                        chunk_rows += 1

                        tif_paths = find_tiff_paths(
                            root=SHINA_ROOT,
                            land_id=land_id,
                            index_name=index_name,
                            index_date=index_date
                        )

                        if tif_paths:
                            found_rows += 1
                            chunk_found += 1
                            found_counter[index_name] += 1

                            if PRINT_EACH_ROW:
                                for tif in tif_paths:
                                    print(
                                        f"[FOUND] land_id={land_id:<6} "
                                        f"index={index_name:<10} "
                                        f"date={index_date} "
                                        f"cloud={cloud} "
                                        f"path={tif}",
                                        flush=True
                                    )
                        else:
                            missing_rows += 1
                            chunk_missing += 1
                            missing_counter[index_name] += 1

                            if PRINT_EACH_ROW:
                                print(
                                    f"[MISSING] land_id={land_id:<6} "
                                    f"index={index_name:<10} "
                                    f"date={index_date} "
                                    f"cloud={cloud}",
                                    flush=True
                                )

                        if total_rows % PRINT_EVERY == 0:
                            elapsed = time.time() - t0
                            rate = total_rows / elapsed if elapsed > 0 else 0

                            print(
                                f"[{now_str()}]   overall processed={total_rows} "
                                f"| FOUND={found_rows} | MISSING={missing_rows} "
                                f"| speed={rate:.1f} rows/s",
                                flush=True
                            )

        chunk_elapsed = time.time() - chunk_t0
        overall_elapsed = time.time() - t0
        overall_rate = total_rows / overall_elapsed if overall_elapsed > 0 else 0

        print(
            f"[{now_str()}] Chunk done {chunk_idx + 1}/{total_chunks} "
            f"| rows={chunk_rows} | found={chunk_found} | missing={chunk_missing} "
            f"| chunk_time={chunk_elapsed:.1f}s | overall_speed={overall_rate:.1f} rows/s",
            flush=True
        )

        if SLEEP_BETWEEN_CHUNKS > 0:
            time.sleep(SLEEP_BETWEEN_CHUNKS)

    elapsed = time.time() - t0

    print("\n" + "=" * 100, flush=True)
    print("SUMMARY", flush=True)
    print("=" * 100, flush=True)
    print(f"Elapsed seconds       : {elapsed:.2f}", flush=True)
    print(f"Total DB rows checked : {total_rows}", flush=True)
    print(f"Found tif rows        : {found_rows}", flush=True)
    print(f"Missing tif rows      : {missing_rows}", flush=True)

    print("\n[FOUND by index]", flush=True)
    for idx in TARGET_INDICES:
        print(f"{idx:<10} : {found_counter[idx]}", flush=True)

    print("\n[MISSING by index]", flush=True)
    for idx in TARGET_INDICES:
        print(f"{idx:<10} : {missing_counter[idx]}", flush=True)

    print(f"\n[{now_str()}] Done", flush=True)


if __name__ == "__main__":
    main()