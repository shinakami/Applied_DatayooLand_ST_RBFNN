import pandas as pd
import pymysql

# =========================
# DB connection
# =========================
conn = pymysql.connect(
    host="192.168.1.106",
    port=6627,
    user="farmi-space-user",
    password="fs82910273",
    database="farmi_space",
    charset="utf8mb4"
)

# =========================
# Query 1:
# land基本info + coordinates
# =========================
query_land = """
SELECT
    fli.land_id,
    vcl.coordinates
FROM farmi_space.field_land_info AS fli
JOIN farmi_space.v_calc_land_list AS vcl
    ON fli.land_id = vcl.land_id
WHERE fli.out_of_service = 0
  AND fli.partial = 0
  AND fli.deleted_tag = 0
"""

df_land = pd.read_sql(query_land, conn)

print("df_land shape:", df_land.shape)
print(df_land.head())

# 取得已篩選 land_id
land_ids = df_land["land_id"].dropna().astype(int).unique().tolist()
print("有效 land_id 數量:", len(land_ids))


# =========================
# Query 2:
# 用已篩選的 land_id 去查 satellite_grid_index_and_date
# =========================
def fetch_satellite_by_land_ids(connection, land_id_list, chunk_size=1000):
    """
    分批用 land_id 查 satellite_grid_index_and_date，避免 IN 太長或記憶體爆掉
    """
    results = []

    for i in range(0, len(land_id_list), chunk_size):
        chunk_ids = land_id_list[i:i + chunk_size]

        placeholders = ",".join(["%s"] * len(chunk_ids))
        query_sat = f"""
        SELECT
            land_id_fk AS land_id,
            index_date,
            index_name,
            index_value
        FROM farmi_space.satellite_grid_index_and_date
        WHERE land_id_fk IN ({placeholders})
        """

        chunk_df = pd.read_sql(query_sat, connection, params=chunk_ids)
        results.append(chunk_df)

        print(f"satellite chunk {i // chunk_size + 1}: {len(chunk_df)} rows")

    if results:
        return pd.concat(results, ignore_index=True)
    else:
        return pd.DataFrame(columns=["land_id", "index_date", "index_name", "index_value"])


df_sat = fetch_satellite_by_land_ids(conn, land_ids, chunk_size=1000)

print("df_sat shape:", df_sat.shape)
print(df_sat.head())


# =========================
# 如果要合併成最終資料表
# =========================
df_final = df_land.merge(df_sat, on="land_id", how="inner")

print("df_final shape:", df_final.shape)
print(df_final.head())

conn.close()