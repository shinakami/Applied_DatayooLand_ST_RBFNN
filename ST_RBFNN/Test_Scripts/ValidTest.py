import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

# =====================================================
# Config
# =====================================================
INPUT_PATH = "./st_rbfnn_results/filled_all_indices.parquet"
OUTPUT_DIR = Path("./st_rbfnn_results_timeplot/random_land_gap_plots_by_date")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WINDOWS = {
    "2_month": 60,
    "1_month": 30,
    "1_week": 7,
}

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# =====================================================
# Load data
# =====================================================
df = pd.read_parquet(INPUT_PATH)
df["index_date"] = pd.to_datetime(df["index_date"])

# =====================================================
# 隨機挑一個 land_id
# =====================================================
valid_land_ids = df["land_id"].dropna().unique()
land_id = np.random.choice(valid_land_ids)
print(f"Selected land_id: {land_id}")

df_land = df[df["land_id"] == land_id].copy()

# 建立 land_id 輸出資料夾
land_dir = OUTPUT_DIR / f"land_{land_id}"
land_dir.mkdir(parents=True, exist_ok=True)

# =====================================================
# 針對每個 index_name 畫圖
# =====================================================
for index_name in sorted(df_land["index_name"].dropna().unique()):
    df_idx = df_land[df_land["index_name"] == index_name].copy()
    df_idx = df_idx.sort_values("index_date").reset_index(drop=True)

    if df_idx.empty:
        continue

    unique_dates = df_idx["index_date"].dropna().sort_values().unique()
    if len(unique_dates) == 0:
        continue

    # 隨機選一個結束日期
    end_date = pd.to_datetime(np.random.choice(unique_dates))
    print(f"\nProcessing {index_name} | end_date = {end_date.date()}")

    for window_name, window_days in WINDOWS.items():
        start_date = end_date - pd.Timedelta(days=window_days - 1)

        # 用 index_date 切時間範圍
        df_win = df_idx[
            (df_idx["index_date"] >= start_date) &
            (df_idx["index_date"] <= end_date)
        ].copy()

        if df_win.empty:
            print(f"Skip {index_name} - {window_name}: no data in date range")
            continue

        missing_mask = df_win["was_missing"] == True
        true_mask = df_win["index_value"].notna()

        fig, ax = plt.subplots(figsize=(12, 5))

        # 補值後藍色線條
        ax.plot(
            df_win["index_date"],
            df_win["filled_value"],
            color="blue",
            linewidth=1.8,
            label="Filled value"
        )

        # True Value 綠色點（直接與 index_date 對齊）
        ax.scatter(
            df_win.loc[true_mask, "index_date"],
            df_win.loc[true_mask, "index_value"],
            color="green",
            s=28,
            label="True value (index_value)",
            zorder=3
        )

        # 原本缺失點紅色
        ax.scatter(
            df_win.loc[missing_mask, "index_date"],
            df_win.loc[missing_mask, "filled_value"],
            color="red",
            s=30,
            label="Originally missing points",
            zorder=4
        )

        # 標題
        ax.set_title(
            f"land_id={land_id} | index={index_name} | {window_name}\n"
            f"{start_date.date()} ~ {end_date.date()}"
        )
        ax.set_xlabel("Index Date")
        ax.set_ylabel("Value")
        ax.grid(True, alpha=0.3)
        ax.legend()

        # =====================================================
        # 讓 x 軸顯示 index_date
        # =====================================================
        if window_name == "1_week":
            ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        elif window_name == "1_month":
            ax.xaxis.set_major_locator(mdates.DayLocator(interval=5))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        else:  # 2_month
            ax.xaxis.set_major_locator(mdates.DayLocator(interval=10))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))

        plt.xticks(rotation=45)
        plt.tight_layout()

        out_path = land_dir / f"{index_name}_{window_name}.png"
        plt.savefig(out_path, dpi=180)
        plt.close()

        print(f"Saved: {out_path}")

print("\nDone.")