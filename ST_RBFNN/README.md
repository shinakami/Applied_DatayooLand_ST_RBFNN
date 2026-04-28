# farmispace-ai-cloud-data-inputation



## Getting started

To make it easy for you to get started with GitLab, here's a list of recommended next steps.

Already a pro? Just edit this README.md and make it your own. Want to make it easy? [Use the template at the bottom](#editing-this-readme)!

## Add your files

- [ ] [Create](https://docs.gitlab.com/ee/user/project/repository/web_editor.html#create-a-file) or [upload](https://docs.gitlab.com/ee/user/project/repository/web_editor.html#upload-a-file) files
- [ ] [Add files using the command line](https://docs.gitlab.com/topics/git/add_files/#add-files-to-a-git-repository) or push an existing Git repository with the following command:

```
cd existing_repo
git remote add origin http://192.168.1.143/07-farmispace/farmispace-ai-cloud-data-inputation.git
git branch -M main
git push -uf origin main
```

## Integrate with your tools

- [ ] [Set up project integrations](http://192.168.1.143/07-farmispace/farmispace-ai-cloud-data-inputation/-/settings/integrations)

## Collaborate with your team

- [ ] [Invite team members and collaborators](https://docs.gitlab.com/ee/user/project/members/)
- [ ] [Create a new merge request](https://docs.gitlab.com/ee/user/project/merge_requests/creating_merge_requests.html)
- [ ] [Automatically close issues from merge requests](https://docs.gitlab.com/ee/user/project/issues/managing_issues.html#closing-issues-automatically)
- [ ] [Enable merge request approvals](https://docs.gitlab.com/ee/user/project/merge_requests/approvals/)
- [ ] [Set auto-merge](https://docs.gitlab.com/user/project/merge_requests/auto_merge/)

## Test and Deploy

Use the built-in continuous integration in GitLab.

- [ ] [Get started with GitLab CI/CD](https://docs.gitlab.com/ee/ci/quick_start/)
- [ ] [Analyze your code for known vulnerabilities with Static Application Security Testing (SAST)](https://docs.gitlab.com/ee/user/application_security/sast/)
- [ ] [Deploy to Kubernetes, Amazon EC2, or Amazon ECS using Auto Deploy](https://docs.gitlab.com/ee/topics/autodevops/requirements.html)
- [ ] [Use pull-based deployments for improved Kubernetes management](https://docs.gitlab.com/ee/user/clusters/agent/)
- [ ] [Set up protected environments](https://docs.gitlab.com/ee/ci/environments/protected_environments.html)

***

# Editing this README

When you're ready to make this README your own, just edit this file and use the handy template below (or feel free to structure it however you want - this is just a starting point!). Thanks to [makeareadme.com](https://www.makeareadme.com/) for this template.

## Suggestions for a good README

Every project is different, so consider which of these sections apply to yours. The sections used in the template are suggestions for most open source projects. Also keep in mind that while a README can be too long and detailed, too long is better than too short. If you think your README is too long, consider utilizing another form of documentation rather than cutting out information.

## Name
Choose a self-explaining name for your project.

## Description
Let people know what your project can do specifically. Provide context and add a link to any reference visitors might be unfamiliar with. A list of Features or a Background subsection can also be added here. If there are alternatives to your project, this is a good place to list differentiating factors.

## Badges
On some READMEs, you may see small images that convey metadata, such as whether or not all the tests are passing for the project. You can use Shields to add some to your README. Many services also have instructions for adding a badge.

## Visuals
Depending on what you are making, it can be a good idea to include screenshots or even a video (you'll frequently see GIFs rather than actual videos). Tools like ttygif can help, but check out Asciinema for a more sophisticated method.

## Installation
Within a particular ecosystem, there may be a common way of installing things, such as using Yarn, NuGet, or Homebrew. However, consider the possibility that whoever is reading your README is a novice and would like more guidance. Listing specific steps helps remove ambiguity and gets people to using your project as quickly as possible. If it only runs in a specific context like a particular programming language version or operating system or has dependencies that have to be installed manually, also add a Requirements subsection.

## Usage
Use examples liberally, and show the expected output if you can. It's helpful to have inline the smallest example of usage that you can demonstrate, while providing links to more sophisticated examples if they are too long to reasonably include in the README.

## Support
Tell people where they can go to for help. It can be any combination of an issue tracker, a chat room, an email address, etc.

## Roadmap
If you have ideas for releases in the future, it is a good idea to list them in the README.

## Contributing
State if you are open to contributions and what your requirements are for accepting them.

For people who want to make changes to your project, it's helpful to have some documentation on how to get started. Perhaps there is a script that they should run or some environment variables that they need to set. Make these steps explicit. These instructions could also be useful to your future self.

You can also document commands to lint the code or run tests. These steps help to ensure high code quality and reduce the likelihood that the changes inadvertently break something. Having instructions for running tests is especially helpful if it requires external setup, such as starting a Selenium server for testing in a browser.

## Authors and acknowledgment
Show your appreciation to those who have contributed to the project.

## License
For open source projects, say how it is licensed.

## Project status
If you have run out of energy or time for your project, put a note at the top of the README saying that development has slowed down or stopped completely. Someone may choose to fork your project or volunteer to step in as a maintainer or owner, allowing your project to keep going. You can also make an explicit request for maintainers.



# ST-RBFNN for Farmispace

本專案用於 Farmispace 衛星農業指標資料的整理、GeoTIFF 檢查、ST-RBFNN（Spatio-Temporal Radial Basis Function Neural Network）訓練、缺值補值與驗證分析。

主要流程包含：

1. 從資料庫擷取農地與衛星指標資料
2. 整理成 ST-RBFNN 可用的 Parquet 長表格式
3. 檢查對應 GeoTIFF 是否存在
4. 訓練 ST-RBFNN 模型
5. 產生補值結果
6. 進行 Pro / Pro+ 方案驗證與時間序列驗證

---

## 1. 建議 Python 版本

建議使用：

```text
Python 3.11
```

建議範圍：

```text
Python >= 3.10, < 3.12
```

本專案使用 `scikit-learn` 的 `KMeans(n_init="auto")`，建議搭配 `scikit-learn >= 1.2`。  
若使用 Python 3.12，部分 GIS 相關套件如 `rasterio` 可能需要額外處理相依套件，因此建議使用 Python 3.10 或 3.11。

---

## 2. 建議環境建立方式

### 2.1 使用 venv

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2.2 使用 Conda

```bash
conda create -n st_rbfnn python=3.11 -y
conda activate st_rbfnn
pip install -r requirements.txt
```

若 `rasterio` 安裝失敗，建議改用 conda-forge：

```bash
conda install -c conda-forge rasterio pyarrow scipy scikit-learn pandas numpy matplotlib pymysql -y
```

---

## 3. 套件與建議版本

| 套件 | 建議版本 | 用途 |
|---|---:|---|
| `numpy` | `1.26.4` | 數值運算、矩陣計算、模型輸入輸出 |
| `pandas` | `2.2.2` | 資料表處理、Parquet 讀寫 |
| `scipy` | `1.13.1` | `cdist` 距離矩陣與 RBF kernel |
| `scikit-learn` | `1.5.1` | KMeans / MiniBatchKMeans、資料切分、metrics |
| `matplotlib` | `3.9.1` | 誤差分布圖、時間序列圖 |
| `PyMySQL` | `1.1.1` | MySQL / MariaDB 資料庫連線 |
| `pyarrow` | `16.1.0` | Parquet 檔案讀寫 |
| `rasterio` | `1.3.10` | GeoTIFF 讀取、像素座標轉換 |

---

## 4. 專案資料夾與資料格式

### 4.1 Farmispace GeoTIFF 預設結構

```text
/mnt/layer_data_68/farmispace/
└── land_<land_id>/
    └── <INDEX_NAME>/
        ├── sen2/
        │   └── <YYYY-MM-DD>_1m.tif
        └── planet/
            └── <YYYY-MM-DD>_1m.tif
```

例如：

```text
/mnt/layer_data_68/farmispace/land_12345/NDVI/sen2/2024-01-01_1m.tif
```

### 4.2 主要 Parquet 輸入格式

多數訓練與驗證腳本預設讀取：

```text
./st_rbfnn_temp_data/st_rbfnn_input_long.parquet
```

建議欄位包含：

| 欄位 | 說明 |
|---|---|
| `land_id` | 農地 ID |
| `plan_id_fk` | 方案 ID，例如 2 = PRO，4 = PRO+ |
| `lon` | 農地中心點經度 |
| `lat` | 農地中心點緯度 |
| `index_date` | 指標日期 |
| `index_name` | 指標名稱 |
| `index_value` | 指標數值 |
| `cloud` | 雲量或雲遮蔽標記 |
| `sinDOY` | day-of-year sine 週期特徵 |
| `cosDOY` | day-of-year cosine 週期特徵 |

---

## 5. 腳本說明

### 5.1 `Database_test.py`

用途：測試資料庫連線與基本資料表查詢。

主要功能：

- 讀取有效農地 `land_id` 與 `coordinates`
- 分批查詢 `satellite_grid_index_and_date`
- 合併農地資料與衛星指標資料
- 印出資料筆數與前幾列結果

執行：

```bash
python Database_test.py
```

建議在正式 ETL 前先執行此腳本，確認資料庫連線與資料表內容正常。

---

### 5.2 `DataInterface.py`

用途：正式 ETL 腳本，將資料庫資料整理為 ST-RBFNN 可用的長表 Parquet。

主要功能：

- 查詢有效農地資料
- 從 `coordinates` 計算農地中心點 `lon`, `lat`
- 查詢指定指標資料
- 加入 `sinDOY` / `cosDOY`
- 輸出 Parquet

預設輸出：

```text
./st_rbfnn_temp_data/st_rbfnn_input_long.parquet
```

執行：

```bash
python DataInterface.py
```

建議作為主要流程的第一步。

---

### 5.3 `Show.py`

用途：快速檢查 `DataInterface.py` 產出的 Parquet。

預設讀取：

```text
./st_rbfnn_temp_data/st_rbfnn_input_long.parquet
```

執行：

```bash
python Show.py
```

---

### 5.4 `finding_cloudfile.py`

用途：檢查資料庫紀錄是否能找到對應 GeoTIFF 檔案。

主要功能：

- 分批讀取有效 `land_id`
- 查詢指定指標與日期
- 依照資料夾規則尋找 `sen2` 與 `planet` 的 TIF
- 統計 found / missing 數量

執行：

```bash
python finding_cloudfile.py
```

適合用於確認資料庫紀錄與檔案系統是否一致。

---

### 5.5 `run_strbfnn.py`

用途：使用農地中心點層級資料訓練 ST-RBFNN，並產生缺值補值結果。

主要特徵欄位：

```text
lon, lat, sinDOY, cosDOY
```

主要功能：

- 讀取 `st_rbfnn_input_long.parquet`
- 依照 `index_name` 分別訓練模型
- 使用 KMeans 建立 RBF centers
- 使用 pseudo-inverse 解 output weights
- 輸出每個指標的模型權重
- 輸出補值後 Parquet
- 輸出 metrics 與 error distribution plot

預設輸入：

```text
./st_rbfnn_temp_data/st_rbfnn_input_long.parquet
```

預設輸出：

```text
./st_rbfnn_results/<RUN_TAG>/
├── weights/
│   └── st_rbfnn_weight_<INDEX>.npz
├── filled_<target_suffix>.parquet
├── metrics_<target_suffix>.json
├── summary_<target_suffix>.json
├── error_distribution_<INDEX>.png
└── run_strbfnn_<RUN_TAG>.log
```

執行：

```bash
python run_strbfnn.py
```

---

### 5.6 `Training_ST_RBFNNforFarmispace.py`

用途：使用 GeoTIFF 像素層級資料訓練 ST-RBFNN。

主要功能：

- 從資料庫查詢有效農地與指標日期
- 根據資料夾結構尋找 TIF
- 從 TIF 抽樣有效像素
- 建立 pixel-level Parquet chunk
- 使用 chunk-level path cache 降低重複查找成本
- 訓練 pixel-level ST-RBFNN
- 輸出模型、驗證預測與 metrics

預設輸出：

```text
./st_rbfnn_pixel_outputs/<RUN_TAG>/
├── index_data_chunks/
│   └── <INDEX>_chunk_<ID>.parquet
├── weights/
│   └── st_rbfnn_weight_<INDEX>.pkl
├── results/
│   ├── validation_predictions_<INDEX>.parquet
│   ├── validation_metrics_summary.csv
│   └── validation_metrics_summary.parquet
└── run.log
```

執行：

```bash
python Training_ST_RBFNNforFarmispace.py
```

此腳本適合需要像素層級空間資訊時使用，例如使用 `x`, `y`, `pixel_row`, `pixel_col` 訓練模型。

---

### 5.7 `validate_strbfnn_with_plan.py`

用途：比較 Pro 與 Pro+ 方案在 ST-RBFNN 模型下的誤差表現。

預設方案對應：

```python
PLAN_MAPPING = {
    2: "PRO",
    4: "PRO+",
}
```

主要功能：

- 讀取 Parquet
- 讀取已訓練好的 `.npz` 權重
- 依照方案與指標分組
- 計算 RMSE、BIAS、APE_ACC、MAX_ERROR、MIN_ERROR
- 輸出方案比較結果

預設輸入：

```text
./st_rbfnn_temp_data/st_rbfnn_input_long.parquet
./st_rbfnn_results/20260327_165417/weights
```

預設輸出：

```text
./st_rbfnn_plan_validation_results/<RUN_TAG>/
```

執行：

```bash
python validate_strbfnn_with_plan.py
```

執行前請確認 `WEIGHTS_DIR` 已改成實際模型權重資料夾。

---

### 5.8 `validate_strbfnn_with_timeseries.py`

用途：模擬時間序列缺值區間，驗證 ST-RBFNN 對不同缺值長度的補值能力。

主要設定：

```python
MASK_MONTHS = [1, 2, 3, 4]
```

主要功能：

- 隨機選擇符合條件的 `land_id`
- 針對每個指標挖空 1–4 個月資料
- 使用模型預測被遮蔽區間
- 計算誤差
- 輸出時間序列圖

預設輸出：

```text
./st_rbfnn_validation_results/<RUN_TAG>/
├── timeseries_plots/
└── validation_<RUN_TAG>.log
```

執行：

```bash
python validate_strbfnn_with_timeseries.py
```

執行前請確認 `WEIGHTS_DIR` 已改成實際模型權重資料夾。

---

### 5.9 `ValidTest.py`

用途：使用補值後的 `filled_all_indices.parquet`，隨機挑選農地並繪製不同時間窗的補值結果。

預設時間窗：

```python
WINDOWS = {
    "2_month": 60,
    "1_month": 30,
    "1_week": 7,
}
```

預設輸入：

```text
./st_rbfnn_results/filled_all_indices.parquet
```

預設輸出：

```text
./st_rbfnn_results_timeplot/random_land_gap_plots_by_date/
```

執行：

```bash
python ValidTest.py
```

---

## 6. 建議執行順序

### 6.1 農地中心點層級 ST-RBFNN 流程

```bash
python Database_test.py
python DataInterface.py
python Show.py
python run_strbfnn.py
python validate_strbfnn_with_plan.py
python validate_strbfnn_with_timeseries.py
```

### 6.2 GeoTIFF 像素層級 ST-RBFNN 流程

```bash
python finding_cloudfile.py
python Training_ST_RBFNNforFarmispace.py
```

### 6.3 補值結果視覺化

```bash
python ValidTest.py
```

---

## 7. 重要設定檢查

執行前建議檢查以下設定。

### 7.1 資料庫設定

多個腳本內都有類似設定：

```python
DB_CONFIG = {
    "host": "192.168.1.106",
    "port": 6627,
    "user": "farmi-space-user",
    "password": "...",
    "database": "farmi_space",
}
```

建議正式使用時改用 `.env` 或環境變數保存密碼，不建議直接將密碼提交到 Git。

---

### 7.2 權重資料夾

驗證腳本通常預設：

```python
WEIGHTS_DIR = Path("./st_rbfnn_results/20260327_165417/weights")
```

每次重新訓練後，請改成最新的權重資料夾，例如：

```python
WEIGHTS_DIR = Path("./st_rbfnn_results/20260427_153000/weights")
```

---

### 7.3 指標清單

多數腳本預設處理以下 12 個指標：

```python
[
    "CCCI", "MSAVI2", "NDRE", "NDVI", "NDWI", "NDWI2",
    "SMMRS", "SM_AI_15", "SM_AI_30", "SOC_AI_15", "SOC_REG", "TOSAI"
]
```

如需只測試單一指標，可將目標指標改為：

```python
TARGET_INDEX = "NDVI"
```

或在 ETL 中縮小：

```python
TARGET_INDEX_NAMES = ["NDVI", "NDWI", "NDRE"]
```

---

## 8. 常見輸出檔案

| 檔案 / 資料夾 | 說明 |
|---|---|
| `st_rbfnn_temp_data/st_rbfnn_input_long.parquet` | ETL 後的主要訓練資料 |
| `st_rbfnn_results/<RUN_TAG>/weights/` | 農地中心點層級模型權重 |
| `st_rbfnn_results/<RUN_TAG>/filled_*.parquet` | 補值後資料 |
| `st_rbfnn_results/<RUN_TAG>/metrics_*.json` | 訓練/驗證指標 |
| `st_rbfnn_plan_validation_results/<RUN_TAG>/` | Pro / Pro+ 方案比較 |
| `st_rbfnn_validation_results/<RUN_TAG>/timeseries_plots/` | 缺值時間窗驗證圖 |
| `st_rbfnn_pixel_outputs/<RUN_TAG>/` | pixel-level 訓練與驗證結果 |

---

## 9. 注意事項

1. 本專案假設資料庫與 TIF 檔案系統路徑皆可由執行環境存取。
2. 若在本機 Windows 執行，通常無法直接讀取 `/mnt/layer_data_68/farmispace`，建議在 Linux 伺服器執行。
3. 若資料量很大，建議先縮小：
   - `LAND_ID_FILTER`
   - `DATE_START`
   - `TARGET_INDEX_NAMES`
   - `MAX_ROWS_PER_INDEX`
   - `MAX_PIXELS_PER_TIF`
4. `Training_ST_RBFNNforFarmispace.py` 會讀取大量 TIF，建議在資料磁碟所在伺服器執行。
5. `validate_strbfnn_with_plan.py` 與 `validate_strbfnn_with_timeseries.py` 需要先有 `.npz` 權重檔。
6. 若要提交到 Git，請先移除或隱藏資料庫密碼。

---

## 10. 快速開始

```bash
# 1. 建立環境
conda create -n st_rbfnn python=3.11 -y
conda activate st_rbfnn

# 2. 安裝套件
pip install -r requirements.txt

# 3. 測試資料庫
python Database_test.py

# 4. 建立訓練資料
python DataInterface.py

# 5. 檢查 Parquet
python Show.py

# 6. 訓練 ST-RBFNN
python run_strbfnn.py

# 7. 驗證 Pro / Pro+
python validate_strbfnn_with_plan.py

# 8. 驗證時間序列缺值
python validate_strbfnn_with_timeseries.py
```

---

## 11. 建議 Git 忽略項目

建議新增 `.gitignore`：

```gitignore
__pycache__/
*.pyc
.venv/
.env

st_rbfnn_temp_data/
st_rbfnn_results/
st_rbfnn_pixel_outputs/
st_rbfnn_plan_validation_results/
st_rbfnn_validation_results/
st_rbfnn_results_timeplot/

*.log
*.parquet
*.npz
*.pkl
```
