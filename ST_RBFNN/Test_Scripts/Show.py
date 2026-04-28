import pandas as pd

df = pd.read_parquet("./st_rbfnn_temp_data/st_rbfnn_input_long.parquet")
print(df.head(10000))