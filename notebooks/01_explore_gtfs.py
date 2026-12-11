import pandas as pd
st = pd.read_csv("data/raw/stop_times.txt")
st.shape, st.columns.tolist()