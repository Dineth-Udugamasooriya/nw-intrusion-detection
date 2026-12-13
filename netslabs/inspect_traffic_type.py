import pandas as pd
df = pd.read_csv("kagglehub_cache/datasets/netslabdemo/netslab-5g-oran-idd/versions/4/Network_Dataset.csv")
# (a) Are rows stored in long runs per attack_type? (a small number = capture order is preserved)
print("runs:", (df.attack_type != df.attack_type.shift()).sum())
# (b) Is traffic_type basically a label?
print(pd.crosstab(df.traffic_type, df.attack_category))