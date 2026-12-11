import os
import kagglehub

cache_path = os.environ.get(
    "KAGGLEHUB_CACHE",
    os.path.join(os.path.expanduser("~"), ".cache", "kagglehub")
)

print("KaggleHub cache location:", cache_path)

path = kagglehub.dataset_download("netslabdemo/netslab-5g-oran-idd")

print("Dataset downloaded to:", path)