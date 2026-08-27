# setup_folders.py — plain script, run once
import os

folders = ["data/raw", "data/processed", "src", "notebooks", "outputs/figures", "outputs/tables"]
for f in folders:
    os.makedirs(f, exist_ok=True)
print("Folder structure created.")