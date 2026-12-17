"""
generate_dataset.py
===================
Step 1 of the project: create the synthetic dataset and save it as
data/solar_rooftops.csv

Run:   python generate_dataset.py
"""

from pathlib import Path

from src.simulation import generate_dataset, N_SAMPLES, SEED

PROJECT_ROOT = Path(__file__).resolve().parent
CSV_PATH = PROJECT_ROOT / "data" / "solar_rooftops.csv"


def main():
    df = generate_dataset(n_samples=N_SAMPLES, seed=SEED)

    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)   # create data/ if missing
    df.to_csv(CSV_PATH, index=False)

    print(f"Dataset created: {CSV_PATH}")
    print(f"Rows: {len(df)}   Columns: {list(df.columns)}   Seed: {SEED}")
    print("\nFirst 5 rows:")
    print(df.head().to_string(index=False))
    print("\nSummary statistics:")
    print(df.describe().round(2).to_string())


if __name__ == "__main__":
    main()
