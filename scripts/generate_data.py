"""Generate the synthetic HR snapshot only (fixed seed)."""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "src"))
from attrition_survival.data import generate_hr_data  # noqa: E402

if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    df = generate_hr_data(n=3000, seed=2026)
    path = os.path.join(HERE, "data", "quillfield_hr_snapshot.csv")
    df.drop(columns=["true_linear_predictor"]).to_csv(path, index=False)
    print(f"wrote {len(df)} rows to {path}")
