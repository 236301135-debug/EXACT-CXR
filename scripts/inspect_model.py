
import pandas as pd
from pathlib import Path

files = [
    "outputs/metrics/step10_model_selection.csv",
    "outputs/metrics/step4_baseline_metrics.csv",
    "outputs/metrics/step5_best_thresholds.csv",
    "outputs/metrics/step7_xrv_cv_summary.csv",
    "outputs/metrics/step6_dataset_manifest.csv",
]

for filename in files:
    path = Path(filename)

    print("\n" + "=" * 70)
    print(filename)
    print("=" * 70)

    if path.exists():
        try:
            df = pd.read_csv(path)
            print("Shape:", df.shape)
            print(df.to_string(index=False))
        except Exception as error:
            print("Could not read:", error)
    else:
        print("FILE NOT FOUND")
