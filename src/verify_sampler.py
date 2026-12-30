
from collections import Counter

from src.dataloaders import (
    train_dataset,
    sampler,
    GROUP_MULTIPLIERS,
    patient_labels,
)

sampled_indices = list(iter(sampler))

sampled_patients = (
    train_dataset.df.iloc[sampled_indices]["Patient ID"]
)

sampled_groups = patient_labels.loc[
    sampled_patients.to_numpy()
]["group"]

counts = Counter(sampled_groups)

print("\nEXPERIMENT 04: SAMPLER SIMULATION")
print("=" * 55)

for group in sorted(GROUP_MULTIPLIERS):
    count = counts.get(group, 0)
    percentage = count / len(sampled_indices) * 100

    print(
        f"{group}: {count} sampled patients "
        f"({percentage:.2f}%)"
    )

print("\nTotal sampled images:", len(sampled_indices))
print("Unique sampled patients:", sampled_patients.nunique())
print("Sampler simulation: COMPLETE")
