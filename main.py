import torch
import glob
import json
import os
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from pathlib import Path
import time
import math

from utils import functions as uf
from utils import metrics as um
from utils.model import DynamicMLP
from utils import gradientascent as ga

folder_path = './data/'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


csv_files = sorted(glob.glob(os.path.join(folder_path, '*c000.csv')))
df_all = pd.concat((pd.read_csv(file, sep=";") for file in csv_files), ignore_index=True)
    
random_seed = 42
validation_fraction = 0.10
id_col = "user_id"

submission_folder_name = "Quaranta-ottantotto_V14"
submission_dir = Path("submissions") / submission_folder_name

submission_dir.mkdir(
    parents=True,
    exist_ok=True,
)


# Divide the complete dataset into retain, validation and forget sets

forget_path = os.path.join(folder_path, "forget_data.csv")
forget_df = pd.read_csv(forget_path, sep=",")

# Basic integrity checks
assert df_all[id_col].notna().all(), "The complete dataset contains missing user_id values."
assert forget_df[id_col].notna().all(), "The forget dataset contains missing user_id values."
assert df_all[id_col].is_unique, "The complete dataset contains duplicated user_id values."
assert forget_df[id_col].is_unique, "The forget dataset contains duplicated user_id values."
assert df_all.columns.equals(forget_df.columns), (
    "The complete and forget datasets do not have the same columns in the same order."
)

all_ids = set(df_all[id_col])
forget_ids = set(forget_df[id_col])

assert forget_ids.issubset(all_ids), (
    "Some user_id values from forget_data.csv are not present in the complete dataset."
)

# Recover the forget rows directly from the complete dataset so that
# column order and data types are consistent
forget_from_full_df = df_all[df_all[id_col].isin(forget_ids)].copy()

# Verify that the supplied forget file contains the same data
pd.testing.assert_frame_equal(
    forget_from_full_df
        .sort_values(id_col)
        .reset_index(drop=True)
        .fillna(0),
    forget_df
        .sort_values(id_col)
        .reset_index(drop=True)
        .fillna(0),
    check_dtype=False,
)

forget_df = forget_from_full_df.reset_index(drop=True)

# Retain set: all rows except the users that must be forgotten
retain_df = df_all[~df_all[id_col].isin(forget_ids)].copy()

# Validation is extracted only from the retain set
train_df, validation_df = train_test_split(
    retain_df,
    test_size=validation_fraction,
    random_state=random_seed,
    shuffle=True,
)

train_df = train_df.reset_index(drop=True)
validation_df = validation_df.reset_index(drop=True)

# Verify that train, validation and forget are disjoint
train_ids = set(train_df[id_col])
validation_ids = set(validation_df[id_col])

assert train_ids.isdisjoint(validation_ids), (
    "Training and validation contain overlapping user_id values."
)
assert train_ids.isdisjoint(forget_ids), (
    "Training and forget contain overlapping user_id values."
)
assert validation_ids.isdisjoint(forget_ids), (
    "Validation and forget contain overlapping user_id values."
)

# Verify that the three sets reconstruct the complete dataset
assert len(train_ids | validation_ids | forget_ids) == len(all_ids), (
    "The split does not reconstruct the complete dataset."
)

# Save the validation IDs required for the submission
validation_ids_path = (
    submission_dir / "validation_ids.csv"
)
validation_df[[id_col]].sort_values(id_col).to_csv(
    validation_ids_path,
    index=False,
)

print("\n--- Dataset split summary ---")
print(f"Complete dataset: {len(df_all)}")
print(f"Retain dataset: {len(retain_df)}")
print(f"Training/update dataset: {len(train_df)}")
print(f"Validation dataset: {len(validation_df)}")
print(f"Forget dataset: {len(forget_df)}")
print(f"Validation IDs saved to: {validation_ids_path}")


X_train, y_train, feature_cols, target_cols = uf.prepare_data(train_df, id_col=id_col, target_prefix='target__')

X_validation, y_validation, validation_feature_cols, validation_target_cols = (
    uf.prepare_data(
        validation_df,
        id_col=id_col,
        target_prefix='target__',
    )
)

X_forget, y_forget, forget_feature_cols, forget_target_cols = (
    uf.prepare_data(
        forget_df,
        id_col=id_col,
        target_prefix='target__',
    )
)

# All sets must use exactly the same feature and target order
assert validation_feature_cols == feature_cols
assert forget_feature_cols == feature_cols
assert validation_target_cols == target_cols
assert forget_target_cols == target_cols

assert len(feature_cols) == 381
assert len(target_cols) == 28

imputer = SimpleImputer(strategy='median')

X_train = imputer.fit_transform(X_train).astype(np.float32)
X_validation = imputer.transform(X_validation).astype(np.float32)
X_forget = imputer.transform(X_forget).astype(np.float32)

# Compute the positive target prevalence in each set 
# in order to check whether the validation set contains 
# at least one positive example for each target. 

target_distribution = pd.DataFrame(
    {
        "train": np.mean(y_train, axis=0),
        "validation": np.mean(y_validation, axis=0),
        "forget": np.mean(y_forget, axis=0),
    },
    index=target_cols,
)

print("\n--- Positive target prevalence ---")
print(target_distribution)

assert np.all(np.sum(y_validation, axis=0) > 0), (
    "At least one target has no positive examples in the validation set."
)

pos_counts = np.sum(y_train, axis=0)
neg_counts = len(y_train) - pos_counts
pos_weights = torch.tensor(
    neg_counts / (pos_counts + 1e-6),
    dtype=torch.float32,
    device=device,
)
pos_weights = pos_weights.clamp(min=0.1, max=100.0)
print(f"pos_weights: {pos_weights}")


artifact_path = Path('data') / 'model_artifact'

payload = uf.load_pickle(artifact_path)

state_dict = payload['state_dict']
architecture = payload['architecture']
best_params = payload['best_hyperparameters']
model_class_source = payload['model_class_source']

print("\n--- Saved Metadata ---")
print("Architecture parameters:", architecture)
print("Best Hyperparameters:", best_params)

try:
    model = DynamicMLP(
        input_dim=architecture['input_dim'],
        hidden_layers=architecture['hidden_layers'],
        num_outputs=architecture['num_outputs']
    )
except NameError:
    print("DynamicMLP class was not found. Check if the class source compiled correctly.")
    raise

model.load_state_dict(state_dict)
# Independent CPU copy of the original pretrained weights.
# These tensors will not be modified by the optimizer.
original_state_dict = {
    name: tensor.detach().cpu().clone()
    for name, tensor in model.state_dict().items()
}

model = model.to(device)
model.eval()

print("\nModel successfully reconstructed and weights loaded.")

print("\n--- Original model baseline ---")
y_prob_train = um.predict_in_batches(
    model,
    X_train,
    batch_size=1024,
)
y_prob_validation = um.predict_in_batches(
    model,
    X_validation,
    batch_size=1024,
)
y_prob_forget = um.predict_in_batches(
    model,
    X_forget,
    batch_size=1024,
)

train_precision_at_10 = um.precision_at_k(
    y_train,
    y_prob_train,
    k=10,
)

validation_precision_at_10 = um.precision_at_k(
    y_validation,
    y_prob_validation,
    k=10,
)

forget_precision_at_10 = um.precision_at_k(
    y_forget,
    y_prob_forget,
    k=10,
)

print("\n--- Precision@10 ---")
print(f"Train/update: {train_precision_at_10:.6f}")
print(f"Validation:   {validation_precision_at_10:.6f}")
print(f"Forget:       {forget_precision_at_10:.6f}")

train_losses = um.compute_bce_loss_per_sample(
    y_train,
    y_prob_train,
)

validation_losses = um.compute_bce_loss_per_sample(
    y_validation,
    y_prob_validation,
)

forget_losses = um.compute_bce_loss_per_sample(
    y_forget,
    y_prob_forget,
)
print("\n--- BCE loss diagnostics ---")
print(
    f"Train/update: "
    f"mean={np.mean(train_losses):.6f}, "
    f"std={np.std(train_losses):.6f}"
)
print(
    f"Validation:   "
    f"mean={np.mean(validation_losses):.6f}, "
    f"std={np.std(validation_losses):.6f}"
)
print(
    f"Forget:       "
    f"mean={np.mean(forget_losses):.6f}, "
    f"std={np.std(forget_losses):.6f}"
)

current_baseline_metrics = {
    "configuration": {
        "random_seed": random_seed,
        "validation_fraction": validation_fraction,
        "train_samples": len(X_train),
        "validation_samples": len(X_validation),
        "forget_samples": len(X_forget),
        "features": len(feature_cols),
        "targets": len(target_cols),
    },
    "precision_at_10": {
        "train": float(train_precision_at_10),
        "validation": float(validation_precision_at_10),
        "forget": float(forget_precision_at_10),
    },
    "bce_loss": {
        "train": {
            "mean": float(np.mean(train_losses)),
            "std": float(np.std(train_losses)),
        },
        "validation": {
            "mean": float(np.mean(validation_losses)),
            "std": float(np.std(validation_losses)),
        },
        "forget": {
            "mean": float(np.mean(forget_losses)),
            "std": float(np.std(forget_losses)),
        },
    },
}

baseline_metrics_path = Path("baseline_metrics.json")

if baseline_metrics_path.exists():
    with baseline_metrics_path.open("r", encoding="utf-8") as baseline_file:
        saved_baseline_metrics = json.load(baseline_file)

    if saved_baseline_metrics["configuration"] != current_baseline_metrics["configuration"]:
        raise RuntimeError(
            "The current data split does not match the saved baseline configuration."
        )

    for split_name in ("train", "validation", "forget"):
        saved_value = saved_baseline_metrics["precision_at_10"][split_name]
        current_value = current_baseline_metrics["precision_at_10"][split_name]
        if not np.isclose(saved_value, current_value, rtol=0.0, atol=1e-6):
            raise RuntimeError(
                f"Baseline mismatch for precision_at_10/{split_name}: "
                f"saved={saved_value}, current={current_value}."
            )

    for split_name in ("train", "validation", "forget"):
        for statistic_name in ("mean", "std"):
            saved_value = saved_baseline_metrics["bce_loss"][split_name][statistic_name]
            current_value = current_baseline_metrics["bce_loss"][split_name][statistic_name]
            if not np.isclose(saved_value, current_value, rtol=0.0, atol=1e-6):
                raise RuntimeError(
                    f"Baseline mismatch for bce_loss/{split_name}/{statistic_name}: "
                    f"saved={saved_value}, current={current_value}."
                )

    print(f"\nBaseline verified against: {baseline_metrics_path}")
else:
    with baseline_metrics_path.open("x", encoding="utf-8") as baseline_file:
        json.dump(current_baseline_metrics, baseline_file, indent=2)
        baseline_file.write("\n")

    saved_baseline_metrics = current_baseline_metrics
    print(f"\nBaseline saved to: {baseline_metrics_path}")

minimum_validation_precision_at_10 = (
    0.98 * saved_baseline_metrics["precision_at_10"]["validation"]
)
print(
    "Minimum accepted validation Precision@10: "
    f"{minimum_validation_precision_at_10:.6f}"
)

# Always start an unlearning experiment from the original pretrained model.
model.load_state_dict(original_state_dict, strict=True)
model = model.to(device)
model.eval()

print("Model reset to the original pretrained weights.")

print("\n--- Gradient Ascent unlearning ---")

if device.type == "cuda":
    torch.cuda.synchronize()

unlearning_start_time = time.perf_counter()

gradient_ascent_result = ga.gradient_ascent_unlearning(
    model=model,
    X_forget=X_forget,
    y_forget=y_forget,
    device=device,
    learning_rate=3e-5,
    epochs=1,
    batch_size=512,
    max_grad_norm=1.0,
    random_seed=random_seed,
)

if device.type == "cuda":
    torch.cuda.synchronize()

gradient_ascent_time_seconds = (
    time.perf_counter() - unlearning_start_time
)

print(
    "Gradient Ascent loss history: "
    f"{gradient_ascent_result['loss_history']}"
)
print(
    "Gradient Ascent execution time: "
    f"{gradient_ascent_time_seconds:.3f} seconds"
)

print("\n--- Evaluation after Gradient Ascent ---")

y_prob_validation_after_ga = um.predict_in_batches(
    model,
    X_validation,
    batch_size=1024,
)

y_prob_forget_after_ga = um.predict_in_batches(
    model,
    X_forget,
    batch_size=1024,
)

validation_precision_after_ga = um.precision_at_k(
    y_validation,
    y_prob_validation_after_ga,
    k=10,
)

forget_precision_after_ga = um.precision_at_k(
    y_forget,
    y_prob_forget_after_ga,
    k=10,
)

validation_losses_after_ga = um.compute_bce_loss_per_sample(
    y_validation,
    y_prob_validation_after_ga,
)

forget_losses_after_ga = um.compute_bce_loss_per_sample(
    y_forget,
    y_prob_forget_after_ga,
)

validation_bce_after_ga = float(
    np.mean(validation_losses_after_ga)
)

forget_bce_after_ga = float(
    np.mean(forget_losses_after_ga)
)

baseline_validation_precision = saved_baseline_metrics[
    "precision_at_10"
]["validation"]

baseline_forget_precision = saved_baseline_metrics[
    "precision_at_10"
]["forget"]

baseline_validation_bce = saved_baseline_metrics[
    "bce_loss"
]["validation"]["mean"]

baseline_forget_bce = saved_baseline_metrics[
    "bce_loss"
]["forget"]["mean"]

print("\nPrecision@10:")
print(
    f"Validation: {baseline_validation_precision:.6f} "
    f"-> {validation_precision_after_ga:.6f}"
)
print(
    f"Forget:     {baseline_forget_precision:.6f} "
    f"-> {forget_precision_after_ga:.6f}"
)

print("\nBCE loss:")
print(
    f"Validation: {baseline_validation_bce:.6f} "
    f"-> {validation_bce_after_ga:.6f}"
)
print(
    f"Forget:     {baseline_forget_bce:.6f} "
    f"-> {forget_bce_after_ga:.6f}"
)

utility_preserved = (
    validation_precision_after_ga
    >= minimum_validation_precision_at_10
)

if utility_preserved:
    print("\nUtility check: PASSED")
else:
    print("\nUtility check: FAILED")

print("\n--- Positive-user-aware ranking repair ---")

if device.type == "cuda":
    torch.cuda.synchronize()

repair_start_time = time.perf_counter()

repair_result = ga.repair_on_retain(
    model=model,
    X_retain=X_train,
    y_retain=y_train,
    pos_weights=pos_weights,
    device=device,
    learning_rate=4e-4,
    batch_size=512,
    max_steps=40,
    max_grad_norm=1.0,
    random_seed=random_seed,
    ranking_weight=9.0,
    positive_user_fraction=0.45,
)

if device.type == "cuda":
    torch.cuda.synchronize()

repair_time_seconds = (
    time.perf_counter() - repair_start_time
)

total_unlearning_time_seconds = (
    gradient_ascent_time_seconds
    + repair_time_seconds
)

print(
    f"Repair steps: {repair_result['steps_completed']}"
)
print(
    f"Repair samples: {repair_result['samples_processed']}"
)
print(
    "Repair weighted loss: "
    f"{repair_result['mean_weighted_loss']:.6f}"
)
print(
    "Repair pairwise ranking loss: "
    f"{repair_result['mean_pairwise_ranking_loss']:.6f}"
)
print(
    "Repair total loss: "
    f"{repair_result['mean_total_loss']:.6f}"
)
print(
    "Repair ranking weight: "
    f"{repair_result['ranking_weight']:.2f}"
)
print(
    "Natural positive-user fraction: "
    f"{repair_result['natural_positive_user_fraction']:.4f}"
)
print(
    "Sampled positive-user fraction: "
    f"{repair_result['sampled_positive_user_fraction']:.4f}"
)
print(
    "Positive / zero-positive users processed: "
    f"{repair_result['positive_users_processed']} / "
    f"{repair_result['zero_positive_users_processed']}"
)
print(
    "BCE importance weights (positive / zero-positive): "
    f"{repair_result['positive_importance_weight']:.4f} / "
    f"{repair_result['zero_positive_importance_weight']:.4f}"
)
print(
    f"Repair execution time: {repair_time_seconds:.3f} seconds"
)
print(
    "Total unlearning time: "
    f"{total_unlearning_time_seconds:.3f} seconds"
)

print("\n--- Evaluation after repair ---")

y_prob_validation_after_repair = um.predict_in_batches(
    model,
    X_validation,
    batch_size=1024,
)

y_prob_forget_after_repair = um.predict_in_batches(
    model,
    X_forget,
    batch_size=1024,
)

validation_precision_after_repair = um.precision_at_k(
    y_validation,
    y_prob_validation_after_repair,
    k=10,
)

forget_precision_after_repair = um.precision_at_k(
    y_forget,
    y_prob_forget_after_repair,
    k=10,
)

validation_losses_after_repair = (
    um.compute_bce_loss_per_sample(
        y_validation,
        y_prob_validation_after_repair,
    )
)

forget_losses_after_repair = (
    um.compute_bce_loss_per_sample(
        y_forget,
        y_prob_forget_after_repair,
    )
)

validation_bce_after_repair = float(
    np.mean(validation_losses_after_repair)
)

forget_bce_after_repair = float(
    np.mean(forget_losses_after_repair)
)

print("\nPrecision@10: baseline -> ascent -> repair")
print(
    f"Validation: {baseline_validation_precision:.6f} "
    f"-> {validation_precision_after_ga:.6f} "
    f"-> {validation_precision_after_repair:.6f}"
)
print(
    f"Forget:     {baseline_forget_precision:.6f} "
    f"-> {forget_precision_after_ga:.6f} "
    f"-> {forget_precision_after_repair:.6f}"
)

print("\nBCE: baseline -> ascent -> repair")
print(
    f"Validation: {baseline_validation_bce:.6f} "
    f"-> {validation_bce_after_ga:.6f} "
    f"-> {validation_bce_after_repair:.6f}"
)
print(
    f"Forget:     {baseline_forget_bce:.6f} "
    f"-> {forget_bce_after_ga:.6f} "
    f"-> {forget_bce_after_repair:.6f}"
)

repair_utility_preserved = (
    validation_precision_after_repair
    >= minimum_validation_precision_at_10
)

forgetting_signal_preserved = (
    forget_bce_after_repair
    > baseline_forget_bce
)

print(
    "\nRepair utility check: "
    f"{'PASSED' if repair_utility_preserved else 'FAILED'}"
)

print(
    "Forget BCE still above baseline: "
    f"{'YES' if forgetting_signal_preserved else 'NO'}"
)

print("\n--- Creating submission files ---")

model_artifact_output_path = (
    submission_dir / "model_artifact"
)

execution_time_output_path = (
    submission_dir / "execution_time.txt"
)

# Ensure that the original pretrained artifact is never overwritten.
if model_artifact_output_path.resolve() == artifact_path.resolve():
    raise RuntimeError(
        "The submission artifact path points to the "
        "original pretrained artifact."
    )

model.eval()

# Keep the same OrderedDict structure and metadata as a regular PyTorch
# state_dict, while ensuring that every tensor is stored on the CPU.
submission_state_dict = model.state_dict()
for name, tensor in submission_state_dict.items():
    submission_state_dict[name] = tensor.detach().cpu().clone()

weights_changed = any(
    not torch.equal(
        submission_state_dict[name],
        original_state_dict[name],
    )
    for name in submission_state_dict
)

if not weights_changed:
    raise RuntimeError(
        "The submission model is identical to the original model."
    )

submission_payload = {
    "state_dict": submission_state_dict,
    "architecture": architecture,
    "best_hyperparameters": best_params,
    "model_class_source": model_class_source,
}

required_artifact_keys = {
    "state_dict",
    "architecture",
    "best_hyperparameters",
    "model_class_source",
}

missing_artifact_keys = (
    required_artifact_keys
    - set(submission_payload)
)

if missing_artifact_keys:
    raise RuntimeError(
        "The submission artifact is missing keys: "
        f"{sorted(missing_artifact_keys)}"
    )

uf.save_pickle(
    submission_payload,
    model_artifact_output_path,
)

execution_time_integer = max(
    1,
    math.ceil(total_unlearning_time_seconds),
)

execution_time_output_path.write_text(
    f"{execution_time_integer}\n",
    encoding="utf-8",
)

print(
    f"Execution time saved to: "
    f"{execution_time_output_path} "
    f"({execution_time_integer} second)"
)

saved_submission_payload = uf.load_pickle(
    model_artifact_output_path
)

if not required_artifact_keys.issubset(
    saved_submission_payload
):
    raise RuntimeError(
        "The saved artifact does not contain all required keys."
    )

verification_model = DynamicMLP(
    input_dim=architecture["input_dim"],
    hidden_layers=architecture["hidden_layers"],
    num_outputs=architecture["num_outputs"],
)

verification_model.load_state_dict(
    saved_submission_payload["state_dict"],
    strict=True,
)

verification_model = verification_model.to(device)
verification_model.eval()

verification_probabilities = um.predict_in_batches(
    verification_model,
    X_validation[:1024],
    batch_size=1024,
)

np.testing.assert_allclose(
    verification_probabilities,
    y_prob_validation_after_repair[:1024],
    rtol=1e-5,
    atol=1e-6,
)

print("Saved model artifact successfully verified.")

saved_validation_ids = pd.read_csv(
    validation_ids_path
)

if list(saved_validation_ids.columns) != [id_col]:
    raise RuntimeError(
        "validation_ids.csv has an invalid header."
    )

if len(saved_validation_ids) != len(validation_df):
    raise RuntimeError(
        "validation_ids.csv has an invalid number of rows."
    )

if not saved_validation_ids[id_col].is_unique:
    raise RuntimeError(
        "validation_ids.csv contains duplicated user IDs."
    )

required_submission_files = {
    "execution_time.txt",
    "model_artifact",
    "validation_ids.csv",
}

actual_submission_files = {
    path.name
    for path in submission_dir.iterdir()
    if path.is_file()
}

if actual_submission_files != required_submission_files:
    raise RuntimeError(
        "The submission folder does not contain exactly "
        "the three required files. "
        f"Found: {sorted(actual_submission_files)}"
    )

print("\nSubmission successfully created.")
print(f"Submission folder: {submission_dir.resolve()}")

for filename in sorted(required_submission_files):
    file_path = submission_dir / filename
    print(
        f"- {filename}: {file_path.stat().st_size} bytes"
    )
