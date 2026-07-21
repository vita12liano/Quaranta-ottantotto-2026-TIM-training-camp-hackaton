import numpy as np
from sklearn.metrics import roc_auc_score

def predict_in_batches(model, X, batch_size=1024):
    X = np.asarray(X, dtype=np.float32)
    if len(X) == 0:
        raise ValueError("Cannot evaluate an empty dataset.")
    predictions = []
    for start in range(0, len(X), batch_size):
        end = start + batch_size
        predictions.append(
            model.predict_proba(X[start:end])
        )
    y_prob = np.concatenate(predictions, axis=0)

    if not np.isfinite(y_prob).all():
        raise ValueError(
            "Model predictions contain NaN or infinite values."
        )
    return y_prob

def precision_at_k(y_true, y_prob, k=10):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    if y_true.shape != y_prob.shape:
        raise ValueError(
            f"Shape mismatch: y_true={y_true.shape}, "
            f"y_prob={y_prob.shape}"
        )

    if y_true.ndim != 2:
        raise ValueError(
            "y_true and y_prob must be two-dimensional."
        )

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    k = min(k, y_true.shape[1])

    top_k_indices = np.argsort(
        y_prob,
        axis=1,
    )[:, -k:]

    relevant_predictions = np.take_along_axis(
        y_true,
        top_k_indices,
        axis=1,
    )

    precision_per_user = (
        relevant_predictions.sum(axis=1) / k
    )

    return float(np.mean(precision_per_user))

def compute_bce_loss_per_sample(
    y_true,
    y_prob,
    eps=1e-7,
):
    y_true = np.asarray(y_true, dtype=np.float32)
    y_prob = np.asarray(y_prob, dtype=np.float32)
    if y_true.shape != y_prob.shape:
        raise ValueError(
            f"Shape mismatch: y_true={y_true.shape}, "
            f"y_prob={y_prob.shape}"
        )
    y_prob = np.clip(y_prob, eps, 1.0 - eps)
    bce = -(
        y_true * np.log(y_prob)
        + (1.0 - y_true) * np.log(1.0 - y_prob)
    )
    return np.mean(bce, axis=1)

def evaluate_precision_at_10(
    model,
    X,
    y_true,
    batch_size=1024,
):
    y_prob = predict_in_batches(
        model,
        X,
        batch_size=batch_size,
    )
    precision = precision_at_k(
        y_true,
        y_prob,
        k=10,
    )
    return {
        "precision_at_10": precision,
        "num_samples": len(y_true),
    }

def evaluate_mia_resistance(
    model,
    X_forget,
    y_forget,
    X_nonmember,
    y_nonmember,
    batch_size=1024,
):
    y_prob_forget = predict_in_batches(
        model,
        X_forget,
        batch_size=batch_size,
    )
    y_prob_nonmember = predict_in_batches(
        model,
        X_nonmember,
        batch_size=batch_size,
    )
    forget_losses = compute_bce_loss_per_sample(
        y_forget,
        y_prob_forget,
    )
    nonmember_losses = compute_bce_loss_per_sample(
        y_nonmember,
        y_prob_nonmember,
    )
    membership_labels = np.concatenate(
        [
            np.ones(len(forget_losses)),
            np.zeros(len(nonmember_losses)),
        ]
    )
    membership_scores = np.concatenate(
        [
            -forget_losses,
            -nonmember_losses,
        ]
    )
    mia_auc = float(
        roc_auc_score(
            membership_labels,
            membership_scores,
        )
    )
    mia_resistance = 1.0 - 2.0 * abs(mia_auc - 0.5)
    mia_resistance = float(
        np.clip(mia_resistance, 0.0, 1.0)
    )
    return {
        "mia_auc": mia_auc,
        "mia_resistance": mia_resistance,
        "forget_loss_mean": float(
            np.mean(forget_losses)
        ),
        "nonmember_loss_mean": float(
            np.mean(nonmember_losses)
        ),
        "forget_loss_std": float(
            np.std(forget_losses)
        ),
        "nonmember_loss_std": float(
            np.std(nonmember_losses)
        ),
        "num_forget_samples": len(forget_losses),
        "num_nonmember_samples": len(nonmember_losses),
    }