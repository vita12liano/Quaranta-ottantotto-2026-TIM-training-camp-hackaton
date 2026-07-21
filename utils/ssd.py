import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, TensorDataset


def _validate_dataset_arrays(X, y, dataset_name):
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)

    if X.ndim != 2:
        raise ValueError(f"X_{dataset_name} must be two-dimensional.")

    if y.ndim != 2:
        raise ValueError(f"y_{dataset_name} must be two-dimensional.")

    if len(X) == 0:
        raise ValueError(f"The {dataset_name} dataset is empty.")

    if len(X) != len(y):
        raise ValueError(
            f"X_{dataset_name} and y_{dataset_name} have different "
            "numbers of samples."
        )

    if not np.isfinite(X).all():
        raise ValueError(
            f"X_{dataset_name} contains NaN or infinite values."
        )

    if not np.isfinite(y).all():
        raise ValueError(
            f"y_{dataset_name} contains NaN or infinite values."
        )

    return X, y


def _make_tensor_dataset(X, y):
    return TensorDataset(
        torch.from_numpy(X),
        torch.from_numpy(y),
    )


def _synchronize_device(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def compute_diagonal_fisher(
    model,
    dataset,
    device,
    batch_size=512,
    random_seed=42,
):
    """Approximate the diagonal Fisher with squared BCE gradients."""
    if len(dataset) == 0:
        raise ValueError("Cannot compute importance on an empty dataset.")

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")

    generator = torch.Generator()
    generator.manual_seed(random_seed)

    data_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )

    model = model.to(device)
    model.eval()

    importance = {
        name: torch.zeros_like(parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }

    loss_function = nn.BCEWithLogitsLoss()
    loss_sum = 0.0
    samples_processed = 0
    batches_processed = 0

    for X_batch, y_batch in data_loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        model.zero_grad(set_to_none=True)
        logits = model(X_batch)

        if logits.shape != y_batch.shape:
            raise ValueError(
                f"Model output shape {tuple(logits.shape)} does not "
                f"match target shape {tuple(y_batch.shape)}."
            )

        loss = loss_function(logits, y_batch)

        if not torch.isfinite(loss):
            raise FloatingPointError(
                "The loss became NaN or infinite while computing Fisher "
                "importance."
            )

        loss.backward()

        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue

            if parameter.grad is None:
                raise RuntimeError(
                    f"No gradient was computed for parameter {name}."
                )

            importance[name].add_(parameter.grad.detach().pow(2))

        batch_samples = len(X_batch)
        loss_sum += float(loss.detach().cpu()) * batch_samples
        samples_processed += batch_samples
        batches_processed += 1

    for name in importance:
        importance[name].div_(batches_processed)

        if not torch.isfinite(importance[name]).all():
            raise FloatingPointError(
                f"Fisher importance for {name} contains NaN or "
                "infinite values."
            )

    model.zero_grad(set_to_none=True)
    model.eval()

    return importance, {
        "mean_bce_loss": loss_sum / samples_processed,
        "samples_processed": samples_processed,
        "batches_processed": batches_processed,
    }


def dampen_selected_parameters(
    model,
    original_importance,
    forget_importance,
    selection_weighting=10.0,
    dampening_constant=1.0,
    exponent=1.0,
):
    """Dampen parameters whose forget importance is unusually high."""
    if selection_weighting <= 0:
        raise ValueError("selection_weighting must be greater than zero.")

    if dampening_constant <= 0:
        raise ValueError("dampening_constant must be greater than zero.")

    if exponent <= 0:
        raise ValueError("exponent must be greater than zero.")

    trainable_parameters = {
        name: parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }

    expected_names = set(trainable_parameters)

    if set(original_importance) != expected_names:
        raise ValueError(
            "original_importance does not match the model parameters."
        )

    if set(forget_importance) != expected_names:
        raise ValueError(
            "forget_importance does not match the model parameters."
        )

    total_elements = 0
    selected_elements = 0
    changed_elements = 0
    dampening_factor_sum = 0.0
    minimum_dampening_factor = float("inf")
    maximum_dampening_factor = float("-inf")
    per_parameter = {}

    with torch.no_grad():
        for name, parameter in trainable_parameters.items():
            original = original_importance[name]
            forget = forget_importance[name]

            if original.shape != parameter.shape:
                raise ValueError(
                    f"Original importance shape mismatch for {name}."
                )

            if forget.shape != parameter.shape:
                raise ValueError(
                    f"Forget importance shape mismatch for {name}."
                )

            selected = (
                forget
                > selection_weighting * original
            )

            parameter_elements = parameter.numel()
            parameter_selected = int(selected.sum().item())

            total_elements += parameter_elements
            selected_elements += parameter_selected

            parameter_statistics = {
                "elements": parameter_elements,
                "selected_elements": parameter_selected,
                "selected_fraction": (
                    parameter_selected / parameter_elements
                ),
            }

            if parameter_selected > 0:
                values_before_dampening = parameter[selected].clone()
                factors = (
                    dampening_constant
                    * original[selected]
                    / forget[selected]
                ).pow(exponent)
                factors.clamp_(min=0.0, max=1.0)

                if not torch.isfinite(factors).all():
                    raise FloatingPointError(
                        f"Dampening factors for {name} contain NaN or "
                        "infinite values."
                    )

                dampened_values = values_before_dampening * factors
                parameter[selected] = dampened_values

                parameter_changed = int(
                    torch.count_nonzero(
                        values_before_dampening != dampened_values
                    ).item()
                )
                changed_elements += parameter_changed

                factor_minimum = float(factors.min().cpu())
                factor_maximum = float(factors.max().cpu())
                factor_mean = float(factors.mean().cpu())

                dampening_factor_sum += float(factors.sum().cpu())
                minimum_dampening_factor = min(
                    minimum_dampening_factor,
                    factor_minimum,
                )
                maximum_dampening_factor = max(
                    maximum_dampening_factor,
                    factor_maximum,
                )

                parameter_statistics.update(
                    {
                        "factor_min": factor_minimum,
                        "factor_mean": factor_mean,
                        "factor_max": factor_maximum,
                        "changed_elements": parameter_changed,
                    }
                )

            per_parameter[name] = parameter_statistics

    if selected_elements == 0:
        raise RuntimeError(
            "SSD did not select any parameter. Reduce "
            "selection_weighting and run the experiment again."
        )

    if changed_elements == 0:
        raise RuntimeError(
            "SSD selected parameters but did not change any model weight."
        )

    for name, tensor in model.state_dict().items():
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise FloatingPointError(
                f"Model tensor {name} contains NaN or infinite values "
                "after SSD."
            )

    model.eval()

    return {
        "total_elements": total_elements,
        "selected_elements": selected_elements,
        "changed_elements": changed_elements,
        "selected_fraction": selected_elements / total_elements,
        "factor_min": minimum_dampening_factor,
        "factor_mean": dampening_factor_sum / selected_elements,
        "factor_max": maximum_dampening_factor,
        "per_parameter": per_parameter,
    }


def ssd_unlearning(
    model,
    X_retain,
    y_retain,
    X_forget,
    y_forget,
    device,
    batch_size=512,
    selection_weighting=10.0,
    dampening_constant=1.0,
    exponent=1.0,
    random_seed=42,
):
    """Run Selective Synaptic Dampening for a multi-label model."""
    X_retain, y_retain = _validate_dataset_arrays(
        X_retain,
        y_retain,
        "retain",
    )
    X_forget, y_forget = _validate_dataset_arrays(
        X_forget,
        y_forget,
        "forget",
    )

    if X_retain.shape[1] != X_forget.shape[1]:
        raise ValueError(
            "Retain and forget sets have different feature dimensions."
        )

    if y_retain.shape[1] != y_forget.shape[1]:
        raise ValueError(
            "Retain and forget sets have different target dimensions."
        )

    retain_dataset = _make_tensor_dataset(X_retain, y_retain)
    forget_dataset = _make_tensor_dataset(X_forget, y_forget)

    # The reference data approximates the data seen by the original model.
    # The validation split is intentionally kept outside this calculation.
    original_dataset = ConcatDataset(
        [retain_dataset, forget_dataset]
    )

    _synchronize_device(device)
    original_start_time = time.perf_counter()

    original_importance, original_fisher_statistics = (
        compute_diagonal_fisher(
            model=model,
            dataset=original_dataset,
            device=device,
            batch_size=batch_size,
            random_seed=random_seed,
        )
    )

    _synchronize_device(device)
    original_fisher_time_seconds = (
        time.perf_counter() - original_start_time
    )

    _synchronize_device(device)
    forget_start_time = time.perf_counter()

    forget_importance, forget_fisher_statistics = (
        compute_diagonal_fisher(
            model=model,
            dataset=forget_dataset,
            device=device,
            batch_size=batch_size,
            random_seed=random_seed,
        )
    )

    _synchronize_device(device)
    forget_fisher_time_seconds = (
        time.perf_counter() - forget_start_time
    )

    _synchronize_device(device)
    dampening_start_time = time.perf_counter()

    dampening_statistics = dampen_selected_parameters(
        model=model,
        original_importance=original_importance,
        forget_importance=forget_importance,
        selection_weighting=selection_weighting,
        dampening_constant=dampening_constant,
        exponent=exponent,
    )

    _synchronize_device(device)
    dampening_time_seconds = (
        time.perf_counter() - dampening_start_time
    )

    return {
        "selection_weighting": selection_weighting,
        "dampening_constant": dampening_constant,
        "exponent": exponent,
        "batch_size": batch_size,
        "reference_samples": len(original_dataset),
        "forget_samples": len(forget_dataset),
        "original_fisher": original_fisher_statistics,
        "forget_fisher": forget_fisher_statistics,
        "dampening": dampening_statistics,
        "original_fisher_time_seconds": (
            original_fisher_time_seconds
        ),
        "forget_fisher_time_seconds": forget_fisher_time_seconds,
        "dampening_time_seconds": dampening_time_seconds,
    }
