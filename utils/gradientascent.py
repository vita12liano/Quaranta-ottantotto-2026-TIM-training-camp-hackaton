import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

def set_batch_norm_to_eval(model):
    for module in model.modules():
        if isinstance(module, nn.BatchNorm1d):
            module.eval()


def stratified_repair_batch_indices(
    positive_indices,
    zero_positive_indices,
    batch_size,
    positive_user_fraction,
    max_steps,
    generator,
):
    """Yield deterministic mixed-user batches without early repetition."""
    positive_indices = torch.as_tensor(
        positive_indices,
        dtype=torch.long,
    )
    zero_positive_indices = torch.as_tensor(
        zero_positive_indices,
        dtype=torch.long,
    )

    if positive_indices.ndim != 1:
        raise ValueError("positive_indices must be one-dimensional.")

    if zero_positive_indices.ndim != 1:
        raise ValueError(
            "zero_positive_indices must be one-dimensional."
        )

    if len(positive_indices) == 0:
        raise ValueError("There are no positive users to sample.")

    if len(zero_positive_indices) == 0:
        raise ValueError(
            "There are no zero-positive users to sample."
        )

    positive_batch_size = int(
        round(batch_size * positive_user_fraction)
    )
    positive_batch_size = max(
        1,
        min(positive_batch_size, batch_size - 1),
    )
    zero_positive_batch_size = (
        batch_size - positive_batch_size
    )

    pools = [positive_indices, zero_positive_indices]
    requested_counts = [
        positive_batch_size,
        zero_positive_batch_size,
    ]
    orders = [
        pool[
            torch.randperm(
                len(pool),
                generator=generator,
            )
        ]
        for pool in pools
    ]
    cursors = [0, 0]

    for _ in range(max_steps):
        batch_parts = []

        for pool_number, requested_count in enumerate(
            requested_counts
        ):
            pool = pools[pool_number]
            remaining_count = requested_count
            selected_parts = []

            while remaining_count > 0:
                order = orders[pool_number]
                cursor = cursors[pool_number]
                available_count = len(order) - cursor

                if available_count == 0:
                    order = pool[
                        torch.randperm(
                            len(pool),
                            generator=generator,
                        )
                    ]
                    orders[pool_number] = order
                    cursors[pool_number] = 0
                    cursor = 0
                    available_count = len(order)

                take_count = min(
                    remaining_count,
                    available_count,
                )
                selected_parts.append(
                    order[cursor:cursor + take_count]
                )
                cursors[pool_number] += take_count
                remaining_count -= take_count

            batch_parts.append(torch.cat(selected_parts))

        batch_indices = torch.cat(batch_parts)
        within_batch_order = torch.randperm(
            len(batch_indices),
            generator=generator,
        )
        yield batch_indices[within_batch_order]


def gradient_ascent_unlearning(
    model,
    X_forget,
    y_forget,
    device,
    learning_rate=3e-5,
    epochs=1,
    batch_size=512,
    max_grad_norm=1.0,
    random_seed=42,
):
    X_forget = np.asarray(X_forget, dtype=np.float32)
    y_forget = np.asarray(y_forget, dtype=np.float32)

    if X_forget.ndim != 2:
        raise ValueError("X_forget must be two-dimensional.")

    if y_forget.ndim != 2:
        raise ValueError("y_forget must be two-dimensional.")

    if len(X_forget) == 0:
        raise ValueError("The forget dataset is empty.")

    if len(X_forget) != len(y_forget):
        raise ValueError(
            "X_forget and y_forget have different numbers of samples."
        )

    if learning_rate <= 0:
        raise ValueError("learning_rate must be greater than zero.")

    if epochs <= 0:
        raise ValueError("epochs must be greater than zero.")

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")

    X_tensor = torch.from_numpy(X_forget)
    y_tensor = torch.from_numpy(y_forget)

    forget_dataset = TensorDataset(
        X_tensor,
        y_tensor,
    )

    generator = torch.Generator()
    generator.manual_seed(random_seed)

    forget_loader = DataLoader(
        forget_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )

    model = model.to(device)
    model.train()

    # Do not update BatchNorm running statistics using forget data.
    set_batch_norm_to_eval(model)

    loss_function = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    loss_history = []

    for epoch in range(epochs):
        epoch_loss_sum = 0.0
        epoch_samples = 0

        for X_batch, y_batch in forget_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad(set_to_none=True)

            logits = model(X_batch)
            forget_loss = loss_function(logits, y_batch)

            if not torch.isfinite(forget_loss):
                raise FloatingPointError(
                    "The forget loss became NaN or infinite."
                )

            # Adam minimizes this value. Negating BCE therefore maximizes
            # the ordinary forget-set loss.
            ascent_loss = -forget_loss
            ascent_loss.backward()

            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=max_grad_norm,
            )

            if not np.isfinite(float(gradient_norm)):
                raise FloatingPointError(
                    "The gradient norm became NaN or infinite."
                )

            optimizer.step()

            batch_samples = len(X_batch)
            epoch_loss_sum += (
                float(forget_loss.detach().cpu()) * batch_samples
            )
            epoch_samples += batch_samples

        for parameter in model.parameters():
            if not torch.isfinite(parameter).all():
                raise FloatingPointError(
                    "A model parameter became NaN or infinite."
                )

        mean_epoch_loss = epoch_loss_sum / epoch_samples
        loss_history.append(mean_epoch_loss)

    model.eval()

    return {
        "loss_history": loss_history,
        "learning_rate": learning_rate,
        "epochs": epochs,
        "batch_size": batch_size,
        "max_grad_norm": max_grad_norm,
        "num_forget_samples": len(X_forget),
    }

def repair_on_retain(
    model,
    X_retain,
    y_retain,
    pos_weights,
    device,
    learning_rate=1e-5,
    batch_size=512,
    max_steps=20,
    max_grad_norm=1.0,
    random_seed=42,
    ranking_weight=0.0,
    positive_user_fraction=None,
):
    X_retain = np.asarray(X_retain, dtype=np.float32)
    y_retain = np.asarray(y_retain, dtype=np.float32)

    if X_retain.ndim != 2:
        raise ValueError("X_retain must be two-dimensional.")

    if y_retain.ndim != 2:
        raise ValueError("y_retain must be two-dimensional.")

    if len(X_retain) == 0:
        raise ValueError("The retain dataset is empty.")

    if len(X_retain) != len(y_retain):
        raise ValueError(
            "X_retain and y_retain have different numbers of samples."
        )

    if learning_rate <= 0:
        raise ValueError("learning_rate must be greater than zero.")

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")

    if max_steps <= 0:
        raise ValueError("max_steps must be greater than zero.")

    if ranking_weight < 0:
        raise ValueError(
            "ranking_weight must be greater than or equal to zero."
        )

    if positive_user_fraction is not None:
        if batch_size < 2:
            raise ValueError(
                "batch_size must be at least two for stratified sampling."
            )

        if isinstance(positive_user_fraction, bool):
            raise TypeError(
                "positive_user_fraction must be a number or None."
            )

        try:
            positive_user_fraction = float(
                positive_user_fraction
            )
        except (TypeError, ValueError):
            raise TypeError(
                "positive_user_fraction must be a number or None."
            )

        if not 0.0 < positive_user_fraction < 1.0:
            raise ValueError(
                "positive_user_fraction must be between zero and one."
            )

    pos_weights = torch.as_tensor(
        pos_weights,
        dtype=torch.float32,
        device=device,
    )

    expected_shape = (y_retain.shape[1],)

    if tuple(pos_weights.shape) != expected_shape:
        raise ValueError(
            f"pos_weights has shape {tuple(pos_weights.shape)}, "
            f"expected {expected_shape}."
        )

    X_tensor = torch.from_numpy(X_retain)
    y_tensor = torch.from_numpy(y_retain)

    generator = torch.Generator()
    generator.manual_seed(random_seed)

    positive_user_mask = torch.any(
        y_tensor > 0.5,
        dim=1,
    )
    positive_indices = torch.nonzero(
        positive_user_mask,
        as_tuple=False,
    ).flatten()
    zero_positive_indices = torch.nonzero(
        ~positive_user_mask,
        as_tuple=False,
    ).flatten()

    natural_positive_user_fraction = (
        len(positive_indices) / len(y_tensor)
    )

    positive_importance_weight = 1.0
    zero_positive_importance_weight = 1.0

    if positive_user_fraction is None:
        retain_dataset = TensorDataset(
            X_tensor,
            y_tensor,
        )
        retain_loader = DataLoader(
            retain_dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=generator,
        )
        batch_iterator = (
            (X_batch, y_batch, None)
            for X_batch, y_batch in retain_loader
        )
    else:
        positive_batch_size = int(
            round(batch_size * positive_user_fraction)
        )
        positive_batch_size = max(
            1,
            min(positive_batch_size, batch_size - 1),
        )
        sampled_positive_user_fraction = (
            positive_batch_size / batch_size
        )
        positive_importance_weight = (
            natural_positive_user_fraction
            / sampled_positive_user_fraction
        )
        zero_positive_importance_weight = (
            (1.0 - natural_positive_user_fraction)
            / (1.0 - sampled_positive_user_fraction)
        )
        index_iterator = stratified_repair_batch_indices(
            positive_indices=positive_indices,
            zero_positive_indices=zero_positive_indices,
            batch_size=batch_size,
            positive_user_fraction=positive_user_fraction,
            max_steps=max_steps,
            generator=generator,
        )
        batch_iterator = (
            (
                X_tensor[batch_indices],
                y_tensor[batch_indices],
                torch.where(
                    positive_user_mask[batch_indices],
                    positive_importance_weight,
                    zero_positive_importance_weight,
                ),
            )
            for batch_indices in index_iterator
        )

    model = model.to(device)
    model.train()

    # Keep the original BatchNorm running statistics.
    set_batch_norm_to_eval(model)

    loss_function = nn.BCEWithLogitsLoss(
        pos_weight=pos_weights,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    steps_completed = 0
    weighted_bce_loss_sum = 0.0
    ranking_loss_sum = 0.0
    total_loss_sum = 0.0
    samples_processed = 0

    positive_users_processed = 0
    zero_positive_users_processed = 0

    for X_batch, y_batch, sampling_weights in batch_iterator:
        if steps_completed >= max_steps:
            break

        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        batch_positive_user_mask = torch.any(
            y_batch > 0.5,
            dim=1,
        )
        positive_users_processed += int(
            batch_positive_user_mask.sum().detach().cpu()
        )
        zero_positive_users_processed += int(
            (~batch_positive_user_mask).sum().detach().cpu()
        )

        optimizer.zero_grad(set_to_none=True)

        logits = model(X_batch)

        if sampling_weights is None:
            weighted_bce_loss = loss_function(
                logits,
                y_batch,
            )
        else:
            sampling_weights = sampling_weights.to(device)
            bce_loss_per_element = (
                torch.nn.functional.binary_cross_entropy_with_logits(
                    logits,
                    y_batch,
                    pos_weight=pos_weights,
                    reduction="none",
                )
            )
            bce_loss_per_user = bce_loss_per_element.mean(dim=1)
            weighted_bce_loss = (
                bce_loss_per_user * sampling_weights
            ).mean()

        pairwise_ranking_loss = torch.zeros(
            (),
            dtype=logits.dtype,
            device=device,
        )

        if ranking_weight > 0:
            positive_mask = y_batch > 0.5
            negative_mask = ~positive_mask
            pair_mask = (
                positive_mask.unsqueeze(2)
                & negative_mask.unsqueeze(1)
            )

            if torch.any(pair_mask):
                # For every positive-negative label pair, penalize a
                # negative logit that is greater than the positive logit.
                pairwise_losses = torch.nn.functional.softplus(
                    logits.unsqueeze(1)
                    - logits.unsqueeze(2)
                )
                pairwise_ranking_loss = (
                    pairwise_losses[pair_mask].mean()
                )

        repair_loss = (
            weighted_bce_loss
            + ranking_weight * pairwise_ranking_loss
        )

        if not torch.isfinite(repair_loss):
            raise FloatingPointError(
                "The repair loss became NaN or infinite."
            )

        repair_loss.backward()

        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=max_grad_norm,
        )

        gradient_norm_value = float(
            gradient_norm.detach().cpu()
        )

        if not np.isfinite(gradient_norm_value):
            raise FloatingPointError(
                "The repair gradient norm became NaN or infinite."
            )

        optimizer.step()

        batch_samples = len(X_batch)
        weighted_bce_loss_sum += (
            float(weighted_bce_loss.detach().cpu())
            * batch_samples
        )
        ranking_loss_sum += (
            float(pairwise_ranking_loss.detach().cpu())
            * batch_samples
        )
        total_loss_sum += (
            float(repair_loss.detach().cpu())
            * batch_samples
        )
        samples_processed += batch_samples
        steps_completed += 1

    for parameter in model.parameters():
        if not torch.isfinite(parameter).all():
            raise FloatingPointError(
                "A model parameter became NaN or infinite during repair."
            )

    model.eval()

    return {
        "mean_weighted_loss": (
            weighted_bce_loss_sum / samples_processed
        ),
        "mean_pairwise_ranking_loss": (
            ranking_loss_sum / samples_processed
        ),
        "mean_total_loss": total_loss_sum / samples_processed,
        "steps_completed": steps_completed,
        "samples_processed": samples_processed,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "max_grad_norm": max_grad_norm,
        "ranking_weight": ranking_weight,
        "positive_user_fraction": positive_user_fraction,
        "natural_positive_user_fraction": (
            natural_positive_user_fraction
        ),
        "sampled_positive_user_fraction": (
            positive_users_processed / samples_processed
        ),
        "positive_users_processed": positive_users_processed,
        "zero_positive_users_processed": (
            zero_positive_users_processed
        ),
        "positive_importance_weight": (
            positive_importance_weight
        ),
        "zero_positive_importance_weight": (
            zero_positive_importance_weight
        ),
    }
