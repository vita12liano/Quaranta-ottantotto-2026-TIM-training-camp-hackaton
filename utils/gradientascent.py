import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

def set_batch_norm_to_eval(model):
    for module in model.modules():
        if isinstance(module, nn.BatchNorm1d):
            module.eval()


def compute_pairwise_ranking_loss(
    logits,
    targets,
    hard_negative_count=None,
):
    """Compute all-pairs or per-user hard-negative ranking loss."""
    if logits.ndim != 2 or targets.ndim != 2:
        raise ValueError(
            "logits and targets must be two-dimensional."
        )

    if logits.shape != targets.shape:
        raise ValueError(
            f"Shape mismatch: logits={tuple(logits.shape)}, "
            f"targets={tuple(targets.shape)}."
        )

    if hard_negative_count is not None:
        if not isinstance(hard_negative_count, int):
            raise TypeError(
                "hard_negative_count must be an integer or None."
            )

        if hard_negative_count <= 0:
            raise ValueError(
                "hard_negative_count must be greater than zero."
            )

    positive_mask = targets > 0.5
    negative_mask = ~positive_mask

    if hard_negative_count is None:
        pair_mask = (
            positive_mask.unsqueeze(2)
            & negative_mask.unsqueeze(1)
        )

        if not torch.any(pair_mask):
            return logits.sum() * 0.0

        pairwise_losses = torch.nn.functional.softplus(
            logits.unsqueeze(1)
            - logits.unsqueeze(2)
        )
        return pairwise_losses[pair_mask].mean()

    number_of_labels = logits.shape[1]
    selected_negative_count = min(
        hard_negative_count,
        number_of_labels,
    )

    masked_negative_logits = logits.masked_fill(
        ~negative_mask,
        float("-inf"),
    )
    hard_negative_logits, hard_negative_indices = torch.topk(
        masked_negative_logits,
        k=selected_negative_count,
        dim=1,
    )
    valid_hard_negatives = torch.gather(
        negative_mask,
        dim=1,
        index=hard_negative_indices,
    )

    pair_mask = (
        positive_mask.unsqueeze(2)
        & valid_hard_negatives.unsqueeze(1)
    )
    pairs_per_user = pair_mask.sum(dim=(1, 2))
    valid_users = pairs_per_user > 0

    if not torch.any(valid_users):
        return logits.sum() * 0.0

    pairwise_losses = torch.nn.functional.softplus(
        hard_negative_logits.unsqueeze(1)
        - logits.unsqueeze(2)
    )
    pairwise_loss_per_user = (
        (pairwise_losses * pair_mask).sum(dim=(1, 2))
        / pairs_per_user.clamp(min=1)
    )

    return pairwise_loss_per_user[valid_users].mean()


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
    hard_negative_count=None,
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

    if hard_negative_count is not None:
        if not isinstance(hard_negative_count, int):
            raise TypeError(
                "hard_negative_count must be an integer or None."
            )

        if hard_negative_count <= 0:
            raise ValueError(
                "hard_negative_count must be greater than zero."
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

    retain_dataset = TensorDataset(
        X_tensor,
        y_tensor,
    )

    generator = torch.Generator()
    generator.manual_seed(random_seed)

    retain_loader = DataLoader(
        retain_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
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

    for X_batch, y_batch in retain_loader:
        if steps_completed >= max_steps:
            break

        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad(set_to_none=True)

        logits = model(X_batch)
        weighted_bce_loss = loss_function(logits, y_batch)

        pairwise_ranking_loss = torch.zeros(
            (),
            dtype=logits.dtype,
            device=device,
        )

        if ranking_weight > 0:
            pairwise_ranking_loss = (
                compute_pairwise_ranking_loss(
                    logits=logits,
                    targets=y_batch,
                    hard_negative_count=hard_negative_count,
                )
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
        "hard_negative_count": hard_negative_count,
    }
