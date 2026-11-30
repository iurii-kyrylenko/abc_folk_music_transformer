import math
import os
from pathlib import Path
import torch
from tqdm import tqdm
from components import ABCTransformer
from dataset import train_loader, train_dataset, val_loader, tokenizer
from config.cfg import checkpoint_file


def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.1,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine decay down to min_lr_ratio * max_lr."""

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(
            max(1, total_steps - warmup_steps)
        )
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def save_checkpoint(
    path: Path,
    model: ABCTransformer,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    train_loss: float,
    val_loss: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    raw_model = getattr(model, "_orig_mod", model)

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": raw_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,
        },
        tmp_path,
    )
    os.replace(tmp_path, path)


def load_checkpoint(
    path: Path,
    model: ABCTransformer,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
) -> tuple[int, float]:
    if not path.exists():
        return 0, float("inf")

    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    raw_model = getattr(model, "_orig_mod", model)
    raw_model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    if "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])

    # Move momentum/variance buffers to MPS, keeping scalar `step` on CPU
    for state in optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                if k == "step":
                    state[k] = v.cpu()
                else:
                    state[k] = v.to(device=device, non_blocking=True)

    start_epoch = ckpt["epoch"] + 1
    best_val_loss = ckpt.get("val_loss", float("inf"))
    del ckpt

    if device.type == "mps":
        torch.mps.empty_cache()

    print(f"Resumed from {path} at epoch {start_epoch} (val_loss: {best_val_loss:.4f})")
    return start_epoch, best_val_loss


@torch.no_grad()
def evaluate(
    model: ABCTransformer,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    use_amp: bool,
) -> float:
    model.eval()
    total_loss = 0.0
    for x, y in loader:
        with torch.amp.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=use_amp
        ):
            _, loss = model(x, y)
        total_loss += loss.item()
    return total_loss / len(loader)


def train(
    model: ABCTransformer, device: torch.device, num_epochs: int, lr: float
) -> None:
    model.to(device)
    use_amp = device.type in ("mps", "cuda")

    # Separate weight decay: apply to 2D weights, skip 1D norms/embeddings
    decay_params = [p for p in model.parameters() if p.dim() >= 2]
    nodecay_params = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 0.01},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )

    num_training_steps = num_epochs * len(train_loader)
    warmup_steps = int(0.03 * num_training_steps)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, warmup_steps=warmup_steps, total_steps=num_training_steps
    )

    ckpt_path = Path(checkpoint_file)
    best_ckpt_path = ckpt_path.with_name(f"best_{ckpt_path.name}")
    start_epoch, best_val_loss = load_checkpoint(
        ckpt_path, model, optimizer, scheduler, device
    )

    start_training_steps = start_epoch * len(train_loader)
    progress_bar = tqdm(initial=start_training_steps, total=num_training_steps)

    for epoch in range(start_epoch, num_epochs):
        train_dataset.set_random_offset()

        model.train()
        total_train_loss = 0.0

        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=use_amp
            ):
                _, loss = model(x, y)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            total_train_loss += loss.item()
            progress_bar.update(1)

        avg_train_loss = total_train_loss / len(train_loader)
        avg_val_loss = evaluate(model, val_loader, device, use_amp)
        current_lr = scheduler.get_last_lr()[0]

        print(
            f"Epoch {epoch + 1}/{num_epochs} | "
            f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | "
            f"LR: {current_lr:.2e}"
        )

        save_checkpoint(
            ckpt_path,
            model,
            optimizer,
            scheduler,
            epoch,
            avg_train_loss,
            avg_val_loss,
        )

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_checkpoint(
                best_ckpt_path,
                model,
                optimizer,
                scheduler,
                epoch,
                avg_train_loss,
                avg_val_loss,
            )


if __name__ == "__main__":
    from config.cfg import n_embd, n_head, n_layer, block_size, learning_rate, device

    model = ABCTransformer(
        vocab_size=tokenizer.vocab_size,
        n_embd=n_embd,
        n_head=n_head,
        n_layer=n_layer,
        block_size=block_size,
    )

    train(model, device=device, lr=learning_rate, num_epochs=20)
