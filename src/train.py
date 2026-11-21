import os
from pathlib import Path
import torch
from tqdm import tqdm
from components import ABCTransformer
from dataset import train_loader, train_dataset, val_loader, tokenizer
from config import checkpoint_file


def save_checkpoint(
    path: Path,
    model: ABCTransformer,
    optimizer: torch.optim.Optimizer,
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
    device: torch.device,
) -> tuple[int, float]:
    if not path.exists():
        return 0, float("inf")

    ckpt = torch.load(path, map_location=device, weights_only=True)
    raw_model = getattr(model, "_orig_mod", model)
    raw_model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    start_epoch = ckpt["epoch"] + 1
    best_val_loss = ckpt.get("val_loss", float("inf"))
    print(f"Resumed from {path} at epoch {start_epoch} (val_loss: {best_val_loss:.4f})")
    return start_epoch, best_val_loss


@torch.no_grad()
def evaluate(
    model: ABCTransformer, loader: torch.utils.data.DataLoader, device: torch.device
) -> float:
    model.eval()
    total_loss = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        total_loss += loss.item()
    return total_loss / len(loader)


def train(
    model: ABCTransformer, device: torch.device, num_epochs: int, lr: float
) -> None:
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr)

    ckpt_path = Path(checkpoint_file)
    best_ckpt_path = ckpt_path.with_name(f"best_{ckpt_path.name}")
    start_epoch, best_val_loss = load_checkpoint(ckpt_path, model, optimizer, device)

    num_training_steps = num_epochs * len(train_loader)
    start_training_steps = start_epoch * len(train_loader)
    progress_bar = tqdm(initial=start_training_steps, total=num_training_steps)

    for epoch in range(start_epoch, num_epochs):
        # Shift chunk boundaries every epoch
        train_dataset.set_random_offset()

        model.train()
        total_train_loss = 0.0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            _, loss = model(x, y)
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()
            progress_bar.update(1)

        avg_train_loss = total_train_loss / len(train_loader)
        avg_val_loss = evaluate(model, val_loader, device)

        print(
            f"Epoch {epoch + 1}/{num_epochs} | "
            f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}"
        )

        # Save latest checkpoint after every epoch
        save_checkpoint(
            ckpt_path, model, optimizer, epoch, avg_train_loss, avg_val_loss
        )

        # Save separate best checkpoint when validation improves
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_checkpoint(
                best_ckpt_path, model, optimizer, epoch, avg_train_loss, avg_val_loss
            )


if __name__ == "__main__":
    from config import n_embd, n_head, n_layer, block_size, learning_rate, device

    model = ABCTransformer(
        vocab_size=tokenizer.vocab_size,
        n_embd=n_embd,
        n_head=n_head,
        n_layer=n_layer,
        block_size=block_size,
    )

    train(model, device=device, lr=learning_rate, num_epochs=8)
