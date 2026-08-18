import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from data import (
    load_array,
    load_ecg_dataset,
    make_loader,
    normalize_labels,
    stratified_split,
)
from model import ALSTMFCN


def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum = correct = count = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss_sum += criterion(logits, y).item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            count += y.size(0)
    return loss_sum / count, correct / count


def main():
    parser = argparse.ArgumentParser(description="Train ALSTM-FCN-SE")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ecg-dir", help="folder containing normal/ and abnormal/")
    source.add_argument("--x-train", help="NumPy feature array")
    parser.add_argument("--y-train", help="NumPy label array (required with --x-train)")
    parser.add_argument("--target-length", type=int, help="ECG padding length (default: longest beat)")
    parser.add_argument("--x-val")
    parser.add_argument("--y-val")
    parser.add_argument("--output", default="checkpoints/best.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-ratio", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.ecg_dir:
        x, y, classes = load_ecg_dataset(args.ecg_dir, args.target_length)
    else:
        if not args.y_train:
            parser.error("--y-train is required when --x-train is used")
        x = load_array(args.x_train).astype(np.float32)
        y, classes = normalize_labels(load_array(args.y_train))
    if len(x) != len(y) or x.ndim != 3:
        raise ValueError("X must have shape (samples, variables, timesteps) and match y")

    if args.x_val and args.y_val:
        x_val = load_array(args.x_val).astype(np.float32)
        raw_val = load_array(args.y_val).reshape(-1)
        mapping = {value: index for index, value in enumerate(classes.tolist())}
        try:
            y_val = np.array([mapping[value] for value in raw_val], dtype=np.int64)
        except KeyError as exc:
            raise ValueError(f"Validation label {exc.args[0]!r} is absent from training labels") from exc
    else:
        train_ids, val_ids = stratified_split(y, args.val_ratio, args.seed)
        x, x_val = x[train_ids], x[val_ids]
        y, y_val = y[train_ids], y[val_ids]

    train_loader = make_loader(x, y, args.batch_size, True)
    val_loader = make_loader(x_val, y_val, args.batch_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ALSTMFCN(x.shape[1], x.shape[2], len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    best_accuracy = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = correct = count = 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * batch_y.size(0)
            correct += (logits.argmax(1) == batch_y).sum().item()
            count += batch_y.size(0)
        val_loss, val_accuracy = evaluate(model, val_loader, criterion, device)
        print(f"epoch={epoch:03d} train_loss={running_loss/count:.4f} train_acc={correct/count:.4f} val_loss={val_loss:.4f} val_acc={val_accuracy:.4f}")
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save({
                "model_state": model.state_dict(),
                "config": {"num_variables": x.shape[1], "num_timesteps": x.shape[2], "num_classes": len(classes)},
                "classes": classes.tolist(),
                "best_val_accuracy": best_accuracy,
            }, output)

    output.with_suffix(".json").write_text(json.dumps({"best_val_accuracy": best_accuracy, "classes": classes.tolist()}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Best checkpoint: {output} (validation accuracy {best_accuracy:.4f}, device {device})")


if __name__ == "__main__":
    main()
