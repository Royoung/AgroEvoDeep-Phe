"""Train the Daily TT Emulation Module.

The module estimates daily thermal time (TT) from daily maximum and minimum
temperatures using APSIM-derived daily TT as the training target. Its weights
remain fixed during knowledge-guided training.
"""

from argparse import ArgumentParser
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, random_split


REPO_ROOT = Path(__file__).resolve().parent


class TimeSeriesDataset(Dataset):
    """Each MID_year identifies the daily records from one APSIM simulation run and year."""

    def __init__(self, csv_path: Path):
        df = pd.read_csv(csv_path)
        required = {"MID_year", "MaxT", "MinT", "DeltaTT"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Input CSV missing columns: {sorted(missing)}")

        self.sequences = []
        self.labels = []
        self.masks = []
        self.keys = []

        for key, group in df.groupby("MID_year"):
            features = group[["MaxT", "MinT"]].copy()
            features["MaxT"] = features["MaxT"] / 36.0
            features["MinT"] = features["MinT"] / 36.0

            label = group["DeltaTT"].to_numpy()
            self.sequences.append(torch.tensor(features.to_numpy(), dtype=torch.float32))
            self.labels.append(torch.tensor(label, dtype=torch.float32))
            self.masks.append(torch.ones(len(label), dtype=torch.float32))
            self.keys.append(str(key))

        if not self.sequences:
            raise ValueError("No sequences were selected for this split.")

        self.max_len = max(seq.size(0) for seq in self.sequences)
        self._pad_sequences()

    def _pad_sequences(self) -> None:
        for i, seq in enumerate(self.sequences):
            pad_len = self.max_len - seq.size(0)
            if pad_len == 0:
                continue
            self.sequences[i] = torch.cat([seq, torch.zeros(pad_len, 2)], dim=0)
            self.labels[i] = torch.cat([self.labels[i], torch.zeros(pad_len)], dim=0)
            self.masks[i] = torch.cat([self.masks[i], torch.zeros(pad_len)], dim=0)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        return self.sequences[index], self.labels[index], self.masks[index], self.keys[index]


class PiecewiseMLP(nn.Module):
    """Daily TT Emulation Module used to reproduce the temperature response in APSIM."""

    def __init__(self, input_size: int = 2, hidden_size: int = 32, output_size: int = 1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, output_size),
        )

    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        return self.mlp(x.reshape(batch_size * seq_len, -1)).reshape(batch_size, seq_len)


def masked_mse_loss(prediction, target, mask):
    loss = (prediction - target) ** 2
    return (loss * mask).sum() / (mask.sum() + 1e-8)


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    for x, y, mask, _ in loader:
        x = x.to(device)
        y = y.to(device)
        mask = mask.to(device)

        optimizer.zero_grad()
        loss = masked_mse_loss(model(x), y, mask)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item())
    return total_loss / max(len(loader), 1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    for x, y, mask, _ in loader:
        x = x.to(device)
        y = y.to(device)
        mask = mask.to(device)
        total_loss += float(masked_mse_loss(model(x), y, mask).item())
    return total_loss / max(len(loader), 1)


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    rows = []
    for x, y, mask, keys in loader:
        prediction = model(x.to(device)).cpu()
        for pred_seq, target_seq, mask_seq, key in zip(prediction, y, mask, keys):
            valid_len = int(mask_seq.sum().item())
            for timestep in range(valid_len):
                rows.append(
                    {
                        "MID_year": key,
                        "timestep": timestep,
                        "prediction": float(pred_seq[timestep].item()),
                        "APSIM": float(target_seq[timestep].item()),
                    }
                )
    return pd.DataFrame(rows)


def parse_args():
    parser = ArgumentParser(description="Train the Daily TT Emulation Module.")
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=REPO_ROOT / "data" / "pretraining" / "Final_climate_output.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "pretraining",
    )
    parser.add_argument("--model-name", default="ArgoEvoDeep-Phe_model_pretrain.pth")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--learning-rate", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Split complete APSIM run-year sequences into training and test sets in a 3:1 ratio.
    dataset = TimeSeriesDataset(args.csv_path)
    train_size = len(dataset) * 3 // 4
    if train_size == 0:
        raise ValueError("Pretraining requires at least two MID_year sequences.")
    train_dataset, test_dataset = random_split(
        dataset, [train_size, len(dataset) - train_size],
        generator=torch.Generator().manual_seed(args.seed),
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    model = PiecewiseMLP().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        test_loss = evaluate(model, test_loader, device)
        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch:03d}: train={train_loss:.6f}, test={test_loss:.6f}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    collect_predictions(model, train_loader, device).to_csv(
        args.output_dir / "train_predictions.csv", index=False
    )
    collect_predictions(model, test_loader, device).to_csv(
        args.output_dir / "test_predictions.csv", index=False
    )

    model_path = args.output_dir / args.model_name
    torch.save(model.state_dict(), model_path)
    print(f"Saved pretrained Daily TT Emulation Module to: {model_path}")


if __name__ == "__main__":
    main()
