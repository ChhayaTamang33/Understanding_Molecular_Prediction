"""Train a molecular GNN on the Delaney/ESOL solubility CSV.

Run from the project directory:
    python train.py
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


from model import MolecularGNN
from utils import smiles_to_graph, collate_graphs, graph_batch_to_device



ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "delaney-processed.csv"
OUTPUT_DIR = ROOT / "artifacts"
MODEL_FILE = OUTPUT_DIR / "gnn_model.pt"
PREDICTIONS_FILE = OUTPUT_DIR / "predictions.csv"
METRICS_FILE = OUTPUT_DIR / "metrics.json"



# Common column names used by the Delaney/ESOL dataset. If yours differ, adjust these
SMILES_COL = "smiles"
TARGET_COL = "measured log solubility in mols per litre"
ID_COL = "Compound ID"

SEED = 42
BATCH_SIZE = 32
HIDDEN_DIM = 64
NUM_LAYERS = 3
DROPOUT = 0.15
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
MAX_EPOCHS = 250
PATIENCE = 30


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_dataset():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}\nPlace {DATA_FILE.name} next to train.py.")
    df = pd.read_csv(DATA_FILE)
    df.columns = df.columns.str.strip()
    required = [SMILES_COL, TARGET_COL]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}. Available columns: {list(df.columns)}")
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    df = df.dropna(subset=[SMILES_COL, TARGET_COL]).reset_index(drop=True)
    return df


def make_graphs(df: pd.DataFrame):
    graphs, kept_rows, invalid_smiles = [], [], []
    for index, row in df.iterrows():
        compound_id = row[ID_COL] if ID_COL in df.columns else str(index)
        graph = smiles_to_graph(row[SMILES_COL], row[TARGET_COL], compound_id)
        if graph is None:
            invalid_smiles.append(str(row[SMILES_COL]))
            continue
        graphs.append(graph)
        kept_rows.append(row)
    kept_df = pd.DataFrame(kept_rows).reset_index(drop=True)
    return graphs, kept_df, invalid_smiles


def split_indices(n: int, seed: int = SEED):
    """Reproducible 80/10/10 train/validation/test split."""
    indices = np.arange(n)
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)
    n_train = int(0.8 * n)
    n_val = int(0.1 * n)
    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]
    return train_idx, val_idx, test_idx


def evaluate(model, graphs, indices, device):
    model.eval()
    loader = DataLoader([graphs[i] for i in indices], batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_graphs)
    predictions, actual = [], []
    with torch.no_grad():
        for batch in loader:
            batch = graph_batch_to_device(batch, device)
            pred = model(batch["x"], batch["edge_index"], batch["edge_attr"], batch["graph_index"], batch["num_graphs"])
            predictions.extend(pred.cpu().numpy().tolist())
            actual.extend(batch["y"].cpu().numpy().tolist())
    return np.array(actual), np.array(predictions)



def calculate_metrics(y_true, y_pred):
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }



def main():
    set_seed()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")


    df = load_dataset()
    graphs, kept_df, invalid = make_graphs(df)
    if len(graphs) < 20:
        raise ValueError(f"Only {len(graphs)} valid molecular graphs were created. Check your dataset/SMILES.")
    if invalid:
        print(f"Skipped {len(invalid)} invalid SMILES.")
    print(f"Loaded {len(graphs)} valid molecules.")

    train_idx, val_idx, test_idx = split_indices(len(graphs))
    train_loader = DataLoader([graphs[i] for i in train_idx], batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_graphs)

    model = MolecularGNN(hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS, dropout=DROPOUT).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loss_fn = torch.nn.MSELoss()

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        train_losses = []
        for batch in train_loader:
            batch = graph_batch_to_device(batch, device)
            optimizer.zero_grad()
            pred = model(batch["x"], batch["edge_index"], batch["edge_attr"], batch["graph_index"], batch["num_graphs"])
            loss = loss_fn(pred, batch["y"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            train_losses.append(float(loss.item()))

        y_val, val_pred = evaluate(model, graphs, val_idx, device)
        val_loss = float(mean_squared_error(y_val, val_pred))
        train_loss = float(np.mean(train_losses))
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "model_config": {
                    "atom_feature_dim": 27,
                    "bond_feature_dim": 4,
                    "hidden_dim": HIDDEN_DIM,
                    "num_layers": NUM_LAYERS,
                    "dropout": DROPOUT,
                },
                "seed": SEED,
                "best_epoch": best_epoch,
            }, MODEL_FILE)
        else:
            epochs_without_improvement += 1


        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch:03d} | train MSE {train_loss:.4f} | val MSE {val_loss:.4f}")
        if epochs_without_improvement >= PATIENCE:
            print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}).")
            break

    # Reload the best validation checkpoint before test evaluation.
    checkpoint = torch.load(MODEL_FILE, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    y_test, test_pred = evaluate(model, graphs, test_idx, device)
    test_metrics = calculate_metrics(y_test, test_pred)
    y_train, train_pred = evaluate(model, graphs, train_idx, device)
    train_metrics = calculate_metrics(y_train, train_pred)
    y_val, val_pred = evaluate(model, graphs, val_idx, device)
    val_metrics = calculate_metrics(y_val, val_pred)

    # Store predictions for all rows with their split labels.
    split_lookup = {}
    for label, idxs in [("train", train_idx), ("validation", val_idx), ("test", test_idx)]:
        for idx in idxs:
            split_lookup[int(idx)] = label
    all_y, all_pred = evaluate(model, graphs, np.arange(len(graphs)), device)
    prediction_df = kept_df.copy()
    prediction_df["gnn_predicted_log_solubility"] = all_pred
    prediction_df["prediction_error"] = all_pred - all_y
    prediction_df["absolute_error"] = np.abs(all_pred - all_y)
    prediction_df["split"] = [split_lookup[i] for i in range(len(prediction_df))]
    prediction_df.to_csv(PREDICTIONS_FILE, index=False)

    metrics = {
        "dataset": DATA_FILE.name,
        "valid_molecules": len(graphs),
        "invalid_smiles_skipped": len(invalid),
        "split_sizes": {"train": len(train_idx), "validation": len(val_idx), "test": len(test_idx)},
        "best_epoch": best_epoch,
        "seed": SEED,
        "train": train_metrics,
        "validation": val_metrics,
        "test": test_metrics,
        "training_history": history,
    }
    with open(METRICS_FILE, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    print("\nFinal results using best validation checkpoint:")
    print(f"Train      RMSE: {train_metrics['rmse']:.4f} | MAE: {train_metrics['mae']:.4f} | R2: {train_metrics['r2']:.4f}")
    print(f"Validation  RMSE: {val_metrics['rmse']:.4f} | MAE: {val_metrics['mae']:.4f} | R2: {val_metrics['r2']:.4f}")
    print(f"Test       RMSE: {test_metrics['rmse']:.4f} | MAE: {test_metrics['mae']:.4f} | R2: {test_metrics['r2']:.4f}")
    print(f"Saved checkpoint: {MODEL_FILE}")
    print(f"Saved predictions: {PREDICTIONS_FILE}")
    print(f"Saved metrics: {METRICS_FILE}")


if __name__ == "__main__":
    main()
