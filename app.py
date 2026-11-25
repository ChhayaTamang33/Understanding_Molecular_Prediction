"""Streamlit dashboard for the trained molecular solubility GNN.
Run: streamlit run app.py
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import torch
from rdkit import Chem
from rdkit.Chem import Draw, Descriptors

from model import MolecularGNN
from utils import smiles_to_graph, collate_graphs, graph_batch_to_device

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
CHECKPOINT = ARTIFACTS / "gnn_model.pt"
PREDICTIONS = ARTIFACTS / "predictions.csv"
METRICS = ARTIFACTS / "metrics.json"
TARGET_COL = "measured log solubility in mols per litre"
PRED_COL = "gnn_predicted_log_solubility"
ESOL_COL = "ESOL predicted log solubility in mols per litre"
MW_COL = "Molecular Weight"
ID_COL = "Compound ID"

st.set_page_config(page_title="Molecular GNN Explorer", layout="wide")
st.title("Molecular GNN Solubility Explorer")
st.caption("Structure-based predictions of aqueous solubility (log S), model evaluation, and molecule-level exploration.")


def show_setup_help():
    st.error("Trained model artifacts are missing. Run `python train.py` first.")
    st.code("python train.py\nstreamlit run app.py", language="powershell")
    st.write("Expected files: `artifacts/gnn_model.pt`, `artifacts/predictions.csv`, and `artifacts/metrics.json`.")


@st.cache_resource
def load_model(checkpoint_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint.get("model_config", {})
    model = MolecularGNN(
        atom_feature_dim=config.get("atom_feature_dim", 27),
        bond_feature_dim=config.get("bond_feature_dim", 4),
        hidden_dim=config.get("hidden_dim", 64),
        num_layers=config.get("num_layers", 3),
        dropout=config.get("dropout", 0.15),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, device, checkpoint


def predict_smiles(smiles: str, model, device):
    graph = smiles_to_graph(smiles, target=None, compound_id="new molecule")
    if graph is None:
        return None
    batch = collate_graphs([graph])
    batch = graph_batch_to_device(batch, device)
    with torch.no_grad():
        pred = model(batch["x"], batch["edge_index"], batch["edge_attr"], batch["graph_index"], batch["num_graphs"])
    return float(pred.item())


if not (CHECKPOINT.exists() and PREDICTIONS.exists() and METRICS.exists()):
    show_setup_help()
    st.stop()

model, device, checkpoint = load_model(str(CHECKPOINT))
pred_df = pd.read_csv(PREDICTIONS)
with METRICS.open("r", encoding="utf-8") as f:
    metrics = json.load(f)

# Clean up and ensure numeric columns are numeric.
for col in [TARGET_COL, PRED_COL, ESOL_COL, MW_COL, "prediction_error", "absolute_error"]:
    if col in pred_df.columns:
        pred_df[col] = pd.to_numeric(pred_df[col], errors="coerce")

# Sidebar controls
st.sidebar.header("Dashboard filters")
splits = [s for s in ["test", "validation", "train", "all"] if "split" in pred_df.columns]
selected_split = st.sidebar.selectbox("Dataset split", splits, index=0 if "test" in splits else splits.index("all"))
if selected_split == "all" or "split" not in pred_df.columns:
    filtered = pred_df.copy()
else:
    filtered = pred_df[pred_df["split"] == selected_split].copy()

if filtered.empty:
    st.warning("No rows available for this selection.")
    st.stop()

# Overview metrics: prefer selected split's metrics where available.
metric_set = metrics.get(selected_split, {}) if selected_split != "all" else metrics.get("test", {})
if not metric_set:
    metric_set = metrics.get("test", {})

col1, col2, col3, col4 = st.columns(4)
col1.metric("RMSE (log S)", f"{metric_set.get('rmse', float('nan')):.3f}")
col2.metric("MAE (log S)", f"{metric_set.get('mae', float('nan')):.3f}")
col3.metric("R²", f"{metric_set.get('r2', float('nan')):.3f}")
col4.metric("Molecules shown", f"{len(filtered):,}")
st.caption(f"Showing **{selected_split}** split · checkpoint selected at epoch {metrics.get('best_epoch', checkpoint.get('best_epoch', 'n/a'))} · device: {device}")

# Graph 1: predicted vs measured parity plot.
if TARGET_COL in filtered.columns and PRED_COL in filtered.columns:
    parity = px.scatter(
        filtered, x=TARGET_COL, y=PRED_COL, color="split" if "split" in filtered.columns else None,
        hover_name=ID_COL if ID_COL in filtered.columns else None,
        hover_data=[c for c in [MW_COL, "prediction_error", "absolute_error", "smiles"] if c in filtered.columns],
        title="GNN Predicted vs Measured Solubility",
        labels={TARGET_COL: "Measured log S (mol/L)", PRED_COL: "GNN predicted log S (mol/L)"}
    )
    bounds = [filtered[TARGET_COL].min(), filtered[TARGET_COL].max(), filtered[PRED_COL].min(), filtered[PRED_COL].max()]
    low, high = min(bounds), max(bounds)
    parity.add_shape(type="line", x0=low, y0=low, x1=high, y1=high, line=dict(color="gray", dash="dash"))
    parity.update_layout(height=430)
    st.plotly_chart(parity, use_container_width=True)
else:
    st.info("Prediction or target columns are missing from predictions.csv.")

# Graph 2: residuals against measured values.
if TARGET_COL in filtered.columns and "prediction_error" in filtered.columns:
    residual = px.scatter(
        filtered, x=TARGET_COL, y="prediction_error", color="split" if "split" in filtered.columns else None,
        hover_name=ID_COL if ID_COL in filtered.columns else None,
        hover_data=[c for c in [MW_COL, PRED_COL, "absolute_error", "smiles"] if c in filtered.columns],
        title="Prediction Residuals",
        labels={TARGET_COL: "Measured log S (mol/L)", "prediction_error": "Prediction error (predicted − measured)"}
    )
    residual.add_hline(y=0, line_dash="dash", line_color="gray")
    residual.update_layout(height=430)
    st.plotly_chart(residual, use_container_width=True)

# Graph 3: errors against molecular weight, colored by error.
if MW_COL in filtered.columns and "absolute_error" in filtered.columns:
    error_prop = px.scatter(
        filtered, x=MW_COL, y="absolute_error", color="absolute_error",
        hover_name=ID_COL if ID_COL in filtered.columns else None,
        hover_data=[c for c in [TARGET_COL, PRED_COL, "smiles"] if c in filtered.columns],
        title="Prediction Error vs Molecular Weight",
        labels={MW_COL: "Molecular weight (g/mol)", "absolute_error": "Absolute prediction error (log S)"},
        color_continuous_scale="Viridis"
    )
    error_prop.update_layout(height=430)
    st.plotly_chart(error_prop, use_container_width=True)

# Molecule-level explorer
st.header("Individual Molecule Explorer")
if ID_COL in pred_df.columns:
    options = pred_df[ID_COL].astype(str).tolist()
    chosen = st.selectbox("Choose a molecule from the dataset", options)
    row = pred_df[pred_df[ID_COL].astype(str) == chosen].iloc[0]
    left, right = st.columns([1, 2])
    with left:
        smiles = str(row.get("smiles", ""))
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        if mol is not None:
            st.image(Draw.MolToImage(mol, size=(400, 300)), caption=chosen)
        else:
            st.warning("No valid molecular structure available for this compound.")
    with right:
        st.metric("Measured log S", f"{row[TARGET_COL]:.3f}" if TARGET_COL in row and pd.notna(row[TARGET_COL]) else "N/A")
        st.metric("GNN predicted log S", f"{row[PRED_COL]:.3f}" if PRED_COL in row and pd.notna(row[PRED_COL]) else "N/A")
        if "prediction_error" in row and pd.notna(row["prediction_error"]):
            st.metric("Prediction error (predicted − measured)", f"{row['prediction_error']:+.3f}")
        if ESOL_COL in row and pd.notna(row[ESOL_COL]):
            st.metric("Original ESOL prediction", f"{row[ESOL_COL]:.3f}")
        if smiles:
            st.code(smiles, language="text")

# # Predict for a molecule not in the dataset
# st.header("Predict a New Molecule")
# new_smiles = st.text_input("Enter a SMILES string", placeholder="e.g. c1ccccc1O (phenol)")
# if st.button("Predict solubility", type="primary"):
#     if not new_smiles.strip():
#         st.warning("Enter a SMILES string first.")
#     else:
#         mol = Chem.MolFromSmiles(new_smiles.strip())
#         if mol is None:
#             st.error("This SMILES could not be parsed. Please check the input.")
#         else:
#             result = predict_smiles(new_smiles.strip(), model, device)
#             if result is not None:
#                 st.success(f"Predicted log solubility: **{result:.3f} mol/L (log S)**")
#                 st.image(Draw.MolToImage(mol, size=(450, 320)), caption="Input molecule")
#                 st.caption("This is a model prediction, not an experimentally measured value. Predictions may be less reliable for structures unlike the training molecules.")

# # Raw table
# st.header("Prediction Data")
# columns_to_show = [c for c in [ID_COL, "smiles", TARGET_COL, PRED_COL, "prediction_error", "absolute_error", "split", MW_COL, ESOL_COL] if c in filtered.columns]
# st.dataframe(filtered[columns_to_show], use_container_width=True, hide_index=True)

# with st.expander("Training history"):
#     history = metrics.get("training_history", [])
#     if history:
#         history_df = pd.DataFrame(history)
#         hist_fig = px.line(history_df, x="epoch", y=["train_loss", "validation_loss"], title="Training and validation MSE")
#         st.plotly_chart(hist_fig, use_container_width=True)
#     else:
#         st.write("Training history was not saved in metrics.json.")
