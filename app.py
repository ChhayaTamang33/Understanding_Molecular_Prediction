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
st.header("Individual Molecule Investigation")

# Use test molecules for scientific evaluation by default.
analysis_df = pred_df.copy()
if "split" in analysis_df.columns:
    analysis_df = analysis_df[analysis_df["split"] == "test"].copy()

# Ensure errors are available.
if "prediction_error" not in analysis_df.columns:
    if TARGET_COL in analysis_df.columns and PRED_COL in analysis_df.columns:
        analysis_df["prediction_error"] = (
            analysis_df[PRED_COL] - analysis_df[TARGET_COL]
        )

if "absolute_error" not in analysis_df.columns:
    if "prediction_error" in analysis_df.columns:
        analysis_df["absolute_error"] = analysis_df["prediction_error"].abs()

analysis_df = analysis_df.dropna(subset=["absolute_error"]).copy()

if not analysis_df.empty:

    # ---------------------------------------------------------
    # Best and worst predictions
    # ---------------------------------------------------------
    st.subheader("Where does the model perform well and poorly?")

    best_molecules = analysis_df.nsmallest(5, "absolute_error")
    worst_molecules = analysis_df.nlargest(5, "absolute_error")

    best_col, worst_col = st.columns(2)

    display_columns = [
        ID_COL,
        TARGET_COL,
        PRED_COL,
        "prediction_error",
        "absolute_error"
    ]
    display_columns = [
        c for c in display_columns if c in analysis_df.columns
    ]

    with best_col:
        st.markdown("#### Most accurate predictions")
        st.dataframe(
            best_molecules[display_columns],
            hide_index=True,
            use_container_width=True
        )

    with worst_col:
        st.markdown("#### Least accurate predictions")
        st.dataframe(
            worst_molecules[display_columns],
            hide_index=True,
            use_container_width=True
        )

    # ---------------------------------------------------------
    # Molecule selector
    # ---------------------------------------------------------
    st.subheader("Investigate an individual molecule")

    sorted_molecules = analysis_df.sort_values(
        "absolute_error", ascending=False
    )

    molecule_options = sorted_molecules[ID_COL].astype(str).tolist()

    selected_molecule = st.selectbox(
        "Select a molecule (ordered from largest to smallest prediction error)",
        molecule_options,
        key="single_molecule_selector"
    )

    selected_row = analysis_df[
        analysis_df[ID_COL].astype(str) == selected_molecule
    ].iloc[0]

    mol_col, metrics_col = st.columns([1, 2])

    with mol_col:
        selected_smiles = str(selected_row.get("smiles", ""))
        selected_mol = Chem.MolFromSmiles(selected_smiles)

        if selected_mol is not None:
            st.image(
                Draw.MolToImage(selected_mol, size=(500, 400)),
                caption=selected_molecule
            )
        else:
            st.warning("Molecular structure could not be generated.")

    with metrics_col:
        metric_a, metric_b, metric_c = st.columns(3)

        measured = selected_row.get(TARGET_COL, np.nan)
        predicted = selected_row.get(PRED_COL, np.nan)
        error = selected_row.get("prediction_error", np.nan)
        abs_error = selected_row.get("absolute_error", np.nan)

        metric_a.metric(
            "Measured log S",
            f"{measured:.3f}" if pd.notna(measured) else "N/A"
        )

        metric_b.metric(
            "GNN predicted log S",
            f"{predicted:.3f}" if pd.notna(predicted) else "N/A"
        )

        metric_c.metric(
            "Absolute error",
            f"{abs_error:.3f}" if pd.notna(abs_error) else "N/A"
        )

        st.markdown("#### Prediction comparison")

        if pd.notna(measured) and pd.notna(predicted):
            comparison_df = pd.DataFrame({
                "Prediction source": ["Measured", "GNN", "ESOL"],
                "Log solubility": [
                    measured,
                    predicted,
                    selected_row.get(ESOL_COL, np.nan)
                ]
            })

            comparison_df = comparison_df.dropna()

            comparison_fig = px.bar(
                comparison_df,
                x="Prediction source",
                y="Log solubility",
                title="Measured and predicted solubility"
            )

            comparison_fig.update_layout(height=350)
            st.plotly_chart(comparison_fig, use_container_width=True)

        st.markdown("#### Molecular properties")

        property_cols = [
            "Molecular Weight",
            "Number of H-Bond Donors",
            "Number of Rings",
            "Number of Rotatable Bonds",
            "Polar Surface Area",
            "Minimum Degree"
        ]

        available_properties = [
            c for c in property_cols if c in analysis_df.columns
        ]

        properties = {
            c: selected_row[c]
            for c in available_properties
        }

        st.dataframe(
            pd.DataFrame([properties]),
            hide_index=True,
            use_container_width=True
        )

        if selected_smiles:
            st.markdown("**SMILES representation**")
            st.code(selected_smiles, language="text")

        st.caption(
            f"Signed error (GNN − measured): "
            f"{error:+.3f}" if pd.notna(error) else "Error unavailable"
        )

    # ---------------------------------------------------------
    # Compare two molecules
    # ---------------------------------------------------------
    st.divider()
    st.subheader("Compare two molecules")

    compare_col1, compare_col2 = st.columns(2)

    with compare_col1:
        molecule_a = st.selectbox(
            "Molecule A",
            analysis_df[ID_COL].astype(str).tolist(),
            index=0,
            key="compare_molecule_a"
        )

    with compare_col2:
        molecule_b = st.selectbox(
            "Molecule B",
            analysis_df[ID_COL].astype(str).tolist(),
            index=min(1, len(analysis_df)-1),
            key="compare_molecule_b"
        )

    row_a = analysis_df[
        analysis_df[ID_COL].astype(str) == molecule_a
    ].iloc[0]

    row_b = analysis_df[
        analysis_df[ID_COL].astype(str) == molecule_b
    ].iloc[0]

    col_a, col_b = st.columns(2)

    def display_molecule_comparison(row, label):
        st.markdown(f"### {label}: {row[ID_COL]}")

        smiles = str(row.get("smiles", ""))
        mol = Chem.MolFromSmiles(smiles)

        if mol is not None:
            st.image(
                Draw.MolToImage(mol, size=(400, 300)),
                caption=str(row[ID_COL])
            )

        st.metric(
            "Measured log S",
            f"{row[TARGET_COL]:.3f}"
        )

        st.metric(
            "GNN predicted log S",
            f"{row[PRED_COL]:.3f}"
        )

        st.metric(
            "Absolute prediction error",
            f"{row['absolute_error']:.3f}"
        )

        if ESOL_COL in row.index and pd.notna(row[ESOL_COL]):
            st.metric(
                "ESOL predicted log S",
                f"{row[ESOL_COL]:.3f}"
            )

        comparison_properties = [
            "Molecular Weight",
            "Number of H-Bond Donors",
            "Number of Rings",
            "Number of Rotatable Bonds",
            "Polar Surface Area"
        ]

        available = [
            c for c in comparison_properties if c in row.index
        ]

        st.dataframe(
            pd.DataFrame({
                "Property": available,
                "Value": [row[c] for c in available]
            }),
            hide_index=True,
            use_container_width=True
        )

    with col_a:
        display_molecule_comparison(row_a, "Molecule A")

    with col_b:
        display_molecule_comparison(row_b, "Molecule B")

    # ---------------------------------------------------------
    # Error-ranked test data
    # ---------------------------------------------------------
    st.divider()
    st.subheader("Test molecules ranked by prediction error")

    ranking_columns = [
        ID_COL,
        TARGET_COL,
        PRED_COL,
        "prediction_error",
        "absolute_error",
        MW_COL,
        "Number of Rings",
        "Number of H-Bond Donors",
        "Polar Surface Area",
        "smiles"
    ]

    ranking_columns = [
        c for c in ranking_columns if c in analysis_df.columns
    ]

    ranked_df = analysis_df.sort_values(
        "absolute_error", ascending=False
    )

    st.dataframe(
        ranked_df[ranking_columns],
        use_container_width=True,
        hide_index=True
    )

else:
    st.warning("No test molecules with valid prediction errors were found.")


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
