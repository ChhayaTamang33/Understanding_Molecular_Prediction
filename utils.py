"""Utilities for converting SMILES strings into molecular graph tensors."""
from __future__ import annotations

from typing import Dict, Optional
import numpy as np
import torch

try:
    from rdkit import Chem
except ImportError as exc:  # pragma: no cover
    raise ImportError("RDKit is required. Install it with: pip install rdkit") from exc


ATOM_FEATURE_DIM = 27
BOND_FEATURE_DIM = 4



def _one_hot_index(index: int, size: int) -> list[float]:
    values = [0.0] * size
    values[max(0, min(index, size - 1))] = 1.0
    return values



def atom_features(atom) -> list[float]:
    """Simple, fixed-length atom feature vector (27 features)."""
    atomic_num = atom.GetAtomicNum()
    # Common elements: C, N, O, F, P, S, Cl. Other elements use the final bucket.
    atomic_map = {1: 0, 6: 1, 7: 2, 8: 3, 9: 4, 15: 5, 16: 6, 17: 7}
    element = _one_hot_index(atomic_map.get(atomic_num, 8), 9)

    degree = _one_hot_index(atom.GetDegree(), 7)  # 0-5, 6 means 6+.
    charge = _one_hot_index(atom.GetFormalCharge() + 2, 5)  # -2 to +2; clipped

    hybrid_map = {
        Chem.rdchem.HybridizationType.SP: 0,
        Chem.rdchem.HybridizationType.SP2: 1,
        Chem.rdchem.HybridizationType.SP3: 2,
        Chem.rdchem.HybridizationType.SP3D: 3,
    }
    hybrid = _one_hot_index(hybrid_map.get(atom.GetHybridization(), 4), 5)
    aromatic = [float(atom.GetIsAromatic())]
    return element + degree + charge + hybrid + aromatic



def bond_features(bond) -> list[float]:
    """Four bond types: single, double, triple, aromatic."""
    bond_type = bond.GetBondType()
    if bond_type == Chem.rdchem.BondType.SINGLE:
        index = 0
    elif bond_type == Chem.rdchem.BondType.DOUBLE:
        index = 1
    elif bond_type == Chem.rdchem.BondType.TRIPLE:
        index = 2
    else:
        index = 3
    return _one_hot_index(index, BOND_FEATURE_DIM)



def smiles_to_graph(smiles: str, target: Optional[float] = None, compound_id: Optional[str] = None) -> Optional[Dict]:
    """Convert a SMILES into graph tensors. Returns None for invalid SMILES."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    molecule = Chem.MolFromSmiles(smiles.strip())
    if molecule is None or molecule.GetNumAtoms() == 0:
        return None


    x = torch.tensor([atom_features(atom) for atom in molecule.GetAtoms()], dtype=torch.float32)
    edges = []
    edge_attrs = []
    for bond in molecule.GetBonds():
        start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        features = bond_features(bond)
        # Add both directions so messages flow between both bonded atoms.
        edges.extend([[start, end], [end, start]])
        edge_attrs.extend([features, features])

    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float32)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, BOND_FEATURE_DIM), dtype=torch.float32)

    graph = {
        "x": x,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "compound_id": str(compound_id) if compound_id is not None else "",
        "smiles": smiles.strip(),
    }
    if target is not None:
        graph["y"] = torch.tensor([float(target)], dtype=torch.float32)
    return graph



def collate_graphs(graphs: list[Dict]) -> Dict[str, torch.Tensor]:
    """Combine variable-size graphs into one batch using a graph-index vector."""
    xs, edge_indices, edge_attrs, graph_indices, ys = [], [], [], [], []
    offset = 0
    for graph_idx, graph in enumerate(graphs):
        xs.append(graph["x"])
        graph_indices.append(torch.full((graph["x"].shape[0],), graph_idx, dtype=torch.long))
        if graph["edge_index"].numel():
            edge_indices.append(graph["edge_index"] + offset)
            edge_attrs.append(graph["edge_attr"])
        if "y" in graph:
            ys.append(graph["y"])
        offset += graph["x"].shape[0]

    return {
        "x": torch.cat(xs, dim=0),
        "edge_index": torch.cat(edge_indices, dim=1) if edge_indices else torch.empty((2, 0), dtype=torch.long),
        "edge_attr": torch.cat(edge_attrs, dim=0) if edge_attrs else torch.empty((0, BOND_FEATURE_DIM), dtype=torch.float32),
        "graph_index": torch.cat(graph_indices, dim=0),
        "y": torch.cat(ys, dim=0) if ys else torch.empty((0,), dtype=torch.float32),
        "num_graphs": len(graphs),
    }



def graph_batch_to_device(batch: Dict, device: torch.device) -> Dict:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
