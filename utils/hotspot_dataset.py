"""
Dataset utilities for hotspot module.

Contains dataset loading functions specific to hotspot functionality for
processing CrossDocked and other protein-ligand datasets.
"""

import json
import os
import pickle
from typing import Optional

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

ATOM2IDX = {
    'C': 0, 'O': 1, 'N': 2, 'F': 3, 'S': 4, 'Cl': 5, 'Br': 6, 'I': 7, 'P': 8
}
DATA_ATTRS_TO_PAD = ['pocket_x', 'pocket_mask', 'lig_mask']


def read_sdf(sdf_path):
    """Read SDF file and yield molecules."""
    with Chem.SDMolSupplier(sdf_path, sanitize=True) as supplier:
        for molecule in supplier:
            yield molecule


def get_one_hot(atom, atoms_dict):
    """Convert atom symbol to one-hot encoding."""
    one_hot = np.zeros(len(atoms_dict))
    # Handle unknown atoms by defaulting to first element (or skip if not found)
    if atom in atoms_dict:
        one_hot[atoms_dict[atom]] = 1
    else:
        # Unknown atom: default to carbon (index 1) if available, otherwise index 0
        default_idx = atoms_dict.get('C', 0) if 'C' in atoms_dict else 0
        one_hot[default_idx] = 1
    return one_hot


def parse_molecule(mol):
    """Parse RDKit molecule to positions and one-hot encodings."""
    one_hot = []
    for atom in mol.GetAtoms():
        one_hot.append(get_one_hot(atom.GetSymbol(), ATOM2IDX))

    positions = mol.GetConformer().GetPositions()
    return positions, np.array(one_hot)


class HotspotDataset(Dataset):
    """Dataset class for hotspot module with support for pocket types and residue names."""
    
    def __init__(self, data_path, device=None):
        dataset_path = os.path.join(data_path, 'test_full.pt')
        self.data = HotspotDataset.preprocess(data_path, device)
        torch.save(self.data, dataset_path)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        return self.data[item]

    @staticmethod
    def preprocess(data_path, device):
        """Preprocess test dataset."""
        prefix = 'test'
        pocket_mode = 'full'
        
        data = []
        table_path = os.path.join(data_path, f'{prefix}_table.csv')
        ligands_path = os.path.join(data_path, f'{prefix}_mol.sdf')
        pockets_path = os.path.join(data_path, f'{prefix}_pockets.pkl')

        with open(pockets_path, 'rb') as f:
            pockets = pickle.load(f)

        table = pd.read_csv(table_path)
        generator = tqdm(
            zip(table.iterrows(), read_sdf(ligands_path), pockets),
            total=len(table)
        )
        for (_, row), ligands, pocket_data in generator:
            uuid = row['uuid']

            ligands_pos, _ = parse_molecule(ligands)

            # Parsing pocket data
            pocket_pos = pocket_data[f'{pocket_mode}_coord']
            pocket_pos = np.array(pocket_pos)
            pocket_types = pocket_data[f'{pocket_mode}_types']

            # Try to read residue names
            resnames_key = f'{pocket_mode}_resnames'
            if resnames_key in pocket_data:
                pocket_resnames = pocket_data[resnames_key]
            else:
                # Fallback to full_resnames if present
                pocket_resnames = pocket_data.get('full_resnames', None)

            mask = np.concatenate([
                np.zeros_like(pocket_pos[:, 0]),
                np.ones_like(ligands_pos[:, 0])
            ])

            pocket_mask = np.concatenate([
                np.ones_like(pocket_pos[:, 0]),
                np.zeros_like(ligands_pos[:, 0])
            ])

            item_dict = {
                'uuid': uuid,
                'pocket_mask': torch.tensor(pocket_mask, dtype=torch.float32, device=device),
                'lig_mask': torch.tensor(mask, dtype=torch.float32, device=device),
                'pocket_x': torch.tensor(pocket_pos, dtype=torch.float32, device=device),
                'pocket_types': pocket_types,
                'num_atoms': len(ligands_pos),
                'ligand_mol': ligands  # Store RDKit molecule to avoid re-reading
            }
            if pocket_resnames is not None and len(pocket_resnames) == len(pocket_pos):
                item_dict['pocket_resnames'] = pocket_resnames

            data.append(item_dict)

        return data

def collate(batch):
    """Collate function for batching dataset items."""
    out = {}

    for i, data in enumerate(batch):
        for key, value in data.items():
            out.setdefault(key, []).append(value)

    for key, value in out.items():
        if key in DATA_ATTRS_TO_PAD:
            out[key] = torch.nn.utils.rnn.pad_sequence(value, batch_first=True, padding_value=0)

    # Create atom mask (which is padding)
    atom_mask = (out['pocket_mask'].bool() | out['lig_mask'].bool()).to(torch.int8)
    out['atom_mask'] = atom_mask[:, :, None]

    batch_size, n_nodes = atom_mask.size()

    # edge_mask is batch_idx
    batch_mask = torch.cat([
        torch.ones(n_nodes, dtype=torch.int8) * i
        for i in range(batch_size)
    ]).to(atom_mask.device)
    out['edge_mask'] = batch_mask

    for key, value in out.items():
        if key in {'lig_mask', 'pocket_mask', 'fixed_atom_mask'}:
            out[key] = out[key][:, :, None]

    return out


def get_test_dataloader(pocket_dir, device, collate_fn=collate):
    """Get test dataloader for hotspot dataset.
    
    Uses fixed prefix 'test.full' for test dataset (default in HotspotDataset).
    """
    dataset = HotspotDataset(pocket_dir, device=device)
    return DataLoader(dataset, 1, collate_fn=collate_fn, shuffle=False, pin_memory=True)

