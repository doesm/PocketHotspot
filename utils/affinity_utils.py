"""
Module for affinity utilities and SMINA execution.

Contains functions to run SMINA docking, parse atom-level affinity scores,
and select optimal atom positions based on binding energy contributions.
"""

import logging
import os
import shutil
import subprocess

import numpy as np
import pandas as pd
from rdkit import Chem

logger = logging.getLogger('sample')


def find_smina_executable():
    """
    Finds the smina executable in the following order:
    1. bin/smina in the project root directory
    2. ./smina in the current directory
    3. smina in PATH
    
    Returns:
        Path to smina executable or None if not found
    """
    # Get project root directory (assuming this file is in utils/)
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # Check locations in order of preference
    search_paths = [
        os.path.join(project_root, 'bin', 'smina'),  # bin/smina in project root
        './smina',  # Current directory (backward compatibility)
        'smina',  # In PATH
    ]
    
    for smina_path in search_paths:
        # For relative paths, check if file exists and is executable
        if smina_path.startswith('./') or not os.path.isabs(smina_path):
            if os.path.exists(smina_path) and os.access(smina_path, os.X_OK):
                return os.path.abspath(smina_path) if not os.path.isabs(smina_path) else smina_path
        else:
            if os.path.exists(smina_path) and os.access(smina_path, os.X_OK):
                return smina_path
    
    # Try finding in PATH using shutil.which
    smina_in_path = shutil.which('smina')
    if smina_in_path:
        return smina_in_path
    
    return None


def run_smina(receptor, ligand, out_prefix="dock", local_only=False, output_dir=None, generation_number=None):
    """
    Runs SMINA with --score_only or --local_only and --atom_terms.
    Generates two files: score.txt and atom_terms.txt
    
    Args:
        receptor: Receptor file path
        ligand: Ligand file path
        out_prefix: Prefix for output files
        local_only: Whether to use --local_only instead of --score_only
        output_dir: Directory where to save files (optional)
        generation_number: Generation number to organize files (optional)
        
    Returns:
        Tuple of (score_file, atom_terms_file) paths
        
    Raises:
        FileNotFoundError: If smina executable is not found
    """
    # Find smina executable
    smina_exec = find_smina_executable()
    if smina_exec is None:
        raise FileNotFoundError(
            "smina executable not found. Please:\n"
            "  1. Place smina in bin/smina (recommended)\n"
            "  2. Place smina in the current directory (./smina)\n"
            "  3. Install smina and ensure it's in your PATH\n"
            "See README.md for installation instructions."
        )
    
    if output_dir:
        # If generation number is provided, create subdirectory
        if generation_number is not None:
            gen_dir = os.path.join(output_dir, f"generation_{generation_number}")
            os.makedirs(gen_dir, exist_ok=True)
            score_file = os.path.join(gen_dir, f"{out_prefix}_score.txt")
            atom_terms_file = os.path.join(gen_dir, f"{out_prefix}_atom_terms.txt")
        else:
            os.makedirs(output_dir, exist_ok=True)
            score_file = os.path.join(output_dir, f"{out_prefix}_score.txt")
            atom_terms_file = os.path.join(output_dir, f"{out_prefix}_atom_terms.txt")
    else:
        score_file = f"{out_prefix}_score.txt"
        atom_terms_file = f"{out_prefix}_atom_terms.txt"

    cmd = [
        smina_exec,
        "--receptor", receptor,
        "--ligand", ligand,
        "--atom_terms", atom_terms_file,  # --atom_terms file or --atom_term_data
        "--log", score_file
    ]
    
    if local_only:
        cmd.append("--local_only")
    else:
        cmd.append("--score_only")

    logger.info(f"Executing: {' '.join(cmd)}")
    with open(score_file, "w") as fout:
        subprocess.run(cmd, stdout=fout, stderr=subprocess.STDOUT, check=True)

    return score_file, atom_terms_file



def parse_atom_terms(atom_terms_file):
    """
    Reads atom_terms and returns DataFrame with coords and score (sum of columns).
    """
    coords, scores = [], []

    with open(atom_terms_file) as f:
        for line in f:
            line = line.strip()
            if not line or not line.startswith("<"):
                continue

            # example: <16.813,-12.965,20.43> -0.0823812 -0.281249 0 -0 -0
            parts = line.split(">")
            xyz = parts[0].replace("<", "").split(",")
            x, y, z = map(float, xyz)

            values = list(map(float, parts[1].split()))
            score = sum(values)  # sum of the 5 terms

            coords.append([x, y, z])
            scores.append(score)

    df = pd.DataFrame(coords, columns=["x", "y", "z"])
    df["score"] = scores
    return df


def select_best_atoms(df, fraction=0.2):
    """
    Selects the top fraction of atoms with lowest score.
    """
    df_sorted = df.sort_values("score")  # more negative = better
    n = max(1, int(len(df) * fraction))
    return df_sorted.head(n)



def find_atoms_in_ligand(ligand_file, selected_df, tol=0.5):
    """
    Searches in the ligand (mol) for atoms that match the coordinates.
    tol = tolerance in Å.
    """
    mol = Chem.MolFromMolFile(ligand_file, removeHs=False)
    if mol is None:
        mol = Chem.MolFromPDBFile(ligand_file, removeHs=False)
    if mol is None:
        raise ValueError("Could not read ligand with RDKit")

    conf = mol.GetConformer()
    selected_atoms = []

    for i, row in selected_df.iterrows():
        target = np.array([row.x, row.y, row.z])
        for idx in range(mol.GetNumAtoms()):
            pos = np.array(conf.GetAtomPosition(idx))
            if np.linalg.norm(pos - target) < tol:
                selected_atoms.append(idx)
                break

    return mol, list(set(selected_atoms))
