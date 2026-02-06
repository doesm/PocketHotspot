"""
Utilities for preparing and processing protein pockets from PDB files.
"""

import numpy as np
from Bio.PDB import PDBParser


def get_full_receptor(pdb_path):
    """
    Extract the complete receptor structure from a PDB file.

    Parses a PDB file and extracts all non-hydrogen atoms with their coordinates,
    element types, and residue names.

    Args:
        pdb_path: Path to the PDB file

    Returns:
        Dictionary containing:
        - 'full_coord': List of atom coordinates (list of [x, y, z] lists)
        - 'full_types': List of atom element types (strings)
        - 'full_resnames': List of residue names (strings)
    """
    struct = PDBParser(QUIET=True).get_structure('', pdb_path)

    receptor_coords_full = []
    receptor_types_full = []
    receptor_resnames_full = []

    for residue in struct.get_residues():
        try:
            resname = residue.get_resname()
        except Exception:
            resname = 'UNK'

        for atom in residue.get_atoms():
            atom_type = atom.element.upper()
            if atom_type == 'H':
                continue  # Skip hydrogens
            atom_coord = atom.get_coord()

            receptor_coords_full.append(atom_coord.tolist())
            receptor_types_full.append(atom_type)
            receptor_resnames_full.append(resname)

    return {
        'full_coord': receptor_coords_full,
        'full_types': receptor_types_full,
        'full_resnames': receptor_resnames_full,
    }


def get_pocket(mol, pdb_path, receptor_info=None):
    """
    Extract pocket atoms within 6 Å of a reference molecule.

    This function identifies receptor atoms that are in close proximity to a
    reference molecule (typically a ligand or cavity points). The pocket is
    defined as all receptor atoms within 6 Å of any atom in the reference molecule.

    Args:
        mol: RDKit molecule object (reference molecule for pocket definition)
        pdb_path: Path to receptor PDB file
        receptor_info: Optional dict with 'full_coord', 'full_types', 'full_resnames'
                      from get_full_receptor(). If provided, avoids re-parsing the PDB.

    Returns:
        Dictionary containing:
        - 'full_coord': List of pocket atom coordinates
        - 'full_types': List of pocket atom element types
        - 'full_resnames': List of pocket residue names
    """
    # Use receptor_info if available, otherwise parse PDB
    if receptor_info is not None:
        receptor_coords = np.array(receptor_info['full_coord'])
        receptor_types = receptor_info['full_types']
        receptor_resnames = receptor_info['full_resnames']
    else:
        # Fallback: parse PDB if receptor_info not provided
        receptor_info = get_full_receptor(pdb_path)
        receptor_coords = np.array(receptor_info['full_coord'])
        receptor_types = receptor_info['full_types']
        receptor_resnames = receptor_info['full_resnames']

    mol_atom_coords = mol.GetConformer().GetPositions()

    # Calculate distances between receptor atoms and molecule atoms
    distances = np.linalg.norm(receptor_coords[:, None, :] - mol_atom_coords[None, :, :], axis=-1)
    # Find receptor atoms within 6 Å of the molecule
    contact_atom_indices = np.where(distances.min(1) <= 6)[0]

    # Filter pocket data using contact atom indices
    pocket_coords_full = [receptor_coords[i].tolist() for i in contact_atom_indices]
    pocket_types_full = [receptor_types[i] for i in contact_atom_indices]
    pocket_resnames_full = [receptor_resnames[i] for i in contact_atom_indices]

    return {
        'full_coord': pocket_coords_full,
        'full_types': pocket_types_full,
        'full_resnames': pocket_resnames_full,
    }
