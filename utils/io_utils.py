"""
I/O utilities for saving molecular structures and data files.

Provides functions to save pocket structures, cavity points, and reference atoms
in various formats (PDB, SDF) for visualization and analysis.
"""

import logging
import os

from rdkit import Chem

logger = logging.getLogger('sample')


def save_cavity_points_pdb(cavity_coords, output_path):
    """
    Saves cavity points to a PDB file.
    
    Args:
        cavity_coords: List of cavity point coordinates
        output_path: Output PDB file path
    """
    try:
        with open(output_path, 'w') as f:
            f.write("HEADER    CAVITY POINTS\n")
            f.write("REMARK    Each point represents a cavity surface point\n")
            
            for i, coord in enumerate(cavity_coords):
                x, y, z = coord
                # PDB format: ATOM/HETATM with coordinates
                f.write(f"HETATM{i+1:5d}  C   CAV A{i+1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C\n")
            
            f.write("END\n")
        
        logger.info(f"Cavity points saved successfully to {output_path}")
        
    except Exception as e:
        logger.error(f"Error saving cavity points: {e}")


def save_pocket_pdb(pocket_coords, pocket_types, output_path, pocket_resnames=None):
    """
    Saves the pocket (receptor atoms) to a PDB file.
    
    Args:
        pocket_coords: List of pocket atom coordinates
        pocket_types: List of pocket atom types (can be strings or integers)
        output_path: Output PDB file path
        pocket_resnames: List of residue names (optional)
    """
    try:
        # Standard amino acid residues (write as ATOM)
        STANDARD_AMINO_ACIDS = {
            'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 
            'HIS', 'ILE', 'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 
            'THR', 'TRP', 'TYR', 'VAL'
        }
        
        # Common metal/ion elements (write as HETATM)
        # Note: these are element symbols (e.g., 'ZN', 'FE'), not resnames
        METAL_ELEMENTS = {'ZN', 'FE', 'MG', 'MN', 'CU', 'CO', 'NI', 'NA', 'K', 'CD', 'HG'}
        
        # Common amino acid elements (for heuristic when resname is 'POC')
        ORGANIC_ELEMENTS = {'H', 'C', 'N', 'O', 'S', 'P', 'F', 'CL', 'BR', 'I'}
        
        # Mapping of atom types to elements (for integers)
        atom_type_to_element_int = {
            0: 'H', 1: 'C', 2: 'N', 3: 'O', 4: 'F', 
            5: 'P', 6: 'S', 7: 'Cl', 8: 'Br', 9: 'I'
        }
        
        # Mapping of atom types to elements (for strings)
        atom_type_to_element_str = {
            'H': 'H', 'C': 'C', 'N': 'N', 'O': 'O', 'F': 'F',
            'P': 'P', 'S': 'S', 'Cl': 'Cl', 'Br': 'Br', 'I': 'I'
        }
        
        with open(output_path, 'w') as f:
            f.write("HEADER    POCKET ATOMS\n")
            f.write("REMARK    Generated from receptor pocket detection\n")
            f.write("REMARK    Atoms forming the binding pocket\n")
            
            n = len(pocket_coords)
            # Generate default resids and chains
            pocket_resids = list(range(1, n + 1))
            pocket_chains = ['A'] * n
            if pocket_resnames is None:
                pocket_resnames = ['POC'] * n

            # Write resname if available; otherwise use 'POC'
            for i, (coord, atom_type, resid, chain) in enumerate(zip(pocket_coords, pocket_types, pocket_resids, pocket_chains)):
                x, y, z = coord
                
                # Determine element based on atom type
                if isinstance(atom_type, str):
                    element = atom_type_to_element_str.get(atom_type, atom_type)
                elif isinstance(atom_type, int):
                    element = atom_type_to_element_int.get(atom_type, 'C')
                else:
                    element = 'C'  # Fallback

                # Convert element to uppercase for atom names (especially metals like Zn, Fe, etc.)
                element = element.upper()

                # Resname from pocket_resnames if available
                if pocket_resnames is not None and i < len(pocket_resnames) and pocket_resnames[i]:
                    resname = str(pocket_resnames[i])[:3].upper()
                else:
                    resname = 'POC'
                resseq = int(resid)
                # Atom name in 4 char field: element right-justified to 2 + two trailing spaces -> ' N  '
                atom_name = f"{element:>2s}  "
                
                # Determine if it's a standard residue (ATOM) or hetero (HETATM)
                is_standard_residue = False
                if resname in STANDARD_AMINO_ACIDS:
                    is_standard_residue = True
                elif resname == 'POC':
                    # Heuristic when resname is POC (placeholder):
                    # If element is a metal, it's HETATM. If organic, assume ATOM.
                    element_upper = element.upper()
                    if element_upper in METAL_ELEMENTS:
                        is_standard_residue = False  # HETATM for metals
                    elif element_upper in ORGANIC_ELEMENTS:
                        is_standard_residue = True   # ATOM for organic elements
                    else:
                        is_standard_residue = True   # By default, ATOM if unknown
                else:
                    is_standard_residue = False
                
                record_type = "ATOM  " if is_standard_residue else "HETATM"
                
                # PDB format: ATOM or HETATM with coordinates
                # Note: no space between serial number and atom name (column 12 must be empty)
                f.write(
                    f"{record_type}{i+1:5d}{atom_name:4s} {resname:3s} {str(chain)[:1]}{resseq:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           {element:2s}\n"
                )
            
            f.write("END\n")
        
        logger.info(f"Pocket atoms saved successfully to {output_path}")
        
    except Exception as e:
        logger.error(f"Error saving pocket atoms: {e}")


def save_reference_atoms_from_coords(coords, atom_types, atomic_numbers, out_file="mol_snapper_refs.sdf", generation_info=None):
    """
    Saves reference atoms in SDF format from coordinates and atomic types.
    
    Args:
        coords: List of 3D coordinates
        atom_types: List of atomic types
        atomic_numbers: List of supported atomic numbers
        out_file: Output SDF file
        generation_info: Information about generation (optional)
        
    Returns:
        Path of saved file
    """
    try:
        if not coords or not atom_types:
            logger.warning("No coordinates or atomic types to save")
            return None
        
        # Create mapping from atomic types to atomic numbers
        nodetype_to_ele = {i: ele for i, ele in enumerate(atomic_numbers)}
        
        # Create empty molecule
        mol = Chem.RWMol()
        
        # Add atoms
        for atom_type in atom_types:
            if atom_type < len(nodetype_to_ele):
                atomic_num = nodetype_to_ele[atom_type]
                mol.AddAtom(Chem.Atom(atomic_num))
            else:
                logger.warning(f"Atomic type {atom_type} not valid, using carbon")
                mol.AddAtom(Chem.Atom(6))  # Carbon by default
        
        # Convert to normal molecule
        mol = mol.GetMol()
        
        # Add conformer with coordinates
        conf = Chem.Conformer(len(atom_types))
        for i, coord in enumerate(coords):
            conf.SetAtomPosition(i, coord)
        mol.AddConformer(conf, assignId=True)
        
        # Add generation information as property
        if generation_info:
            mol.SetProp("generation_info", generation_info)
        
        # Save to SDF file
        writer = Chem.SDWriter(out_file)
        writer.write(mol)
        writer.close()
        
        logger.info(f"Reference atoms saved to: {out_file}")
        
        return out_file
        
    except Exception as e:
        logger.error(f"Error saving reference atoms: {e}")
        return None
