"""
Module for cavity detection using pyKVFinder.

Provides multiple strategies for detecting protein binding pockets:
- pyKVFinder-based detection (with or without ligand guidance)
- Ligand coordinate-based detection
- Ligand proximity-based grid generation

This module handles the complexity of different detection modes and provides
a unified interface for cavity detection across the codebase.
"""

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem

# Try to import pyKVFinder
try:
    import pyKVFinder as kv
    KVFINDER_AVAILABLE = True
except ImportError:
    KVFINDER_AVAILABLE = False
    print("Warning: pyKVFinder is not available. Cavity detection functions will not work.")

logger = logging.getLogger('sample')


def cavity_label_to_id(label: str) -> int:
    """
    Converts cavity label (KAA, KAB, ...) to integer ID in pyKVFinder grid.
    
    Args:
        label: Cavity label (e.g., "KAA", "KAB", etc.)
        
    Returns:
        Integer ID corresponding to the grid
    """
    # Extract the letter part after 'K'
    letters = label[1:]

    # Convert base-26 (A=0, B=1, ..., Z=25)
    value = 0
    for ch in letters:
        value = value * 26 + (ord(ch) - ord('A'))

    # In KVFinder, value 2 corresponds to "KAA"
    return value + 2


def guess_element(atom_name: str, resname: str) -> str:
    """
    Attempts to deduce the chemical element of an atom based on its name and residue.
    
    Args:
        atom_name: Atom name (e.g., "CA", "N", "O")
        resname: Residue name (e.g., "ALA", "GLY")
        
    Returns:
        Chemical element symbol
    """
    atom = atom_name.strip()
    res = resname.strip()
    
    # Special cases by residue
    if res in ['HIS', 'HIE', 'HID', 'HIP']:
        if atom in ['NE2', 'ND1', 'CE1', 'CD2']:
            return 'N'
        elif atom in ['CG', 'CB', 'CA']:
            return 'C'
        elif atom in ['OE1', 'OD1']:
            return 'O'
        elif atom in ['HE1', 'HD1', 'HE2', 'HD2']:
            return 'H'
    
    elif res in ['TRP']:
        if atom in ['NE1', 'ND1', 'CE2', 'CD1', 'CD2', 'CE3', 'CZ2', 'CZ3', 'CH2']:
            return 'C'
        elif atom in ['CG', 'CB', 'CA']:
            return 'C'
        elif atom in ['HE1', 'HD1', 'HZ2', 'HZ3', 'HH2']:
            return 'H'
    
    elif res in ['PHE', 'TYR']:
        if atom in ['CG', 'CD1', 'CD2', 'CE1', 'CE2', 'CZ', 'CB', 'CA']:
            return 'C'
        elif atom in ['OH'] and res == 'TYR':
            return 'O'
        elif atom in ['HD1', 'HD2', 'HE1', 'HE2', 'HH']:
            return 'H'
    
    # General cases by atom name
    if atom.startswith('C'):
        return 'C'
    elif atom.startswith('N'):
        return 'N'
    elif atom.startswith('O'):
        return 'O'
    elif atom.startswith('S'):
        return 'S'
    elif atom.startswith('H'):
        return 'H'
    elif atom.startswith('P'):
        return 'P'
    elif atom.startswith('F'):
        return 'F'
    elif atom.startswith('Cl'):
        return 'Cl'
    elif atom.startswith('Br'):
        return 'Br'
    elif atom.startswith('I'):
        return 'I'
    elif atom.startswith('Mg'):
        return 'Mg'
    elif atom.startswith('Ca'):
        return 'Ca'
    elif atom.startswith('Zn'):
        return 'Zn'
    elif atom.startswith('Fe'):
        return 'Fe'
    elif atom.startswith('Cu'):
        return 'Cu'
    elif atom.startswith('Mn'):
        return 'Mn'
    elif atom.startswith('Co'):
        return 'Co'
    elif atom.startswith('Ni'):
        return 'Ni'
    elif atom.startswith('Se'):
        return 'Se'
    elif atom.startswith('As'):
        return 'As'
    elif atom.startswith('Mo'):
        return 'Mo'
    elif atom.startswith('W'):
        return 'W'
    elif atom.startswith('V'):
        return 'V'
    elif atom.startswith('Cr'):
        return 'Cr'
    elif atom.startswith('Ti'):
        return 'Ti'
    elif atom.startswith('Al'):
        return 'Al'
    elif atom.startswith('Si'):
        return 'Si'
    elif atom.startswith('Ge'):
        return 'Ge'
    elif atom.startswith('Sn'):
        return 'Sn'
    elif atom.startswith('Pb'):
        return 'Pb'
    elif atom.startswith('Bi'):
        return 'Bi'
    elif atom.startswith('Sb'):
        return 'Sb'
    elif atom.startswith('Te'):
        return 'Te'
    elif atom.startswith('Po'):
        return 'Po'
    elif atom.startswith('At'):
        return 'At'
    elif atom.startswith('Rn'):
        return 'Rn'
    elif atom.startswith('Fr'):
        return 'Fr'
    elif atom.startswith('Ra'):
        return 'Ra'
    elif atom.startswith('Ac'):
        return 'Ac'
    elif atom.startswith('Th'):
        return 'Th'
    elif atom.startswith('Pa'):
        return 'Pa'
    elif atom.startswith('U'):
        return 'U'
    elif atom.startswith('Np'):
        return 'Np'
    elif atom.startswith('Pu'):
        return 'Pu'
    elif atom.startswith('Am'):
        return 'Am'
    elif atom.startswith('Cm'):
        return 'Cm'
    elif atom.startswith('Bk'):
        return 'Bk'
    elif atom.startswith('Cf'):
        return 'Cf'
    elif atom.startswith('Es'):
        return 'Es'
    elif atom.startswith('Fm'):
        return 'Fm'
    elif atom.startswith('Md'):
        return 'Md'
    elif atom.startswith('No'):
        return 'No'
    elif atom.startswith('Lr'):
        return 'Lr'
    elif atom.startswith('Rf'):
        return 'Rf'
    elif atom.startswith('Db'):
        return 'Db'
    elif atom.startswith('Sg'):
        return 'Sg'
    elif atom.startswith('Bh'):
        return 'Bh'
    elif atom.startswith('Hs'):
        return 'Hs'
    elif atom.startswith('Mt'):
        return 'Mt'
    elif atom.startswith('Ds'):
        return 'Ds'
    elif atom.startswith('Rg'):
        return 'Rg'
    elif atom.startswith('Cn'):
        return 'Cn'
    elif atom.startswith('Nh'):
        return 'Nh'
    elif atom.startswith('Fl'):
        return 'Fl'
    elif atom.startswith('Mc'):
        return 'Mc'
    elif atom.startswith('Lv'):
        return 'Lv'
    elif atom.startswith('Ts'):
        return 'Ts'
    elif atom.startswith('Og'):
        return 'Og'
    
    # Could not deduce
    raise ValueError(f"Could not deduce element for atom '{atom}' in residue '{res}'")


def fix_pdb_elements(input_pdb: str, output_pdb: str) -> None:
    """
    Fixes atomic elements in a PDB file for compatibility with pyKVFinder.
    
    Args:
        input_pdb: Input PDB file
        output_pdb: Output PDB file with corrected elements
    """
    with open(input_pdb, 'r') as fin, open(output_pdb, 'w') as fout:
        for line in fin:
            if line.startswith(('ATOM', 'HETATM')):
                atom_name = line[12:16]
                resname   = line[17:20]
                try:
                    elem = guess_element(atom_name, resname)
                except ValueError as e:
                    logger.warning(f"Error deducing element: {e}. Using 'C' as fallback.")
                    elem = 'C'

                # Ensure the line has at least 78 characters
                if len(line) < 78:
                    line = line.rstrip('\n').ljust(78) + '\n'

                # Replace columns 77-78 with the element
                line_fixed = line[:76] + f"{elem:>2}" + line[78:]
                # Ensure newline
                if not line_fixed.endswith('\n'):
                    line_fixed += '\n'

                fout.write(line_fixed)
            else:
                # Copy any other line as is
                if not line.endswith('\n'):
                    line += '\n'
                fout.write(line)



def detect_pocket_with_kvfinder(pdb_file: str, step: float = 0.6, probe_in: float = 1.4, probe_out: float = 4.0, removal_distance: float = 1.0, ligand_mol=None, ligand_pdb_path: Optional[str] = None, interactive: bool = False) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[Dict]]:
    """
    Automatically detects pockets with pyKVFinder and returns the atoms 
    of the selected pocket.
    
    Args:
        pdb_file: PDB or PDBQT file of the receptor
        step: Grid step (default: 0.6)
        probe_in: Internal probe radius (default: 1.4)
        probe_out: External probe radius (default: 4.0)
        removal_distance: Removal distance (default: 1.0)
        ligand_mol: Ligand molecule (optional)
        ligand_pdb_path: Path to ligand PDB file (optional)
        interactive: If True, asks user which cavity to use. If False, automatically selects the largest one (default: False)
        
    Returns:
        Array of coordinates of the selected cavity or None if it fails
    """
    if not KVFINDER_AVAILABLE:
        raise ImportError("pyKVFinder is not available")
    
    print("[+] Detecting pockets with pyKVFinder...")
 
    # Reprocess input file to ensure compatibility with pyKVFinder
    tmp_pdb = None
    fixed_pdb = None
    ligand_fixed_pdb = None

    try:
        input_for_kv = pdb_file
        if pdb_file.lower().endswith(".pdb"):
            # Fix element columns if necessary
            fixed_pdb = pdb_file[:-4] + "_fixed.pdb"
            fix_pdb_elements(pdb_file, fixed_pdb)
            input_for_kv = fixed_pdb

        # If ligand is provided as PDB, ensure it's consistent too (optional)
        ligand_input = ligand_pdb_path
        if ligand_pdb_path and ligand_pdb_path.lower().endswith('.pdb'):
            ligand_fixed_pdb = ligand_pdb_path[:-4] + "_fixed.pdb"
            try:
                fix_pdb_elements(ligand_pdb_path, ligand_fixed_pdb)
                ligand_input = ligand_fixed_pdb
            except Exception:
                ligand_input = ligand_pdb_path

        results = kv.run_workflow(input_for_kv, ligand_input, step=step, probe_in=probe_in, probe_out=probe_out, removal_distance=removal_distance)
    except Exception as e:
        print(f"[-] Error in pyKVFinder workflow: {e}")
        # Try directly with original file as last resort
        try:
            results = kv.run_workflow(pdb_file, ligand_pdb_path, step=step, probe_in=probe_in, probe_out=probe_out, removal_distance=removal_distance)
        except Exception as e2:
            print(f"[-] Also fails with original file: {e2}")
            # Clean temporary files before exiting
            try:
                if tmp_pdb and os.path.exists(tmp_pdb):
                    os.remove(tmp_pdb)
                if fixed_pdb and os.path.exists(fixed_pdb):
                    os.remove(fixed_pdb)
                if ligand_fixed_pdb and os.path.exists(ligand_fixed_pdb):
                    os.remove(ligand_fixed_pdb)
            except Exception:
                pass
            return None
    # results.export_all(fn='results.toml', output='cavity.pdb', include_frequencies_pdf=False)

    # Extract volume, cavities and (if exists) vertices from results
    try:
        volume = getattr(results, 'volume', None)
        cavities = getattr(results, 'cavities', None)
        vertices = getattr(results, 'vertices', None)
        origin_from_results = getattr(results, 'origin', None)
        step_from_results = getattr(results, 'step', step)
    except Exception:
        volume = None
        cavities = None
        vertices = None
        origin_from_results = None
        step_from_results = step

    if not volume or cavities is None:
        return None

    # Show all detected cavities and allow user to choose (if interactive=True)
    cavity_list = list(volume.items())
    cavity_list.sort(key=lambda x: x[1], reverse=True)  # Sort by descending volume
    
    if len(cavity_list) == 0:
        print("[-] No cavities detected")
        return None
    
    # If there's only one cavity, use it automatically
    if len(cavity_list) == 1:
        selected_key = cavity_list[0][0]
        if interactive:
            print(f"[+] 1 cavity detected: {selected_key} (volume: {cavity_list[0][1]:.2f} Å³)")
    else:
        if interactive:
            # Interactive mode: show all cavities and allow user to choose
            print(f"\n[+] {len(cavity_list)} cavities detected:")
            print("-" * 80)
            print(f"{'#':<4} {'Label':<12} {'Volume (Å³)':<15} {'% of total':<15}")
            print("-" * 80)
            
            total_volume = sum(v for _, v in cavity_list)
            for idx, (label, vol) in enumerate(cavity_list, 1):
                percentage = (vol / total_volume * 100) if total_volume > 0 else 0
                print(f"{idx:<4} {label:<12} {vol:<15.2f} {percentage:<15.2f}%")
            print("-" * 80)
            
            # Allow user to choose
            while True:
                try:
                    choice = input(f"\n[?] Select the cavity to use (1-{len(cavity_list)}) or 'q' to exit: ").strip()
                    
                    if choice.lower() == 'q':
                        print("[-] Operation cancelled by user")
                        return None
                    
                    choice_num = int(choice)
                    if 1 <= choice_num <= len(cavity_list):
                        selected_key = cavity_list[choice_num - 1][0]
                        selected_vol = cavity_list[choice_num - 1][1]
                        print(f"[+] Cavity selected: {selected_key} (volume: {selected_vol:.2f} Å³)")
                        break
                    else:
                        print(f"[-] Please enter a number between 1 and {len(cavity_list)}")
                except ValueError:
                    print("[-] Please enter a valid number or 'q' to exit")
                except KeyboardInterrupt:
                    print("\n[-] Operation cancelled by user")
                    return None
        else:
            # Non-interactive mode: automatically choose the largest cavity
            selected_key = cavity_list[0][0]
            selected_vol = cavity_list[0][1]
            print(f"[+] {len(cavity_list)} cavities detected. Selecting the largest: {selected_key} (volume: {selected_vol:.2f} Å³)")
    
    selected_key_id = cavity_label_to_id(selected_key)
    voxels = np.argwhere(cavities == selected_key_id)
    
    # Convert voxels to real coordinates (assuming orthogonal grid with step 'step')
    try:
        if origin_from_results is not None:
            origin = np.asarray(origin_from_results, dtype=float)
        elif vertices is not None:
            origin = np.asarray(vertices[0], dtype=float)
        else:
            structure = kv.read_pdb(input_for_kv)
            vertices_fallback = kv.get_vertices(structure, probe_out=probe_out, step=step)
            origin = np.asarray(vertices_fallback[0], dtype=float)
        # Use the step reported by pyKVFinder if available
        s = float(step_from_results) if step_from_results is not None else float(step)
        coords = np.column_stack([
            origin[0] + voxels[:, 0] * s,
            origin[1] + voxels[:, 1] * s,
            origin[2] + voxels[:, 2] * s,
        ])
    except Exception:
        # Last resort: without origin
        coords = voxels.astype(float) * step
    
    # Clean temporary files if they exist (after calculating coords)
    try:
        if tmp_pdb and os.path.exists(tmp_pdb):
            os.remove(tmp_pdb)
        if fixed_pdb and os.path.exists(fixed_pdb):
            os.remove(fixed_pdb)
        if ligand_fixed_pdb and os.path.exists(ligand_fixed_pdb):
            os.remove(ligand_fixed_pdb)
    except Exception:
        pass

    return coords


def try_kvfinder_with_ligand(pocket_pdb_path: str, lig_mol, lig_pdb_path: str, uuid: str = None, interactive: bool = False) -> Optional[np.ndarray]:
    """
    Attempts to detect cavity using pyKVFinder with ligand information.
    
    Args:
        pocket_pdb_path: Path to pocket PDB file
        lig_mol: RDKit molecule object
        lig_pdb_path: Path to save ligand PDB file
        uuid: Optional UUID for logging
        interactive: If True, asks user which cavity to use
        
    Returns:
        Array of cavity coordinates or None if failed
    """
    if lig_mol is None:
        uuid_str = f' in UUID {uuid}' if uuid else ''
        logger.warning(f'No ligand available for kvfinder_with_ligand{uuid_str}')
        return None
    try:
        Chem.MolToPDBFile(lig_mol, lig_pdb_path)
        kv = detect_pocket_with_kvfinder(
            pocket_pdb_path,
            step=1.0,
            probe_in=1.4,
            probe_out=4.0,
            removal_distance=0,
            ligand_pdb_path=lig_pdb_path,
            interactive=interactive
        )
        return kv
    except Exception as e:
        uuid_str = f' for UUID {uuid}' if uuid else ''
        logger.warning(f'pyKVFinder (with ligand) failed{uuid_str}: {e}')
        return None


def try_ligand_coords(ligand_coords_np: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """
    Returns ligand coordinates directly as cavity coordinates.
    
    Args:
        ligand_coords_np: Ligand coordinates array
        
    Returns:
        Ligand coordinates or None if not available
    """
    return ligand_coords_np


def try_ligand_proximity(ligand_coords_np: np.ndarray, pocket_coords_np: np.ndarray, 
                        ligand_proximity_radius: float, uuid: str = None) -> Optional[np.ndarray]:
    """
    Generates cavity points around ligand with clearance from pocket.
    
    Strategy:
    1) Generate grid around ligand (box expanded by ligand_proximity_radius)
    2) Keep points with minimum distance to ligand <= ligand_proximity_radius
    3) Filter points with minimum distance to pocket between 1.4 and 4.0 Å (avoid clashes)
    
    Args:
        ligand_coords_np: Ligand coordinates array
        pocket_coords_np: Pocket coordinates array
        ligand_proximity_radius: Radius (Å) to select contact atoms and grid
        uuid: Optional UUID for logging
        
    Returns:
        Array of selected cavity coordinates or None if failed
    """
    if ligand_coords_np is None:
        uuid_str = f' in UUID {uuid}' if uuid else ''
        logger.warning(f'No ligand coordinates available for ligand_proximity{uuid_str}')
        return None
    
    try:
        step = 1.0
        min_clear = 2.8
        max_clear = 4.0
        lig_shell = ligand_proximity_radius

        lig_pts = ligand_coords_np.astype(float)
        pocket_pts = pocket_coords_np.astype(float)

        # 1) Box around ligand (±lig_shell Å)
        mins = lig_pts.min(axis=0) - lig_shell
        maxs = lig_pts.max(axis=0) + lig_shell

        xs = np.arange(mins[0], maxs[0] + 1e-6, step)
        ys = np.arange(mins[1], maxs[1] + 1e-6, step)
        zs = np.arange(mins[2], maxs[2] + 1e-6, step)
        if xs.size == 0 or ys.size == 0 or zs.size == 0:
            return None

        X, Y, Z = np.meshgrid(xs, ys, zs, indexing='ij')
        grid = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)

        # 2) Keep points at <= lig_shell Å from any ligand atom
        diff_l = grid[:, None, :] - lig_pts[None, :, :]
        d2_l = np.sum(diff_l * diff_l, axis=2)
        min_d_l = np.sqrt(np.min(d2_l, axis=1))
        near_l_sel = (min_d_l <= lig_shell)
        if not np.any(near_l_sel):
            return None
        grid = grid[near_l_sel]

        # 3) Minimum distance to any pocket atom between [min_clear, max_clear] Å
        diff_p = grid[:, None, :] - pocket_pts[None, :, :]
        d2_p = np.sum(diff_p * diff_p, axis=2)
        min_d_p = np.sqrt(np.min(d2_p, axis=1))
        cav_sel = (min_d_p >= min_clear) & (min_d_p <= max_clear)
        selected = grid[cav_sel]

        if selected.shape[0] == 0:
            return None
        return selected
    except Exception as e:
        uuid_str = f' (ligand+clearance) for UUID {uuid}' if uuid else ''
        logger.warning(f'Error calculating ligand_proximity{uuid_str}: {e}')
        return None


def get_cavity_detection_functions(pocket_pdb_path: str, lig_mol, ligand_coords_np: Optional[np.ndarray],
                                  pocket_coords_np: np.ndarray, ligand_proximity_radius: float,
                                  lig_pdb_path: str = None, uuid: str = None, interactive: bool = False) -> dict:
    """
    Returns a dictionary mapping mode names to cavity detection functions.
    
    Args:
        pocket_pdb_path: Path to pocket PDB file
        lig_mol: RDKit molecule object (optional)
        ligand_coords_np: Ligand coordinates array (optional)
        pocket_coords_np: Pocket coordinates array
        ligand_proximity_radius: Radius for ligand_proximity mode
        lig_pdb_path: Path to save ligand PDB file (optional, will be generated if None)
        uuid: Optional UUID for logging
        interactive: If True, asks user which cavity to use for kvfinder modes
        
    Returns:
        Dictionary mapping mode names to functions
    """
    def _try_kvfinder_blind():
        try:
            return detect_pocket_with_kvfinder(pocket_pdb_path, step=1.0, probe_in=1.4, probe_out=4.0, interactive=interactive)
        except Exception as e:
            uuid_str = f' for UUID {uuid}' if uuid else ''
            logger.warning(f'pyKVFinder (blind) failed{uuid_str}: {e}')
            return None
    
    def _try_kvfinder_with_ligand():
        lig_pdb_path_local = lig_pdb_path if lig_pdb_path else 'ligand_for_kvfinder.pdb'
        return try_kvfinder_with_ligand(pocket_pdb_path, lig_mol, lig_pdb_path_local, uuid, interactive)
    
    def _try_ligand_coords():
        return try_ligand_coords(ligand_coords_np)
    
    def _try_ligand_proximity():
        return try_ligand_proximity(ligand_coords_np, pocket_coords_np, ligand_proximity_radius, uuid)
    
    return {
        'kvfinder': _try_kvfinder_blind,
        'kvfinder_with_ligand': _try_kvfinder_with_ligand,
        'ligand_coords': _try_ligand_coords,
        'ligand_proximity': _try_ligand_proximity,
    }


def compute_kvfinder_metrics(types_list: List[str], source: str = 'pocket') -> Optional[Dict]:
    """
    Computes polarity and hydrophobicity metrics from a list of atom types.
    
    Args:
        types_list: List of atom type strings
        source: Source identifier for the metrics (default: 'pocket')
        
    Returns:
        Dictionary with 'polar_fraction', 'hydrophobic_fraction', and 'source' keys, or None if failed
    """
    try:
        if not types_list:
            return None
        total = len(types_list)
        upper = [str(t).upper() for t in types_list]
        polar = sum(1 for t in upper if t in ('N', 'O', 'S'))
        hydroph = sum(1 for t in upper if t in ('C',))
        return {
            'polar_fraction': polar / max(1, total),
            'hydrophobic_fraction': hydroph / max(1, total),
            'source': source
        }
    except Exception:
        return None

