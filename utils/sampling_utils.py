"""
Shared utilities for sampling operations.

Contains functions used by both sample_pocket.py and sample_dataset.py for
preparing batches, selecting initial atoms, and managing molecule pools.
"""

import logging

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem

from methods.method_factory import MethodFactory
from utils.cavity_detection import compute_kvfinder_metrics

logger = logging.getLogger('sample')


def print_pool_status(pool, logger):
    """
    Prints the status of the molecule pool.
    
    Args:
        pool: Dictionary with 'finished' and 'failed' lists
        logger: Logger instance
    """
    logger.info('[Pool] Finished %d | Failed %d' % (
        len(pool.finished), len(pool.failed)
    ))


def prepare_pharmacophore_batch(x_values, x_label, batch_numbers, device):
    """
    Prepares batch of pharmacophores/reference atoms for the model.
    Improved version that distributes reference atoms to all molecules in the batch.
    
    Args:
        x_values: Reference atom coordinates (num_ref_atoms, 3)
        x_label: Reference atom types (num_ref_atoms,)
        batch_numbers: Batch assignment for all atoms (total_atoms,)
        device: Device to move tensors to
        
    Returns:
        Tuple of (ref_coords, ref_type_one_hot) tensors
    """
    num_ref_atoms = x_values.shape[0]
    num_coords = x_values.shape[1]  # Should be 3 for x,y,z coordinates
    total_atoms = len(batch_numbers)
    
    # Initialize x with correct dimensions: (total_atoms, num_coords)
    x = torch.zeros(total_atoms, num_coords)
    x_family = torch.zeros(total_atoms)
    
    # Ensure x_label has the right length for assignment
    if len(x_label) < num_ref_atoms:
        # Pad x_label with zeros if it's shorter than expected
        padded_x_label = torch.zeros(num_ref_atoms)
        padded_x_label[:len(x_label)] = x_label
        x_label = padded_x_label
    elif len(x_label) > num_ref_atoms:
        # Truncate x_label if it's longer than expected
        x_label = x_label[:num_ref_atoms]
    
    # Distribute reference atoms to all molecules in the batch
    # Get the number of molecules in the batch
    num_molecules = batch_numbers.max().item() + 1 if len(batch_numbers) > 0 else 1
    
    # Calculate atoms per molecule
    atoms_per_molecule = total_atoms // num_molecules if num_molecules > 0 else total_atoms
    
    # Distribute reference atoms to each molecule
    for mol_idx in range(num_molecules):
        # Calculate the atom range for this molecule
        start_idx = mol_idx * atoms_per_molecule
        end_idx = start_idx + atoms_per_molecule
        
        # Ensure we don't exceed total atoms
        end_idx = min(end_idx, total_atoms)
        
        # Calculate how many reference atoms to assign to this molecule
        ref_atoms_for_mol = min(num_ref_atoms, end_idx - start_idx)
        
        if ref_atoms_for_mol > 0:
            # Assign reference atoms to this molecule
            x[start_idx:start_idx + ref_atoms_for_mol] = x_values[:ref_atoms_for_mol]
            x_family[start_idx:start_idx + ref_atoms_for_mol] = x_label[:ref_atoms_for_mol]
    
    ref_type_one_hot = F.one_hot(x_family.to(torch.int64), 8).float().clamp(min=1e-30)
    return x.to(device), ref_type_one_hot.to(device)


def build_method_params(method_name, args, receptor_info=None):
    """
    Build method-specific parameters dictionary from args.
    Shared by both sample_pocket.py and sample_dataset.py.
    
    Args:
        method_name: Name of the method ('score_based', 'pharmacophore_locator', etc.)
        args: Arguments object with method-specific parameters
        receptor_info: Optional receptor_info dict (needed for score_based to set receptor_file)
        
    Returns:
        Dictionary with method-specific parameters
    """
    method_params = {}
    
    if method_name == 'score_based':
        method_params['fraction'] = args.atom_fraction
        # score_based requires receptor_file in receptor_info for SMINA
        if receptor_info is not None:
            # receptor_file should be set by caller (sample_pocket.py) or already in receptor_info (sample_dataset.py)
            pass
    elif method_name == 'pharmacophore_locator':
        method_params['cutoff'] = args.cutoff
        method_params['top_k_per_type'] = args.top_k_per_type
    elif method_name == 'hbond_predictor':
        method_params['model_path'] = args.hbond_model_path
        method_params['device'] = args.device
        # cavity_max_dist is only used in sample_dataset.py
        if hasattr(args, 'cavity_max_dist'):
            method_params['cavity_max_dist'] = args.cavity_max_dist
        # Calculate kvfinder metrics for hbond_predictor (only when needed)
        if receptor_info is not None and receptor_info.get('pocket_data') is not None:
            pocket_types = receptor_info['pocket_data']['full_types']
            kvfinder_metrics = compute_kvfinder_metrics(pocket_types, source='pocket')
            receptor_info['kvfinder'] = kvfinder_metrics if kvfinder_metrics is not None else {}
    elif method_name == 'random':
        method_params['num_atoms'] = args.random_num_atoms
        method_params['min_distance'] = args.random_min_distance
        method_params['element_type'] = args.random_element_type
        method_params['random_seed'] = args.random_seed
    
    return method_params


def select_initial_atoms(method_name, receptor_info, ligand_file, atomic_numbers, method_params, logger, log_dir=None):
    """
    Generic function to select initial atoms using MethodFactory.
    Can be used by both sample_pocket.py and sample_dataset.py.
    
    Args:
        method_name: Name of the method to use
        receptor_info: Dictionary with receptor information
        ligand_file: Path to ligand file (optional)
        atomic_numbers: List of atomic numbers
        method_params: Dictionary with method-specific parameters
        logger: Logger instance
        log_dir: Optional log directory
        
    Returns:
        Tuple of (coords, node_types, method_info) or (None, None, error_dict) on failure
    """
    
    try:
        atom_selection_method = MethodFactory.create_method(method_name, **method_params)
        logger.info(f"Selected method: {atom_selection_method.get_method_name()}")
        logger.info(f"Description: {atom_selection_method.get_method_description()}")
              
        # Execute method
        return atom_selection_method.select_initial_atoms(
            receptor_info,
            ligand_file,
            atomic_numbers,
            log_dir
        )
    except Exception as e:
        logger.error(f"Error creating or executing method {method_name}: {e}")
        return None, None, {"error": str(e)}

