"""
Method for initial atom selection based on SMINA affinity scores.

This method uses SMINA docking scores to identify the most favorable positions
for initial atom placement by analyzing per-atom contributions to binding affinity.
"""

from typing import List, Tuple, Dict, Any

import numpy as np
from rdkit import Chem

from utils.affinity_utils import (
    find_atoms_in_ligand,
    parse_atom_terms,
    run_smina,
    select_best_atoms
)

from .base_method import BaseAtomSelectionMethod


class AffinityBasedMethod(BaseAtomSelectionMethod):
    """Selects initial atoms based on SMINA affinity scores from a reference ligand."""
    
    def __init__(self, fraction: float = 0.2, **kwargs):
        """
        Initialize the score-based method.
        
        Args:
            fraction: Fraction of atoms with best affinity to select (default: 0.2 = 20%)
            **kwargs: Additional parameters
        """
        super().__init__(**kwargs)
        self.fraction = fraction
        self.logger.info(f"Score-based method initialized with fraction={fraction}")
    
    def select_initial_atoms(self,
                            receptor_info: dict,
                            ligand_file: str,
                            atomic_numbers: List[int],
                            log_dir: str = None) -> Tuple[List[List[float]], List[int], Dict[str, Any]]:
        """
        Selects initial atoms using SMINA affinity scores.
        
        Args:
            receptor_info: Processed receptor information (dict)
            ligand_file: Path to ligand file (required for this method)
            atomic_numbers: List of atomic numbers
            log_dir: Log directory (optional)
            
        Returns:
            Tuple with:
            - List of coordinates of selected atoms
            - List of types of selected atoms
            - Dictionary with additional method information
        """
        self.logger.info("Starting atom selection by score-based method")
        
        if not ligand_file or not os.path.exists(ligand_file):
            self.logger.error("Ligand file is required for score_based method")
            return [], [], {"error": "Ligand file is required"}
        
        try:
            # Get receptor file
            receptor_file = receptor_info.get('receptor_file')
            if not receptor_file or not os.path.exists(receptor_file):
                self.logger.error("Receptor file not found in receptor_info")
                return [], [], {"error": "Receptor file not found"}
            
            # Run SMINA to get atom terms
            self.logger.info(f"Running SMINA on receptor: {receptor_file}, ligand: {ligand_file}")
            score_file, atom_terms_file = run_smina(
                receptor_file,
                ligand_file,
                out_prefix="affinity_selection",
                local_only=False,
                output_dir=log_dir
            )
            
            # Parse atom terms
            df = parse_atom_terms(atom_terms_file)
            if df is None or df.empty:
                self.logger.error("Could not parse atom terms from SMINA output")
                return [], [], {"error": "Could not parse SMINA output"}
            
            self.logger.info(f"Parsed {len(df)} atom terms from SMINA")
            
            # Select best atoms
            top_df = select_best_atoms(df, fraction=self.fraction)
            self.logger.info(f"Selected {len(top_df)} atoms (top {self.fraction*100:.0f}%)")
            
            # Find corresponding atoms in ligand
            mol, atom_indices = find_atoms_in_ligand(ligand_file, top_df)
            if mol is None or not atom_indices:
                self.logger.warning("Could not find atoms in ligand, using coordinates from SMINA")
                # Use coordinates directly from SMINA output
                coords = [[row.x, row.y, row.z] for _, row in top_df.iterrows()]
                # Try to infer atom types from ligand
                atom_types = []
                for _, row in top_df.iterrows():
                    # Default to carbon if we can't determine
                    atom_types.append(atomic_numbers.index(6) if 6 in atomic_numbers else 0)
            else:
                # Get coordinates and types from ligand molecule
                conf = mol.GetConformer()
                coords = []
                atom_types = []
                for idx in atom_indices:
                    pos = conf.GetAtomPosition(idx)
                    coords.append([pos.x, pos.y, pos.z])
                    atomic_num = mol.GetAtomWithIdx(idx).GetAtomicNum()
                    node_type = atomic_numbers.index(atomic_num) if atomic_num in atomic_numbers else 0
                    atom_types.append(node_type)
            
            # Additional method information
            method_info = {
                "method": "score_based",
                "fraction": self.fraction,
                "total_atoms": len(df),
                "selected_atoms": len(coords),
                "ligand_file": ligand_file,
                "receptor_file": receptor_file,
                "score_file": score_file,
                "atom_terms_file": atom_terms_file
            }
                       
            return coords, atom_types, method_info
            
        except Exception as e:
            self.logger.error(f"Error in atom selection by score-based method: {e}")
            return [], [], {"error": str(e)}
    
    def get_method_name(self) -> str:
        """Returns the method name."""
        return "score_based"
    
    def get_method_description(self) -> str:
        """Returns the method description."""
        return f"Selects atoms with best SMINA affinity scores (top {self.fraction*100:.0f}%)"

