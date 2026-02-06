"""
Method for random atom selection within the cavity.

This method randomly selects atom positions within the detected cavity,
useful for baseline comparisons and exploring diverse starting configurations.
"""

import random
from typing import List, Tuple, Dict, Any

import numpy as np

from .base_method import BaseAtomSelectionMethod


class RandomAtomSelectorMethod(BaseAtomSelectionMethod):
    """Selects random atoms within the cavity with minimum distance constraints."""
    
    def __init__(self,
                 num_atoms: int = 5,
                 min_distance: float = 1.5,
                 element_type: str = 'random',
                 random_seed: int = None,
                 **kwargs):
        """
        Initialize the random atom selector method.
        
        Args:
            num_atoms: Number of atoms to select (default: 5)
            min_distance: Minimum distance between selected atoms (Å) (default: 1.5)
            element_type: Type of element to select ('random', 'C', 'N', 'O', etc.) (default: 'random')
            random_seed: Random seed for reproducibility (optional)
            **kwargs: Additional parameters
        """
        super().__init__(**kwargs)
        self.num_atoms = num_atoms
        self.min_distance = min_distance
        self.element_type = element_type.lower()
        if random_seed is not None:
            random.seed(random_seed)
            np.random.seed(random_seed)
        self.logger.info(f"Random atom selector initialized: num_atoms={num_atoms}, min_distance={min_distance}Å, element={element_type}")
    
    def select_initial_atoms(self,
                            receptor_info: dict,
                            ligand_file: str,
                            atomic_numbers: List[int],
                            log_dir: str = None) -> Tuple[List[List[float]], List[int], Dict[str, Any]]:
        """
        Selects random atoms within the cavity.
        
        Args:
            receptor_info: Processed receptor information (dict with 'cavity_coords', etc.)
            ligand_file: Ligand file (not used in this method)
            atomic_numbers: List of atomic numbers
            log_dir: Log directory (optional)
            
        Returns:
            Tuple with:
            - List of coordinates of selected atoms
            - List of types of selected atoms
            - Dictionary with additional method information
        """
        self.logger.info("Starting random atom selection")
        
        try:
            # Get cavity coordinates
            cavity_coords = receptor_info.get('cavity_coords')
            if cavity_coords is None or len(cavity_coords) == 0:
                self.logger.error("No cavity coordinates found in receptor_info")
                return [], [], {"error": "Cavity coordinates are required for random method"}
            
            cavity_coords = np.array(cavity_coords, dtype=float)
            self.logger.info(f"Using {len(cavity_coords)} cavity points for random selection")
            
            # Select random points from cavity
            if len(cavity_coords) < self.num_atoms:
                self.logger.warning(f"Only {len(cavity_coords)} cavity points available, selecting all")
                selected_indices = list(range(len(cavity_coords)))
            else:
                # Randomly select indices
                selected_indices = random.sample(range(len(cavity_coords)), self.num_atoms)
            
            # Apply minimum distance constraint
            final_coords = []
            final_indices = []
            
            for idx in selected_indices:
                coord = cavity_coords[idx]
                
                # Check minimum distance with already selected atoms
                too_close = False
                for selected_coord in final_coords:
                    distance = np.linalg.norm(np.array(coord) - np.array(selected_coord))
                    if distance < self.min_distance:
                        too_close = True
                        break
                
                if not too_close:
                    final_coords.append(coord.tolist())
                    final_indices.append(idx)
            
            # If we don't have enough atoms due to distance constraint, try to fill with remaining points
            if len(final_coords) < self.num_atoms:
                remaining_indices = [i for i in range(len(cavity_coords)) if i not in final_indices]
                random.shuffle(remaining_indices)
                
                for idx in remaining_indices:
                    if len(final_coords) >= self.num_atoms:
                        break
                    
                    coord = cavity_coords[idx]
                    too_close = False
                    for selected_coord in final_coords:
                        distance = np.linalg.norm(np.array(coord) - np.array(selected_coord))
                        if distance < self.min_distance:
                            too_close = True
                            break
                    
                    if not too_close:
                        final_coords.append(coord.tolist())
                        final_indices.append(idx)
            
            # Determine atom types
            atom_types = []
            element_to_atomic = {
                'c': 6, 'n': 7, 'o': 8, 'f': 9,
                'p': 15, 's': 16, 'cl': 17
            }
            
            if self.element_type == 'random':
                # Randomly assign common elements (C, N, O)
                common_elements = [6, 7, 8]  # C, N, O
                for _ in final_coords:
                    atomic_num = random.choice(common_elements)
                    node_type = atomic_numbers.index(atomic_num) if atomic_num in atomic_numbers else 0
                    atom_types.append(node_type)
            else:
                # Use specified element type
                atomic_num = element_to_atomic.get(self.element_type, 6)  # Default to carbon
                node_type = atomic_numbers.index(atomic_num) if atomic_num in atomic_numbers else 0
                atom_types = [node_type] * len(final_coords)
            
            # Additional method information
            method_info = {
                "method": "random",
                "num_atoms": self.num_atoms,
                "min_distance": self.min_distance,
                "element_type": self.element_type,
                "cavity_points": len(cavity_coords),
                "selected_atoms": len(final_coords),
                "selected_indices": final_indices
            }
            
            self.logger.info(f"Selected {len(final_coords)} random atoms with minimum distance {self.min_distance}Å")
            
            return final_coords, atom_types, method_info
            
        except Exception as e:
            self.logger.error(f"Error in random atom selection: {e}")
            return [], [], {"error": str(e)}
    
    def get_method_name(self) -> str:
        """Returns the method name."""
        return "random"
    
    def get_method_description(self) -> str:
        """Returns the method description."""
        return f"Random selection of atoms within the cavity with minimum separation of {self.min_distance}Å"


