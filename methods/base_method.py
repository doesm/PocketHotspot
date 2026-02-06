"""
Base class for atom selection methods.
"""

from abc import ABC, abstractmethod
from typing import List, Tuple, Dict, Any
import logging


class BaseAtomSelectionMethod(ABC):
    """Base class for all atom selection methods."""
    
    def __init__(self, **kwargs):
        """Initialize the base method."""
        self.logger = logging.getLogger('sample')
    
    @abstractmethod
    def select_initial_atoms(self,
                            receptor_info: dict,
                            ligand_file: str,
                            atomic_numbers: List[int],
                            log_dir: str = None) -> Tuple[List[List[float]], List[int], Dict[str, Any]]:
        """
        Selects initial atoms for molecule generation.
        
        Args:
            receptor_info: Dictionary with receptor information (coords, types, etc.)
            ligand_file: Path to ligand file (optional, depends on method)
            atomic_numbers: List of atomic numbers supported by the model
            log_dir: Directory for logging/output (optional)
            
        Returns:
            Tuple containing:
            - List of coordinates of selected atoms (List[List[float]])
            - List of atom types (indices in atomic_numbers) (List[int])
            - Dictionary with additional method information (Dict[str, Any])
        """
        pass
    
    @abstractmethod
    def get_method_name(self) -> str:
        """Returns the name of the method."""
        pass
    
    @abstractmethod
    def get_method_description(self) -> str:
        """Returns a description of the method."""
        pass


