"""
Path setup utilities for PocketHotspot.

This module centralizes the sys.path configuration needed to access both
PocketHotspot and MolSnapper modules. It ensures proper import order:
PocketHotspot -> MolSnapper -> parent_dir
"""

import os
import sys


def setup_paths():
    """
    Configure sys.path to access PocketHotspot and MolSnapper modules.
    
    This function sets up the Python path in the correct order:
    1. PocketHotspot directory (highest priority)
    2. MolSnapper directory (for shared models and configs)
    3. Parent directory (lowest priority)
    
    Expected directory structure:
        parent_dir/
          ├── PocketHotspot/  (this repository)
          └── MolSnapper/     (external dependency, must be cloned separately)
    
    Raises:
        ImportError: If MolSnapper directory is not found
    
    Note:
        This function should be called at the beginning of scripts that need
        to import from both PocketHotspot and MolSnapper.
    """
    # Get the PocketHotspot root directory (this file is in utils/)
    pocket_hotspot_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # Get parent directory (should contain both PocketHotspot and MolSnapper)
    parent_dir = os.path.dirname(pocket_hotspot_root)
    
    # Path to MolSnapper (should be sibling to PocketHotspot)
    mol_snapper_path = os.path.join(parent_dir, 'MolSnapper')
    
    # Verify MolSnapper exists
    if not os.path.exists(mol_snapper_path):
        raise ImportError(
            f"MolSnapper not found at {mol_snapper_path}. "
            "Please ensure MolSnapper is cloned as a sibling directory to PocketHotspot. "
            "See README.md for installation instructions."
        )
    
    # Clear any existing paths to avoid duplicates
    # We'll insert in reverse order so final order is: PocketHotspot -> MolSnapper -> parent_dir
    
    # 3. Insert parent directory (will be last in final order)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
    
    # 2. Insert MolSnapper directory (will be second in final order)
    if mol_snapper_path not in sys.path:
        sys.path.insert(0, mol_snapper_path)
    
    # 1. Insert PocketHotspot directory (will be first in final order, highest priority)
    if pocket_hotspot_root not in sys.path:
        sys.path.insert(0, pocket_hotspot_root)
    
    return mol_snapper_path
