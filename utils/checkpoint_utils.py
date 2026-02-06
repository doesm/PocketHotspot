"""
Checkpoint utilities for resolving and managing model checkpoint paths.
"""

import os


def resolve_checkpoint_path(path, mol_snapper_path=None):
    """
    Resolve checkpoint path relative to MolSnapper directory if it's a relative path.
    
    This function is used to resolve checkpoint paths from config files that are
    relative to the MolSnapper directory structure.
    
    Args:
        path: Path to resolve (can be absolute or relative)
        mol_snapper_path: Optional path to MolSnapper directory. If None, will be
                         calculated automatically based on the expected directory structure.
    
    Returns:
        Resolved absolute path to the checkpoint file.
    """
    if os.path.isabs(path):
        return path
    
    # Calculate mol_snapper_path if not provided
    if mol_snapper_path is None:
        # Get PocketHotspot root directory (this file is in utils/)
        pocket_hotspot_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        # MolSnapper should be a sibling directory
        parent_dir = os.path.dirname(pocket_hotspot_root)
        mol_snapper_path = os.path.join(parent_dir, 'MolSnapper')
    
    # Resolve relative to MolSnapper directory
    resolved = os.path.join(mol_snapper_path, path)
    if os.path.exists(resolved):
        return resolved
    
    # If not found in MolSnapper, try as-is (might be relative to current working directory)
    return path
