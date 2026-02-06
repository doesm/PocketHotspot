"""
Method for initial atom selection based on pharmacophore localization using Gaussian voxel analysis.

This method identifies pharmacophore features (H-bond donors/acceptors, hydrophobic regions,
aromatic rings, charged groups) in the protein pocket and selects optimal positions for
initial atom placement based on Gaussian affinity fields.
"""

import logging
from collections import defaultdict
from typing import List, Tuple, Dict, Any

import numpy as np
from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors

from .base_method import BaseAtomSelectionMethod

logger = logging.getLogger('sample')

# weights by category
WEIGHTS = {
    'HBD': 1.0, 'HBA': 1.0,
    'HYD': 0.8, 'ARO': 0.8,
    'POS': 1.0, 'NEG': 1.0
}

# sigma: defines spatial extent (in Å) without explicit Hs
SIGMA = {
    'HBD': 1.3, 'HBA': 1.3,
    'HYD': 1.8, 'ARO': 1.5,
    'POS': 2.2, 'NEG': 2.2
}

# Steric exclusion radii (R_VDW + R_PROBE) - original values
R_EXCLUSION = {
    'HBD': 3.8,   # 1.6 + 2.2 (N)
    'HBA': 3.8,   # 1.6 + 2.2 (O)
    'HYD': 4.3,   # 1.8 + 2.5 (C)
    'ARO': 4.2,   # 1.7 + 2.5 (C)
    'POS': 3.9,   # 1.7 + 2.2 (N)
    'NEG': 3.9    # 1.7 + 2.2 (O)
}

# Mapping of pharmacophore types to elements
PHARMACOPHORE_ELEMENTS = {
    'HBD': 1,   # Nitrogen (N) - index 1
    'HBA': 2,   # Oxygen (O) - index 2
    'HYD': 0,   # Carbon (C) - index 0
    'ARO': 0,   # Carbon (C) - index 0
    'POS': 1,   # Nitrogen (N) - index 1
    'NEG': 2    # Oxygen (O) - index 2
}

def gaussian(d, sigma):
    """Diffuse affinity field."""
    return np.exp(- (d*d) / (2*sigma*sigma))

def contact_weight(d, d_opt, sigma):
    """Favors distances close to the ideal contact distance."""
    return np.exp(- ((d - d_opt)**2) / (2 * sigma**2))

def classify_atom_with_elements(element, resname):
    """Returns list of categories to which an atom contributes using elements and resname directly"""
    element = str(element).upper()
    resname = str(resname).upper()
    cats = []
    # H-bond donor: N with attached H (approx: backbone N or sidechain N of ARG/LYS/ASN/GLN/HIS)
    if element == 'N':
        # crude: treat N as donor (could refine checking explicit Hs)
        cats.append('HBD')
    if element == 'O':
        cats.append('HBA')
    # Hydrophobic carbons
    if element == 'C':
        # treat aliphatic/aromatic depending on residue
        aromatic_residues = ('PHE', 'TRP', 'TYR', 'HIS')
        if resname in aromatic_residues:
            cats.append('ARO')
        hydrophobic_residues = (
            'ALA', 'VAL', 'LEU', 'ILE', 'MET', 'PHE', 'TRP', 'TYR', 'PRO'
        )
        if resname in hydrophobic_residues:
            cats.append('HYD')
    # charged
    pos_residues = (
        'ARG', 'LYS', 'ZN', 'MG', 'CA', 'MN', 'FE', 'CU', 'NI',
        'CO', 'CD', 'PB', 'HG', 'AG', 'AU'
    )
    if resname in pos_residues:
        cats.append('POS')
    neg_residues = (
        'ASP', 'GLU', 'CL', 'SO4', 'PO4', 'NO3', 'CO3', 'HCO3',
        'ACET', 'CIT', 'MAL', 'SUC', 'TAR', 'OXA'
    )
    if resname in neg_residues:
        cats.append('NEG')

    return list(set(cats))

class PharmacophoreLocatorMethod(BaseAtomSelectionMethod):
    
    def __init__(self, 
                 cutoff: float = 6.0,
                 min_dist_same: float = 1.5,
                 neighbor_report: float = 4.0,
                 top_k_per_type: int = 3,
                 **kwargs):
        """
        Initialize the pharmacophore localization method.
        
        Args:
            cutoff: Maximum distance to sum contributions (Å)
            min_dist_same: Minimum separation between pharmacophores (Å)
            neighbor_report: Distance to report neighboring residues (Å)
            top_k_per_type: Maximum number of pharmacophores per type
            **kwargs: Additional parameters
        """
        super().__init__(**kwargs)
        self.cutoff = cutoff
        self.min_dist_same = min_dist_same
        self.neighbor_report = neighbor_report
        self.top_k_per_type = top_k_per_type

    
    def select_initial_atoms(self, 
                           receptor_info: dict, 
                           ligand_file: str, 
                           atomic_numbers: List[int],
                           log_dir: str = None) -> Tuple[List[List[float]], List[int], Dict[str, Any]]:
        """
        Selects initial atoms using the pharmacophore localization method.
        
        Args:
            receptor_info: Processed receptor information (dict)
            ligand_file: Ligand file (not used in this method)
            atomic_numbers: List of atomic numbers
            log_dir: Log directory (optional)
            
        Returns:
            Tuple with:
            - List of coordinates of selected atoms
            - List of types of selected atoms
            - Dictionary with additional method information
        """

        
        try:                      
            if 'pocket_data' in receptor_info and receptor_info['pocket_data'] is not None:
                pocket_data = receptor_info['pocket_data']
                self.atom_positions = np.array(pocket_data['full_coord'])
                atom_types = pocket_data['full_types']
                pocket_resnames = pocket_data.get('full_resnames', [])
                self.logger.info("Using pocket data for pharmacophore detection")
            else:
                self.logger.error("No pocket_data found in receptor_info")
                return [], [], {"error": "pocket_data is required for pharmacophore_locator method"}

            if receptor_info.get('cavity_coords') is not None:
                # Use cavity coordinates directly as voxels
                voxel_points = np.array(receptor_info['cavity_coords'])
                self.logger.info(f"Using {len(voxel_points)} cavity points as voxels")
                # Check if using ligand_coords mode (skip neighbor checking)
                use_neighbor_check = not receptor_info.get('skip_neighbor_check', False)
            else:
                self.logger.error("No cavity coordinates (cavity_coords) found in receptor_info")
                return [], [], {"error": "Cavity coordinates are required for the pharmacophore_locator method"}
            
            # Precompute atom categories and positions
            atom_cats = []
            for i in range(len(self.atom_positions)):
                # Get atom information
                element = atom_types[i] if i < len(atom_types) else 'C'
                resname = pocket_resnames[i] if i < len(pocket_resnames) else 'UNK'
                atom_cats.append(classify_atom_with_elements(element, resname))
            
            self.pocket_center = np.mean(self.atom_positions, axis=0)

            
            # Build KDTree for atoms
            atom_tree = cKDTree(self.atom_positions)

            # Calculate scores for each voxel
            scores = {k: np.zeros(len(voxel_points)) for k in WEIGHTS.keys()}
            for i, p in enumerate(voxel_points):
                idxs = atom_tree.query_ball_point(p, self.cutoff)
                if not idxs:
                    continue

                dists = np.linalg.norm(self.atom_positions[idxs] - p, axis=1)

                for j, atom_idx in enumerate(idxs):
                    d = dists[j]
                    cats = atom_cats[atom_idx]

                    for c in cats:
                        if c not in WEIGHTS:
                            continue

                        g_affinity = gaussian(d, SIGMA[c])
                        g_contact  = contact_weight(d, R_EXCLUSION[c], SIGMA[c])
                        # g_steric = steric_factor(d, R_VDW[c])
                        # --- Hard cutoff (hard steric exclusion) ---
                        if d < R_EXCLUSION[c]:  # there is overlap
                            g_steric = 0.0
                        else:
                            g_steric = 1.0

                        score = WEIGHTS[c] * g_affinity * g_contact * g_steric
                        scores[c][i] += score

            # Log maximum scores for each pharmacophore type
            for typ in scores:
                max_score = scores[typ].max()
                self.logger.info(f"Maximum score for {typ}: {max_score:.4f}")
            
            # Find local maxima
            candidates = self._find_local_maxima(voxel_points, scores, use_neighbor_check=use_neighbor_check)
            self.logger.info(f"Found {len(candidates)} pharmacophore candidates")
            
            # Reduce duplicates and select best
            final = self._reduce_duplicates(candidates, voxel_points)
            self.logger.info(f"Selected {len(final)} pharmacophores after reducing duplicates")
                      
            # Convert to coordinates and atom types
            coords, atom_types = self._convert_to_atoms(final, voxel_points, atomic_numbers)
            
            
            # Additional method information
            method_info = {
                "method": "pharmacophore_locator",
                "total_voxels": len(voxel_points),
                "candidates": len(candidates),
                "selected_after_dedup": len(final),
                "selected_atoms": len(coords),
                "pharmacophore_types": list(set([item[1] for item in final])),
                "cutoff": self.cutoff
            }
            
            self.logger.info(f"Selected {len(coords)} atoms using pharmacophore localization method")
            
            return coords, atom_types, method_info
            
        except Exception as e:
            self.logger.error(f"Error in atom selection by pharmacophore localization: {e}")
            return [], [], {"error": str(e)}
     
   
    
    def _find_local_maxima(self, voxel_points, scores, use_neighbor_check=True):
        """Find local maxima in pharmacophore scores."""
        voxel_points = np.asarray(voxel_points)
        
        # Skip neighbor checking when using ligand_coords
        if not use_neighbor_check:
            candidates = []
            for i in range(len(voxel_points)):
                for typ in scores:
                    val = scores[typ][i]
                    if val >= 0.05:  # threshold
                        candidates.append((i, typ, val))
            return candidates
        
        # For other modes, use neighbor-based local maxima detection
        # find local maxima: simple approach = for each voxel, check it's max among neighbors within ~1.6 Å
        nbrs = NearestNeighbors(radius=1.6).fit(voxel_points)
        adj_list = nbrs.radius_neighbors(voxel_points, return_distance=False)
        
        candidates = []
        for i in range(len(voxel_points)):
            for typ in scores:
                val = scores[typ][i]
                # threshold can be adjusted - reduced to detect more candidates
                if val < 0.05: 
                    continue
                # check neighbors
                neighbors = adj_list[i]
                if not any(scores[typ][n] > val for n in neighbors):
                    # candidate pharmacophore (local maximum)
                    candidates.append((i, typ, val))
        
        return candidates
    
    def _reduce_duplicates(self, candidates, voxel_points):
        """Reduce duplicates keeping only local maxima per type."""
        by_type = defaultdict(list)
        for idx, typ, val in candidates:
            by_type[typ].append((idx, val))
        
        selected = []
        for typ, lst in by_type.items():
            lst_sorted = sorted(lst, key=lambda x: -x[1])
            chosen = []
            for idx, val in lst_sorted:
                pos = voxel_points[idx]
                # check min distance to ALL already selected pharmacophores (not just same type)
                if any(np.linalg.norm(pos - voxel_points[sel_idx]) < self.min_dist_same for sel_idx, _, _ in selected):
                    continue
                chosen.append(idx)
                selected.append((idx, typ, val))
                if len(chosen) >= self.top_k_per_type:
                    break
    
        return selected
    
    
    def _convert_to_atoms(self, final_pharmacophores, voxel_points, atomic_numbers):
        """Convert final pharmacophores to coordinates and atom types."""
        coords = []
        atom_types = []
                
        
        for idx, typ, val in final_pharmacophores:
            # Convert index to coordinates
            pt = voxel_points[idx]
            # Use original voxel coordinates
            coords.append(pt.tolist())
            
            # Map pharmacophore type directly to element
            element_idx = PHARMACOPHORE_ELEMENTS.get(typ, 0)  # Default to Carbon (index 0)
            # Map element index to atomic number: 0=C, 1=N, 2=O
            element_to_atomic = {0: 6, 1: 7, 2: 8}
            atomic_num = element_to_atomic.get(element_idx, 6)
            
            # Map atomic number to node_type using atomic_numbers list
            node_type = atomic_numbers.index(atomic_num) if atomic_num in atomic_numbers else 0
            atom_types.append(node_type)
        
        return coords, atom_types  
   
    def get_method_name(self) -> str:
        """Returns the method name."""
        return "pharmacophore_locator"
    
    def get_method_description(self) -> str:
        """Returns the method description."""
        base_desc = "Locates pharmacophores in the pocket using Gaussian voxel analysis"
        
        return f"{base_desc}. Parameters: cutoff={self.cutoff}Å, top_k_per_type={self.top_k_per_type}"


