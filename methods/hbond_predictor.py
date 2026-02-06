"""
Method for initial atom selection using a trained EGNN model to predict H-bond sites.

This method uses a trained Equivariant Graph Neural Network (EGNN) to predict
optimal positions for H-bond forming atoms (O/N) based on the local protein
environment around potential donor/acceptor sites.
"""

import logging
from pathlib import Path
from typing import List, Tuple, Dict, Any

import numpy as np
import torch
import torch.nn as nn

from .base_method import BaseAtomSelectionMethod

logger = logging.getLogger('sample')

# Element to index mapping (same as in train_hbond_predictor.py)
ELEMENT_TO_IDX = {
    'H': 0, 'C': 1, 'N': 2, 'O': 3, 'F': 4, 'P': 5, 'S': 6, 'Cl': 7, 'Br': 8, 'I': 9,
    'Na': 10, 'Mg': 11, 'Ca': 12, 'Zn': 13, 'Fe': 14, 'Cu': 15, 'Mn': 16, 'Co': 17,
    'Ni': 18, 'Mo': 19, 'W': 20, 'Se': 21, 'B': 22, 'Si': 23, 'As': 24, 'Sn': 25
}
PAD_IDX = len(ELEMENT_TO_IDX)
UNK_IDX = PAD_IDX + 1
IDX_TO_ELEMENT = {v: k for k, v in ELEMENT_TO_IDX.items()}
NUM_ELEMENTS = len(ELEMENT_TO_IDX) + 2


def _nearest_neighbors(center: np.ndarray, coords: np.ndarray, k: int) -> np.ndarray:
    d = np.linalg.norm(coords - center[None, :], axis=1)
    idx = np.argsort(d)[:k]
    return idx


def build_edge_index(max_neighbors, device):
    """Precompute edge_index for star-shaped graph."""
    num_nodes = 1 + max_neighbors
    edges = []
    for j in range(1, num_nodes):
        edges.append([0, j])
        edges.append([j, 0])
    return torch.tensor(edges, dtype=torch.long, device=device).T


class EGNNLayer(nn.Module):
    """Improved EGNN layer with dropout and normalization."""
    
    def __init__(self, node_dim: int, edge_dim: int, hidden_dim: int, center_weight: float = 2.0, dropout: float = 0.1):
        super().__init__()
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        self.center_weight = center_weight
        self.dropout = dropout
        
        # MLPs for messages with dropout
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_dim + 2 * node_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Improved attention mechanism
        self.attention_mlp = nn.Sequential(
            nn.Linear(edge_dim + 2 * node_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        
        self.node_mlp = nn.Sequential(
            nn.Linear(node_dim + hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        self.coord_mlp = nn.Sequential(
            nn.Linear(hidden_dim, 1),
            nn.Tanh()
        )
    
    def forward(self, h, x, edge_index, center_mask=None):
        """Improved forward pass."""
        batch_size, num_nodes, hidden_dim = h.shape
        row, col = edge_index
        
        # Calculate distances
        x_src = x[:, row]
        x_dst = x[:, col]
        dist = torch.norm(x_src - x_dst, dim=2, keepdim=True)
        
        # Edge features
        h_src = h[:, row]
        h_dst = h[:, col]
        edge_features = torch.cat([h_src, h_dst, dist], dim=2)
        
        # Calculate attention
        attention_weights = self.attention_mlp(edge_features)
        
        # Apply additional weight to center
        if center_mask is not None:
            center_boost = center_mask[col].unsqueeze(0).unsqueeze(-1) * (self.center_weight - 1.0) + 1.0
            attention_weights = attention_weights * center_boost
        
        # Messages with attention
        messages = self.edge_mlp(edge_features) * attention_weights
        
        # Aggregate messages to nodes (only to center)
        message_sum = torch.zeros_like(h)
        center_idx = 0
        mask = (col == center_idx)
        message_sum[:, center_idx] = messages[:, mask].sum(dim=1)

        # Update nodes
        h_new = self.node_mlp(torch.cat([h, message_sum], dim=2))
        
        # Update coordinates (only center)
        coord_updates = self.coord_mlp(messages)
        x_new = x.clone()
        
        if center_mask is not None:
            center_edges = center_mask[col]
            for i, (src, dst) in enumerate(zip(row, col)):
                if dst == center_idx:
                    direction = (x_src[:, i] - x_dst[:, i]) / (dist[:, i] + 1e-8)
                    x_new[:, dst] += coord_updates[:, i] * direction
        
        return h_new, x_new


class HBondPredictorEGNN(nn.Module):
    """Improved EGNN model for predicting ligand atoms."""
    
    def __init__(self,
                 node_dim: int = 4,
                 edge_dim: int = 1,
                 hidden_dim: int = 256,
                 num_layers: int = 4,
                 max_neighbors: int = 50,
                 center_weight: float = 2.0,
                 use_equivariant_head: bool = True,
                 dropout: float = 0.1):
        super().__init__()
        
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        self.max_neighbors = max_neighbors
        self.use_equivariant_head = use_equivariant_head
        self.dropout = dropout

        # Embeddings
        self.element_embedding = nn.Embedding(NUM_ELEMENTS, hidden_dim, padding_idx=PAD_IDX)
        
        # Initial projection with normalization
        self.node_proj = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
                
        # Improved EGNN layers
        self.egnn_layers = nn.ModuleList([
            EGNNLayer(hidden_dim, edge_dim, hidden_dim, center_weight, dropout)
            for _ in range(num_layers)
        ])
        
        # Precompute edge_index
        self.register_buffer('edge_index', torch.empty(2, 0, dtype=torch.long))
        self._edge_index_initialized = False
        
        # Improved radius prediction head
        self.rad_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
        
        # Improved direction prediction head
        self.attn_scalar_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim + 1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
        
        # Fallback direction head (alternative to equivariant head)
        self.dir_head_fallback = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3)
        )

        # Element prediction head (O vs N)
        self.elem_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2)
        )
    
    def forward(self, batch):
        """Improved forward pass of the model."""
        batch_size = batch['protein_element'].size(0)
        device = batch['protein_element'].device
        num_nodes = 1 + self.max_neighbors
        
        # Prepare nodes
        h = torch.zeros(batch_size, num_nodes, self.hidden_dim, device=device)
        
        # Protein (index 0)
        h[:, 0] = (self.element_embedding(batch['protein_element']) + 
                   self.node_proj(batch['protein_props']))
        
        # Neighbors (indices 1 to max_neighbors)
        for j in range(self.max_neighbors):
            h[:, 1 + j] = (self.element_embedding(batch['neighbor_elements'][:, j]) + 
                          self.node_proj(batch['neighbor_props'][:, j]))
        
        # Coordinates
        x = torch.cat([
            batch['protein_coord'].unsqueeze(1),
            batch['neighbor_coords']
        ], dim=1)
        
        # Use precomputed edge_index
        if not self._edge_index_initialized:
            self.edge_index = build_edge_index(self.max_neighbors, device)
            self._edge_index_initialized = True
        edge_index = self.edge_index
        
        # Center mask
        center_mask = torch.zeros(num_nodes, dtype=torch.bool, device=device)
        center_mask[0] = True
        
        # Apply EGNN layers
        for layer in self.egnn_layers:
            h, x = layer(h, x, edge_index, center_mask)
        
        # Predict from protein node
        protein_features = h[:, 0]
        
        # Radius prediction
        radius_raw = self.rad_head(protein_features)
        # Radius in Å: use scaled sigmoid for range 2.5-4.0 Å
        radius = torch.sigmoid(radius_raw) * 1.5 + 2.5
        
        if self.use_equivariant_head:
            # Relative vectors from neighbors to center
            v = x[:, 1:] - x[:, 0:1]
            valid_mask = batch['neighbor_mask'].unsqueeze(-1)
            
            # Build scalar weights
            h_center = protein_features
            h_nei = h[:, 1:]
            dist = torch.norm(v, dim=2, keepdim=True)
            
            h_center_expanded = h_center.unsqueeze(1).expand_as(h_nei)
            attn_in = torch.cat([h_center_expanded, h_nei, dist], dim=2)
            
            logits = self.attn_scalar_mlp(attn_in)
            mask_f = valid_mask.to(dtype=logits.dtype)
            logits = logits + (mask_f - 1.0) * 1e9
            
            attn = torch.softmax(logits.squeeze(-1), dim=1).unsqueeze(-1)
            dir_vec = (attn * v).sum(dim=1)
            dir_unit = dir_vec / (torch.norm(dir_vec, dim=1, keepdim=True) + 1e-8)
            coords = dir_unit * radius
        else:
            # Fallback direction head
            dir_vec = self.dir_head_fallback(protein_features)
            dir_unit = dir_vec / (torch.norm(dir_vec, dim=1, keepdim=True) + 1e-8)
            coords = dir_unit * radius
        
        # Element prediction (logits for 2 classes: O, N)
        element_logits = self.elem_head(protein_features)

        return {
            'coords': coords,
            'radius': radius.squeeze(-1),
            'element_logits': element_logits
        }


class HbondPredictorMethod(BaseAtomSelectionMethod):
    """Uses the trained `HBondPredictorEGNN` model to predict ligand atoms
    (O/N) and their position from contexts centered on potential donors/acceptors
    in the pocket.
    """

    def __init__(self,
                 model_path: str = 'trained_ligand_predictor/best_model.pt',
                 device: str = 'cuda',
                 max_neighbors: int = 100,
                 score_threshold: float = 0.0,
                 cavity_max_dist: float = 4.0,
                 dist_min: float = 2.4,
                 dist_max: float = 4.0,
                 **kwargs):
        super().__init__(**kwargs)
        self.model_path = model_path
        self.device = torch.device(device)
        self.max_neighbors = max_neighbors
        # Threshold per type becomes optional; decision based on coordinates
        self.score_threshold = score_threshold
        self.cavity_max_dist = cavity_max_dist
        self.dist_min = dist_min
        self.dist_max = dist_max
        self.model = None
        self._load_model()

    def _load_model(self):
        try:
            # Load main model
            if HBondPredictorEGNN is None:
                raise ImportError("HBondPredictorEGNN not available")
            ckpt_dir = Path(self.model_path)
            
            if not ckpt_dir.is_absolute() and not ckpt_dir.exists():
                hotspot_path = Path(__file__).parent.parent / ckpt_dir
                if hotspot_path.exists():
                    ckpt_dir = hotspot_path
            model_file = ckpt_dir if ckpt_dir.suffix == '.pt' else ckpt_dir / 'best_model.pt'
            checkpoint = torch.load(str(model_file), map_location=self.device)
            # save 'args' and 'coord_stats'
            cfg = checkpoint.get('args', {})
            
            # Adjust max_neighbors to the one used in training if in config
            trained_max_neighbors = (cfg.get('max_neighbors', self.max_neighbors)
                                     if isinstance(cfg, dict) else getattr(cfg, 'max_neighbors', self.max_neighbors))
            self.max_neighbors = trained_max_neighbors
            
            self.model = HBondPredictorEGNN(
                node_dim=4,
                edge_dim=1,
                hidden_dim=(cfg.get('hidden_dim', 256) if isinstance(cfg, dict) else getattr(cfg, 'hidden_dim', 256)),
                num_layers=(cfg.get('num_layers', 4) if isinstance(cfg, dict) else getattr(cfg, 'num_layers', 4)),
                max_neighbors=self.max_neighbors,
                center_weight=(cfg.get('center_weight', 2.0) if isinstance(cfg, dict) else getattr(cfg, 'center_weight', 2.0)),
                use_equivariant_head=True
            ).to(self.device)
            
            # Load weights ignoring buffers like edge_index
            state = checkpoint['model_state_dict']
            # Remove edge_index if it exists in checkpoint to avoid size mismatch
            keys_to_drop = [k for k in state.keys() if k.endswith('edge_index') or k.endswith('_edge_index_initialized')]
            for k in keys_to_drop:
                state.pop(k, None)
            self.model.load_state_dict(state, strict=False)
            
            
            # Force edge_index reconstruction on first forward
            if hasattr(self.model, '_edge_index_initialized'):
                self.model._edge_index_initialized = False
            self.model.eval()
            # Use constants defined at module level
            self.ELEMENT_TO_IDX = ELEMENT_TO_IDX
            self.PAD_IDX = PAD_IDX
            logger.info("✅ Improved model loaded successfully")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            self.model = None

    def get_method_name(self) -> str:
            return 'hbond_predictor'

    def get_method_description(self) -> str:
        return 'Predicts H-bond centers using a trained EGNN (O/N) from pocket context.'

    def select_initial_atoms(self,
                             receptor_info: dict,
                             ligand_file: str,
                             atomic_numbers: List[int],
                             log_dir: str = None) -> Tuple[List[List[float]], List[int], Dict[str, Any]]:
        if self.model is None:
            return [], [], {"error": "Model not loaded"}

        # Extract coords and types from pocket (without H)
        if 'pocket_data' in receptor_info and receptor_info['pocket_data'] is not None:
            pocket_data = receptor_info['pocket_data']
            coords = np.array(pocket_data['full_coord'], dtype=float)
            elements = receptor_info.get('pocket_elements', pocket_data['full_types'])
        else:
            return [], [], {"error": "pocket_data is required for hbond_predictor method"}

        # Map simple chemical properties by element
        def atom_props(element: str) -> np.ndarray:
            el = element.capitalize()
            is_donor = 1.0 if el in ('N', 'O', 'S') else 0.0
            is_acceptor = 1.0 if el in ('N', 'O', 'S') else 0.0
            is_aromatic = 1.0 if el == 'C' else 0.0
            charge = 0.0
            return np.array([is_donor, is_acceptor, is_aromatic, charge], dtype=np.float32)

        # Candidates: pocket atoms potentially H-bond (N/O/S)
        candidate_idx = [i for i, e in enumerate(elements) if str(e).upper() in ('N', 'O', 'S')]
        
        # Save all initial candidates for visualization
        all_candidates = {
            'coords': [coords[i] for i in candidate_idx],
            'types': [elements[i] for i in candidate_idx]
        }

        # Restrict to atoms exposed towards cavity (distance to cavity points)
        cavity_coords = receptor_info.get('cavity_coords', None)

        if cavity_coords is not None and len(cavity_coords) > 0 and len(candidate_idx) > 0:
            try:
                from scipy.spatial import cKDTree
                tree = cKDTree(np.asarray(cavity_coords, dtype=float))
                cand_coords = np.asarray([coords[i] for i in candidate_idx], dtype=float)
                dists, _ = tree.query(cand_coords, k=1)
                mask = dists <= self.cavity_max_dist
                filtered = [ci for ci, ok in zip(candidate_idx, mask) if ok]
                self.logger.info(f"H-bond candidates (N/O/S): {len(candidate_idx)} -> near cavity (≤{self.cavity_max_dist} Å): {len(filtered)}")
                candidate_idx = filtered
            except Exception as e:
                self.logger.warning(f"Could not filter by cavity: {e}. Using all N/O/S.")
        
        # Save filtered candidates for visualization (after cavity filtering)
        filtered_candidates = {
            'coords': [coords[i] for i in candidate_idx],
            'types': [elements[i] for i in candidate_idx]
        }

        pred_coords_all: List[List[float]] = []
        pred_types_all: List[int] = []
        pred_scores_all: List[float] = []  # lower is better (dist to cavity)
        total_evaluated = 0
        radius_stats = []  # For radius statistics
        elem_preds: List[int] = []  # 0=O,1=N
        elem_probs: List[float] = []

        # Mapping from atomic number -> node_type expected by the program
        ele_to_nodetype = {ele: i for i, ele in enumerate(atomic_numbers)}

        with torch.no_grad():
            for ci in candidate_idx:
                center = coords[ci]
                # Find nearest neighbors (excludes center)
                neighbor_pool_idx = np.array([j for j in range(coords.shape[0]) if j != ci])
                nn_idx_local = _nearest_neighbors(center, coords[neighbor_pool_idx], self.max_neighbors)
                nn_global_idx = neighbor_pool_idx[nn_idx_local]

                # Build batch of size 1 following training format
                # IMPORTANT: Center everything on protein atom (center)
                protein_element = torch.tensor([self._element_to_idx(elements[ci])], dtype=torch.long, device=self.device)
                protein_coord = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32, device=self.device)  # Protein atom at origin
                # Convert to numpy array first to avoid slow list-to-tensor conversion
                # atom_props returns a 1D array, reshape to (1, 4) for batch dimension
                protein_props_arr = atom_props(elements[ci]).reshape(1, -1)
                protein_props = torch.tensor(protein_props_arr, dtype=torch.float32, device=self.device)

                # Pad if necessary
                actual_neighbors = len(nn_global_idx)
                if actual_neighbors < self.max_neighbors:
                    # Pad with last element to maintain consistency
                    padding_idx = nn_global_idx[-1] if actual_neighbors > 0 else ci
                    nn_global_idx = np.concatenate([
                        nn_global_idx,
                        np.full(self.max_neighbors - actual_neighbors, padding_idx)
                    ])

                # Convert to numpy arrays first to avoid slow list-to-tensor conversion
                neighbor_elements_arr = np.array([[self._element_to_idx(elements[j]) for j in nn_global_idx]], dtype=np.int64)
                neighbor_elements = torch.tensor(neighbor_elements_arr, dtype=torch.long, device=self.device)
                
                neighbor_coords_arr = np.array([coords[nn_global_idx] - center], dtype=np.float32)
                neighbor_coords = torch.tensor(neighbor_coords_arr, dtype=torch.float32, device=self.device)  # Relative to protein atom
                
                neighbor_props_arr = np.array([[atom_props(elements[j]) for j in nn_global_idx]], dtype=np.float32)
                neighbor_props = torch.tensor(neighbor_props_arr, dtype=torch.float32, device=self.device)
                
                # Create mask: True for real neighbors, False for padding
                neighbor_mask = torch.zeros(1, self.max_neighbors, dtype=torch.bool, device=self.device)
                neighbor_mask[0, :actual_neighbors] = True

                batch = {
                    'protein_element': protein_element,
                    'protein_coord': protein_coord,
                    'protein_props': protein_props,
                    'neighbor_elements': neighbor_elements,
                    'neighbor_coords': neighbor_coords,
                    'neighbor_props': neighbor_props,
                    'neighbor_mask': neighbor_mask,
                }

                outputs = self.model(batch)
                # Decision based on predicted distance (norm of relative vector)
                # Model outputs are in Å (not normalized)
                rel = outputs['coords'][0].detach().cpu().numpy()
                r = float(np.linalg.norm(rel))
                
                # Logging for radius diagnostics
                radius_pred = outputs['radius'][0].item()
                radius_stats.append((r, radius_pred))
                
                
                if self.dist_min <= r <= self.dist_max:
                    abs_coord = (center + rel).tolist()
                    
                    # Geometric validation: avoid clashes with pocket atoms
                    min_dist_to_pocket = float('inf')
                    for j, other_coord in enumerate(coords):
                        if j != ci:  # Don't compare with center
                            dist_to_other = np.linalg.norm(np.array(abs_coord) - other_coord)
                            min_dist_to_pocket = min(min_dist_to_pocket, dist_to_other)
                    
                    # Validation: must be inside cavity
                    inside_cavity = True
                    dist_to_cavity_val = 1e9
                    if cavity_coords is not None and len(cavity_coords) > 0:
                        try:
                            from scipy.spatial import cKDTree
                            cavity_tree = cKDTree(np.asarray(cavity_coords, dtype=float))
                            dist_to_cavity, _ = cavity_tree.query(np.array(abs_coord).reshape(1, -1), k=1)
                            # Consider inside cavity if within 3.0 Å of some cavity point
                            dist_to_cavity_val = float(dist_to_cavity[0])
                            inside_cavity = dist_to_cavity_val <= 2
                        except Exception as e:
                            self.logger.warning(f"Could not validate cavity: {e}. Accepting prediction.")
                            inside_cavity = True
                    
                    # Only accept if no clash AND inside cavity
                    if min_dist_to_pocket > 2.0 and inside_cavity:
                        pred_coords_all.append(abs_coord)
                        # Determine predicted element if available (0=O, 1=N)
                        if isinstance(outputs, dict) and 'element_logits' in outputs:
                            try:
                                logits = outputs['element_logits'][0]
                                probs = torch.softmax(logits, dim=-1)
                                elem_class = int(torch.argmax(probs).item())
                                elem_prob = float(probs[elem_class].item())
                                atomic_num = 8 if elem_class == 0 else 7
                                elem_preds.append(elem_class)
                                elem_probs.append(elem_prob)
                            except Exception:
                                atomic_num = 8
                        else:
                            atomic_num = 8
                        node_type = ele_to_nodetype.get(atomic_num, ele_to_nodetype.get(6, 0))
                        pred_types_all.append(node_type)
                        # score: closer to cavity is better
                        pred_scores_all.append(dist_to_cavity_val)
                total_evaluated += 1

        # Radius statistics
        if radius_stats:
            actual_radii = [r for r, _ in radius_stats]
            pred_radii = [rp for _, rp in radius_stats]
            self.logger.info(f"Radius statistics - Actual: min={min(actual_radii):.2f}, max={max(actual_radii):.2f}, mean={np.mean(actual_radii):.2f}")
            self.logger.info(f"Radius statistics - Predicted: min={min(pred_radii):.2f}, max={max(pred_radii):.2f}, mean={np.mean(pred_radii):.2f}")

        # Element statistics
        if elem_preds:
            num_O = int(np.sum(np.array(elem_preds) == 0))
            num_N = int(np.sum(np.array(elem_preds) == 1))
            avg_prob = float(np.mean(elem_probs)) if elem_probs else float('nan')
            self.logger.info(f"Predicted elements: O={num_O}, N={num_N}, avg_prob={avg_prob:.2f}")

        # Heuristic for target number of H-bonds (K) using KVFinder if available
        kvf = receptor_info.get('kvfinder', {}) if isinstance(receptor_info.get('kvfinder', {}), dict) else {}
        polar_frac = kvf.get('polar_fraction', None)
        # WITHOUT KVFinder: estimate with ALL pocket atoms
        if polar_frac is None and len(elements) > 0:
            pos = sum(1 for e in elements if str(e).upper() in ('N','O','S'))
            polar_frac = pos / max(1, len(elements))
        # Derive K
        if polar_frac is None:
            target_k = 2
        elif polar_frac >= 0.40:
            target_k = 4
        elif polar_frac >= 0.20:
            target_k = 3
        else:
            target_k = 1 if len(pred_coords_all) <= 2 else 2

        # Final selection: sort by score and apply minimum separation between points
        if pred_coords_all:
            order = np.argsort(np.array(pred_scores_all))
            selected_coords: List[List[float]] = []
            selected_types: List[int] = []
            for idx in order:
                c = np.array(pred_coords_all[idx])
                ok = True
                for sc in selected_coords:
                    if np.linalg.norm(c - np.array(sc)) < 2.0:
                        ok = False
                        break
                if ok:
                    selected_coords.append(pred_coords_all[idx])
                    selected_types.append(pred_types_all[idx])
                if len(selected_coords) >= target_k:
                    break
            pred_coords_all = selected_coords
            pred_types_all = selected_types

        info = {
            'total_pocket_atoms': len(elements),
            'candidates_evaluated': total_evaluated,
            'predicted_count': len(pred_coords_all),
            'dist_range': [self.dist_min, self.dist_max],
            'cavity_max_dist': self.cavity_max_dist,
            'cavity_filtering': 'enabled' if cavity_coords is not None and len(cavity_coords) > 0 else 'disabled',
            'kvfinder_polar_fraction': polar_frac,
            'target_hbonds': target_k,
            'radius_stats': {
                'actual_radii': actual_radii if radius_stats else [],
                'pred_radii': pred_radii if radius_stats else []
            },
            'element_stats': {
                'num_O': int(np.sum(np.array(elem_preds) == 0)) if elem_preds else 0,
                'num_N': int(np.sum(np.array(elem_preds) == 1)) if elem_preds else 0,
                'avg_prob': float(np.mean(elem_probs)) if elem_probs else None
            },
            # Additional information for visualization
            'cavity_coords': cavity_coords,
            'all_candidates': all_candidates,
            'filtered_candidates': filtered_candidates
        }

        return pred_coords_all, pred_types_all, info

    def _element_to_idx(self, element: Any):
        try:
            el = str(element).capitalize()
            return self.ELEMENT_TO_IDX.get(el, self.PAD_IDX)
        except Exception:
            return self.PAD_IDX

    def _approximate_cavity_points(self, receptor_coords: np.ndarray,
                                   voxel_step: float = 1.0,
                                   margin: float = 2.0,
                                   min_clearance: float = 0.0,
                                   max_clearance: float = 0.7,
                                   max_points: int = 5000) -> List[List[float]]:
        """
        Approximates cavity points from pocket/receptor atoms by creating
        a grid and selecting voxels with intermediate separation to the surface.
        """
        if receptor_coords is None or len(receptor_coords) == 0:
            return []
        import numpy as _np
        from scipy.spatial import cKDTree as _KD

        coords = _np.asarray(receptor_coords, dtype=float)
        mins = coords.min(axis=0) - margin
        maxs = coords.max(axis=0) + margin
        # build grid
        xs = _np.arange(mins[0], maxs[0], voxel_step)
        ys = _np.arange(mins[1], maxs[1], voxel_step)
        zs = _np.arange(mins[2], maxs[2], voxel_step)
        if xs.size == 0 or ys.size == 0 or zs.size == 0:
            return []
        xx, yy, zz = _np.meshgrid(xs, ys, zs, indexing='ij')
        pts = _np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])

        tree = _KD(coords)
        dists, _ = tree.query(pts, k=1)
        # select voxels near surface (between min_clearance and max_clearance)
        mask = (dists >= min_clearance) & (dists <= max_clearance)
        cav = pts[mask]
        # limit quantity
        if cav.shape[0] > max_points:
            idx = _np.linspace(0, cav.shape[0]-1, max_points).astype(int)
            cav = cav[idx]
        return cav.tolist()


