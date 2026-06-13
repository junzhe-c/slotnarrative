"""
Phase-0 to Phase-1 Transition Diagnostics.

Evaluates whether SlotAttention outputs are ready for Phase-1 training:
- Hungarian Alignment readiness (on RAW slots, not aligned)
- Canonical representation quality
- Temporal consistency of slots

IMPORTANT: This evaluates RAW slots before alignment to assess
whether Hungarian matching will work well in Phase-1.

Usage:
    from utils.phase_diagnostics import Phase0Diagnostics
    
    diagnostics = Phase0Diagnostics()
    results = diagnostics.evaluate(model, dataloader, device)
    diagnostics.print_report(results)
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple
from scipy.optimize import linear_sum_assignment
from collections import defaultdict


class Phase0Diagnostics:
    """
    Diagnostic evaluation for Phase-0 -> Phase-1 transition.
    
    CRITICAL: Evaluates RAW slots (before Hungarian alignment) to assess
    whether the model is ready for Phase-1 training.
    """
    
    def __init__(
        self,
        similarity_threshold: float = 0.4,
        empty_slot_threshold: float = 0.05,
    ):
        self.similarity_threshold = similarity_threshold
        self.empty_slot_threshold = empty_slot_threshold
    
    @torch.no_grad()
    def evaluate(
        self,
        model: torch.nn.Module,
        dataloader: torch.utils.data.DataLoader,
        device: torch.device,
        max_batches: Optional[int] = None,
        verbose: bool = True,
    ) -> Dict[str, float]:
        """Run full diagnostic evaluation on RAW slots."""
        model = model.to(device)
        model.eval()
        
        all_metrics = defaultdict(list)
        
        total_batches = len(dataloader)
        if max_batches is not None:
            total_batches = min(total_batches, max_batches)
        
        for batch_idx, batch in enumerate(dataloader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            
            if verbose and batch_idx % 10 == 0:
                print(f"  Evaluating batch {batch_idx}/{total_batches}...")
            
            frames = batch['video']
            if frames.dim() == 5 and frames.shape[1] == 3 and frames.shape[2] > 3:
                frames = frames.permute(0, 2, 1, 3, 4)
            frames = frames.float().to(device)
            
            outputs = self._get_raw_model_outputs(model, frames)
            
            if outputs is None:
                if verbose and batch_idx == 0:
                    print("  Warning: Could not get raw slots from model")
                continue
            
            slots = outputs['slots']
            attention = outputs['attention']
            
            batch_metrics = self._compute_batch_metrics(slots, attention)
            
            for key, value in batch_metrics.items():
                all_metrics[key].append(value)
        
        if verbose:
            successful = len(all_metrics.get('matched_temporal_consistency', []))
            print(f"  Evaluated {successful} batches successfully")
        
        results = {}
        for key, values in all_metrics.items():
            values = [v for v in values if v is not None and not np.isnan(v)]
            if values:
                results[key] = float(np.mean(values))
                results[f'{key}_std'] = float(np.std(values))
        
        results['phase1_readiness_score'] = self._compute_readiness_score(results)
        
        return results
    
    def _get_raw_model_outputs(
        self,
        model: torch.nn.Module,
        frames: torch.Tensor,
    ) -> Optional[Dict[str, torch.Tensor]]:
        """Extract RAW slots and attention from model. MUST get slots BEFORE alignment!"""
        try:
            device = frames.device
            model = model.to(device)
            
            if hasattr(model, 'get_raw_slots_and_attention'):
                return model.get_raw_slots_and_attention(frames)
            
            if hasattr(model, 'model'):
                inner_model = model.model
                inner_model = inner_model.to(device)
                if hasattr(inner_model, 'get_raw_slots_and_attention'):
                    return inner_model.get_raw_slots_and_attention(frames)
            
            outputs = model(frames)
            
            if isinstance(outputs, dict):
                # CRITICAL: Only use raw slots, NOT aligned
                slots = outputs.get('slots')
                attention = outputs.get('attention')
                
                if slots is None and 'slots_aligned' in outputs:
                    print("  WARNING: Only aligned slots available!")
                    slots = outputs.get('slots_aligned')
                    attention = outputs.get('attention_aligned')
                
                if slots is not None and attention is not None:
                    return {'slots': slots, 'attention': attention}
            
            return None
            
        except Exception as e:
            print(f"Warning: Failed to get model outputs: {e}")
            return None
    
    def _compute_batch_metrics(
        self,
        slots: torch.Tensor,
        attention: torch.Tensor,
    ) -> Dict[str, float]:
        """Compute all diagnostic metrics for a batch on RAW slots."""
        B, T, K, D = slots.shape
        _, _, _, N = attention.shape
        
        metrics = {}
        
        hungarian_metrics = self._hungarian_matching_quality(slots)
        metrics.update(hungarian_metrics)
        
        metrics['matched_temporal_consistency'] = hungarian_metrics.get('mean_matched_cosine', 0)
        metrics['raw_temporal_consistency'] = self._raw_temporal_consistency(slots)
        
        sharpness_metrics = self._attention_sharpness(attention, N)
        metrics.update(sharpness_metrics)
        
        metrics['slot_diversity'] = self._slot_diversity(slots)
        
        utilization_metrics = self._slot_utilization(attention, K, N)
        metrics.update(utilization_metrics)
        
        sim_metrics = self._cross_frame_similarity_analysis(slots)
        metrics.update(sim_metrics)
        
        # 8. Attention Temporal Variance (KEY: does attention move with objects?)
        attn_temporal_metrics = self._attention_temporal_variance(attention)
        metrics.update(attn_temporal_metrics)
        
        return metrics
    
    def _attention_temporal_variance(self, attention: torch.Tensor) -> Dict[str, float]:
        """
        Measure if attention patterns change across frames.
        
        CRITICAL: If slots are truly tracking objects, attention should MOVE.
        Static attention = slots not tracking object motion.
        
        Returns:
            - attention_temporal_variance: Variance of attention across time (higher = more dynamic)
            - attention_center_shift: How much attention center moves between frames
        """
        B, T, K, N = attention.shape
        
        if T < 2:
            return {
                'attention_temporal_variance': 0.0,
                'attention_center_shift': 0.0,
            }
        
        # 1. Variance of attention across time for each slot
        # High variance = attention pattern changes (good for tracking)
        # Low variance = static attention (bad - not tracking)
        attn_var = attention.var(dim=1).mean().item()  # Var over T, mean over B,K,N
        
        # 2. Attention center shift
        # Compute attention center (weighted average position) for each slot
        # Assuming attention is over a 2D grid
        H = W = int(np.sqrt(N))
        if H * W != N:
            # Not square, skip center calculation
            center_shift = 0.0
        else:
            # Create position grids
            y_grid = torch.arange(H, device=attention.device).float()
            x_grid = torch.arange(W, device=attention.device).float()
            y_grid = y_grid.view(1, 1, 1, H, 1).expand(B, T, K, H, W)
            x_grid = x_grid.view(1, 1, 1, 1, W).expand(B, T, K, H, W)
            
            attn_2d = attention.view(B, T, K, H, W)
            
            # Weighted center
            y_center = (y_grid * attn_2d).sum(dim=(-2, -1)) / (attn_2d.sum(dim=(-2, -1)) + 1e-10)
            x_center = (x_grid * attn_2d).sum(dim=(-2, -1)) / (attn_2d.sum(dim=(-2, -1)) + 1e-10)
            
            # Shift between consecutive frames
            y_shift = (y_center[:, 1:] - y_center[:, :-1]).abs().mean().item()
            x_shift = (x_center[:, 1:] - x_center[:, :-1]).abs().mean().item()
            center_shift = (y_shift + x_shift) / 2
        
        return {
            'attention_temporal_variance': attn_var,
            'attention_center_shift': center_shift,
        }
    
    def _hungarian_matching_quality(self, slots: torch.Tensor) -> Dict[str, float]:
        """Evaluate Hungarian matching quality on RAW slots."""
        B, T, K, D = slots.shape
        
        if T < 2:
            return {
                'mean_matched_cosine': 1.0,
                'high_conf_match_ratio': 1.0,
                'hungarian_cost_mean': 0.0,
                'hungarian_cost_std': 0.0,
            }
        
        slots_norm = F.normalize(slots, dim=-1)
        
        all_matched_cosines = []
        all_costs = []
        
        for b in range(B):
            for t in range(T - 1):
                slots_t = slots_norm[b, t]
                slots_t1 = slots_norm[b, t + 1]
                
                sim_matrix = torch.mm(slots_t, slots_t1.T)
                cost_matrix = 1 - sim_matrix.cpu().numpy()
                
                row_ind, col_ind = linear_sum_assignment(cost_matrix)
                
                matched_cosines = sim_matrix[row_ind, col_ind].cpu().numpy()
                all_matched_cosines.extend(matched_cosines)
                
                cost = cost_matrix[row_ind, col_ind].mean()
                all_costs.append(cost)
        
        mean_matched_cosine = float(np.mean(all_matched_cosines))
        high_conf_ratio = float(np.mean(np.array(all_matched_cosines) > self.similarity_threshold))
        
        return {
            'mean_matched_cosine': mean_matched_cosine,
            'high_conf_match_ratio': high_conf_ratio,
            'hungarian_cost_mean': float(np.mean(all_costs)),
            'hungarian_cost_std': float(np.std(all_costs)),
        }
    
    def _raw_temporal_consistency(self, slots: torch.Tensor) -> float:
        """Raw temporal consistency WITHOUT Hungarian matching."""
        B, T, K, D = slots.shape
        
        if T < 2:
            return 1.0
        
        slots_norm = F.normalize(slots, dim=-1)
        similarities = torch.sum(slots_norm[:, :-1] * slots_norm[:, 1:], dim=-1)
        
        return similarities.mean().item()
    
    def _attention_sharpness(self, attention: torch.Tensor, num_patches: int) -> Dict[str, float]:
        """Measure how sharp/peaked the attention distribution is."""
        B, T, K, N = attention.shape
        
        attn_flat = attention.reshape(-1, N)  # (B*T*K, N)
        
        # Debug: Check attention properties
        attn_sum = attn_flat.sum(dim=-1)
        attn_min = attn_flat.min().item()
        attn_max = attn_flat.max().item()
        
        # If attention doesn't sum to 1, normalize it first
        if not torch.allclose(attn_sum, torch.ones_like(attn_sum), atol=0.1):
            # Attention is not normalized, do softmax or normalize
            attn_flat = attn_flat / (attn_flat.sum(dim=-1, keepdim=True) + 1e-10)
        
        # Entropy (normalized by max entropy = log(N))
        attn_safe = attn_flat + 1e-10
        entropy = -torch.sum(attn_safe * torch.log(attn_safe), dim=-1)
        max_entropy = np.log(N)
        normalized_entropy = (entropy / max_entropy).mean().item()
        
        # Peak ratio: what fraction of attention is in top 10% of tokens?
        top_k = max(1, N // 10)
        top_values, _ = torch.topk(attn_flat, top_k, dim=-1)
        peak_ratio = top_values.sum(dim=-1).mean().item()
        
        # Gini coefficient (measure of concentration)
        sorted_attn, _ = torch.sort(attn_flat, dim=-1)
        n = N
        index = torch.arange(1, n + 1, device=attention.device).float()
        gini = (2 * (index * sorted_attn).sum(dim=-1) / (n * sorted_attn.sum(dim=-1) + 1e-10) - (n + 1) / n).mean().item()
        gini = max(0, min(1, gini))
        
        return {
            'attention_entropy': normalized_entropy,
            'attention_peak_ratio': peak_ratio,
            'attention_gini': gini,
            'attention_sum_mean': attn_sum.mean().item(),  # Debug
            'attention_min': attn_min,  # Debug
            'attention_max': attn_max,  # Debug
        }
    
    def _slot_diversity(self, slots: torch.Tensor) -> float:
        """Measure diversity among slots within each frame."""
        B, T, K, D = slots.shape
        
        slots_norm = F.normalize(slots, dim=-1)
        sim_matrix = torch.matmul(slots_norm, slots_norm.transpose(-1, -2))
        mask = ~torch.eye(K, dtype=torch.bool, device=slots.device)
        off_diag_sim = sim_matrix[:, :, mask].mean().item()
        
        return 1 - off_diag_sim
    
    def _slot_utilization(self, attention: torch.Tensor, K: int, N: int) -> Dict[str, float]:
        """Measure slot utilization with CORRECT normalization."""
        B, T, K_attn, N_attn = attention.shape
        
        slot_mass = attention.sum(dim=-1) / N
        expected_mass = 1.0 / K
        
        empty_threshold = self.empty_slot_threshold * expected_mass
        empty_mask = slot_mass < empty_threshold
        empty_rate = empty_mask.float().mean().item()
        
        slot_mass_std = slot_mass.std(dim=-1).mean().item()
        
        attn_max = attention.max(dim=2)[0]
        clear_assignment = (attn_max > 1.0 / K).float().mean().item()
        
        return {
            'slot_utilization_rate': 1 - empty_rate,
            'empty_slot_rate': empty_rate,
            'slot_balance_std': slot_mass_std,
            'clear_assignment_ratio': clear_assignment,
        }
    
    def _cross_frame_similarity_analysis(self, slots: torch.Tensor) -> Dict[str, float]:
        """Detailed analysis of cross-frame slot similarities."""
        B, T, K, D = slots.shape
        
        if T < 2:
            return {
                'matched_pair_similarity': 1.0,
                'unmatched_pair_similarity': 0.0,
                'discriminability_gap': 1.0,
            }
        
        slots_norm = F.normalize(slots, dim=-1)
        
        matched_sims = []
        unmatched_sims = []
        
        for b in range(B):
            for t in range(T - 1):
                slots_t = slots_norm[b, t]
                slots_t1 = slots_norm[b, t + 1]
                
                sim_matrix = torch.mm(slots_t, slots_t1.T)
                cost_matrix = 1 - sim_matrix.cpu().numpy()
                
                row_ind, col_ind = linear_sum_assignment(cost_matrix)
                
                for i, j in zip(row_ind, col_ind):
                    matched_sims.append(sim_matrix[i, j].item())
                
                for i in range(K):
                    for j in range(K):
                        if j != col_ind[i]:
                            unmatched_sims.append(sim_matrix[i, j].item())
        
        matched_mean = float(np.mean(matched_sims))
        unmatched_mean = float(np.mean(unmatched_sims))
        
        return {
            'matched_pair_similarity': matched_mean,
            'unmatched_pair_similarity': unmatched_mean,
            'discriminability_gap': matched_mean - unmatched_mean,
        }
    
    def _compute_readiness_score(self, results: Dict[str, float]) -> float:
        """Compute overall Phase-1 readiness score (0-100)."""
        score = 0.0
        weights_sum = 0.0
        
        if 'mean_matched_cosine' in results:
            raw = results['mean_matched_cosine']
            scaled = max(0, min(1, (raw - 0.2) / 0.6))
            score += 30 * scaled
            weights_sum += 30
        
        if 'high_conf_match_ratio' in results:
            score += 25 * results['high_conf_match_ratio']
            weights_sum += 25
        
        if 'discriminability_gap' in results:
            raw = results['discriminability_gap']
            scaled = max(0, min(1, raw / 0.3))
            score += 20 * scaled
            weights_sum += 20
        
        if 'attention_entropy' in results:
            raw = results['attention_entropy']
            scaled = max(0, min(1, (0.9 - raw) / 0.4))
            score += 15 * scaled
            weights_sum += 15
        
        if 'slot_diversity' in results:
            score += 10 * min(1, results['slot_diversity'] / 0.5)
            weights_sum += 10
        
        if weights_sum > 0:
            return 100 * score / weights_sum
        return 0.0
    
    def print_report(self, results: Dict[str, float], title: str = "Phase-0 Diagnostic Report"):
        """Print formatted diagnostic report."""
        print("\n" + "=" * 70)
        print(f" {title}")
        print("=" * 70)
        
        readiness = results.get('phase1_readiness_score', 0)
        if readiness >= 60:
            status = "READY"
        elif readiness >= 40:
            status = "MARGINAL"
        else:
            status = "NOT READY"
        print(f"\nPhase-1 Readiness Score: {readiness:.1f}/100 {status}")
        
        print("\n[Hungarian Matching Quality - KEY METRIC]")
        print("-" * 40)
        mc = results.get('mean_matched_cosine', 0)
        mc_status = "OK" if mc > 0.5 else "WARN" if mc > 0.35 else "BAD"
        print(f"  Mean Matched Cosine:      {mc:.4f} {mc_status} (target: >0.5)")
        
        hc = results.get('high_conf_match_ratio', 0)
        hc_status = "OK" if hc > 0.5 else "WARN" if hc > 0.3 else "BAD"
        print(f"  High-Conf Match Ratio:    {hc:.4f} {hc_status} (target: >0.5)")
        
        cost = results.get('hungarian_cost_mean', 1)
        cost_status = "OK" if cost < 0.5 else "WARN" if cost < 0.65 else "BAD"
        print(f"  Matching Cost (mean):     {cost:.4f} {cost_status} (target: <0.5)")
        print(f"  Matching Cost (std):      {results.get('hungarian_cost_std', 0):.4f}")
        
        print("\n[Temporal Consistency]")
        print("-" * 40)
        mtc = results.get('matched_temporal_consistency', 0)
        rtc = results.get('raw_temporal_consistency', 0)
        print(f"  Matched (after Hungarian): {mtc:.4f}")
        print(f"  Raw (same index):          {rtc:.4f}")
        gap = mtc - rtc
        print(f"  Gap (matched - raw):       {gap:.4f} {'(slots permute)' if gap > 0.1 else ''}")
        
        print("\n[Cross-frame Discriminability]")
        print("-" * 40)
        mp = results.get('matched_pair_similarity', 0)
        up = results.get('unmatched_pair_similarity', 0)
        dg = results.get('discriminability_gap', 0)
        dg_status = "OK" if dg > 0.2 else "WARN" if dg > 0.1 else "BAD"
        print(f"  Matched Pair Similarity:   {mp:.4f}")
        print(f"  Unmatched Pair Similarity: {up:.4f}")
        print(f"  Discriminability Gap:      {dg:.4f} {dg_status} (target: >0.2)")
        
        print("\n[Attention Sharpness]")
        print("-" * 40)
        ae = results.get('attention_entropy', 1)
        ae_status = "OK" if ae < 0.6 else "WARN" if ae < 0.8 else "BAD"
        print(f"  Attention Entropy:         {ae:.4f} {ae_status} (target: <0.6)")
        print(f"  Peak Ratio (top 10%):      {results.get('attention_peak_ratio', 0):.4f}")
        print(f"  Gini Coefficient:          {results.get('attention_gini', 0):.4f}")
        print(f"  Clear Assignment Ratio:    {results.get('clear_assignment_ratio', 0):.4f}")
        # Debug info
        if 'attention_sum_mean' in results:
            print(f"  [Debug] Attn Sum Mean:     {results.get('attention_sum_mean', 0):.4f} (should be ~1.0)")
            print(f"  [Debug] Attn Min/Max:      {results.get('attention_min', 0):.6f} / {results.get('attention_max', 0):.6f}")
        
        print("\n[Attention Dynamics - CRITICAL]")
        print("-" * 40)
        atv = results.get('attention_temporal_variance', 0)
        atv_status = "OK" if atv > 0.001 else "WARN" if atv > 0.0001 else "BAD"
        print(f"  Temporal Variance:         {atv:.6f} {atv_status} (target: >0.001)")
        acs = results.get('attention_center_shift', 0)
        acs_status = "OK" if acs > 0.5 else "WARN" if acs > 0.1 else "BAD"
        print(f"  Center Shift (pixels):     {acs:.4f} {acs_status} (target: >0.5)")
        if atv < 0.0001 and acs < 0.1:
            print("  WARNING: Attention is STATIC - slots not tracking objects!")
        
        print("\n[Slot Diversity & Utilization]")
        print("-" * 40)
        sd = results.get('slot_diversity', 0)
        sd_status = "OK" if sd > 0.5 else "WARN" if sd > 0.3 else "BAD"
        print(f"  Slot Diversity:            {sd:.4f} {sd_status} (target: >0.5)")
        print(f"  Utilization Rate:          {results.get('slot_utilization_rate', 0):.4f}")
        print(f"  Empty Slot Rate:           {results.get('empty_slot_rate', 0):.4f}")
        print(f"  Slot Balance (std):        {results.get('slot_balance_std', 0):.4f}")
        
        print("\n[Recommendations]")
        print("-" * 40)
        
        if mc < 0.35:
            print("- Mean matched cosine very low - slots not tracking objects")
            print("  -> Consider: stronger reconstruction, attention sharpening")
        
        if hc < 0.3:
            print("- Few high-confidence matches - Hungarian unreliable")
            print("  -> DO NOT add slot contrast (wrong pairs as positives)")
        
        if dg < 0.1:
            print("- Poor discriminability")
            print("  -> Need stronger repulsion loss")
        
        if ae > 0.8:
            print("- Attention too diffuse")
            print("  -> Consider: attention entropy loss")
        
        if sd < 0.3:
            print("- Slot collapse detected")
            print("  -> Increase repulsion loss weight")
        
        # Check for static attention (critical issue!)
        atv = results.get('attention_temporal_variance', 0)
        acs = results.get('attention_center_shift', 0)
        if atv < 0.0001 or acs < 0.1:
            print("- CRITICAL: Attention is STATIC!")
            print("  -> Slots not tracking object motion")
            print("  -> Need temporal slot propagation (use prev slots as init)")
            print("  -> Or add slot contrast loss for temporal consistency")
        
        if readiness >= 60:
            print("- Model is ready for Phase-1!")
        elif readiness >= 40:
            print("- Model marginally ready - consider improvements")
        else:
            print("- Model NOT ready for Phase-1")
        
        print("\n" + "=" * 70)
        
        return results


def evaluate_phase0_checkpoint(
    checkpoint_path: str,
    data_config_path: str,
    data_dir: str,
    device: str = 'cuda',
    max_batches: Optional[int] = None,
) -> Dict[str, float]:
    """Convenience function to evaluate a Phase-0 checkpoint."""
    import yaml
    from data import datamodules
    from utils.config import Config
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    if 'hyper_parameters' in checkpoint:
        cfg = checkpoint['hyper_parameters']
        if 'cfg' in cfg:
            cfg = cfg['cfg']
    elif 'config' in checkpoint:
        cfg = checkpoint['config']
    else:
        raise ValueError("Cannot infer config from checkpoint")
    
    from models.unified_slot_encoder import build_unified_slot_encoder
    model = build_unified_slot_encoder(cfg)
    
    state_dict = checkpoint.get('state_dict', checkpoint.get('model', {}))
    state_dict = {k.replace('model.', ''): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device)
    model.eval()
    
    with open(data_config_path, 'r') as f:
        data_cfg = yaml.safe_load(f)
    data_cfg = Config(data_cfg)
    
    data_module = datamodules.build(data_cfg, data_dir=data_dir)
    data_module.setup('validate')
    dataloader = data_module.val_dataloader()
    
    diagnostics = Phase0Diagnostics()
    results = diagnostics.evaluate(model, dataloader, torch.device(device), max_batches)
    diagnostics.print_report(results)
    
    return results


# =============================================================================
# Phase-1 Diagnostics
# =============================================================================

class Phase1Diagnostics:
    """
    Diagnostic evaluation for Phase-1 -> Phase-2 transition.
    
    Evaluates aligned slots and attention to assess whether the model
    is ready for Phase-2 training.
    """
    
    def __init__(
        self,
        empty_slot_threshold: float = 0.05,
    ):
        self.empty_slot_threshold = empty_slot_threshold
        
        # Phase-2 readiness criteria
        self.criteria = {
            "fg_ari": {
                "minimum": 0.55,
                "target": 0.65,
                "excellent": 0.70,
            },
            "mbo": {
                "minimum": 0.25,
                "target": 0.28,
                "excellent": 0.32,
            },
            "temporal_consistency": {
                "minimum": 0.70,
                "target": 0.85,
                "excellent": 0.92,
            },
            "slot_utilization": {
                "minimum": 0.40,
                "target": 0.60,
                "excellent": 0.75,
            },
        }
    
    @torch.no_grad()
    def evaluate(
        self,
        model: torch.nn.Module,
        dataloader: torch.utils.data.DataLoader,
        device: torch.device,
        max_batches: Optional[int] = None,
        verbose: bool = True,
    ) -> Dict[str, float]:
        """Run full diagnostic evaluation on aligned slots."""
        model = model.to(device)
        model.eval()
        
        all_metrics = defaultdict(list)
        
        total_batches = len(dataloader)
        if max_batches is not None:
            total_batches = min(total_batches, max_batches)
        
        for batch_idx, batch in enumerate(dataloader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            
            if verbose and batch_idx % 10 == 0:
                print(f"  Evaluating batch {batch_idx}/{total_batches}...")
            
            video = batch['video']
            if video.dim() == 5 and video.shape[1] == 3 and video.shape[2] > 3:
                video = video.permute(0, 2, 1, 3, 4)
            video = video.float().to(device)
            
            # Get segmentation masks if available
            seg_key = 'segmentations' if 'segmentations' in batch else 'segmentation'
            gt_masks_raw = batch.get(seg_key)
            
            B, T, C, H, W = video.shape
            
            # Call model with phase=1
            outputs = self._get_model_outputs(model, video)
            
            if outputs is None:
                if verbose and batch_idx == 0:
                    print("  Warning: Could not get model outputs")
                continue
            
            attention = outputs.get("attention_aligned")
            if attention is None:
                attention = outputs.get("attention")
            if attention is None:
                attention = outputs.get("attn_masks")
            
            if attention is None:
                if verbose and batch_idx == 0:
                    print(f"  Warning: No attention found. Keys: {list(outputs.keys())}")
                continue
            
            # Handle different attention shapes and convert to (B, T, K, N) format
            attention = self._normalize_attention_shape(attention, B, T)
            if attention is None:
                continue
            
            # Compute batch metrics
            batch_metrics = self._compute_batch_metrics(
                attention, video.shape[-2:], gt_masks_raw, device, outputs=outputs
            )
            
            for key, value in batch_metrics.items():
                if value is not None:
                    all_metrics[key].append(value)
        
        if verbose:
            successful = len(all_metrics.get('fg_ari', []))
            print(f"  Evaluated {successful} batches successfully")
        
        results = {}
        for key, values in all_metrics.items():
            values = [v for v in values if v is not None and not np.isnan(v)]
            if values:
                results[key] = float(np.mean(values))
                results[f'{key}_std'] = float(np.std(values))
        
        results['phase2_readiness_score'] = self._compute_readiness_score(results)
        results['phase2_readiness'] = self._check_readiness(results)
        
        return results
    
    def _get_model_outputs(
        self,
        model: torch.nn.Module,
        video: torch.Tensor,
    ) -> Optional[Dict[str, torch.Tensor]]:
        """Extract model outputs with phase=1."""
        try:
            # Check if model accepts phase parameter
            import inspect
            sig = inspect.signature(model.forward)
            if 'phase' in sig.parameters:
                outputs = model(video, phase=1)
            elif 'enable_deformation' in sig.parameters:
                # For UnifiedSlotEncoder
                outputs = model(video, enable_deformation=True)
            else:
                outputs = model(video)
            
            if isinstance(outputs, dict):
                return outputs
            print(f"  Warning: Model returned non-dict type: {type(outputs)}")
            return None
        except Exception as e:
            print(f"  Warning: Model forward failed: {e}")
            if hasattr(model, 'model'):
                # Try inner model
                try:
                    inner_model = model.model
                    sig = inspect.signature(inner_model.forward)
                    if 'phase' in sig.parameters:
                        outputs = inner_model(video, phase=1)
                    elif 'enable_deformation' in sig.parameters:
                        outputs = inner_model(video, enable_deformation=True)
                    else:
                        outputs = inner_model(video)
                    if isinstance(outputs, dict):
                        return outputs
                except Exception as e2:
                    print(f"  Warning: Inner model forward also failed: {e2}")
            return None
    
    def _normalize_attention_shape(
        self,
        attention: torch.Tensor,
        B: int,
        T: int,
    ) -> Optional[torch.Tensor]:
        """Normalize attention to (B, T, K, N) format."""
        if attention.dim() == 3:
            # [B*T, K, N] -> [B, T, K, N]
            BT, K, N = attention.shape
            if BT == B * T:
                return attention.view(B, T, K, N)
        elif attention.dim() == 4:
            if attention.shape[0] == B * T:
                # [B*T, K, H, W] -> need to flatten spatial dims
                _, K, h, w = attention.shape
                N = h * w
                return attention.view(B, T, K, N)
            elif attention.shape[0] == B:
                if attention.shape[1] == T:
                    # [B, T, K, N] - already correct
                    return attention
                else:
                    # [B, K, H, W] - need to add time dimension
                    _, K, h, w = attention.shape
                    N = h * w
                    attention = attention.unsqueeze(1).expand(B, T, K, h, w)
                    return attention.reshape(B, T, K, N)
        elif attention.dim() == 5:
            # [B, T, K, H, W] -> [B, T, K, H*W]
            _, _, K, h, w = attention.shape
            N = h * w
            return attention.reshape(B, T, K, N)
        
        return None
    
    def _compute_batch_metrics(
        self,
        attention: torch.Tensor,
        image_size: Tuple[int, int],
        gt_masks_raw: Optional[torch.Tensor],
        device: torch.device,
        outputs: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, Optional[float]]:
        """Compute all diagnostic metrics for a batch."""
        B, T, K, N = attention.shape
        H, W = image_size
        
        metrics = {}
        
        # Convert attention to masks
        pred_masks = self._attention_to_masks(attention, (H, W))
        
        # Segmentation metrics (FG-ARI and mBO)
        if gt_masks_raw is not None:
            gt_masks_raw = gt_masks_raw.to(device)
            gt_masks = self._process_gt_masks(gt_masks_raw, pred_masks.shape)
            
            if gt_masks is not None:
                try:
                    from utils.metrics import VideoARI, VideoIoU
                    
                    ari_metric = VideoARI(ignore_background=True, ignore_overlaps=True)
                    mbo_metric = VideoIoU(ignore_background=True, ignore_overlaps=True, matching='overlap')
                    
                    ari_metric.update(gt_masks, pred_masks)
                    video_ari = ari_metric.compute()
                    if not torch.isnan(video_ari):
                        metrics['fg_ari'] = video_ari.item()
                    
                    mbo_metric.update(gt_masks, pred_masks)
                    video_mbo = mbo_metric.compute()
                    if not torch.isnan(video_mbo):
                        metrics['mbo'] = video_mbo.item()
                except Exception as e:
                    pass
        
        # Temporal consistency (based on slot features over time)
        if outputs is not None:
            # Get aligned slots from model outputs
            slots_aligned = outputs.get('slots_aligned')
            if slots_aligned is None:
                slots_aligned = outputs.get('slots')
            
            if slots_aligned is not None:
                metrics['temporal_consistency'] = self._temporal_consistency(slots_aligned)
            else:
                metrics['temporal_consistency'] = None
        else:
            metrics['temporal_consistency'] = None
        
        # Slot utilization (using original attention, same as Phase0)
        metrics['slot_utilization'] = self._slot_utilization(attention, K, N)
        
        return metrics
    
    def _attention_to_masks(self, attention: torch.Tensor, image_size: tuple) -> torch.Tensor:
        """Convert slot attention weights to segmentation masks."""
        B, T, K, N = attention.shape
        H, W = image_size
        patch_h = patch_w = int(N ** 0.5)
        
        attention = attention.reshape(B * T, K, patch_h, patch_w)
        attention = F.interpolate(attention, size=(H, W), mode='bilinear', align_corners=False)
        
        slot_idx = attention.argmax(dim=1)
        masks = F.one_hot(slot_idx, num_classes=K).permute(0, 3, 1, 2).float()
        masks = masks.reshape(B, T, K, H, W)
        
        return masks
    
    def _process_gt_masks(self, gt_masks: torch.Tensor, target_shape: tuple) -> Optional[torch.Tensor]:
        """Process ground truth masks to match expected format."""
        B, T, K_pred, H, W = target_shape
        
        try:
            if gt_masks.dim() == 4:
                gt_h, gt_w = gt_masks.shape[-2], gt_masks.shape[-1]
                if gt_h != H or gt_w != W:
                    gt_masks = F.interpolate(
                        gt_masks.float().unsqueeze(1),
                        size=(T, H, W),
                        mode='nearest',
                    ).squeeze(1).long()
                
                num_classes = int(gt_masks.max().item()) + 1
                gt_masks = F.one_hot(gt_masks.long(), num_classes=num_classes)
                gt_masks = gt_masks.permute(0, 1, 4, 2, 3).float()
            
            elif gt_masks.dim() == 5:
                if gt_masks.shape[2] < gt_masks.shape[3] and gt_masks.shape[2] < gt_masks.shape[4]:
                    gt_masks = gt_masks.float()
                elif gt_masks.shape[-1] < gt_masks.shape[-2]:
                    gt_masks = gt_masks.permute(0, 1, 4, 2, 3).float()
                else:
                    gt_masks = gt_masks.float()
                
                gt_h, gt_w = gt_masks.shape[-2], gt_masks.shape[-1]
                if gt_h != H or gt_w != W:
                    B_gt, T_gt, K_gt = gt_masks.shape[:3]
                    gt_masks = gt_masks.reshape(B_gt * T_gt, K_gt, gt_h, gt_w)
                    gt_masks = F.interpolate(gt_masks, size=(H, W), mode='nearest')
                    gt_masks = gt_masks.reshape(B_gt, T_gt, K_gt, H, W)
            else:
                return None
            
            return gt_masks
        except Exception as e:
            return None
    
    def _temporal_consistency(self, slots: torch.Tensor) -> float:
        """
        Compute temporal consistency based on slot feature similarity over time.
        
        This measures how similar each slot's representation is across adjacent frames,
        indicating whether slots are tracking the same objects over time.
        
        Args:
            slots: (B, T, K, D) aligned slot representations
        
        Returns:
            Temporal consistency score [0, 1], where 1.0 means perfect consistency
        """
        B, T, K, D = slots.shape
        
        if T < 2:
            return 1.0
        
        # Normalize slot features
        slots_norm = F.normalize(slots, dim=-1)  # (B, T, K, D)
        
        # Compute cosine similarity between adjacent frames for each slot
        # slots_norm[:, :-1]: (B, T-1, K, D) - frames 0 to T-2
        # slots_norm[:, 1:]:  (B, T-1, K, D) - frames 1 to T-1
        similarities = torch.sum(slots_norm[:, :-1] * slots_norm[:, 1:], dim=-1)  # (B, T-1, K)
        
        # Average over all frame pairs and slots
        temporal_consistency = similarities.mean().item()
        
        return temporal_consistency
    
    def _slot_utilization(self, attention: torch.Tensor, K: int, N: int) -> float:
        """Compute slot utilization rate (same as Phase0)."""
        B, T, K_attn, N_attn = attention.shape
        
        slot_mass = attention.sum(dim=-1) / N  # (B, T, K)
        expected_mass = 1.0 / K
        empty_threshold = self.empty_slot_threshold * expected_mass
        empty_mask = slot_mass < empty_threshold
        empty_rate = empty_mask.float().mean().item()
        
        return 1 - empty_rate
    
    def _compute_readiness_score(self, results: Dict[str, float]) -> float:
        """Compute Phase-2 readiness score (0-100)."""
        score = 0.0
        weights_sum = 0.0
        
        for metric_name, criteria in self.criteria.items():
            value = results.get(metric_name)
            if value is None:
                continue
            
            if value >= criteria["excellent"]:
                metric_score = 3.0
            elif value >= criteria["target"]:
                metric_score = 2.0
            elif value >= criteria["minimum"]:
                metric_score = 1.0
            else:
                metric_score = 0.0
            
            score += metric_score
            weights_sum += 3.0
        
        if weights_sum > 0:
            return 100 * score / weights_sum
        return 0.0
    
    def _check_readiness(self, metrics: dict) -> dict:
        """Check Phase-2 readiness."""
        assessment = {
            "ready": True,
            "score": 0.0,
            "details": {},
            "recommendations": [],
        }
        
        total_score = 0
        max_score = 0
        
        for metric_name, criteria in self.criteria.items():
            value = metrics.get(metric_name)
            
            if value is None:
                assessment["details"][metric_name] = {
                    "value": None,
                    "status": "NOT_AVAILABLE",
                    "message": f"  {metric_name}: Not available",
                }
                continue
            
            max_score += 3
            
            if value >= criteria["excellent"]:
                status = "EXCELLENT"
                score = 3
                message = f"✅ {metric_name}: {value:.4f} >= {criteria['excellent']:.4f} (excellent)"
            elif value >= criteria["target"]:
                status = "GOOD"
                score = 2
                message = f"✅ {metric_name}: {value:.4f} >= {criteria['target']:.4f} (target)"
            elif value >= criteria["minimum"]:
                status = "ACCEPTABLE"
                score = 1
                message = f"⚠️  {metric_name}: {value:.4f} >= {criteria['minimum']:.4f} (minimum)"
            else:
                status = "BELOW_MINIMUM"
                score = 0
                message = f"❌ {metric_name}: {value:.4f} < {criteria['minimum']:.4f} (below minimum)"
                assessment["ready"] = False
                assessment["recommendations"].append(
                    f"Improve {metric_name}: {value:.4f} -> {criteria['minimum']:.4f}"
                )
            
            total_score += score
            assessment["details"][metric_name] = {
                "value": value,
                "status": status,
                "score": score,
                "message": message,
            }
        
        assessment["score"] = total_score / max_score if max_score > 0 else 0
        assessment["total_score"] = total_score
        assessment["max_score"] = max_score
        
        if assessment["ready"]:
            if assessment["score"] >= 0.8:
                assessment["overall"] = "EXCELLENT - Ready for Phase-2"
            elif assessment["score"] >= 0.6:
                assessment["overall"] = "GOOD - Ready for Phase-2"
            else:
                assessment["overall"] = "ACCEPTABLE - Can proceed to Phase-2"
        else:
            assessment["overall"] = "NOT READY - Below minimum requirements"
        
        return assessment
    
    def print_report(self, results: Dict[str, float], title: str = "Phase-1 Diagnostic Report"):
        """Print formatted diagnostic report."""
        print("\n" + "=" * 70)
        print(f" {title}")
        print("=" * 70)
        
        readiness = results.get('phase2_readiness_score', 0)
        readiness_assessment = results.get('phase2_readiness', {})
        
        if readiness >= 80:
            status = "EXCELLENT"
        elif readiness >= 60:
            status = "GOOD"
        elif readiness >= 40:
            status = "ACCEPTABLE"
        else:
            status = "NOT READY"
        print(f"\nPhase-2 Readiness Score: {readiness:.1f}/100 ({status})")
        
        print("\n[Segmentation Quality]")
        print("-" * 40)
        fg_ari = results.get('fg_ari', 0)
        fg_ari_status = "OK" if fg_ari >= 0.65 else "WARN" if fg_ari >= 0.55 else "BAD"
        print(f"  FG-ARI:                    {fg_ari:.4f} {fg_ari_status} (target: >=0.65)")
        print(f"  FG-ARI (std):               {results.get('fg_ari_std', 0):.4f}")
        
        mbo = results.get('mbo', 0)
        mbo_status = "OK" if mbo >= 0.28 else "WARN" if mbo >= 0.25 else "BAD"
        print(f"  mBO:                        {mbo:.4f} {mbo_status} (target: >=0.28)")
        print(f"  mBO (std):                  {results.get('mbo_std', 0):.4f}")
        
        print("\n[Temporal Consistency]")
        print("-" * 40)
        tc = results.get('temporal_consistency', 0)
        tc_status = "OK" if tc >= 0.85 else "WARN" if tc >= 0.70 else "BAD"
        print(f"  Temporal Consistency:       {tc:.4f} {tc_status} (target: >=0.85)")
        
        print("\n[Slot Utilization]")
        print("-" * 40)
        su = results.get('slot_utilization', 0)
        su_status = "OK" if su >= 0.60 else "WARN" if su >= 0.40 else "BAD"
        print(f"  Slot Utilization Rate:      {su:.4f} {su_status} (target: >=0.60)")
        
        print("\n[Recommendations]")
        print("-" * 40)
        
        if readiness_assessment.get("recommendations"):
            for rec in readiness_assessment["recommendations"]:
                print(f"  • {rec}")
        
        if readiness >= 80:
            print("  ✅ Model is ready for Phase-2!")
        elif readiness >= 60:
            print("  ✅ Model is ready for Phase-2 (good performance)")
        elif readiness >= 40:
            print("  ⚠️  Model is marginally ready - consider improvements")
        else:
            print("  ❌ Model is NOT ready for Phase-2")
        
        print("\n" + "=" * 70)
        
        return results