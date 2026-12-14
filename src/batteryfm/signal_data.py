"""Feature names and tensor transfer for the fused readout."""
import torch


METADATA_FEATURES = ["nominal_capacity_ah/5", "v_max/4.2", "is_LFP", "is_NCA", "is_NCM", "is_LCO"]


def to_device(batch, device, *, non_blocking=False):
    return {k: (to_device(v, device, non_blocking=non_blocking) if isinstance(v, dict)
                else v.to(device, non_blocking=non_blocking) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items()}
