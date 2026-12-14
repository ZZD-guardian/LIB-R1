"""Frozen feature definitions and tree fitting used by the numerical SOH branch."""
import numpy as np
import torch

from .native_data import cell_objective_weights
from .signal_data import METADATA_FEATURES, to_device
from .physical_tower import PhysicalSignalTower


def raw_features(batch, physics=True):
    """Same QV/metadata/I-t observations; never counter or integral targets."""
    mask = np.asarray(batch["mask"],dtype=bool)
    signal = np.where(mask,batch["signals"],0)
    voltage = np.where(mask,batch["voltage"],0)
    if not np.isfinite(signal).all() or not np.isfinite(voltage).all():
        raise ValueError("nonfinite observed QV")
    pieces = [signal.reshape(len(signal),-1), (voltage/4.2).reshape(len(signal),-1), mask.reshape(len(signal),-1).astype(np.float32)]
    names = [f"{kind}_{view}_{point}" for kind in ["q_qnom","voltage_4p2","observed"] for view in range(4) for point in range(64)]
    if physics:
        physical = batch.get("physics",{})
        required = {"time_s", "current_a", "time_mask", "current_mask", "edge_mask", "segment_id", "qnom_ah"}
        if not required.issubset(physical):
            raise ValueError("measured-I/t inputs absent; do not infer them from Q(V)")
        tm,cm = np.asarray(physical["time_mask"],dtype=bool),np.asarray(physical["current_mask"],dtype=bool)
        pt,pi,qnom = physical["time_s"],physical["current_a"],physical["qnom_ah"]
        if not np.isfinite(pt[tm]).all() or not np.isfinite(pi[cm]).all() or not (np.isfinite(qnom)&(qnom>0)).all():
            raise ValueError("invalid observed raw-I/t or nominal Ah")
        pt = np.where(tm,pt,0)
        current = np.where(cm,pi,0)/qnom[:,None,None]
        # Time-only observations (e.g. Oxford) remain usable even when no
        # measured-current integral is eligible. Never use a loss mask here.
        edges = tm[:,:,:-1] & tm[:,:,1:]
        edges &= physical["segment_id"][:,:,:-1] == physical["segment_id"][:,:,1:]
        edges &= physical["segment_id"][:,:,:-1] >= 0
        delta = np.diff(pt,axis=-1)
        edges &= delta > 0
        previous_edge = np.pad(edges,((0,0),(0,0),(1,0)))
        dt = np.pad(np.where(edges,delta,0),((0,0),(0,0),(1,0)))
        start = tm & ~previous_edge
        ids = np.broadcast_to(np.arange(64),tm.shape)
        start_ids = np.maximum.accumulate(np.where(start,ids,0),axis=-1)
        elapsed = np.where(tm,pt-np.take_along_axis(pt,start_ids,axis=-1),0)
        valid = tm|cm
        phys = [np.where(valid,value,0) for value in [current,elapsed/3600,dt/3600,
                cm.astype(float),tm.astype(float),previous_edge.astype(float)]]
        pieces += [part.reshape(len(signal),-1) for part in phys]
        names += [f"{kind}_{view}_{point}" for kind in ["measured_i_qnom","local_elapsed_hours","local_dt_hours","current_observed","time_observed","connected_edge"] for view in range(2) for point in range(64)]
    meta = batch["metadata"]
    pieces += [np.where(np.isfinite(meta),meta,0),np.isfinite(meta).astype(float)]
    names += METADATA_FEATURES + [name+"_available" for name in METADATA_FEATURES]
    result = np.concatenate(pieces,axis=1).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite raw predictor")
    return result,names


def common_voltage_change(batch):
    # Each increment uses the endpoints of one contiguous segment at matching
    # voltages in both views. Avoid masked-gap interpolation or extrapolation.
    q=batch['signals']; v=batch['voltage']; mask=batch['mask'].astype(bool)
    parts=[]
    for current,ref in [(0,2),(1,3)]:
        same=mask[:,current]&mask[:,ref]&np.isclose(v[:,current],v[:,ref],rtol=0,atol=1e-5)
        for step in (1,4,16):
            connected=np.lib.stride_tricks.sliding_window_view(same,step+1,axis=1).all(-1)
            inc=q[:,current,step:]-q[:,current,:-step]
            ref_inc=q[:,ref,step:]-q[:,ref,:-step]
            delta=np.where(connected,inc-ref_inc,np.nan)
            parts.append(delta.astype(np.float32))
    return np.column_stack(parts)


def fit_model(x,y,rows,threads):
    from lightgbm import LGBMRegressor
    model=LGBMRegressor(n_estimators=500,learning_rate=.03,num_leaves=31,min_child_samples=50,
         reg_lambda=1.,random_state=2026,n_jobs=threads,deterministic=True,force_col_wise=True,verbosity=-1)
    model.fit(x,y,sample_weight=cell_objective_weights(rows,'physical_cell_id'))
    return model


def load_encoder(checkpoint, device):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if saved.get("initialization_control") or not saved.get("full_epoch_complete") or saved["epoch"] < 1:
        raise ValueError("a completed, trained physical signal encoder is required")
    tower = PhysicalSignalTower(**saved["tower_config"])
    tower.load_state_dict(saved["tower_state"], strict=True)
    return tower.to(device).eval().requires_grad_(False)


@torch.inference_mode()
def fused_features(pack, offsets, tower, device):
    batch = pack.batch(offsets, include_targets=False, tensor=False)
    raw, _ = raw_features(batch)
    tensors = to_device(pack.batch(offsets, include_targets=False), device)
    pooled = tower(tensors["signals"], tensors["mask"], tensors["voltage"],
                   metadata=tensors["metadata"], physics=tensors["physics"])["pooled"]
    change = common_voltage_change(batch)
    result = np.column_stack((raw, pooled.cpu().numpy(), change))
    if result.shape != (len(offsets), 2018) or result.dtype != np.float32:
        raise ValueError("unexpected fused readout feature contract")
    return result
