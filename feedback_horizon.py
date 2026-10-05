"""Training-time feedback-boundary probe for ACT.

Version 1 only measures the signal. It does not reweight the action loss,
train a horizon head, or change how actions are executed.

On a probe step the policy predicts a chunk from the current observation and a
zero CVAE latent. Each horizon position keeps its own L1. The gradient of that
scalar with respect to the observation tokens says how that position wants to
change the shared representation. A boundary is the first place where a short
window of those gradients conflicts with the window after it.
"""

import torch
from torch.nn import functional as F


def horizon_gradients(per_position_l1, obs_tokens, valid, batch_index=0):
    """Gradient of each valid horizon loss w.r.t. one example's observation tokens.

    per_position_l1: [B, H]
    obs_tokens: [num_tokens, B, hidden]
    valid: [H] bool, True where the action is not padding

    Returns [H, hidden]. Invalid positions are zeros and must be masked by `valid`.
    """
    hidden = obs_tokens.shape[-1]
    horizon = per_position_l1.shape[1]
    grads = []
    for h in range(horizon):
        if not bool(valid[h]):
            grads.append(obs_tokens.new_zeros(hidden))
            continue
        grad = torch.autograd.grad(
            per_position_l1[batch_index, h],
            obs_tokens,
            retain_graph=True,
            create_graph=False,
        )[0]
        grads.append(grad[:, batch_index, :].mean(dim=0).detach())
    return torch.stack(grads, dim=0)


def conflict_curve(grads, valid, window):
    """Conflict C(K) for a 1-indexed boundary K that keeps the first K actions.

    Left window is gradients [K-window, K), right window is [K, K+window).
    Conflict is max(-cosine, 0). Undefined cuts (padding, short norms, edges)
    are None. The returned list is indexed 0..H-1 where entry i describes K=i+1.
    """
    horizon = grads.shape[0]
    conflicts = [None] * horizon
    if window < 1:
        raise ValueError("window must be >= 1")
    for k in range(window, horizon - window + 1):
        left_valid = valid[k - window:k]
        right_valid = valid[k:k + window]
        if not (bool(left_valid.all()) and bool(right_valid.all())):
            continue
        left = grads[k - window:k].mean(dim=0)
        right = grads[k:k + window].mean(dim=0)
        if left.norm() < 1e-8 or right.norm() < 1e-8:
            continue
        cosine = F.cosine_similarity(left.unsqueeze(0), right.unsqueeze(0)).item()
        conflicts[k - 1] = max(-cosine, 0.0)
    return conflicts


def first_reliable_peak(conflicts, threshold):
    """Smallest 1-indexed K whose conflict is a local peak at or above `threshold`.

    A point may be the first defined conflict and still count, as long as it is
    at least its defined neighbors. Returns None when nothing clears the threshold.
    """
    for i, value in enumerate(conflicts):
        if value is None or value < threshold:
            continue
        left = conflicts[i - 1] if i > 0 else None
        right = conflicts[i + 1] if i + 1 < len(conflicts) else None
        if left is not None and value < left:
            continue
        if right is not None and value < right:
            continue
        return i + 1
    return None


def analyze_boundary(per_position_l1, obs_tokens, is_pad, window, threshold, batch_index=0):
    """Probe one example. `is_pad` is [B, H] or [H]."""
    if is_pad.dim() == 2:
        pad = is_pad[batch_index]
    else:
        pad = is_pad
    valid = ~pad
    grads = horizon_gradients(per_position_l1, obs_tokens, valid, batch_index=batch_index)
    conflicts = conflict_curve(grads, valid, window)
    return {
        "K": first_reliable_peak(conflicts, threshold),
        "conflict": conflicts,
        "num_valid": int(valid.sum().item()),
    }


def probe_policy(policy, qpos, image, actions, is_pad, window, threshold, batch_index=0):
    """Run one inference-style probe. Restores train/eval mode afterwards."""
    was_training = policy.training
    policy.eval()
    try:
        with torch.enable_grad():
            per_position_l1, obs_tokens, is_pad = policy.probe(qpos, image, actions, is_pad)
            return analyze_boundary(
                per_position_l1, obs_tokens, is_pad, window, threshold, batch_index=batch_index)
    finally:
        if was_training:
            policy.train()

