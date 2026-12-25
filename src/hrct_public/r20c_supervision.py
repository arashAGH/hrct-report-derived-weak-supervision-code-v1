"""Reference implementation of the R20C residual-PU objective and RF retention rule.

Derived from the locked R04B and R18A experiment implementations.
Inputs are supplied locally; no clinical data or checkpoints are bundled.
"""
import hashlib

PU = {3, 4, 5, 6, 7, 14, 16}
BCE = set(range(17)) - PU
WEIGHTS = {i: (568 / 73 if i == 10 else 1.0 if i in (0, 1, 2) else 10.0) for i in BCE}
MASK_SEEDS = (73101, 73102, 73103)


def retain_old_positives(old_keys, seed, count=91):
    """Return a deterministic subset of existing RF positives."""
    keys = list(old_keys)
    if len(set(keys)) != len(keys) or not 0 <= count <= len(keys):
        raise ValueError("Invalid retention pool")
    return set(sorted(keys, key=lambda k: (
        hashlib.sha256(f"HRCT-V8-R18A-v1\0{seed}\0{k}".encode()).digest(), k
    ))[:count])


def pu_weight(epoch):
    return min(.25, max(0., (epoch - 2) * .05))


def corrected_loss(torch, logits, labels, masks, rates, weight):
    """Compute the residual-pool objective used in the five matched arms."""
    import torch.nn.functional as F
    b, p, active_b, active_p = [], [], [], []
    for i in range(17):
        z = logits[:, i]
        y = labels[:, i]
        m = masks[:, i].bool()
        if i in BCE:
            if m.any():
                b.append(F.binary_cross_entropy_with_logits(
                    z[m], y[m], pos_weight=z.new_tensor(WEIGHTS[i])))
                active_b.append(i)
        else:
            pos = m & (y > 0.5)
            u = ~m
            if pos.any() and u.any():
                r = rates[i]
                pi = min(.95, r / .75)
                if not 0 < r <= pi < 1:
                    raise ValueError("PU_PRIOR")
                p.append(pi * F.softplus(-z[pos]).mean() + torch.clamp(
                    (1-r) * F.softplus(z[u]).mean()
                    - (pi-r) * F.softplus(z[pos]).mean(), min=0.))
                active_p.append(i)
    if not b:
        raise ValueError("NO_BCE_IN_BATCH")
    bl = torch.stack(b).mean()
    pl = torch.stack(p).mean() if p else logits.new_zeros(())
    return bl + weight * pl, active_b, active_p
