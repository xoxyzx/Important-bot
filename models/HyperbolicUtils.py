"""
Poincaré Ball hyperbolic operations, fixed curvature c = 1.
Ball radius = 1. All ops are numerically stable with eps clamping.
"""
import torch

EPS      = 1e-6
MAX_NORM = 1.0 - 1e-5   # strict interior of unit ball


def clamp_ball(x):
    """Clamp vectors to strictly inside the Poincaré unit ball."""
    norm  = x.norm(dim=-1, keepdim=True).clamp(min=EPS)
    scale = (MAX_NORM / norm).clamp(max=1.0)
    return x * scale


def expmap0(v):
    """Exponential map at origin: tangent space -> Poincaré ball (c=1)."""
    norm = v.norm(dim=-1, keepdim=True).clamp(min=EPS)
    return torch.tanh(norm / 2.0) / norm * v


def logmap0(y):
    """Logarithmic map at origin: Poincaré ball -> tangent space (c=1)."""
    y    = clamp_ball(y)
    norm = y.norm(dim=-1, keepdim=True).clamp(min=EPS)
    return 2.0 * torch.atanh(norm) / norm * y


def mobius_add(x, y):
    """Möbius addition in Poincaré unit ball (c=1)."""
    x2  = (x * x).sum(dim=-1, keepdim=True)
    y2  = (y * y).sum(dim=-1, keepdim=True)
    xy  = (x * y).sum(dim=-1, keepdim=True)
    num   = (1 + 2 * xy + y2) * x + (1 - x2) * y
    denom = (1 + 2 * xy + x2 * y2).clamp(min=EPS)
    return clamp_ball(num / denom)


def hyp_distance(x, y):
    """Poincaré distance between two points (c=1)."""
    diff = mobius_add(-x, y)
    norm = diff.norm(dim=-1).clamp(min=EPS, max=MAX_NORM)
    return 2.0 * torch.atanh(norm)


def mobius_agg(h_ball, row, col, num_nodes):
    """
    Hyperbolic neighbourhood aggregation via tangent-space mean (Einstein midpoint approx).
    Aggregates h_ball[row] -> col, returns result in Poincaré ball.
    """
    h_tan = logmap0(h_ball)                          # [N, d]
    agg   = torch.zeros_like(h_tan)
    deg   = torch.zeros(num_nodes, dtype=h_tan.dtype, device=h_tan.device)
    agg.scatter_add_(0, col.unsqueeze(-1).expand_as(h_tan[row]), h_tan[row])
    deg.scatter_add_(0, col, torch.ones(row.size(0), dtype=h_tan.dtype, device=h_tan.device))
    deg = deg.clamp(min=1.0).unsqueeze(-1)
    return expmap0(agg / deg)                        # [N, d] back in ball
