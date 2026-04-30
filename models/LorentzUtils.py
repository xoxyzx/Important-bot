"""
Lorentz (hyperboloid) model operations with learnable curvature K > 0.

Convention:
  H^d_K = { x ∈ R^{d+1} : <x,x>_L = -K, x_0 > 0 }
  <x,y>_L = -x_0*y_0 + x_1*y_1 + ... + x_d*y_d   (Minkowski inner product)

Points on H are represented as (d+1)-dim vectors (time component first).
Tangent vectors at origin have time component = 0, so we often pass d-dim
spatial vectors and prepend 0 internally.
"""
import torch
import torch.nn.functional as F

EPS = 1e-6
CLAMP_MIN = 1.0 + 1e-5   # arcosh argument must be > 1


def lorentz_inner(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Lorentz (Minkowski) inner product.
    x, y : [..., d+1]
    Returns [...] (scalar per pair).
    """
    d = x[..., 1:] * y[..., 1:]   # spatial part
    t = x[..., :1] * y[..., :1]   # time part
    return -t.sum(-1) + d.sum(-1)


def lorentz_norm(x: torch.Tensor) -> torch.Tensor:
    """Lorentz norm sqrt(<x,x>_L).  For points on H: <x,x>_L = -K < 0, so
    this returns sqrt(-<x,x>_L) = sqrt(K).  For tangent vectors at origin
    (time=0), this equals the Euclidean norm of the spatial part."""
    inner = lorentz_inner(x, x)
    return inner.abs().clamp(min=EPS).sqrt()


def lorentz_project(x: torch.Tensor, K: float | torch.Tensor = 1.0) -> torch.Tensor:
    """Project x onto H^d_K by fixing the time component.
    Given spatial components x_1:d, set x_0 = sqrt(K + ||x_1:d||^2).
    Input can be (d+1)-dim (overwrites x_0) or d-dim (prepends x_0).
    """
    if isinstance(K, torch.Tensor):
        K = K.abs().clamp(min=EPS)
    spatial = x[..., 1:] if x.shape[-1] > 1 else x
    # When called with full (d+1)-dim vectors
    if x.shape[-1] > spatial.shape[-1]:
        spatial = x[..., 1:]
    x0 = (K + (spatial * spatial).sum(-1, keepdim=True)).clamp(min=EPS).sqrt()
    return torch.cat([x0, spatial], dim=-1)


def expmap0(v: torch.Tensor, K: float | torch.Tensor = 1.0) -> torch.Tensor:
    """Exponential map at origin o = (sqrt(K), 0, ..., 0).

    v : [..., d]  tangent vector (spatial components only, time=0)
    Returns x : [..., d+1]  point on H^d_K
    """
    if isinstance(K, torch.Tensor):
        K = K.abs().clamp(min=EPS)
    sqrtK = K ** 0.5 if not isinstance(K, torch.Tensor) else K.sqrt()
    norm_v = v.norm(dim=-1, keepdim=True).clamp(min=EPS)      # ||v||
    # clamp argument to avoid cosh/sinh overflow (cosh(>20) → inf on fp32)
    arg = (norm_v / sqrtK).clamp(max=15.0)
    x0 = sqrtK * torch.cosh(arg)                              # sqrt(K)*cosh(||v||/sqrt(K))
    xi = sqrtK * torch.sinh(arg) / norm_v * v                 # spatial
    return torch.cat([x0, xi], dim=-1)


def logmap0(x: torch.Tensor, K: float | torch.Tensor = 1.0) -> torch.Tensor:
    """Logarithmic map at origin.

    x : [..., d+1]  point on H^d_K  (x_0 > 0)
    Returns v : [..., d]  tangent vector (spatial, time=0 dropped)
    """
    if isinstance(K, torch.Tensor):
        K = K.abs().clamp(min=EPS)
    sqrtK = K ** 0.5 if not isinstance(K, torch.Tensor) else K.sqrt()
    x0, xi = x[..., :1], x[..., 1:]                         # time / spatial
    alpha = (x0 / sqrtK).clamp(min=CLAMP_MIN, max=1e4)      # arcosh argument
    norm_xi = xi.norm(dim=-1, keepdim=True).clamp(min=EPS)
    coeff = sqrtK * torch.acosh(alpha) / norm_xi
    return coeff * xi                                         # d-dim tangent


def lorentz_distance(x: torch.Tensor, y: torch.Tensor,
                     K: float | torch.Tensor = 1.0) -> torch.Tensor:
    """Geodesic distance on H^d_K.
    d(x,y) = sqrt(K) * arcosh( -<x,y>_L / K )
    x, y : [..., d+1]
    Returns [...] distance scalars.
    """
    if isinstance(K, torch.Tensor):
        K = K.abs().clamp(min=EPS)
    sqrtK = K ** 0.5 if not isinstance(K, torch.Tensor) else K.sqrt()
    inner = lorentz_inner(x, y)
    arg = (-inner / K).clamp(min=CLAMP_MIN)
    return sqrtK * torch.acosh(arg)


def lorentz_linear(x: torch.Tensor, W: torch.nn.Linear,
                   K_in: float | torch.Tensor = 1.0,
                   K_out: float | torch.Tensor = 1.0) -> torch.Tensor:
    """Lorentz linear layer: log_o^{K_in}(x) → W → exp_o^{K_out}(Wv).
    x   : [..., d+1]  on H^d_{K_in}
    W   : nn.Linear(d, d)  (operates on spatial tangent components)
    Returns [..., d+1]  on H^d_{K_out}
    """
    v = logmap0(x, K_in)       # [..., d]
    v = W(v)                   # [..., d]  linear in tangent space
    return expmap0(v, K_out)   # [..., d+1]


def lorentz_frenet_agg(x: torch.Tensor, edge_index: torch.Tensor,
                       att_w: torch.Tensor, num_nodes: int,
                       K: float | torch.Tensor = 1.0) -> torch.Tensor:
    """Fréchet (tangent-space) aggregation on H^d_K.

    Maps neighbors to tangent space at origin, weighted sum, then expmap.
    This is the tangent_mean approach generalised to Lorentz.

    x         : [N, d+1]   node features on H^d_K
    edge_index: [2, E]     (src, dst)
    att_w     : [E]        normalized attention weights (summed per dst)
    num_nodes : int
    Returns   : [N, d+1]  aggregated features on H^d_K
    """
    src, dst = edge_index[0], edge_index[1]
    # Map to tangent space at origin
    v = logmap0(x, K)          # [N, d]
    d = v.size(-1)

    # Weighted sum in tangent space
    agg = torch.zeros(num_nodes, d, device=x.device, dtype=x.dtype)
    weighted = att_w.unsqueeze(-1) * v[src]   # [E, d]
    agg.scatter_add_(0, dst.unsqueeze(-1).expand(-1, d), weighted)

    # Map back to manifold
    return expmap0(agg, K)     # [N, d+1]


def lorentz_dist_attention(x: torch.Tensor, edge_index: torch.Tensor,
                           K: float | torch.Tensor,
                           att_net: torch.nn.Module,
                           num_nodes: int) -> torch.Tensor:
    """Compute edge attention weights using Lorentz distance.

    Score = -dist(x_i, x_j) / temperature  (closer = higher weight)
    Then softmax per destination node.

    x        : [N, d+1]  on H^d_K
    att_net  : nn.Linear(d+1, 1)  optional learnable reweighting
    Returns  : [E] normalized weights
    """
    from torch_geometric.utils import softmax as pyg_softmax
    src, dst = edge_index[0], edge_index[1]
    # Distance-based score (negative → closer nodes get higher score)
    dist = lorentz_distance(x[dst], x[src], K)   # [E]
    # Optional learnable component on top of distance
    tangent_src = logmap0(x[src], K)              # [E, d]
    tangent_dst = logmap0(x[dst], K)              # [E, d]
    learn_score = att_net(torch.cat([tangent_dst, tangent_src], dim=-1)).squeeze(-1)
    score = learn_score - dist                    # combine learned + distance
    return pyg_softmax(score, dst, num_nodes=num_nodes)  # [E] normalized per dst
