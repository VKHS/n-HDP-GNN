"""n-HDP-GNN: community-aware Bayesian clustering for over-smoothing-resilient,
communication-efficient distributed GNNs.

Reference implementation, by Abdolvahab Khalili Sadaghiani, of the article
"n-HDP-GNN" (A. Khalili Sadaghiani and J. Nunez-Yanez, J. Supercomput. 81, 1560
(2025), https://doi.org/10.1007/s11227-025-08017-9).

The numpy modules (communities, nhdp, gating, partition, metrics, splits,
synthetic, tag, plugin) have no PyTorch dependency; the model, training and
distributed modules require PyTorch and PyTorch Geometric.

    from nhdp_gnn import NHDPGate            # the gate as a transform for PyTorch Geometric
    from nhdp_gnn import edge_weights        # the same for numpy arrays or torch tensors
"""

__version__ = "2.1.0"
__all__ = ["NHDPGate", "edge_weights"]


def __getattr__(name):
    """The plug-in is imported when it is first asked for, so that ``import nhdp_gnn`` stays light."""
    if name in __all__:
        from . import plugin

        return getattr(plugin, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
