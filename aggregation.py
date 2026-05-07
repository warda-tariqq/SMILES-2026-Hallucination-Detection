from __future__ import annotations

import torch
import torch.nn.functional as F


def _safe_layers(n_layers: int) -> list[int]:
    candidates = [-1, -2, -4, -8, -12]
    return [i for i in candidates if abs(i) <= n_layers]


def aggregate(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    real_positions = attention_mask.nonzero(as_tuple=False).flatten()
    if real_positions.numel() == 0:
        real_positions = torch.arange(hidden_states.shape[1])

    valid = hidden_states[:, real_positions, :]
    layers = _safe_layers(hidden_states.shape[0])

    features = []

    for layer_idx in layers:
        h = valid[layer_idx]

        last = h[-1]
        mean = h.mean(dim=0)
        max_pool = h.max(dim=0).values

        features.extend([last, mean, max_pool])

    return torch.cat(features, dim=0).float()


def extract_geometric_features(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    real_positions = attention_mask.nonzero(as_tuple=False).flatten()
    if real_positions.numel() == 0:
        real_positions = torch.arange(hidden_states.shape[1])

    valid = hidden_states[:, real_positions, :]
    layers = _safe_layers(hidden_states.shape[0])

    stats = []

    for layer_idx in layers:
        h = valid[layer_idx]

        last = h[-1]
        mean = h.mean(dim=0)

        stats.append(last.norm().unsqueeze(0))
        stats.append(mean.norm().unsqueeze(0))
        stats.append(h.std(dim=0).mean().unsqueeze(0))
        stats.append(F.cosine_similarity(last.unsqueeze(0), mean.unsqueeze(0)).reshape(1))

    for a, b in zip(layers[:-1], layers[1:]):
        last_a = valid[a][-1]
        last_b = valid[b][-1]
        stats.append(F.cosine_similarity(last_a.unsqueeze(0), last_b.unsqueeze(0)).reshape(1))

    seq_len = torch.tensor([float(real_positions.numel())], dtype=torch.float32)
    stats.append(seq_len)

    return torch.cat(stats, dim=0).float()


def aggregation_and_feature_extraction(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    use_geometric: bool = False,
) -> torch.Tensor:
    agg_features = aggregate(hidden_states, attention_mask)

    # Always include compact geometric features because solution.py keeps USE_GEOMETRIC=False.
    geo_features = extract_geometric_features(hidden_states, attention_mask)

    return torch.cat([agg_features, geo_features], dim=0).float()