"""Metrics for local concept features under noisy attribute supervision.

Each call evaluates one concept. Pass [N, D] features pooled from the *same*
anatomical region and binary clean labels; evaluate noise levels on the same
held-out images. These metrics are our evaluation design, not copied formulas.

Related source code:
  LoCE (local concept distributions and retrieval):
  https://github.com/continental/local-concept-embeddings
  ProtoCBM (concept localization/trustworthiness):
  https://github.com/hqhQAQ/ProtoCBM
  scikit-learn (ranking reference; AP@K here has a defined cutoff):
  https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/metrics/_ranking.py
"""

import torch
import torch.nn.functional as F
from torch.profiler import profile, ProfilerActivity

def compute_forward_flops(model, image_size, device):
    was_training = model.training
    model.eval()

    dummy_input = torch.randn(
        1, 3, image_size, image_size,
        device=device
    )

    try:
        with torch.inference_mode():
            with profile(
                activities=[ProfilerActivity.CPU],
                record_shapes=True,
                with_flops=True,
            ) as prof:
                model(dummy_input)

        flops = sum(
            event.flops or 0
            for event in prof.key_averages()
        )

        return flops

    finally:
        model.train(was_training)

# compute concept acc
def topk_concept_counts(concept_scores, concept_labels):
    """Count Top-K positive concept hits and ground-truth positive concepts."""
    if concept_scores.ndim != 2:
        raise ValueError(
            f"concept_scores must be [B, C], got {tuple(concept_scores.shape)}"
        )
    if concept_scores.shape != concept_labels.shape:
        raise ValueError(
            f"Shape mismatch: {tuple(concept_scores.shape)} vs {tuple(concept_labels.shape)}"
        )

    positive_labels = concept_labels > 0.5
    correct_count = 0
    total_count = 0

    for sample_scores, sample_labels in zip(concept_scores, positive_labels):
        k = int(sample_labels.sum().item())
        if k == 0:
            continue

        topk_indices = torch.topk(sample_scores, k=k, dim=-1).indices
        correct_count += int(sample_labels[topk_indices].sum().item())
        total_count += k

    return correct_count, total_count


