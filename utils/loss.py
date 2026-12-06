"""Joint CBM losses with original BCE Sum and optional CPO BCE Mean.

Reference: https://github.com/yewsiang/ConceptBottleneck/blob/master/CUB/train.py

Class Loss: class cross-entropy averaged over the batch.
Concept Loss: batch-mean BCE, summed (default) or averaged over concepts.
Joint Loss: Class Loss + attr_loss_weight * Concept Loss.

Concept imbalance weights follow upstream BCE weight, rather than pos_weight.
"""

import torch
from torch import nn
from torch.nn import functional as F

__all__ = ["ClassLoss", "ConceptLoss", "CPOLoss", "JointCBMLoss"]


class ClassLoss(nn.Module):
    """Class classification loss.

    class_logits: raw class logits with shape [B, num_classes].
    class_labels: torch.long class indices with shape [B], ranging from 0 to 199 for CUB.
    Returns a scalar cross-entropy loss averaged over the batch.
    """

    def forward(self, class_logits, class_labels):
        # cross_entropy includes log_softmax; pass logits without applying softmax.
        return F.cross_entropy(class_logits, class_labels)


class ConceptLoss(nn.Module):
    """Binary concept prediction loss, defaulting to the 112 concepts in CUB112.

    concept_logits: a [B, C] tensor or a list of C tensors with shape [B, 1].
    concept_labels: a [B, C] tensor or C tensors of shape [B] from the DataLoader.
    Targets may be binary labels or soft labels in [0, 1].

    concept_weights: optional [C] weights; upstream uses N_negative / N_positive.
    Each weight scales both positive and negative losses for its concept.
    reduction: "sum" sums batch-mean BCE over concepts; "mean" averages all BCE entries.
    """

    def __init__(self, num_concepts=112, concept_weights=None, reduction="sum"):
        super().__init__()

        if num_concepts < 1:
            raise ValueError("num_concepts must be positive")
        if reduction not in ("sum", "mean"):
            raise ValueError('reduction must be "sum" or "mean"')

        self.num_concepts = num_concepts
        self.reduction = reduction

        weights = None
        if concept_weights is not None:
            weights = torch.as_tensor(
                concept_weights,
                dtype=torch.float32,
            )
            # Weights are fixed statistics with no gradients or shared storage with the input.
            weights = weights.detach().clone()

            if weights.shape != (num_concepts,):
                raise ValueError(
                    f"concept_weights must have shape [{num_concepts}]"
                )

            if not torch.isfinite(weights).all() or (weights < 0).any():
                raise ValueError("concept_weights must be finite and nonnegative")

        # Buffers follow device transfers and enter state_dict, but are not trainable parameters.
        self.register_buffer("concept_weights", weights)

    def forward(self, concept_logits, concept_labels):
        # Concatenate C predictions of shape [B, 1] into [B, C], preserving gradients.
        if isinstance(concept_logits, (list, tuple)):
            if len(concept_logits) != self.num_concepts:
                raise ValueError(
                    f"Expected {self.num_concepts} concept logit tensors"
                )

            concept_logits = torch.cat(concept_logits, dim=1)

        if concept_logits.ndim != 2 or concept_logits.shape[1] != self.num_concepts:
            raise ValueError(
                f"concept_logits must have shape [B, {self.num_concepts}]"
            )

        # Stack the original CUB DataLoader labels by concept to match [B, C] predictions.
        if isinstance(concept_labels, (list, tuple)):
            concept_labels = torch.stack(concept_labels, dim=1)

        targets = torch.as_tensor(
            concept_labels,
            device=concept_logits.device,
            dtype=concept_logits.dtype,
        )

        if targets.shape != concept_logits.shape:
            raise ValueError(
                "concept_labels and concept_logits must have the same shape"
            )

        weights = None
        if self.concept_weights is not None:
            weights = self.concept_weights.to(concept_logits)

        # BCEWithLogits handles sigmoid internally; always pass raw concept logits.
        # Sigmoid on the Concepts -> Class path does not change the input to this loss.
        losses = F.binary_cross_entropy_with_logits(
            concept_logits,
            targets,
            weight=weights,
            reduction="none",
        )

        # Original CBM sums batch-mean BCE over concepts; CPO averages all entries.
        if self.reduction == "mean":
            return losses.mean()
        return losses.mean(dim=0).sum()


class CPOLoss(nn.Module):
    """CPO preference loss on raw [B, C] concept logits; mean matches the official default."""

    def __init__(self, num_concepts=112, temperature=1, beta=1, reduction="mean"):
        super().__init__()
        if num_concepts < 1:
            raise ValueError("num_concepts must be positive")
        if reduction not in ("mean", "sum"):
            raise ValueError('reduction must be "mean" or "sum"')
        self.num_concepts = num_concepts
        self.temperature = temperature
        self.beta = beta
        self.reduction = reduction

    @staticmethod
    def _inverse_sigmoid(values):
        # Match the official CPO handling of exact 0 and 1 probabilities.
        values = torch.where(values == 0, values + 1e-6, values)
        values = torch.where(values == 1, values - 1e-6, values)
        return torch.log(values / (1 - values))

    def forward(self, concept_logits, concept_labels):
        if isinstance(concept_logits, (list, tuple)):
            if len(concept_logits) != self.num_concepts:
                raise ValueError(f"Expected {self.num_concepts} concept logit tensors")
            concept_logits = torch.cat(concept_logits, dim=1)
        if concept_logits.ndim != 2 or concept_logits.shape[1] != self.num_concepts:
            raise ValueError(f"concept_logits must have shape [B, {self.num_concepts}]")
        if isinstance(concept_labels, (list, tuple)):
            concept_labels = torch.stack(concept_labels, dim=1)
        targets = torch.as_tensor(concept_labels, device=concept_logits.device, dtype=concept_logits.dtype)
        if targets.shape != concept_logits.shape:
            raise ValueError("concept_labels and concept_logits must have the same shape")

        # JointCBM supplies logits; the official CPO function accepts probabilities.
        c_sem = self._inverse_sigmoid(torch.sigmoid(concept_logits))
        negative_logits = self._inverse_sigmoid(1 - torch.sigmoid(c_sem))
        choices = torch.stack((c_sem, negative_logits), dim=-1)
        sampled_positive = F.gumbel_softmax(choices, tau=self.temperature, hard=True)[:, :, 0]
        sigmoid_probs = torch.sigmoid(c_sem / self.temperature)
        log_positive = torch.log(sigmoid_probs + 1e-8)
        log_negative = torch.log(1 - sigmoid_probs + 1e-8)
        sampled_probs = sampled_positive * log_positive + (1 - sampled_positive) * log_negative
        label_probs = targets * log_positive + (1 - targets) * log_negative
        preference_loss = -torch.log(torch.sigmoid(self.beta * (label_probs - sampled_probs)) + 1e-8)

        if self.reduction == "mean":
            return preference_loss.mean()
        return preference_loss.mean(dim=0).sum()


class JointCBMLoss(nn.Module):
    """Combine class and concept losses with configurable concept reduction.

    attr_loss_weight: concept loss coefficient lambda.
    num_concepts: number of concepts, defaulting to 112 for CUB112.
    concept_weights: per-concept imbalance weights passed to ConceptLoss.
    normalize_loss: divide by 1 + lambda * num_concepts (sum) or 1 + lambda (mean).
    concept_reduction: "sum" (original CBM, default) or "mean"; passed to BCE or CPO.
    concept_loss_type: "bce" (default) or "cpo". CPO does not use concept_weights.

    forward accepts JointCBM outputs [class_logits, *concept_logits].
    By default, returns the scalar total loss for backward.
    return_components=True also returns both component losses for logging.
    Components exclude lambda and total-loss normalization; concept imbalance weights still apply.
    lambda=0 skips concept supervision and reports zero concept loss.
    """

    def __init__(
        self,
        attr_loss_weight=0.01,
        num_concepts=112,
        concept_weights=None,
        normalize_loss=False,
        concept_reduction="sum",
        concept_loss_type="bce",
    ):
        super().__init__()

        if not 0 <= attr_loss_weight < float("inf"):
            raise ValueError("attr_loss_weight must be finite and nonnegative")

        self.attr_loss_weight = attr_loss_weight
        self.normalize_loss = normalize_loss

        self.class_loss = ClassLoss()
        if concept_loss_type == "bce":
            self.concept_loss = ConceptLoss(num_concepts, concept_weights, reduction=concept_reduction)
        elif concept_loss_type == "cpo":
            self.concept_loss = CPOLoss(num_concepts, reduction=concept_reduction)
        else:
            raise ValueError('concept_loss_type must be "bce" or "cpo"')

    def forward(
        self,
        outputs,
        class_labels,
        concept_labels=None,
        return_components=False,
    ):
        # outputs[0] contains class logits; outputs[1:] contains raw concept logits.
        expected_outputs = self.concept_loss.num_concepts + 1
        if not isinstance(outputs, (list, tuple)) or len(outputs) != expected_outputs:
            raise ValueError(
                "Expected JointCBM outputs [class_logits, *concept_logits]"
            )

        class_loss = self.class_loss(outputs[0], class_labels)

        # For lambda=0, skip concept labels and use a zero scalar with matching device and dtype.
        concept_loss = class_loss.new_zeros(())
        if self.attr_loss_weight > 0:
            if concept_labels is None:
                raise ValueError(
                    "concept_labels are required when attr_loss_weight > 0"
                )

            concept_loss = self.concept_loss(outputs[1:], concept_labels)

        loss = class_loss + self.attr_loss_weight * concept_loss

        # Normalize only the training objective; keep raw component values for logging.
        if self.normalize_loss:
            concept_scale = self.concept_loss.num_concepts if self.concept_loss.reduction == "sum" else 1
            normalizer = 1 + self.attr_loss_weight * concept_scale
            loss = loss / normalizer

        if return_components:
            return {
                "loss": loss,
                "class_loss": class_loss,
                "concept_loss": concept_loss,
            }

        return loss
