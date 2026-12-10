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

__all__ = ["ClassLoss", "ConceptLoss", "CPOLoss", "JointCBMLoss", "ConceptNoiseMatrixLayer", "ILLConceptLoss",]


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
        ill_init_scale=2.0,
    ):
        super().__init__()

        if not 0 <= attr_loss_weight < float("inf"):
            raise ValueError("attr_loss_weight must be finite and nonnegative")

        self.attr_loss_weight = attr_loss_weight
        self.normalize_loss = normalize_loss
        self.concept_loss_type = concept_loss_type

        self.class_loss = ClassLoss()
        if concept_loss_type == "bce":
            self.concept_loss = ConceptLoss(num_concepts, concept_weights, reduction=concept_reduction)
        elif concept_loss_type == "cpo":
            self.concept_loss = CPOLoss(num_concepts, reduction=concept_reduction)
        elif concept_loss_type == "ill":
            self.concept_loss = ILLConceptLoss(
                num_concepts=num_concepts,
                reduction=concept_reduction,
                init_scale=ill_init_scale,
            )
        else:
            raise ValueError('concept_loss_type must be "bce", "cpo" or "ill"')

    def forward(
        self,
        outputs,
        class_labels,
        concept_labels=None,
        return_components=False,
        concept_status=None,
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
        ill_details = {}
        if self.attr_loss_weight > 0:
            if concept_labels is None:
                raise ValueError(
                    "concept_labels are required when attr_loss_weight > 0"
                )
            if self.concept_loss_type == "ill":
                ill_details = self.concept_loss(
                     outputs[1:],
                     concept_labels,
                     concept_status=concept_status,
                     return_details=True,
                )
                concept_loss = ill_details["loss"]
            else:
                concept_loss = self.concept_loss(outputs[1:], concept_labels)

        loss = class_loss + self.attr_loss_weight * concept_loss

        # Normalize only the training objective; keep raw component values for logging.
        if self.normalize_loss:
            concept_scale = self.concept_loss.num_concepts if self.concept_loss.reduction == "sum" else 1
            normalizer = 1 + self.attr_loss_weight * concept_scale
            loss = loss / normalizer

        if return_components:
            results = {
                "loss": loss,
                "class_loss": class_loss,
                "concept_loss": concept_loss,
            }
            if self.concept_loss_type == "ill":
                results.update({
                    "loss_concept_em": ill_details.get(
                        "loss_concept_em", concept_loss
                    ),
                    "loss_annotation": ill_details.get(
                        "loss_annotation", concept_loss
                    ),
                })
            return results

        return loss

class ConceptNoiseMatrixLayer(nn.Module):
    """
    Learnable concept-wise binary noise transition.

    T[m, a, b] = P(c_obs_m=b | c_true_m=a)

    Shape: [M, 2, 2]
    """

    def __init__(self, num_concepts=112, init_scale=2.0):
        super().__init__()

        if num_concepts < 1:
            raise ValueError("num_concepts must be positive")

        if not 0 < init_scale < float("inf"):
            raise ValueError("init_scale must be finite and positive")

        self.num_concepts = num_concepts

        init_logits = (
            torch.eye(2)
            .unsqueeze(0)
            .repeat(num_concepts, 1, 1)
            * init_scale
        )

        self.logits = nn.Parameter(init_logits)

    def log_probs(self):
        return F.log_softmax(self.logits, dim=-1)

    def forward(self):
        return self.log_probs().exp()


class ILLConceptLoss(nn.Module):
    """
    Single-view Imprecise Concept Label Learning.

    Concept Loss:
        BCE between concept predictions and posterior targets.

    Annotation Loss:
        Expected negative log-likelihood of the noise matrix.

    concept_status:
        0: trusted clean label
        1: potentially noisy label
        2: missing label
    """

    def __init__(
        self,
        num_concepts=112,
        reduction="mean",
        init_scale=2.0,
    ):
        super().__init__()

        if num_concepts < 1:
            raise ValueError("num_concepts must be positive")

        if reduction not in ("sum", "mean"):
            raise ValueError(
                'reduction must be "sum" or "mean"'
            )

        self.num_concepts = num_concepts
        self.reduction = reduction

        self.noise_model = ConceptNoiseMatrixLayer(
            num_concepts=num_concepts,
            init_scale=init_scale,
        )

    def _reduce(self, losses):
        if self.reduction == "mean":
            return losses.mean()

        return losses.mean(dim=0).sum()

    def forward(
        self,
        concept_logits,
        concept_labels,
        concept_status=None,
        return_details=False,
    ):
        # ==========================================
        # 1. Prepare concept logits and labels
        # ==========================================

        if isinstance(concept_logits, (list, tuple)):
            concept_logits = torch.cat(
                concept_logits, dim=1
            )

        if isinstance(concept_labels, (list, tuple)):
            concept_labels = torch.stack(
                concept_labels, dim=1
            )

        z = concept_logits.float()

        targets = torch.as_tensor(
            concept_labels,
            device=z.device,
            dtype=z.dtype,
        )

        if z.ndim != 2 or z.shape[1] != self.num_concepts:
            raise ValueError("Invalid concept logits shape")

        if targets.shape != z.shape:
            raise ValueError("Invalid concept labels shape")

        # ==========================================
        # 2. Prepare annotation status
        # ==========================================

        if concept_status is None:
            # By default, all observed labels
            # are regarded as potentially noisy.
            status = torch.ones_like(
                targets,
                dtype=torch.long,
            )

            status[targets == -1] = 2

        else:
            status = torch.as_tensor(
                concept_status,
                device=z.device,
            )

        if status.shape != targets.shape:
            raise ValueError("Invalid concept_status shape")

        mask_clean = status == 0
        mask_noisy = status == 1
        mask_missing = status == 2

        if not (mask_clean | mask_noisy | mask_missing).all():
            raise ValueError("Invalid concept status")

        mask_observed = mask_clean | mask_noisy

        # Replace missing labels with placeholders.
        targets = torch.where(
            mask_missing,
            torch.zeros_like(targets),
            targets,
        )

        if not ((targets == 0) | (targets == 1)).all():
            raise ValueError("Expected binary concept labels")

        # ==========================================
        # 3. Obtain noise transition probabilities
        # ==========================================

        log_T = self.noise_model.log_probs()

        # a = P(c_obs | c_true=1)
        log_a = torch.where(
            targets == 1,
            log_T[:, 1, 1],
            log_T[:, 1, 0],
        )

        # b = P(c_obs | c_true=0)
        log_b = torch.where(
            targets == 1,
            log_T[:, 0, 1],
            log_T[:, 0, 0],
        )

        # ==========================================
        # 4. E-Step: posterior estimation
        # ==========================================

        with torch.no_grad():

            p = torch.sigmoid(z)

            q_noisy = torch.sigmoid(
                z + log_a - log_b
            )

            q = torch.where(
                mask_clean,
                targets,
                torch.where(
                    mask_noisy,
                    q_noisy,
                    p,
                ),
            )

        # ==========================================
        # 5. M-Step: Concept EM Loss
        # ==========================================

        concept_elem = F.binary_cross_entropy_with_logits(
            z,
            q,
            reduction="none",
        )

        loss_concept = self._reduce(
            concept_elem * mask_observed
        )

        # ==========================================
        # 6. M-Step: Annotation EM Loss
        # ==========================================

        annotation_elem = -(
            q * log_a
            + (1.0 - q) * log_b
        )

        loss_annotation = self._reduce(
            annotation_elem * mask_noisy
        )

        # ==========================================
        # 7. Total ILL Concept Loss
        # ==========================================

        loss = loss_concept + loss_annotation

        if return_details:
            return {
                "loss": loss,
                "loss_concept_em": loss_concept,
                "loss_annotation": loss_annotation,
                "posterior": q,
                "noise_matrix": log_T.detach().exp(),
            }

        return loss
