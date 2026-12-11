"""Train Joint CBM or CEM on the original binary CUB112 annotations.

Reference: https://github.com/yewsiang/ConceptBottleneck/blob/master/CUB/train.py

With a validation split, learning-rate scheduling uses fixed ReduceLROnPlateau
settings. Train+val retraining retains StepLR. Early stopping can monitor loss
or accuracy; best weights always use classification accuracy.
ResNet18 defaults to 224-pixel inputs and has no Inception auxiliary branch. ImageNet
normalization is used for the ResNet backbones by default; --normalization upstream selects the original
dataset.py normalization instead. No test data is used for model selection.
Defaults follow the upstream Joint0.01 seed-1 recipe: SGD, lr=0.001,
weight_decay=0.0004, batch_size=64, and scheduler_step=1000.

Example:
    python train.py --data-dir /path/to/class_attr_data_10 \
        --image-dir /path/to/CUB_200_2011/images --seed 1

Dataset loading, transforms, and imbalance weights are provided by data.dataload.
"""

import argparse
import json
import time
import math
import random
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from data.dataload import find_class_imbalance, load_data,compute_concept_auc

from model.cbm import JointCBM
from model.cem import ConceptEmbeddingModel
from utils.loss import JointCBMLoss
from utils.metric import topk_concept_counts, compute_forward_flops

NUM_CONCEPTS = 112
NUM_CLASSES = 200
MIN_LR = 0.0001
LR_DECAY_SIZE = 0.1


class Logger:
    """Write the same messages to the terminal and log.txt, without closing stdout."""

    def __init__(self, path):
        self.file = Path(path).open("a", encoding="utf-8")

    def write(self, message):
        sys.stdout.write(message)
        sys.stdout.flush()
        self.file.write(message)
        self.file.flush()

    def close(self):
        self.file.close()


def seed_worker(worker_id):
    """Seed Python and NumPy inside workers using PyTorch's worker seed."""
    worker_seed = torch.initial_seed() % (2 ** 32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def build_loaders(args, device):
    """Reuse the existing CUB loader for train/val splits and preprocessing."""
    data_dir = Path(args.data_dir).expanduser().resolve()
    train_path = str(data_dir / "train.pkl")
    val_path = str(data_dir / "val.pkl")

    loader_options = {
        "use_attr": True,
        "no_img": False,
        "batch_size": args.batch_size,
        "image_dir": args.image_dir,
        "resol": args.image_size,
        "normalization": args.normalization,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "worker_init_fn": seed_worker,
    }

    # Upstream --ckpt means retraining on train + val, not resuming a checkpoint.
    training_paths = [train_path, val_path] if args.ckpt else [train_path]
    train_loader = load_data(training_paths, **loader_options)
    if len(train_loader) == 0:
        raise ValueError("Training set must contain at least batch_size samples because drop_last=True")

    val_loader = None
    if not args.ckpt:
        val_loader = load_data([val_path], **loader_options)

    for loader in (train_loader, val_loader):
        if loader is not None:
            if not loader.dataset.data:
                raise ValueError("Annotation files must contain at least one sample")
            if len(loader.dataset.data[0]["attribute_label"]) != NUM_CONCEPTS:
                raise ValueError("Expected preprocessed CUB112 labels with 112 concepts")

    # Even in train+val retraining, upstream computes weights from train.pkl only.
    weights = None
    if args.weighted_loss != "none":
        weights = find_class_imbalance(
            train_path,
            multiple_attr=args.weighted_loss == "multiple",
        )

    return train_loader, val_loader, weights


def build_optimizer(model, args, criterion=None):

    # Original model parameters
    parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    options = {
        "lr": args.lr,
        "weight_decay": args.weight_decay,
    }

    parameter_groups = [
        {"params": parameters}
    ]

    # ILL noise matrix parameters
    if args.concept_loss_type == "ill" and args.attr_loss_weight > 0:

        if criterion is None:
            raise ValueError("ILL requires criterion")

        noise_parameters = [
            parameter
            for parameter in
            criterion.concept_loss.noise_model.parameters()
            if parameter.requires_grad
        ]

        noise_lr = (
            args.lr
            if args.ill_noise_lr is None
            else args.ill_noise_lr
        )

        noise_group = {
            "params": noise_parameters,
            "lr": noise_lr,
            "weight_decay": 0.0,
        }

        if args.optimizer in ("sgd", "rmsprop"):
            noise_group["momentum"] = 0.0

        parameter_groups.append(noise_group)

    # Build optimizer
    if args.optimizer == "adam":
        return torch.optim.Adam(
            parameter_groups, **options
        )

    if args.optimizer == "rmsprop":
        return torch.optim.RMSprop(
            parameter_groups,
            momentum=0.9,
            **options,
        )

    return torch.optim.SGD(
        parameter_groups,
        momentum=0.9,
        **options,
    )


def run_epoch(model, loader, criterion, device, optimizer=None,ill_label_mode="noisy",):
    """Train or validate with sample-weighted means, matching upstream AverageMeter."""
    is_training = optimizer is not None
    model.train(is_training)

    totals = {
        "loss": 0.0,
        "class_loss": 0.0,
        "concept_loss": 0.0,
        "accuracy": 0.0,
        "concept_accuracy": 0.0,
    }
    # ILL loss components
    if criterion.concept_loss_type == "ill":
        totals.update({
            "loss_concept_em": 0.0,
            "loss_annotation": 0.0,
        })
    sample_count = 0

    with torch.set_grad_enabled(is_training):
        for images, class_labels, concept_labels in loader:
            images = images.to(device, non_blocking=True)
            class_labels = class_labels.to(device, non_blocking=True)
            # The existing CUB loader returns one [B] label tensor per concept.
            if isinstance(concept_labels, (list, tuple)):
                concept_labels = torch.stack(concept_labels, dim=1)
            concept_labels = concept_labels.to(
                device=device,
                dtype=torch.float32,
                non_blocking=True,
            )
            # Pass concept labels to CEM only during training.
            if is_training and isinstance(model, ConceptEmbeddingModel):
                outputs = model(images, concepts=concept_labels)
            else:
                outputs= model(images)
            # ILL annotation status
            concept_status = None
            if criterion.concept_loss_type == "ill":
                if not is_training or ill_label_mode == "clean":
                    concept_status = torch.zeros_like(
                        concept_labels,
                        dtype=torch.long,
                    )    
            losses = criterion(
                outputs,
                class_labels,
                concept_labels,
                return_components=True,
                concept_status=concept_status,
            )

            if not torch.isfinite(losses["loss"]):
                raise FloatingPointError("Non-finite Joint CBM loss")

            if is_training:
                optimizer.zero_grad()
                losses["loss"].backward()
                optimizer.step()

            batch_size = images.size(0)
            sample_count += batch_size
            for name in ("loss", "class_loss", "concept_loss","loss_concept_em","loss_annotation"):
                if name in losses:
                    totals[name] += losses[name].detach().item() * batch_size

            # Concept accuracy is diagnostic only; it never contributes to the loss.
            with torch.no_grad():
                class_predictions = outputs[0].topk(1, dim=1).indices[:, 0]
                correct_classes = (class_predictions == class_labels).sum().item()
                concept_logits = torch.cat(outputs[1:], dim=1)
                concept_predictions = concept_logits.sigmoid() >= 0.5
                correct_concepts = (concept_predictions == concept_labels.bool()).sum().item()

            totals["accuracy"] += correct_classes * 100.0
            totals["concept_accuracy"] += correct_concepts * 100.0 / NUM_CONCEPTS

    if sample_count == 0:
        raise ValueError("Cannot evaluate an empty DataLoader")

    return {name: value / sample_count for name, value in totals.items()}

#eval models

@torch.inference_mode()
def evaluate_model(model, loader, device):
    """
    Evaluate dataset-level metrics:
        1. Task Top-1 Accuracy
        2. Concept Top-K Accuracy
        3. Concept Macro AUROC
    """
    model.eval()

    class_correct = 0
    sample_count = 0

    concept_correct = 0
    concept_total = 0

    # Store predictions and labels from all batches.
    all_concept_scores = []
    all_concept_labels = []

    for images, class_labels, concept_labels in loader:

        images = images.to(device, non_blocking=True)

        class_labels = class_labels.to(
            device, non_blocking=True
        )

        if isinstance(concept_labels, (list, tuple)):
            concept_labels = torch.stack(
                concept_labels, dim=1
            )

        concept_labels = concept_labels.to(
            device=device,
            dtype=torch.float32,
            non_blocking=True,
        )

        outputs = model(images)

        if (
            not isinstance(outputs, (list, tuple))
            or len(outputs) != NUM_CONCEPTS + 1
        ):
            raise ValueError(
                f"Expected outputs "
                f"[class_logits, *{NUM_CONCEPTS} concept_logits]"
            )

        class_logits = outputs[0]

        concept_logits = torch.cat(
            outputs[1:], dim=1
        )

        if class_logits.shape != (
            images.size(0), NUM_CLASSES
        ):
            raise ValueError("Invalid class logits shape")

        # 1. Task Top-1 Accuracy
        predictions = class_logits.argmax(dim=1)

        class_correct += int(
            (predictions == class_labels).sum().item()
        )

        sample_count += images.size(0)

        # 2. Concept Top-K Accuracy
        correct, total = topk_concept_counts(
            concept_logits,
            concept_labels,
        )

        concept_correct += correct
        concept_total += total

        # 3. Collect Concept AUROC inputs.
        all_concept_scores.append(
            concept_logits.detach().cpu()
        )

        all_concept_labels.append(
            concept_labels.detach().cpu()
        )

    if sample_count == 0:
        raise ValueError("Cannot evaluate an empty dataset")

    # Concatenate all test batches.
    all_concept_scores = torch.cat(
        all_concept_scores, dim=0
    )

    all_concept_labels = torch.cat(
        all_concept_labels, dim=0
    )

    # Dataset-level macro AUROC.
    concept_auc, valid_concepts = compute_concept_auc(
        all_concept_scores,
        all_concept_labels,
    )

    return {
        "samples": sample_count,

        "class_correct": class_correct,

        "class_accuracy":
            100.0 * class_correct / sample_count,

        "concept_correct": concept_correct,

        "concept_total": concept_total,

        "concept_accuracy":
            100.0 * concept_correct / concept_total
            if concept_total else None,

        "concept_macro_auc": concept_auc,

        "valid_concept_auc": valid_concepts,

        "concept_metric":
            "topk_positive_hits_over_total_positive_labels",

        "accuracy_unit": "percent",

        "auc_unit": "fraction",
    }



def load_best_model(checkpoint_path, args, device):
    """Load either a whole-module checkpoint or a state_dict checkpoint for CBM/CEM."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    if isinstance(checkpoint, torch.nn.Module):
        model = checkpoint
    elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        if args.model == "cem":
            model = ConceptEmbeddingModel(
                backbone=args.backbone,
                pretrained=False,
                n_concepts=NUM_CONCEPTS,
                n_tasks=NUM_CLASSES,
                emb_size=16,
                training_intervention_prob=0.25,
                c2y_layers=None,
                keep_fc=args.keep_fc,
            )
        else:
            model = JointCBM(
                backbone_name=args.backbone,
                pretrained=False,
                num_concepts=NUM_CONCEPTS,
                num_classes=NUM_CLASSES,
                concept_activation=args.concept_activation,
                freeze_backbone=args.freeze_backbone,
                dropout=args.dropout,
                concept_init=args.concept_init,
            )
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    else:
        raise ValueError(f"Unsupported checkpoint format at {checkpoint_path}")

    model = model.to(device)
    model.eval()
    return model


def evaluate_best_checkpoint(best_ckpt_path, args, device, logger):
    """Unconditionally evaluate best_model_<seed>.pth on test.pkl and write to log.txt."""
    if not best_ckpt_path.exists():
        logger.write(f"Skip post-training evaluation: checkpoint not found at {best_ckpt_path}\n")
        return None

    data_dir = Path(args.data_dir).expanduser().resolve()
    test_path = data_dir / "test.pkl"
    if not test_path.exists():
        logger.write(f"Skip post-training evaluation: {test_path} not found\n")
        return None

    image_dir = Path(args.image_dir).expanduser().resolve()
    eval_model = load_best_model(best_ckpt_path, args, device)
    eval_loader = load_data(
        [str(test_path)],
        use_attr=True,
        no_img=False,
        batch_size=args.batch_size,
        image_dir=str(image_dir),
        resol=args.image_size,
        normalization=args.normalization,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    results = evaluate_model(eval_model, eval_loader, device)

    concept_acc_str = (
        "N/A" if results["concept_accuracy"] is None else f"{results['concept_accuracy']:.2f}%"
    )
    
    concept_auc_str = (
    "N/A"
    if results["concept_macro_auc"] is None
    else f"{results['concept_macro_auc'] * 100:.2f}%"
    )
    logger.write(
        "eval:\n"
        f"    sample:{results['samples']}\n"
        f"    Task acc: {results['class_accuracy']:.2f}%\n"
        f"    concept acc: {concept_acc_str}\n"
        f"    Concept AUC: {concept_auc_str}\n"
        f"    Valid concepts: "
        f"{results['valid_concept_auc']}/{NUM_CONCEPTS}\n"
    )

    return results

def update_learning_rate(scheduler, epoch, stop_epoch):
    """Preserve upstream's epoch-indexed StepLR timing on current PyTorch versions."""
    if epoch <= stop_epoch:
        # step(epoch) preserves the original decay boundary; plain step() shifts it.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="The epoch parameter in `scheduler.step\\(\\)` was not necessary.*",
                category=UserWarning,
            )
            scheduler.step(epoch)


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    if args.log_dir is None:
        model_tag = "joint_cbm" if args.model == "cbm" else "cem"
        args.log_dir = str(Path(__file__).parent / "runs" / f"{model_tag}_seed{args.seed}")
    log_dir = Path(args.log_dir).expanduser().resolve()
    log_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, imbalance = build_loaders(args, device)
    if args.model == "cem":
        model = ConceptEmbeddingModel(
            backbone=args.backbone,
            pretrained=args.pretrained,
            n_concepts=NUM_CONCEPTS,
            n_tasks=NUM_CLASSES,
            emb_size=16,
            training_intervention_prob=0.25,
            c2y_layers=None, # Use a linear class head.
            keep_fc=args.keep_fc,
        )
    else:
        model = JointCBM(
            backbone_name=args.backbone,
            pretrained=args.pretrained,
            num_concepts=NUM_CONCEPTS,
            num_classes=NUM_CLASSES,
            concept_activation=args.concept_activation,
            freeze_backbone=args.freeze_backbone,
            dropout=args.dropout,
            concept_init=args.concept_init,
        )
    if args.freeze_backbone:
        for parameter in model.backbone.parameters():
            parameter.requires_grad_(False)
    model = model.to(device)
    # Model parameter statistics
    total_params = sum(
        p.numel() for p in model.parameters()
    )
    trainable_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
    )
    frozen_params = total_params - trainable_params
    criterion = JointCBMLoss(
        attr_loss_weight=args.attr_loss_weight,
        num_concepts=NUM_CONCEPTS,
        concept_weights=imbalance,
        normalize_loss=args.normalize_loss,
        concept_reduction=args.concept_reduction,
        concept_loss_type=args.concept_loss_type,
        ill_init_scale=args.ill_init_scale,
    ).to(device)

    optimizer = build_optimizer(model, args,criterion=criterion,)
    if not args.ckpt:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.1, patience=args.scheduler_patience, min_lr=args.min_lr,
        )
        stop_epoch = None
    else:
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.scheduler_step, gamma=LR_DECAY_SIZE)
        stop_epoch = int(math.log(MIN_LR / args.lr) / math.log(LR_DECAY_SIZE)) * args.scheduler_step

    best_val_epoch = -1
    best_val_acc = 0.0
    best_ckpt_path = log_dir / f"best_model_{args.seed}.pth"
    eval_results = None
    best_stop_epoch = -1
    best_stop_value = math.inf if args.early_stopping_monitor == "loss" else 0.0
    logger = Logger(log_dir / "log.txt")

    try:
        logger.write(str(args) + "\n")
        logger.write(str(imbalance) + "\n")
        logger.write(f"Device: {device}\n")
        # Model complexity statistics
        logger.write(
            f"Total Params: {total_params:,} "
            f"({total_params / 1e6:.4f} M)\n"
            f"Trainable Params: {trainable_params:,} "
            f"({trainable_params / 1e6:.4f} M)\n"
            f"Frozen Params: {frozen_params:,} "
            f"({frozen_params / 1e6:.4f} M)\n"
        )
        if stop_epoch is not None:
            logger.write(f"Stop epoch:  {stop_epoch}\n")
        else:
            logger.write(f"ReduceLROnPlateau:  {args.scheduler_monitor} loss, patience={args.scheduler_patience}, factor=0.1, min_lr={args.min_lr}\n")
        logger.write(f"train data path: {Path(args.data_dir).expanduser().resolve() / 'train.pkl'}\n")
        if args.ckpt:
            logger.write("Retraining on train + val; Val metrics below reuse Train metrics (upstream ckpt mode).\n")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        training_start_time = time.perf_counter()
        with (log_dir / "metrics.jsonl").open("a", encoding="utf-8") as metrics_file:
            for epoch in range(args.epochs):
                # Computer every epoch time
                epoch_start_time = time.perf_counter()
                learning_rate = optimizer.param_groups[0]["lr"]
                train_metrics = run_epoch(model, train_loader, criterion, device, optimizer,ill_label_mode=args.ill_label_mode,)

                if val_loader is not None:
                    val_metrics = run_epoch(model, val_loader, criterion, device)
                else:
                    val_metrics = dict(train_metrics)

                # Stopping and checkpoint selection can monitor different metrics.
                stop_value = val_metrics[args.early_stopping_monitor]
                improved = stop_value < best_stop_value if args.early_stopping_monitor == "loss" else stop_value > best_stop_value
                if improved:
                    best_stop_value, best_stop_epoch = stop_value, epoch

                if val_metrics["accuracy"] > best_val_acc:
                    best_val_epoch = epoch
                    best_val_acc = val_metrics["accuracy"]
                    logger.write("New model best model at epoch %d\n" % epoch)
                    checkpoint = {
                        "model_state_dict": model.state_dict(),
                    }
                    if args.concept_loss_type == "ill":
                        checkpoint["criterion_state_dict"] = (
                            criterion.state_dict()
                        )
                    # Save the weights with the best classification accuracy.
                    torch.save(
                        checkpoint,
                        log_dir / f"best_model_{args.seed}.pth",
                    )
                    
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                epoch_time = time.perf_counter() - epoch_start_time
                
                logger.write(
                    "Epoch [%d]:\tTrain loss: %.4f\tTrain accuracy: %.4f\t"
                    "Val loss: %.4f\tVal acc: %.4f\tBest val epoch: %d\n"
                    % (
                        epoch,
                        train_metrics["loss"],
                        train_metrics["accuracy"],
                        val_metrics["loss"],
                        val_metrics["accuracy"],
                        best_val_epoch,
                    )
                )

                logger.write(
                    "Train class loss: %.4f\tTrain concept loss: %.4f\tTrain concept acc: %.4f\t"
                    "Val class loss: %.4f\tVal concept loss: %.4f\tVal concept acc: %.4f\n"
                    % (
                        train_metrics["class_loss"],
                        train_metrics["concept_loss"],
                        train_metrics["concept_accuracy"],
                        val_metrics["class_loss"],
                        val_metrics["concept_loss"],
                        val_metrics["concept_accuracy"],
                    )
                )
                if args.concept_loss_type == "ill":

                    with torch.no_grad():
                        T = criterion.concept_loss.noise_model()

                        noise_rate_01 = T[:, 0, 1].mean().item()
                        noise_rate_10 = T[:, 1, 0].mean().item()

                    train_metrics["noise_rate_01"] = noise_rate_01
                    train_metrics["noise_rate_10"] = noise_rate_10

                    if len(optimizer.param_groups) > 1:
                        train_metrics["noise_lr"] = (
                            optimizer.param_groups[1]["lr"]
                        )

                    logger.write(
                        f"ILL Concept EM Loss: "
                        f"{train_metrics['loss_concept_em']:.6f}\t"
                        f"Annotation EM Loss: "
                        f"{train_metrics['loss_annotation']:.6f}\t"
                        f"Noise 0->1: {noise_rate_01:.6f}\t"
                        f"Noise 1->0: {noise_rate_10:.6f}\n"
                    )
                # Print epoch time for all methods
                logger.write(f"Time: {epoch_time:.2f}s\n")
                if not args.ckpt:
                    monitor_loss = (
                        train_metrics["loss"]
                        if args.scheduler_monitor == "train"
                        else val_metrics["loss"]
                    )
                    scheduler.step(monitor_loss)
                else:
                    update_learning_rate(scheduler, epoch, stop_epoch)

                if epoch % 10 == 0:
                    logger.write(f"Current lr: {[group['lr'] for group in optimizer.param_groups]}\n")

                metrics_file.write(json.dumps({
                    "epoch": epoch,
                    "epoch_time": epoch_time, 
                    "lr": learning_rate,
                    "lr_after_step": optimizer.param_groups[0]["lr"],
                    "train": train_metrics,
                    "val": val_metrics,
                    "validation_is_training": bool(args.ckpt),
                    "best_val_epoch": best_val_epoch,
                    "best_val_accuracy": best_val_acc,
                    "early_stopping_monitor": args.early_stopping_monitor,
                    "best_early_stopping_epoch": best_stop_epoch,
                    "best_early_stopping_value": best_stop_value,
                }) + "\n")
                metrics_file.flush()


                if epoch - best_stop_epoch >= args.early_stopping_patience:
                    logger.write(f"Early stopping because val {args.early_stopping_monitor} has not improved\n")
                    break
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        total_training_time = (
            time.perf_counter() - training_start_time
        )

        logger.write(
            f"\nTotal training time: {total_training_time:.2f}s\n"
        )
        # Peak GPU memory during training and validation
        if device.type == "cuda":
            peak_memory = (
                torch.cuda.max_memory_allocated(device)
                / 1024**2
            )

            logger.write(
                f"Peak GPU Memory: {peak_memory:.2f} MiB\n"
            )

        # Model forward FLOPs
        forward_flops = compute_forward_flops(
            model,
            args.image_size,
            device,
        )

        logger.write(
            f"Forward FLOPs: {forward_flops / 1e9:.4f} G\n"
        )

        del model, optimizer, scheduler
        if device.type == "cuda":
            torch.cuda.empty_cache()
        eval_results = evaluate_best_checkpoint(best_ckpt_path, args, device, logger)
    finally:
        logger.close()

    return {"best_val_epoch": best_val_epoch, 
            "best_val_accuracy": best_val_acc,
            "eval_results": eval_results,
            }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--data-dir", "-data_dir", required=True, help="Directory containing CUB112 train.pkl and val.pkl")
    parser.add_argument("--image-dir", "-image_dir", required=True, help="Root of CUB_200_2011/images")
    parser.add_argument("--log-dir", "-log_dir", default=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--model", choices=["cbm", "cem"], default="cbm")
    parser.add_argument("--backbone", choices=["resnet18", "resnet18_ptcv_cub", "resnet34", "resnet50"], default="resnet18")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--keep-fc",action="store_true",help="Keep the original ImageNet FC layer for CEM")
    parser.add_argument("--concept-activation", choices=["none", "sigmoid"], default="none")
    parser.add_argument("--dropout", type=float, default=0.5, help="CBM feature dropout probability")
    parser.add_argument("--concept-init", choices=["default", "trunc_normal"], default="trunc_normal", help="CBM concept head initialization")
    parser.add_argument("--epochs", "-e", type=int, default=1000)
    parser.add_argument("--early-stopping-patience", type=int, default=100)
    parser.add_argument("--early-stopping-monitor", choices=["accuracy", "loss"], default="accuracy")
    parser.add_argument("--batch-size", "-b", type=int, default=64)
    parser.add_argument("--image-size", type=int, default=224, help="Square input crop size (default: 224)")
    parser.add_argument("--optimizer", "-optimizer", type=str.lower, choices=["sgd", "adam", "rmsprop"], default="sgd")
    parser.add_argument("--lr", "-lr", type=float, default=0.001)
    parser.add_argument("--min-lr", type=float, default=1e-4)
    parser.add_argument("--scheduler-monitor",choices=["train", "val"],default="val",help="Loss monitored by ReduceLROnPlateau")
    parser.add_argument("--scheduler-patience",type=int,default=20,help="Patience for ReduceLROnPlateau")
    parser.add_argument("--weight-decay", "-weight_decay", type=float, default=0.0004)
    parser.add_argument("--scheduler-step", "-scheduler_step", type=int, default=1000, help="StepLR interval for --ckpt 1 only")
    parser.add_argument("--attr-loss-weight", "-attr_loss_weight", type=float, default=0.01)
    parser.add_argument("--concept-reduction", choices=["sum", "mean"], default="sum")
    parser.add_argument("--concept-loss-type", choices=["bce", "cpo", "ill"], default="bce")
    parser.add_argument("--ill-init-scale",type=float, default=2.0,)
    parser.add_argument("--ill-noise-lr",type=float,default=None,)
    parser.add_argument("--ill-label-mode", choices=["noisy", "clean"], default="noisy",)
    parser.add_argument("--weighted-loss", "-weighted_loss", choices=["multiple", "single", "none"], default="multiple")
    parser.add_argument("--normalize-loss", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--normalization", choices=["imagenet", "upstream"], default="imagenet")
    parser.add_argument("--ckpt", "-ckpt", type=int, choices=[0, 1], default=0, help="1: retrain on train+val, as upstream; not checkpoint resume")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")

    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1 or args.scheduler_step < 1:
        parser.error("epochs, batch-size, and scheduler-step must be positive")
    if args.image_size < 1:
        parser.error("image-size must be positive")
    if not 0 < args.lr < float("inf"):
        parser.error("lr must be finite and positive")
    if not 0 <= args.weight_decay < float("inf"):
        parser.error("weight-decay must be finite and nonnegative")
    if not 0 <= args.attr_loss_weight < float("inf"):
        parser.error("attr-loss-weight must be finite and nonnegative")
    if not 0 <= args.dropout <= 1:
        parser.error("dropout must be in [0, 1]")
    if args.num_workers < 0:
        parser.error("num-workers must be nonnegative")
    if args.early_stopping_patience < 1:
        parser.error("early-stopping-patience must be positive")
    if args.scheduler_patience < 0:
        parser.error("scheduler-patience must be nonnegative")
    if not 0 <= args.min_lr <= args.lr:
        parser.error("min-lr must be in [0, lr]")
    if args.ckpt and args.early_stopping_monitor == "loss":
        parser.error("validation-loss early stopping requires --ckpt 0")
    if args.concept_loss_type == "ill":
        if args.weighted_loss != "none":
            parser.error("ILL currently requires --weighted-loss none")
        if not 0 < args.ill_init_scale < float("inf"):
            parser.error("ill-init-scale must be finite and positive")
        if args.ill_noise_lr is not None:
            if not 0 < args.ill_noise_lr < float("inf"):
                parser.error("ill-noise-lr must be finite and positive")
            if args.min_lr > args.ill_noise_lr:
                parser.error("min-lr must not exceed ill-noise-lr")
    return args


if __name__ == "__main__":
    train(parse_args())
