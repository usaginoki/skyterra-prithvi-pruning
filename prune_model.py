import os
import sys
import time
import json
import numpy as np
import torch
import torch.nn.utils.prune as prune
from dotenv import load_dotenv
from pathlib import Path

import terratorch
from terratorch.datamodules import MultiTemporalCropClassificationDataModule
from terratorch.tasks import SemanticSegmentationTask
from terratorch.datasets.transforms import FlattenTemporalIntoChannels, UnflattenTemporalFromChannels

import albumentations
from albumentations.pytorch import ToTensorV2

import lightning.pytorch as pl
from huggingface_hub import snapshot_download


# Load environment variables
load_dotenv('.env.prune')

# Defining variables from environment
DATASET_PATH = os.getenv('DATASET_PATH', './data')
REPO_ID = os.getenv('REPO_ID', 'ibm-nasa-geospatial/multi-temporal-crop-classification')
CACHE_DIR = os.getenv('CACHE_DIR', './cache')
CHECKPOINT_PATH = os.getenv('CHECKPOINT_PATH')
PRUNING_OUT_DIR = os.getenv('PRUNING_OUT_DIR', './pruning/results')

# Model parameters
BANDS_STR = os.getenv('BANDS', 'BLUE,GREEN,RED,NIR_NARROW,SWIR_1,SWIR_2')
BANDS = [band.strip() for band in BANDS_STR.split(',')]
NUM_FRAMES = int(os.getenv('NUM_FRAMES', '3'))

# Class weights
CLASS_WEIGHTS_STR = os.getenv('CLASS_WEIGHTS')
CLASS_WEIGHTS = [float(w.strip()) for w in CLASS_WEIGHTS_STR.split(',')]

# Model configuration
BACKBONE = os.getenv('BACKBONE', 'prithvi_eo_v2_300_tl')
BACKBONE_PRETRAINED = os.getenv('BACKBONE_PRETRAINED', 'True').lower() == 'true'
BACKBONE_COORDS_ENCODING_STR = os.getenv('BACKBONE_COORDS_ENCODING', 'time,location')
BACKBONE_COORDS_ENCODING = [enc.strip() for enc in BACKBONE_COORDS_ENCODING_STR.split(',')]

DECODER = os.getenv('DECODER', 'UperNetDecoder')
DECODER_CHANNELS = int(os.getenv('DECODER_CHANNELS', '256'))
DECODER_SCALE_MODULES = os.getenv('DECODER_SCALE_MODULES', 'True').lower() == 'true'

NECK_INDICES_STR = os.getenv('NECK_INDICES', '5,11,17,23')
NECK_INDICES = [int(idx.strip()) for idx in NECK_INDICES_STR.split(',')]

HEAD_DROPOUT = float(os.getenv('HEAD_DROPOUT', '0.1'))

# Pruning parameters
PRUNING_AMOUNT = float(os.getenv('PRUNING_AMOUNT', '0.3'))
BATCH_SIZE = int(os.getenv('BATCH_SIZE', '16'))
NUM_WORKERS = int(os.getenv('NUM_WORKERS', '7'))
SEED = int(os.getenv('SEED', '0'))

# Create output directory
os.makedirs(PRUNING_OUT_DIR, exist_ok=True)

print("="*80)
print("MODEL PRUNING PIPELINE")
print("="*80)
print(f"Checkpoint: {CHECKPOINT_PATH}")
print(f"Pruning amount: {PRUNING_AMOUNT*100}%")
print(f"Output directory: {PRUNING_OUT_DIR}")
print("="*80)


def get_model_size(model):
    """Calculate model size in MB"""
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()

    size_mb = (param_size + buffer_size) / 1024**2
    return size_mb


def count_parameters(model):
    """Count total and trainable parameters"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def count_nonzero_parameters(model):
    """Count non-zero parameters (active weights)"""
    nonzero_params = 0
    for param in model.parameters():
        nonzero_params += torch.count_nonzero(param).item()
    return nonzero_params


def apply_global_magnitude_pruning(model, amount=0.3):
    """Apply global magnitude-based pruning to model"""
    print(f"\nApplying global L1 unstructured pruning with amount={amount}")

    # Collect all parameters to prune (Linear and Conv layers)
    parameters_to_prune = []

    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv2d, torch.nn.Conv1d)):
            parameters_to_prune.append((module, 'weight'))
            # Also prune bias if it exists
            if hasattr(module, 'bias') and module.bias is not None:
                parameters_to_prune.append((module, 'bias'))

    print(f"Found {len(parameters_to_prune)} parameter tensors to prune")

    # Apply global pruning
    prune.global_unstructured(
        parameters_to_prune,
        pruning_method=prune.L1Unstructured,
        amount=amount,
    )

    return model


def make_pruning_permanent(model):
    """Remove pruning reparameterization and make pruning permanent"""
    print("\nMaking pruning permanent (removing reparameterization)")

    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv2d, torch.nn.Conv1d)):
            if prune.is_pruned(module):
                prune.remove(module, 'weight')
            if hasattr(module, 'bias') and module.bias is not None:
                try:
                    prune.remove(module, 'bias')
                except:
                    pass  # bias might not be pruned

    return model


def evaluate_model(model, data_module, device='cuda'):
    """Evaluate model on test set"""
    print("\nEvaluating model...")

    model.eval()
    model = model.to(device)

    trainer = pl.Trainer(
        accelerator="auto",
        devices=1,
        logger=False,
        enable_checkpointing=False,
    )

    # Test the model
    test_results = trainer.test(model, datamodule=data_module, verbose=False)

    return test_results[0] if test_results else {}


def save_checkpoint(model, path):
    """Save model checkpoint"""
    print(f"\nSaving checkpoint to {path}")
    torch.save({
        'state_dict': model.state_dict(),
        'model_args': model.hparams.get('model_args', {}),
    }, path)


# Download dataset if needed
print("\nDownloading dataset...")
_ = snapshot_download(repo_id=REPO_ID, repo_type="dataset", cache_dir=CACHE_DIR, local_dir=DATASET_PATH)

# Set up data module
print("\nSetting up data module...")
pl.seed_everything(SEED)

train_transforms = [
    terratorch.datasets.transforms.FlattenTemporalIntoChannels(),
    albumentations.Flip(),
    albumentations.pytorch.transforms.ToTensorV2(),
    terratorch.datasets.transforms.UnflattenTemporalFromChannels(n_timesteps=NUM_FRAMES),
]

data_module = MultiTemporalCropClassificationDataModule(
    batch_size=BATCH_SIZE,
    data_root=DATASET_PATH,
    train_transform=train_transforms,
    reduce_zero_label=True,
    expand_temporal_dimension=True,
    num_workers=NUM_WORKERS,
    use_metadata=True,
)

# Load original model from checkpoint
print(f"\nLoading original model from checkpoint...")
print(f"Checkpoint path: {CHECKPOINT_PATH}")

backbone_args = dict(
    backbone_pretrained=False,  # Use checkpoint weights
    backbone=BACKBONE,
    backbone_coords_encoding=BACKBONE_COORDS_ENCODING,
    backbone_bands=BANDS,
    backbone_num_frames=NUM_FRAMES,
)

decoder_args = dict(
    decoder=DECODER,
    decoder_channels=DECODER_CHANNELS,
    decoder_scale_modules=DECODER_SCALE_MODULES,
)

necks = [
    dict(
        name="SelectIndices",
        indices=NECK_INDICES,
    ),
    dict(
        name="ReshapeTokensToImage",
        effective_time_dim=NUM_FRAMES,
    )
]

model_args = dict(
    **backbone_args,
    **decoder_args,
    num_classes=len(CLASS_WEIGHTS),
    head_dropout=HEAD_DROPOUT,
    necks=necks,
    rescale=True,
)

# Load model from checkpoint
original_model = SemanticSegmentationTask.load_from_checkpoint(
    CHECKPOINT_PATH,
    model_args=model_args,
    class_weights=CLASS_WEIGHTS,
    loss="ce",
    ignore_index=-1,
    freeze_backbone=False,
    freeze_decoder=False,
    model_factory="EncoderDecoderFactory",
)

print("Original model loaded successfully!")

# Analyze original model
print("\n" + "="*80)
print("ORIGINAL MODEL ANALYSIS")
print("="*80)

original_size = get_model_size(original_model)
original_total_params, original_trainable_params = count_parameters(original_model)
original_nonzero_params = count_nonzero_parameters(original_model)

print(f"Model size: {original_size:.2f} MB")
print(f"Total parameters: {original_total_params:,}")
print(f"Trainable parameters: {original_trainable_params:,}")
print(f"Non-zero parameters: {original_nonzero_params:,}")

# Evaluate original model
print("\nEvaluating original model on test set...")
start_time = time.time()
original_metrics = evaluate_model(original_model, data_module)
original_inference_time = time.time() - start_time

print(f"Test metrics: {original_metrics}")
print(f"Inference time: {original_inference_time:.2f}s")

# Apply pruning
print("\n" + "="*80)
print("APPLYING PRUNING")
print("="*80)

# Create a copy for pruning
pruned_model = SemanticSegmentationTask.load_from_checkpoint(
    CHECKPOINT_PATH,
    model_args=model_args,
    class_weights=CLASS_WEIGHTS,
    loss="ce",
    ignore_index=-1,
    freeze_backbone=False,
    freeze_decoder=False,
    model_factory="EncoderDecoderFactory",
)

# Apply pruning
pruned_model = apply_global_magnitude_pruning(pruned_model, amount=PRUNING_AMOUNT)

# Check sparsity after pruning
pruned_nonzero_params = count_nonzero_parameters(pruned_model)
sparsity = 1.0 - (pruned_nonzero_params / original_total_params)
print(f"\nSparsity achieved: {sparsity*100:.2f}%")
print(f"Non-zero parameters after pruning: {pruned_nonzero_params:,}")

# Make pruning permanent
pruned_model = make_pruning_permanent(pruned_model)

# Analyze pruned model
print("\n" + "="*80)
print("PRUNED MODEL ANALYSIS")
print("="*80)

pruned_size = get_model_size(pruned_model)
pruned_total_params, pruned_trainable_params = count_parameters(pruned_model)
pruned_nonzero_params = count_nonzero_parameters(pruned_model)

print(f"Model size: {pruned_size:.2f} MB")
print(f"Total parameters: {pruned_total_params:,}")
print(f"Trainable parameters: {pruned_trainable_params:,}")
print(f"Non-zero parameters: {pruned_nonzero_params:,}")

# Evaluate pruned model
print("\nEvaluating pruned model on test set...")
start_time = time.time()
pruned_metrics = evaluate_model(pruned_model, data_module)
pruned_inference_time = time.time() - start_time

print(f"Test metrics: {pruned_metrics}")
print(f"Inference time: {pruned_inference_time:.2f}s")

# Save pruned model
pruned_checkpoint_path = os.path.join(PRUNING_OUT_DIR, 'pruned_model.ckpt')
save_checkpoint(pruned_model, pruned_checkpoint_path)

# Comparison report
print("\n" + "="*80)
print("COMPARISON REPORT")
print("="*80)

size_reduction = ((original_size - pruned_size) / original_size) * 100
param_reduction = ((original_nonzero_params - pruned_nonzero_params) / original_nonzero_params) * 100

print(f"\nModel Size:")
print(f"  Original: {original_size:.2f} MB")
print(f"  Pruned: {pruned_size:.2f} MB")
print(f"  Reduction: {size_reduction:.2f}%")

print(f"\nActive Parameters:")
print(f"  Original: {original_nonzero_params:,}")
print(f"  Pruned: {pruned_nonzero_params:,}")
print(f"  Reduction: {param_reduction:.2f}%")

print(f"\nInference Time:")
print(f"  Original: {original_inference_time:.2f}s")
print(f"  Pruned: {pruned_inference_time:.2f}s")
time_diff = ((pruned_inference_time - original_inference_time) / original_inference_time) * 100
print(f"  Difference: {time_diff:+.2f}%")

print(f"\nPerformance Metrics:")
for key in original_metrics.keys():
    if key in pruned_metrics:
        orig_val = original_metrics[key]
        pruned_val = pruned_metrics[key]
        diff = pruned_val - orig_val
        diff_pct = (diff / orig_val) * 100 if orig_val != 0 else 0
        print(f"  {key}:")
        print(f"    Original: {orig_val:.6f}")
        print(f"    Pruned: {pruned_val:.6f}")
        print(f"    Difference: {diff:+.6f} ({diff_pct:+.2f}%)")

# Save comparison report
report = {
    'pruning_amount': PRUNING_AMOUNT,
    'original_model': {
        'size_mb': float(original_size),
        'total_params': int(original_total_params),
        'nonzero_params': int(original_nonzero_params),
        'inference_time': float(original_inference_time),
        'metrics': {k: float(v) if isinstance(v, (int, float, np.number)) else v
                   for k, v in original_metrics.items()},
    },
    'pruned_model': {
        'size_mb': float(pruned_size),
        'total_params': int(pruned_total_params),
        'nonzero_params': int(pruned_nonzero_params),
        'sparsity': float(sparsity),
        'inference_time': float(pruned_inference_time),
        'metrics': {k: float(v) if isinstance(v, (int, float, np.number)) else v
                   for k, v in pruned_metrics.items()},
    },
    'comparison': {
        'size_reduction_pct': float(size_reduction),
        'param_reduction_pct': float(param_reduction),
        'inference_time_diff_pct': float(time_diff),
    }
}

report_path = os.path.join(PRUNING_OUT_DIR, 'pruning_report.json')
with open(report_path, 'w') as f:
    json.dump(report, f, indent=2)

print(f"\nDetailed report saved to: {report_path}")
print(f"Pruned checkpoint saved to: {pruned_checkpoint_path}")

print("\n" + "="*80)
print("PRUNING PIPELINE COMPLETED")
print("="*80)
