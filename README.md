# Model Pruning

This directory contains scripts for pruning the trained crop classification model to reduce its size while maintaining performance.

## Overview

Model pruning removes less important weights from the neural network, creating a sparse model that:
- Reduces model size
- Potentially speeds up inference
- Maintains most of the original accuracy

## Files

- `prune_model.py` - Main pruning script
- `.env.prune` - Configuration file for pruning parameters
- `results/` - Output directory for pruned models and reports

## How It Works

The pruning script:

1. Loads the trained checkpoint from `module_classify/multicrop_example/multicrop_example/checkpoints/`
2. Evaluates the original model on the test set
3. Applies global L1 magnitude-based pruning
   - Removes weights with smallest absolute values
   - Prunes across all Linear and Conv layers globally
4. Evaluates the pruned model on the test set
5. Compares performance and size metrics
6. Saves the pruned model and a detailed comparison report

## Configuration

Edit `.env.prune` to configure:

- `CHECKPOINT_PATH` - Path to the trained model checkpoint
- `PRUNING_AMOUNT` - Fraction of weights to prune (default: 0.3 = 30%)
- `DATASET_PATH` - Path to the dataset
- Other model parameters (must match training configuration)

## Usage

1. Activate the virtual environment:
```bash
source ~/.pyenv/versions/nasa-2/bin/activate
```

2. Navigate to the pruning directory:
```bash
cd pruning
```

3. Run the pruning script:
```bash
python prune_model.py
```

## Output

The script generates:

1. `results/pruned_model.ckpt` - Pruned model checkpoint
2. `results/pruning_report.json` - Detailed comparison report including:
   - Model sizes (original vs pruned)
   - Parameter counts
   - Sparsity achieved
   - Performance metrics (mIoU, accuracy, etc.)
   - Inference time comparison

## Pruning Methods

The current implementation uses **Global L1 Unstructured Pruning**:

- **Global**: Pruning is applied across all layers simultaneously, removing the smallest weights globally
- **L1**: Uses L1 norm (absolute value) to determine weight importance
- **Unstructured**: Individual weights are pruned (not entire channels or filters)

## Adjusting Pruning Amount

You can experiment with different pruning levels by changing `PRUNING_AMOUNT` in `.env.prune`:

- `0.1` = 10% pruning (conservative)
- `0.3` = 30% pruning (moderate, default)
- `0.5` = 50% pruning (aggressive)
- `0.7` = 70% pruning (very aggressive)

Higher pruning amounts reduce size more but may hurt performance.

## Performance Expectations

Typical results with 30% pruning:
- Model size reduction: ~30%
- Active parameters reduction: ~30%
- Performance degradation: Usually < 5% on mIoU
- Inference speed: May improve slightly depending on hardware

## Next Steps

After pruning, you can:

1. Fine-tune the pruned model to recover any lost accuracy
2. Apply quantization for further compression
3. Convert to ONNX format for deployment
4. Experiment with different pruning amounts
5. Try structured pruning for better hardware acceleration
# skyterra-prithvi-pruning
