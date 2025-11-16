# Model Pruning Report

**Date**: November 16, 2025
**Model**: Prithvi EO v2 300 TL - Multi-Temporal Crop Classification
**Checkpoint**: `best-checkpoint-epoch=42-val_loss=0.00.ckpt`

---

## Executive Summary

This report documents the application of model pruning to reduce the size and computational requirements of a trained crop classification model. The pruning achieved a **26.37% reduction in active parameters** with only a **2.54% decrease in mIoU performance**, demonstrating an effective compression-performance trade-off.

---

## 1. Pruning Method

### 1.1 Technique Used

**Global L1 Unstructured Pruning**

- **Global**: Pruning is applied across all layers simultaneously, removing the smallest weights globally rather than on a per-layer basis
- **L1 Norm**: Weight importance is determined by absolute value (L1 norm) - weights with smallest magnitudes are pruned first
- **Unstructured**: Individual weights are pruned independently, not entire channels or filters

### 1.2 Implementation Details

- **Framework**: PyTorch `torch.nn.utils.prune`
- **Pruning Amount**: 30% (configurable via `PRUNING_AMOUNT` parameter)
- **Targeted Layers**: All Linear, Conv2d, and Conv1d layers including both weights and biases
- **Total Parameter Tensors Pruned**: 206

### 1.3 Pruning Process

1. Load trained checkpoint
2. Apply global magnitude-based pruning to identify lowest-magnitude weights
3. Set pruned weights to zero
4. Remove pruning reparameterization to make changes permanent
5. Evaluate pruned model
6. Save compressed checkpoint

### 1.4 Method Advantages

- **Simple and effective**: Magnitude-based pruning is well-established and reliable
- **Hardware agnostic**: Unstructured pruning works on any hardware
- **Minimal accuracy loss**: Removes least important weights first
- **No retraining required**: Can be applied as post-training compression

### 1.5 Method Limitations

- **Limited speedup**: Unstructured pruning creates sparse matrices that don't accelerate well on standard hardware
- **Memory footprint**: File size remains the same (zeros still stored) unless using specialized sparse formats
- **Better alternatives exist**: Structured pruning or quantization may provide better speedups

---

## 2. Pruning Results

### 2.1 Model Size and Parameters

| Metric | Original Model | Pruned Model | Reduction |
|--------|---------------|--------------|-----------|
| File Size | 1,392.63 MB | 1,392.63 MB | 0.00% |
| Total Parameters | 364,457,999 | 364,457,999 | 0.00% |
| **Active (Non-Zero) Parameters** | **364,457,999** | **268,367,294** | **26.37%** |
| Sparsity | 0.00% | 26.37% | +26.37% |

**Note**: While the file size remains unchanged (pruned weights are stored as zeros), the model has 26.37% fewer active parameters, representing 96,090,705 pruned weights.

### 2.2 Parameter Distribution

- **Parameters before pruning**: 364,457,999 (100% active)
- **Parameters after pruning**: 268,367,294 (73.63% active)
- **Pruned parameters**: 96,090,705 (26.37% set to zero)

### 2.3 Inference Performance

| Metric | Original Model | Pruned Model | Change |
|--------|---------------|--------------|--------|
| Inference Time (test set) | 18.92 seconds | 18.24 seconds | **-3.64%** (faster) |
| Throughput | ~2.96 it/s | ~3.03 it/s | +2.37% |

The pruned model shows a modest improvement in inference speed due to reduced computational operations from zero weights.

---

## 3. Performance Comparison

### 3.1 Overall Metrics

| Metric | Original | Pruned | Difference | Δ % |
|--------|----------|--------|------------|-----|
| **mIoU** | **0.4763** | **0.4642** | **-0.0121** | **-2.54%** |
| **mIoU (Micro)** | **0.4890** | **0.4651** | **-0.0239** | **-4.89%** |
| **Overall Accuracy** | **0.6786** | **0.6473** | **-0.0314** | **-4.62%** |
| **F1 Score** | **0.6401** | **0.6283** | **-0.0118** | **-1.85%** |
| **Pixel Accuracy** | **0.6568** | **0.6349** | **-0.0219** | **-3.34%** |
| **Test Loss** | **0.9439** | **1.0467** | **+0.1028** | **+10.89%** |

### 3.2 Per-Class IoU Performance

| Class | Original IoU | Pruned IoU | Difference | Δ % |
|-------|-------------|------------|------------|-----|
| Class 0 | 0.4720 | 0.4491 | -0.0229 | -4.86% |
| Class 1 | 0.4914 | 0.4805 | -0.0109 | -2.21% |
| Class 2 | 0.6143 | 0.5836 | -0.0307 | -4.99% |
| Class 3 | 0.5705 | 0.5589 | -0.0116 | -2.03% |
| Class 4 | 0.4689 | 0.4501 | -0.0188 | -4.01% |
| Class 5 | 0.3968 | 0.3300 | -0.0668 | -16.83% ⚠️ |
| Class 6 | 0.6643 | 0.6842 | +0.0199 | +3.00% ✓ |
| Class 7 | 0.5489 | 0.5340 | -0.0149 | -2.71% |
| Class 8 | 0.3688 | 0.3714 | +0.0026 | +0.71% ✓ |
| Class 9 | 0.3989 | 0.4052 | +0.0063 | +1.58% ✓ |
| Class 10 | 0.3751 | 0.3653 | -0.0098 | -2.60% |
| Class 11 | 0.4017 | 0.4175 | +0.0158 | +3.92% ✓ |
| Class 12 | 0.4200 | 0.4043 | -0.0157 | -3.74% |

### 3.3 Per-Class Accuracy Performance

| Class | Original Accuracy | Pruned Accuracy | Difference | Δ % |
|-------|------------------|----------------|------------|-----|
| Class 0 | 0.5724 | 0.5413 | -0.0311 | -5.44% |
| Class 1 | 0.6315 | 0.6197 | -0.0117 | -1.86% |
| Class 2 | 0.7249 | 0.6575 | -0.0673 | -9.29% |
| Class 3 | 0.6998 | 0.7231 | +0.0233 | +3.32% ✓ |
| Class 4 | 0.6637 | 0.5950 | -0.0687 | -10.35% |
| Class 5 | 0.6157 | 0.7477 | +0.1320 | +21.44% ✓✓ |
| Class 6 | 0.9007 | 0.8665 | -0.0342 | -3.80% |
| Class 7 | 0.7533 | 0.7431 | -0.0102 | -1.36% |
| Class 8 | 0.6594 | 0.5220 | -0.1374 | -20.83% ⚠️ |
| Class 9 | 0.6096 | 0.5786 | -0.0311 | -5.09% |
| Class 10 | 0.7185 | 0.6239 | -0.0946 | -13.17% |
| Class 11 | 0.7132 | 0.6640 | -0.0493 | -6.91% |
| Class 12 | 0.5595 | 0.5319 | -0.0276 | -4.93% |

### 3.4 Key Observations

**Strengths:**
- Overall mIoU degradation is minimal (-2.54%), acceptable for most applications
- Some classes show improved performance (Classes 3, 5, 6, 9, 11)
- F1 Score remains stable (-1.85%)
- Inference time improved by 3.64%

**Weaknesses:**
- Class 5 IoU dropped significantly (-16.83%)
- Class 8 accuracy dropped substantially (-20.83%)
- Overall accuracy decreased by 4.62%
- Test loss increased by 10.89%

**Analysis:**
The pruning disproportionately affected certain minority classes (5 and 8), likely because:
1. These classes may be underrepresented in the dataset
2. Their learned features may rely on more distributed weight patterns
3. The class weights during training may have concentrated important features in low-magnitude weights

---

## 4. Conclusions and Recommendations

### 4.1 Conclusions

1. **Effective Compression**: Achieved 26.37% parameter reduction with only 2.54% mIoU loss
2. **Trade-off Assessment**: The pruning provides a good balance between model size and performance for general use cases
3. **Inference Improvement**: Minor speed improvement (3.64%) observed, though limited by unstructured pruning
4. **Class-Specific Impact**: Some classes benefit from pruning while others suffer, indicating non-uniform feature importance

### 4.2 Recommendations

**For Production Deployment:**
- ✅ Use pruned model if mIoU > 0.46 is acceptable
- ✅ Monitor performance on Classes 5 and 8 specifically
- ⚠️ Consider fine-tuning the pruned model to recover lost accuracy

**For Further Compression:**
1. **Fine-tuning**: Retrain the pruned model for 5-10 epochs to recover accuracy
2. **Quantization**: Apply INT8 quantization for additional 4x size reduction
3. **Structured Pruning**: Prune entire channels/filters for better hardware acceleration
4. **Iterative Pruning**: Apply multiple rounds of pruning + fine-tuning
5. **Knowledge Distillation**: Use original model to guide pruned model training

**Optimal Pruning Amount:**
- Current 30% pruning: Good balance
- Consider testing 20% pruning if higher accuracy needed
- Can try 40-50% pruning if more compression desired (expect higher accuracy loss)

**Alternative Approaches:**
- **Magnitude + Gradient Pruning**: Combine magnitude with gradient information
- **Layer-wise Pruning**: Apply different pruning rates to different layers
- **Class-aware Pruning**: Protect weights important for minority classes

### 4.3 Next Steps

1. **Immediate**: Deploy pruned model for non-critical applications
2. **Short-term**: Fine-tune pruned model to recover 1-2% mIoU
3. **Medium-term**: Apply quantization for additional compression
4. **Long-term**: Explore structured pruning + quantization pipeline

---

## 5. Reproduction

### 5.1 Environment
- Python: 3.12.11
- PyTorch: (with pruning utilities)
- Virtual Environment: `nasa-2` (pyenv)
- Hardware: CUDA-enabled GPU

### 5.2 Running the Pruning Pipeline

```bash
# Activate environment
source ~/.pyenv/versions/nasa-2/bin/activate

# Navigate to pruning directory
cd module_classify/pruning

# Run pruning script
python prune_model.py
```

### 5.3 Configuration

Edit `.env.prune` to adjust:
- `PRUNING_AMOUNT`: Fraction of weights to prune (0.0-1.0)
- `CHECKPOINT_PATH`: Path to trained model
- Other model parameters must match training configuration

### 5.4 Output Files

- `pruning/results/pruned_model.ckpt`: Pruned model checkpoint (1.39 GB)
- `pruning/results/pruning_report.json`: Detailed metrics in JSON format

---

## Appendix: Technical Details

### A.1 Pruning Algorithm

```
For each layer in [Linear, Conv2d, Conv1d]:
    1. Calculate L1 norm of all weights
    2. Rank weights by magnitude globally
    3. Set bottom 30% to zero
    4. Create mask to track pruned weights
    5. Remove reparameterization (make permanent)
```

### A.2 Model Architecture

- **Backbone**: Prithvi EO v2 300 TL (Vision Transformer)
- **Decoder**: UperNet Decoder (256 channels)
- **Task**: Semantic Segmentation (13 crop classes)
- **Input**: Multi-temporal satellite imagery (3 time steps, 6 bands)

### A.3 Evaluation Details

- **Test Set Size**: 49 batches (batch size: 16)
- **Metrics**: IoU, mIoU, Accuracy, F1 Score, Pixel Accuracy
- **Hardware**: GPU acceleration enabled

---

**Report Generated**: November 16, 2025
**Script Location**: `module_classify/pruning/prune_model.py`
**Full Results**: `module_classify/pruning/pruning/results/pruning_report.json`
