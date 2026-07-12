# Model Card

## Overview

This repository contains two image models:

1. A binary leaf-validation model.
2. A 38-class plant-disease classifier.

Both models expect RGB images resized to 224 × 224 pixels.

## Reported Performance

- Classification accuracy: **93%**
- Metric status: result reported by the project author
- Recommended evidence to add: exported test/validation metrics, training
  history, and confusion matrix

## Intended Use

- Educational deep-learning demonstrations
- Portfolio projects
- Preliminary image-based plant-health classification
- Experimentation with TensorFlow/Keras and Gradio

## Out-of-Scope Use

The predictions should not be treated as a definitive agricultural diagnosis,
pesticide recommendation, or substitute for laboratory analysis.

## Inputs and Outputs

### Leaf detector

- Input: RGB image
- Output: a sigmoid score
- Application rule: a score above `0.95` is treated as a non-leaf image

### Disease classifier

- Input: RGB plant-leaf image
- Output: probability distribution across 38 classes
- Interface display: top three predictions

## Training Pipeline

The included training pipeline supports:

- Directory-based class loading
- Data augmentation
- Training/validation splitting
- Early stopping
- Best-model checkpointing
- Learning-rate reduction
- Accuracy, precision, and recall
- Classification reports
- Confusion matrices

## Known Limitations

- Dataset distribution may not reflect real field conditions.
- Similar diseases may share visual symptoms.
- Multiple diseases can exist on the same leaf.
- The model does not use environmental, crop-stage, or laboratory information.
- Confidence scores are not a guarantee of correctness.
