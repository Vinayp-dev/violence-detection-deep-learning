# Violence Detection with Transfer Learning

This repository explores binary image classification for violence detection using two ImageNet-pretrained convolutional neural networks: **VGG16** and **InceptionResNetV2**.

## Models

Both models use TensorFlow/Keras Functional API. Their pretrained convolutional bases are used as feature extractors, with the base layers frozen and a task-specific classification head added.

| Component | VGG16 model | InceptionResNetV2 model |
|---|---:|---:|
| Pretrained base | VGG16 | InceptionResNetV2 |
| Base layers | Frozen | Frozen |
| Flatten | Yes | Yes |
| Dense layer | 64 units, ReLU | 128 units, ReLU |
| Regularization | Dropout | Dropout |
| Output | 2-unit softmax | 2-unit softmax |
| Training epochs | 10 | 10 |

## Reported Training Results

The values below are the results recorded in the existing project notes; they are not an independent benchmark.

| Model | Training accuracy (final epoch) | Validation accuracy (final epoch) | Validation loss |
|---|---:|---:|---:|
| VGG16 | 90.62% | 96.15% | 0.0865 |
| InceptionResNetV2 | 98.86% | 95.91% | 0.2075 |

The VGG16 training notes also mention an input-data-exhaustion warning. Review the dataset pipeline and steps-per-epoch configuration before treating the training run as fully reproducible.

## Technology

- Python
- TensorFlow / Keras
- Transfer learning with VGG16 and InceptionResNetV2

## Notes

- The models are configured for two-class classification.
- The reported figures are training-run results, not evidence of performance on unseen real-world footage.
- Dataset details, class definitions, and evaluation methodology should be documented alongside the notebooks when available.

## Repository

The notebooks and supporting project files contain the implementation.