<div align="center">

# 🌿 Plant Disease Detection Using Deep Learning

### A two-stage computer vision system for plant-leaf validation and disease classification

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="https://www.tensorflow.org/"><img src="https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white" alt="TensorFlow 2.x"></a>
  <a href="https://www.gradio.app/"><img src="https://img.shields.io/badge/Gradio-App-FF7C00" alt="Gradio"></a>
  <a href="#model-performance"><img src="https://img.shields.io/badge/Accuracy-93%25-brightgreen" alt="Accuracy 93%"></a>
  <a href="#model-performance"><img src="https://img.shields.io/badge/Classes-38-2EA44F" alt="Classes 38"></a>
</p>
</div>

---

## Project Overview

This project is an end-to-end deep learning application that analyzes an uploaded image in two stages:

1. **Leaf Validation:** determines whether the uploaded image contains a plant leaf.
2. **Disease Classification:** identifies the plant species and predicts its health condition from **38 classes**.

The system was built using **TensorFlow/Keras** and deployed through an interactive **Gradio** interface that displays the top three predictions with confidence scores.

## Model Performance

- **Classification Accuracy:** 93%
- **Number of Classes:** 38
- **Input Image Size:** `224 × 224 × 3`
- **Output:** Top three predicted classes with confidence scores
- **Additional Validation:** rejection of non-leaf images before disease classification

## Application Demo

### Upload Interface

![Plant Disease Detection upload interface](assets/app-home.png)

### Healthy Leaf Prediction

The classifier identifies the uploaded image as a healthy apple leaf and displays the three most likely predictions.

![Healthy apple leaf prediction](assets/healthy-leaf-prediction.png)

### Non-Leaf Image Rejection

The first-stage detector rejects unrelated images before they reach the disease-classification model.

![Non-leaf image rejection](assets/non-leaf-rejection.png)

## Dataset

The disease classifier was developed using the:

**[New Plant Diseases Dataset — Augmented](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset)**

The dataset is not included in this repository because of its size. It can be downloaded directly from Kaggle.

## Main Features

- Classification across 38 healthy and diseased plant classes
- 93% model accuracy
- Separate model for rejecting non-leaf images
- Custom Convolutional Neural Network built with TensorFlow/Keras
- Image augmentation to improve model generalization
- Batch normalization and dropout regularization
- Early stopping and best-model checkpointing
- Adaptive learning-rate reduction
- Classification-report generation
- Confusion-matrix generation
- Interactive Gradio web interface
- Top-three predictions with confidence scores
- Reusable training and inference pipeline

## Model Architecture

### Plant Disease Classifier

- RGB image input: `224 × 224 × 3`
- Image rescaling
- Data-augmentation layers
- Four convolutional blocks
- Batch normalization
- ReLU activation
- Max pooling
- Dropout regularization
- Global average pooling
- Fully connected classification layer
- Softmax output across 38 classes

### Leaf Validation Model

- RGB image input: `224 × 224 × 3`
- Convolutional feature extraction
- Global average pooling
- Dense binary-classification head
- Sigmoid output
- Rejects images classified as non-leaf before disease inference

## Repository Structure

```text
plant-disease-detection-deep-learning/
│
├── app.py
├── train.py
├── image_classifier_pipeline.py
├── requirements.txt
├── README.md
├── MODEL_CARD.md
├── CV_DESCRIPTION.md
├── PUBLISHING_CHECKLIST_AR.md
│
├── models/
│   ├── plant_disease_classifier.keras
│   ├── leaf_detector.keras
│   └── class_names.json
│
└── assets/
    ├── app-home.png
    ├── healthy-leaf-prediction.png
    └── non-leaf-rejection.png
```

## Installation

Clone the repository:

```bash
git clone https://github.com/Nagato1pain2/plant-disease-detection-deep-learning.git
cd plant-disease-detection-deep-learning
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
python app.py
```

After the application starts, open the local Gradio URL displayed in the terminal, such as:

```text
http://127.0.0.1:7860
```

Upload a clear image, then click **Submit** to receive the top predictions.

## Train the Classifier

```bash
python train.py \
  --train-dir "path/to/train" \
  --valid-dir "path/to/valid" \
  --unlabeled-test-dir "path/to/test/test" \
  --output-dir "artifacts" \
  --epochs 50
```

The training pipeline can generate:

- Best saved Keras model
- Class-name JSON file
- Training-history visualization
- Classification reports
- Confusion matrices
- Evaluation summary
- Predictions for unlabeled test images

## Supported Categories

The model includes healthy and diseased classes for:

- Apple
- Blueberry
- Cherry
- Corn
- Grape
- Orange
- Peach
- Bell Pepper
- Potato
- Raspberry
- Soybean
- Squash
- Strawberry
- Tomato

The complete class list is available in:

```text
models/class_names.json
```

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- scikit-learn
- Pillow
- Matplotlib
- Seaborn
- Gradio

## Limitations

- Performance may decrease on images that differ significantly from the training dataset.
- Lighting, background, camera quality, leaf age, and viewing angle can affect predictions.
- Similar diseases may produce visually similar symptoms.
- A leaf can have more than one condition at the same time.
- The application is intended for educational and portfolio purposes.
- It should not replace laboratory testing or professional agricultural diagnosis.

## Author

**Mahmoud Ahmed**

- GitHub: [Nagato1pain2](https://github.com/Nagato1pain2)
- LinkedIn: [Mahmoud Ahmed — Data](https://www.linkedin.com/in/mahmoud-ahmed-data/)
- Email: [mahmoudahmed1147@gmail.com](mailto:mahmoudahmed1147@gmail.com)
- Phone: [01010700943](tel:+201010700943)

---

<div align="center">

### ⭐ If you found this project useful, consider giving the repository a star.

</div>
