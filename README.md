# Handwritten Digit Recognition using Neural Networks

## Project Overview
This project implements a handwritten digit recognition system using a Neural Network built with TensorFlow and Keras.
The model is trained on the MNIST dataset to recognize handwritten digits from 0 to 9.

## Dataset
The MNIST dataset contains:
- 60,000 training images
- 10,000 testing images
- 10 different digit classes (0–9)
- Image dimensions: 28 × 28 pixels
- Grayscale images

## Technologies Used
- Python
- TensorFlow
- Keras
- Neural Networks
- Deep Learning

## Model Architecture
The neural network consists of three layers:
1. **Flatten Layer:** Converts 28 × 28 images into a 784-dimensional vector.
2. **Dense Layer:** Contains 128 neurons with ReLU activation.
3. **Output Layer:** Contains 10 neurons with Softmax activation for digit classification.

## Model Configuration
- Optimizer: Adam
- Loss Function: Sparse Categorical Crossentropy
- Batch Size: 32
- Epochs: 5
- Evaluation Metric: Accuracy

## How to Run
### 1. Clone the repository
```bash
git clone https://github.com/jahanavigorli/MNIST-Digit-Recognition.git
```
### 2. Install dependencies
```bash
pip install tensorflow
```
### 3. Run the program
```bash
python mnist_digit_recognition.py
```
## Results

The trained Neural Network was evaluated on 10,000 unseen MNIST test images.

- **Test Accuracy:** 97.71%
- **Training Epochs:** 5
- **Batch Size:** 32
- **Optimizer:** Adam 

The model successfully recognizes handwritten digits from 0 to 9 with 97.71% test accuracy.
## Training Output

![Training Result](mnist_training_result.png.png)
## Learning Outcomes
- Understanding Neural Network fundamentals.
- Working with TensorFlow and Keras.
- Understanding data normalization.
- Learning about ReLU activation function and Softmax            activation functions.
- Training and evaluating a Deep Learning model.

## Author
Created as a beginner Deep Learning project.
