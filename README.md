# Digit Recognizer 1989

A handwritten digit recognizer built from scratch in pure Python, inspired by late-1980s convolutional neural network ideas.

This project does **not** use:
- PyTorch
- TensorFlow
- scikit-learn
- pretrained models
- AI libraries

Everything is implemented manually:
- MNIST IDX file loading
- preprocessing
- bilinear resizing
- deskewing
- convolution
- average subsampling
- fully connected layers
- forward pass
- backpropagation
- training loop

## Author
**Phuongproduc**

## Project Goal

The goal of this project is to recreate a classic handwritten digit recognition pipeline in the spirit of early CNN research, while keeping the implementation fully transparent and educational.

Instead of relying on modern deep learning frameworks, the model is trained using manually written mathematical operations and plain Python code.

## Features

- Pure Python implementation
- No AI frameworks
- No pretrained weights
- 1989-style constrained convolutional network
- Manual image preprocessing pipeline
- Works with raw MNIST gzip IDX files
- Model save/load support
- Confusion matrix evaluation

## Model Overview

Current architecture:

- Input: `20 x 20`
- Conv1: `8 feature maps`, kernel `5 x 5`
- Avg Subsampling: `2 x 2`
- Conv2: `20 feature maps`, kernel `3 x 3`
- Avg Subsampling: `2 x 2`
- Fully Connected: `64`
- Output: `10 classes`

Activation:
- `tanh` for hidden layers

Training:
- softmax + cross-entropy
- SGD
- random shift augmentation

## Preprocessing Pipeline

Each MNIST image goes through:

1. thresholding
2. bounding box detection
3. cropping
4. bilinear resizing
5. deskewing using image moments
6. centering by centroid
7. placement into a `20 x 20` canvas

## Dataset

This project uses the original MNIST gzip files:

- `train-images-idx3-ubyte.gz`
- `train-labels-idx1-ubyte.gz`
- `t10k-images-idx3-ubyte.gz`
- `t10k-labels-idx1-ubyte.gz`

Place them in the project root, or adjust the paths in `main()` if you store them in a `data/` folder.

## How to Run

```bash
python src/digit_recognizer_1989.py
Training Configuration Used

Main training configuration:

train_limit = 60000
test_limit = 10000
epochs = 18
lr = 0.003
Best Result

Best observed epoch:

[Epoch 11] loss=0.068474 train_acc=0.9815 test_acc=0.9853 best_test_acc=0.9853

Best test accuracy:

98.53%

Important Notes
1. Pure Python implementation

This project is written in pure Python, with many nested loops and no numerical acceleration library such as NumPy.

Because of that, training is very slow.

2. CPU-only practical usage

Although you may run the code inside PyCharm, the current implementation is effectively CPU-bound.

It does not use GPU acceleration.

3. Long training time

Training on the full MNIST dataset can take a long time, especially on older CPUs.

If you are just testing or debugging, start with smaller values such as:

train_limit = 12000
test_limit = 2000
epochs = 12
4. High RAM usage

This implementation preprocesses and stores many images in Python lists, so memory usage can become significant.

5. Educational focus

This code is mainly intended for:

learning
experimentation
understanding classic CNN mechanics

It is not optimized for production speed.

Example Output
Final test accuracy: 0.9853
Repository Structure
digit-recognizer-1989/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   └── digit_recognizer_1989.py
└── data/
Future Improvements

Possible next steps:

learning rate decay
momentum
stronger augmentation
saving the best checkpoint automatically
prediction from custom handwritten image files
RAM optimization
NumPy rewrite for speed while still avoiding AI frameworks
License

This project is provided for educational and experimental purposes.
