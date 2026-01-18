# Emotion Detection using Deep Learning

A real-time facial emotion recognition system built with TensorFlow and OpenCV that can detect and classify human emotions from live camera feed or images.

## 🎯 Overview

This project implements a Convolutional Neural Network (CNN) to classify facial expressions into 7 different emotions: **Angry**, **Disgust**, **Fear**, **Happy**, **Neutral**, **Sad**, and **Surprise**. The model is trained on the FER-2013 dataset and achieves real-time emotion detection through webcam integration.

## 🚀 Features

- **Real-time emotion detection** from webcam feed
- **7 emotion classifications**: Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise
- **Face detection** using Haar Cascade classifiers
- **Deep CNN architecture** with 2.47M parameters
- **Grayscale image processing** for efficient computation
- **Live video streaming** with emotion overlay

## 📊 Dataset

The model is trained on the **FER-2013 (Facial Expression Recognition)** dataset:
- **Source**: [Kaggle - Emotion Detection FER](https://www.kaggle.com/datasets/ananthu017/emotion-detection-fer)
- **Training samples**: 28,821 images
- **Validation samples**: 7,066 images
- **Image size**: 48x48 pixels (grayscale)
- **Classes**: 7 emotion categories

## 🏗️ Model Architecture

```
Sequential CNN Model:
├── Rescaling Layer (1./255)
├── Conv2D (64 filters, 3x3) + ReLU
├── MaxPooling2D (2x2)
├── Conv2D (128 filters, 3x3) + ReLU
├── MaxPooling2D (2x2)
├── Conv2D (256 filters, 3x3) + ReLU
├── MaxPooling2D (2x2)
├── Flatten
├── Dense (512 units) + ReLU
├── Dropout (0.2)
└── Dense (7 units) + Softmax
```

**Model Statistics:**
- Total Parameters: 2,470,919 (9.43 MB)
- Optimizer: Adam
- Loss Function: Sparse Categorical Crossentropy
- Final Validation Accuracy: ~57.6%

## 🛠️ Installation

### Prerequisites
- Python 3.7+
- Webcam (for real-time detection)

### Dependencies
```bash
pip install tensorflow
pip install opencv-python
pip install numpy
pip install jupyter
```

### Setup
1. Clone this repository:
```bash
git clone https://github.com/FurqanAhmadKhan/Emotion-Prediction
cd emotion-detection
```

2. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/ananthu017/emotion-detection-fer)

3. Extract the dataset and organize it as:
```
images/
├── train/
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprise/
└── validation/
    ├── angry/
    ├── disgust/
    ├── fear/
    ├── happy/
    ├── neutral/
    ├── sad/
    └── surprise/
```

## 🎮 Usage

### Training the Model
Run the Jupyter notebook `EmotionPredictor.ipynb` to train the model:
```bash
jupyter notebook EmotionPredictor.ipynb
```

The training process includes:
- Data loading and preprocessing
- Model compilation and training (50 epochs)
- Model evaluation and saving

### Real-time Emotion Detection
After training, the notebook includes a real-time detection script that:
1. Loads the trained model
2. Captures video from webcam
3. Detects faces using Haar Cascade
4. Predicts emotions and displays results

**Controls:**
- Press `q` to quit the application

## 📈 Performance

- **Training Accuracy**: ~97.5%
- **Validation Accuracy**: ~57.6%
- **Training Time**: ~50 epochs (varies by hardware)

*Note: The gap between training and validation accuracy suggests overfitting, which could be improved with data augmentation, regularization, or more diverse training data.*

## 🔧 Technical Details

### Image Preprocessing
- Images resized to 48x48 pixels
- Converted to grayscale
- Pixel values normalized (0-1 range)
- Batch size: 64

### Face Detection
- Uses OpenCV's Haar Cascade classifier
- Detects frontal faces in real-time
- Processes largest detected face for emotion prediction

### Model Output
- 7-class probability distribution
- Argmax selection for final emotion prediction
- Real-time inference on webcam feed

## 📁 Project Structure

```
emotion-detection/
├── EmotionPredictor.ipynb    # Main training notebook
├── emotion_model.model/      # Trained model files
├── images/                   # Dataset directory
│   ├── train/               # Training images
│   └── validation/          # Validation images
├── .gitignore              # Git ignore file
└── README.md               # Project documentation
```

## 🚧 Future Improvements

- [ ] Implement data augmentation to reduce overfitting
- [ ] Add early stopping and learning rate scheduling
- [ ] Experiment with transfer learning (VGG, ResNet)
- [ ] Create a web interface for emotion detection
- [ ] Add batch processing for multiple images
- [ ] Implement emotion confidence scores
- [ ] Add support for video file processing

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit your changes (`git commit -am 'Add new feature'`)
4. Push to the branch (`git push origin feature/improvement`)
5. Create a Pull Request

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 🙏 Acknowledgments

- **Dataset**: FER-2013 dataset contributors
- **Libraries**: TensorFlow, OpenCV, NumPy teams
- **Inspiration**: Computer vision and emotion recognition research community

## 📞 Contact

For questions, suggestions, or collaboration opportunities, please open an issue in this repository.

---

**Note**: This model is for educational and research purposes. For production use, consider additional validation, bias testing, and ethical considerations in emotion recognition systems.