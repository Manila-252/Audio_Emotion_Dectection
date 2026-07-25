# Speech Emotion Recognition Using Deep Learning

> **An experimental study exploring speech emotion recognition through digital signal processing, audio feature engineering, and convolutional neural networks.**

---

# Project Summary

Speech Emotion Recognition (SER) aims to identify human emotional states from vocal characteristics such as pitch, energy, and speech dynamics. As speech serves as one of the most natural forms of human communication, accurately recognizing emotions has applications in conversational AI, healthcare, virtual assistants, human-computer interaction, and affective computing.

This project investigates an end-to-end machine learning pipeline for classifying emotions from speech recordings. By combining classical digital signal processing techniques with deep learning, the study explores how engineered acoustic features can be used to recognize six emotional categories from spoken audio.

The project includes data preprocessing, exploratory analysis, audio augmentation, feature extraction, deep learning model development, performance evaluation, and real-time emotion prediction from live microphone recordings.

---

# Key Highlights

- Built a complete Speech Emotion Recognition (SER) pipeline.
- Combined two public benchmark speech emotion datasets.
- Applied audio augmentation to improve dataset diversity.
- Extracted meaningful acoustic features using digital signal processing techniques.
- Developed a one-dimensional Convolutional Neural Network for emotion classification.
- Implemented real-time emotion prediction from live microphone input.
- Evaluated the complete machine learning workflow from preprocessing through inference.

---

# Research Motivation

Human speech conveys far more than words alone. Variations in pitch, rhythm, intensity, and vocal characteristics often communicate emotional information that can improve interactions between humans and intelligent systems.

This project explores how machine learning models can leverage acoustic information extracted from speech signals to recognize emotional states, providing insight into how signal processing and deep learning can work together to interpret human communication.

---

# Research Question

**Can engineered acoustic speech features combined with a one-dimensional convolutional neural network effectively distinguish emotional states from recorded speech?**

---

# Dataset

The project combines two publicly available speech emotion datasets.

| Dataset | Samples |
|---------|---------:|
| CREMA-D | 7,442 |
| Toronto Emotional Speech Set (TESS) | 2,800 |

To maintain a consistent label space, the **Surprise** emotion class was removed from the TESS dataset.

The final model classifies six emotions:

- Angry
- Disgust
- Fear
- Happy
- Neutral
- Sad

Approximately **6,242 original recordings** were used before augmentation.

---

# Methodology

The project follows a complete machine learning workflow consisting of:

1. Audio collection and labeling
2. Exploratory data analysis
3. Waveform and spectrogram visualization
4. Audio augmentation
5. Acoustic feature extraction
6. Feature normalization
7. Label encoding
8. CNN model training
9. Performance evaluation
10. Real-time inference

Rather than training directly on raw audio waveforms, the project transforms speech into numerical feature representations before model development.

---

# Audio Feature Engineering

Speech recordings were converted into feature vectors using commonly employed digital signal processing techniques.

Extracted features include:

- Mel-Frequency Cepstral Coefficients (MFCC)
- Zero Crossing Rate (ZCR)
- Root Mean Square Energy (RMS)

Audio preprocessing included:

- Sampling Rate: **22,050 Hz**
- Audio Duration: **2.5 seconds**
- Offset: **0.6 seconds**

These engineered features provide meaningful representations of speech characteristics while reducing computational complexity.

---

# Data Augmentation

To improve model robustness and expose the network to realistic speech variations, several augmentation techniques were applied.

These included:

- Additive noise
- Pitch shifting
- Combined pitch shifting with added noise

Data augmentation expanded the available training examples and improved the diversity of speech patterns observed during training.

---

# Model Architecture

The classifier was implemented using a one-dimensional Convolutional Neural Network (CNN).

The architecture consists of:

- Conv1D layers
- Batch Normalization
- Max Pooling
- Dropout Regularization
- Fully Connected Dense Layers
- Softmax Output Layer

This architecture learns hierarchical representations of engineered speech features for multi-class emotion classification.

---

# Example Workflow

The trained system performs the following sequence:

```text
Speech Recording
        ↓
Audio Preprocessing
        ↓
Feature Extraction
        ↓
Feature Normalization
        ↓
CNN Prediction
        ↓
Predicted Emotion
```

The notebook also demonstrates real-time emotion prediction by recording audio directly from a microphone and processing it through the trained model.

---

# Key Findings

- Acoustic features such as MFCCs effectively capture emotion-related characteristics in speech.
- Audio preprocessing and feature engineering are critical components of successful speech analysis systems.
- Data augmentation increases training diversity and improves robustness to variations in speech.
- One-dimensional convolutional neural networks can successfully learn meaningful patterns from engineered acoustic representations.
- Building an end-to-end machine learning pipeline requires careful consideration of preprocessing, feature extraction, model architecture, and evaluation—not solely model selection.

---

# Limitations

Several opportunities remain for future improvement.

- Evaluation was performed using a single train-test split.
- The project relies on engineered acoustic features rather than learning directly from raw audio.
- Speaker-independent validation was not explored.
- Modern transformer-based speech models such as Wav2Vec 2.0 or HuBERT were not evaluated.
- Performance may vary across datasets with different recording conditions or speaker demographics.

---

# Future Research Directions

Possible extensions include:

- Compare CNN performance with transformer-based speech models.
- Investigate spectrogram-based image classification approaches.
- Evaluate recurrent and attention-based neural architectures.
- Perform speaker-independent cross-validation.
- Explore explainable AI techniques for speech emotion recognition.
- Deploy the system as a real-time web application.

---

# Research Reflection

Developing this project reinforced that successful machine learning systems depend on much more than selecting an appropriate neural network architecture.

Working with speech data highlighted the importance of domain-specific preprocessing, feature engineering, and thoughtful experimental design before model training begins. The project also demonstrated how classical digital signal processing techniques remain highly valuable when combined with modern deep learning methods.

Most importantly, this experience strengthened my understanding of designing complete machine learning pipelines—from raw data acquisition through preprocessing, feature extraction, model development, evaluation, and real-time inference. It also emphasized the importance of critically evaluating model behavior and identifying opportunities for future improvement rather than focusing solely on predictive performance.

---

# Technologies Used

- Python
- TensorFlow / Keras
- Librosa
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Jupyter Notebook
- Google Colab

---

# Repository Structure

```
├── ml_final_project.ipynb
├── README.md
└── requirements.txt
```

---
# References

## Datasets

1. Cao, H., Cooper, D. G., Keutmann, M. K., Gur, R. C., Nenkova, A., & Verma, R. (2014). **CREMA-D: Crowd-Sourced Emotional Multimodal Actors Dataset.** IEEE Transactions on Affective Computing.
   https://doi.org/10.1109/TAFFC.2014.2336244

2. Pichora-Fuller, M. K., & Dupuis, K. (2020). **Toronto Emotional Speech Set (TESS).**
   University of Toronto.
   https://tspace.library.utoronto.ca/

---

## Speech Emotion Recognition

3. El Ayadi, M., Kamel, M. S., & Karray, F. (2011). **Survey on Speech Emotion Recognition: Features, Classification Schemes, and Databases.** Pattern Recognition, 44(3), 572–587.
   https://doi.org/10.1016/j.patcog.2010.09.020

4. Schuller, B. W. (2018). **Speech Emotion Recognition: Two Decades in a Nutshell, Benchmarks, and Ongoing Trends.** Communications of the ACM.
   https://doi.org/10.1145/3129340

---

## Feature Engineering & Signal Processing

5. Davis, S., & Mermelstein, P. (1980). **Comparison of Parametric Representations for Monosyllabic Word Recognition in Continuously Spoken Sentences.** IEEE Transactions on Acoustics, Speech, and Signal Processing.

*This landmark paper introduced Mel-Frequency Cepstral Coefficients (MFCCs), one of the most widely used acoustic features in speech processing.*

6. McFee, B., Raffel, C., Liang, D., Ellis, D. P. W., McVicar, M., Battenberg, E., & Nieto, O. (2015). **librosa: Audio and Music Signal Analysis in Python.**
   Proceedings of the 14th Python in Science Conference.
   https://doi.org/10.25080/Majora-7b98e3ed-003

---

## Deep Learning

7. Goodfellow, I., Bengio, Y., & Courville, A. (2016). **Deep Learning.**
   MIT Press.
   https://www.deeplearningbook.org/

8. LeCun, Y., Bengio, Y., & Hinton, G. (2015). **Deep Learning.**
   Nature, 521, 436–444.
   https://doi.org/10.1038/nature14539

---

## Related Research

9. Recognition of Emotions in Speech Using Convolutional Neural Networks on Different Datasets.
   Electronics, MDPI, 2022.
   https://doi.org/10.3390/electronics11223831
   *(Demonstrates CNN-based speech emotion recognition using datasets including CREMA-D and TESS.)* :contentReference[oaicite:0]{index=0}

10. Speech Emotion Recognition Based on Multi-Dimensional Feature Extraction and Multi-Scale Feature Fusion.
    Applied Acoustics, 2023.
    https://doi.org/10.1016/j.apacoust.2023.109392
    *(Explores MFCC-based feature extraction and convolutional neural networks for speech emotion recognition.)* :contentReference[oaicite:1]{index=1}
