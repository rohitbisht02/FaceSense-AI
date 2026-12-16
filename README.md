# FaceSense AI
### Facial Expression Recognition Using Deep Learning

FaceSense AI is a computer vision application that detects a face in an uploaded image and predicts its facial-expression category using a deep learning model.

The project combines face detection, image preprocessing, and a ResNet50-based classification model in an interactive web application.

---

## Application Preview

### FaceSense Studio

The application provides a simple image-upload workflow. Upload an image containing a face to receive an expression prediction and its confidence breakdown.

![FaceSense Studio](screenshots/01_app_overview.png)

---

## Emotion Recognition Examples

FaceSense AI currently displays six emotion categories. The following examples demonstrate how the application presents predictions for each category.

### 1. Angry

This category represents facial expressions commonly associated with anger, such as a furrowed brow, narrowed eyes, or tightened facial muscles.

![Angry Prediction](screenshots/emotions/angry.png)

### 2. Fear

This category represents expressions commonly associated with fear, which may include widened eyes, raised eyebrows, and an open mouth.

![Fear Prediction](screenshots/emotions/fear.png)

### 3. Happy

This category represents expressions commonly associated with happiness, often characterized by a smile and raised cheeks.

![Happy Prediction](screenshots/emotions/happy.png)

### 4. Neutral

This category represents an expression with no strongly pronounced emotional cues, typically involving a relaxed facial appearance.

![Neutral Prediction](screenshots/emotions/neutral.png)

### 5. Sad

This category represents expressions commonly associated with sadness, which may include lowered eyebrows, downturned lips, or a subdued facial appearance.

![Sad Prediction](screenshots/emotions/sad.png)

### 6. Surprise

This category represents expressions commonly associated with surprise, often involving raised eyebrows, widened eyes, and an open mouth.

![Surprise Prediction](screenshots/emotions/surprise.png)

> These are illustrative application examples. A predicted facial-expression category does not establish what a person is actually feeling.

---

## Model and Evaluation

| Metric | ResNet50 |
|---|---:|
| Test Accuracy | 64.89% |
| Macro F1-score | 59.71% |
| Weighted F1-score | 64.41% |

The model was evaluated on a held-out test set of 3,398 images using a group-aware data split.

### Model Configuration

- Architecture: ResNet50
- Pretrained weights: ImageNet V2
- Dataset: FER-2013
- Input image size: 224 × 224
- Number of training classes: 7
- Optimizer: AdamW
- Model selection metric: Validation Macro F1-score

---

## Emotion Classification Scope

The underlying model was trained on all seven FER-2013 emotion classes:

Angry, Disgust, Fear, Happy, Neutral, Sad, and Surprise.

However, the Disgust category was excluded from the application's displayed predictions following application-level testing and consistency issues.

**Important confidence-score detail:** The frontend normalizes probabilities across the six displayed categories. Therefore, the confidence values shown in the application are not the original seven-class model probabilities.

---

## Technology Stack

- **Programming:** Python
- **Deep Learning:** PyTorch, Torchvision
- **Computer Vision:** OpenCV
- **Face Detection:** YuNet
- **Backend:** FastAPI
- **Frontend:** HTML, CSS, JavaScript
- **Dataset:** FER-2013

---

## Project Structure

```text
FaceSenseAI/
├── backend/
├── frontend/
├── models/
│   └── face_detection/
├── experiments/
│   └── resnet50_baseline/
├── audit/
├── screenshots/
│   ├── 01_app_overview.png
│   └── emotions/
│       ├── angry.png
│       ├── fear.png
│       ├── happy.png
│       ├── neutral.png
│       ├── sad.png
│       └── surprise.png
├── requirements.txt
└── README.md
```

---

## Limitations

- Predictions depend on image quality, face visibility, lighting, and facial positioning.
- The model may misclassify ambiguous or mixed facial expressions.
- FER-2013 is a benchmark dataset and does not represent every real-world population or environment.
- Facial-expression classification should not be interpreted as a reliable measurement of a person's internal emotional state.

---

## Model Weights

The trained model checkpoint is hosted separately on Hugging Face:

[FaceSense AI – ResNet50 Model](https://huggingface.co/rohitbisht02/FaceSense-AI-ResNet50)

---

## Disclaimer

FaceSense AI is an educational and portfolio project demonstrating computer vision and deep learning. It is not intended for psychological assessment, diagnosis, surveillance, or high-stakes decision-making.
