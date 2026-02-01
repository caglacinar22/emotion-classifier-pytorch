# Emotion Classification from Text Using PyTorch

## Overview
This project explores the use of a neural network to classify emotional states from short text messages such as diary entries or social media posts.  
The goal is to investigate how machine learning models can detect emotional categories from written language and support human-centered applications such as mental health tools and reflective systems.

This project is intended for educational and research purposes only and does not provide psychological or medical diagnosis.

---

## Features
- Text preprocessing and cleaning  
- Vocabulary construction and tokenization  
- Neural network model implemented in PyTorch  
- Multi-class emotion classification  
- Model training and evaluation  
- Saving trained model for later use  

---

## Dataset
A public emotion text dataset was used, consisting of short text samples labeled with emotion categories.

Each data sample contains:
- `text`: a short sentence or message  
- `label`: a numeric emotion class  

Example:
I feel very happy today, 1
I am scared about the exam, 3

The dataset is not included in the repository due to size. Please download a public emotion text dataset (e.g., from Kaggle) and place it in data/emotions.csv.


---

## Method
The system uses:
- A word embedding layer  
- Average pooling over word embeddings  
- A fully connected neural network classifier  

The model is trained using cross-entropy loss and optimized with Adam.

---

## Evaluation
The dataset was split into training and testing sets (80/20 split).  
Model performance is measured using classification accuracy on the test set.

This evaluation demonstrates that neural networks can learn meaningful emotional patterns from short text samples.

---

## Tech Stack
- Python  
- PyTorch  
- Pandas  
- NumPy  
- scikit-learn  

---

## Project Structure
emotion-classifier-pytorch/
data/
emotions.csv
src/
train.py
model.py
utils.py
README.md
requirements.txt


---

## How to Run

1. Clone the repository:
git clone <your-repo-url>
cd emotion-classifier-pytorch

2. Create and activate a virtual environment:
python -m venv venv
source venv/bin/activate

3. Install dependencies:
pip install -r requirements.txt

4. Train the model:
python src/train.py


The trained model will be saved as:
emotion_model.pt


---

## Limitations and Ethics
- The model is trained on a limited dataset and may not generalize to all populations.  
- Emotional labels are simplified into discrete categories and may not reflect complex human emotions.  
- This system does not diagnose mental health conditions.  
- User data should be handled carefully to protect privacy.

---

## Future Work
- Use more advanced language models (e.g., LSTM or Transformer-based architectures)  
- Add support for real-time emotion prediction  
- Integrate the model with a user interface  
- Extend to multi-language emotion classification  

---

## Author
Cagla Cinar
