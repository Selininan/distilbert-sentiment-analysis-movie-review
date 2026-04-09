# distilbert-sentiment-analysis-movie-review
# 🎬 DistilBERT Sentiment Analysis for Movie Reviews
DATASET LINK THAT YOU CAN DOWNLOAD SAFELY : https://www.kaggle.com/datasets/mantri7/imdb-movie-reviews-dataset

![Python](https://img.shields.io/badge/python-3.x-blue.svg)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-orange.svg)
![Gradio](https://img.shields.io/badge/UI-Gradio-lightgrey.svg)
![NLP](https://img.shields.io/badge/Track-NLP-success.svg)

## 📌 Overview
This repository contains a complete end-to-end Natural Language Processing (NLP) pipeline for Sentiment Analysis. The project focuses on fine-tuning a pre-trained **DistilBERT** Transformer model on a custom movie review dataset to classify texts as either **Positive** or **Negative**. 

To make the AI accessible, the fine-tuned model is deployed locally using a **Gradio** interactive web interface.

## 🚀 Features
* **Custom Fine-Tuning:** Leverages the `Trainer` API from HuggingFace to train `distilbert-base-uncased` on custom CSV datasets (`train_data` and `test_data`).
* **Optimized for Local Environments:** Configured to run efficiently on local CPU/Hardware utilizing `accelerate` and dataset subsampling.
* **Interactive UI:** A sleek, user-friendly web interface powered by Gradio to test the model's predictions in real-time.
* **Confidence Scoring:** The model doesn't just guess the sentiment; it provides an exact percentage of confidence for its predictions.

## 🛠️ Technology Stack
* **Frameworks & Libraries:** `PyTorch`, `Transformers` (HuggingFace), `Datasets`, `Pandas`
* **Web UI:** `Gradio`
* **Model Architecture:** `DistilBERT` (Transformer)

## ⚙️ Installation & Usage

### 1. Clone the Repository
```bash
git clone [https://github.com/Selininan/distilbert-sentiment-analysis-movie-review.git](https://github.com/YOUR_USERNAME/distilbert-sentiment-analysis-movie-review.git)
cd distilbert-sentiment-analysis-movie-review
2. Install Dependencies
Ensure you have Python 3.x installed. Run the following command to install the required libraries:

Bash
pip install torch pandas transformers datasets gradio accelerate
3. Run the Application
Make sure your dataset files (train_data.csv and test_data.csv) are in the correct path as specified in the script, then execute:

Bash
python yapayzeka.py
4. Open the Web Interface
Once the training is complete, the terminal will output a local URL (e.g., http://127.0.0.1:7860). Open this link in your browser to interact with the AI!

🧪 Demo
Type a movie review into the input box (e.g., "This movie is an absolute masterpiece, I loved every second of it!").

Click Submit.

The AI will immediately output whether the review is 🟢 POSITIVE or 🔴 NEGATIVE along with its confidence score.

Built for the Track 1: Natural Language Processing (NLP) Final Project.


***

### 💡 Son Bir Hatırlatma:
README'nin içindeki `YOUR_USERNAME` yazan yeri (Clone the repository kısmında) **kendi GitHub kullanıcı adınla** değiştirmeyi unutma! 

Projeyi repoya yükle, videonu çek, raporu PDF yap ve hocaya teslim et! Bu proje kesinlikle tam puanlık bir iş oldu. Başarılar dilerim, sonucunu (notunu) alınca mutlaka haber ver! 🎉
