# 🔎 TruthLens – Fake News Detection System

A Machine Learning-based Fake News Detection System that classifies news articles as **Fake News** or **Real News** using Natural Language Processing (NLP) and Logistic Regression.

## 📌 Project Overview

TruthLens is a web-based application designed to analyze news articles and predict whether they are fake or real.

The system uses text preprocessing, TF-IDF feature extraction, and a Logistic Regression classifier to make predictions.

Users can enter a news article through an interactive Streamlit interface and receive a prediction with a confidence score.

## ✨ Features

- Fake and real news classification.
- Text preprocessing using NLTK.
- Stopword removal and stemming.
- TF-IDF feature extraction.
- Logistic Regression classification.
- Interactive Streamlit web application.
- Prediction confidence display.
- Model performance evaluation.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK
- TF-IDF
- Logistic Regression
- Streamlit
- Joblib
- Matplotlib
- Seaborn

## 📂 Project Structure

```text
Fake_News_Detection/
│
├── dataset/
├── app.py
├── test.py
├── load_dataset.py
├── combine_dataset.py
├── edu.py
├── preprocessing.py
├── feature_extraction.py
├── model_training.py
├── predict_news.py
├── fake_news_model.pkl
├── tfidf_vectorizer.pkl
├── requirements.txt
├── .gitignore
└── README.md
```

## 📊 Dataset

This project uses the Kaggle Fake and Real News Dataset.

- Fake news articles: 23,481
- Real news articles: 21,417
- Total articles: 44,898

The dataset contains news titles, article text, subjects, and dates.

**Note:** Dataset CSV files are not included in this repository. Download the dataset from Kaggle and place `Fake.csv` and `True.csv` inside the `dataset/` folder.

## ⚙️ Machine Learning Workflow

1. Dataset collection.
2. Exploratory Data Analysis (EDA).
3. Data preprocessing.
4. Stopword removal and stemming.
5. TF-IDF feature extraction.
6. Train-test splitting.
7. Logistic Regression model training.
8. Model evaluation.
9. Streamlit application development.

## 📈 Model Performance

The Logistic Regression model achieved the following results on the held-out test dataset:

| Metric | Result |
|---|---:|
| Accuracy | 98.88% |
| Fake News Precision | 99% |
| Fake News Recall | 99% |
| Real News Precision | 98% |
| Real News Recall | 99% |

The model was evaluated using accuracy, precision, recall, F1-score, and a confusion matrix.

## 🚀 Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Fake-News-Detection.git
```

### 2. Navigate to the project folder

```bash
cd Fake-News-Detection
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

Windows PowerShell:

```powershell
venv\Scripts\Activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Download the dataset

Download the Kaggle Fake and Real News Dataset and place:

- `Fake.csv`
- `True.csv`

inside the `dataset/` folder.

### 7. Run the web application

```bash
streamlit run app.py
```

The application will open in your browser at:

```text
http://localhost:8501
```

## 🔮 Future Improvements

- Integrate real-time news verification.
- Add news source credibility analysis.
- Experiment with advanced NLP models.
- Improve generalization using independent datasets.
- Deploy the application online.

## ⚠️ Disclaimer

This application provides machine learning-based predictions. It does not independently verify the factual accuracy of news articles. Predictions should not be treated as definitive fact-checking results.

## 👩‍💻 Project Information

**Project Name:** TruthLens – Fake News Detection System

**Domain:** Machine Learning and Natural Language Processing

**Algorithm:** Logistic Regression

**Interface:** Streamlit

---

⭐ If you find this project useful, consider giving the repository a star!