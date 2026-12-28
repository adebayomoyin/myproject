# Machine Learning & AI Projects

Projects from my MSc in Artificial Intelligence and my own practice, covering classical machine learning,
natural language processing, time series forecasting, computer vision, deep learning and reinforcement learning.

| Project | What it does | Techniques |
|---|---|---|
| [Fraud Detection](fraud-detection/) | Flags fraudulent mobile-money transactions | EDA, class balancing, scaling, PCA, Decision Tree, Random Forest, SVM, grid search |
| [Tweet Classification](tweet-sentiment/) | Flags racist or sexist tweets | Text cleaning, lemmatisation, TF-IDF, class-weighted SVM |
| [Amazon Review Sentiment (LSTM)](amazon-review-sentiment-lstm/) | Predicts whether a product review is positive or negative | Text preprocessing, tokenisation, word embeddings, LSTM, dropout, L2, early stopping |
| [Heart Rate Forecasting](heart-rate-forecasting/) | Forecasts minute-by-minute heart rate from a wearable patch | Chronological split, outlier handling, ADF/KPSS tests, ARIMA, walk-forward evaluation vs naive baseline |
| [Diabetes Prediction](diabetes-classification/) | Predicts diabetes from 8 health measurements | Keras functional API, per-feature normalisation, dropout, early stopping, ROC AUC |
| [Stroke Prediction](stroke-prediction/) | Predicts stroke from 10 health and lifestyle factors | Stratified split, leakage-free imputation, baseline comparison, logistic regression vs random forest, recall vs accuracy |
| [Skin Type Classifier](skin-type-classifier/) (own experiment) | Tests whether oily, dry and normal skin can be told apart from photos. It did not beat the baseline | MobileNetV2 transfer learning, duplicate-safe split, baseline comparison, accuracy by skin tone |
| [SQL Practice: Stroke Data](sql-practice-stroke-data/) (learning) | Answers a ward manager's questions about 5,110 patients | SQL, SQLite, filtering, counts and rates, GROUP BY |
| [Cats vs Dogs CNN](cats-vs-dogs-cnn/) | Tells photos of cats from photos of dogs | CNN, data augmentation, dropout, early stopping, held-out test set, confusion matrix |
| [Fashion-MNIST Classifier](fashion-mnist-classifier/) | Recognises 10 types of clothing from images | Fully connected neural network, early stopping, training curves |
| [CartPole DQN](cartpole-dqn/) | Teaches an agent to balance a pole on a cart | Deep Q-Network, replay buffer, TF-Agents |

## Running the projects

Each folder has its own README with what it does and how to run it.
The notebooks open directly in Google Colab using the badge at the top of each one.
To run locally:

```bash
pip install -r requirements.txt
```

Datasets are not stored in this repository. Each notebook downloads its data automatically
(public copies, no logins needed), so the projects run top to bottom in Colab with no setup.
The exception is Heart Rate Forecasting, whose patient recording is not public: see its README.

## Skills

Python · SQL (learning) · pandas · NumPy · scikit-learn · TensorFlow / Keras · statsmodels · TF-Agents · NLTK · matplotlib · seaborn
