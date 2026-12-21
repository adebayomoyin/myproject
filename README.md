# Machine Learning & AI Projects

Projects from my MSc in Artificial Intelligence, covering classical machine learning,
natural language processing, deep learning and reinforcement learning.

| Project | What it does | Techniques |
|---|---|---|
| [Fraud Detection](fraud-detection/) | Flags fraudulent mobile-money transactions | EDA, class balancing, scaling, PCA, Decision Tree, Random Forest, SVM, grid search |
| [Tweet Classification](tweet-sentiment/) | Flags racist or sexist tweets | Text cleaning, lemmatisation, TF-IDF, class-weighted SVM |
| [Amazon Review Sentiment (LSTM)](amazon-review-sentiment-lstm/) | Predicts whether a product review is positive or negative | Text preprocessing, tokenisation, word embeddings, LSTM, dropout, L2, early stopping |
| [Diabetes Prediction](diabetes-classification/) | Predicts diabetes from 8 health measurements | Keras functional API, per-feature normalisation, dropout, early stopping, ROC AUC |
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

## Skills

Python · pandas · NumPy · scikit-learn · TensorFlow / Keras · TF-Agents · NLTK · matplotlib · seaborn
