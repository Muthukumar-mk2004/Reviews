
import streamlit as st
import joblib
import re
import nltk
from nltk.stem import PorterStemmer

# Download stopwords if not already downloaded
try:
    nltk.data.find('corpora/stopwords')
except nltk.downloader.DownloadError:
    nltk.download('stopwords')

from nltk.corpus import stopwords

# Load the trained model and vectorizer
model = joblib.load('sentiment_model.joblib')
vectorizer = joblib.load('tfidf_vectorizer.joblib')

# Initialize stemmer and stop words
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

# Preprocessing function (same as in the notebook)
def preprocess(text):
    text = text.lower()
    text = re.sub('[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [stemmer.stem(w) for w in words if w not in stop_words]
    return " ".join(words)

# Prediction function (same as in the notebook)
def predict_sentiment(review):
    review = preprocess(review)
    review_vec = vectorizer.transform([review])
    return model.predict(review_vec)[0]

# Streamlit app layout
st.title('Amazon Review Sentiment Analysis')
st.write('Enter a review below to predict its sentiment (Positive, Negative, or Neutral).')

user_input = st.text_area('Enter your review here:', '')

if st.button('Analyze Sentiment'):
    if user_input:
        sentiment = predict_sentiment(user_input)
        st.write(f'Predicted Sentiment: **{sentiment}**')
    else:
        st.write('Please enter a review to analyze.')
