import pandas as pd
import string
import nltk
import streamlit as st

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression


nltk.download('punkt')
nltk.download('stopwords')

try:
    nltk.download('punkt_tab')
except:
    pass


st.set_page_config(
    page_title="Emotion Detection",
    page_icon=""
)

st.title("Emotion Detection App")


df = pd.read_csv(
    "nlp.txt",
    sep=";",
    header=None,
    names=["text", "emotion"]
)


unique_emotions = df["emotion"].unique()

emotion_numbers = {}

for i, emotion in enumerate(unique_emotions):
    emotion_numbers[emotion] = i

df["emotion"] = df["emotion"].map(emotion_numbers)


df["text"] = df["text"].str.lower()

df["text"] = df["text"].apply(
    lambda x: x.translate(
        str.maketrans('', '', string.punctuation)
    )
)

stopword = set(stopwords.words("english"))

def remove_stopwords(text):
    words = word_tokenize(text)

    cleaned_words = []

    for word in words:
        if word not in stopword:
            cleaned_words.append(word)

    return " ".join(cleaned_words)

df["text"] = df["text"].apply(remove_stopwords)


X = df["text"]
Y = df["emotion"]

X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42
)


vectorizer = CountVectorizer()

X_train_vectorized = vectorizer.fit_transform(X_train)


model = LogisticRegression(max_iter=1000)

model.fit(X_train_vectorized, Y_train)


reverse_emotion = {}

for emotion, number in emotion_numbers.items():
    reverse_emotion[number] = emotion


user_text = st.text_area(
    "Enter Text",
    height=150
)


if st.button("Predict Emotion"):

    if user_text.strip() == "":
        st.warning("Please enter some text.")
    else:

        processed_text = user_text.lower()

        processed_text = processed_text.translate(
            str.maketrans('', '', string.punctuation)
        )

        processed_text = remove_stopwords(processed_text)

        text_vector = vectorizer.transform(
            [processed_text]
        )

        prediction = model.predict(text_vector)

        emotion = reverse_emotion[prediction[0]]

        st.success(f"Predicted Emotion: {emotion}")