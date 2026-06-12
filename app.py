import streamlit as st
import numpy as np
import pickle

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


# Load model
model = load_model("next_word_model.keras")

# Load tokenizer
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# Load max sequence length
with open("max_sequence_len.pkl", "rb") as f:
    max_sequence_len = pickle.load(f)


def predict_next_word(text):

    token_list = tokenizer.texts_to_sequences([text])[0]

    token_list = pad_sequences(
        [token_list],
        maxlen=max_sequence_len - 1,
        padding='pre'
    )

    predicted = np.argmax(
        model.predict(token_list, verbose=0),
        axis=-1
    )[0]

    for word, index in tokenizer.word_index.items():
        if index == predicted:
            return word

    return "Word not found"


# Streamlit UI

st.set_page_config(
    page_title="Next Word Predictor",
    page_icon="🤖"
)

st.title("🤖 Next Word Prediction")
st.write("Enter a sentence and predict the next word.")

input_text = st.text_input(
    "Input Text",
    placeholder="I love machine"
)

if st.button("Predict"):

    if input_text.strip() == "":
        st.warning("Please enter some text.")
    else:
        next_word = predict_next_word(input_text)

        st.success(
            f"Predicted Next Word: {next_word}"
        )