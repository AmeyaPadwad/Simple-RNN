import pickle
import pandas as pd
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import sequence

from CONFIG import directories

#### Variables ####

# Directories
log_dir = directories["log_dir"]
model_dir = directories["model_dir"]

#### Loading Files ####

# Loading model
with open("word_to_index_map.pkl", "rb") as f:
    word_to_index_map = pickle.load(f)

model = load_model(f"{model_dir}/simple_rnn_model_1.keras")

#### Streamlit app ####

st.title("IMDB Movie Review Sentiment Analysis")
st.text(
    "This tool takes IMDB movie review and tell us if the review is positive or negative."
)

# User inputs
text = st.text_area("Enter review:", placeholder="Review")


# Preparing Data
def sentence_to_int_rep(sentence):
    output = []
    for word in sentence.lower().split(" "):
        int_rep = word_to_index_map.get(word, -1)
        if int_rep == -1:
            output.append(-1)
        else:
            output.append(int_rep + 3)
    return output


int_rep = sentence_to_int_rep(text)
int_rep_padded = sequence.pad_sequences([int_rep], maxlen=500)

# Predicting and Displaying prediction
prediction_prob = model.predict(int_rep_padded)

if prediction_prob > 0.5:
    st.write("### **The review is postive.**")
else:
    st.write("### **The review is negative.**")

st.write(f"### **Sentiment Score: {(prediction_prob[0][0]):.2f}**")
