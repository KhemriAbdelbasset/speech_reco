import nltk
import streamlit as st
import speech_recognition as sr
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
import string
from nltk.stem import WordNetLemmatizer

# Download required NLTK data (run once)
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

# Load dataset
with open('text.txt', 'r', encoding='utf-8') as file:
    data = file.read()

# Preprocessing
sentences = sent_tokenize(data)
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

corpus = []

for sentence in sentences:
    words = word_tokenize(sentence.lower())
    words = [word for word in words if word not in stop_words 
             and word not in string.punctuation and word.isalpha()]
    words = [lemmatizer.lemmatize(word) for word in words]
    corpus.append(words)

# Speech recognition function
def sp_recognition():
    recognizer = sr.Recognizer()

    try:
        with sr.Microphone() as source:
            st.info('Speak now...')
            audio = recognizer.listen(source)

            text = recognizer.recognize_google(audio)
            return text

    except sr.UnknownValueError:
        return "Error: Could not understand audio"
    except sr.RequestError:
        return "Error: API unavailable"
    except Exception:
        return "Error: Cannot transcribe the audio"

# Similarity function
def similarity(text):
    words2 = word_tokenize(text.lower())
    words2 = [word for word in words2 if word not in stop_words 
              and word not in string.punctuation and word.isalpha()]
    words2 = [lemmatizer.lemmatize(word) for word in words2]

    ratio = 0
    best_sentence = ""

    for i, sentence in enumerate(corpus):
        intersection = set(sentence).intersection(set(words2))
        union = set(sentence).union(set(words2))

        if len(union) == 0:
            continue

        score = len(intersection) / len(union)

        if score > ratio:
            ratio = score
            best_sentence = sentences[i]

    return best_sentence if best_sentence else "Sorry, I couldn't find a relevant answer."

# Streamlit app
def main():
    st.title("Speech-Enabled Chatbot")

    input_method = st.selectbox("Select input method", ["Text", "Speech"])

    # Text input
    if input_method == "Text":
        user_text = st.text_input("Enter your question")

        if st.button("Ask"):
            if user_text:
                response = similarity(user_text)
                st.success(response)

    # Speech input
    else:
        if st.button("Start Recording"):
            speech_text = sp_recognition()

            if speech_text.startswith("Error"):
                st.error(speech_text)
            else:
                st.write(f"You said: {speech_text}")
                response = similarity(speech_text)
                st.success(response)

# Run app
if __name__ == "__main__":
    main()