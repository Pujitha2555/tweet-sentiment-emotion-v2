import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="Tweet Sentiment & Emotion", page_icon="💙")
st.title("💙 Tweet Sentiment & Emotion Detection")
st.write("Deep Learning Based Tweet Sentiment Analysis and Emotion Detection")

@st.cache_resource
def load_model():
    return pipeline("text-classification", model="SamLowe/roberta-base-go_emotions", top_k=None)

model = load_model()

tweet = st.text_area("Type any Tweet here", placeholder="I love this movie, so happy!")

if st.button("✨ Analyze Tweet"):
    if not tweet.strip():
        st.warning("Please type a tweet first!")
    else:
        with st.spinner("Analyzing..."):
            results = model(tweet)[0]
            results = sorted(results, key=lambda x: x['score'], reverse=True)
            top = results[0]
            emotion = top['label']
            conf = round(top['score']*100, 2)
            positive = ['admiration','amusement','approval','caring','desire','excitement','gratitude','joy','love','optimism','pride','relief']
            negative = ['anger','annoyance','disappointment','disapproval','disgust','embarrassment','fear','grief','nervousness','remorse','sadness']
            sentiment = "Positive" if emotion in positive else "Negative" if emotion in negative else "Neutral"
            st.success(f"**Emotion:** {emotion} | **Confidence:** {conf}%")
            st.info(f"**Sentiment:** {sentiment}")
            st.progress(top['score'])
            st.write("Top 3 Emotions:")
            for r in results[:3]:
                st.write(f"- {r['label']}: {round(r['score']*100,1)}%")
