import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="Tweet Sentiment & Emotion", page_icon="💙")
st.title("💙 Tweet Sentiment & Emotion Detection")
st.write("Deep Learning Based Tweet Sentiment Analysis and Emotion Detection")

# ===== HINDI + TELUGU SUPPORT =====
LANG_WORDS = {
    "joy": ["खुश", "पसंद", "बढ़िया", "मजा", "शानदार", "अच्छा", "मस्त",
            "సంతోషం", "సంతోషంగా", "బాగున్నాయి", "ఇష్టం", "బాగుంది", "సంతోష",
            "khush", "pasand", "santosh", "santoshanga", "bagundi"],
    "love": ["प्यार", "प्रेम", "मोहब्बत",
             "ప్రేమ", "ఇష్టం",
             "pyar", "prem", "prema"],
    "anger": ["गुस्सा", "नाराज", "खराब", "बकवास", "गुस्से",
              "కోపం", "కోపంగా", "చెడిపోయాయి", "చెత్త",
              "gussa", "kopam", "kopanga"],
    "sadness": ["उदास", "दुख", "रोना", "अकेला", "दुखी",
                "బాధ", "బాధగా", "ఏడుపు", "ఒంటరి",
                "udas", "dukh", "badha", "badhaga"],
    "fear": ["डर", "डरावना", "चिंता", "घबराहट",
             "భయం", "భయంగా", "చింత",
             "dar", "bhayam", "bhayamga"],
    "surprise": ["वाह", "अरे", "कमाल", "हैरान",
                 "వావ్", "అరే", "ఆశ్చర్యం",
                 "wah", "are", "vav"],
    "disgust": ["घिनौना", "गंदा", "घृणा",
                "అసహ్యం", "చెత్త",
                "ghinona", "asahyam"],
    "neutral": ["ठीक", "सामान्य",
                "సాధారణం", "సరే",
                "theek", "sare"],
}

def check_indian_language(tweet):
    t = tweet.lower()
    for emotion, words in LANG_WORDS.items():
        for w in words:
            if w.lower() in t:
                return emotion
    return None

@st.cache_resource
def load_model():
    return pipeline("text-classification", model="SamLowe/roberta-base-go_emotions", top_k=None)

model = load_model()

tweet = st.text_area("Type any Tweet here", placeholder="I love this movie, so happy! / मुझे यह दिन बहुत पसंद है / నాకు ఈ రోజు చాలా సంతోషంగా ఉంది!")

if st.button("✨ Analyze Tweet"):
    if not tweet.strip():
        st.warning("Please type a tweet first!")
    else:
        with st.spinner("Analyzing..."):
            indian_emotion = check_indian_language(tweet)

            if indian_emotion:
                results = [{"label": indian_emotion, "score": 0.95}]
            else:
                results = model(tweet)[0]
                results = sorted(results, key=lambda x: x['score'], reverse=True)

            top = results[0]
            emotion = top['label']
            conf = round(top['score']*100, 2)

            positive = ['admiration', 'amusement', 'approval', 'caring', 'desire', 'excitement', 'gratitude', 'joy', 'love', 'optimism', 'pride', 'relief']
            negative = ['anger', 'annoyance', 'disappointment', 'disapproval', 'disgust', 'embarrassment', 'fear', 'grief', 'nervousness', 'remorse', 'sadness']
            sentiment = "Positive" if emotion in positive else "Negative" if emotion in negative else "Neutral"

            st.success(f"**Emotion:** {emotion} | **Confidence:** {conf}%")
            st.info(f"**Sentiment:** {sentiment}")
            st.write("Top 3 Emotions:")
            st.progress(top['score'])
            for r in results[:3]:
                st.write(f"{r['label']}: {round(r['score']*100,1)}%")
