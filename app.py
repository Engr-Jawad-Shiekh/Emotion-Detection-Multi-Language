import streamlit as st
import altair as alt
import plotly.express as px
import pandas as pd
import numpy as np
from datetime import datetime
import joblib
from track_utils import (
    create_page_visited_table,
    add_page_visited_details,
    view_all_page_visited_details,
    add_prediction_details,
    view_all_prediction_details,
    create_emotionclf_table,
    IST
)

# ------------------- LOAD MODEL -------------------
pipe_lr = joblib.load(open("./models/emotion_classifier_pipe_lr.pkl", "rb"))

# ------------------- PREDICTION FUNCTIONS -------------------
def predict_emotions(docx):
    results = pipe_lr.predict([docx])
    return results[0]

def get_prediction_proba(docx):
    results = pipe_lr.predict_proba([docx])
    return results

# ------------------- EMOTION DICTIONARIES -------------------
emotions_emoji_dict = {
    "anger": "😠",
    "disgust": "🤮",
    "fear": "😨😱",
    "happy": "🤗",
    "joy": "😂",
    "neutral": "😐",
    "sad": "😔",
    "sadness": "😔",
    "shame": "😳",
    "surprise": "😮"
}

# Urdu translations for emotions
emotions_urdu_dict = {
    "anger": "غصہ",
    "disgust": "نفرت",
    "fear": "خوف",
    "happy": "خوش",
    "joy": "خوشی",
    "neutral": "غیر جانبدار",
    "sad": "اداس",
    "sadness": "اداسی",
    "shame": "شرمندگی",
    "surprise": "حیرت"
}

# ------------------- MAIN APP -------------------
def main():
    st.title("Emotion Classifier App (English + Urdu)")
    menu = ["Home", "Monitor", "About"]
    choice = st.sidebar.selectbox("Menu", menu)

    create_page_visited_table()
    create_emotionclf_table()

    if choice == "Home":
        add_page_visited_details("Home", datetime.now(IST))
        st.subheader("Emotion Detection in Text (with Urdu Translation)")

        with st.form(key='emotion_clf_form'):
            raw_text = st.text_area("Type your text here:")
            submit_text = st.form_submit_button(label='Submit')

        if submit_text:
            col1, col2 = st.columns(2)

            prediction = predict_emotions(raw_text)
            probability = get_prediction_proba(raw_text)

            add_prediction_details(raw_text, prediction, np.max(probability), datetime.now(IST))

            with col1:
                st.success("Original Text")
                st.write(raw_text)

                st.success("Prediction Result")
                emoji_icon = emotions_emoji_dict.get(prediction, "❓")
                urdu_translation = emotions_urdu_dict.get(prediction, "نامعلوم")

                st.markdown(f"### {emoji_icon} **{prediction.capitalize()}** — ({urdu_translation})")
                st.write(f"Confidence: **{np.max(probability):.2f}**")

            with col2:
                st.success("Prediction Probability")
                proba_df = pd.DataFrame(probability, columns=pipe_lr.classes_)
                proba_df_clean = proba_df.T.reset_index()
                proba_df_clean.columns = ["Emotion", "Probability"]

                fig = alt.Chart(proba_df_clean).mark_bar().encode(
                    x='Emotion',
                    y='Probability',
                    color='Emotion'
                )
                st.altair_chart(fig, use_container_width=True)

    elif choice == "Monitor":
        add_page_visited_details("Monitor", datetime.now(IST))
        st.subheader("📊 Monitor App")

        with st.expander("Page Metrics"):
            page_visited_details = pd.DataFrame(view_all_page_visited_details(), columns=['Page Name', 'Time of Visit'])
            st.dataframe(page_visited_details)

            pg_count = page_visited_details['Page Name'].value_counts().rename_axis('Page Name').reset_index(name='Counts')
            c = alt.Chart(pg_count).mark_bar().encode(x='Page Name', y='Counts', color='Page Name')
            st.altair_chart(c, use_container_width=True)

            p = px.pie(pg_count, values='Counts', names='Page Name')
            st.plotly_chart(p, use_container_width=True)

        with st.expander('Emotion Classifier Metrics'):
            df_emotions = pd.DataFrame(view_all_prediction_details(), columns=['Rawtext', 'Prediction', 'Probability', 'Time_of_Visit'])
            st.dataframe(df_emotions)

            prediction_count = df_emotions['Prediction'].value_counts().rename_axis('Prediction').reset_index(name='Counts')
            pc = alt.Chart(prediction_count).mark_bar().encode(x='Prediction', y='Counts', color='Prediction')
            st.altair_chart(pc, use_container_width=True)

    else:
        add_page_visited_details("About", datetime.now(IST))
        st.subheader("About This App")
        st.write("""
        This Emotion Detection App identifies the emotional tone of text in **English** 
        and provides its **Urdu translation** with an emoji for better understanding.
        """)
        st.markdown("---")
        st.info("Developed with ❤️ using Streamlit, Altair, and Plotly")

# ------------------- RUN APP -------------------
if __name__ == '__main__':
    main()
