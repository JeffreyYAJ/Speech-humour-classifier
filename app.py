import streamlit as st
import torch

st.title("🇨🇲 Analyseur de Sentiment Camfranglais")
st.write("Entre un texte en Camfranglais pour analyser son sentiment")

text_input = st.text_area(
    "Ton texte ici",
    placeholder="Ex: Ce film-là e bon na, je di pas!"
)

if st.button("Analyser"):
    if text_input.strip():

        tokens = full_pipeline(text_input)
        cleaned = ' '.join(tokens)

        # Prédiction (avec ton modèle entraîné)
        # pred = model.predict([cleaned])
        # Pour la démo :
        pred = "positif"  # remplace par ta prédiction réelle

        emojis = {"positif": "😊", "neutre": "😐", "negatif": "😠"}
        colors = {"positif": "green", "neutre": "orange", "negatif": "red"}

        st.markdown(f"### Sentiment : :{colors[pred]}[{emojis[pred]} {pred.upper()}]")
        st.write(f"**Tokens extraits :** `{tokens}`")
    else:
        st.warning("Entre un texte d'abord !")
