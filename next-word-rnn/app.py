"""Streamlit interfeysi: berilgan kontekstdan keyingi so'zni topish."""

from pathlib import Path

import streamlit as st
import torch

from src.model import NextWordRNN
from src.text_utils import tokenize

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "next_word_rnn.pth"

st.set_page_config(page_title="NextWord — RNN", page_icon="✍️", layout="centered")
st.title("✍️ Keyingi so‘zni bashorat qilish")
st.write("RNN modeliga matn ketma-ketligini kiriting. Model undan keyin kelishi mumkin bo‘lgan so‘zlarni ehtimolliklari bilan ko‘rsatadi.")


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None, None, 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    vocab = checkpoint["vocab"]
    model = NextWordRNN(len(vocab), checkpoint["embedding_dim"], checkpoint["hidden_size"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, (vocab, device), checkpoint["context_size"]


model, config, context_size = load_model()
if model is None:
    st.warning("Hali model yo‘q. Avval terminalda modelni o‘qiting:")
    st.code("python -m src.train", language="powershell")
else:
    vocab, device = config
    index_to_word = {index: word for word, index in vocab.items()}
    text = st.text_input("Matn ketma-ketligi", "suniy intellekt")
    top_k = st.slider("Ko‘rsatiladigan variantlar", 1, 10, 5)
    if st.button("Keyingi so‘zni topish", type="primary"):
        tokens = tokenize(text)
        if not tokens:
            st.error("Iltimos, matn kiriting.")
        else:
            context = tokens[-context_size:]
            ids = [vocab.get(word, 0) for word in context]
            if len(ids) < context_size:
                ids = [0] * (context_size - len(ids)) + ids
            with torch.inference_mode():
                probabilities = torch.softmax(model(torch.tensor([ids], dtype=torch.long, device=device)), dim=-1)[0]
                values, indexes = torch.topk(probabilities, min(top_k, len(vocab)))
            st.subheader(f"Bashorat: **{index_to_word.get(indexes[0].item(), '<unk>')}**")
            for value, index in zip(values.tolist(), indexes.tolist()):
                word = index_to_word.get(index, "<unk>")
                st.progress(value, text=f"{word} · {value:.1%}")
            if 0 in ids:
                st.caption("Kontekstdagi ayrim so‘zlar o‘quv matnida uchramagan; ular <unk> sifatida ko‘rildi.")

with st.expander("Model qanday ishlaydi?"):
    st.write("Matn so‘z tokenlariga ajratiladi. Har bir o‘quv namunasi oldingi N ta so‘zni olib, undan keyingi so‘zni yorliq qiladi. Embedding qatlamidan so‘ng oddiy RNN kontekstni kodlaydi; softmax ehtimolliklari eng mos keyingi so‘zlarni beradi.")
