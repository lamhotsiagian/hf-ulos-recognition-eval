import streamlit as st
from PIL import Image
import torch
from transformers import AutoImageProcessor, ViTForImageClassification


# =========================
# CONFIG
# =========================
# Local model folder (already downloaded)
MODEL_ID = "./models/ulos-vit"

ID2LABEL = {
    0: "Ulos Ragihotang",
    1: "Ulos Mangiring",
    2: "Ulos Mangidup",
}


# =========================
# LOAD MODEL (cached)
# =========================
@st.cache_resource
def load_model():
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = ViTForImageClassification.from_pretrained(MODEL_ID)
    model.eval()
    return processor, model


# =========================
# PREDICTION
# =========================
def predict_local(image: Image.Image):
    processor, model = load_model()

    # Preprocess
    inputs = processor(images=image, return_tensors="pt")

    # Inference
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1)[0]

    # Map IDs -> Names (forcing FRIENDLY NAMES)
    results = []
    for idx, prob in enumerate(probs):
        label = ID2LABEL.get(idx, f"Label {idx}")  # fallback if missing
        results.append(
            {"label": label, "score": float(prob)}
        )

    # Sort
    results.sort(key=lambda x: x["score"], reverse=True)
    return results


# =========================
# STREAMLIT UI
# =========================
def main():
    st.title("🧵 Ulos Recognition – Local Transformers Demo")

    st.write(
        "Upload an image of an Ulos cloth and this app will predict the type "
        "using a ViT image classifier loaded locally."
    )

    uploaded = st.file_uploader(
        "Upload an Ulos image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded is not None:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded Image", use_column_width=True)

        if st.button("Predict"):
            with st.spinner("Predicting..."):
                outputs = predict_local(image)

            st.subheader("🔮 Top Predictions")

            for o in outputs[:5]:
                st.write(f"• **{o['label']}** – `{o['score']:.3f}`")

            st.caption("Model source: " + MODEL_ID)


if __name__ == "__main__":
    main()
