```python
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Urdu-English Word Classifier",
    page_icon="🔤",
    layout="wide"
)

# --------------------------------------------------
# MODEL CONFIGURATION
# --------------------------------------------------

MODEL_NAME = "Minahil-BSCS/urdu-eng-xlm-roberta"

LABELS = {
    0: "URD",
    1: "ENG"
}

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)
    model.eval()

    return tokenizer, model, device


# --------------------------------------------------
# APP TITLE
# --------------------------------------------------

st.title("🔤 Urdu-English Word Classifier")

st.write(
    "Enter a Roman Urdu / English sentence and the trained "
    "XLM-RoBERTa model will classify each word as URD or ENG."
)

# --------------------------------------------------
# INPUT
# --------------------------------------------------

sentence = st.text_area(
    "Enter your sentence:",
    placeholder="Example: Main ne breakfast nahi kiya so I am really hungry"
)

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if st.button("Classify Words"):

    if not sentence.strip():

        st.warning("Please enter a sentence first.")

    else:

        try:

            with st.spinner("Loading model..."):

                tokenizer, model, device = load_model()

            words = sentence.split()

            inputs = tokenizer(
                words,
                is_split_into_words=True,
                return_tensors="pt",
                truncation=True
            )

            inputs = {
                key: value.to(device)
                for key, value in inputs.items()
            }

            with torch.no_grad():

                outputs = model(**inputs)

            predictions = torch.argmax(
                outputs.logits,
                dim=-1
            )[0]

            word_ids = inputs["input_ids"]

            original_word_ids = tokenizer(
                words,
                is_split_into_words=True
            ).word_ids()

            results = []

            previous_word_id = None

            for token_index, word_id in enumerate(original_word_ids):

                if word_id is None:
                    continue

                if word_id != previous_word_id:

                    predicted_label = LABELS[
                        predictions[token_index].item()
                    ]

                    results.append(
                        {
                            "Word": words[word_id],
                            "Prediction": predicted_label
                        }
                    )

                previous_word_id = word_id

            # --------------------------------------------------
            # DISPLAY RESULTS
            # --------------------------------------------------

            st.subheader("Classification Results")

            for result in results:

                if result["Prediction"] == "URD":
                    st.success(
                        f"{result['Word']} → URD"
                    )
                else:
                    st.info(
                        f"{result['Word']} → ENG"
                    )

            # --------------------------------------------------
            # SUMMARY
            # --------------------------------------------------

            urd_count = sum(
                1 for r in results
                if r["Prediction"] == "URD"
            )

            eng_count = sum(
                1 for r in results
                if r["Prediction"] == "ENG"
            )

            st.subheader("Summary")

            col1, col2 = st.columns(2)

            with col1:
                st.metric("URD Words", urd_count)

            with col2:
                st.metric("ENG Words", eng_count)

        except Exception as e:

            st.error(
                f"An error occurred while loading or using the model: {e}"
            )
```
