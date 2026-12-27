import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "henryhale/Kintu-4.0-Qwen2.5-0.5B-Instruct"
# Same system prompt as fine-tuning; without one, Qwen's template inserts its own "You are Qwen..."
SYSTEM_PROMPT = (
    "You are a helpful, friendly assistant fluent in Luganda and English. Reply naturally in the user's "
    "language, including mixed Luganda-English (Luglish) when appropriate."
)
MAX_HISTORY = 10  # the model was fine-tuned on chats of up to 1,024 tokens, so only recent turns are sent
SUGGESTIONS = [
    "Oli otya mukwano?",
    "Njagala kufumba emmere.",
    "Wasuze otya? Leero obudde buli butya e Kampala?",
    "Network yange e-slow-inga nnyo leero, nkole ki?",
    "Mpa amagezi ku ngeri y'okutereka ssente.",
    "Owagira Arsenal oba Man U?",
]


@st.cache_resource
def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device)
    return tok, model


st.set_page_config(page_title="Kintu 4.0", page_icon="💬")
st.title("Kintu 4.0")
st.caption("Responses may be inaccurate, check important info.")

with st.sidebar:
    system = st.text_area("System prompt", SYSTEM_PROMPT, height=140)
    temperature = st.slider("Temperature", 0.1, 1.5, 0.7, 0.05)
    max_new_tokens = st.slider("Max new tokens", 16, 512, 100, 16)
    if st.button("Clear chat"):
        st.session_state.messages = []
    st.markdown(f"**Model:** [{MODEL_ID}](https://huggingface.co/{MODEL_ID})")
    st.markdown("**Code:** [henryhale/kintu4-qwen](https://github.com/henryhale/kintu4-qwen)")

with st.spinner("Loading model..."):
    tok, model = load_model()

st.session_state.setdefault("messages", [])
for m in st.session_state.messages:
    st.chat_message(m["role"]).write(m["content"])

suggested = None
suggestions = st.empty()
if not st.session_state.messages:
    with suggestions.container():
        cols = st.columns(2)
        for i, s in enumerate(SUGGESTIONS):
            if cols[i % 2].button(s, key=f"suggestion-{i}"):
                suggested = s

if prompt := st.chat_input("Type in Luganda or English") or suggested:
    suggestions.empty()  # hide the suggestions once the chat starts
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)

    history = st.session_state.messages[-MAX_HISTORY:]
    messages = ([{"role": "system", "content": system}] if system.strip() else []) + history
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(model.device)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."), torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                eos_token_id=tok.eos_token_id,
                pad_token_id=tok.pad_token_id,
            )
        reply = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        st.write(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
