import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import random
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Page configuration
st.set_page_config(page_title="MasterChat AI Engine", layout="wide")
st.title("🤖 MasterChat Edge AI Engine")

# Tabbed Interface Layout
tab1, tab2 = st.tabs(["📊 Data & Training Matrix", "💬 MasterChat Hub"])

# Helper Function: Simple Markov Chain Text Generator for Custom Text AI
def train_markov_chain(text):
    words = text.split()
    if len(words) < 2:
        return {}
    chain = {}
    for i in range(len(words) - 1):
        current_word = words[i]
        next_word = words[i+1]
        if current_word not in chain:
            chain[current_word] = []
        chain[current_word].append(next_word)
    return chain

def generate_markov_text(chain, num_words=30):
    if not chain:
        return "MasterChat hasn't been trained on any text data yet!"
    word = random.choice(list(chain.keys()))
    sentence = [word]
    for _ in range(num_words - 1):
        if word in chain and chain[word]:
            word = random.choice(chain[word])
            sentence.append(word)
        else:
            word = random.choice(list(chain.keys()))
            sentence.append(word)
    return " ".join(sentence)

# ==========================================
# TAB 1: CUSTOM DATA INGESTION & TRAINING
# ==========================================
with tab1:
    st.header("1. Train MasterChat's Predictive Matrix")
    st.write("Upload any CSV spreadsheet to feed custom analytical data into MasterChat's pattern recognition layer.")
    
    uploaded_csv = st.file_uploader("Drop your analytical dataset here (.csv format)", type=["csv"], key="csv_upload")
    
    if uploaded_csv is not None:
        df = pd.read_csv(uploaded_csv)
        st.success("File successfully parsed into MasterChat memory!")
        st.dataframe(df.head(10))
        
        all_columns = df.columns.tolist()
        target_column = st.selectbox("Select the column MasterChat should learn to PREDICT (Target):", all_columns)
        
        remaining_columns = [col for col in all_columns if col != target_column]
        feature_columns = st.multiselect("Select the columns MasterChat should read as INPUTS (Features):", remaining_columns, default=remaining_columns[:2])
        
        if len(feature_columns) > 0:
            if st.button("🚀 Train MasterChat Predictor"):
                with st.spinner("Fitting mathematical decision trees..."):
                    X = df[feature_columns]
                    y = df[target_column]
                    X = pd.get_dummies(X, drop_first=True)
                    
                    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                    
                    custom_model = RandomForestClassifier(n_estimators=25, max_depth=6, random_state=42)
                    custom_model.fit(X_train, y_train)
                    
                    st.session_state['custom_rf'] = custom_model
                    st.session_state['feature_names'] = X.columns.tolist()
                    st.success("Predictive model optimization complete!")
                    
        if 'custom_rf' in st.session_state:
            st.divider()
            st.subheader("🔮 MasterChat Inference Unit")
            st.write("Manually override input variables to generate a mathematical prediction:")
            
            user_inputs = {}
            for col in st.session_state['feature_names']:
                user_inputs[col] = st.number_input(f"Value for input [{col}]:", value=0.0)
                
            if st.button("Execute Live Predictive Analysis"):
                input_vector = np.array([list(user_inputs.values())])
                prediction = st.session_state['custom_rf'].predict(input_vector)
                st.metric(label="MasterChat Structural Output", value=str(prediction))

# ==========================================
# TAB 2: MASTERCHAT INTERACTION & CREATION
# ==========================================
with tab2:
    st.header("2. Custom Ingestion Chat & Visual Generation")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("💬 Train MasterChat Vocabulary")
        st.write("Upload a custom raw text file (.txt) to define how MasterChat communicates.")
        
        uploaded_txt = st.file_uploader("Upload linguistic source text (.txt)", type=["txt"], key="txt_upload")
        
        if uploaded_txt is not None:
            raw_text = uploaded_txt.read().decode("utf-8")
            st.info(f"Target file analyzed: {len(raw_text)} text characters loaded.")
            
            if st.button("🧠 Compile Language Transition Matrix"):
                with st.spinner("Processing token pathways..."):
                    st.session_state['text_chain'] = train_markov_chain(raw_text)
                    st.success("MasterChat language matrices updated!")
        
        st.divider()
        st.write("**Interactive Interface Prompt**")
        chat_prompt = st.text_input("Ping MasterChat with a starter word sequence:", placeholder="Hello...")
        
        if st.button("Query MasterChat Engine"):
            if 'text_chain' in st.session_state:
                with st.spinner("Synthesizing vocabulary paths..."):
                    generated_output = generate_markov_text(st.session_state['text_chain'], num_words=45)
                    st.markdown(f"**MasterChat:**\n\n> *...{generated_output}...*")
            else:
                st.warning("MasterChat needs a text reference file uploaded above before it can talk back!")

    with col2:
        st.subheader("🎨 MasterChat Generative Rendering Unit")
        st.write("Manipulate structural grid coefficients to synthesize static algorithmic graphics or video sequence matrices locally on your Pi 5 CPU.")
        
        visual_seed = st.number_input("Adjust pattern deformation modifier value:", min_value=1, max_value=100, value=7)
        media_mode = st.selectbox("Select Rendering Output Medium:", ["Synthesize Pattern Canvas", "Render Video Loop Matrix"])
        
        if st.button("🎬 Fire Rendering Engines"):
            with st.spinner("Calculating array geometry..."):
                x_space = np.linspace(-2 * np.pi, 2 * np.pi, 300)
                y_space = np.linspace(-2 * np.pi, 2 * np.pi, 300)
                X_grid, Y_grid = np.meshgrid(x_space, y_space)
                
                if media_mode == "Synthesize Pattern Canvas":
                    Z_grid = np.sin(X_grid * visual_seed / 5) * np.cos(Y_grid * visual_seed / 3) + np.sin(np.sqrt(X_grid**2 + Y_grid**2))
                    
                    fig, ax = plt.subplots(figsize=(5, 5))
                    ax.imshow(Z_grid, cmap='twilight_shifted', extent=[-2*np.pi, 2*np.pi, -2*np.pi, 2*np.pi])
                    ax.axis('off')
                    st.pyplot(fig)
                    st.success("Static matrix pattern completely rendered by your MasterChat core hardware.")
                    
                else:
                    st.write("Compiling rendering sequence pipeline...")
                    progress_bar = st.progress(0)
                    frame_placeholder = st.empty()
                    
                    for frame in range(1, 11):
                        phase_shift = frame * (np.pi / 5)
                        Z_grid = np.sin(X_grid * visual_seed / 10 + phase_shift) * np.cos(Y_grid * visual_seed / 10 + phase_shift)
                        
                        fig, ax = plt.subplots(figsize=(4, 4))
                        ax.imshow(Z_grid, cmap='magma')
                        ax.axis('off')
                        
                        frame_placeholder.pyplot(fig)
                        plt.close(fig)
                        progress_bar.progress(frame * 10)
                        time.sleep(0.1)
                        
                    st.success("Frame animation compiled and displayed locally.")
