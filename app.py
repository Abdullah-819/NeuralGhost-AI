import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
# Integrated Plotly for high-end interactivity
# integration processes
import time
import os
import io
import base64
from ai.preprocessing import DataPreprocessor
from ai.reconstruction import DataReconstructor
from ai.train_model import ModelTrainer
from utils.visualization import Visualizer
from utils.file_handler import FileHandler

# Page Configuration
st.set_page_config(
    page_title="NeuralGhost Pro | Liquid Glass AI",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- PRELOADER & SPLASH SCREEN LOGIC ---
# Professional branding and initialization sequence
if 'initialized' not in st.session_state:
    st.session_state['initialized'] = False

if not st.session_state['initialized']:
    placeholder = st.empty()
    with placeholder.container():
        st.markdown("""
            <style>
            .loader-container {
                position: fixed;
                top: 0;
                left: 0;
                width: 100vw;
                height: 100vh;
                background: #050505;
                display: flex;
                flex-direction: column;
                justify-content: center;
                align-items: center;
                z-index: 9999;
                font-family: 'Outfit', sans-serif;
            }
            .liquid-spinner {
                width: 100px;
                height: 100px;
                border: 5px solid rgba(0, 242, 254, 0.1);
                border-top: 5px solid #00f2fe;
                border-radius: 50%;
                animation: spin 1s cubic-bezier(0.68, -0.55, 0.265, 1.55) infinite;
                box-shadow: 0 0 30px rgba(0, 242, 254, 0.3);
                margin-bottom: 30px;
            }
            .loader-text {
                text-align: center;
                animation: fadeUp 1.5s ease-out;
            }
            .creator-name {
                background: linear-gradient(90deg, #ffffff, #4facfe);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                font-size: 2rem;
                font-weight: 800;
                margin: 0;
            }
            .creator-title {
                color: #888;
                font-size: 1.1rem;
                letter-spacing: 4px;
                text-transform: uppercase;
                margin-top: 10px;
            }
            @keyframes spin {
                0% { transform: rotate(0deg); }
                100% { transform: rotate(360deg); }
            }
            @keyframes fadeUp {
                from { opacity: 0; transform: translateY(20px); }
                to { opacity: 1; transform: translateY(0); }
            }
            </style>
            <div class="loader-container">
                <div class="liquid-spinner"></div>
                <div class="loader-text">
                    <p class="creator-name">Created By: Abdullah Rana</p>
                    <p class="creator-title">Senior MERN Stack Developer</p>
                </div>
            </div>
        """, unsafe_allow_html=True)
        time.sleep(3) # Display for 3 seconds
    placeholder.empty()
    st.session_state['initialized'] = True

# --- PREMIUM UI THEME START ---
# Custom CSS for high-end appearance
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;500;700;900&family=Space+Grotesk:wght@300;500;700&display=swap');

    /* Core Design Tokens */
    :root {
        --glass-bg: rgba(255, 255, 255, 0.03);
        --glass-border: rgba(255, 255, 255, 0.1);
        --primary-glow: #00f2fe;
        --secondary-glow: #4facfe;
        --accent-purple: #7000ff;
    }

    /* Full Page Liquid Background with Breath Animation */
    /* Implements a fluid, breathing background effect */
    .stApp {
        background: 
            radial-gradient(circle at 0% 0%, rgba(112, 0, 255, 0.15) 0%, transparent 40%),
            radial-gradient(circle at 100% 100%, rgba(0, 242, 254, 0.15) 0%, transparent 40%),
            linear-gradient(135deg, #050505 0%, #0a0a0f 100%);
        background-attachment: fixed;
        animation: gradientBreath 15s ease infinite alternate;
        font-family: 'Outfit', sans-serif;
    }

    @keyframes gradientBreath {
        0% { background-position: 0% 50%; }
        100% { background-position: 100% 50%; }
    }

    /* Liquid Glass Containers */
    .glass-card {
        background: var(--glass-bg);
        backdrop-filter: blur(25px);
        -webkit-backdrop-filter: blur(25px);
        border: 1px solid var(--glass-border);
        border-radius: 24px;
        padding: 30px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.8);
        transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
    }

    .glass-card:hover {
        border: 1px solid rgba(0, 242, 254, 0.4);
        box-shadow: 0 0 40px rgba(0, 242, 254, 0.15);
        transform: translateY(-8px);
    }

    /* Animated Liquid Header */
    .liquid-header {
        font-family: 'Space Grotesk', sans-serif;
        background: linear-gradient(to right, #ffffff 20%, #4facfe 40%, #00f2fe 60%, #ffffff 80%);
        background-size: 200% auto;
        color: #000;
        background-clip: text;
        text-fill-color: transparent;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: shine 4s linear infinite;
        font-weight: 900;
        font-size: 4.5rem;
        letter-spacing: -2px;
        line-height: 1.1;
    }

    @keyframes shine {
        to { background-position: 200% center; }
    }

    /* Neon Sidebar */
    [data-testid="stSidebar"] {
        background: rgba(5, 5, 5, 0.9) !important;
        border-right: 1px solid var(--glass-border);
        box-shadow: 10px 0 30px rgba(0,0,0,0.5);
    }

    /* Glowing Metrics */
    [data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.02);
        padding: 20px;
        border-radius: 20px;
        border-bottom: 3px solid var(--secondary-glow);
    }

    [data-testid="stMetricValue"] {
        color: #fff !important;
        text-shadow: 0 0 15px rgba(79, 172, 254, 0.8);
        font-size: 2.8rem !important;
    }

    /* Custom Liquid Button */
    .stButton>button {
        background: linear-gradient(90deg, #7000ff, #4facfe, #00f2fe);
        background-size: 200% auto;
        color: white !important;
        border-radius: 50px !important;
        padding: 15px 35px !important;
        font-weight: 700 !important;
        border: none !important;
        transition: 0.5s !important;
        box-shadow: 0 5px 20px rgba(112, 0, 255, 0.4) !important;
    }

    .stButton>button:hover {
        background-position: right center;
        box-shadow: 0 10px 40px rgba(0, 242, 254, 0.6) !important;
        transform: scale(1.05);
    }

    /* Hide redundant elements but keep sidebar toggle */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    /* Sidebar Visibility Toggle Fix */
    header {
        background-color: transparent !important;
    }
    button[kind="header"] {
        color: white !important;
        background: var(--glass-bg) !important;
        border-radius: 50% !important;
        margin: 10px !important;
    }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 8px; }
    ::-webkit-scrollbar-track { background: #050505; }
    ::-webkit-scrollbar-thumb { background: var(--glass-border); border-radius: 10px; }
    ::-webkit-scrollbar-thumb:hover { background: var(--secondary-glow); }
    </style>
    """, unsafe_allow_html=True)

# --- SESSION STATE ---
if 'dataset' not in st.session_state:
    st.session_state['dataset'] = None
if 'processed_dataset' not in st.session_state:
    st.session_state['processed_dataset'] = None

# --- SIDEBAR: LIQUID NAVIGATION ---
with st.sidebar:
    st.markdown("""
        <div style="text-align: center; padding: 20px;">
            <div style="font-size: 50px; margin-bottom: 10px;">🔮</div>
            <h1 style="color: white; font-weight: 900; margin: 0; letter-spacing: -1px;">NEURAL<span style="color: #4facfe;">GHOST</span></h1>
            <p style="color: #888; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 2px;">Core Logic Engine</p>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    menu = st.radio("SYSTEM MODULES", 
                    ["✧ Data Ingestion", "✧ Ghost Reconstruction", "✧ Pattern Analysis", "✧ Neural Prediction", "✧ Audit Exports"],
                    index=0)
    
    st.markdown("<div style='position: fixed; bottom: 20px; left: 20px; color: #444; font-size: 0.7rem;'>SYSTEM VERSION: 2.0.0-PRO</div>", unsafe_allow_html=True)

# --- MAIN ENGINE ---

if menu == "✧ Data Ingestion":
    st.markdown("<h1 class='liquid-header'>Neural Ingestion</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: #888; font-size: 1.2rem; margin-top: -20px;'>Upload and visualize the raw data stream.</p>", unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("", type=["csv", "xlsx"])
    
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.session_state['dataset'] = df
        st.success(f"Channel established with: {uploaded_file.name}")

    if st.session_state['dataset'] is not None:
        df = st.session_state['dataset']
        pre = DataPreprocessor()
        stats = pre.get_summary_stats(df)
        
        c1, c2, c3, c4 = st.columns(4)
        with c1: st.metric("SAMPLES", stats['total_rows'])
        with c2: st.metric("FEATURES", stats['total_cols'])
        with c3: st.metric("MISSING", stats['total_missing'])
        with c4: 
            p_missing = (stats['total_missing'] / (stats['total_rows'] * stats['total_cols'])) * 100
            st.metric("ENTROPY", f"{p_missing:.1f}%")

        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("### 💠 Raw Data Stream")
        st.dataframe(df.head(10), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.markdown("""
            <div class='glass-card' style='text-align: center;'>
                <h2 style='color: white;'>Waiting for Data...</h2>
                <p style='color: #888;'>The system is ready to ingest and analyze. Please upload a CSV file to begin the neural mapping process.</p>
            </div>
        """, unsafe_allow_html=True)

elif menu == "✧ Ghost Reconstruction":
    st.markdown("<h1 class='liquid-header'>Ghost Reconstruction</h1>", unsafe_allow_html=True)
    
    if st.session_state['dataset'] is not None:
        df = st.session_state['dataset']
        
        col_l, col_r = st.columns([1, 2])
        
        with col_l:
            st.markdown("### ⚙️ Imputation Parameters")
            method = st.selectbox("Imputation Algorithm", ["KNN (Recommended)", "Random Forest", "Iterative Simple"])
            
            if st.button("RECONSTRUCT DATA"):
                with st.spinner("Processing Neural Imputation..."):
                    time.sleep(1.5)
                    recon_type = 'knn' if "KNN" in method else 'random_forest'
                    reconstructor = DataReconstructor(method=recon_type)
                    df_reconstructed = reconstructor.reconstruct(df)
                    st.session_state['processed_dataset'] = df_reconstructed
                    st.toast("Success: Ghost values materialized!", icon="✨")

        with col_r:
            if st.session_state['processed_dataset'] is not None:
                st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                st.markdown("### ✅ Materialized Dataset")
                st.dataframe(st.session_state['processed_dataset'].head(15), use_container_width=True)
                csv = st.session_state['processed_dataset'].to_csv(index=False).encode('utf-8')
                st.download_button("📩 Download Liquid Dataset", csv, "reconstructed.csv", "text/csv")
                st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.warning("Data Ingestion required first.")

elif menu == "✧ Pattern Analysis":
    st.markdown("<h1 class='liquid-header'>Pattern Analysis</h1>", unsafe_allow_html=True)
    
    if st.session_state['dataset'] is not None:
        df = st.session_state['dataset']
        tabs = st.tabs(["✺ Heatmap", "✺ Clusters", "✺ Trends"])
        
        with tabs[0]:
            st.markdown("### Missing Value Matrix")
            null_data = df.isnull().astype(float)
            fig = go.Figure(data=go.Heatmap(
                z=null_data.values,
                x=null_data.columns,
                colorscale=[[0, '#050505'], [1, '#00f2fe']],
                showscale=False
            ))
            fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='white'), height=500)
            st.plotly_chart(fig, use_container_width=True)
            
        with tabs[1]:
            st.markdown("### Feature Interactions")
            num_df = df.select_dtypes(include=[np.number])
            if not num_df.empty:
                fig = px.scatter_matrix(num_df, height=700, color_discrete_sequence=['#4facfe'])
                fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='white'))
                st.plotly_chart(fig, use_container_width=True)
            
        with tabs[2]:
            st.markdown("### Column Distribution")
            col = st.selectbox("Select Target Feature", df.columns)
            fig = px.violin(df, y=col, box=True, points="all", color_discrete_sequence=['#7000ff'])
            fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='white'))
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Data required.")

elif menu == "✧ Neural Prediction":
    st.markdown("<h1 class='liquid-header'>Neural Prediction</h1>", unsafe_allow_html=True)
    
    data = st.session_state['processed_dataset'] if st.session_state['processed_dataset'] is not None else st.session_state['dataset']
    
    if data is not None:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("### 🔮 Model Synthesis")
        target = st.selectbox("Target Variable (Label)", data.columns)
        
        if st.button("SYNTHESIZE MODEL"):
            with st.spinner("Quantum Training in progress..."):
                time.sleep(2)
                trainer = ModelTrainer(data)
                _, metrics = trainer.auto_train(target)
                
                st.markdown("#### Synthesis Complete")
                m1, m2 = st.columns(2)
                score = metrics.get('score', metrics.get('accuracy', 0))
                m1.metric("CONFIDENCE", f"{score*100:.2f}%")
                m2.metric("RELIABILITY", "HIGH" if score > 0.7 else "MEDIUM")
                
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = score * 100,
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "Accuracy Index"},
                    gauge = {'axis': {'range': [None, 100]}, 'bar': {'color': "#00f2fe"}, 'bgcolor': "rgba(0,0,0,0)"}
                ))
                fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', font={'color': "white"})
                st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.error("Engine requires data to initiate prediction.")

elif menu == "✧ Audit Exports":
    st.markdown("<h1 class='liquid-header'>Audit Terminal</h1>", unsafe_allow_html=True)
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.write("Export a complete cryptographic audit log.")
    st.button("GENERATE SECURE AUDIT")
    st.markdown("</div>", unsafe_allow_html=True)

# Footer
st.markdown("<br><br><p style='text-align: center; color: #333; font-size: 0.8rem;'>NEURALGHOST QUANTUM ENGINE | 2026</p>", unsafe_allow_html=True)
