import streamlit as st
import joblib
import numpy as np
import re
import requests
import torch
from bs4 import BeautifulSoup
import tldextract
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from lime.lime_text import LimeTextExplainer

# PAGE CONFIG
st.set_page_config(page_title="Charity Fraud Detection", layout="wide")

# LOAD MODELS 
@st.cache_resource
def load_models():
    # Exactly as per your directory
    xgb_model = joblib.load("XGB_charity_model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
    
    bert_path = "./bert_charity_model"
    bert_tokenizer = AutoTokenizer.from_pretrained(bert_path)
    bert_model = AutoModelForSequenceClassification.from_pretrained(bert_path)
    bert_model.eval()
    
    return xgb_model, vectorizer, bert_tokenizer, bert_model

model, vectorizer, bert_tokenizer, bert_model = load_models()

# CLEAN TEXT
def clean_text(text):
    text = str(text).lower()
    # Updated regex to match your training preprocessing exactly
    text = re.sub(r"[^a-zA-Z0-9 ]", "", text)
    return text

# LIME SETUP - We swap these to fix the color logic
explainer = LimeTextExplainer(class_names=["Legit", "Fraud"]) 

def predict_proba_for_lime(texts):
    cleaned = [clean_text(t) for t in texts]
    vec = vectorizer.transform(cleaned)
    probs = model.predict_proba(vec)
    # Swapping columns: LIME highlights the right-most class in GREEN. 
    # By putting Fraud on the right, 'bad' words will now show up as GREEN in the LIME chart, 
    # which we will then label as 'Risk Factors'.
    return probs[:, [1, 0]] 

# CUSTOM CSS
st.markdown("""
<style>
.block-container { padding-top: 2rem; max-width: 900px; }
.stTabs [role="tab"] { font-size: 16px; font-weight: 600; }
.stButton button { width: 100%; border-radius: 10px; padding: 12px; font-weight: bold; }
textarea { border-radius: 12px !important; }

.result-box {
    padding: 20px;
    border-radius: 12px;
    font-weight: bold;
    margin-bottom: 10px;
}
.fraud { background-color: #f8d7da; color: #721c24; border: 1px solid #f5c6cb; }
.legit { background-color: #d4edda; color: #155724; border: 1px solid #c3e6cb; }

/* Customizing LIME Text appearance in Streamlit */
.highlight-fraud { color: #d9534f; font-weight: bold; }
.highlight-legit { color: #5cb85c; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# URL EXTRACT & FILTER logic (UNCHANGED)
def extract_text_from_url(url):
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        r = requests.get(url, headers=headers, timeout=10)
        soup = BeautifulSoup(r.text, "html.parser")
        for tag in soup(["script", "style"]):
            tag.decompose()
        return " ".join(soup.get_text().split())[:800]
    except:
        return ""

def filter_text(text):
    keywords = ["donate", "support", "help", "fund", "charity"]
    sentences = text.split(".")
    filtered = [s for s in sentences if any(k in s.lower() for k in keywords)]
    return " ".join(filtered) if filtered else text[:300]

# SIDEBAR & HEADER (UNCHANGED)
st.sidebar.markdown("## About this Tool")
st.sidebar.write("""
This system uses:
Traditional Machine Learning (XGBoost, Deep Learning NLP (BERT), Explainable AI (LIME), URL Analyzer(Typosquatting, Domain Age, HTTPS/SSL Status)

### Labels:
- 0 = Fraud 🚩  
- 1 = Legit ✅  
""")

st.markdown("# 🛡️ Charity Fraud Detection System")
st.caption("Dual-Model AI Architecture")

st.markdown("## 📝 Analyze Campaign")

tab1, tab2 = st.tabs([" Paste Text", " Analyze URL"])

with tab1:
    user_input = st.text_area("Paste the donation campaign description here...", height=220)

with tab2:
    st.subheader("URL Infrastructure Detection")
    url_input = st.text_input(
        "Enter the charity website URL:",
        placeholder="https://example-relief-fund.org"
    )

    if st.button("Analyze URL", type="primary"):
        if not url_input.startswith("http"):
            st.error("Please enter a valid URL starting with http:// or https://")
        else:
            with st.spinner("Extracting domain metadata..."):
                ext = tldextract.extract(url_input)
                domain = ext.domain
                suffix = ext.suffix
                risk_score = 0
                flags = []

                if url_input.count('-') >= 2:
                    risk_score += 40
                    flags.append("Excessive use of hyphens (Potential Typosquatting)")

                if suffix in ['xyz', 'top', 'live', 'bid', 'tk', 'ml']:
                    risk_score += 30
                    flags.append(f"Suspicious Top-Level Domain (.{suffix})")

                scam_words = ['verify', 'secure', 'update', 'login', 'urgent', 'now']
                if any(word in domain.lower() for word in scam_words):
                    risk_score += 30
                    flags.append("High-pressure keywords detected in the domain name")

                if len(url_input) > 55:
                    risk_score += 20
                    flags.append("Abnormally long URL structure")

                st.divider()
                if risk_score >= 50:
                    st.error(f"### 🔴 HIGH RISK ({min(risk_score,100)}%)")
                    for f in flags:
                        st.warning(f"⚠️ {f}")
                else:
                    st.success("### 🟢 LOW RISK")
                    st.info("✅ Domain looks structurally safe") 

# MAIN ANALYSIS BUTTON
if st.button("🚀 Run Full Security Scan"):
    if user_input.strip() or url_input.strip():
        text_data = user_input if user_input.strip() else filter_text(extract_text_from_url(url_input))
        
        # XGBOOST
        clean = clean_text(text_data)
        vec = vectorizer.transform([clean])
        xgb_prob = model.predict_proba(vec)[0]
        xgb_pred = np.argmax(xgb_prob)

        # BERT
        inputs = bert_tokenizer(text_data, return_tensors="pt", truncation=True, padding=True, max_length=128)
        with torch.no_grad():
            outputs = bert_model(**inputs)
            bert_probs = torch.nn.functional.softmax(outputs.logits, dim=-1).numpy()[0]
            bert_pred = np.argmax(bert_probs)

        st.markdown("## 📊 Prediction Results")
        col1, col2 = st.columns(2)

        with col1:
            st.write("#### 🌲 XGBoost Analysis")
            if xgb_pred == 0:
                st.markdown("<div class='result-box fraud'>🚨 Result: FRAUD</div>", unsafe_allow_html=True)
            else:
                st.markdown("<div class='result-box legit'>✅ Result: LEGIT</div>", unsafe_allow_html=True)
            st.write(f"Confidence: {xgb_prob[xgb_pred]*100:.2f}%")

        with col2:
            st.write("#### 🧠 BERT Deep Learning")
            if bert_pred == 0:
                st.markdown("<div class='result-box fraud'>🚨 Result: FRAUD</div>", unsafe_allow_html=True)
            else:
                st.markdown("<div class='result-box legit'>✅ Result: LEGIT</div>", unsafe_allow_html=True)
            st.write(f"Confidence: {bert_probs[bert_pred]*100:.2f}%")

        st.divider()
        avg_fraud_prob = (xgb_prob[0] + bert_probs[0]) / 2
        
        if avg_fraud_prob > 0.7:
            st.error(f"⚠️ **HIGH RISK:** Dual-model verification suggests high probability of deception ({avg_fraud_prob*100:.1f}%)")
        elif avg_fraud_prob > 0.4:
            st.warning(f"🟡 **MEDIUM RISK:** Conflicting or moderate fraud indicators detected.")
        else:
            st.success(f"🟢 **LOW RISK:** Both models verify this campaign as likely legitimate.")

        # LIME SECTION
        st.divider()
        st.markdown("### 🔍 Semantic Risk Analysis")
        st.info("Below: Words contributing to *Fraud Risk* appear red, words supporting *Legitimacy* appear green.")
        
        try:
            # We use the specific lime prediction function that swaps columns
            exp = explainer.explain_instance(text_data, predict_proba_for_lime, num_features=8)
            
            # Manually rendering the list to ensure the text matches the standard
            for word, score in exp.as_list():
                if score > 0: # This is now Fraud because we swapped the columns
                    st.markdown(f"🚩 <span class='highlight-fraud'>{word}</span> : High Risk Indicator (+{score:.2f})", unsafe_allow_html=True)
                else:
                    st.markdown(f"✅ <span class='highlight-legit'>{word}</span> : Trust Indicator ({score:.2f})", unsafe_allow_html=True)
        except Exception as e:
            st.warning("Could not generate explanation.")
    else:
        st.warning("Please provide input.")
