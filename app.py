import streamlit as st
import json
import random
import os
import re
import string
import nltk

# Set NLTK data path for Streamlit Cloud
nltk_data_path = os.path.join(os.getcwd(), 'nltk_data')
if not os.path.exists(nltk_data_path):
    os.makedirs(nltk_data_path)
nltk.data.path.append(nltk_data_path)

# Download NLTK data before importing modules that need it
@st.cache_resource
def download_nltk_data():
    nltk.download('punkt', download_dir=nltk_data_path, quiet=True)
    nltk.download('punkt_tab', download_dir=nltk_data_path, quiet=True)
    nltk.download('wordnet', download_dir=nltk_data_path, quiet=True)
    nltk.download('omw-1.4', download_dir=nltk_data_path, quiet=True)
    nltk.download('stopwords', download_dir=nltk_data_path, quiet=True)

download_nltk_data()

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="AI Chatbot",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Custom CSS for better chat UI
st.markdown("""
<style>
    .stChatMessage {
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 0.5rem;
    }
    .main-header {
        text-align: center;
        padding: 1rem 0;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem;
        font-weight: bold;
    }
    .sub-header {
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-header">🤖 AI Smart Assistant</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Your friendly AI chatbot - Ask me anything!</p>', unsafe_allow_html=True)

# --- TEXT PREPROCESSING ---
def preprocess_text(text, lemmatizer, stop_words):
    """Clean and preprocess text for better matching"""
    # Convert to lowercase
    text = text.lower()
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    # Tokenize
    tokens = nltk.word_tokenize(text)
    # Lemmatize and remove stopwords
    tokens = [lemmatizer.lemmatize(token) for token in tokens if token not in stop_words and len(token) > 1]
    return ' '.join(tokens)

# --- MODEL TRAINING (Cached) ---
@st.cache_resource
def train_model():
    """Train the chatbot model with TF-IDF and Logistic Regression"""
    
    # Load Data
    try:
        with open('intents.json', 'r', encoding='utf-8') as file:
            data = json.load(file)
    except FileNotFoundError:
        st.error("❌ Error: intents.json file not found!")
        return None, None, None, None, None

    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    # Keep important words that might be stopwords
    important_words = {'what', 'how', 'why', 'when', 'where', 'who', 'which', 'not', 'no', 'do', 'does', 'can', 'could', 'would', 'should'}
    stop_words = stop_words - important_words
    
    patterns = []
    tags = []
    
    # Preprocess Data
    for intent in data['intents']:
        for pattern in intent['patterns']:
            processed = preprocess_text(pattern, lemmatizer, stop_words)
            if processed:  # Only add non-empty patterns
                patterns.append(processed)
                tags.append(intent['tag'])

    if not patterns:
        st.error("❌ No valid patterns found in intents.json!")
        return None, None, None, None, None

    # TF-IDF Vectorizer (better than CountVectorizer for text classification)
    vectorizer = TfidfVectorizer(
        max_features=2000,
        ngram_range=(1, 2),  # Use unigrams and bigrams
        min_df=1,
        max_df=0.95
    )
    X_train = vectorizer.fit_transform(patterns)
    
    # Logistic Regression (works well for text classification)
    clf = LogisticRegression(
        max_iter=1000,
        random_state=42,
        C=10,
        solver='lbfgs',
        multi_class='multinomial'
    )
    clf.fit(X_train, tags)
    
    return vectorizer, clf, data, lemmatizer, stop_words

# Initialize Model
result = train_model()
if result[0] is not None:
    vectorizer, clf, data, lemmatizer, stop_words = result
    model_loaded = True
else:
    model_loaded = False

# --- HELPER FUNCTIONS ---
def get_response(user_input):
    """Generate a response for the user input"""
    if not model_loaded:
        return "⚠️ Sorry, the model failed to load. Please refresh the page."
    
    # Preprocess user input
    processed_input = preprocess_text(user_input, lemmatizer, stop_words)
    
    if not processed_input:
        return random.choice([
            "I didn't catch that. Could you try rephrasing?",
            "Hmm, I'm not sure what you mean. Can you say that differently?",
            "Could you please elaborate a bit more?"
        ])
    
    # Vectorize and predict
    X_test = vectorizer.transform([processed_input])
    
    # Get prediction probabilities
    prediction_proba = clf.predict_proba(X_test)[0]
    max_proba = max(prediction_proba)
    predicted_tag = clf.predict(X_test)[0]
    
    # Confidence threshold
    if max_proba > 0.3:  # Lower threshold for better matching
        for intent in data['intents']:
            if intent['tag'] == predicted_tag:
                response = random.choice(intent['responses'])
                return response
    
    # Fallback responses
    return random.choice([
        "I'm not quite sure about that. Could you ask in a different way?",
        "Interesting question! I'm still learning. Try asking something else.",
        "I don't have information on that yet, but feel free to ask me about other topics!",
        "Hmm, that's outside my current knowledge. What else can I help you with?",
        "I'm not sure I understand. Can you rephrase your question?"
    ])

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("### 💡 Suggested Topics")
    st.markdown("""
    - 👋 **Greetings** - Say hi!
    - 🎭 **Entertainment** - Movies, Music, Books, Games
    - 🔬 **Science & Tech** - AI, Physics, Chemistry
    - 📚 **Education** - Study tips, Learning
    - 💪 **Health** - Fitness, Diet, Mental Health
    - ✈️ **Travel** - Destinations, Tips
    - 💰 **Finance** - Budgeting, Investing
    - 💼 **Career** - Jobs, Interviews
    - 😄 **Fun** - Jokes, Fun Facts
    - 💭 **Philosophy** - Deep questions
    """)
    
    st.markdown("---")
    st.markdown("### ⚙️ About")
    st.markdown("""
    This chatbot uses:
    - **TF-IDF** for text vectorization
    - **Logistic Regression** for classification
    - **NLTK** for text preprocessing
    """)
    
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# --- CHAT INTERFACE ---
# Session State to store chat history
if "messages" not in st.session_state:
    st.session_state.messages = []
    # Add welcome message
    st.session_state.messages.append({
        "role": "assistant",
        "content": "👋 Hello! I'm your AI assistant. Ask me anything about technology, science, health, entertainment, travel, or just chat with me!"
    })

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Capture User Input
if prompt := st.chat_input("Type your message here..."):
    # Show User Message
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Generate Response
    response_text = get_response(prompt)

    # Show Bot Response
    with st.chat_message("assistant"):
        st.markdown(response_text)
    st.session_state.messages.append({"role": "assistant", "content": response_text})
