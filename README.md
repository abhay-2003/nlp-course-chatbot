# 🤖 AI Smart Chatbot

An intelligent NLP-powered chatbot built with Streamlit, scikit-learn, and NLTK.

## Features

- **Natural Language Understanding** - Uses TF-IDF vectorization and Logistic Regression for intent classification
- **30+ Conversation Topics** - Including technology, science, health, entertainment, travel, career, and more
- **Modern Chat Interface** - Beautiful Streamlit-based UI with chat history
- **Smart Text Processing** - Lemmatization, stopword handling, and bigram support

## Topics the Bot Can Discuss

- 👋 Greetings & Farewells
- 🔬 Science & Technology (AI, Physics, Chemistry)
- 📚 Education & Learning Tips
- 💪 Health & Fitness
- 🎭 Entertainment (Movies, Music, Books, Games)
- ✈️ Travel Destinations
- 💼 Career & Interview Tips
- 💰 Finance & Budgeting
- 😄 Jokes & Fun Facts
- 💭 Philosophy & Motivation
- And much more!

## Installation

1. Clone the repository:
```bash
git clone https://github.com/YOUR_USERNAME/NLP_CHATBOT.git
cd NLP_CHATBOT
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the app:
```bash
streamlit run app.py
```

## Deployment on Streamlit Cloud

1. Push this repository to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub account
4. Select this repository
5. Set `app.py` as the main file
6. Click Deploy!

## Tech Stack

- **Streamlit** - Web framework
- **scikit-learn** - Machine learning (TF-IDF, Logistic Regression)
- **NLTK** - Natural language processing
- **Python 3.8+**

## File Structure

```
NLP_CHATBOT/
├── app.py              # Main Streamlit application
├── intents.json        # Training data with patterns and responses
├── requirements.txt    # Python dependencies
├── packages.txt        # System packages for Streamlit Cloud
└── README.md           # This file
```

## License

MIT License - Feel free to use and modify!
