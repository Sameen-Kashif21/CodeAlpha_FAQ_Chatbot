from flask import Flask, render_template, request, jsonify
import json
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    return text.strip()

with open("data/faqs.json", "r", encoding="utf-8") as file:
    faq_data = json.load(file)

questions = [item["question"] for item in faq_data]
answers = [item["answer"] for item in faq_data]
clean_questions = [clean_text(q) for q in questions]

vectorizer = TfidfVectorizer(stop_words="english")
question_vectors = vectorizer.fit_transform(clean_questions)

def get_bot_response(user_question):
    cleaned = clean_text(user_question)
    user_vector = vectorizer.transform([cleaned])
    similarities = cosine_similarity(user_vector, question_vectors)
    best_match_index = similarities.argmax()
    best_score = similarities[0][best_match_index]

    if best_score < 0.20:
        return "Sorry, I could not find an exact answer. Please try asking in a different way."

    return answers[best_match_index]

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    user_message = data.get("message", "")
    response = get_bot_response(user_message)
    return jsonify({"response": response})

if __name__ == "__main__":
    app.run(debug=True, port=5001)
