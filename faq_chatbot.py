from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
faqs = {
    "What is PersonaX?": "PersonaX is a Soft Skills development club for any student struggling with Soft Skills, focused on building communication, and workplace-ready skills.",
    "Who can join PersonaX?": "Any student who wants to work on their soft skills can join PersonaX - it's not limited to any one department.",
    "What activities does PersonaX conduct?": "PersonaX conducts sessions and activities focused on Soft Skills like communication, teamwork, and professional presence.",
    "How do I join PersonaX?": "You can reach out to the PersonaX team or your class representative to join.",
    "Who leads PersonaX?": "PersonaX was founded and is led by its student founder, along with a core team.", 
}
questions = list(faqs.keys())
answers = list(faqs.values())

vectorizer = TfidfVectorizer(stop_words='english')
faq_vectors = vectorizer.fit_transform(questions)

def get_best_answer(user_question, threshold=0.3):
    user_vector = vectorizer.transform([user_question])
    similarities = cosine_similarity(user_vector, faq_vectors)[0]
    best_index = similarities.argmax()
    best_score = similarities[best_index]
    if best_score < threshold:
        return "Sorry, I don't have an asnwer for that."
    return answers[best_index]

while True:
    user_input = input("You: ").strip()
    if user_input.lower() in ("quit", "exit"):
        print("Bot: Goodbye!")
        break
    print("Bot:", get_best_answer(user_input))