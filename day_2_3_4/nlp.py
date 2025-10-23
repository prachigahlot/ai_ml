from transformers import pipeline

# Faster, smaller models
sentiment = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
ner = pipeline("ner", model="dbmdz/bert-large-cased-finetuned-conll03-english", aggregation_strategy="simple")

# Test with your original text
text = "Prachi created an AI app using Hugging Face in India."
print("NER:", ner(text))

text2 = "I feel incredibly motivated and powerful today!"
print("Sentiment:", sentiment(text2))