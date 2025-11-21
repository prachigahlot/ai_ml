# sentiment_trainer.py
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
import evaluate
import torch
import os

print("🚀 Starting BERT Sentiment Classifier Training...")
print("Checking if CUDA is available:", torch.cuda.is_available())

# 1. Load the IMDB movie review dataset
print("📊 Loading dataset...")
dataset = load_dataset("imdb")
print(f"Dataset loaded: {len(dataset['train'])} training reviews, {len(dataset['test'])} test reviews")

# 2. Load the tokenizer
print("🔤 Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

# 3. Preprocess function - convert text to numbers
def preprocess(examples):
    return tokenizer(
        examples["text"], 
        truncation=True, 
        padding=True,
        max_length=512  # Limit to 512 tokens
    )

print("🔄 Tokenizing dataset...")
encoded_dataset = dataset.map(preprocess, batched=True)

# 4. Load the pre-trained BERT model
print("🧠 Loading BERT model...")
model = AutoModelForSequenceClassification.from_pretrained(
    "bert-base-uncased", 
    num_labels=2  # 2 classes: positive and negative
)

# 5. Set up training arguments
print("⚙️ Setting up training arguments...")
training_args = TrainingArguments(
    output_dir="./bert-imdb-results",          # Where to save results
    overwrite_output_dir=True,                 # Overwrite existing content
    evaluation_strategy="epoch",               # Evaluate after each epoch
    save_strategy="epoch",                     # Save model after each epoch
    learning_rate=2e-5,                        # Learning rate
    per_device_train_batch_size=4,             # Smaller batch size for stability
    per_device_eval_batch_size=4,
    num_train_epochs=2,                        # Train for 2 epochs
    weight_decay=0.01,                         # Regularization
    logging_dir='./logs',                      # Directory for storing logs
    logging_steps=10,                          # Log every 10 steps
    load_best_model_at_end=True,               # Load best model at the end
    metric_for_best_model="accuracy",          # Use accuracy to determine best model
)

# 6. Load accuracy metric
print("📈 Loading metrics...")
accuracy_metric = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = torch.argmax(torch.tensor(predictions), dim=1)
    return accuracy_metric.compute(predictions=predictions, references=labels)

# 7. Create smaller datasets for faster training (for practice)
print("📝 Creating training and evaluation datasets...")
train_dataset = encoded_dataset["train"].select(range(800))    # Use 800 samples for training
eval_dataset = encoded_dataset["test"].select(range(400))      # Use 400 samples for evaluation

print(f"Training on {len(train_dataset)} samples, evaluating on {len(eval_dataset)} samples")

# 8. Initialize Trainer
print("👨‍💼 Initializing trainer...")
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    compute_metrics=compute_metrics,
    tokenizer=tokenizer,
)

# 9. Start training!
print("🎯 Starting training...")
print("This will take 10-30 minutes depending on your hardware...")
training_result = trainer.train()

# 10. Save the final model
print("💾 Saving model...")
trainer.save_model("./my-sentiment-model")

# 11. Final evaluation
print("📊 Running final evaluation...")
final_eval = trainer.evaluate()
print(f"Final evaluation results: {final_eval}")

print("✅ Training completed successfully!")
print(f"Model saved to: ./my-sentiment-model")
print(f"Final accuracy: {final_eval.get('eval_accuracy', 'N/A')}")