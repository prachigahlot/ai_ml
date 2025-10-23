import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
def download_nltk_data():
    try:
        nltk.data.find('corpora/stopwords')
        print("✅ NLTK stopwords already downloaded")
    except LookupError:
        print("📥 Downloading NLTK stopwords...")
        nltk.download('stopwords')
    
    try:
        nltk.data.find('corpora/wordnet')
        print("✅ NLTK wordnet already downloaded")
    except LookupError:
        print("📥 Downloading NLTK wordnet...")
        nltk.download('wordnet')
    
    try:
        nltk.data.find('corpora/omw-1.4')
        print("✅ NLTK omw-1.4 already downloaded")
    except LookupError:
        print("📥 Downloading NLTK omw-1.4...")
        nltk.download('omw-1.4')

class ResumeClassifier:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        self.model = None
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
    def clean_text(self, text):
        """
        Clean and preprocess the text data
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        # Tokenize and remove stopwords
        words = text.split()
        words = [self.lemmatizer.lemmatize(word) for word in words if word not in self.stop_words]
        
        return ' '.join(words)
    
    def load_and_preprocess_data(self, file_path):
        """
        Load data from CSV and preprocess it
        """
        print("📖 Loading data...")
        # Load data
        df = pd.read_csv(file_path)
        
        print("✅ Data loaded successfully!")
        print(f"📊 Dataset shape: {df.shape}")
        print(f"🎯 Class distribution:\n{df['Role'].value_counts()}")
        
        # Clean the text data
        print("🧹 Cleaning text data...")
        df['cleaned_text'] = df['Resume_text'].apply(self.clean_text)
        
        print("✅ Text cleaning completed!")
        return df
    
    def prepare_features(self, df):
        """
        Convert text to numerical features using TF-IDF
        """
        print("🔧 Preparing features...")
        # Fit and transform the text data
        X = self.vectorizer.fit_transform(df['cleaned_text'])
        y = df['Role']
        
        print(f"✅ Feature matrix shape: {X.shape}")
        print(f"📝 Vocabulary size: {len(self.vectorizer.get_feature_names_out())}")
        
        return X, y
    
    def train_model(self, X, y):
        """
        Train the classification model
        """
        print("🤖 Training model...")
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"📚 Training set size: {X_train.shape[0]}")
        print(f"🧪 Test set size: {X_test.shape[0]}")
        
        # Initialize and train the model
        self.model = LogisticRegression(random_state=42, max_iter=1000)
        self.model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = self.model.predict(X_test)
        
        # Evaluate the model
        accuracy = accuracy_score(y_test, y_pred)
        print(f"\n🎯 Model Accuracy: {accuracy:.2%}")
        print(f"\n📋 Classification Report:\n{classification_report(y_test, y_pred)}")
        
        # Plot confusion matrix
        self.plot_confusion_matrix(y_test, y_pred)
        
        return X_test, y_test, y_pred
    
    def plot_confusion_matrix(self, y_true, y_pred):
        """
        Plot a confusion matrix for model evaluation
        """
        print("📈 Plotting confusion matrix...")
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=np.unique(y_true),
                    yticklabels=np.unique(y_true))
        plt.title('Confusion Matrix - Resume Classification')
        plt.xlabel('Predicted Role')
        plt.ylabel('Actual Role')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("✅ Confusion matrix saved as 'confusion_matrix.png'")
    
    def predict_role(self, resume_text):
        """
        Predict job role for new resume text
        """
        if self.model is None:
            raise ValueError("Model not trained yet. Please train the model first.")
        
        # Clean the input text
        cleaned_text = self.clean_text(resume_text)
        
        # Transform to TF-IDF features
        features = self.vectorizer.transform([cleaned_text])
        
        # Make prediction
        prediction = self.model.predict(features)[0]
        probabilities = self.model.predict_proba(features)[0]
        
        # Get confidence scores for each class
        confidence_scores = {
            class_name: f"{prob:.2%}" 
            for class_name, prob in zip(self.model.classes_, probabilities)
        }
        
        return prediction, confidence_scores
    
    def show_important_features(self, top_n=10):
        """
        Display the most important features for each class
        """
        if self.model is None:
            raise ValueError("Model not trained yet.")
        
        feature_names = self.vectorizer.get_feature_names_out()
        
        print(f"\n🔍 Top {top_n} features for each class:")
        for i, class_name in enumerate(self.model.classes_):
            # Get coefficients for this class
            coefficients = self.model.coef_[i]
            
            # Get top N features with highest coefficients
            top_indices = coefficients.argsort()[-top_n:][::-1]
            top_features = [(feature_names[idx], coefficients[idx]) for idx in top_indices]
            
            print(f"\n🎯 {class_name}:")
            for feature, score in top_features:
                print(f"   📌 {feature}: {score:.3f}")

def run_complete_pipeline():
    """
    Main function to run the complete pipeline
    """
    print("🚀 Starting Resume Classifier Pipeline...")
    print("=" * 50)
    
    # Download NLTK data first
    download_nltk_data()
    print("=" * 50)
    
    # Initialize the classifier
    classifier = ResumeClassifier()
    
    # Step 1: Load and preprocess data
    print("\n📝 STEP 1: Loading and preprocessing data...")
    df = classifier.load_and_preprocess_data('resumes.csv')
    
    # Step 2: Prepare features
    print("\n🔧 STEP 2: Preparing features...")
    X, y = classifier.prepare_features(df)
    
    # Step 3: Train model
    print("\n🤖 STEP 3: Training model...")
    X_test, y_test, y_pred = classifier.train_model(X, y)
    
    # Step 4: Show important features
    print("\n🔍 STEP 4: Analyzing important features...")
    classifier.show_important_features(top_n=8)
    
    # Step 5: Test predictions
    print("\n🎯 STEP 5: Testing predictions...")
    print("=" * 50)
    
    test_resumes = [
        "I love working with SQL databases and creating beautiful dashboards in Tableau for business analytics.",
        "I build websites using JavaScript, React, and Node.js with responsive design and modern frameworks.",
        "I develop machine learning models using TensorFlow and PyTorch for natural language processing tasks.",
        "Expert in Python programming with scikit-learn for building predictive models and statistical analysis."
    ]
    
    print("\n🧪 PREDICTION DEMO")
    print("=" * 50)
    
    for i, resume in enumerate(test_resumes, 1):
        prediction, confidence = classifier.predict_role(resume)
        print(f"\n📄 Test Resume {i}:")
        print(f"   Input: {resume[:80]}...")
        print(f"   🎯 Predicted Role: {prediction}")
        print("   📊 Confidence Scores:")
        for role, conf in confidence.items():
            print(f"      {role}: {conf}")
    
    print("\n" + "=" * 50)
    print("✅ Pipeline completed successfully!")
    print("💡 You can now run the Streamlit app with: streamlit run app.py")
    
    return classifier

if __name__ == "__main__":
    run_complete_pipeline()