import pandas as pd

def create_sample_data():
    # Create sample resume data
    sample_data = {
        'Resume_text': [
            # Data Analyst resumes
            "Experienced in SQL, Tableau, and Excel. Built dashboards to track sales metrics and performance indicators. Strong analytical skills with proficiency in data visualization and statistical analysis.",
            "Skilled in Python for data analysis with Pandas and NumPy. Created reports using Power BI and SQL queries. Background in business intelligence and data mining techniques.",
            "Data professional with expertise in R, SQL, and Excel. Developed predictive models and conducted A/B testing. Experience with data cleaning and transformation processes.",
            "Analyst proficient in database management, SQL queries, and data visualization. Worked with large datasets to derive business insights and create performance reports.",
            "Data specialist skilled in statistical analysis, hypothesis testing, and data interpretation. Proficient in Excel, SQL, and data visualization tools.",
            "Business analyst with strong SQL skills and experience in requirement gathering. Created data models and conducted gap analysis for business processes.",
            "Financial analyst experienced in Excel modeling, SQL reporting, and data validation. Skilled in financial forecasting and trend analysis.",
            
            # Web Developer resumes
            "Full-stack developer skilled in HTML, CSS, JavaScript, and React. Built responsive web applications and RESTful APIs. Experience with Node.js and MongoDB.",
            "Front-end developer proficient in JavaScript, React, and Vue.js. Created user interfaces with modern CSS frameworks and responsive design principles.",
            "Web developer with expertise in Python Django framework and PostgreSQL. Developed e-commerce platforms and content management systems.",
            "Software engineer skilled in Java, Spring Boot, and Angular. Built enterprise web applications with microservices architecture.",
            "Full-stack developer experienced in PHP, Laravel, and MySQL. Created custom web solutions and integrated third-party APIs.",
            "Front-end specialist proficient in TypeScript, React, and Next.js. Optimized web performance and implemented responsive designs.",
            "Web developer skilled in Ruby on Rails, PostgreSQL, and JavaScript. Built scalable web applications with test-driven development.",
            
            # ML Engineer resumes
            "Machine Learning Engineer with expertise in Python, TensorFlow, and PyTorch. Developed deep learning models for computer vision and natural language processing.",
            "AI engineer skilled in machine learning algorithms, neural networks, and model deployment. Experience with scikit-learn, Keras, and cloud platforms.",
            "ML specialist proficient in Python, data preprocessing, and model training. Built recommendation systems and implemented NLP solutions.",
            "Data scientist with strong background in machine learning, statistical modeling, and Python programming. Experience with feature engineering and model optimization.",
            "AI developer skilled in deep learning, computer vision, and model deployment. Proficient in TensorFlow, PyTorch, and MLOps practices.",
            "Machine learning engineer experienced in building and deploying ML models. Strong skills in Python, scikit-learn, and cloud infrastructure.",
            "MLOps engineer proficient in model training, deployment, and monitoring. Experience with Docker, Kubernetes, and ML pipeline automation."
        ],
        'Role': [
            'Data Analyst', 'Data Analyst', 'Data Analyst', 'Data Analyst', 'Data Analyst', 'Data Analyst', 'Data Analyst',
            'Web Developer', 'Web Developer', 'Web Developer', 'Web Developer', 'Web Developer', 'Web Developer', 'Web Developer',
            'ML Engineer', 'ML Engineer', 'ML Engineer', 'ML Engineer', 'ML Engineer', 'ML Engineer', 'ML Engineer'
        ]
    }

    # Create DataFrame
    df = pd.DataFrame(sample_data)

    # Save to CSV
    df.to_csv('resumes.csv', index=False)
    print("✅ Sample dataset created with 21 resumes!")
    print("📊 Class distribution:")
    print(df['Role'].value_counts())
    print("\n📁 File saved as 'resumes.csv'")

if __name__ == "__main__":
    create_sample_data()