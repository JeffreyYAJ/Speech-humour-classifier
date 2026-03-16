import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

df = pd.DataFrame(data)  

df['cleaned'] = df['text'].apply(lambda x: ' '.join(full_pipeline(x)))

label_map = {"positif": 2, "neutre": 1, "negatif": 0}
df['label_id'] = df['label'].map(label_map)

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),     
    max_features=5000,       
    min_df=1                 
)

X = vectorizer.fit_transform(df['cleaned'])
y = df['label_id']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Vocabulaire : {len(vectorizer.vocabulary_)} termes")
print(f"Train : {X_train.shape[0]} | Test : {X_test.shape[0]}")
