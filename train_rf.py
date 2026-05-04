# train_rf.py
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import joblib

df = pd.read_csv("fish_readings_labeled_relative.csv")

X = df[['Temperature_C','Humidity_pct','Gas_raw']].values
y = df['Label'].values
le = LabelEncoder()
y_enc = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc)

clf = RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
print("Classes:", le.classes_)
print("\nClassification report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))
print("\nConfusion matrix:")
print(confusion_matrix(y_test, y_pred))

joblib.dump((clf, le), "freshness_rf.joblib")
print("Saved model -> freshness_rf.joblib")
