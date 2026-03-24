import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

print("=" * 50)
print("TRAINING MATERNAL HEALTH RISK MODEL")
print("=" * 50)

# Check if data files exist
try:
    X_train = pd.read_csv('X_train.csv')
    X_test = pd.read_csv('X_test.csv')
    y_train = pd.read_csv('y_train.csv')
    y_test = pd.read_csv('y_test.csv')
    print("✅ Data files loaded successfully")
except FileNotFoundError:
    print("❌ Data files not found!")
    print("Please run prepare.py first to create the data files")
    exit()

# Convert to 1D arrays
y_train = y_train.values.ravel()
y_test = y_test.values.ravel()

print(f"\n📊 Training data: {len(X_train)} patients")
print(f"📊 Testing data: {len(X_test)} patients")
print(f"📊 Features: {list(X_train.columns)}")

# Create and train the model
print("\n🤖 Training Random Forest model...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Test the model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n📈 Model Accuracy: {accuracy:.2%}")

# Save the model
joblib.dump(model, 'model.pkl')
print("\n💾 Model saved as: model.pkl")

# Check if encoder exists, if not create it
try:
    encoder = joblib.load('encoder.pkl')
    print("✅ Encoder found")
except:
    print("⚠️ Encoder not found, creating new one...")
    from sklearn.preprocessing import LabelEncoder
    encoder = LabelEncoder()
    encoder.fit(['low risk', 'mid risk', 'high risk'])
    joblib.dump(encoder, 'encoder.pkl')
    print("✅ Encoder created and saved")

print("\n🎉 Training complete! You can now run the app.")