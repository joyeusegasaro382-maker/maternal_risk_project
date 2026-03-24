import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib

print("=" * 50)
print("PREPARING DATA FOR MACHINE LEARNING")
print("=" * 50)

# Check if dataset exists
try:
    df = pd.read_csv('maternal_health.csv')
    print(f"✅ Loaded {len(df)} patient records")
except FileNotFoundError:
    print("❌ Dataset not found!")
    print("Please run create_dataset.py first")
    exit()

# Encode the risk levels
encoder = LabelEncoder()
df['Risk_encoded'] = encoder.fit_transform(df['RiskLevel'])

print("\n📝 Risk level mapping:")
for i, level in enumerate(encoder.classes_):
    print(f"   {level} → {i}")

# Separate features and target
X = df[['Age', 'SystolicBP', 'DiastolicBP', 'BS', 'BodyTemp', 'HeartRate']]
y = df['Risk_encoded']

print(f"\n📊 Features: {list(X.columns)}")
print(f"🎯 Target: Risk Level")

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\n📚 Training set: {len(X_train)} patients (80%)")
print(f"🧪 Testing set: {len(X_test)} patients (20%)")

# Save all prepared data
X_train.to_csv('X_train.csv', index=False)
X_test.to_csv('X_test.csv', index=False)
y_train.to_csv('y_train.csv', index=False)
y_test.to_csv('y_test.csv', index=False)
joblib.dump(encoder, 'encoder.pkl')

print("\n✅ Files saved:")
print("   - X_train.csv")
print("   - X_test.csv")
print("   - y_train.csv")
print("   - y_test.csv")
print("   - encoder.pkl")
print("\n🎉 Data preparation complete! Now run train.py")