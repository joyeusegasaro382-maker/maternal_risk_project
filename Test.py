print("Hello! Python is working!")
print("This is a test file for my maternal health project.")
try:
    import pandas as pd
    print("✅ Pandas is installed and working!")
    print(f"Pandas version: {pd.__version__}")
except:
    print("❌ Pandas is not installed. Run: pip3 install pandas")
try:
    import numpy as np
    print("✅ NumPy is installed and working!")
    print(f"NumPy version: {np.__version__}")
except:
    print("❌ NumPy is not installed. Run: pip3 install numpy")

print("\nAll good! Ready for the project!")