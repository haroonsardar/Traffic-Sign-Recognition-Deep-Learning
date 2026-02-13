import numpy as np
import os
import cv2
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix

model = load_model('models/traffic_sign_model.h5')
test_path = 'dataset/test' # Apni images ka folder
images = []
true_labels = []

print("Evaluating performance... Please wait.")

# Note: Is step ke liye aapko test images ke folder ke saath ek CSV file chahiye hogi 
# jo bataye konsi image kis class ki hai. Agar wo nahi hai toh hum training validation result use karenge.
# Filhal training accuracy hi main metric hai.