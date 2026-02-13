import numpy as np
import os
import cv2
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPool2D, Dense, Flatten, Dropout
from tensorflow.keras.utils import to_categorical

# Aapke dataset ka path (Folder ka naam 'data' ya 'Train' ho sakta hai)
data_dir = 'dataset/data'

images = []
labels = []
# Automatically count kar lega ke kitni classes (folders) hain
classes = len(os.listdir(data_dir))

print("Data load ho raha hai... Please wait.")

# Har folder aur uski tasweer par loop lagana
for i in range(classes):
    path = os.path.join(data_dir, str(i))
    if not os.path.exists(path):
        continue
    
    images_in_folder = os.listdir(path)
    for img_name in images_in_folder:
        try:
            img_path = os.path.join(path, img_name)
            image = cv2.imread(img_path)
            # Model ke liye image ko (30, 30) size par resize karna zaroori hai
            image = cv2.resize(image, (30, 30)) 
            images.append(image)
            labels.append(i)
        except Exception as e:
            pass

# Lists ko Numpy Arrays mein convert karna
images = np.array(images)
labels = np.array(labels)

# Normalization (0 se 255 pixel values ko 0 se 1 ke darmiyan lana)
images = images / 255.0

# Labels ki One-hot encoding
labels = to_categorical(labels, classes)

# Data ko Train aur Test hisso mein taqseem karna (80% Train, 20% Validation)
X_train, X_test, y_train, y_test = train_test_split(images, labels, test_size=0.2, random_state=42)

print(f"Training data shape: {X_train.shape}")
print(f"Testing data shape: {X_test.shape}")

# Deep Learning (CNN) Model Banana
model = Sequential()
model.add(Conv2D(filters=32, kernel_size=(5,5), activation='relu', input_shape=(30, 30, 3)))
model.add(Conv2D(filters=32, kernel_size=(5,5), activation='relu'))
model.add(MaxPool2D(pool_size=(2, 2)))
model.add(Dropout(rate=0.25))

model.add(Conv2D(filters=64, kernel_size=(3, 3), activation='relu'))
model.add(Conv2D(filters=64, kernel_size=(3, 3), activation='relu'))
model.add(MaxPool2D(pool_size=(2, 2)))
model.add(Dropout(rate=0.25))

model.add(Flatten())
model.add(Dense(256, activation='relu'))
model.add(Dropout(rate=0.5))
model.add(Dense(classes, activation='softmax')) # Output Layer

# Model Compile Karna
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

print("Model training start ho chuki hai...")
# Training shuru karna (Epochs ka matlab hai model dataset ko kitni dafa dekhega)
history = model.fit(X_train, y_train, batch_size=32, epochs=15, validation_data=(X_test, y_test))

# Trained model ko save karna
model.save('models/traffic_sign_model.h5')
print("Model successfully 'models/traffic_sign_model.h5' ke naam se save ho gaya hai!")