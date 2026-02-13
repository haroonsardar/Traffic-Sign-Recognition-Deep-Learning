import tkinter as tk
import customtkinter as ctk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np
import cv2
from tensorflow.keras.models import load_model

# Professional Appearance
ctk.set_appearance_mode("Light") 

# Load Model
model = load_model('models/traffic_sign_model.h5')

# Full 58 Classes Mapping
classes = { 
    0: 'Speed limit (5km/h)', 1: 'Speed limit (15km/h)', 2: 'Speed limit (30km/h)',
    3: 'Speed limit (40km/h)', 4: 'Speed limit (50km/h)', 5: 'Speed limit (60km/h)',
    6: 'Speed limit (70km/h)', 7: 'Speed limit (80km/h)', 8: 'Dont Go straight or left',
    9: 'Dont Go straight or Right', 10: 'Dont Go straight', 11: 'Dont Go Left',
    12: 'Dont Go Left or Right', 13: 'Dont Go Right', 14: 'Dont overtake from Left',
    15: 'No Uturn', 16: 'No Car', 17: 'No horn', 18: 'Speed limit (40km/h)',
    19: 'Speed limit (50km/h)', 20: 'Go straight or right', 21: 'Go straight',
    22: 'Go Left', 23: 'Go Left or right', 24: 'Go Right', 25: 'keep Left',
    26: 'keep Right', 27: 'Roundabout mandatory', 28: 'watch out for cars',
    29: 'Horn', 30: 'Bicycles crossing', 31: 'Uturn', 32: 'Road Divider',
    33: 'Traffic signals', 34: 'Danger Ahead', 35: 'Zebra Crossing',
    36: 'Bicycles crossing', 37: 'Children crossing', 38: 'Dangerous curve to the left',
    39: 'Dangerous curve to the right', 40: 'Unknown1', 41: 'Unknown2',
    42: 'Unknown3', 43: 'Go right or straight', 44: 'Go left or straight',
    45: 'Unknown4', 46: 'ZigZag Curve', 47: 'Train Crossing', 48: 'Under Construction',
    49: 'Unknown5', 50: 'Fences', 51: 'Heavy Vehicle Accidents', 52: 'Unknown6',
    53: 'Give Way', 54: 'No stopping', 55: 'No entry', 56: 'Unknown7', 57: 'Unknown8'
}

class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Traffic Intel - Advanced Recognition System")
        self.geometry("1100x850")
        self.configure(fg_color="#F5F5F0") # Beige Smoky

        self.header_label = ctk.CTkLabel(self, text="TRAFFIC SIGN RECOGNITION SYSTEM", font=ctk.CTkFont(size=26, weight="bold"), text_color="#364156")
        self.header_label.pack(pady=(30, 5))

        self.result_text = ctk.CTkLabel(self, text="Detected: Waiting...", font=ctk.CTkFont(size=34, weight="bold"), text_color="#1a1a1a")
        self.result_text.pack(pady=15)

        self.display_frame = ctk.CTkFrame(self, corner_radius=15, fg_color="#FFFFFF", border_width=2, border_color="#D1D1D1")
        self.display_frame.pack(expand=True, fill="both", padx=60, pady=10)

        self.display_label = ctk.CTkLabel(self.display_frame, text="Upload an Image to Begin")
        self.display_label.pack(expand=True, fill="both")

        self.button_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.button_frame.pack(pady=25)

        self.btn_upload = ctk.CTkButton(self.button_frame, text="Upload Image", command=self.upload_image, width=220, height=50, font=ctk.CTkFont(size=16, weight="bold"))
        self.btn_upload.grid(row=0, column=0, padx=25)

        self.btn_live = ctk.CTkButton(self.button_frame, text="Live Webcam", command=self.live_stream, width=220, height=50, fg_color="#2ecc71", hover_color="#27ae60", font=ctk.CTkFont(size=16, weight="bold"))
        self.btn_live.grid(row=0, column=1, padx=25)

        self.dev_label = ctk.CTkLabel(self, text="Developed by Haroon Baloch", font=ctk.CTkFont(size=15, weight="bold", slant="italic"), text_color="#444444")
        self.dev_label.pack(side="bottom", pady=20)

    def process_frame(self, frame):
        # Improved Detection Logic
        img_for_model = cv2.resize(frame, (30, 30))
        img_for_model = img_for_model / 255.0
        img_for_model = np.expand_dims(img_for_model, axis=0)
        
        preds = model.predict(img_for_model)
        class_idx = np.argmax(preds)
        confidence = np.max(preds)

        # Draw a static box for UI if sign is detected
        h, w, _ = frame.shape
        cv2.rectangle(frame, (20, 20), (w-20, h-20), (0, 255, 0), 5)
        
        self.result_text.configure(text=f"Detected: {classes[class_idx]} ({confidence*100:.1f}%)")
        return frame

    def upload_image(self):
        path = filedialog.askopenfilename()
        if path:
            frame = cv2.imread(path)
            processed = self.process_frame(frame)
            img = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(img).resize((700, 480))
            imgtk = ImageTk.PhotoImage(image=img)
            self.display_label.configure(image=imgtk, text="")
            self.display_label.image = imgtk

    def live_stream(self):
        cap = cv2.VideoCapture(0)
        def update():
            ret, frame = cap.read()
            if ret:
                processed = self.process_frame(frame)
                img = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(img)
                imgtk = ImageTk.PhotoImage(image=img)
                self.display_label.configure(image=imgtk, text="")
                self.display_label.image = imgtk
                self.after(10, update)
        update()

if __name__ == "__main__":
    app = App()
    app.mainloop()