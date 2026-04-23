import cv2
import os
import numpy as np
import face_recognition
import sqlite3
from datetime import datetime
import tkinter as tk
from tkinter import Button, Label
from PIL import Image, ImageTk
from keras.models import model_from_json
from keras.preprocessing.image import img_to_array
import csv


db_connection = sqlite3.connect("attendance.db")
db_cursor = db_connection.cursor()

db_cursor.execute('''
CREATE TABLE IF NOT EXISTS attendance(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    date TEXT,
    entry_time TEXT,
    exit_time TEXT,
    status TEXT,
    emotion TEXT
)
''')
db_connection.commit()

with open("fer.json", "r") as json_file:
    loaded_model_json = json_file.read()

emotion_model = model_from_json(loaded_model_json)
emotion_model.load_weights("fer.h5")
print("Emotion model loaded successfully!")

emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

quotes ={
    "Happy": "Keep smiling!",
    "Sad": "This too shall pass.",
    "Angry": "Take a deep breath.",
    "Neutral": "Focus on your goals.",
    "Surprise": "Embrace the unexpected!",
    "Fear": "Courage over fear.",
    "Disgust": "Stay positive and move on."
}

def record_attendance(name , emotion):
    
    today = datetime.now().strftime("%Y-%m-%d")
    
    current_time = datetime.now().strftime("%H:%M:%S")
    
    db_cursor.execute("SELECT * FROM attendance WHERE name=? AND date=?", (name, today))
    
    record = db_cursor.fetchone()
    
    if record is None :
        db_cursor.execute("INSERT INTO attendance (name, date, entry_time, status , emotion) VALUES (?, ?, ?, ?, ?)",
                (name, today, current_time, "present" , emotion)
        )
        db_connection.commit()
        return current_time , "" , emotion
        
    else :
        db_cursor.execute("UPDATE attendance SET exit_time=?, status=? , emotion=? WHERE id=?",
                (current_time, "left", emotion, record[0])
        )
        db_connection.commit()
        return record[3], current_time , emotion
        

dataset_path = "faces_db"

all_encodings = []
all_names = []

for person_name in os.listdir(dataset_path):
    person_folder = os.path.join(dataset_path , person_name)
    
    for img in os.listdir(person_folder) : 
        img_path = os.path.join( person_folder , img )
        image = cv2.imread(img_path)
        
        if image is None:
            print(f"Warning: Could not read image {img_path}") 
            continue
    
            
        rgb_img = cv2.cvtColor(image , cv2.COLOR_BGR2RGB)
    
        face_location = face_recognition.face_locations(rgb_img, model="hog")
        encodings = face_recognition.face_encodings(rgb_img , face_location)
        
        for encoding in encodings :
            all_encodings.append(encoding)
            all_names.append(person_name)
            
            
root = tk.Tk()
root.title("Face Recognition Attendance System")

label_main = Label(root)
label_main.pack()

label_quote = Label(root, text="", font=("Arial", 14), fg="blue")
label_quote.pack(pady=10)


cap = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def show_frame() :
    
    ret , frame = cap.read()
    
    if ret :
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
        faces = face_cascade.detectMultiScale(
            gray , 
            scaleFactor= 1.1 , 
            minNeighbors= 5
        )
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        detected_emotion = "Neutral"
        
        for (x,y,w,h) in faces :
            top = y
            right = x + w
            bottom = y + h
            left = x
        
            cv2.rectangle( frame , (x,y) , (x+w , y+h) , (255 , 0 , 0) , 3)
        
            face_location = [(top, right, bottom, left)]
            face_encodings = face_recognition.face_encodings(rgb_frame, face_location)
            
            face_gray = gray[y:y + h, x:x + w]
            face_gray = cv2.resize(face_gray, (48, 48))
            face_gray = face_gray.astype("float") / 255.0
            face_gray = img_to_array(face_gray)
            face_gray = np.expand_dims(face_gray, axis=0)

            emotion_prediction = emotion_model.predict(face_gray, verbose=0)
            max_index = int(np.argmax(emotion_prediction))
            detected_emotion = emotion_labels[max_index]
        
        for face_encoding in face_encodings :
            matches = face_recognition.compare_faces(all_encodings , face_encoding)
            
            name = "Unknown"
            
            face_distances = face_recognition.face_distance(all_encodings, face_encoding)
            
            if len(face_distances) > 0:
                    best_match_index = np.argmin(face_distances)
                    if matches[best_match_index]:
                        name = all_names[best_match_index]
                        
            if name != "Unknown":
                entry_time, exit_time , emotion = record_attendance(name , detected_emotion )
                display_text = f"Faces: {name} | Entry_time: {entry_time} | Exit_time: {exit_time} | Emotion: {emotion}"
                quote_text = quotes.get(emotion, "")
                label_quote.config(text=quote_text)
            else:
                display_text = "Faces: Unknown"
                label_quote.config(text="")
                
            cv2.putText(frame, display_text , (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
            
            
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        imgtk = ImageTk.PhotoImage(image=img)
        label_main.imgtk = imgtk
        label_main.configure(image=imgtk)
        
    label_main.after(10, show_frame)
    
show_frame()

def generate_csv():
    db_cursor.execute("SELECT * FROM attendance")
    rows = db_cursor.fetchall()

    with open("attendance_report.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "Name", "Date", "Entry Time", "Exit Time", "Status", "Emotion"])
        writer.writerows(rows)

    print("CSV attendance_report :")



def close():
    cap.release()
    db_connection.close()
    root.destroy()
    
Button(root, text="Exit", command=close).pack()
Button(root, text="CSV attendance_report", command=generate_csv).pack(pady=5)
root.mainloop()
