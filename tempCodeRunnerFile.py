# المكتبات
import cv2
import os
import numpy as np
import face_recognition


dataset_path = "faces_db"

all_encodings = []
all_names = []



for person_name in os.listdir(dataset_path):
    person_folder = os.path.join(dataset_path , person_name)
    
    for img in os.listdir(person_folder) : 
        img_path = os.path.join( person_folder , img )
        
        # من شات 
        valid_extensions = ('.jpg', '.jpeg', '.png')
        if not img.lower().endswith(valid_extensions):
            print(f"Skipping unsupported file: {img_path}")
            continue
        
        
        
        image = cv2.imread(img_path)
        if image is None:
            print(f"Error loading image: {img_path}")
            continue  
        
        rgb_img = cv2.cvtColor(image , cv2.COLOR_BGR2RGB)
        
        face_location = face_recognition.face_locations(rgb_img, model="hog")
        encodings = face_recognition.face_encodings(rgb_img , face_location)
        
        for encoding in encodings :
            all_encodings.append(encoding)
            all_names.append(person_name)
            
    
cap = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

while True :
    ret , frame = cap.read()
    
    if not ret:
        break
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    faces = face_cascade.detectMultiScale(
        gray , 
        scaleFactor= 1.1 , 
        minNeighbors= 5
    )
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    for (x,y,w,h) in faces :
        top = y
        right = x + w
        bottom = y + h
        left = x
        
        cv2.rectangle( frame , (x,y) , (x+w , y+h) , (255 , 0 , 0) , 3)
        
        face_location = [(top, right, bottom, left)]
        face_encodings = face_recognition.face_encodings(rgb_frame, face_location)
        
        for face_encoding in face_encodings :
            matches = face_recognition.compare_faces(all_encodings , face_encoding)
            
            name = "Unknown"
            
            face_distances = face_recognition.face_distance(all_encodings, face_encoding)
            
            if len(face_distances) > 0:
                    best_match_index = np.argmin(face_distances)
                    if matches[best_match_index]:
                        name = all_names[best_match_index]
                        
            text = f"Faces: {name}"
            cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3, cv2.LINE_AA)
            
            cv2.imshow('Face Recognition' , frame)
    
    if cv2.waitKey(1) == 32:
        break
    
    
cap.release()
cv2.destroyAllWindows()