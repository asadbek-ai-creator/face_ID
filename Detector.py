import cv2
import os
import csv
from time import time
from datetime import datetime
from PIL import Image
from tkinter import messagebox

def mark_attendance(name):
    """
    Logs user attendance to Attendance.csv file.
    Creates the file with headers if it doesn't exist.
    Prevents duplicate entries for the same user on the same day.
    """
    attendance_file = 'Attendance.csv'
    current_time = datetime.now().strftime('%H:%M:%S')
    current_date = datetime.now().strftime('%d-%m-%Y')
    
    # Check if file exists, if not create it with headers
    file_exists = os.path.exists(attendance_file)
    
    if file_exists:
        # Read existing entries to check for duplicates
        with open(attendance_file, 'r', newline='') as file:
            reader = csv.reader(file)
            next(reader, None)  # Skip header
            for row in reader:
                if len(row) >= 3:
                    # Check if user already has an entry for today
                    if row[0] == name and row[2] == current_date:
                        print(f"Attendance already marked for {name} on {current_date}")
                        return
    
    # Append new attendance record
    with open(attendance_file, 'a', newline='') as file:
        writer = csv.writer(file)
        
        # Write header if file is new
        if not file_exists:
            writer.writerow(['Name', 'Time', 'Date'])
        
        # Write attendance record
        writer.writerow([name, current_time, current_date])
        print(f"Attendance marked for {name} at {current_time} on {current_date}")

def main_app(name, timeout = 5):
        # Input validation: Check if name is None or empty
        if not name or name.strip() == '':
            print("ERROR: Name parameter is missing or empty!")
            print("Please provide a valid user name.")
            messagebox.showerror('Error', 'User name is required!')
            return
        
        # Validate classifier file exists before loading
        classifier_path = f"./data/classifiers/{name}_classifier.xml"
        if not os.path.exists(classifier_path):
            print(f"ERROR: Classifier file not found: {classifier_path}")
            print(f"Please ensure the classifier file exists for user '{name}'.")
            messagebox.showerror('Error', f'Classifier file not found for user: {name}')
            return
        
        face_cascade = cv2.CascadeClassifier('./data/haarcascade_frontalface_default.xml')
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(classifier_path)
        cap = cv2.VideoCapture(1)
        # cap = cv2.VideoCapture("http://192.168.1.105:4747/video")
        pred = False
        attendance_marked = False  # Flag to ensure attendance is marked only once
        start_time = time()
        while True:
            ret, frame = cap.read()
            #default_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray,1.3,5)

            for (x,y,w,h) in faces:


                roi_gray = gray[y:y+h,x:x+w]

                id,confidence = recognizer.predict(roi_gray)
                confidence = 100 - int(confidence)
                if confidence > 50:
                    #if u want to print confidence level
                            #confidence = 100 - int(confidence)
                        pred = True
                        
                        # Mark attendance only once per session
                        if not attendance_marked:
                            mark_attendance(name)
                            attendance_marked = True
                        
                        text = 'Recognized: '+ name.upper()
                        font = cv2.FONT_HERSHEY_PLAIN
                        frame = cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                        frame = cv2.putText(frame, text, (x, y-4), font, 1, (0, 255, 0), 1, cv2.LINE_AA)
                       
                       
                else:   
                        pred = False
                        text = "Unknown Face"
                        font = cv2.FONT_HERSHEY_PLAIN
                        frame = cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
                        frame = cv2.putText(frame, text, (x, y-4), font, 1, (0, 0,255), 1, cv2.LINE_AA)
                       
                        
            cv2.imshow("image", frame)

            '''
            if cv2.waitKey(20) & 0xFF == ord('q'):
                print(pred)
                if pred == True :
                    
                    dim =(124,124)
                    img = cv2.imread(f".\\data\\{name}\\{pred}{name}.jpg", cv2.IMREAD_UNCHANGED)
                    resized = cv2.resize(img, dim, interpolation = cv2.INTER_AREA)
                    cv2.imwrite(f".\\data\\{name}\\50{name}.jpg", resized)
                    Image1 = Image.open(f".\\2.png") 
                      
                    # make a copy the image so that the  
                    # original image does not get affected 
                    Image1copy = Image1.copy() 
                    Image2 = Image.open(f".\\data\\{name}\\50{name}.jpg") 
                    Image2copy = Image2.copy() 
                      
                    # paste image giving dimensions 
                    Image1copy.paste(Image2copy, (195, 114)) 
                      
                    # save the image  
                    Image1copy.save("end.png") 
                    frame = cv2.imread("end.png", 1)
                    cv2.imshow("Result",frame)
                    cv2.waitKey(5000)
                
                    messagebox.showinfo('Congrat', 'You have already checked in')
                else:
                    messagebox.showerror('Alert', 'Please check in again')
                break
        '''
            elapsed_time = time() - start_time
            if elapsed_time >= timeout:
                print(pred)
                if pred:
                    messagebox.showinfo('Congrat', 'You have already checked in')
                else:
                    messagebox.showerror('Alert', 'Please check in again')
                break

            if cv2.waitKey(20) & 0xFF == ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()
        
        
