import cv2
from ultralytics import YOLO

#load the YOLO8n model 
model = YOLO(r"path to trained model")

#open laptop camera \ webcam 
cap = cv2.VideoCapture(0)

#set the width and height 
cap.set(3, 640)
cap.set(4, 640)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Failed to capture a frame")
        break

    #run the YOLO detection model on captured frames  
    results = model(frame)

    #draw bounding boxes
    annotedFrame = results[0].plot()

    #To show the output 
    cv2.imshow("YOLO webcam", annotedFrame)

    #function to press letter E to end process 
    if cv2.waitKey(1) & 0xFF == ord('E'):
        break

cap.release()
cv2.destroyAllWindows()