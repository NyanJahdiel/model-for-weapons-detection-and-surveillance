from ultralytics import YOLO
import cv2

# Load the YOLOv11 model (use your trained model if available)
model = YOLO(r"path to model")  # Change to "best.pt" if using a trained model

# Path to the image
image_path = "path to image" 

# Perform object detection
results = model.predict(source=image_path, conf=0.5, save=True)

# Display the detected image
for result in results:
    img = result.plot()  # Annotate the image with detections
    cv2.imshow("YOLO Detection", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
