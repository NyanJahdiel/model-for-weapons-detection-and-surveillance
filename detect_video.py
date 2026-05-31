from ultralytics import YOLO
import cv2

# Load the YOLOv8 model (Change to your trained model if needed)
model = YOLO(r"path to trained model") # Use "yolov8n.pt" for pretrained model

# Load the video
video_path = r" path to video file"  # Change this to your video file
cap = cv2.VideoCapture(video_path)

def filter_detections(results, conf_threshold=0.6):
    """Filters detections with confidence score >= conf_threshold"""
    filtered_results = []
    for result in results:
        boxes = result.boxes.cpu().numpy()
        filtered_boxes = [box for box in boxes if box.conf[0] >= conf_threshold]
        if filtered_boxes:
            result.boxes = filtered_boxes  # Update result with filtered boxes
            filtered_results.append(result)
    return filtered_results

# Get video properties
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Save output video (optional)
output_path = "output_video.mp4"
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break  # End of video

    # Run YOLO detection
    results = model(frame)
    results = filter_detections(results, conf_threshold=0.5)  # Apply confidence filter
    
    if results:
        # Plot results on frame
        annotated_frame = results[0].plot()
    else: 
        annotated_frame = frame
    
    # Show the frame
    cv2.imshow("YOLOv8 Video Detection", annotated_frame)

    # Write to output video (optional)
    out.write(annotated_frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release everything
cap.release()
out.release()
cv2.destroyAllWindows()
