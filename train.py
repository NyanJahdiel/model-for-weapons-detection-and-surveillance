from ultralytics import YOLO

#load the YOLOv8n model 
model = YOLO('yolo11s.pt')

model.train(
    data="config.yaml",     # Path to configuration file
    epochs=50,              # Number of training epochs 
    imgsz=640,              # Image resolution (640x640)
    batch=16                # Batch size 
)

# Prints out the models metrics 
metrics = model.val()
print(metrics)

# Export the model in an ONNX format for deployment 
model.export(format = 'onnx')
