from ultralytics import YOLO

model = YOLO("./runs/classify/train/weights/last.pt")  


results = model("./data/train/sunrise/sunrise1.jpg") 
result = results[0]
print(result.__dict__)