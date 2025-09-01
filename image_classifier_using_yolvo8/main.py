from ultralytics import YOLO


model = YOLO("yolo11n-cls.pt")  # load a pretrained model (recommended for training)
#ctrain your image
results = model.train(data="./data", epochs=2, imgsz=64)

