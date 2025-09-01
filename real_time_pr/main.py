from ultralytics import YOLO
import os
import cv2
from sort.sort import *
from utils import get_car,read_license_plate,write_csv
results = {}
mot_tracker = Sort()

#load models
model = YOLO('yolov8n.pt')
# results = model.train(data="./plate_data/data.yaml", epochs=5, imgsz=64)

license_plate_detector = YOLO('./yolov8n.pt')

#load video
cap = cv2.VideoCapture('./data/sample.mp4')


#which thing to detect in image from model (given list)
vechicles = [2,3,5,7]

#read frame
frame_nmr = -1
ret = True
while ret:
    frame_nmr +=1
    ret,frame = cap.read()
    
    if ret:
        results[frame_nmr] = {}
        #detect vechiles
        detections = model(frame)[0]
        detection_ = []
        for detection in detections.boxes.data.tolist():
            # 847.2785034179688, 582.78076171875, 967.2708129882812, 694.7671508789062, 0.3120934069156647, 2.0
            x1,y1,x2,y2,score,class_id = detection
            if int(class_id) in vechicles:
                detection_.append([x1,y1,x2,y2,score])

        #track vechicles (this object contains all bounding boxes and also all tracking releated info..)
        track_ids = mot_tracker.update(np.asarray(detection_))
        
        

        #detect licence plate
        license_plates = license_plate_detector(frame)[0]
        for license_plate in license_plates.boxes.data.tolist():
            x1,y1,x2,y2,score,class_id = license_plate
            

            #assign license plate to car
            xcar1,ycar1,xcar2,ycar2,car_id = get_car(license_plate,track_ids)

            if car_id != -1:

                #crop license plate
                r0 = int(max(0, x1))
                r1 = int(max(0, y1))
                r2 = int(min(frame.shape[1], x2))
                r3 = int(min(frame.shape[0], y2))
                license_plate_crop = frame[r1:r3, r0:r2]
                
                    
                #process license plate
                license_plate_crop_gray = cv2.cvtColor(license_plate_crop,cv2.COLOR_BGR2GRAY)
                _,license_Plate_crop_thresh = cv2.threshold(license_plate_crop_gray,64,255,cv2.THRESH_BINARY_INV)

                # cv2.imshow('original_crop',license_plate_crop)
                # cv2.imshow('threshold',license_Plate_crop_thresh)

                # cv2.waitKey(0)
            

                # read license plate
                license_plate_text, license_plate_text_score = read_license_plate(license_Plate_crop_thresh)

                if license_plate_text is not None:
                    results[frame_nmr][car_id] = {'car':{'bbox':[xcar1,ycar1,xcar2,ycar2]},
                                                'license_plate': {'bbox':[x1,y1,x2,y2],
                                                                    'text':license_plate_text,
                                                                    'bbox_score':score,
                                                                    'text_score':license_plate_text_score}
                                                }


# write results
write_csv(results, './test.csv')





                
