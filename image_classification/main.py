import os
import pickle
from skimage.io import imread
from skimage.transform import resize
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score




#prepare data
input_dir = './data'
categories = ['empty', 'not_empty']

data = []
labels= []
for category_idx,category in enumerate(categories):
    for file in os.listdir(os.path.join(input_dir,category)):
        img_path = os.path.join(input_dir,category,file)
        #read img
        img = imread(img_path)
        #resize img
        img = resize(img,(15,15))

        # making img unidirectional(into array) from matrix(15*15 & 3 channels(BGR))
        data.append(img.flatten())

        # label it where it is from (empty or non_empty) 
        labels.append(category_idx)

print(f"data before np : [[[[{data}]]]]")

data = np.asarray(data)
labels = np.asarray(labels)

print(f"data after np : [[[[{data}]]]]")


#train / test split

x_train, x_test, y_train, y_test = train_test_split(data,labels,test_size=0.2,shuffle=True,stratify=labels)
print(x_train)
print(x_test)
print(y_train)
print(y_test)

# train classifier

#instance of svc named as classifier
classifier = SVC()

parameters = [{'gamma': [0.01,0.001,0.0001], 'C': [1,10,100,1000]}]
print(f"PARAMETER ARE: {parameters}")
#training many classifier using grid
grid_search = GridSearchCV(classifier,parameters)
print(f"grid-search: {grid_search}")
#call grid_search
grid_search.fit(x_train,y_train)

# test performance

#choosing best classifier
best_estimator = grid_search.best_estimator_

#performance of tested data (hat do you think the label/class of this new data is?)  
## guess the right label of image using trained img
y_prediction = best_estimator.predict(x_test)
print(f"yprediction: {y_prediction}")

score = accuracy_score(y_prediction,y_test)

print('{}% of samples were correctly classified'.format(str(score*100)))


#save the classifier or model so we can load or use model in diffrent project

pickle.dump(best_estimator,open('./model.p','wb'))

