# import cv2
# print(cv2.__version__)
# print(dir(cv2.face))

import cv2, sys, numpy, os
haar_file = 'haarcascade_frontalface_default.xml'
size = 4
datasets = 'datasets'

#part 1 create facial recognizer
print('Recognizing face. Please be in sufficient light.')
(images,labels,names,id) = ([],[],{},0)
for (subdirs, dirs, files) in os.walk(datasets):
    for subdir in dirs:
        names[id] = subdir
        subjectpath = os.path.join(datasets,subdir)
        for filename in os.listdir(subjectpath):
            path = subjectpath + '/' + filename
            label = id
            images.append(cv2.imread(path,0))
            labels.append(int(label))
        id +=1
(width,height) = (130,100)
(images, labels) = [numpy.array(lis)for lis in [images,labels]]
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(images, labels)

#part 2
#use face recognizer on camera screen
face_cascade = cv2.CascadeClassifier(haar_file)
webcam = cv2.VideoCapture(0)
while True:
    (_,im) = webcam.read()
    grey = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    face = face_cascade.detectMultiScale(grey, 1.3, 5)
    for (x,y,w,h) in face:
        cv2.rectangle(im,(x,y),(x+w,y+h),(255, 0, 0), 2)
        face = grey[y:y+h, x:x+w]
        face_resize = cv2.resize(face,(width,height))
        prediction = recognizer.predict(face_resize)
        cv2.rectangle(im,(x,y),(x+w,y+h),(0,255,0),3)
        if prediction[1] < 500:
            cv2.putText(im,'% s - %.0f' % (names[prediction[0]], prediction[1]), (x-10, y-10), cv2.FONT_HERSHEY_PLAIN, 1, (0, 255, 0))
        else:
            cv2.putText(im, 'not recognized', (x-10, y-10), cv2.FONT_HERSHEY_PLAIN, 1, (0, 255, 0))
        cv2.imshow('opencv', im)
        key = cv2.waitKey(10)
        if key == 27:
            break