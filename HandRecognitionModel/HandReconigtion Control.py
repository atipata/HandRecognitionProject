import cv2
import time
import HandTrackingModule as handmd
import os
def ResizePicture(picture,img):
    h,w,c=picture.shape
    w=200*w//h
    h=200
    overlay = cv2.resize(picture, (w, h))
    img[0:h,0:w]=overlay
def main():
    wCam,hCam=640,480
    cap=cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    folderPath="HandRecognitionModel/resource"
    myList=os.listdir(folderPath)
    overlayList=[]
    print(myList)  
    for imPath in myList:
        picture = cv2.imread(f'{folderPath}/{imPath}')
        overlayList.append(picture)
    
    
    detector= handmd.handDetector(min_detectioncon=0.2)
    pTime =0
    cTime =0
    while True:
        success,img=cap.read()
        

        img = detector.findHands(img)
        lmList=detector.findPositon(img,draw=False)
        # if len(lmList) != 0:
        #     print(lmList)
        ResizePicture(overlayList[1],img)
        
        
        
        cTime=time.time()
        fps=1/(cTime-pTime)
        pTime=cTime
        cv2.putText(img,str(int(fps)),(20, 50),cv2.FONT_HERSHEY_COMPLEX_SMALL,1,(255,255,255),3)
        cv2.imshow("Image",img)
        cv2.waitKey(1)
if __name__ == "__main__":
    main()