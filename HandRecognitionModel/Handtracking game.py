import cv2
import mediapipe as mp
import numpy as np
import time
import math
import HandTrackingModule as handmd
mpHands=mp.solutions.hands
hands=mpHands.Hands()
mpDraw = mp.solutions.drawing_utils

def main():
    cap=cv2.VideoCapture(0)
    detector= handmd.handDetector()
    while True:
        success,img=cap.read()
        # imgRGB=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
        # results=hands.process(imgRGB)
        if not success:
            break
        detector.findHands(img)
        
        lmList=detector.findPositon(img)
        if len(lmList) != 0:
            print(lmList[4])
        # h, w, _ = img.shape
        #print(results.multi_hand_landmarks)
        # if results.multi_hand_landmarks:
        #     for handLms in results.multi_hand_landmarks:
        #         # mpDraw.draw_landmarks(img,handLms,mpHands.HAND_CONNECTIONS)
        #         mpDraw.draw_landmarks(img,handLms)
        #         DrawPolygonHand(img,h,w)
        
        # EmptylineWindow()
        
        cv2.imshow("Image",img)
        cv2.waitKey(1)
if __name__ == "__main__":
    main()