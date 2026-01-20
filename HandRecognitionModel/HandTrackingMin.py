import cv2
import mediapipe as mp
import numpy as np
import time
import cv2
import math
import math
import cv2


# def draw_tilted_circle(img, center, p1, p2, radius, color, thickness):
#     dx = p2[0] - p1[0]
#     dy = p2[1] - p1[1]
#     angle = math.degrees(math.atan2(dx, dy))

#     length = math.hypot(dy, dx)
#     flatten = max(0.4, min(1.0, 80 / length))

#     major = int(radius)
#     minor = int(radius * flatten)

#     cv2.ellipse(
#         img,
#         center,
#         (major, minor),
#         angle,
#         0,
#         360,
#         color,
#         thickness
#     )

# # def draw_ellipse_cylinder(img,startl1,startl2, p1, p2, radius, color, thickness):
# #     dx = p2[0] - p1[0]
# #     dy = p2[1] - p1[1]
# #     length = math.hypot(dx, dy)

# #     if length == 0:
# #         return startl1,startl2
# #     # flatten factor
# #     flatten = max(0.4, min(1.0, 80 / length))

# #     minor = int(radius * flatten)

# #     nx = -dy / length
# #     ny = dx / length

# #     offset_x = int(nx * minor)
# #     offset_y = int(ny * minor)

# #     # ===== draw edge lines =====
# #     # p1a = (p1[0] + offset_x, p1[1] + offset_y)
# #     p2a = (p2[0] + offset_x, p2[1] + offset_y)

# #     # p1b = (p1[0] - offset_x, p1[1] - offset_y)
# #     p2b = (p2[0] - offset_x, p2[1] - offset_y)

# #     cv2.line(img, startl1, p2a, color, thickness)
# #     cv2.line(img, startl2, p2b, color, thickness)

# #     # draw_tilted_circle(img, p1, p1, p2, radius, color, thickness)
# #     draw_tilted_circle(img, p2, p1, p2, radius, color, thickness)
# #     return p2a,p2b
# #     # ===== draw ellipse caps =====
# #     # cv2.ellipse(img, p1, (major, minor), angle, 0, 360, color, thickness)
# #     # cv2.ellipse(img, p2, (major, minor), angle, 0, 360, color, thickness)

# # def DrawPolygonHand(img,h,w):
# #     palm_ids = [0,1,2, 5, 9, 13, 17]
# #     palm_points = []
# #     thickness=2
    
# #     for pid in palm_ids:
# #                 lm = handLms.landmark[pid]
# #                 palm_points.append((int(lm.x * w), int(lm.y * h)))

# #     palm_points = cv2.convexHull(
# #                 cv2.UMat(np.array(palm_points, dtype=np.int32))
# #     )
# #     cv2.polylines(
# #         img,
# #         [palm_points.get()],
# #         isClosed=True,
# #         color=(255, 200, 100),
# #         thickness=thickness
# #     )
    
# #     # fingers = [(1,4), (5,8), (9,12), (13,16), (17,20)]
# #     fingers = [(2,3), (3,4), 
# #                (5,6), (6,7), (7,8),
# #                (9,10), (10,11), (11,12),
# #                (13,14), (14,15), (15,16),
# #                (17,18), (18,19), (19,20)]
# #     startl1=(0,0)
# #     startl2=(0,0)
# #     for f in fingers:
# #         start = handLms.landmark[f[0]]
# #         end = handLms.landmark[f[1]]
# #         p1 = (int(start.x * w), int(start.y * h))
# #         p2 = (int(end.x * w), int(end.y * h))

# #         length = int(math.hypot(p2[0]-p1[0], p2[1]-p1[1]) / 6)
# #         radius = int(max(5, length)*2)
# #         if f==(2,3) or f==(5,6) or f==(9,10)or f==(13,14) or f==(17,18):
# #             startl1=p1
# #             startl2=p1
# #         try:
# #             startl1,startl2=draw_ellipse_cylinder(
# #             img,
# #             startl1,
# #             startl2,
# #             p1,
# #             p2,
# #             radius,
# #             (255, 200, 100),  # Sky Blue,
# #             thickness
                    
# #         )
# #         except Exception as e:
# #             print("ERROR:", e)


# # def EmptylineWindow():
#     canvas = np.zeros_like(img)
#     if results.multi_hand_landmarks:
#         for handLms in results.multi_hand_landmarks:
#             try:
#                 DrawPolygonHand(canvas, h, w)
#             except Exception as e:
#                 print("ERROR:", e)

#     cv2.imshow("Hand Only", canvas)
    
class handDetector():
    def __init__(self,mode=False,max_hands=2,complexity=1,
                 min_detection=0.5,min_tracking=0.5):
        self.mode=mode
        self.max_hands=max_hands
        self.complexity=complexity
        self.min_detection=min_detection
        self.min_tracking=min_tracking
        
        self.mpHands=mp.solutions.hands
        self.hands=self.mpHands.Hands(self.mode,self.max_hands,self.complexity,
                                      self.min_detection,self.min_tracking)
        self.mpDraw = mp.solutions.drawing_utils
    def findHands(self,img,draw=True,emtpyWin=False):
        imgRGB=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
        results=self.hands.process(imgRGB)
        
        h, w, _ = img.shape
        if results.multi_hand_landmarks:
            for handLms in results.multi_hand_landmarks:
                # self.mpDraw.draw_landmarks(img,handLms,self.mpHands.HAND_CONNECTIONS)
                self.mpDraw.draw_landmarks(img,handLms)
                if draw:
                    self.DrawPolygonHand(handLms,img,h,w)
                if emtpyWin:
                    self.EmptylineWindow(handLms,img,results,h,w)

        return img
    def draw_ellipse_cylinder(self,img,startl1,startl2, p1, p2, radius, color, thickness):
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        length = math.hypot(dx, dy)

        if length == 0:
            return startl1,startl2
        flatten = max(0.4, min(1.0, 80 / length))
        minor = int(radius * flatten)
        nx = -dy / length
        ny = dx / length
        offset_x = int(nx * minor)
        offset_y = int(ny * minor)
        p2a = (p2[0] + offset_x, p2[1] + offset_y)
        p2b = (p2[0] - offset_x, p2[1] - offset_y)

        cv2.line(img, startl1, p2a, color, thickness)
        cv2.line(img, startl2, p2b, color, thickness)

        # draw_tilted_circle(img, p2, p1, p2, radius, color, thickness)
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        angle = math.degrees(math.atan2(dx, dy))

        length = math.hypot(dy, dx)
        flatten = max(0.4, min(1.0, 80 / length))

        major = int(radius)
        minor = int(radius * flatten)

        cv2.ellipse(
            img,
            p2,
            (major, minor),
            angle,
            0,
            360,
            color,
            thickness
        )
        return p2a,p2b

    def DrawPolygonHand(self,handLms,img,h,w):
        palm_ids = [0,1,2, 5, 9, 13, 17]
        palm_points = []
        thickness=2
        
        for pid in palm_ids:
                    lm = handLms.landmark[pid]
                    palm_points.append((int(lm.x * w), int(lm.y * h)))

        palm_points = cv2.convexHull(
                    cv2.UMat(np.array(palm_points, dtype=np.int32))
        )
        cv2.polylines(
            img,
            [palm_points.get()],
            isClosed=True,
            color=(255, 200, 100),
            thickness=thickness
        )
        
        # fingers = [(1,4), (5,8), (9,12), (13,16), (17,20)]
        fingers = [(2,3), (3,4), 
                (5,6), (6,7), (7,8),
                (9,10), (10,11), (11,12),
                (13,14), (14,15), (15,16),
                (17,18), (18,19), (19,20)]
        startl1=(0,0)
        startl2=(0,0)
        for f in fingers:
            start = handLms.landmark[f[0]]
            end = handLms.landmark[f[1]]
            p1 = (int(start.x * w), int(start.y * h))
            p2 = (int(end.x * w), int(end.y * h))

            length = int(math.hypot(p2[0]-p1[0], p2[1]-p1[1]) / 6)
            radius = int(max(5, length)*2)
            if f==(2,3) or f==(5,6) or f==(9,10)or f==(13,14) or f==(17,18):
                startl1=p1
                startl2=p1
            try:
                startl1,startl2=self.draw_ellipse_cylinder(
                img,
                startl1,
                startl2,
                p1,
                p2,
                radius,
                (255, 200, 100),  # Sky Blue,
                thickness
                        
            )
            except Exception as e:
                print("ERROR:", e)
    
    def EmptylineWindow(self,handLms,img,results,h,w):
        canvas = np.zeros_like(img)
        if results.multi_hand_landmarks:
            for handLms in results.multi_hand_landmarks:
                try:
                    self.DrawPolygonHand(handLms,canvas, h, w)
                except Exception as e:
                    print("ERROR:", e)

        cv2.imshow("Hand Only", canvas)
        


mpHands=mp.solutions.hands
hands=mpHands.Hands()
mpDraw = mp.solutions.drawing_utils

def main():
    cap=cv2.VideoCapture(0)
    detector= handDetector()
    while True:
        success,img=cap.read()
        # imgRGB=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
        # results=hands.process(imgRGB)
        if not success:
            break
        detector.findHands(img)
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