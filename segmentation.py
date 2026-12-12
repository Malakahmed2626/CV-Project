import cv2
import numpy as np

def segment_leaf(gray_img,acquisition_type):
    if acquisition_type in ["photograph","natural"]:
        mask=cv2.adaptiveThreshold(gray_img,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,blockSize=35,C=5)
    else:
        _,mask=cv2.threshold(gray_img,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)

    kernel=np.ones((5,5),np.uint8)
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel,iterations=1)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel,iterations=2)

    if np.mean(mask)>127:
        mask=cv2.bitwise_not(mask)

    return mask