!pip install --quiet easyocr imutils opencv-python-headless tensorflow tensorflow_hub matplotlib

import cv2
import numpy as np
import imutils
import easyocr
import tensorflow as tf
import tensorflow_hub as hub
from matplotlib import pyplot as plt
from google.colab import files
import zipfile
import io

def order_points(pts):
    pts = pts.reshape(4, 2)
    rect = np.zeros((4, 2), dtype="float32")

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

uploaded = files.upload()

reader = easyocr.Reader(['en'])
srgan_model = hub.load("https://tfhub.dev/captain-pool/esrgan-tf2/1")

for zip_name, zip_bytes in uploaded.items():
    print("\nProcessing ZIP:", zip_name)

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zip_ref:
        img_files = [f for f in zip_ref.namelist() if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

        for img_name in img_files:
            print("\nProcessing image:", img_name)


            with zip_ref.open(img_name) as img_file:
                img_array = np.frombuffer(img_file.read(), np.uint8)
                img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

            if img is None:
                print("Failed to load image:", img_name)
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            bfilter = cv2.bilateralFilter(gray, 11, 17, 17)
            edged = cv2.Canny(bfilter, 30, 200)

            keypoints = cv2.findContours(edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            contours = imutils.grab_contours(keypoints)
            contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

            location = None
            for contour in contours:
                approx = cv2.approxPolyDP(contour, 10, True)
                if len(approx) == 4:
                    location = approx
                    break

            if location is None:
                print("No license plate detected in", img_name)
                continue

            rect = order_points(location)
            (tl, tr, br, bl) = rect

            widthA = np.linalg.norm(br - bl)
            widthB = np.linalg.norm(tr - tl)
            maxWidth = max(int(widthA), int(widthB))

            heightA = np.linalg.norm(tr - br)
            heightB = np.linalg.norm(tl - bl)
            maxHeight = max(int(heightA), int(heightB))

            dst = np.array([
                [0, 0],
                [maxWidth - 1, 0],
                [maxWidth - 1, maxHeight - 1],
                [0, maxHeight - 1]
            ], dtype="float32")

            M = cv2.getPerspectiveTransform(rect, dst)
            warped = cv2.warpPerspective(img, M, (maxWidth, maxHeight))

            plate_rgb = cv2.cvtColor(warped, cv2.COLOR_BGR2RGB)

            plate_tensor = tf.convert_to_tensor(plate_rgb, dtype=tf.float32)
            plate_tensor = plate_tensor / 127.5 - 1.0
            plate_tensor = tf.expand_dims(plate_tensor, axis=0)

            sr_image = srgan_model(plate_tensor)

            sr_image = tf.squeeze(sr_image).numpy()
            sr_image = (sr_image + 1.0) * 127.5
            sr_image = np.clip(sr_image, 0, 255).astype(np.uint8)

            sr_image_bgr = cv2.cvtColor(sr_image, cv2.COLOR_RGB2BGR)

            plt.figure(figsize=(6,3))
            plt.title("Enhanced License Plate")
            plt.imshow(cv2.cvtColor(sr_image_bgr, cv2.COLOR_BGR2RGB))
            plt.axis('off')
            plt.show()

            result = reader.readtext(sr_image_bgr)
            if result:
                text = result[0][-2]
                print("Detected Plate Text:", text)
            else:
                print("OCR could not read the plate text in", img_name)