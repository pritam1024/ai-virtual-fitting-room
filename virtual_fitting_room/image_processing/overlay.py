def overlay_clothes(user_img_path, clothes_img_path, output_path):
import cv2
from PIL import Image
import numpy as np

def overlay_clothes(user_img_path, clothes_img_path, output_path):
    # Read user and clothes images
    user_img = cv2.imread(user_img_path, cv2.IMREAD_UNCHANGED)
    clothes_img = cv2.imread(clothes_img_path, cv2.IMREAD_UNCHANGED)

    # Resize clothes to fit user image
    clothes_img = cv2.resize(clothes_img, (user_img.shape[1], user_img.shape[0]))

    # Convert to RGBA if not already
    if user_img.shape[2] == 3:
        user_img = cv2.cvtColor(user_img, cv2.COLOR_BGR2BGRA)
    if clothes_img.shape[2] == 3:
        clothes_img = cv2.cvtColor(clothes_img, cv2.COLOR_BGR2BGRA)

    # Overlay clothes (simple alpha blending)
    alpha_clothes = clothes_img[:, :, 3] / 255.0
    alpha_user = 1.0 - alpha_clothes
    for c in range(0, 3):
        user_img[:, :, c] = (alpha_user * user_img[:, :, c] + alpha_clothes * clothes_img[:, :, c])

    # Save result
    cv2.imwrite(output_path, user_img)
