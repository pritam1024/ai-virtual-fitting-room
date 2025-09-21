def main():
import streamlit as st
from PIL import Image
import os
from virtual_fitting_room.image_processing.overlay import overlay_clothes

st.title("Virtual Fitting Room")
st.write("Upload your photo and a clothing image to try them on virtually!")

user_img = st.file_uploader("Upload your photo", type=["jpg", "jpeg", "png"])
clothes_img = st.file_uploader("Upload clothes image", type=["jpg", "jpeg", "png"])

if user_img is not None and clothes_img is not None:
    user_path = "temp_user.png"
    clothes_path = "temp_clothes.png"
    output_path = "output.png"
    with open(user_path, "wb") as f:
        f.write(user_img.read())
    with open(clothes_path, "wb") as f:
        f.write(clothes_img.read())
    overlay_clothes(user_path, clothes_path, output_path)
    st.image(Image.open(output_path), caption="Result")
    os.remove(user_path)
    os.remove(clothes_path)
    os.remove(output_path)
