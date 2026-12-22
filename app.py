import cv2
import numpy as np
import streamlit as st
from src.align import align_note
from src.quality import check_quality

st.title("Currency Note Feature Checker")
file = st.file_uploader("Note ki photo (plain dark background par)", type=["jpg", "jpeg", "png"])

if file:
    img = cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        st.error("Image read nahi hui")
        st.stop()
    st.image(img, channels="BGR", caption="Original")
    for p in check_quality(img):
        st.warning(p)
    note = align_note(img)
    if note is None:
        st.error("Note detect nahi hua. Plain background par poora note dikhayen.")
    else:
        st.image(note, channels="BGR", caption="Aligned note")
