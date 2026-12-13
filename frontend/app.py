import os
import requests
import streamlit as st
from PIL import Image

st.set_page_config(page_title="Plant Disease Detection",page_icon="🌿",layout="centered")
API_URL=os.getenv("API_URL","http://127.0.0.1:8000").rstrip("/")
st.title("🌿 Plant Disease Detection")
st.write("Upload a plant leaf image. FastAPI runs the VGG16 model and saves predictions in MySQL.")
uploaded=st.file_uploader("Choose a leaf image",type=["jpg","jpeg","png"])
if uploaded:
    try:
        image=Image.open(uploaded).convert("RGB")
        st.image(image,caption="Uploaded leaf",use_container_width=True)
        if st.button("Predict disease",type="primary",use_container_width=True):
            with st.spinner("Calling prediction API..."):
                response=requests.post(f"{API_URL}/predict",
                    files={"file":(uploaded.name,uploaded.getvalue(),uploaded.type or "image/jpeg")},timeout=90)
            if response.ok:
                result=response.json()
                st.success(f"Prediction: **{result['display_name']}**")
                st.metric("Confidence",f"{result['confidence']:.2f}%")
                st.caption(f"Saved in MySQL — record #{result['id']}")
            else:
                try: detail=response.json().get("detail",response.text)
                except ValueError: detail=response.text
                st.error(f"API error {response.status_code}: {detail}")
    except requests.RequestException as exc:
        st.error(f"Cannot connect to FastAPI at {API_URL}. Start the backend first. {exc}")
    except Exception as exc: st.error(f"Could not process image: {exc}")

st.divider()
st.subheader("Recent predictions")
try:
    response=requests.get(f"{API_URL}/predictions?limit=10",timeout=15)
    response.raise_for_status()
    rows=response.json()
    if rows:
        st.dataframe([{"ID":r["id"],"Image":r["filename"],"Prediction":r["display_name"],
            "Confidence":f"{r['confidence']:.2f}%","Date":r["created_at"]} for r in rows],use_container_width=True)
    else: st.info("No predictions saved yet.")
except requests.RequestException:
    st.warning("History unavailable. Check that FastAPI and MySQL are running.")
