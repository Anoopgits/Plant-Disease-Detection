import io, os
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
import numpy as np
import tensorflow as tf
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from sqlalchemy import DateTime, Float, Integer, String, create_engine, select
from sqlalchemy.engine import URL
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

CLASS_NAMES = [
"Apple___Apple_scab","Apple___Black_rot","Apple___Cedar_apple_rust","Apple___healthy",
"Blueberry___healthy","Cherry_(including_sour)___Powdery_mildew","Cherry_(including_sour)___healthy",
"Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot","Corn_(maize)___Common_rust_",
"Corn_(maize)___Northern_Leaf_Blight","Corn_(maize)___healthy","Grape___Black_rot",
"Grape___Esca_(Black_Measles)","Grape___Leaf_blight_(Isariopsis_Leaf_Spot)","Grape___healthy",
"Orange___Haunglongbing_(Citrus_greening)","Peach___Bacterial_spot","Peach___healthy",
"Pepper,_bell___Bacterial_spot","Pepper,_bell___healthy","Potato___Early_blight",
"Potato___Late_blight","Potato___healthy","Raspberry___healthy","Soybean___healthy",
"Squash___Powdery_mildew","Strawberry___Leaf_scorch","Strawberry___healthy",
"Tomato___Bacterial_spot","Tomato___Early_blight","Tomato___Late_blight","Tomato___Leaf_Mold",
"Tomato___Septoria_leaf_spot","Tomato___Spider_mites Two-spotted_spider_mite",
"Tomato___Target_Spot","Tomato___Tomato_Yellow_Leaf_Curl_Virus","Tomato___Tomato_mosaic_virus",
"Tomato___healthy"]

def make_db_url():
    if os.getenv("DATABASE_URL"): return os.environ["DATABASE_URL"]
    return URL.create("mysql+pymysql", username=os.getenv("MYSQL_USER","root"),
        password=os.getenv("MYSQL_PASSWORD",""), host=os.getenv("MYSQL_HOST","localhost"),
        port=int(os.getenv("MYSQL_PORT","3306")), database=os.getenv("MYSQL_DATABASE","plant_disease_db"))

engine = create_engine(make_db_url(), pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
class Base(DeclarativeBase): pass
class Prediction(Base):
    __tablename__="predictions"
    id: Mapped[int]=mapped_column(Integer, primary_key=True, index=True)
    filename: Mapped[str]=mapped_column(String(255), nullable=False)
    predicted_class: Mapped[str]=mapped_column(String(255), nullable=False)
    confidence: Mapped[float]=mapped_column(Float, nullable=False)
    created_at: Mapped[datetime]=mapped_column(DateTime, default=datetime.utcnow, nullable=False)

def get_db():
    db=SessionLocal()
    try: yield db
    finally: db.close()

MODEL_PATH=Path(os.getenv("MODEL_PATH", str(Path(__file__).resolve().parents[1]/"plant_disease_model.h5")))
model=None
@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Model not found: {MODEL_PATH}. Put plant_disease_model.h5 in the project root or set MODEL_PATH.")
    model=tf.keras.models.load_model(MODEL_PATH, compile=False)
    Base.metadata.create_all(bind=engine)
    yield
    model=None

app=FastAPI(title="Plant Disease Detection API", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=os.getenv("CORS_ORIGINS","http://localhost:8501").split(","),
    allow_credentials=True, allow_methods=["GET","POST"], allow_headers=["*"])

@app.get("/")
def root(): return {"message":"Plant Disease Detection API","docs":"/docs"}

@app.get("/health")
def health(db: Session=Depends(get_db)):
    try:
        db.execute(select(1))
        return {"status":"ok","model_loaded":model is not None,"database":"connected"}
    except Exception as exc:
        raise HTTPException(status_code=503, detail="MySQL connection failed") from exc

@app.post("/predict")
async def predict(file: UploadFile=File(...), db: Session=Depends(get_db)):
    if model is None: raise HTTPException(503,"Model is not loaded")
    if file.content_type not in {"image/jpeg","image/png"}: raise HTTPException(415,"Upload JPG or PNG")
    raw=await file.read()
    if not raw: raise HTTPException(400,"Uploaded image is empty")
    if len(raw)>10*1024*1024: raise HTTPException(413,"Image must be 10 MB or smaller")
    try: img=Image.open(io.BytesIO(raw)).convert("RGB").resize((224,224))
    except (UnidentifiedImageError,OSError) as exc: raise HTTPException(400,"Invalid image") from exc
    # Match training rescale=1./255. Model already returns softmax probabilities.
    batch=np.expand_dims(np.asarray(img,dtype=np.float32)/255.0,axis=0)
    probs=np.asarray(model.predict(batch,verbose=0))[0]
    if len(probs)!=len(CLASS_NAMES): raise HTTPException(500,"Model output does not match configured 38 classes")
    idx=int(np.argmax(probs)); label=CLASS_NAMES[idx]; confidence=float(probs[idx])*100
    row=Prediction(filename=Path(file.filename or "upload").name[:255],predicted_class=label,confidence=confidence)
    try:
        db.add(row); db.commit(); db.refresh(row)
    except Exception as exc:
        db.rollback()
        raise HTTPException(503,"Could not save prediction to MySQL") from exc
    return {"id":row.id,"filename":row.filename,"predicted_class":label,
        "display_name":label.replace("_"," "),"confidence":round(confidence,2),"created_at":row.created_at.isoformat()}

@app.get("/predictions")
def history(limit:int=20, db:Session=Depends(get_db)):
    rows=db.scalars(select(Prediction).order_by(Prediction.created_at.desc()).limit(max(1,min(limit,100)))).all()
    return [{"id":r.id,"filename":r.filename,"predicted_class":r.predicted_class,
        "display_name":r.predicted_class.replace("_"," "),"confidence":round(r.confidence,2),
        "created_at":r.created_at.isoformat()} for r in rows]
