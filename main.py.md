from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import uvicorn
import os, cv2, uuid
from retinaface import RetinaFace
from deepface import DeepFace
from pathlib import Path

app = FastAPI()
os.makedirs("rostos", exist_ok=True)

def melhorar_imagem(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    eq = cv2.createCLAHE(clipLimit=2.0).apply(gray)
    blur = cv2.medianBlur(eq, 3)
    final = cv2.cvtColor(blur, cv2.COLOR_GRAY2BGR)
    final = cv2.resize(final, (224, 224))
    return final

def extrair_rosto(path, nome_base):
    ext = Path(path).suffix
    img = cv2.imread(path)
    deteccoes = RetinaFace.detect_faces(path)
    if not deteccoes or not isinstance(deteccoes, dict):
        return None
    maior_area, rosto = 0, None
    for key in deteccoes:
        x1, y1, x2, y2 = deteccoes[key]["facial_area"]
        area = (x2 - x1) * (y2 - y1)
        if area > maior_area:
            maior_area = area
            rosto = img[y1:y2, x1:x2]
    if rosto is not None:
        melhorado = melhorar_imagem(rosto)
        out_path = f"rostos/{nome_base}_{uuid.uuid4().hex[:6]}{ext}"
        cv2.imwrite(out_path, melhorado)
        return out_path
    return None

@app.post("/verificar/")
async def verificar(selfie: UploadFile = File(...), documento: UploadFile = File(...)):
    try:
        os.makedirs("uploads", exist_ok=True)
        selfie_path = f"uploads/{uuid.uuid4().hex}_selfie.jpg"
        doc_path = f"uploads/{uuid.uuid4().hex}_doc.jpg"

        with open(selfie_path, "wb") as f:
            f.write(await selfie.read())
        with open(doc_path, "wb") as f:
            f.write(await documento.read())

        rosto1 = extrair_rosto(selfie_path, "selfie")
        rosto2 = extrair_rosto(doc_path, "documento")

        if not rosto1 or not rosto2:
            return JSONResponse(status_code=400, content={"erro": "Rostos não detectados."})

        resultado = DeepFace.verify(
            img1_path=rosto1,
            img2_path=rosto2,
            model_name="ArcFace",
            detector_backend="skip",
            enforce_detection=False,
            distance_metric="cosine"
        )

        distancia = resultado["distance"]
        match = distancia <= 0.35
        return {
            "resultado": "MESMA PESSOA" if match else "NÃO É A MESMA PESSOA",
            "distancia": round(distancia, 4)
        }

    except Exception as e:
        return JSONResponse(status_code=500, content={"erro": str(e)})
