"""
=============================================================
 PetCheck - Reconhecimento Visual de Pets para Check-in
 Clyvo VET | FIAP Challenge 2026
=============================================================
"""

import os, json, pickle, logging
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("petcheck")

BASE_DIR        = Path(__file__).parent
REGISTERED_DIR  = BASE_DIR / "registered_pets"
EMBEDDINGS_FILE = BASE_DIR / "embeddings.pkl"
CHECKIN_LOG     = BASE_DIR / "checkin_log.json"
REGISTERED_DIR.mkdir(exist_ok=True)

SIMILARITY_THRESHOLD = 0.78
MARGIN_THRESHOLD     = 0.04


# ══════════════════════════════════════════════════════════
#  PRÉ-PROCESSAMENTO
# ══════════════════════════════════════════════════════════
def preprocess(img_bgr: np.ndarray, size: int = 224) -> np.ndarray:
    img  = cv2.resize(img_bgr, (size, size))
    img  = cv2.bilateralFilter(img, 9, 75, 75)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab  = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# ══════════════════════════════════════════════════════════
#  DESCRITORES
# ══════════════════════════════════════════════════════════
def color_histogram_hsv(img_bgr):
    hsv  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h    = cv2.calcHist([hsv],[0],None,[64],[0,180]).flatten()
    s    = cv2.calcHist([hsv],[1],None,[32],[0,256]).flatten()
    v    = cv2.calcHist([hsv],[2],None,[16],[0,256]).flatten()
    feat = np.concatenate([h,s,v]).astype(np.float32)
    return feat / (feat.sum() + 1e-7)

def spatial_color(img_bgr, grid=3):
    h, w = img_bgr.shape[:2]
    sh, sw = h//grid, w//grid
    feats = []
    for i in range(grid):
        for j in range(grid):
            cell = img_bgr[i*sh:(i+1)*sh, j*sw:(j+1)*sw]
            hsv  = cv2.cvtColor(cell, cv2.COLOR_BGR2HSV)
            hh   = cv2.calcHist([hsv],[0],None,[16],[0,180]).flatten()
            hh  /= (hh.sum() + 1e-7)
            feats.append(hh)
    return np.concatenate(feats).astype(np.float32)

def lbp_uniform(img_bgr):
    gray    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    offsets = [(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]
    lbp     = np.zeros_like(gray, dtype=np.uint8)
    for bit,(di,dj) in enumerate(offsets):
        shifted = np.roll(np.roll(gray,di,axis=0),dj,axis=1)
        lbp    += ((shifted>=gray).astype(np.uint8)<<bit)
    def is_uniform(v):
        b = format(v,'08b')
        t = sum(b[i]!=b[i-1] for i in range(1,8))+(b[-1]!=b[0])
        return t<=2
    umap    = {v:i for i,v in enumerate(x for x in range(256) if is_uniform(x))}
    n       = len(umap)+1
    hist    = np.zeros(n,dtype=np.float32)
    for v in range(256):
        hist[umap.get(v,n-1)] += np.sum(lbp==v)
    hist /= (hist.sum()+1e-7)
    return hist

def hog_simple(img_bgr, cells=4, bins=9):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gx   = cv2.Sobel(gray,cv2.CV_64F,1,0,ksize=3)
    gy   = cv2.Sobel(gray,cv2.CV_64F,0,1,ksize=3)
    mag  = np.sqrt(gx**2+gy**2)
    ang  = np.arctan2(gy,gx)*180/np.pi%180
    h,w  = gray.shape
    sh,sw= h//cells,w//cells
    feats= []
    for i in range(cells):
        for j in range(cells):
            m = mag[i*sh:(i+1)*sh,j*sw:(j+1)*sw]
            a = ang[i*sh:(i+1)*sh,j*sw:(j+1)*sw]
            hist,_ = np.histogram(a,bins=bins,range=(0,180),weights=m)
            hist   = hist.astype(np.float32)
            hist  /= (hist.sum()+1e-7)
            feats.append(hist)
    return np.concatenate(feats)

def extract_embedding(img_bgr: np.ndarray) -> np.ndarray:
    img  = preprocess(img_bgr)
    feat = np.concatenate([
        color_histogram_hsv(img) * 1.0,
        spatial_color(img)       * 1.5,
        lbp_uniform(img)         * 1.2,
        hog_simple(img)          * 0.8,
    ]).astype(np.float32)
    norm = np.linalg.norm(feat)
    return feat / (norm + 1e-7)

def augment_images(img_bgr):
    h,w = img_bgr.shape[:2]
    variants = [img_bgr, cv2.flip(img_bgr,1)]
    for beta in [40,-40]:
        variants.append(cv2.convertScaleAbs(img_bgr,alpha=1.0,beta=beta))
    for deg in [10,-10]:
        M = cv2.getRotationMatrix2D((w//2,h//2),deg,1.0)
        variants.append(cv2.warpAffine(img_bgr,M,(w,h)))
    return variants


# ══════════════════════════════════════════════════════════
#  BANCO
# ══════════════════════════════════════════════════════════
def load_embeddings() -> dict:
    if EMBEDDINGS_FILE.exists():
        with open(EMBEDDINGS_FILE,"rb") as f:
            return pickle.load(f)
    return {}

def save_embeddings(db: dict):
    with open(EMBEDDINGS_FILE,"wb") as f:
        pickle.dump(db,f)


# ══════════════════════════════════════════════════════════
#  DETECÇÃO
# ══════════════════════════════════════════════════════════
def detect_and_crop(image_path: str):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Não foi possível abrir: {image_path}")
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalcatface_extended.xml"
    if os.path.exists(cascade_path):
        cascade = cv2.CascadeClassifier(cascade_path)
        gray    = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        faces   = cascade.detectMultiScale(gray,1.1,3,minSize=(40,40))
        if len(faces)>0:
            x,y,w,h = max(faces,key=lambda b:b[2]*b[3])
            pad = int(max(w,h)*0.15)
            x1=max(0,x-pad); y1=max(0,y-pad)
            x2=min(img.shape[1],x+w+pad); y2=min(img.shape[0],y+h+pad)
            return img[y1:y2,x1:x2],(int(x1),int(y1),int(x2),int(y2))
    return img, None

def detect_and_crop_bytes(img_bytes: bytes):
    arr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Imagem inválida")
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalcatface_extended.xml"
    if os.path.exists(cascade_path):
        cascade = cv2.CascadeClassifier(cascade_path)
        gray    = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        faces   = cascade.detectMultiScale(gray,1.1,3,minSize=(40,40))
        if len(faces)>0:
            x,y,w,h = max(faces,key=lambda b:b[2]*b[3])
            pad = int(max(w,h)*0.15)
            x1=max(0,x-pad); y1=max(0,y-pad)
            x2=min(img.shape[1],x+w+pad); y2=min(img.shape[0],y+h+pad)
            return img[y1:y2,x1:x2],(int(x1),int(y1),int(x2),int(y2))
    return img, None


# ══════════════════════════════════════════════════════════
#  CADASTRO — múltiplas fotos
# ══════════════════════════════════════════════════════════
def register_pet(image_paths: list, pet_id: str, metadata: dict) -> dict:
    """
    Cadastra pet com uma ou mais fotos.
    image_paths: lista de caminhos de arquivo.
    """
    pet_dir = REGISTERED_DIR / pet_id
    pet_dir.mkdir(exist_ok=True)

    all_embeddings = []
    saved_photos   = []

    for idx, img_path in enumerate(image_paths):
        crop, bbox = detect_and_crop(img_path)
        photo_dest = str(pet_dir / f"photo_{idx}.jpg")
        cv2.imwrite(photo_dest, crop)
        saved_photos.append(photo_dest)
        for variant in augment_images(crop):
            all_embeddings.append(extract_embedding(variant))

    mean_emb  = np.mean(all_embeddings, axis=0).astype(np.float32)
    mean_emb /= (np.linalg.norm(mean_emb) + 1e-7)

    info = {
        "pet_id":        pet_id,
        "nome":          metadata.get("nome",""),
        "raca":          metadata.get("raca",""),
        "especie":       metadata.get("especie",""),
        "tutor":         metadata.get("tutor",""),
        "telefone":      metadata.get("telefone",""),
        "observacoes":   metadata.get("observacoes",""),
        "data_cadastro": datetime.now().isoformat(),
        "fotos":         saved_photos,
        "n_fotos":       len(image_paths),
        "n_embeddings":  len(all_embeddings),
    }

    with open(pet_dir / "info.json","w",encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    db = load_embeddings()
    db[pet_id] = {"embedding": mean_emb, "info": info}
    save_embeddings(db)

    log.info(f"Pet cadastrado: {info['nome']} ({len(image_paths)} foto(s), {len(all_embeddings)} embeddings)")
    return info


def update_pet(pet_id: str, metadata: dict) -> dict:
    """Atualiza apenas os metadados de um pet já cadastrado."""
    db = load_embeddings()
    if pet_id not in db:
        raise ValueError(f"Pet {pet_id} não encontrado.")

    info = db[pet_id]["info"]
    for key in ["nome","raca","especie","tutor","telefone","observacoes"]:
        if key in metadata and metadata[key] != "":
            info[key] = metadata[key]
    info["data_atualizacao"] = datetime.now().isoformat()

    db[pet_id]["info"] = info
    save_embeddings(db)

    pet_dir = REGISTERED_DIR / pet_id
    with open(pet_dir / "info.json","w",encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    log.info(f"Pet atualizado: {info['nome']} (ID: {pet_id})")
    return info


def delete_pet(pet_id: str) -> bool:
    """Remove um pet do banco."""
    import shutil
    db = load_embeddings()
    if pet_id not in db:
        return False
    del db[pet_id]
    save_embeddings(db)
    pet_dir = REGISTERED_DIR / pet_id
    if pet_dir.exists():
        shutil.rmtree(pet_dir)
    log.info(f"Pet removido: {pet_id}")
    return True


# ══════════════════════════════════════════════════════════
#  CHECK-IN
# ══════════════════════════════════════════════════════════
def checkin(image_path: str,
            threshold: float = SIMILARITY_THRESHOLD,
            margin: float    = MARGIN_THRESHOLD) -> dict:
    db = load_embeddings()
    if not db:
        return {"status":"erro","mensagem":"Nenhum pet cadastrado ainda."}

    crop, bbox = detect_and_crop(image_path)
    query_emb  = extract_embedding(crop).reshape(1,-1)

    scores = sorted(
        [(float(cosine_similarity(query_emb, e["embedding"].reshape(1,-1))[0][0]), pid)
         for pid, e in db.items()],
        reverse=True
    )

    best_sim, best_id = scores[0]
    second_sim        = scores[1][0] if len(scores)>1 else 0.0
    gap               = best_sim - second_sim

    ts     = datetime.now().isoformat()
    result = {}

    if best_sim < threshold:
        result = {
            "status":           "nao_identificado",
            "motivo":           "similaridade_insuficiente",
            "similaridade":     round(best_sim,4),
            "melhor_candidato": db[best_id]["info"]["nome"],
            "mensagem":         f"Nenhum pet reconhecido. Melhor similaridade: {best_sim*100:.1f}% (mínimo: {threshold*100:.0f}%)",
            "bbox":             [int(v) for v in bbox] if bbox else None,
            "timestamp":        ts,
        }
    elif len(scores)>1 and gap < margin:
        result = {
            "status":           "nao_identificado",
            "motivo":           "ambiguidade",
            "similaridade":     round(best_sim,4),
            "melhor_candidato": db[best_id]["info"]["nome"],
            "mensagem":         f"Resultado ambíguo (margem: {gap*100:.1f}%). Tente com melhor iluminação.",
            "bbox":             [int(v) for v in bbox] if bbox else None,
            "timestamp":        ts,
        }
    else:
        info   = db[best_id]["info"]
        result = {
            "status":       "identificado",
            "similaridade": round(best_sim,4),
            "margem":       round(gap,4),
            "bbox":         [int(v) for v in bbox] if bbox else None,
            "timestamp":    ts,
            **info,
        }

    # Salva log do check-in (sem imagens, apenas dados)
    _log_checkin(result)
    return result


def _log_checkin(result: dict):
    logs = []
    if CHECKIN_LOG.exists():
        try:
            with open(CHECKIN_LOG,"r",encoding="utf-8") as f:
                logs = json.load(f)
        except Exception:
            logs = []

    entry = {
        "timestamp":    result.get("timestamp",""),
        "status":       result.get("status",""),
        "motivo":       result.get("motivo",""),
        "similaridade": result.get("similaridade",0),
        "margem":       result.get("margem",0),
        "pet_id":       result.get("pet_id",""),
        "nome":         result.get("nome",""),
        "raca":         result.get("raca",""),
        "tutor":        result.get("tutor",""),
        "melhor_candidato": result.get("melhor_candidato",""),
        "mensagem":     result.get("mensagem",""),
    }
    logs.append(entry)
    with open(CHECKIN_LOG,"w",encoding="utf-8") as f:
        json.dump(logs, f, ensure_ascii=False, indent=2)


# ══════════════════════════════════════════════════════════
#  ANOTAÇÃO VISUAL
# ══════════════════════════════════════════════════════════
def annotate_image(image_path: str, result: dict, output_path: str):
    img = cv2.imread(image_path)
    if img is None:
        return output_path
    if result.get("bbox"):
        x1,y1,x2,y2 = result["bbox"]
        color = (50,200,80) if result["status"]=="identificado" else (50,80,220)
        cv2.rectangle(img,(x1,y1),(x2,y2),color,3)
    font = cv2.FONT_HERSHEY_SIMPLEX
    if result["status"]=="identificado":
        lines = [
            f"CHECK-IN OK: {result['nome']}",
            f"Raca: {result['raca']}  |  Tutor: {result['tutor']}",
            f"Similaridade: {result['similaridade']*100:.1f}%  Margem: {result.get('margem',0)*100:.1f}%",
        ]
        color = (50,200,80)
    else:
        lines = ["NAO IDENTIFICADO", result.get("mensagem","")[:60]]
        color = (50,80,220)
    for i,line in enumerate(lines):
        y = 35+i*30
        (tw,th),_ = cv2.getTextSize(line,font,0.65,2)
        cv2.rectangle(img,(8,y-th-5),(14+tw,y+6),(20,20,20),-1)
        cv2.putText(img,line,(11,y),font,0.65,color,2,cv2.LINE_AA)
    cv2.imwrite(output_path,img)
    return output_path


# ══════════════════════════════════════════════════════════
#  DASHBOARD — lê logs
# ══════════════════════════════════════════════════════════
def get_checkin_logs() -> list:
    if not CHECKIN_LOG.exists():
        return []
    try:
        with open(CHECKIN_LOG,"r",encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []