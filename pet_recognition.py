"""
=============================================================
 PetCheck - Reconhecimento Visual de Pets para Check-in
 Clyvo VET | FIAP Challenge 2026
=============================================================
 Fluxo:
   1. Cadastro: salva foto do pet + metadados (nome, raça, tutor)
   2. Check-in: compara nova foto com pets cadastrados
                via embeddings de histograma + textura (OpenCV)
   3. Resultado: retorna perfil do pet identificado
=============================================================
 Dependências: opencv-python, numpy, pillow, scikit-learn, flask
 NÃO precisa de GPU nem modelos externos — roda 100% local.
=============================================================
"""

import os
import json
import pickle
import logging
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("petcheck")

# ── Caminhos ──────────────────────────────────────────────
BASE_DIR        = Path(__file__).parent
REGISTERED_DIR  = BASE_DIR / "registered_pets"
EMBEDDINGS_FILE = BASE_DIR / "embeddings.pkl"
REGISTERED_DIR.mkdir(exist_ok=True)


# ══════════════════════════════════════════════════════════
#  DETECÇÃO DE ANIMAL — Haar Cascade (built-in no OpenCV)
# ══════════════════════════════════════════════════════════
def get_cascade():
    """Tenta carregar cascade de gato (built-in OpenCV). Fallback: imagem inteira."""
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalcatface_extended.xml"
    if os.path.exists(cascade_path):
        return cv2.CascadeClassifier(cascade_path)
    return None

CASCADE = get_cascade()


def detect_and_crop(image_path: str):
    """
    Tenta detectar o rosto/corpo do animal com Haar Cascade.
    Se não detectar, usa a imagem inteira.
    Retorna: (crop_bgr, bbox_or_None)
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Não foi possível abrir: {image_path}")

    if CASCADE is not None:
        gray   = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces  = CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(40, 40))
        if len(faces) > 0:
            # Pega o maior bounding box detectado
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
            pad = int(max(w, h) * 0.15)
            x1 = max(0, x - pad);       y1 = max(0, y - pad)
            x2 = min(img.shape[1], x + w + pad)
            y2 = min(img.shape[0],  y + h + pad)
            return img[y1:y2, x1:x2], (x1, y1, x2, y2)

    # Fallback: imagem inteira
    return img, None


# ══════════════════════════════════════════════════════════
#  EXTRAÇÃO DE EMBEDDING VISUAL
# ══════════════════════════════════════════════════════════
def extract_embedding(img_bgr: np.ndarray) -> np.ndarray:
    """
    Vetor de ~61 dimensões combinando:
      • Histograma HSV  — cor e saturação da pelagem  (28 bins)
      • Histograma LBP  — textura/padrão da pelagem   (16 bins)
      • Histograma de gradientes (Sobel)               (16 bins)
      • Proporção W/H do recorte                       (1 valor)
    """
    resized     = cv2.resize(img_bgr, (128, 128))
    img_hsv     = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    gray        = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # 1) Histograma HSV
    h_hist = cv2.calcHist([img_hsv], [0], None, [16], [0, 180]).flatten()
    s_hist = cv2.calcHist([img_hsv], [1], None, [8],  [0, 256]).flatten()
    v_hist = cv2.calcHist([img_hsv], [2], None, [4],  [0, 256]).flatten()
    hsv_feat = np.concatenate([h_hist, s_hist, v_hist])
    hsv_feat /= (hsv_feat.sum() + 1e-7)

    # 2) Local Binary Pattern simplificado (textura)
    lbp_hist = np.zeros(16)
    for i in range(1, gray.shape[0] - 1):
        for j in range(1, gray.shape[1] - 1):
            center  = gray[i, j]
            pattern = 0
            neighbors = [gray[i-1,j-1], gray[i-1,j], gray[i-1,j+1],
                         gray[i,j+1],   gray[i+1,j+1], gray[i+1,j],
                         gray[i+1,j-1], gray[i,j-1]]
            for k, nb in enumerate(neighbors):
                if nb >= center:
                    pattern |= (1 << k)
            lbp_hist[pattern % 16] += 1
    lbp_hist /= (lbp_hist.sum() + 1e-7)

    # 3) Gradientes Sobel (textura global)
    gx   = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy   = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag  = np.sqrt(gx**2 + gy**2)
    grad_hist = np.histogram(mag, bins=16, range=(0, 255))[0].astype(float)
    grad_hist /= (grad_hist.sum() + 1e-7)

    # 4) Proporção
    h, w  = img_bgr.shape[:2]
    ratio = np.array([w / (h + 1e-7)])

    return np.concatenate([hsv_feat, lbp_hist, grad_hist, ratio])


# ══════════════════════════════════════════════════════════
#  BANCO DE EMBEDDINGS
# ══════════════════════════════════════════════════════════
def load_embeddings() -> dict:
    if EMBEDDINGS_FILE.exists():
        with open(EMBEDDINGS_FILE, "rb") as f:
            return pickle.load(f)
    return {}

def save_embeddings(db: dict):
    with open(EMBEDDINGS_FILE, "wb") as f:
        pickle.dump(db, f)


# ══════════════════════════════════════════════════════════
#  CADASTRO DE PET
# ══════════════════════════════════════════════════════════
def register_pet(image_path: str, pet_id: str, metadata: dict) -> dict:
    """
    Cadastra um pet no sistema com seus metadados e embedding visual.
    metadata: {nome, raca, especie, tutor, telefone, observacoes}
    """
    crop, bbox = detect_and_crop(image_path)

    pet_dir   = REGISTERED_DIR / pet_id
    pet_dir.mkdir(exist_ok=True)
    crop_path = str(pet_dir / "photo.jpg")
    cv2.imwrite(crop_path, crop)

    embedding = extract_embedding(crop)

    info = {
        "pet_id":        pet_id,
        "nome":          metadata.get("nome", ""),
        "raca":          metadata.get("raca", ""),
        "especie":       metadata.get("especie", ""),
        "tutor":         metadata.get("tutor", ""),
        "telefone":      metadata.get("telefone", ""),
        "observacoes":   metadata.get("observacoes", ""),
        "data_cadastro": datetime.now().isoformat(),
        "bbox_cadastro": list(bbox) if bbox else None,
        "foto_path":     crop_path,
    }

    with open(pet_dir / "info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    db = load_embeddings()
    db[pet_id] = {"embedding": embedding, "info": info}
    save_embeddings(db)

    log.info(f"Pet cadastrado: {info['nome']} (ID: {pet_id})")
    return info


# ══════════════════════════════════════════════════════════
#  CHECK-IN POR RECONHECIMENTO
# ══════════════════════════════════════════════════════════
def checkin(image_path: str, threshold: float = 0.82) -> dict:
    """
    Identifica o pet e retorna o perfil completo.
    threshold: similaridade mínima para match (0–1).
    """
    db = load_embeddings()
    if not db:
        return {"status": "erro", "mensagem": "Nenhum pet cadastrado ainda."}

    crop, bbox     = detect_and_crop(image_path)
    query_emb      = extract_embedding(crop).reshape(1, -1)

    best_id, best_sim = None, -1.0
    for pid, entry in db.items():
        sim = float(cosine_similarity(query_emb, entry["embedding"].reshape(1, -1))[0][0])
        if sim > best_sim:
            best_sim = sim
            best_id  = pid

    if best_sim >= threshold:
        info = db[best_id]["info"]
        return {
            "status":       "identificado",
            "similaridade": round(best_sim, 4),
            "bbox":         list(bbox) if bbox else None,
            **info,
        }
    else:
        return {
            "status":            "nao_identificado",
            "similaridade":      round(best_sim, 4),
            "mensagem":          "Pet não encontrado no cadastro. Similaridade insuficiente.",
            "melhor_candidato":  db[best_id]["info"]["nome"] if best_id else None,
        }


# ══════════════════════════════════════════════════════════
#  ANOTAÇÃO VISUAL
# ══════════════════════════════════════════════════════════
def annotate_image(image_path: str, result: dict, output_path: str):
    img = cv2.imread(image_path)

    if result.get("bbox"):
        x1, y1, x2, y2 = result["bbox"]
        color = (50, 200, 80) if result["status"] == "identificado" else (50, 80, 220)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)

    lines = []
    if result["status"] == "identificado":
        lines = [
            f"CHECK-IN: {result['nome']}",
            f"Raca: {result['raca']}  |  Tutor: {result['tutor']}",
            f"Similaridade: {result['similaridade']*100:.1f}%",
        ]
        color = (50, 200, 80)
    else:
        lines = ["Pet nao identificado",
                 f"Sim: {result['similaridade']*100:.1f}%"]
        color = (50, 80, 220)

    font = cv2.FONT_HERSHEY_SIMPLEX
    for i, line in enumerate(lines):
        y = 35 + i * 30
        (tw, th), _ = cv2.getTextSize(line, font, 0.7, 2)
        cv2.rectangle(img, (8, y - th - 5), (14 + tw, y + 6), (20, 20, 20), -1)
        cv2.putText(img, line, (11, y), font, 0.7, color, 2, cv2.LINE_AA)

    cv2.imwrite(output_path, img)
    return output_path


# ══════════════════════════════════════════════════════════
#  DEMO — linha de comando
# ══════════════════════════════════════════════════════════
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Uso:")
        print("  Cadastrar:  python pet_recognition.py register <foto> <id> <nome> <raca> <tutor>")
        print("  Check-in:   python pet_recognition.py checkin  <foto>")
        print("  Listar:     python pet_recognition.py list")
        sys.exit(0)

    cmd = sys.argv[1]

    if cmd == "register" and len(sys.argv) >= 7:
        _, _, foto, pid, nome, raca, tutor = sys.argv[:7]
        info = register_pet(foto, pid, {"nome": nome, "raca": raca, "tutor": tutor})
        print(json.dumps(info, ensure_ascii=False, indent=2))

    elif cmd == "checkin" and len(sys.argv) >= 3:
        foto   = sys.argv[2]
        result = checkin(foto)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        out = foto.rsplit(".", 1)[0] + "_result." + foto.rsplit(".", 1)[-1]
        annotate_image(foto, result, out)
        print(f"\nImagem anotada salva em: {out}")

    elif cmd == "list":
        db = load_embeddings()
        if not db:
            print("Nenhum pet cadastrado.")
        else:
            print(f"{'ID':<12} {'Nome':<15} {'Raça':<20} {'Tutor':<20}")
            print("-" * 70)
            for pid, entry in db.items():
                i = entry["info"]
                print(f"{pid:<12} {i['nome']:<15} {i['raca']:<20} {i['tutor']:<20}")
    else:
        print("Comando inválido.")
