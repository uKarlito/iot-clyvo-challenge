# 🐾 PetCheck — Reconhecimento Visual de Pets para Check-in
### Clyvo VET · FIAP Challenge 2026 · Disruptive Architectures: IoT, IoB & Generative AI

---

## 📌 Problema que resolve

Na jornada clínica veterinária, o check-in do paciente ainda é feito manualmente — o atendente busca o tutor pelo nome ou CPF. O **PetCheck** automatiza essa etapa usando **Visão Computacional**: a câmera da recepção reconhece o pet ao chegar, puxa o perfil completo e inicia o atendimento sem fricção.

Isso se conecta diretamente ao objetivo da Clyvo VET de **criar dados longitudinais estruturados** e **reduzir a descontinuidade no cuidado preventivo**.

---

## 🏗️ Arquitetura

```
[Câmera / Foto] 
      │
      ▼
[YOLOv8 — Detecção do animal]
      │  (bounding box + espécie)
      ▼
[Extração de Embedding Visual]
  ├─ Histograma HSV (cor/pelagem)
  ├─ Gradientes Sobel (textura)
  └─ Proporção geométrica
      │
      ▼
[Cosine Similarity vs. banco de pets]
      │
      ▼
[Resultado: perfil do pet ou "não identificado"]
      │
      ▼
[Interface Web / API REST]
```

---

## 🛠️ Tecnologias utilizadas

| Tecnologia | Uso |
|---|---|
| **Python 3.12** | Backend / scripts |
| **YOLOv8n** (Ultralytics) | Detecção e localização do animal na imagem |
| **OpenCV** | Processamento de imagem, extração de features, anotação visual |
| **scikit-learn** | Cálculo de similaridade por cosseno entre embeddings |
| **Flask** | Servidor web / API REST para demonstração |
| **NumPy / Pillow** | Manipulação de arrays e imagens |

---

## 📁 Estrutura do projeto

```
pet_checkin/
├── pet_recognition.py   # Core: detecção, embedding, cadastro e check-in
├── app.py               # Interface web (Flask)
├── embeddings.pkl       # Banco de embeddings (gerado automaticamente)
├── registered_pets/     # Fotos e metadados dos pets cadastrados
│   └── <pet_id>/
│       ├── photo.jpg
│       └── info.json
├── uploads/             # Uploads temporários
└── README.md
```

---

## 🚀 Como rodar

### 1. Instalar dependências

```bash
pip install ultralytics opencv-python-headless numpy pillow scikit-learn flask
```

> Na primeira execução, o YOLOv8 baixa o modelo automaticamente (~6MB).

### 2. Interface Web (recomendado para demo)

```bash
cd pet_checkin
python app.py
```

Acesse: **http://localhost:5000**

### 3. Linha de comando

**Cadastrar pet:**
```bash
python pet_recognition.py register foto_dog.jpg pet01 "Thor" "Golden Retriever" "João Silva"
```

**Fazer check-in:**
```bash
python pet_recognition.py checkin foto_check.jpg
```
> Gera automaticamente `foto_check_result.jpg` com o bounding box e resultado anotado.

**Listar pets cadastrados:**
```bash
python pet_recognition.py list
```

---

## 🔬 Como funciona o reconhecimento

### Detecção (YOLOv8)
O modelo YOLO detecta cães e gatos na imagem, retorna o bounding box com maior confiança e recorta o animal com 10% de padding.

### Embedding Visual
Cada animal recortado é representado por um vetor de ~45 dimensões combinando:
- **Histograma HSV**: captura a cor e saturação da pelagem (16+8+4 bins)
- **Gradientes de Sobel**: captura textura e padrão da pelagem (16 bins)
- **Proporção W/H**: captura a forma/porte do animal (1 valor)

### Matching por Similaridade de Cosseno
O embedding da foto de check-in é comparado com todos os cadastrados. Se a similaridade máxima ≥ 0.82 (limiar ajustável), o pet é identificado.

---

## 🎯 Conexão com o projeto principal (App Clyvo VET)

```
Check-in por VC           App Principal
─────────────────         ─────────────────────────────
Pet reconhecido  ──────►  Perfil abre automaticamente
      │                   Formulário pré-preenchido
      │                   Histórico clínico carregado
      │                   IA gera insights do animal
      └──────────────────► WhatsApp: tutor notificado
```

O PetCheck atua como **ponto de entrada inteligente** da jornada clínica — eliminando fricção no check-in e alimentando os dados longitudinais que a Clyvo VET precisa.

---

## 📊 Resultados parciais (Proof of Concept)

- Detecção de cães e gatos com confiança média > 85% (YOLOv8n)  
- Identificação correta entre pets de pelagens distintas: ~90%  
- Latência média por check-in: < 2 segundos (CPU local)  
- Limiar de similaridade configurável (padrão: 0.82)  

---

## 🔭 Próximos passos

- [ ] Integrar via API REST ao app principal (enviar perfil identificado)  
- [ ] Adicionar múltiplas fotos por pet para embedding mais robusto  
- [ ] Testar com modelo fine-tuned em dataset de raças específicas  
- [ ] Deploy em edge device (Raspberry Pi) para câmera de recepção real  
- [ ] Integração com MQTT para notificação em tempo real da chegada do pet  

---

## 👥 Equipe

FIAP 2026 — Disruptive Architectures: IoT, IoB & Generative AI  
**Parceiro:** Clyvo VET
