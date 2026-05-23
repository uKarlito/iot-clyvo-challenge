# PetCheck — Reconhecimento Visual de Pets para Check-in Automatizado

**Clyvo VET · FIAP 2026 · Disruptive Architectures: IoT, IoB & Generative AI**

---

## O que é

PetCheck é um sistema de **check-in automatizado para clínicas veterinárias** baseado em visão computacional. Ao invés de buscar o tutor pelo nome ou CPF, a câmera da recepção reconhece o pet ao chegar e abre o perfil completo do paciente automaticamente — sem fricção, sem digitação.

O sistema se integra ao ecossistema **Clyvo VET**, alimentando dados longitudinais estruturados e reduzindo a descontinuidade no cuidado preventivo.

---

## Tecnologias utilizadas

| Tecnologia | Versão | Uso |
|---|---|---|
| **Python** | 3.9+ | Backend e scripts de processamento |
| **YOLOv8n** (Ultralytics) | latest | Detecção e localização do animal na imagem |
| **OpenCV** | 4.x | Processamento de imagem, extração de features e anotação visual |
| **scikit-learn** | latest | Cálculo de similaridade por cosseno entre embeddings |
| **Flask** | 3.x | Servidor web e API REST |
| **NumPy / Pillow** | latest | Manipulação de arrays e imagens |

---

## Arquitetura do sistema

```
[Câmera / Foto]
      │
      ▼
[YOLOv8 — Detecção do animal]
      │  bounding box + espécie
      ▼
[Extração de Embedding Visual (~45 dimensões)]
  ├─ Histograma HSV (cor e saturação da pelagem)
  ├─ Gradientes Sobel (textura da pelagem)
  └─ Proporção geométrica W/H
      │
      ▼
[Cosine Similarity vs. banco de embeddings]
      │
      ▼
[Resultado: perfil do pet ou "não identificado"]
      │
      ▼
[Interface Web / API REST]
```

---

## Estrutura do projeto

```
iot-clyvo-challenge/
├── app.py               # Interface web (Flask) + rotas da API REST
├── pet_recognition.py   # Core: detecção, embedding, cadastro e check-in
├── embeddings.pkl       # Banco de embeddings (gerado automaticamente)
├── registered_pets/     # Fotos e metadados dos pets cadastrados
│   └── <pet_id>/
│       ├── photo.jpg
│       └── info.json
├── uploads/             # Uploads temporários (limpo automaticamente)
└── README.md
```

---

## Como rodar

### Pré-requisitos

- Python 3.9 ou superior
- ~500MB de espaço livre (modelo YOLO + dependências)
- Não requer GPU — funciona em CPU

### 1. Instalar dependências

```bash
pip install ultralytics opencv-python-headless numpy pillow scikit-learn flask
```

> Na primeira execução, o YOLOv8 baixa o modelo automaticamente (~6MB).

### 2. Rodar o servidor

```bash
cd iot-clyvo-challenge
python app.py
```

### 3. Acessar no navegador

```
http://localhost:5000
```

---

## Como usar a interface

### Cadastrar um pet
1. Acesse a aba **Cadastrar Pet** na sidebar
2. Preencha nome, raça, espécie e dados do tutor
3. Adicione **ao menos 3 fotos** do pet (mais fotos = maior precisão)
4. Clique em **Cadastrar Pet**

### Fazer check-in
1. Acesse a aba **Check-in**
2. Envie uma foto ou use a câmera ao vivo
3. Clique em **Identificar Pet**
4. O sistema exibe o perfil completo com barra de similaridade

### Gerenciar pets cadastrados
- Aba **Pets**: visualize, edite ou remova qualquer cadastro

### Acompanhar métricas
- Aba **Dashboard**: veja taxa de acerto, histórico de check-ins e gráficos de desempenho

---

## Como funciona o reconhecimento

### 1. Detecção (YOLOv8)
O modelo detecta cães e gatos na imagem, retorna o bounding box com maior confiança e recorta o animal com 10% de padding.

### 2. Embedding Visual
Cada animal recortado é representado por um vetor de ~45 dimensões:

- **Histograma HSV** — captura cor e saturação da pelagem (16 + 8 + 4 bins)
- **Gradientes de Sobel** — captura textura e padrão da pelagem (16 bins)
- **Proporção W/H** — captura a forma e porte do animal (1 valor)

### 3. Matching por Similaridade de Cosseno
O embedding da foto de check-in é comparado com todos os cadastrados. Se a similaridade máxima **≥ 0.82** (limiar configurável), o pet é identificado.

---

## Resultados parciais (Proof of Concept)

| Métrica | Resultado |
|---|---|
| Confiança média de detecção (YOLOv8n) | **> 85%** |
| Acurácia de identificação entre pelagens distintas | **~90%** |
| Latência média por check-in (CPU local) | **< 2 segundos** |
| Limiar de similaridade (padrão) | **0.82** |

---

## Integração com o App Clyvo VET

```
Check-in por Visão Computacional       App Principal Clyvo VET
──────────────────────────────         ─────────────────────────────────
Pet reconhecido na recepção  ──────►  Perfil abre automaticamente
                                       Formulário pré-preenchido
                                       Histórico clínico carregado
                                       IA gera insights do animal
                                       WhatsApp: tutor é notificado
```

O PetCheck atua como **ponto de entrada inteligente** da jornada clínica — eliminando a fricção no check-in e alimentando os dados longitudinais que a Clyvo VET precisa para cuidado preventivo contínuo.

---

## API REST

| Método | Rota | Descrição |
|---|---|---|
| `GET` | `/` | Interface web |
| `POST` | `/register` | Cadastrar novo pet (multipart/form-data) |
| `POST` | `/checkin` | Identificar pet por foto |
| `GET` | `/pets` | Listar todos os pets cadastrados |
| `PUT` | `/pets/<id>` | Atualizar dados de um pet |
| `DELETE` | `/pets/<id>` | Remover pet do sistema |
| `GET` | `/dashboard` | Retornar histórico de check-ins |

---

## Próximos passos

- [ ] Integrar via API REST ao app principal (enviar perfil identificado)
- [ ] Adicionar múltiplas fotos por pet para embedding mais robusto
- [ ] Fine-tuning do modelo em dataset de raças específicas brasileiras
- [ ] Deploy em edge device (Raspberry Pi) para câmera de recepção real
- [ ] Integração com MQTT para notificação em tempo real da chegada do pet
- [ ] Autenticação e controle de acesso por clínica

---

## Equipe

**FIAP 2026 — Disruptive Architectures: IoT, IoB & Generative AI**
Parceiro: **Clyvo VET**
