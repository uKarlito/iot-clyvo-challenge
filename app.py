"""
Interface Web — PetCheck
Sobe um servidor Flask simples para demonstração visual no pitch.
"""

import os
import json
import uuid
import base64
from pathlib import Path
from flask import Flask, request, jsonify, render_template_string
import cv2

from pet_recognition import register_pet, checkin, annotate_image, load_embeddings

app = Flask(__name__)
UPLOAD_DIR = Path(__file__).parent / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

# ── HTML da interface ─────────────────────────────────────
HTML = """
<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>PetCheck · Clyvo VET</title>
<style>
  :root {
    --bg: #f0f4f8; --card: #ffffff; --primary: #1a3c5e;
    --accent: #2ecc71; --danger: #e74c3c; --text: #2c3e50;
    --muted: #7f8c8d; --border: #dde3ea; --radius: 12px;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Segoe UI', system-ui, sans-serif; background: var(--bg); color: var(--text); }

  header {
    background: var(--primary); color: #fff; padding: 18px 32px;
    display: flex; align-items: center; gap: 14px;
    box-shadow: 0 2px 8px rgba(0,0,0,.18);
  }
  header .logo { font-size: 1.6rem; font-weight: 700; letter-spacing: -0.5px; }
  header .tag  { background: var(--accent); color: #fff; font-size: .7rem;
                  padding: 3px 9px; border-radius: 20px; font-weight: 600; }
  header .sub  { font-size: .82rem; opacity: .7; margin-left: auto; }

  .container { max-width: 1100px; margin: 32px auto; padding: 0 20px;
               display: grid; grid-template-columns: 1fr 1fr; gap: 24px; }

  .card { background: var(--card); border-radius: var(--radius);
          padding: 28px; box-shadow: 0 2px 12px rgba(0,0,0,.07); }
  .card h2 { font-size: 1.05rem; font-weight: 700; margin-bottom: 18px;
             padding-bottom: 10px; border-bottom: 2px solid var(--border);
             display: flex; align-items: center; gap: 8px; }
  .card h2 span { font-size: 1.2rem; }

  .full { grid-column: 1 / -1; }

  label  { display: block; font-size: .82rem; font-weight: 600;
           color: var(--muted); margin-bottom: 5px; margin-top: 14px; }
  input[type=text], textarea {
    width: 100%; padding: 9px 12px; border: 1.5px solid var(--border);
    border-radius: 8px; font-size: .9rem; transition: border .2s;
  }
  input[type=text]:focus, textarea:focus { border-color: var(--primary); outline: none; }
  textarea { resize: vertical; min-height: 60px; }

  .upload-area {
    border: 2px dashed var(--border); border-radius: 10px;
    padding: 24px; text-align: center; cursor: pointer;
    transition: all .2s; margin-top: 14px;
  }
  .upload-area:hover { border-color: var(--primary); background: #f7f9fc; }
  .upload-area .icon  { font-size: 2rem; }
  .upload-area p      { font-size: .85rem; color: var(--muted); margin-top: 6px; }
  input[type=file]    { display: none; }

  .preview-wrap { margin-top: 12px; text-align: center; }
  .preview-wrap img { max-width: 100%; max-height: 220px;
                       border-radius: 8px; border: 1.5px solid var(--border); }

  .btn {
    display: inline-flex; align-items: center; gap: 7px;
    padding: 11px 22px; border-radius: 8px; border: none;
    font-size: .9rem; font-weight: 600; cursor: pointer;
    transition: opacity .15s, transform .1s; margin-top: 18px;
  }
  .btn:hover  { opacity: .88; }
  .btn:active { transform: scale(.97); }
  .btn-primary { background: var(--primary); color: #fff; }
  .btn-green   { background: var(--accent);  color: #fff; }
  .btn-full    { width: 100%; justify-content: center; }

  .result-box {
    margin-top: 18px; padding: 16px 18px;
    border-radius: 10px; font-size: .88rem; line-height: 1.7;
    display: none;
  }
  .result-ok   { background: #eafaf1; border: 1.5px solid #a9dfbf; }
  .result-fail { background: #fdf2f0; border: 1.5px solid #f1aaa0; }

  .result-box h3 { font-size: 1rem; margin-bottom: 8px; }
  .result-box .badge {
    display: inline-block; padding: 3px 10px; border-radius: 20px;
    font-size: .75rem; font-weight: 700; margin-bottom: 10px;
  }
  .badge-ok   { background: var(--accent);  color: #fff; }
  .badge-fail { background: var(--danger);  color: #fff; }

  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px 16px; }
  .kv span.k { font-weight: 700; }

  .pets-table { width: 100%; border-collapse: collapse; font-size: .87rem; }
  .pets-table th {
    background: var(--primary); color: #fff; padding: 10px 14px;
    text-align: left; font-weight: 600;
  }
  .pets-table tr:nth-child(even) { background: #f7f9fc; }
  .pets-table td { padding: 10px 14px; border-bottom: 1px solid var(--border); }
  .pets-table tr:last-child td { border: none; }

  .spinner {
    display: none; width: 20px; height: 20px; border: 3px solid #fff3;
    border-top-color: #fff; border-radius: 50%; animation: spin .7s linear infinite;
  }
  @keyframes spin { to { transform: rotate(360deg); } }

  .sim-bar-wrap { margin-top: 6px; background: #e0e0e0; border-radius: 20px; height: 8px; }
  .sim-bar { height: 8px; border-radius: 20px; transition: width .5s; }
</style>
</head>
<body>

<header>
  <div>
    <div class="logo">🐾 PetCheck</div>
    <div style="font-size:.75rem;opacity:.6;margin-top:2px;">by Clyvo VET · FIAP Challenge 2026</div>
  </div>
  <span class="tag">Visão Computacional</span>
  <span class="sub">Check-in por reconhecimento visual</span>
</header>

<div class="container">

  <!-- CADASTRO -->
  <div class="card">
    <h2><span>📋</span> Cadastrar Pet</h2>

    <label>Nome do Pet</label>
    <input type="text" id="reg-nome" placeholder="Ex: Thor">

    <label>Raça</label>
    <input type="text" id="reg-raca" placeholder="Ex: Golden Retriever">

    <label>Espécie</label>
    <input type="text" id="reg-especie" placeholder="Ex: Cachorro">

    <label>Nome do Tutor</label>
    <input type="text" id="reg-tutor" placeholder="Ex: João Silva">

    <label>Telefone</label>
    <input type="text" id="reg-tel" placeholder="(11) 99999-9999">

    <label>Observações clínicas</label>
    <textarea id="reg-obs" placeholder="Alergias, condições crônicas..."></textarea>

    <div class="upload-area" id="reg-drop" onclick="document.getElementById('reg-file').click()">
      <div class="icon">📷</div>
      <p>Clique ou arraste a foto do pet</p>
    </div>
    <input type="file" id="reg-file" accept="image/*">

    <div class="preview-wrap" id="reg-preview"></div>

    <button class="btn btn-primary btn-full" onclick="registerPet()">
      <span>Cadastrar</span>
      <div class="spinner" id="reg-spin"></div>
    </button>

    <div class="result-box" id="reg-result"></div>
  </div>

  <!-- CHECK-IN -->
  <div class="card">
    <h2><span>🔍</span> Check-in por Reconhecimento</h2>
    <p style="font-size:.85rem;color:var(--muted);margin-bottom:4px;">
      Envie uma foto do pet que chegou à clínica.<br>
      O sistema identifica automaticamente e exibe o perfil.
    </p>

    <div class="upload-area" id="ci-drop" onclick="document.getElementById('ci-file').click()">
      <div class="icon">📸</div>
      <p>Clique ou arraste a foto para o check-in</p>
    </div>
    <input type="file" id="ci-file" accept="image/*">

    <div class="preview-wrap" id="ci-preview"></div>

    <button class="btn btn-green btn-full" onclick="doCheckin()">
      <span>Identificar Pet</span>
      <div class="spinner" id="ci-spin"></div>
    </button>

    <div class="result-box" id="ci-result"></div>
  </div>

  <!-- LISTA DE PETS -->
  <div class="card full">
    <h2><span>🐶</span> Pets Cadastrados <button class="btn btn-primary" style="margin-top:0;padding:6px 14px;font-size:.8rem;" onclick="loadPets()">Atualizar</button></h2>
    <div id="pets-list"><p style="color:var(--muted);font-size:.88rem;">Clique em "Atualizar" para ver os pets cadastrados.</p></div>
  </div>

</div>

<script>
// ── Preview de imagem ──────────────────────────────────
function setupPreview(inputId, previewId) {
  document.getElementById(inputId).addEventListener('change', function() {
    const file = this.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = e => {
      document.getElementById(previewId).innerHTML =
        `<img src="${e.target.result}" alt="preview">`;
    };
    reader.readAsDataURL(file);
  });
}
setupPreview('reg-file', 'reg-preview');
setupPreview('ci-file',  'ci-preview');

// ── Cadastrar Pet ──────────────────────────────────────
async function registerPet() {
  const file = document.getElementById('reg-file').files[0];
  if (!file) return alert('Selecione uma foto.');

  const nome = document.getElementById('reg-nome').value.trim();
  if (!nome) return alert('Informe o nome do pet.');

  const spin = document.getElementById('reg-spin');
  spin.style.display = 'block';

  const fd = new FormData();
  fd.append('file',     file);
  fd.append('nome',     nome);
  fd.append('raca',     document.getElementById('reg-raca').value);
  fd.append('especie',  document.getElementById('reg-especie').value);
  fd.append('tutor',    document.getElementById('reg-tutor').value);
  fd.append('telefone', document.getElementById('reg-tel').value);
  fd.append('obs',      document.getElementById('reg-obs').value);

  try {
    const r = await fetch('/register', { method: 'POST', body: fd });
    const d = await r.json();
    const box = document.getElementById('reg-result');
    if (d.status === 'ok') {
      box.className = 'result-box result-ok';
      box.innerHTML = `<h3>✅ Pet cadastrado com sucesso!</h3>
        <div class="grid-2">
          <div class="kv"><span class="k">Nome:</span> ${d.info.nome}</div>
          <div class="kv"><span class="k">Raça:</span> ${d.info.raca}</div>
          <div class="kv"><span class="k">Tutor:</span> ${d.info.tutor}</div>
          <div class="kv"><span class="k">Espécie detectada:</span> ${d.info.especie_detectada}</div>
          <div class="kv"><span class="k">Confiança YOLO:</span> ${(d.info.deteccao_conf*100).toFixed(1)}%</div>
          <div class="kv"><span class="k">ID:</span> ${d.info.pet_id}</div>
        </div>`;
    } else {
      box.className = 'result-box result-fail';
      box.innerHTML = `<h3>❌ Erro ao cadastrar</h3><p>${d.message}</p>`;
    }
    box.style.display = 'block';
  } catch(e) {
    alert('Erro de comunicação: ' + e);
  } finally {
    spin.style.display = 'none';
  }
}

// ── Check-in ───────────────────────────────────────────
async function doCheckin() {
  const file = document.getElementById('ci-file').files[0];
  if (!file) return alert('Selecione uma foto.');

  const spin = document.getElementById('ci-spin');
  spin.style.display = 'block';

  const fd = new FormData();
  fd.append('file', file);

  try {
    const r = await fetch('/checkin', { method: 'POST', body: fd });
    const d = await r.json();
    const box = document.getElementById('ci-result');
    const sim = (d.similaridade * 100).toFixed(1);
    const barColor = d.status === 'identificado' ? '#2ecc71' : '#e74c3c';

    if (d.status === 'identificado') {
      box.className = 'result-box result-ok';
      box.innerHTML = `
        <span class="badge badge-ok">✓ PET IDENTIFICADO</span>
        <div class="grid-2">
          <div class="kv"><span class="k">Nome:</span> ${d.nome}</div>
          <div class="kv"><span class="k">Raça:</span> ${d.raca}</div>
          <div class="kv"><span class="k">Tutor:</span> ${d.tutor}</div>
          <div class="kv"><span class="k">Telefone:</span> ${d.telefone || '—'}</div>
          <div class="kv"><span class="k">Observações:</span> ${d.observacoes || '—'}</div>
          <div class="kv"><span class="k">Espécie:</span> ${d.especie_detectada}</div>
        </div>
        <div style="margin-top:12px">
          <div style="font-size:.8rem;font-weight:700;color:var(--muted)">
            Similaridade: ${sim}%
          </div>
          <div class="sim-bar-wrap">
            <div class="sim-bar" style="width:${sim}%;background:${barColor}"></div>
          </div>
        </div>
        ${d.annotated_b64 ? `<img src="data:image/jpeg;base64,${d.annotated_b64}"
          style="margin-top:14px;max-width:100%;border-radius:8px;border:1.5px solid #a9dfbf">` : ''}`;
    } else {
      box.className = 'result-box result-fail';
      box.innerHTML = `
        <span class="badge badge-fail">✗ NÃO IDENTIFICADO</span>
        <p>${d.mensagem || 'Pet não encontrado no cadastro.'}</p>
        ${d.melhor_candidato ? `<p style="margin-top:6px;font-size:.85rem;color:var(--muted)">
          Candidato mais próximo: <strong>${d.melhor_candidato}</strong></p>` : ''}
        <div style="margin-top:10px">
          <div style="font-size:.8rem;font-weight:700;color:var(--muted)">
            Similaridade: ${sim}%
          </div>
          <div class="sim-bar-wrap">
            <div class="sim-bar" style="width:${sim}%;background:${barColor}"></div>
          </div>
        </div>`;
    }
    box.style.display = 'block';
  } catch(e) {
    alert('Erro: ' + e);
  } finally {
    spin.style.display = 'none';
  }
}

// ── Listar pets ────────────────────────────────────────
async function loadPets() {
  const r = await fetch('/pets');
  const d = await r.json();
  const el = document.getElementById('pets-list');
  if (!d.pets || d.pets.length === 0) {
    el.innerHTML = '<p style="color:var(--muted);font-size:.88rem;">Nenhum pet cadastrado ainda.</p>';
    return;
  }
  el.innerHTML = `<table class="pets-table">
    <thead><tr>
      <th>Nome</th><th>Raça</th><th>Espécie</th><th>Tutor</th><th>Telefone</th><th>Cadastrado em</th>
    </tr></thead>
    <tbody>
      ${d.pets.map(p => `<tr>
        <td><strong>${p.nome}</strong></td>
        <td>${p.raca}</td>
        <td>${p.especie}</td>
        <td>${p.tutor}</td>
        <td>${p.telefone || '—'}</td>
        <td>${new Date(p.data_cadastro).toLocaleDateString('pt-BR')}</td>
      </tr>`).join('')}
    </tbody>
  </table>`;
}
</script>
</body>
</html>
"""

# ── Rotas ──────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/register", methods=["POST"])
def route_register():
    file = request.files.get("file")
    if not file:
        return jsonify({"status": "erro", "message": "Sem arquivo."}), 400

    pet_id  = str(uuid.uuid4())[:8]
    ext     = Path(file.filename).suffix or ".jpg"
    path    = str(UPLOAD_DIR / f"{pet_id}_reg{ext}")
    file.save(path)

    metadata = {
        "nome":       request.form.get("nome", ""),
        "raca":       request.form.get("raca", ""),
        "especie":    request.form.get("especie", ""),
        "tutor":      request.form.get("tutor", ""),
        "telefone":   request.form.get("telefone", ""),
        "observacoes": request.form.get("obs", ""),
    }

    try:
        info = register_pet(path, pet_id, metadata)
        return jsonify({"status": "ok", "info": info})
    except Exception as e:
        return jsonify({"status": "erro", "message": str(e)}), 500


@app.route("/checkin", methods=["POST"])
def route_checkin():
    file = request.files.get("file")
    if not file:
        return jsonify({"status": "erro", "message": "Sem arquivo."}), 400

    tmp_id  = str(uuid.uuid4())[:8]
    ext     = Path(file.filename).suffix or ".jpg"
    path    = str(UPLOAD_DIR / f"{tmp_id}_ci{ext}")
    file.save(path)

    result = checkin(path)

    # Gera imagem anotada e converte para base64
    ann_path = str(UPLOAD_DIR / f"{tmp_id}_ann{ext}")
    annotate_image(path, result, ann_path)
    with open(ann_path, "rb") as f:
        result["annotated_b64"] = base64.b64encode(f.read()).decode()

    return jsonify(result)


@app.route("/pets")
def route_pets():
    db = load_embeddings()
    pets = [entry["info"] for entry in db.values()]
    return jsonify({"pets": pets, "total": len(pets)})


if __name__ == "__main__":
    print("🌐  Servidor rodando em http://localhost:5000")
    app.run(debug=False, host="0.0.0.0", port=5000)
