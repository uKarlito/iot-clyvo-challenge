"""
Interface Web — PetCheck · Clyvo VET · FIAP 2026
"""
import os, json, uuid, base64, tempfile
from pathlib import Path
from flask import Flask, request, jsonify, render_template_string
import cv2, numpy as np

from pet_recognition import (
    register_pet, update_pet, delete_pet,
    checkin, annotate_image,
    load_embeddings, get_checkin_logs, REGISTERED_DIR
)

app      = Flask(__name__)
TEMP_DIR = Path(__file__).parent / "uploads"
TEMP_DIR.mkdir(exist_ok=True)

# ─────────────────────────────────────────────────────────
HTML = r"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PetCheck · Clyvo VET</title>
<style>
:root{
  --bg:#f0f4f8;--card:#fff;--primary:#1a3c5e;--accent:#2ecc71;
  --danger:#e74c3c;--warn:#f39c12;--text:#2c3e50;--muted:#7f8c8d;
  --border:#dde3ea;--radius:12px;
}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Segoe UI',system-ui,sans-serif;background:var(--bg);color:var(--text)}

/* ── NAV ── */
header{background:var(--primary);color:#fff;padding:14px 28px;
  display:flex;align-items:center;gap:14px;box-shadow:0 2px 8px rgba(0,0,0,.2)}
header .logo{font-size:1.4rem;font-weight:700}
header .tag{background:var(--accent);font-size:.65rem;padding:3px 9px;border-radius:20px;font-weight:700}
nav{display:flex;gap:4px;margin-left:auto}
.nav-btn{background:transparent;border:1.5px solid rgba(255,255,255,.3);color:#fff;
  padding:7px 16px;border-radius:8px;cursor:pointer;font-size:.85rem;font-weight:600;transition:.2s}
.nav-btn:hover,.nav-btn.active{background:rgba(255,255,255,.15);border-color:#fff}

/* ── PAGES ── */
.page{display:none}.page.active{display:block}
.container{max-width:1180px;margin:28px auto;padding:0 20px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:22px}
.full{grid-column:1/-1}
.card{background:var(--card);border-radius:var(--radius);padding:26px;
  box-shadow:0 2px 12px rgba(0,0,0,.07)}
.card h2{font-size:1rem;font-weight:700;margin-bottom:18px;
  padding-bottom:10px;border-bottom:2px solid var(--border);
  display:flex;align-items:center;gap:8px}

/* ── FORM ── */
label{display:block;font-size:.78rem;font-weight:700;color:var(--muted);
  margin:13px 0 4px;text-transform:uppercase;letter-spacing:.5px}
input[type=text],textarea,select{width:100%;padding:9px 12px;
  border:1.5px solid var(--border);border-radius:8px;font-size:.9rem;transition:.2s}
input[type=text]:focus,textarea:focus,select:focus{border-color:var(--primary);outline:none}
textarea{resize:vertical;min-height:55px}

/* ── UPLOAD / CAMERA ── */
.media-actions{display:flex;gap:8px;margin-top:12px}
.btn-outline{background:transparent;border:1.5px solid var(--primary);color:var(--primary);
  padding:8px 16px;border-radius:8px;cursor:pointer;font-size:.85rem;font-weight:600;transition:.2s}
.btn-outline:hover{background:var(--primary);color:#fff}
input[type=file]{display:none}

/* ── PHOTO GRID ── */
.photo-grid{display:flex;flex-wrap:wrap;gap:10px;margin-top:14px}
.photo-item{position:relative;width:100px;height:100px;border-radius:8px;overflow:hidden;
  border:2px solid var(--border)}
.photo-item img{width:100%;height:100%;object-fit:cover}
.photo-item .remove-btn{position:absolute;top:3px;right:3px;background:var(--danger);
  color:#fff;border:none;border-radius:50%;width:22px;height:22px;font-size:.75rem;
  cursor:pointer;display:flex;align-items:center;justify-content:center;font-weight:700}
.photo-hint{font-size:.78rem;color:var(--muted);margin-top:6px}

/* ── CAMERA MODAL ── */
.modal-overlay{display:none;position:fixed;inset:0;background:rgba(0,0,0,.65);
  z-index:1000;align-items:center;justify-content:center}
.modal-overlay.open{display:flex}
.modal{background:#fff;border-radius:16px;padding:24px;width:480px;max-width:95vw}
.modal h3{margin-bottom:14px;font-size:1rem}
#camera-feed{width:100%;border-radius:8px;background:#000}
.modal-actions{display:flex;gap:10px;margin-top:14px;justify-content:flex-end}

/* ── BUTTONS ── */
.btn{display:inline-flex;align-items:center;gap:7px;padding:10px 20px;
  border-radius:8px;border:none;font-size:.88rem;font-weight:600;cursor:pointer;
  transition:.15s}
.btn:active{transform:scale(.97)}
.btn-primary{background:var(--primary);color:#fff}
.btn-green{background:var(--accent);color:#fff}
.btn-danger{background:var(--danger);color:#fff}
.btn-warn{background:var(--warn);color:#fff}
.btn-full{width:100%;justify-content:center;margin-top:16px}
.btn:hover{opacity:.85}

/* ── RESULT BOX ── */
.result-box{margin-top:16px;padding:16px 18px;border-radius:10px;
  font-size:.87rem;line-height:1.7;display:none}
.result-ok{background:#eafaf1;border:1.5px solid #a9dfbf}
.result-fail{background:#fdf2f0;border:1.5px solid #f1aaa0}
.badge{display:inline-block;padding:3px 10px;border-radius:20px;
  font-size:.72rem;font-weight:700;margin-bottom:8px}
.badge-ok{background:var(--accent);color:#fff}
.badge-fail{background:var(--danger);color:#fff}
.kv-grid{display:grid;grid-template-columns:1fr 1fr;gap:6px 16px}
.kv span.k{font-weight:700}

/* ── SIM BAR ── */
.sim-wrap{margin-top:10px}
.sim-label{font-size:.78rem;font-weight:700;color:var(--muted);margin-bottom:4px}
.sim-track{background:#e0e0e0;border-radius:20px;height:8px}
.sim-bar{height:8px;border-radius:20px;transition:width .5s}

/* ── PETS TABLE ── */
.pets-table{width:100%;border-collapse:collapse;font-size:.85rem}
.pets-table th{background:var(--primary);color:#fff;padding:10px 12px;text-align:left}
.pets-table tr:nth-child(even){background:#f7f9fc}
.pets-table td{padding:9px 12px;border-bottom:1px solid var(--border);vertical-align:middle}
.pets-table tr:last-child td{border:none}
.action-btns{display:flex;gap:6px}
.btn-sm{padding:5px 11px;font-size:.75rem;border-radius:6px}

/* ── EDIT MODAL ── */
#edit-modal .modal{width:540px}

/* ── DASHBOARD ── */
.stats-row{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-bottom:22px}
.stat-card{background:var(--card);border-radius:var(--radius);padding:20px;
  box-shadow:0 2px 8px rgba(0,0,0,.06);text-align:center}
.stat-card .val{font-size:2rem;font-weight:700;color:var(--primary)}
.stat-card .lbl{font-size:.78rem;color:var(--muted);margin-top:4px}
.log-table{width:100%;border-collapse:collapse;font-size:.82rem}
.log-table th{background:var(--primary);color:#fff;padding:9px 12px;text-align:left}
.log-table tr:nth-child(even){background:#f7f9fc}
.log-table td{padding:8px 12px;border-bottom:1px solid var(--border)}
.status-ok{color:#27ae60;font-weight:700}
.status-fail{color:var(--danger);font-weight:700}

/* ── CHART ── */
.chart-wrap{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-bottom:22px}
.chart-card{background:var(--card);border-radius:var(--radius);padding:20px;
  box-shadow:0 2px 8px rgba(0,0,0,.06)}
.chart-card h4{font-size:.88rem;font-weight:700;margin-bottom:14px;color:var(--muted)}
canvas{max-width:100%}

.spinner{display:none;width:18px;height:18px;border:3px solid #fff3;
  border-top-color:#fff;border-radius:50%;animation:spin .7s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
</style>
</head>
<body>

<header>
  <div>
    <div class="logo">🐾 PetCheck</div>
    <div style="font-size:.7rem;opacity:.6;margin-top:1px">Clyvo VET · FIAP 2026</div>
  </div>
  <span class="tag">Visão Computacional</span>
  <nav>
    <button class="nav-btn active" onclick="goPage('cadastro')">📋 Cadastro</button>
    <button class="nav-btn" onclick="goPage('checkin')">🔍 Check-in</button>
    <button class="nav-btn" onclick="goPage('pets')">🐶 Pets</button>
    <button class="nav-btn" onclick="goPage('dashboard')">📊 Dashboard</button>
  </nav>
</header>

<!-- ════════════════ CADASTRO ════════════════ -->
<div id="page-cadastro" class="page active">
<div class="container">
<div class="grid2">
  <div class="card full">
    <h2>📋 Cadastrar Novo Pet</h2>
    <div class="grid2">
      <div>
        <label>Nome do Pet *</label>
        <input type="text" id="r-nome" placeholder="Ex: Thor">
        <label>Raça</label>
        <input type="text" id="r-raca" placeholder="Ex: Golden Retriever">
        <label>Espécie</label>
        <input type="text" id="r-especie" placeholder="Ex: Cachorro">
      </div>
      <div>
        <label>Tutor *</label>
        <input type="text" id="r-tutor" placeholder="Ex: João Silva">
        <label>Telefone</label>
        <input type="text" id="r-tel" placeholder="(11) 99999-9999">
        <label>Observações clínicas</label>
        <textarea id="r-obs" placeholder="Alergias, condições crônicas..."></textarea>
      </div>
    </div>

    <label>Fotos do Pet <span style="color:var(--muted);font-weight:400">(adicione quantas quiser — mais fotos = maior precisão)</span></label>
    <div class="media-actions">
      <button class="btn-outline" onclick="document.getElementById('r-file').click()">📁 Selecionar arquivos</button>
      <button class="btn-outline" onclick="openCamera('register')">📷 Tirar foto agora</button>
    </div>
    <input type="file" id="r-file" accept="image/*" multiple onchange="addFiles(this.files,'register')">
    <div class="photo-grid" id="reg-photos"></div>
    <div class="photo-hint" id="reg-hint">Nenhuma foto adicionada ainda.</div>

    <button class="btn btn-primary btn-full" onclick="registerPet()">
      <span>Cadastrar Pet</span>
      <div class="spinner" id="reg-spin"></div>
    </button>
    <div class="result-box" id="reg-result"></div>
  </div>
</div>
</div>
</div>

<!-- ════════════════ CHECK-IN ════════════════ -->
<div id="page-checkin" class="page">
<div class="container">
<div class="grid2">
  <div class="card full">
    <h2>🔍 Check-in por Reconhecimento Visual</h2>
    <p style="font-size:.85rem;color:var(--muted);margin-bottom:12px">
      Envie ou tire uma foto do pet que chegou à clínica. O sistema identifica automaticamente.
    </p>
    <div class="media-actions">
      <button class="btn-outline" onclick="document.getElementById('ci-file').click()">📁 Selecionar foto</button>
      <button class="btn-outline" onclick="openCamera('checkin')">📷 Tirar foto agora</button>
    </div>
    <input type="file" id="ci-file" accept="image/*" onchange="previewCheckin(this)">
    <div id="ci-preview" style="margin-top:14px;text-align:center"></div>
    <button class="btn btn-green btn-full" onclick="doCheckin()">
      <span>Identificar Pet</span>
      <div class="spinner" id="ci-spin"></div>
    </button>
    <div class="result-box" id="ci-result"></div>
  </div>
</div>
</div>
</div>

<!-- ════════════════ PETS ════════════════ -->
<div id="page-pets" class="page">
<div class="container">
  <div class="card">
    <h2>🐶 Pets Cadastrados
      <button class="btn btn-primary btn-sm" style="margin-left:auto" onclick="loadPets()">↻ Atualizar</button>
    </h2>
    <div id="pets-list"><p style="color:var(--muted);font-size:.88rem">Clique em "Atualizar" para carregar.</p></div>
  </div>
</div>
</div>

<!-- ════════════════ DASHBOARD ════════════════ -->
<div id="page-dashboard" class="page">
<div class="container">
  <div class="stats-row" id="dash-stats"></div>
  <div class="chart-wrap">
    <div class="chart-card">
      <h4>Taxa de identificação ao longo do tempo</h4>
      <canvas id="chart-timeline" height="180"></canvas>
    </div>
    <div class="chart-card">
      <h4>Distribuição de similaridade</h4>
      <canvas id="chart-similarity" height="180"></canvas>
    </div>
  </div>
  <div class="card">
    <h2>📋 Histórico de Check-ins
      <button class="btn btn-primary btn-sm" style="margin-left:auto" onclick="loadDashboard()">↻ Atualizar</button>
    </h2>
    <div id="dash-log"></div>
  </div>
</div>
</div>

<!-- ════════════════ CAMERA MODAL ════════════════ -->
<div class="modal-overlay" id="camera-modal">
  <div class="modal">
    <h3>📷 Câmera ao Vivo</h3>
    <video id="camera-feed" autoplay playsinline></video>
    <canvas id="camera-canvas" style="display:none"></canvas>
    <div class="modal-actions">
      <button class="btn btn-warn" onclick="closeCamera()">Cancelar</button>
      <button class="btn btn-green" onclick="capturePhoto()">📸 Capturar</button>
    </div>
  </div>
</div>

<!-- ════════════════ EDIT MODAL ════════════════ -->
<div class="modal-overlay" id="edit-modal">
  <div class="modal" style="width:540px">
    <h3>✏️ Editar Pet</h3>
    <input type="hidden" id="edit-id">
    <label>Nome</label><input type="text" id="edit-nome">
    <label>Raça</label><input type="text" id="edit-raca">
    <label>Espécie</label><input type="text" id="edit-especie">
    <label>Tutor</label><input type="text" id="edit-tutor">
    <label>Telefone</label><input type="text" id="edit-tel">
    <label>Observações</label><textarea id="edit-obs"></textarea>
    <div class="modal-actions" style="margin-top:16px">
      <button class="btn btn-warn" onclick="closeEdit()">Cancelar</button>
      <button class="btn btn-primary" onclick="savePet()">Salvar</button>
    </div>
  </div>
</div>

<script>
// ══════════════════════════════════════════════════════
//  NAV
// ══════════════════════════════════════════════════════
function goPage(name){
  document.querySelectorAll('.page').forEach(p=>p.classList.remove('active'));
  document.querySelectorAll('.nav-btn').forEach(b=>b.classList.remove('active'));
  document.getElementById('page-'+name).classList.add('active');
  event.currentTarget.classList.add('active');
  if(name==='pets')loadPets();
  if(name==='dashboard')loadDashboard();
}

// ══════════════════════════════════════════════════════
//  FOTO MANAGEMENT (cadastro)
// ══════════════════════════════════════════════════════
const regFiles = [];   // {file, url}

function addFiles(fileList, ctx){
  Array.from(fileList).forEach(f=>{
    regFiles.push({file:f, url:URL.createObjectURL(f)});
  });
  renderPhotoGrid();
}

function renderPhotoGrid(){
  const grid = document.getElementById('reg-photos');
  const hint = document.getElementById('reg-hint');
  grid.innerHTML = '';
  regFiles.forEach((item,i)=>{
    const div = document.createElement('div');
    div.className='photo-item';
    div.innerHTML=`<img src="${item.url}"><button class="remove-btn" onclick="removePhoto(${i})">✕</button>`;
    grid.appendChild(div);
  });
  hint.textContent = regFiles.length===0
    ? 'Nenhuma foto adicionada ainda.'
    : `${regFiles.length} foto(s) — ${regFiles.length>=3?'✅ Ótimo!':'💡 Recomendamos ao menos 3 fotos para melhor precisão.'}`;
}

function removePhoto(i){
  regFiles.splice(i,1);
  renderPhotoGrid();
}

// ══════════════════════════════════════════════════════
//  CÂMERA
// ══════════════════════════════════════════════════════
let cameraCtx = null;
let stream    = null;

async function openCamera(ctx){
  cameraCtx = ctx;
  document.getElementById('camera-modal').classList.add('open');
  try{
    stream = await navigator.mediaDevices.getUserMedia({video:{facingMode:'environment'}});
    document.getElementById('camera-feed').srcObject = stream;
  }catch(e){
    alert('Câmera não disponível: '+e.message);
    closeCamera();
  }
}

function closeCamera(){
  if(stream) stream.getTracks().forEach(t=>t.stop());
  stream=null;
  document.getElementById('camera-modal').classList.remove('open');
}

function capturePhoto(){
  const video  = document.getElementById('camera-feed');
  const canvas = document.getElementById('camera-canvas');
  canvas.width  = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext('2d').drawImage(video,0,0);
  canvas.toBlob(blob=>{
    const file = new File([blob],`camera_${Date.now()}.jpg`,{type:'image/jpeg'});
    if(cameraCtx==='register'){
      regFiles.push({file, url:URL.createObjectURL(blob)});
      renderPhotoGrid();
    } else {
      // checkin
      ciFile = file;
      const url = URL.createObjectURL(blob);
      document.getElementById('ci-preview').innerHTML=
        `<img src="${url}" style="max-width:100%;max-height:240px;border-radius:8px;border:1.5px solid var(--border)">`;
    }
    closeCamera();
  },'image/jpeg',0.92);
}

// ══════════════════════════════════════════════════════
//  CADASTRO
// ══════════════════════════════════════════════════════
async function registerPet(){
  const nome = document.getElementById('r-nome').value.trim();
  if(!nome) return alert('Informe o nome do pet.');
  if(regFiles.length===0) return alert('Adicione ao menos uma foto.');

  const spin = document.getElementById('reg-spin');
  spin.style.display='block';

  const fd = new FormData();
  regFiles.forEach(item=>fd.append('files',item.file));
  fd.append('nome',     nome);
  fd.append('raca',     document.getElementById('r-raca').value);
  fd.append('especie',  document.getElementById('r-especie').value);
  fd.append('tutor',    document.getElementById('r-tutor').value);
  fd.append('telefone', document.getElementById('r-tel').value);
  fd.append('obs',      document.getElementById('r-obs').value);

  try{
    const r = await fetch('/register',{method:'POST',body:fd});
    const d = await r.json();
    const box = document.getElementById('reg-result');
    if(d.status==='ok'){
      box.className='result-box result-ok';
      box.innerHTML=`<span class="badge badge-ok">✓ PET CADASTRADO</span>
        <div class="kv-grid">
          <div class="kv"><span class="k">Nome:</span> ${d.info.nome}</div>
          <div class="kv"><span class="k">Raça:</span> ${d.info.raca}</div>
          <div class="kv"><span class="k">Tutor:</span> ${d.info.tutor}</div>
          <div class="kv"><span class="k">Fotos usadas:</span> ${d.info.n_fotos}</div>
          <div class="kv"><span class="k">Embeddings:</span> ${d.info.n_embeddings}</div>
          <div class="kv"><span class="k">ID:</span> ${d.info.pet_id}</div>
        </div>`;
      // Limpa formulário
      regFiles.length=0; renderPhotoGrid();
      ['r-nome','r-raca','r-especie','r-tutor','r-tel'].forEach(id=>document.getElementById(id).value='');
      document.getElementById('r-obs').value='';
    } else {
      box.className='result-box result-fail';
      box.innerHTML=`<span class="badge badge-fail">✗ Erro</span><p>${d.message||'Erro desconhecido'}</p>`;
    }
    box.style.display='block';
  }catch(e){ alert('Erro: '+e); }
  finally{ spin.style.display='none'; }
}

// ══════════════════════════════════════════════════════
//  CHECK-IN
// ══════════════════════════════════════════════════════
let ciFile = null;

function previewCheckin(input){
  ciFile = input.files[0];
  if(!ciFile) return;
  const url = URL.createObjectURL(ciFile);
  document.getElementById('ci-preview').innerHTML=
    `<img src="${url}" style="max-width:100%;max-height:240px;border-radius:8px;border:1.5px solid var(--border)">`;
}

async function doCheckin(){
  if(!ciFile) return alert('Selecione ou tire uma foto.');
  const spin=document.getElementById('ci-spin');
  spin.style.display='block';
  const fd=new FormData();
  fd.append('file',ciFile);
  try{
    const r = await fetch('/checkin',{method:'POST',body:fd});
    const d = await r.json();
    const box=document.getElementById('ci-result');
    const sim=(d.similaridade*100).toFixed(1);
    const barColor=d.status==='identificado'?'#2ecc71':'#e74c3c';
    if(d.status==='identificado'){
      box.className='result-box result-ok';
      box.innerHTML=`<span class="badge badge-ok">✓ PET IDENTIFICADO</span>
        <div class="kv-grid">
          <div class="kv"><span class="k">Nome:</span> ${d.nome}</div>
          <div class="kv"><span class="k">Raça:</span> ${d.raca}</div>
          <div class="kv"><span class="k">Tutor:</span> ${d.tutor}</div>
          <div class="kv"><span class="k">Telefone:</span> ${d.telefone||'—'}</div>
          <div class="kv"><span class="k">Espécie:</span> ${d.especie||'—'}</div>
          <div class="kv"><span class="k">Observações:</span> ${d.observacoes||'—'}</div>
        </div>
        <div class="sim-wrap">
          <div class="sim-label">Similaridade: ${sim}%  |  Margem: ${((d.margem||0)*100).toFixed(1)}%</div>
          <div class="sim-track"><div class="sim-bar" style="width:${sim}%;background:${barColor}"></div></div>
        </div>
        ${d.annotated_b64?`<img src="data:image/jpeg;base64,${d.annotated_b64}"
          style="margin-top:12px;max-width:100%;border-radius:8px">`:''}`; 
    } else {
      box.className='result-box result-fail';
      box.innerHTML=`<span class="badge badge-fail">✗ NÃO IDENTIFICADO</span>
        <p>${d.mensagem||'Pet não encontrado no cadastro.'}</p>
        ${d.melhor_candidato?`<p style="margin-top:6px;font-size:.82rem;color:var(--muted)">
          Candidato mais próximo: <strong>${d.melhor_candidato}</strong></p>`:''}
        <div class="sim-wrap">
          <div class="sim-label">Similaridade máxima: ${sim}%</div>
          <div class="sim-track"><div class="sim-bar" style="width:${sim}%;background:${barColor}"></div></div>
        </div>`;
    }
    box.style.display='block';
  }catch(e){ alert('Erro: '+e); }
  finally{ spin.style.display='none'; }
}

// ══════════════════════════════════════════════════════
//  LISTA DE PETS
// ══════════════════════════════════════════════════════
async function loadPets(){
  const r=await fetch('/pets');
  const d=await r.json();
  const el=document.getElementById('pets-list');
  if(!d.pets||d.pets.length===0){
    el.innerHTML='<p style="color:var(--muted);font-size:.88rem">Nenhum pet cadastrado ainda.</p>';
    return;
  }
  el.innerHTML=`<table class="pets-table">
    <thead><tr>
      <th>Nome</th><th>Raça</th><th>Espécie</th><th>Tutor</th><th>Telefone</th><th>Fotos</th><th>Cadastrado</th><th>Ações</th>
    </tr></thead>
    <tbody>${d.pets.map(p=>`<tr>
      <td><strong>${p.nome}</strong></td>
      <td>${p.raca||'—'}</td><td>${p.especie||'—'}</td>
      <td>${p.tutor||'—'}</td><td>${p.telefone||'—'}</td>
      <td>${p.n_fotos||1}</td>
      <td>${new Date(p.data_cadastro).toLocaleDateString('pt-BR')}</td>
      <td><div class="action-btns">
        <button class="btn btn-warn btn-sm" onclick='openEdit(${JSON.stringify(p)})'>✏️ Editar</button>
        <button class="btn btn-danger btn-sm" onclick="deletePet('${p.pet_id}','${p.nome}')">🗑️ Remover</button>
      </div></td>
    </tr>`).join('')}</tbody>
  </table>`;
}

// ══════════════════════════════════════════════════════
//  EDITAR PET
// ══════════════════════════════════════════════════════
function openEdit(pet){
  document.getElementById('edit-id').value     = pet.pet_id;
  document.getElementById('edit-nome').value   = pet.nome;
  document.getElementById('edit-raca').value   = pet.raca||'';
  document.getElementById('edit-especie').value= pet.especie||'';
  document.getElementById('edit-tutor').value  = pet.tutor||'';
  document.getElementById('edit-tel').value    = pet.telefone||'';
  document.getElementById('edit-obs').value    = pet.observacoes||'';
  document.getElementById('edit-modal').classList.add('open');
}
function closeEdit(){ document.getElementById('edit-modal').classList.remove('open'); }

async function savePet(){
  const id = document.getElementById('edit-id').value;
  const body={
    nome:    document.getElementById('edit-nome').value,
    raca:    document.getElementById('edit-raca').value,
    especie: document.getElementById('edit-especie').value,
    tutor:   document.getElementById('edit-tutor').value,
    telefone:document.getElementById('edit-tel').value,
    observacoes:document.getElementById('edit-obs').value,
  };
  const r=await fetch(`/pets/${id}`,{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const d=await r.json();
  if(d.status==='ok'){ closeEdit(); loadPets(); }
  else alert('Erro ao salvar: '+(d.message||''));
}

async function deletePet(id, nome){
  if(!confirm(`Remover "${nome}" do sistema? Esta ação não pode ser desfeita.`)) return;
  const r=await fetch(`/pets/${id}`,{method:'DELETE'});
  const d=await r.json();
  if(d.status==='ok') loadPets();
  else alert('Erro ao remover.');
}

// ══════════════════════════════════════════════════════
//  DASHBOARD
// ══════════════════════════════════════════════════════
async function loadDashboard(){
  const r=await fetch('/dashboard');
  const d=await r.json();
  const logs=d.logs||[];

  // Stats
  const total     = logs.length;
  const ok        = logs.filter(l=>l.status==='identificado').length;
  const fail      = total-ok;
  const taxa      = total>0?((ok/total)*100).toFixed(1):0;
  const avgSim    = total>0?(logs.reduce((s,l)=>s+(l.similaridade||0),0)/total*100).toFixed(1):0;

  document.getElementById('dash-stats').innerHTML=`
    <div class="stat-card"><div class="val">${total}</div><div class="lbl">Check-ins totais</div></div>
    <div class="stat-card"><div class="val" style="color:#27ae60">${ok}</div><div class="lbl">Identificados</div></div>
    <div class="stat-card"><div class="val" style="color:var(--danger)">${fail}</div><div class="lbl">Não identificados</div></div>
    <div class="stat-card"><div class="val">${taxa}%</div><div class="lbl">Taxa de acerto</div></div>`;

  // Charts — usa Canvas API simples (sem lib externa)
  drawTimelineChart(logs);
  drawSimilarityChart(logs);

  // Log table
  if(logs.length===0){
    document.getElementById('dash-log').innerHTML='<p style="color:var(--muted);font-size:.88rem;padding:10px 0">Nenhum check-in registrado ainda.</p>';
    return;
  }
  const reversed=[...logs].reverse();
  document.getElementById('dash-log').innerHTML=`<table class="log-table">
    <thead><tr><th>Data/Hora</th><th>Status</th><th>Pet</th><th>Tutor</th><th>Similaridade</th><th>Motivo</th></tr></thead>
    <tbody>${reversed.map(l=>`<tr>
      <td>${new Date(l.timestamp).toLocaleString('pt-BR')}</td>
      <td class="${l.status==='identificado'?'status-ok':'status-fail'}">${l.status==='identificado'?'✓ OK':'✗ Falhou'}</td>
      <td>${l.nome||l.melhor_candidato||'—'}</td>
      <td>${l.tutor||'—'}</td>
      <td>${((l.similaridade||0)*100).toFixed(1)}%</td>
      <td style="font-size:.78rem;color:var(--muted)">${l.motivo||'—'}</td>
    </tr>`).join('')}</tbody>
  </table>`;
}

function drawTimelineChart(logs){
  const canvas=document.getElementById('chart-timeline');
  const ctx=canvas.getContext('2d');
  canvas.width=canvas.offsetWidth||400; canvas.height=180;
  ctx.clearRect(0,0,canvas.width,canvas.height);
  if(logs.length===0){ ctx.fillStyle='#aaa'; ctx.fillText('Sem dados',canvas.width/2-30,90); return; }

  // Agrupa por dia
  const byDay={};
  logs.forEach(l=>{
    const day=l.timestamp?l.timestamp.slice(0,10):'?';
    if(!byDay[day]) byDay[day]={ok:0,fail:0};
    l.status==='identificado'?byDay[day].ok++:byDay[day].fail++;
  });
  const days=Object.keys(byDay).sort();
  const maxVal=Math.max(...days.map(d=>byDay[d].ok+byDay[d].fail),1);
  const W=canvas.width, H=canvas.height, pad=30;
  const bw=Math.min(40,(W-pad*2)/Math.max(days.length,1)-4);

  days.forEach((day,i)=>{
    const x=pad+(i*(W-pad*2)/Math.max(days.length,1));
    const total=byDay[day].ok+byDay[day].fail;
    const hOk=((byDay[day].ok/maxVal)*(H-pad*2));
    const hFail=((byDay[day].fail/maxVal)*(H-pad*2));
    ctx.fillStyle='#2ecc71';
    ctx.fillRect(x,H-pad-hOk,bw,hOk);
    ctx.fillStyle='#e74c3c';
    ctx.fillRect(x,H-pad-hOk-hFail,bw,hFail);
    ctx.fillStyle='#999'; ctx.font='10px sans-serif';
    ctx.fillText(day.slice(5),x,H-8);
  });
  // Legenda
  ctx.fillStyle='#2ecc71'; ctx.fillRect(W-100,10,12,12);
  ctx.fillStyle='#333'; ctx.fillText('OK',W-84,20);
  ctx.fillStyle='#e74c3c'; ctx.fillRect(W-100,26,12,12);
  ctx.fillStyle='#333'; ctx.fillText('Falhou',W-84,36);
}

function drawSimilarityChart(logs){
  const canvas=document.getElementById('chart-similarity');
  const ctx=canvas.getContext('2d');
  canvas.width=canvas.offsetWidth||400; canvas.height=180;
  ctx.clearRect(0,0,canvas.width,canvas.height);
  if(logs.length===0){ ctx.fillStyle='#aaa'; ctx.fillText('Sem dados',canvas.width/2-30,90); return; }

  // Histograma de similaridade (0–1 em 10 bins)
  const bins=new Array(10).fill(0);
  logs.forEach(l=>{ const b=Math.min(9,Math.floor((l.similaridade||0)*10)); bins[b]++; });
  const maxB=Math.max(...bins,1);
  const W=canvas.width, H=canvas.height, pad=30;
  const bw=(W-pad*2)/10-2;

  bins.forEach((count,i)=>{
    const x=pad+i*((W-pad*2)/10);
    const h=(count/maxB)*(H-pad*2);
    const pct=(i*10);
    ctx.fillStyle=pct>=80?'#2ecc71':pct>=60?'#f39c12':'#e74c3c';
    ctx.fillRect(x,H-pad-h,bw,h);
    ctx.fillStyle='#999'; ctx.font='9px sans-serif';
    ctx.fillText(pct+'%',x,H-8);
    if(count>0){ ctx.fillStyle='#555'; ctx.fillText(count,x+2,H-pad-h-3); }
  });
  ctx.fillStyle='#888'; ctx.font='11px sans-serif';
  ctx.fillText('← Similaridade →',W/2-40,H-1);
}
</script>
</body>
</html>"""

# ─────────────────────────────────────────────────────────
#  ROTAS
# ─────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/register", methods=["POST"])
def route_register():
    files = request.files.getlist("files")
    if not files or files[0].filename == "":
        return jsonify({"status":"erro","message":"Nenhuma imagem enviada."}), 400

    pet_id    = str(uuid.uuid4())[:8]
    tmp_paths = []
    try:
        for i, f in enumerate(files):
            ext  = Path(f.filename).suffix or ".jpg"
            path = str(TEMP_DIR / f"{pet_id}_reg{i}{ext}")
            f.save(path)
            tmp_paths.append(path)

        metadata = {
            "nome":       request.form.get("nome",""),
            "raca":       request.form.get("raca",""),
            "especie":    request.form.get("especie",""),
            "tutor":      request.form.get("tutor",""),
            "telefone":   request.form.get("telefone",""),
            "observacoes":request.form.get("obs",""),
        }
        info = register_pet(tmp_paths, pet_id, metadata)
        return jsonify({"status":"ok","info":info})
    except Exception as e:
        return jsonify({"status":"erro","message":str(e)}), 500
    finally:
        # Remove arquivos temporários — as fotos ficam apenas em registered_pets/
        for p in tmp_paths:
            try: os.remove(p)
            except: pass


@app.route("/checkin", methods=["POST"])
def route_checkin():
    f = request.files.get("file")
    if not f:
        return jsonify({"status":"erro","message":"Sem arquivo."}), 400

    tmp_id   = str(uuid.uuid4())[:8]
    ext      = Path(f.filename).suffix or ".jpg"
    tmp_path = str(TEMP_DIR / f"{tmp_id}_ci{ext}")
    ann_path = str(TEMP_DIR / f"{tmp_id}_ann{ext}")

    try:
        f.save(tmp_path)
        result = checkin(tmp_path)

        # Gera imagem anotada → base64 → descarta arquivo
        annotate_image(tmp_path, result, ann_path)
        with open(ann_path,"rb") as fh:
            result["annotated_b64"] = base64.b64encode(fh.read()).decode()

        return jsonify(result)
    except Exception as e:
        return jsonify({"status":"erro","message":str(e)}), 500
    finally:
        # Descarta ambas as imagens temporárias
        for p in [tmp_path, ann_path]:
            try: os.remove(p)
            except: pass


@app.route("/pets")
def route_pets():
    db   = load_embeddings()
    pets = [e["info"] for e in db.values()]
    return jsonify({"pets":pets,"total":len(pets)})


@app.route("/pets/<pet_id>", methods=["PUT"])
def route_update_pet(pet_id):
    data = request.get_json(force=True)
    try:
        info = update_pet(pet_id, data)
        return jsonify({"status":"ok","info":info})
    except Exception as e:
        return jsonify({"status":"erro","message":str(e)}), 500


@app.route("/pets/<pet_id>", methods=["DELETE"])
def route_delete_pet(pet_id):
    ok = delete_pet(pet_id)
    return jsonify({"status":"ok" if ok else "erro"})


@app.route("/dashboard")
def route_dashboard():
    logs = get_checkin_logs()
    return jsonify({"logs":logs,"total":len(logs)})


if __name__ == "__main__":
    print("🌐  Servidor: http://localhost:5000")
    app.run(debug=False, host="0.0.0.0", port=5000)