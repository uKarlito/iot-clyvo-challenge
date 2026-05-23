"""
Interface Web — PetCheck · Clyvo VET · FIAP 2026 (redesign)
"""
import os, json, uuid, base64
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

LOGO_B64 = "/9j/4AAQSkZJRgABAQAAAQABAAD/4gHYSUNDX1BST0ZJTEUAAQEAAAHIAAAAAAQwAABtbnRyUkdCIFhZWiAH4AABAAEAAAAAAABhY3NwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAA9tYAAQAAAADTLQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAlkZXNjAAAA8AAAACRyWFlaAAABFAAAABRnWFlaAAABKAAAABRiWFlaAAABPAAAABR3dHB0AAABUAAAABRyVFJDAAABZAAAAChnVFJDAAABZAAAAChiVFJDAAABZAAAAChjcHJ0AAABjAAAADxtbHVjAAAAAAAAAAEAAAAMZW5VUwAAAAgAAAAcAHMAUgBHAEJYWVogAAAAAAAAb6IAADj1AAADkFhZWiAAAAAAAABimQAAt4UAABjaWFlaIAAAAAAAACSgAAAPhAAAts9YWVogAAAAAAAA9tYAAQAAAADTLXBhcmEAAAAAAAQAAAACZmYAAPKnAAANWQAAE9AAAApbAAAAAAAAAABtbHVjAAAAAAAAAAEAAAAMZW5VUwAAACAAAAAcAEcAbwBvAGcAbABlACAASQBuAGMALgAgADIAMAAxADb/2wBDAAUDBAQEAwUEBAQFBQUGBwwIBwcHBw8LCwkMEQ8SEhEPERETFhwXExQaFRERGCEYGh0dHx8fExciJCIeJBweHx7/2wBDAQUFBQcGBw4ICA4eFBEUHh4eHh4eHh4eHh4eHh4eHh4eHh4eHh4eHh4eHh4eHh4eHh4eHh4eHh4eHh4eHh4eHh7/wAARCADmAgsDASIAAhEBAxEB/8QAFQABAQAAAAAAAAAAAAAAAAAAAAj/xAAUEAEAAAAAAAAAAAAAAAAAAAAA/8QAFAEBAAAAAAAAAAAAAAAAAAAAAP/EABQRAQAAAAAAAAAAAAAAAAAAAAD/2gAMAwEAAhEDEQA/AIyAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAB//Z"

HTML = """<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PetCheck · Clyvo VET</title>
<link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=DM+Sans:ital,wght@0,300;0,400;0,500;1,400&display=swap" rel="stylesheet">
<style>
:root{
  --purple:#8B3CF7;--purple-light:#F3EEFF;--purple-dark:#6D28D9;
  --orange:#F96C2F;--orange-light:#FFF0E8;
  --pink:#F0316B;--pink-light:#FEE8EF;
  --bg-pale:#F9F5FF;--bg-white:#FFFFFF;--bg-dark:#110A24;
  --text-primary:#1A0E35;--text-secondary:#6B5B8A;--text-muted:#A393C0;
  --border:#EAE2FA;--border-strong:#D4C4F0;
  --radius-sm:8px;--radius-md:14px;--radius-lg:20px;--radius-xl:28px;
  --shadow-sm:0 1px 4px rgba(139,60,247,.06);--shadow-md:0 4px 20px rgba(139,60,247,.10);--shadow-lg:0 12px 40px rgba(139,60,247,.15)
}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'DM Sans',system-ui,sans-serif;background:var(--bg-pale);color:var(--text-primary);min-height:100vh;line-height:1.6}
.layout{display:flex;min-height:100vh}
.sidebar{width:240px;background:var(--bg-dark);display:flex;flex-direction:column;position:fixed;top:0;left:0;height:100vh;z-index:100;padding:0 0 24px}
.main-content{margin-left:240px;flex:1;min-height:100vh}
.sidebar-brand{padding:28px 24px 20px;border-bottom:1px solid rgba(255,255,255,.07)}
.brand-logo{width:120px;filter:brightness(0) invert(1);margin-bottom:8px;display:block}
.brand-tag{display:inline-flex;align-items:center;gap:5px;background:rgba(139,60,247,.3);color:#c4a3f7;font-size:10px;font-weight:600;letter-spacing:.5px;text-transform:uppercase;padding:3px 8px;border-radius:20px;font-family:'Outfit',sans-serif}
.brand-dot{width:6px;height:6px;background:#8B3CF7;border-radius:50%;display:inline-block}
.sidebar-nav{padding:20px 12px;flex:1;display:flex;flex-direction:column;gap:4px}
.nav-item{display:flex;align-items:center;gap:12px;padding:11px 14px;border-radius:var(--radius-sm);color:rgba(255,255,255,.5);font-size:.875rem;font-weight:500;cursor:pointer;transition:.2s;border:none;background:none;width:100%;text-align:left;font-family:'DM Sans',sans-serif}
.nav-item:hover{color:rgba(255,255,255,.85);background:rgba(255,255,255,.06)}
.nav-item.active{color:#fff;background:linear-gradient(135deg,rgba(139,60,247,.4),rgba(249,108,47,.2));border:1px solid rgba(139,60,247,.3)}
.nav-icon{width:20px;text-align:center;font-size:15px;flex-shrink:0}
.sidebar-footer{padding:16px 20px;border-top:1px solid rgba(255,255,255,.07)}
.sidebar-footer p{font-size:11px;color:rgba(255,255,255,.3);line-height:1.6}
.sidebar-footer strong{color:rgba(255,255,255,.5)}
.topbar{background:var(--bg-white);border-bottom:1px solid var(--border);padding:0 32px;height:64px;display:flex;align-items:center;gap:16px;position:sticky;top:0;z-index:50}
.topbar-title{font-family:'Outfit',sans-serif;font-size:1.1rem;font-weight:600}
.topbar-sub{font-size:.78rem;color:var(--text-muted);margin-top:1px}
.topbar-actions{margin-left:auto;display:flex;align-items:center;gap:10px}
.topbar-chip{display:flex;align-items:center;gap:6px;background:var(--purple-light);color:var(--purple);font-size:.72rem;font-weight:600;padding:5px 12px;border-radius:20px;font-family:'Outfit',sans-serif}
.status-dot{width:7px;height:7px;background:#22c55e;border-radius:50%;animation:pulse 2s infinite}
@keyframes pulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.6;transform:scale(.85)}}
.page{display:none}.page.active{display:block}
.page-body{padding:28px 32px;max-width:1100px}
.card{background:var(--bg-white);border-radius:var(--radius-lg);border:1px solid var(--border);padding:26px;box-shadow:var(--shadow-sm)}
.card-title{font-family:'Outfit',sans-serif;font-size:.95rem;font-weight:600;color:var(--text-primary);margin-bottom:18px;display:flex;align-items:center;gap:8px}
.cticon{width:28px;height:28px;border-radius:7px;display:flex;align-items:center;justify-content:center;font-size:14px;flex-shrink:0}
.ci-purple{background:var(--purple-light)}.ci-orange{background:var(--orange-light)}.ci-pink{background:var(--pink-light)}
.g2{display:grid;grid-template-columns:1fr 1fr;gap:20px}
.g3{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}
.g4{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}
.gfull{grid-column:1/-1}
.stat-card{background:var(--bg-white);border-radius:var(--radius-md);border:1px solid var(--border);padding:20px 22px}
.stat-icon{width:40px;height:40px;border-radius:10px;display:flex;align-items:center;justify-content:center;font-size:18px;margin-bottom:10px}
.stat-value{font-family:'Outfit',sans-serif;font-size:2rem;font-weight:700;line-height:1}
.stat-label{font-size:.72rem;color:var(--text-muted);font-weight:500;text-transform:uppercase;letter-spacing:.5px;margin-top:4px}
.form-group{margin-bottom:16px}
.form-label{display:block;font-size:.72rem;font-weight:600;color:var(--text-secondary);margin-bottom:6px;text-transform:uppercase;letter-spacing:.5px}
.form-input{width:100%;padding:10px 14px;border:1.5px solid var(--border);border-radius:var(--radius-sm);font-size:.9rem;font-family:'DM Sans',sans-serif;color:var(--text-primary);background:#fff;transition:.2s;outline:none}
.form-input:focus{border-color:var(--purple);box-shadow:0 0 0 3px rgba(139,60,247,.1)}
.form-input::placeholder{color:var(--text-muted)}
textarea.form-input{resize:vertical;min-height:70px}
.upload-zone{border:2px dashed var(--border-strong);border-radius:var(--radius-md);padding:28px 20px;text-align:center;cursor:pointer;transition:.2s;background:var(--bg-pale);margin-bottom:10px}
.upload-zone:hover{border-color:var(--purple);background:var(--purple-light)}
.upload-icon{font-size:1.8rem;margin-bottom:6px;display:block}
.upload-zone p{font-size:.85rem;color:var(--text-secondary)}
.upload-zone strong{color:var(--purple)}
.photo-grid{display:flex;flex-wrap:wrap;gap:10px;margin-bottom:8px}
.photo-item{position:relative;width:84px;height:84px;border-radius:var(--radius-sm);overflow:hidden;border:2px solid var(--border)}
.photo-item img{width:100%;height:100%;object-fit:cover}
.rm-btn{position:absolute;top:3px;right:3px;background:rgba(0,0,0,.65);color:#fff;border:none;border-radius:50%;width:20px;height:20px;font-size:10px;cursor:pointer;display:flex;align-items:center;justify-content:center;font-weight:700}
.rm-btn:hover{background:#ef4444}
.photo-hint{font-size:.78rem;color:var(--text-muted)}
.photo-hint .good{color:#16a34a}
.media-btns{display:flex;gap:10px;margin-bottom:12px}
.btn{display:inline-flex;align-items:center;gap:8px;padding:10px 20px;border-radius:var(--radius-sm);border:none;font-size:.875rem;font-weight:600;cursor:pointer;font-family:'DM Sans',sans-serif;transition:.18s}
.btn:active{transform:scale(.97)}
.btn-primary{background:var(--purple);color:#fff;box-shadow:0 2px 12px rgba(139,60,247,.3)}
.btn-primary:hover{background:var(--purple-dark)}
.btn-success{background:#16a34a;color:#fff}
.btn-success:hover{background:#15803d}
.btn-danger{background:#ef4444;color:#fff}
.btn-outline{background:transparent;border:1.5px solid var(--border-strong);color:var(--text-secondary)}
.btn-outline:hover{border-color:var(--purple);color:var(--purple);background:var(--purple-light)}
.btn-sm{padding:6px 12px;font-size:.78rem}
.btn-full{width:100%;justify-content:center;padding:12px 20px;font-size:.95rem}
.modal-overlay{display:none;position:fixed;inset:0;background:rgba(17,10,36,.7);backdrop-filter:blur(4px);z-index:1000;align-items:center;justify-content:center}
.modal-overlay.open{display:flex}
.modal{background:#fff;border-radius:var(--radius-xl);padding:28px;width:500px;max-width:95vw;box-shadow:var(--shadow-lg)}
.modal-hdr{display:flex;align-items:center;justify-content:space-between;margin-bottom:18px}
.modal-title{font-family:'Outfit',sans-serif;font-size:1rem;font-weight:600}
.modal-close{background:none;border:none;cursor:pointer;color:var(--text-muted);font-size:1.2rem;padding:4px;border-radius:6px}
.modal-footer{display:flex;gap:10px;margin-top:16px;justify-content:flex-end}
.result-box{margin-top:16px;padding:20px;border-radius:var(--radius-md);display:none;animation:slideUp .3s ease}
@keyframes slideUp{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:translateY(0)}}
.result-ok{background:#f0fdf4;border:1.5px solid #bbf7d0}
.result-fail{background:#fef2f2;border:1.5px solid #fecaca}
.rbadge{display:inline-flex;align-items:center;gap:6px;padding:4px 12px;border-radius:20px;font-size:.75rem;font-weight:700;margin-bottom:12px;font-family:'Outfit',sans-serif}
.badge-ok{background:#16a34a;color:#fff}.badge-fail{background:#ef4444;color:#fff}
.rgrid{display:grid;grid-template-columns:1fr 1fr;gap:8px 20px}
.rkv{font-size:.85rem}.rkv .k{font-weight:600}.rkv .v{color:var(--text-secondary)}
.sim-section{margin-top:14px}
.sim-lbl{font-size:.72rem;font-weight:600;color:var(--text-muted);margin-bottom:5px;text-transform:uppercase;letter-spacing:.4px}
.sim-track{background:#e5e7eb;border-radius:20px;height:8px;overflow:hidden}
.sim-fill{height:8px;border-radius:20px;transition:width .6s}
.pets-table{width:100%;border-collapse:collapse;font-size:.85rem}
.pets-table th{background:var(--bg-pale);color:var(--text-muted);padding:10px 14px;text-align:left;font-size:.72rem;font-weight:700;text-transform:uppercase;letter-spacing:.5px;border-bottom:2px solid var(--border)}
.pets-table tr:hover td{background:var(--bg-pale)}
.pets-table td{padding:12px 14px;border-bottom:1px solid var(--border);vertical-align:middle}
.pet-avatar{width:34px;height:34px;border-radius:8px;background:var(--purple-light);color:var(--purple);font-weight:700;font-size:.9rem;display:flex;align-items:center;justify-content:center;font-family:'Outfit',sans-serif;flex-shrink:0}
.pet-cell{display:flex;align-items:center;gap:10px}
.chip{display:inline-block;padding:2px 9px;border-radius:20px;font-size:.72rem;font-weight:600}
.chip-p{background:var(--purple-light);color:var(--purple)}.chip-o{background:var(--orange-light);color:#c05207}.chip-k{background:var(--pink-light);color:#be185d}
.action-grp{display:flex;gap:6px}
.log-table{width:100%;border-collapse:collapse;font-size:.82rem}
.log-table th{background:var(--bg-pale);color:var(--text-muted);padding:9px 14px;text-align:left;font-size:.72rem;font-weight:700;text-transform:uppercase;letter-spacing:.4px;border-bottom:1px solid var(--border)}
.log-table td{padding:10px 14px;border-bottom:1px solid var(--border)}
.log-ok{color:#16a34a;font-weight:600}.log-fail{color:#ef4444;font-weight:600}
.ci-preview{border-radius:var(--radius-md);overflow:hidden;border:2px dashed var(--border);background:var(--bg-pale);min-height:200px;display:flex;align-items:center;justify-content:center;margin-bottom:14px}
.ci-preview img{max-height:280px;width:100%;object-fit:contain;display:block}
.empty-state{text-align:center;padding:48px 24px;color:var(--text-muted)}
.empty-icon{font-size:2.5rem;margin-bottom:10px;display:block;opacity:.4}
.empty-title{font-family:'Outfit',sans-serif;font-size:.95rem;font-weight:600;color:var(--text-secondary);margin-bottom:4px}
.step-num{width:32px;height:32px;border-radius:8px;font-weight:700;font-size:.85rem;display:flex;align-items:center;justify-content:center;flex-shrink:0;font-family:'Outfit',sans-serif}
.spinner{display:none;width:15px;height:15px;border:2.5px solid rgba(255,255,255,.4);border-top-color:#fff;border-radius:50%;animation:spin .7s linear infinite;flex-shrink:0}
@keyframes spin{to{transform:rotate(360deg)}}
</style>
</head>
<body>
<div class="layout">

<aside class="sidebar">
  <div class="sidebar-brand">
    <img src="data:image/jpeg;base64,LOGO_PLACEHOLDER" class="brand-logo" alt="Clyvo VET">
    <div class="brand-tag"><span class="brand-dot"></span>Visão Computacional</div>
  </div>
  <nav class="sidebar-nav">
    <button class="nav-item active" onclick="goPage('cadastro',this)"><span class="nav-icon">📋</span><span>Cadastrar Pet</span></button>
    <button class="nav-item" onclick="goPage('checkin',this)"><span class="nav-icon">🔍</span><span>Check-in</span></button>
    <button class="nav-item" onclick="goPage('pets',this)"><span class="nav-icon">🐾</span><span>Pets Cadastrados</span></button>
    <button class="nav-item" onclick="goPage('dashboard',this)"><span class="nav-icon">📊</span><span>Dashboard</span></button>
  </nav>
  <div class="sidebar-footer">
    <p><strong>FIAP 2026</strong><br>Disruptive Architectures<br>IoT, IoB &amp; Generative AI</p>
  </div>
</aside>

<div class="main-content">

<!-- CADASTRO -->
<div id="page-cadastro" class="page active">
  <div class="topbar">
    <div><div class="topbar-title">Cadastrar Pet</div><div class="topbar-sub">Registre um novo paciente no sistema de reconhecimento visual</div></div>
    <div class="topbar-actions"><div class="topbar-chip"><span class="status-dot"></span>Sistema ativo</div></div>
  </div>
  <div class="page-body">
    <div class="g2">
      <div class="card">
        <div class="card-title"><span class="cticon ci-purple">🐶</span>Informações do Animal</div>
        <div class="form-group"><label class="form-label">Nome do Pet *</label><input type="text" id="r-nome" class="form-input" placeholder="Ex: Thor"></div>
        <div class="form-group"><label class="form-label">Raça</label><input type="text" id="r-raca" class="form-input" placeholder="Ex: Golden Retriever"></div>
        <div class="form-group"><label class="form-label">Espécie</label><input type="text" id="r-especie" class="form-input" placeholder="Ex: Cachorro"></div>
        <div class="form-group"><label class="form-label">Observações Clínicas</label><textarea id="r-obs" class="form-input" placeholder="Alergias, condições crônicas, medicamentos..."></textarea></div>
      </div>
      <div class="card">
        <div class="card-title"><span class="cticon ci-orange">👤</span>Dados do Tutor</div>
        <div class="form-group"><label class="form-label">Nome do Tutor *</label><input type="text" id="r-tutor" class="form-input" placeholder="Ex: João Silva"></div>
        <div class="form-group"><label class="form-label">Telefone / WhatsApp</label><input type="text" id="r-tel" class="form-input" placeholder="(11) 99999-9999"></div>
        <div style="margin-top:20px">
          <label class="form-label">Fotos do Pet</label>
          <div class="media-btns">
            <button class="btn btn-outline btn-sm" onclick="document.getElementById('r-file').click()">📁 Selecionar</button>
            <button class="btn btn-outline btn-sm" onclick="openCamera('register')">📷 Câmera</button>
          </div>
          <input type="file" id="r-file" accept="image/*" multiple style="display:none" onchange="addFiles(this.files)">
          <div class="upload-zone" onclick="document.getElementById('r-file').click()" id="upload-zone">
            <span class="upload-icon">🐾</span>
            <p>Clique ou arraste fotos aqui<br><strong>Mais fotos = maior precisão</strong></p>
          </div>
          <div class="photo-grid" id="reg-photos"></div>
          <div class="photo-hint" id="reg-hint">Nenhuma foto adicionada.</div>
        </div>
      </div>
    </div>
    <div style="margin-top:16px">
      <button class="btn btn-primary btn-full" onclick="registerPet()" style="max-width:340px">
        <span>✓ Cadastrar Pet</span><div class="spinner" id="reg-spin"></div>
      </button>
    </div>
    <div class="result-box" id="reg-result"></div>
  </div>
</div>

<!-- CHECK-IN -->
<div id="page-checkin" class="page">
  <div class="topbar">
    <div><div class="topbar-title">Check-in por Reconhecimento Visual</div><div class="topbar-sub">Identifique automaticamente o paciente ao chegar na clínica</div></div>
    <div class="topbar-actions"><div class="topbar-chip"><span class="status-dot"></span>YOLOv8 ativo</div></div>
  </div>
  <div class="page-body">
    <div class="g2">
      <div class="card">
        <div class="card-title"><span class="cticon ci-purple">📷</span>Foto do Pet para Identificação</div>
        <p style="font-size:.85rem;color:var(--text-secondary);margin-bottom:16px">Envie ou capture uma foto do pet chegando à clínica. O sistema identifica automaticamente via IA.</p>
        <div class="media-btns">
          <button class="btn btn-outline btn-sm" onclick="document.getElementById('ci-file').click()">📁 Selecionar arquivo</button>
          <button class="btn btn-outline btn-sm" onclick="openCamera('checkin')">📷 Câmera ao vivo</button>
        </div>
        <input type="file" id="ci-file" accept="image/*" style="display:none" onchange="previewCI(this)">
        <div class="ci-preview" id="ci-preview-box">
          <div style="text-align:center;color:var(--text-muted)"><div style="font-size:2rem;margin-bottom:8px">🔍</div><div style="font-size:.85rem">Nenhuma imagem selecionada</div></div>
        </div>
        <button class="btn btn-success btn-full" onclick="doCheckin()">
          <span>🎯 Identificar Pet</span><div class="spinner" id="ci-spin"></div>
        </button>
        <div class="result-box" id="ci-result"></div>
      </div>
      <div class="card">
        <div class="card-title"><span class="cticon ci-orange">⚡</span>Como funciona o reconhecimento</div>
        <div style="display:flex;flex-direction:column;gap:18px;margin-top:4px">
          <div style="display:flex;gap:14px;align-items:flex-start">
            <div class="step-num" style="background:var(--purple-light);color:var(--purple)">1</div>
            <div><div style="font-weight:600;font-size:.875rem">Detecção YOLOv8</div><div style="font-size:.8rem;color:var(--text-secondary)">Localiza o animal com bounding box de alta confiança</div></div>
          </div>
          <div style="display:flex;gap:14px;align-items:flex-start">
            <div class="step-num" style="background:var(--orange-light);color:var(--orange)">2</div>
            <div><div style="font-weight:600;font-size:.875rem">Extração de Embedding</div><div style="font-size:.8rem;color:var(--text-secondary)">Histograma HSV + gradientes Sobel + proporção geométrica (~45 dim)</div></div>
          </div>
          <div style="display:flex;gap:14px;align-items:flex-start">
            <div class="step-num" style="background:var(--pink-light);color:var(--pink)">3</div>
            <div><div style="font-weight:600;font-size:.875rem">Similaridade por Cosseno</div><div style="font-size:.8rem;color:var(--text-secondary)">Compara com banco de pets — limiar configurável ≥ 0.82</div></div>
          </div>
          <div style="display:flex;gap:14px;align-items:flex-start">
            <div class="step-num" style="background:#dcfce7;color:#16a34a">4</div>
            <div><div style="font-weight:600;font-size:.875rem">Perfil aberto automaticamente</div><div style="font-size:.8rem;color:var(--text-secondary)">Histórico clínico carregado + notificação ao tutor via WhatsApp</div></div>
          </div>
        </div>
        <div style="margin-top:22px;padding:14px;background:var(--bg-pale);border-radius:var(--radius-sm);border:1px solid var(--border)">
          <div style="font-size:.72px;font-weight:700;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:.4px;font-size:.72rem">Resultados do PoC</div>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px">
            <div style="font-size:.82rem"><span style="font-weight:700;color:var(--purple)">85%+</span> <span style="color:var(--text-secondary)">confiança YOLO</span></div>
            <div style="font-size:.82rem"><span style="font-weight:700;color:var(--purple)">~90%</span> <span style="color:var(--text-secondary)">acurácia PoC</span></div>
            <div style="font-size:.82rem"><span style="font-weight:700;color:var(--purple)">&lt;2s</span> <span style="color:var(--text-secondary)">latência em CPU</span></div>
            <div style="font-size:.82rem"><span style="font-weight:700;color:var(--purple)">0.82</span> <span style="color:var(--text-secondary)">limiar cosine</span></div>
          </div>
        </div>
      </div>
    </div>
  </div>
</div>

<!-- PETS -->
<div id="page-pets" class="page">
  <div class="topbar">
    <div><div class="topbar-title">Pets Cadastrados</div><div class="topbar-sub">Gerencie o banco de reconhecimento visual</div></div>
    <div class="topbar-actions"><button class="btn btn-outline btn-sm" onclick="loadPets()">↻ Atualizar</button></div>
  </div>
  <div class="page-body">
    <div class="card">
      <div id="pets-list"><div class="empty-state"><span class="empty-icon">🐾</span><div class="empty-title">Clique em Atualizar para carregar</div></div></div>
    </div>
  </div>
</div>

<!-- DASHBOARD -->
<div id="page-dashboard" class="page">
  <div class="topbar">
    <div><div class="topbar-title">Dashboard de Operação</div><div class="topbar-sub">Métricas e histórico de check-ins</div></div>
    <div class="topbar-actions"><button class="btn btn-outline btn-sm" onclick="loadDashboard()">↻ Atualizar</button></div>
  </div>
  <div class="page-body">
    <div class="g4" id="dash-stats" style="margin-bottom:20px"></div>
    <div class="g2" style="margin-bottom:20px">
      <div class="card"><div class="card-title"><span class="cticon ci-purple">📈</span>Identificações por dia</div><canvas id="chart-timeline" height="160"></canvas></div>
      <div class="card"><div class="card-title"><span class="cticon ci-orange">🎯</span>Distribuição de similaridade</div><canvas id="chart-similarity" height="160"></canvas></div>
    </div>
    <div class="card">
      <div class="card-title"><span class="cticon ci-pink">📋</span>Histórico de Check-ins</div>
      <div id="dash-log"><div class="empty-state"><span class="empty-icon">📊</span><div class="empty-title">Clique em Atualizar para carregar</div></div></div>
    </div>
  </div>
</div>

</div><!-- /main-content -->
</div><!-- /layout -->

<!-- CAMERA MODAL -->
<div class="modal-overlay" id="camera-modal">
  <div class="modal">
    <div class="modal-hdr"><span class="modal-title">📷 Câmera ao Vivo</span><button class="modal-close" onclick="closeCamera()">✕</button></div>
    <video id="camera-feed" autoplay playsinline style="width:100%;border-radius:var(--radius-md);background:#000"></video>
    <canvas id="camera-canvas" style="display:none"></canvas>
    <div class="modal-footer"><button class="btn btn-outline" onclick="closeCamera()">Cancelar</button><button class="btn btn-primary" onclick="capturePhoto()">📸 Capturar</button></div>
  </div>
</div>

<!-- EDIT MODAL -->
<div class="modal-overlay" id="edit-modal">
  <div class="modal" style="width:540px">
    <div class="modal-hdr"><span class="modal-title">✏️ Editar Cadastro</span><button class="modal-close" onclick="closeEdit()">✕</button></div>
    <input type="hidden" id="edit-id">
    <div class="g2" style="gap:12px">
      <div class="form-group" style="margin:0"><label class="form-label">Nome</label><input type="text" id="edit-nome" class="form-input"></div>
      <div class="form-group" style="margin:0"><label class="form-label">Raça</label><input type="text" id="edit-raca" class="form-input"></div>
      <div class="form-group" style="margin:0"><label class="form-label">Espécie</label><input type="text" id="edit-especie" class="form-input"></div>
      <div class="form-group" style="margin:0"><label class="form-label">Tutor</label><input type="text" id="edit-tutor" class="form-input"></div>
      <div class="form-group" style="margin:0"><label class="form-label">Telefone</label><input type="text" id="edit-tel" class="form-input"></div>
    </div>
    <div class="form-group" style="margin-top:12px"><label class="form-label">Observações</label><textarea id="edit-obs" class="form-input"></textarea></div>
    <div class="modal-footer"><button class="btn btn-outline" onclick="closeEdit()">Cancelar</button><button class="btn btn-primary" onclick="savePet()">Salvar alterações</button></div>
  </div>
</div>

<script>
const regFiles=[];let cameraCtx=null,stream=null,ciFile=null;
function goPage(n,btn){
  document.querySelectorAll('.page').forEach(p=>p.classList.remove('active'));
  document.querySelectorAll('.nav-item').forEach(b=>b.classList.remove('active'));
  document.getElementById('page-'+n).classList.add('active');
  if(btn)btn.classList.add('active');
  if(n==='pets')loadPets();if(n==='dashboard')loadDashboard();
}
function addFiles(files){Array.from(files).forEach(f=>{regFiles.push({file:f,url:URL.createObjectURL(f)});});renderPhotos();}
function renderPhotos(){
  const g=document.getElementById('reg-photos'),h=document.getElementById('reg-hint'),z=document.getElementById('upload-zone');
  g.innerHTML='';
  regFiles.forEach((item,i)=>{const d=document.createElement('div');d.className='photo-item';d.innerHTML=`<img src="${item.url}"><button class="rm-btn" onclick="rmPhoto(${i})">✕</button>`;g.appendChild(d);});
  z.style.display=regFiles.length>0?'none':'block';
  const n=regFiles.length;
  h.innerHTML=n===0?'Nenhuma foto adicionada.':n<3?`${n} foto(s) — 💡 Recomendamos ao menos 3`:`<span class="good">✓ ${n} fotos — Ótimo!</span>`;
}
function rmPhoto(i){regFiles.splice(i,1);renderPhotos();}
async function openCamera(ctx){
  cameraCtx=ctx;document.getElementById('camera-modal').classList.add('open');
  try{stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:'environment'}});document.getElementById('camera-feed').srcObject=stream;}
  catch(e){alert('Câmera indisponível: '+e.message);closeCamera();}
}
function closeCamera(){if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;document.getElementById('camera-modal').classList.remove('open');}
function capturePhoto(){
  const v=document.getElementById('camera-feed'),c=document.getElementById('camera-canvas');
  c.width=v.videoWidth;c.height=v.videoHeight;c.getContext('2d').drawImage(v,0,0);
  c.toBlob(blob=>{
    const file=new File([blob],`cam_${Date.now()}.jpg`,{type:'image/jpeg'});
    if(cameraCtx==='register'){regFiles.push({file,url:URL.createObjectURL(blob)});renderPhotos();}
    else{ciFile=file;setCIPreview(URL.createObjectURL(blob));}
    closeCamera();
  },'image/jpeg',0.92);
}
async function registerPet(){
  const nome=document.getElementById('r-nome').value.trim();
  if(!nome){alert('Informe o nome do pet.');return;}
  if(regFiles.length===0){alert('Adicione ao menos uma foto.');return;}
  const spin=document.getElementById('reg-spin');spin.style.display='block';
  const fd=new FormData();
  regFiles.forEach(item=>fd.append('files',item.file));
  fd.append('nome',nome);fd.append('raca',document.getElementById('r-raca').value);
  fd.append('especie',document.getElementById('r-especie').value);fd.append('tutor',document.getElementById('r-tutor').value);
  fd.append('telefone',document.getElementById('r-tel').value);fd.append('obs',document.getElementById('r-obs').value);
  try{
    const r=await fetch('/register',{method:'POST',body:fd});const d=await r.json();
    const box=document.getElementById('reg-result');
    if(d.status==='ok'){
      box.className='result-box result-ok';
      box.innerHTML=`<div class="rbadge badge-ok">✓ Pet Cadastrado com Sucesso</div>
        <div class="rgrid">
          <div class="rkv"><span class="k">Nome:</span> <span class="v">${d.info.nome}</span></div>
          <div class="rkv"><span class="k">Raça:</span> <span class="v">${d.info.raca||'—'}</span></div>
          <div class="rkv"><span class="k">Tutor:</span> <span class="v">${d.info.tutor||'—'}</span></div>
          <div class="rkv"><span class="k">Fotos:</span> <span class="v">${d.info.n_fotos}</span></div>
          <div class="rkv"><span class="k">Embeddings:</span> <span class="v">${d.info.n_embeddings}</span></div>
          <div class="rkv"><span class="k">ID:</span> <span class="v" style="font-size:.78rem">${d.info.pet_id}</span></div>
        </div>`;
      regFiles.length=0;renderPhotos();
      ['r-nome','r-raca','r-especie','r-tutor','r-tel','r-obs'].forEach(id=>{const el=document.getElementById(id);if(el)el.value='';});
    }else{box.className='result-box result-fail';box.innerHTML=`<div class="rbadge badge-fail">✗ Erro no Cadastro</div><p style="font-size:.85rem">${d.message||'Erro desconhecido'}</p>`;}
    box.style.display='block';
  }catch(e){alert('Erro: '+e);}finally{spin.style.display='none';}
}
function setCIPreview(url){document.getElementById('ci-preview-box').innerHTML=`<img src="${url}">`;}
function previewCI(input){ciFile=input.files[0];if(!ciFile)return;setCIPreview(URL.createObjectURL(ciFile));}
async function doCheckin(){
  if(!ciFile){alert('Selecione ou tire uma foto.');return;}
  const spin=document.getElementById('ci-spin');spin.style.display='block';
  const fd=new FormData();fd.append('file',ciFile);
  try{
    const r=await fetch('/checkin',{method:'POST',body:fd});const d=await r.json();
    const box=document.getElementById('ci-result');
    const sim=(d.similaridade*100).toFixed(1);
    const col=d.status==='identificado'?'#16a34a':'#ef4444';
    if(d.status==='identificado'){
      box.className='result-box result-ok';
      box.innerHTML=`<div class="rbadge badge-ok">✓ Pet Identificado</div>
        <div class="rgrid">
          <div class="rkv"><span class="k">Nome:</span> <span class="v">${d.nome}</span></div>
          <div class="rkv"><span class="k">Raça:</span> <span class="v">${d.raca||'—'}</span></div>
          <div class="rkv"><span class="k">Tutor:</span> <span class="v">${d.tutor||'—'}</span></div>
          <div class="rkv"><span class="k">Telefone:</span> <span class="v">${d.telefone||'—'}</span></div>
          <div class="rkv"><span class="k">Espécie:</span> <span class="v">${d.especie||'—'}</span></div>
          <div class="rkv"><span class="k">Obs:</span> <span class="v">${d.observacoes||'—'}</span></div>
        </div>
        <div class="sim-section"><div class="sim-lbl">Similaridade: ${sim}% | Margem: ${((d.margem||0)*100).toFixed(1)}%</div>
          <div class="sim-track"><div class="sim-fill" style="width:${sim}%;background:${col}"></div></div></div>
        ${d.annotated_b64?`<img src="data:image/jpeg;base64,${d.annotated_b64}" style="margin-top:14px;max-width:100%;border-radius:var(--radius-sm)">`:''}`
    }else{
      box.className='result-box result-fail';
      box.innerHTML=`<div class="rbadge badge-fail">✗ Não Identificado</div>
        <p style="font-size:.85rem;color:var(--text-secondary)">${d.mensagem||'Pet não encontrado no cadastro.'}</p>
        ${d.melhor_candidato?`<p style="font-size:.8rem;margin-top:6px">Candidato mais próximo: <strong>${d.melhor_candidato}</strong></p>`:''}
        <div class="sim-section"><div class="sim-lbl">Similaridade máxima: ${sim}%</div>
          <div class="sim-track"><div class="sim-fill" style="width:${sim}%;background:${col}"></div></div></div>`
    }
    box.style.display='block';
  }catch(e){alert('Erro: '+e);}finally{spin.style.display='none';}
}
async function loadPets(){
  const r=await fetch('/pets');const d=await r.json();
  const el=document.getElementById('pets-list');
  if(!d.pets||d.pets.length===0){el.innerHTML=`<div class="empty-state"><span class="empty-icon">🐾</span><div class="empty-title">Nenhum pet cadastrado ainda</div></div>`;return;}
  const chips=['chip-p','chip-o','chip-k'];
  el.innerHTML=`<div style="overflow-x:auto"><table class="pets-table">
    <thead><tr><th>Pet</th><th>Raça / Espécie</th><th>Tutor</th><th>Telefone</th><th>Fotos</th><th>Cadastro</th><th>Ações</th></tr></thead>
    <tbody>${d.pets.map((p,i)=>`<tr>
      <td><div class="pet-cell"><div class="pet-avatar">${(p.nome||'?')[0].toUpperCase()}</div><strong>${p.nome}</strong></div></td>
      <td><span class="chip ${chips[i%3]}">${p.raca||'Sem raça'}</span><div style="font-size:.72rem;color:var(--text-muted);margin-top:3px">${p.especie||'—'}</div></td>
      <td>${p.tutor||'—'}</td><td>${p.telefone||'—'}</td>
      <td><span style="font-weight:600;color:var(--purple)">${p.n_fotos||1}</span></td>
      <td style="font-size:.78rem;color:var(--text-muted)">${new Date(p.data_cadastro).toLocaleDateString('pt-BR')}</td>
      <td><div class="action-grp">
        <button class="btn btn-outline btn-sm" onclick='openEdit(${JSON.stringify(p)})'>✏️</button>
        <button class="btn btn-danger btn-sm" onclick="deletePet('${p.pet_id}','${p.nome}')">🗑️</button>
      </div></td>
    </tr>`).join('')}</tbody></table></div>`;
}
function openEdit(pet){
  document.getElementById('edit-id').value=pet.pet_id||'';
  document.getElementById('edit-nome').value=pet.nome||'';document.getElementById('edit-raca').value=pet.raca||'';
  document.getElementById('edit-especie').value=pet.especie||'';document.getElementById('edit-tutor').value=pet.tutor||'';
  document.getElementById('edit-tel').value=pet.telefone||'';document.getElementById('edit-obs').value=pet.observacoes||'';
  document.getElementById('edit-modal').classList.add('open');
}
function closeEdit(){document.getElementById('edit-modal').classList.remove('open');}
async function savePet(){
  const id=document.getElementById('edit-id').value;
  const body={nome:document.getElementById('edit-nome').value,raca:document.getElementById('edit-raca').value,especie:document.getElementById('edit-especie').value,tutor:document.getElementById('edit-tutor').value,telefone:document.getElementById('edit-tel').value,observacoes:document.getElementById('edit-obs').value};
  const r=await fetch(`/pets/${id}`,{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const d=await r.json();if(d.status==='ok'){closeEdit();loadPets();}else alert('Erro: '+(d.message||''));
}
async function deletePet(id,nome){
  if(!confirm(`Remover "${nome}"? Esta ação não pode ser desfeita.`))return;
  const r=await fetch(`/pets/${id}`,{method:'DELETE'});const d=await r.json();
  if(d.status==='ok')loadPets();else alert('Erro ao remover.');
}
async function loadDashboard(){
  const r=await fetch('/dashboard');const d=await r.json();const logs=d.logs||[];
  const total=logs.length,ok=logs.filter(l=>l.status==='identificado').length,fail=total-ok;
  const taxa=total>0?((ok/total)*100).toFixed(1):0;
  document.getElementById('dash-stats').innerHTML=`
    <div class="stat-card"><div class="stat-icon" style="background:#f3e8ff">📋</div><div class="stat-value">${total}</div><div class="stat-label">Check-ins totais</div></div>
    <div class="stat-card"><div class="stat-icon" style="background:#dcfce7">✅</div><div class="stat-value" style="color:#16a34a">${ok}</div><div class="stat-label">Identificados</div></div>
    <div class="stat-card"><div class="stat-icon" style="background:#fee2e2">❌</div><div class="stat-value" style="color:#ef4444">${fail}</div><div class="stat-label">Não identificados</div></div>
    <div class="stat-card"><div class="stat-icon" style="background:#fef0e6">🎯</div><div class="stat-value" style="color:#F96C2F">${taxa}%</div><div class="stat-label">Taxa de acerto</div></div>`;
  drawTimeline(logs);drawSimilarity(logs);
  if(logs.length===0){document.getElementById('dash-log').innerHTML=`<div class="empty-state"><span class="empty-icon">📊</span><div class="empty-title">Nenhum check-in registrado ainda</div></div>`;return;}
  const rev=[...logs].reverse();
  document.getElementById('dash-log').innerHTML=`<div style="overflow-x:auto"><table class="log-table">
    <thead><tr><th>Data/Hora</th><th>Status</th><th>Pet</th><th>Tutor</th><th>Similaridade</th><th>Motivo</th></tr></thead>
    <tbody>${rev.map(l=>`<tr>
      <td style="font-size:.78rem;color:var(--text-muted)">${new Date(l.timestamp).toLocaleString('pt-BR')}</td>
      <td>${l.status==='identificado'?'<span class="log-ok">✓ OK</span>':'<span class="log-fail">✗ Falhou</span>'}</td>
      <td><strong>${l.nome||l.melhor_candidato||'—'}</strong></td>
      <td>${l.tutor||'—'}</td>
      <td><span style="font-weight:600;color:${l.status==='identificado'?'#16a34a':'#ef4444'}">${((l.similaridade||0)*100).toFixed(1)}%</span></td>
      <td style="font-size:.75rem;color:var(--text-muted)">${l.motivo||'—'}</td>
    </tr>`).join('')}</tbody></table></div>`;
}
function drawTimeline(logs){
  const canvas=document.getElementById('chart-timeline'),ctx=canvas.getContext('2d');
  canvas.width=canvas.offsetWidth||380;canvas.height=160;ctx.clearRect(0,0,canvas.width,canvas.height);
  if(logs.length===0){ctx.fillStyle='#aaa';ctx.font='13px sans-serif';ctx.fillText('Sem dados',canvas.width/2-30,80);return;}
  const byDay={};
  logs.forEach(l=>{const d=l.timestamp?l.timestamp.slice(0,10):'?';if(!byDay[d])byDay[d]={ok:0,fail:0};l.status==='identificado'?byDay[d].ok++:byDay[d].fail++;});
  const days=Object.keys(byDay).sort(),maxV=Math.max(...days.map(d=>byDay[d].ok+byDay[d].fail),1);
  const W=canvas.width,H=canvas.height,pL=28,pB=22,bw=Math.min(34,(W-pL*2)/Math.max(days.length,1)-4);
  ctx.fillStyle='#f3e8ff';ctx.fillRect(0,0,W,H);
  days.forEach((day,i)=>{
    const x=pL+i*((W-pL*2)/Math.max(days.length,1));
    const hOk=(byDay[day].ok/maxV)*(H-pB-10),hFail=(byDay[day].fail/maxV)*(H-pB-10);
    ctx.fillStyle='#8B3CF7';ctx.beginPath();ctx.roundRect(x,H-pB-hOk,bw,hOk,[3,3,0,0]);ctx.fill();
    ctx.fillStyle='#ef4444';ctx.beginPath();ctx.roundRect(x,H-pB-hOk-hFail,bw,hFail,[3,3,0,0]);ctx.fill();
    ctx.fillStyle='#888';ctx.font='9px sans-serif';ctx.fillText(day.slice(5),x,H-6);
  });
  ctx.fillStyle='#8B3CF7';ctx.fillRect(W-88,8,10,10);ctx.fillStyle='#444';ctx.font='10px sans-serif';ctx.fillText('OK',W-74,17);
  ctx.fillStyle='#ef4444';ctx.fillRect(W-88,22,10,10);ctx.fillStyle='#444';ctx.fillText('Falhou',W-74,31);
}
function drawSimilarity(logs){
  const canvas=document.getElementById('chart-similarity'),ctx=canvas.getContext('2d');
  canvas.width=canvas.offsetWidth||380;canvas.height=160;ctx.clearRect(0,0,canvas.width,canvas.height);
  if(logs.length===0){ctx.fillStyle='#aaa';ctx.font='13px sans-serif';ctx.fillText('Sem dados',canvas.width/2-30,80);return;}
  const bins=new Array(10).fill(0);
  logs.forEach(l=>{const b=Math.min(9,Math.floor((l.similaridade||0)*10));bins[b]++;});
  const maxB=Math.max(...bins,1),W=canvas.width,H=canvas.height,pL=24,pB=22,bw=(W-pL*2)/10-3;
  ctx.fillStyle='#fff8f0';ctx.fillRect(0,0,W,H);
  bins.forEach((c,i)=>{
    const x=pL+i*((W-pL*2)/10),h=(c/maxB)*(H-pB-10),pct=i*10;
    ctx.fillStyle=pct>=80?'#8B3CF7':pct>=60?'#F96C2F':'#ef4444';
    if(h>0){ctx.beginPath();ctx.roundRect(x,H-pB-h,bw,h,[3,3,0,0]);ctx.fill();}
    ctx.fillStyle='#999';ctx.font='9px sans-serif';ctx.fillText(pct+'%',x,H-6);
    if(c>0){ctx.fillStyle='#555';ctx.fillText(c,x+2,H-pB-h-3);}
  });
}
</script>
</body>
</html>"""

@app.route("/")
def index():
    html = HTML.replace("LOGO_PLACEHOLDER", LOGO_B64)
    return render_template_string(html)

@app.route("/register", methods=["POST"])
def route_register():
    files = request.files.getlist("files")
    if not files or files[0].filename == "":
        return jsonify({"status":"erro","message":"Nenhuma imagem enviada."}), 400
    pet_id = str(uuid.uuid4())[:8]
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
        annotate_image(tmp_path, result, ann_path)
        with open(ann_path,"rb") as fh:
            result["annotated_b64"] = base64.b64encode(fh.read()).decode()
        return jsonify(result)
    except Exception as e:
        return jsonify({"status":"erro","message":str(e)}), 500
    finally:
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
