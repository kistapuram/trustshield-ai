/* TrustShield AI — hero 3D scene
   A phone being checked before a payment: its screen cycles through an SMS, a
   QR code and a UPI request, a shield shows the verdict, the three channels
   float beside the device and incoming threats bounce off a protective barrier.
   Reacts to the pointer and degrades gracefully without WebGL or motion. */
import * as THREE from 'three';

const TONE = {
  scan: { hex: '#22d3ee', label: 'Checking…' },
  low: { hex: '#34d399', label: 'Low Risk' },
  medium: { hex: '#fbbf24', label: 'Suspicious' },
  high: { hex: '#fb7185', label: 'High Risk' },
};

const SCENES = [
  { key: 'sms', title: 'SMS check', band: 'high', score: 87,
    lines: ['Your KYC has expired.', 'Account blocked today.', 'sbi-kyc-update.xyz'] },
  { key: 'qr', title: 'QR check', band: 'medium', score: 48,
    lines: ['Unknown payee', 'Amount already filled'] },
  { key: 'upi', title: 'UPI check', band: 'low', score: 12,
    lines: ['Pay ₹450', 'Saved contact'] },
];

const SCENE_SECONDS = 5;
const SCAN_SECONDS = 2;
const FONT = 'Inter, "Segoe UI", system-ui, sans-serif';

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function roundedShape(w, h, r) {
  const s = new THREE.Shape();
  const x = -w / 2, y = -h / 2;
  s.moveTo(x + r, y);
  s.lineTo(x + w - r, y);
  s.quadraticCurveTo(x + w, y, x + w, y + r);
  s.lineTo(x + w, y + h - r);
  s.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  s.lineTo(x + r, y + h);
  s.quadraticCurveTo(x, y + h, x, y + h - r);
  s.lineTo(x, y + r);
  s.quadraticCurveTo(x, y, x + r, y);
  return s;
}

function drawQr(ctx, x, y, size) {
  const n = 21, cell = size / n;
  ctx.fillStyle = '#ffffff';
  roundRect(ctx, x - 14, y - 14, size + 28, size + 28, 18);
  ctx.fill();
  ctx.fillStyle = '#0b1220';
  const finder = (cx, cy) => cx < 8 && cy < 8 || cx > 12 && cy < 8 || cx < 8 && cy > 12;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      if (!finder(i, j) && (i * 7 + j * 11 + i * j) % 5 < 2) ctx.fillRect(x + i * cell, y + j * cell, cell, cell);
    }
  }
  [[0, 0], [14, 0], [0, 14]].forEach(([cx, cy]) => {
    ctx.fillRect(x + cx * cell, y + cy * cell, 7 * cell, 7 * cell);
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(x + (cx + 1) * cell, y + (cy + 1) * cell, 5 * cell, 5 * cell);
    ctx.fillStyle = '#0b1220';
    ctx.fillRect(x + (cx + 2) * cell, y + (cy + 2) * cell, 3 * cell, 3 * cell);
  });
}

/* phone screen, redrawn as the check progresses */
function drawScreen(ctx, scene, elapsed) {
  const W = 420, H = 880;
  const done = elapsed >= SCAN_SECONDS;
  const tone = done ? TONE[scene.band] : TONE.scan;

  const bg = ctx.createLinearGradient(0, 0, 0, H);
  bg.addColorStop(0, '#0d1730');
  bg.addColorStop(1, '#070b16');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, W, H);

  ctx.textAlign = 'center';
  ctx.fillStyle = '#000000';
  roundRect(ctx, W / 2 - 62, 18, 124, 30, 15);
  ctx.fill();
  ctx.fillStyle = '#e2e8f0';
  ctx.font = `700 30px ${FONT}`;
  ctx.fillText('TrustShield', W / 2, 104);
  ctx.fillStyle = '#67e8f9';
  ctx.font = `600 22px ${FONT}`;
  ctx.fillText(scene.title.toUpperCase(), W / 2, 142);

  // the thing being checked
  ctx.fillStyle = 'rgba(255,255,255,0.05)';
  ctx.strokeStyle = 'rgba(255,255,255,0.14)';
  ctx.lineWidth = 2;
  roundRect(ctx, 32, 176, W - 64, 340, 24);
  ctx.fill();
  ctx.stroke();

  if (scene.key === 'qr') {
    drawQr(ctx, 110, 210, 200);
    ctx.fillStyle = '#cbd5e1';
    ctx.font = `500 22px ${FONT}`;
    scene.lines.forEach((line, i) => ctx.fillText(line, W / 2, 456 + i * 32));
  } else if (scene.key === 'sms') {
    ctx.fillStyle = '#1e293b';
    roundRect(ctx, 56, 224, W - 112, 218, 22);
    ctx.fill();
    ctx.textAlign = 'left';
    ctx.fillStyle = '#e2e8f0';
    ctx.font = `500 24px ${FONT}`;
    ctx.fillText(scene.lines[0], 78, 280);
    ctx.fillText(scene.lines[1], 78, 320);
    ctx.fillStyle = done ? '#fb7185' : '#60a5fa';
    ctx.fillText(scene.lines[2], 78, 392);
    ctx.fillRect(78, 401, ctx.measureText(scene.lines[2]).width, 2);
    ctx.textAlign = 'center';
  } else {
    ctx.fillStyle = '#8b5cf6';
    ctx.beginPath();
    ctx.arc(W / 2, 256, 46, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#ffffff';
    ctx.font = `700 46px ${FONT}`;
    ctx.fillText('₹', W / 2, 272);
    ctx.font = `800 46px ${FONT}`;
    ctx.fillText(scene.lines[0], W / 2, 376);
    ctx.fillStyle = '#94a3b8';
    ctx.font = `500 24px ${FONT}`;
    ctx.fillText(scene.lines[1], W / 2, 426);
  }

  if (!done) {
    const y = 190 + Math.abs(Math.sin((elapsed / SCAN_SECONDS) * Math.PI * 2)) * 306;
    const glow = ctx.createLinearGradient(0, y - 36, 0, y + 36);
    glow.addColorStop(0, 'rgba(34,211,238,0)');
    glow.addColorStop(0.5, 'rgba(34,211,238,0.55)');
    glow.addColorStop(1, 'rgba(34,211,238,0)');
    ctx.fillStyle = glow;
    ctx.fillRect(36, y - 36, W - 72, 72);
    ctx.fillStyle = '#a5f3fc';
    ctx.fillRect(36, y - 2, W - 72, 4);
  }

  // risk dial
  const progress = Math.min(elapsed / SCAN_SECONDS, 1);
  const fill = done ? scene.score / 100 : progress;
  const cy = 664;
  ctx.lineCap = 'round';
  ctx.lineWidth = 20;
  ctx.strokeStyle = 'rgba(255,255,255,0.09)';
  ctx.beginPath();
  ctx.arc(W / 2, cy, 92, Math.PI * 0.75, Math.PI * 2.25);
  ctx.stroke();
  ctx.strokeStyle = tone.hex;
  ctx.beginPath();
  ctx.arc(W / 2, cy, 92, Math.PI * 0.75, Math.PI * (0.75 + 1.5 * Math.max(fill, 0.01)));
  ctx.stroke();
  ctx.fillStyle = '#ffffff';
  ctx.font = `800 66px ${FONT}`;
  ctx.fillText(done ? String(scene.score) : '··', W / 2, cy + 22);
  ctx.fillStyle = tone.hex;
  ctx.font = `700 34px ${FONT}`;
  ctx.fillText(tone.label, W / 2, 816);
}

/* small floating card for each channel */
function channelCard(kind, accent) {
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 256;
  const ctx = c.getContext('2d');
  ctx.fillStyle = 'rgba(13,23,48,0.94)';
  roundRect(ctx, 8, 8, 240, 240, 44);
  ctx.fill();
  ctx.strokeStyle = accent;
  ctx.lineWidth = 7;
  ctx.stroke();
  ctx.textAlign = 'center';
  if (kind === 'SMS') {
    ctx.fillStyle = accent;
    roundRect(ctx, 62, 52, 132, 92, 24);
    ctx.fill();
    ctx.beginPath();
    ctx.moveTo(86, 138);
    ctx.lineTo(80, 172);
    ctx.lineTo(120, 142);
    ctx.fill();
    ctx.fillStyle = '#0b1220';
    [96, 128, 160].forEach((x) => { ctx.beginPath(); ctx.arc(x, 98, 10, 0, Math.PI * 2); ctx.fill(); });
  } else if (kind === 'QR') {
    drawQr(ctx, 78, 54, 100);
  } else {
    ctx.fillStyle = accent;
    ctx.beginPath();
    ctx.arc(128, 104, 60, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#ffffff';
    ctx.font = `800 72px ${FONT}`;
    ctx.fillText('₹', 128, 130);
  }
  ctx.fillStyle = '#f1f5f9';
  ctx.font = `800 40px ${FONT}`;
  ctx.fillText(kind, 128, 218);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export function mountShield(container) {
  if (!container) return null;

  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
  } catch (err) {
    container.classList.add('webgl-missing');
    return null;
  }

  const width = () => container.clientWidth || 480;
  const height = () => container.clientHeight || 480;

  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(width(), height(), false);
  // let the layout size the canvas, so it can shrink with its column
  Object.assign(renderer.domElement.style, { position: 'absolute', inset: '0', width: '100%', height: '100%' });
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.domElement.setAttribute('role', 'img');
  renderer.domElement.setAttribute('aria-label', 'A phone checking a message, QR code and UPI payment for fraud');
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, width() / height(), 0.1, 100);
  camera.position.set(0, 0, 8.4);

  const group = new THREE.Group();
  scene.add(group);

  /* ---------- phone ---------- */
  const phone = new THREE.Group();
  group.add(phone);

  const body = new THREE.Mesh(
    new THREE.ExtrudeGeometry(roundedShape(2.34, 4.74, 0.34),
      { depth: 0.2, bevelEnabled: true, bevelSize: 0.05, bevelThickness: 0.05, bevelSegments: 4, curveSegments: 24 }),
    new THREE.MeshStandardMaterial({ color: 0x1b2742, metalness: 0.85, roughness: 0.28 })
  );
  body.position.z = -0.1;
  phone.add(body);

  const canvas = document.createElement('canvas');
  canvas.width = 420;
  canvas.height = 880;
  const ctx = canvas.getContext('2d');
  const screenTex = new THREE.CanvasTexture(canvas);
  screenTex.colorSpace = THREE.SRGBColorSpace;
  screenTex.anisotropy = renderer.capabilities.getMaxAnisotropy();

  const screenGeo = new THREE.ShapeGeometry(roundedShape(2.18, 4.57, 0.28), 24);
  // map the rounded outline onto the full canvas
  const uv = screenGeo.attributes.uv;
  for (let i = 0; i < uv.count; i++) uv.setXY(i, uv.getX(i) / 2.18 + 0.5, uv.getY(i) / 4.57 + 0.5);
  const screen = new THREE.Mesh(screenGeo, new THREE.MeshBasicMaterial({ map: screenTex }));
  screen.position.z = 0.158;
  phone.add(screen);

  /* ---------- verdict shield ---------- */
  const shield = new THREE.Group();
  const outline = new THREE.Shape();
  outline.moveTo(0, 0.72);
  outline.lineTo(0.6, 0.48);
  outline.lineTo(0.6, -0.04);
  outline.bezierCurveTo(0.6, -0.42, 0.34, -0.64, 0, -0.76);
  outline.bezierCurveTo(-0.34, -0.64, -0.6, -0.42, -0.6, -0.04);
  outline.lineTo(-0.6, 0.48);
  outline.closePath();
  const shieldMat = new THREE.MeshStandardMaterial({
    color: 0x22d3ee, emissive: 0x22d3ee, emissiveIntensity: 0.35, metalness: 0.45, roughness: 0.3,
  });
  shield.add(new THREE.Mesh(new THREE.ExtrudeGeometry(outline,
    { depth: 0.16, bevelEnabled: true, bevelSize: 0.05, bevelThickness: 0.05, bevelSegments: 3 }), shieldMat));

  const markMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
  const bar = (x1, y1, x2, y2) => {
    const curve = new THREE.LineCurve3(new THREE.Vector3(x1, y1, 0.27), new THREE.Vector3(x2, y2, 0.27));
    const g = new THREE.Group();
    g.add(new THREE.Mesh(new THREE.TubeGeometry(curve, 2, 0.065, 12), markMat));
    [curve.v1, curve.v2].forEach((p) => {
      const cap = new THREE.Mesh(new THREE.SphereGeometry(0.065, 12, 12), markMat);
      cap.position.copy(p);
      g.add(cap);
    });
    return g;
  };
  const tick = new THREE.Group();
  tick.add(bar(-0.27, 0.01, -0.07, -0.2), bar(-0.07, -0.2, 0.29, 0.23));
  const alert = new THREE.Group();
  alert.add(bar(0, 0.3, 0, -0.08), bar(0, -0.32, 0, -0.321));
  shield.add(tick, alert);
  shield.position.set(1.5, -1.3, 0.95);
  shield.scale.setScalar(0.95);
  group.add(shield);

  /* ---------- protective barrier ---------- */
  const ringMat = new THREE.MeshBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.55 });
  const barrier = new THREE.Mesh(new THREE.TorusGeometry(2.78, 0.012, 10, 160), ringMat);
  group.add(barrier);
  const barrierGlow = new THREE.Mesh(
    new THREE.RingGeometry(2.5, 2.78, 128),
    new THREE.MeshBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.05, side: THREE.DoubleSide, depthWrite: false })
  );
  barrierGlow.position.z = -0.4;
  group.add(barrierGlow);

  /* ---------- the three channels, floating beside the phone ---------- */
  // positions sit clear of the screen so its text is never covered
  const cards = [['SMS', '#34d399', -2.1, 1.25], ['QR', '#fbbf24', 2.1, 0.95], ['UPI', '#8b5cf6', -2.1, -0.95]]
    .map(([kind, accent, x, y]) => {
    const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: channelCard(kind, accent), transparent: true }));
    sprite.position.set(x, y, 0.35);
    sprite.userData = { y };
    group.add(sprite);
    return sprite;
  });

  /* ---------- incoming threats, stopped at the barrier ---------- */
  const threatGeo = new THREE.OctahedronGeometry(0.1);
  const threats = Array.from({ length: 9 }, (_, i) => {
    const mesh = new THREE.Mesh(threatGeo, new THREE.MeshBasicMaterial({ color: 0xfb7185, transparent: true }));
    mesh.userData = { angle: (i / 9) * Math.PI * 2 + 0.35, offset: (i * 0.37) % 1 };
    mesh.visible = !reduced;
    group.add(mesh);
    return mesh;
  });

  /* ---------- lighting ---------- */
  scene.add(new THREE.AmbientLight(0x8fa3d0, 1.1));
  const key = new THREE.PointLight(0x22d3ee, 55, 22);
  key.position.set(4, 3.5, 5);
  scene.add(key);
  const rim = new THREE.PointLight(0x8b5cf6, 70, 22);
  rim.position.set(-4.5, -2.5, 3.5);
  scene.add(rim);
  const top = new THREE.DirectionalLight(0xffffff, 0.8);
  top.position.set(1, 5, 4);
  scene.add(top);

  /* ---------- interaction ---------- */
  const pointer = { x: 0, y: 0, tx: 0, ty: 0 };
  const onMove = (e) => {
    const r = container.getBoundingClientRect();
    const clamp = (v) => Math.max(-1, Math.min(1, v));
    pointer.tx = clamp(((e.clientX - r.left) / r.width - 0.5) * 2);
    pointer.ty = clamp(((e.clientY - r.top) / r.height - 0.5) * 2);
  };
  window.addEventListener('pointermove', onMove, { passive: true });

  const ro = new ResizeObserver(() => {
    camera.aspect = width() / height();
    camera.updateProjectionMatrix();
    renderer.setSize(width(), height(), false);
  });
  ro.observe(container);

  let visible = true;
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; },
      { threshold: 0.01 }).observe(container);
  }

  /* ---------- animation ---------- */
  const clock = new THREE.Clock();
  const colour = new THREE.Color();
  let raf = 0;
  let drawn = '';

  function frame() {
    raf = requestAnimationFrame(frame);
    if (!visible) return;

    const t = clock.getElapsedTime();
    // without motion, hold on the first finished verdict
    const index = reduced ? 0 : Math.floor(t / SCENE_SECONDS) % SCENES.length;
    const elapsed = reduced ? SCAN_SECONDS : t % SCENE_SECONDS;
    const current = SCENES[index];
    const done = elapsed >= SCAN_SECONDS;

    // the screen only changes while scanning, so redraw it only then
    const stamp = `${index}:${done ? 'done' : Math.floor(elapsed * 30)}`;
    if (stamp !== drawn) {
      drawn = stamp;
      drawScreen(ctx, current, elapsed);
      screenTex.needsUpdate = true;
    }

    colour.set((done ? TONE[current.band] : TONE.scan).hex);
    shieldMat.color.lerp(colour, 0.12);
    shieldMat.emissive.lerp(colour, 0.12);
    ringMat.color.lerp(colour, 0.08);
    barrierGlow.material.color.copy(ringMat.color);
    tick.visible = !done || current.band === 'low';
    alert.visible = !tick.visible;

    const pop = done && !reduced ? Math.max(0, 1 - (elapsed - SCAN_SECONDS) * 2.5) : 0;
    shield.scale.setScalar(0.95 + pop * 0.22);
    shield.rotation.y = reduced ? -0.2 : Math.sin(t * 1.2) * 0.3;
    shield.position.y = -1.3 + (reduced ? 0 : Math.sin(t * 1.7) * 0.07);

    cards.forEach((card, i) => {
      card.position.y = card.userData.y + (reduced ? 0 : Math.sin(t * 1.3 + i * 2.1) * 0.11);
      const size = i === index ? 1 : 0.74;
      card.scale.x += (size - card.scale.x) * (reduced ? 1 : 0.1);
      card.scale.y = card.scale.x;
      card.material.opacity = i === index ? 1 : 0.6;
    });

    if (!reduced) {
      threats.forEach((mesh) => {
        const p = (t * 0.28 + mesh.userData.offset) % 1;
        const hit = p > 0.72;
        // fly in, then burst where they meet the barrier
        const radius = hit ? 2.86 + (p - 0.72) * 0.4 : 4.6 - (p / 0.72) * 1.74;
        mesh.position.set(Math.cos(mesh.userData.angle) * radius, Math.sin(mesh.userData.angle) * radius, 0);
        mesh.scale.setScalar(hit ? 1 + (p - 0.72) * 5 : 1);
        mesh.material.opacity = hit ? Math.max(0, 1 - (p - 0.72) * 4) : Math.min(1, p * 3);
        mesh.rotation.x = mesh.rotation.y = t * 2;
      });
      barrier.scale.setScalar(1 + Math.sin(t * 2.2) * 0.008);
    }

    pointer.x += (pointer.tx - pointer.x) * 0.045;
    pointer.y += (pointer.ty - pointer.y) * 0.045;
    group.rotation.y = pointer.x * 0.24;
    group.rotation.x = pointer.y * 0.14;
    phone.rotation.y = -0.2 + (reduced ? 0 : Math.sin(t * 0.55) * 0.12);
    group.position.y = reduced ? 0 : Math.sin(t * 0.8) * 0.07;

    renderer.render(scene, camera);
  }
  frame();

  return {
    destroy() {
      cancelAnimationFrame(raf);
      ro.disconnect();
      window.removeEventListener('pointermove', onMove);
      scene.traverse((o) => {
        if (o.geometry) o.geometry.dispose();
        if (o.material) { if (o.material.map) o.material.map.dispose(); o.material.dispose(); }
      });
      renderer.dispose();
      container.innerHTML = '';
    },
  };
}
