// Shared orthographic camera. One spherical pose places the camera.
// Pan and keyboard slide read that camera's basis; they do not rebuild it.
// azimuth 0 and elevation 0 put the camera on +z, looking toward -z.

const HANDLED = new Set([
  'KeyW', 'KeyA', 'KeyS', 'KeyD',
  'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight',
  'KeyQ', 'KeyE', 'KeyR',
  'Equal', 'Minus', 'NumpadAdd', 'NumpadSubtract',
]);

export function attachView(THREE, {
  camera,
  dom,
  target,
  azimuth,
  elevation,
  distance,
  viewSize,
  minView = 3,
  maxView = 120,
  onFrame,
}) {
  const worldUp = new THREE.Vector3(0, 1, 0);
  const look = target.clone();
  const home = {
    azimuth,
    elevation,
    distance,
    viewSize,
    look: look.clone(),
  };
  const state = { azimuth, elevation, distance, viewSize };
  const keys = new Set();
  const fwd = new THREE.Vector3();
  const right = new THREE.Vector3();
  const screenUp = new THREE.Vector3();
  let drag = null;
  let raf = 0;
  let last = 0;

  function clamp(v, lo, hi) {
    return Math.min(hi, Math.max(lo, v));
  }

  function applyFrustum() {
    const w = Math.max(dom.clientWidth || window.innerWidth, 1);
    const h = Math.max(dom.clientHeight || window.innerHeight, 1);
    const aspect = w / h;
    const half = state.viewSize;
    camera.left = -half * aspect;
    camera.right = half * aspect;
    camera.top = half;
    camera.bottom = -half;
    camera.updateProjectionMatrix();
  }

  function place() {
    const horiz = state.distance * Math.cos(state.elevation);
    camera.position.set(
      look.x + horiz * Math.sin(state.azimuth),
      look.y + state.distance * Math.sin(state.elevation),
      look.z + horiz * Math.cos(state.azimuth),
    );
    camera.up.copy(worldUp);
    camera.lookAt(look);
    applyFrustum();
  }

  function screenBasis() {
    camera.updateMatrixWorld();
    right.setFromMatrixColumn(camera.matrixWorld, 0);
    screenUp.setFromMatrixColumn(camera.matrixWorld, 1);
  }

  function panPixels(dx, dy) {
    screenBasis();
    const w = Math.max(dom.clientWidth || 1, 1);
    const h = Math.max(dom.clientHeight || 1, 1);
    const ux = (camera.right - camera.left) / w;
    const uy = (camera.top - camera.bottom) / h;
    look.addScaledVector(right, -dx * ux);
    look.addScaledVector(screenUp, -dy * uy);
    place();
  }

  function orbitPixels(dx, dy) {
    state.azimuth -= dx * 0.005;
    state.elevation = clamp(state.elevation - dy * 0.005, 0.18, 1.25);
    place();
  }

  function stepGround(forward, strafe) {
    camera.getWorldDirection(fwd);
    fwd.y = 0;
    if (fwd.lengthSq() < 1e-8) fwd.set(0, 0, -1);
    else fwd.normalize();
    right.crossVectors(fwd, worldUp);
    look.addScaledVector(fwd, forward);
    look.addScaledVector(right, strafe);
    place();
  }

  function zoomBy(deltaY) {
    state.viewSize = clamp(state.viewSize * Math.exp(deltaY * 0.0012), minView, maxView);
    place();
  }

  function reset() {
    state.azimuth = home.azimuth;
    state.elevation = home.elevation;
    state.distance = home.distance;
    state.viewSize = home.viewSize;
    look.copy(home.look);
    place();
  }

  function publish() {
    onFrame();
  }

  function keyStep(dt) {
    let f = 0;
    let s = 0;
    let yaw = 0;
    let zoom = 0;
    if (keys.has('KeyW') || keys.has('ArrowUp')) f += 1;
    if (keys.has('KeyS') || keys.has('ArrowDown')) f -= 1;
    if (keys.has('KeyD') || keys.has('ArrowRight')) s += 1;
    if (keys.has('KeyA') || keys.has('ArrowLeft')) s -= 1;
    if (keys.has('KeyQ')) yaw += 1;
    if (keys.has('KeyE')) yaw -= 1;
    if (keys.has('Equal') || keys.has('NumpadAdd')) zoom -= 1;
    if (keys.has('Minus') || keys.has('NumpadSubtract')) zoom += 1;
    let moved = false;
    if (f || s) {
      const n = Math.hypot(f, s);
      const speed = state.viewSize * 0.55;
      stepGround((f / n) * speed * dt, (s / n) * speed * dt);
      moved = true;
    }
    if (yaw) {
      state.azimuth += yaw * 0.9 * dt;
      place();
      moved = true;
    }
    if (zoom) {
      state.viewSize = clamp(state.viewSize * Math.exp(zoom * 0.8 * dt), minView, maxView);
      place();
      moved = true;
    }
    return moved;
  }

  function loop(now) {
    raf = 0;
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    if (keyStep(dt)) publish();
    if (keys.size) raf = requestAnimationFrame(loop);
  }

  function wake() {
    if (raf) return;
    last = performance.now();
    raf = requestAnimationFrame(loop);
  }

  dom.tabIndex = 0;
  dom.style.touchAction = 'none';
  dom.style.cursor = 'grab';
  dom.addEventListener('pointerdown', (e) => {
    dom.focus();
    drag = {
      id: e.pointerId,
      x: e.clientX,
      y: e.clientY,
      pan: e.button === 1 || e.button === 2 || e.shiftKey,
    };
    dom.setPointerCapture(e.pointerId);
    dom.style.cursor = 'grabbing';
  });
  dom.addEventListener('pointermove', (e) => {
    if (!drag || e.pointerId !== drag.id) return;
    const dx = e.clientX - drag.x;
    const dy = e.clientY - drag.y;
    drag.x = e.clientX;
    drag.y = e.clientY;
    if (drag.pan) panPixels(dx, dy);
    else orbitPixels(dx, dy);
    publish();
  });
  function endDrag(e) {
    if (!drag || e.pointerId !== drag.id) return;
    drag = null;
    dom.style.cursor = 'grab';
  }
  dom.addEventListener('pointerup', endDrag);
  dom.addEventListener('pointercancel', endDrag);
  dom.addEventListener('contextmenu', (e) => e.preventDefault());
  dom.addEventListener('wheel', (e) => {
    e.preventDefault();
    let d = e.deltaY;
    if (e.deltaMode === 1) d *= 16;
    else if (e.deltaMode === 2) d *= dom.clientHeight;
    zoomBy(d);
    publish();
  }, { passive: false });

  window.addEventListener('keydown', (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (!HANDLED.has(e.code)) return;
    e.preventDefault();
    if (e.code === 'KeyR') {
      reset();
      publish();
      return;
    }
    if (e.repeat) return;
    keys.add(e.code);
    wake();
  });
  window.addEventListener('keyup', (e) => {
    keys.delete(e.code);
  });
  window.addEventListener('blur', () => {
    keys.clear();
  });

  if (window.parent === window) {
    const hint = document.createElement('p');
    hint.textContent = 'Drag to turn · right-drag or WASD to move · scroll to zoom · R resets';
    hint.style.cssText = [
      'position:fixed', 'left:0', 'right:0', 'bottom:10px', 'margin:0',
      'text-align:center', 'pointer-events:none',
      'font:12px/1.3 ui-sans-serif,system-ui,sans-serif',
      'color:#1a1714', 'text-shadow:0 1px 0 rgba(255,255,255,.85)',
    ].join(';');
    document.body.appendChild(hint);
  }

  function resize() {
    place();
    publish();
  }

  function selfTest() {
    const saved = {
      azimuth: state.azimuth,
      elevation: state.elevation,
      distance: state.distance,
      viewSize: state.viewSize,
      look: look.clone(),
    };
    const fails = [];
    const check = (name, ok) => { if (!ok) fails.push(name); };

    state.azimuth = 0;
    state.elevation = 0;
    state.distance = 10;
    look.set(0, 0, 0);
    place();
    check('pose-plus-z', camera.position.z > 9 && Math.abs(camera.position.x) < 1e-3);
    const dir = new THREE.Vector3();
    camera.getWorldDirection(dir);
    check('looks-minus-z', dir.z < -0.9);

    panPixels(40, 0);
    check('pan-right-moves-look-left', look.x < -0.01);
    look.set(0, 0, 0);
    place();
    panPixels(0, -40);
    check('pan-up-moves-look-up', look.y > 0.01);

    look.set(0, 0, 0);
    place();
    stepGround(1, 0);
    check('forward-is-minus-z', look.z < -0.5 && Math.abs(look.x) < 0.05);
    look.set(0, 0, 0);
    place();
    stepGround(0, 1);
    check('strafe-is-plus-x', look.x > 0.5 && Math.abs(look.z) < 0.05);

    look.set(0, 0, 0);
    state.azimuth = 0;
    place();
    orbitPixels(80, 0);
    check('drag-right-swings-camera-to-minus-x', camera.position.x < -0.2);

    look.set(0, 0, 0);
    state.azimuth = 0;
    state.elevation = 0;
    place();
    keys.add('KeyD');
    keyStep(1);
    keys.delete('KeyD');
    check('key-d-is-plus-x', look.x > 0.1 && Math.abs(look.z) < 0.05);
    look.set(0, 0, 0);
    place();
    keys.add('KeyW');
    keyStep(1);
    keys.delete('KeyW');
    check('key-w-is-minus-z', look.z < -0.1 && Math.abs(look.x) < 0.05);

    state.azimuth = saved.azimuth;
    state.elevation = saved.elevation;
    state.distance = saved.distance;
    state.viewSize = saved.viewSize;
    look.copy(saved.look);
    place();
    publish();
    return fails;
  }

  place();
  const api = { resize, reset, selfTest };
  window.__view = api;
  return api;
}
