import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

/** A fixed, uniformly scaled coordinate system. A projection is never a surface. */
export function createAtlasScene(host, { onSelect, onHover, colorFor, pointRadius = 0.115 }) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setClearColor(0x10191c, 0);
  renderer.domElement.setAttribute('aria-label', 'Interactive three-dimensional country projection. Drag to rotate, scroll to zoom. Use the country list for keyboard selection.');
  renderer.domElement.setAttribute('role', 'img');
  host.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(38, 1, 0.05, 300);
  camera.position.set(17, 11, 23);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.07;
  controls.minDistance = 5;
  controls.maxDistance = 75;
  controls.enablePan = true;
  controls.saveState();
  scene.add(new THREE.AmbientLight(0xffffff, 2.3));
  const light = new THREE.DirectionalLight(0xffffff, 3);
  light.position.set(4, 8, 10);
  scene.add(light);

  const guideMaterial = new THREE.LineBasicMaterial({ color: 0x749184, transparent: true, opacity: 0.18 });
  const guides = new THREE.Group();
  const points = [];
  for (let n = -8; n <= 8; n += 2) {
    points.push(new THREE.Vector3(n, -6, -8), new THREE.Vector3(n, -6, 8));
    points.push(new THREE.Vector3(-8, -6, n), new THREE.Vector3(8, -6, n));
  }
  guides.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(points), guideMaterial));
  const axes = [];
  for (let dimension = 0; dimension < 3; dimension++) {
    const a = new THREE.Vector3(); const b = new THREE.Vector3();
    a.setComponent(dimension, -9); b.setComponent(dimension, 9);
    axes.push(a, b);
  }
  guides.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(axes), new THREE.LineBasicMaterial({ color: 0x9ab5aa, transparent: true, opacity: 0.26 })));
  scene.add(guides);
  const sphereGeometry = new THREE.SphereGeometry(pointRadius, 20, 14);
  const sphereMaterial = new THREE.MeshStandardMaterial({ roughness: 0.38, metalness: 0.05 });
  let cloud = null;
  const selection = new THREE.Mesh(new THREE.SphereGeometry(pointRadius * 1.9, 20, 12), new THREE.MeshBasicMaterial({ color: 0xe6f1ca, wireframe: true, transparent: true, opacity: 0.7, depthTest: false }));
  selection.visible = false;
  scene.add(selection);
  let trail = new THREE.Group();
  scene.add(trail);
  let cone = new THREE.Group();
  scene.add(cone);
  const labelLayer = document.createElement('div');
  labelLayer.className = 'scene-labels';
  host.appendChild(labelLayer);
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  const dummy = new THREE.Object3D();
  const temp = new THREE.Vector3();
  let atlas, projection = 'pca', year, selected, scale = 1, visible = [], labels = [], showTrails = true;
  let coneData = null, showCone = false;
  let down, hoverEvent, frame, destroyed = false, running = true;

  function size() {
    const width = host.clientWidth; const height = host.clientHeight;
    if (!width || !height) return;
    renderer.setSize(width, height);
    camera.aspect = width / height; camera.updateProjectionMatrix();
  }
  const resizeObserver = new ResizeObserver(size);
  resizeObserver.observe(host);

  function position(observation) {
    return new THREE.Vector3(...observation.positions[projection]).multiplyScalar(scale);
  }
  function clearTrail() {
    scene.remove(trail);
    trail.traverse(child => { child.geometry?.dispose(); if (Array.isArray(child.material)) child.material.forEach(m => m.dispose()); else child.material?.dispose(); });
    trail = new THREE.Group(); scene.add(trail);
  }
  function buildTrail() {
    clearTrail();
    if (!selected || !showTrails) return;
    const history = atlas.observations.filter(o => o.country === selected && o.year <= year && o.positions?.[projection]).sort((a, b) => a.year - b.year);
    const linePoints = [];
    for (let i = 1; i < history.length; i++) {
      if (history[i].year === history[i - 1].year + 1) linePoints.push(position(history[i - 1]), position(history[i]));
    }
    if (linePoints.length) trail.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(linePoints), new THREE.LineBasicMaterial({ color: 0xe3ecbd, transparent: true, opacity: 0.8 })));
    const waypointPoints = history.filter((o, i) => o.year % 10 === 0 || i === 0).map(position);
    if (waypointPoints.length) trail.add(new THREE.Points(new THREE.BufferGeometry().setFromPoints(waypointPoints), new THREE.PointsMaterial({ color: 0xf0f3dd, size: 0.075, sizeAttenuation: true, transparent: true, opacity: 0.9 })));
  }
  function clearCone() {
    scene.remove(cone);
    cone.traverse(child => { child.geometry?.dispose(); if (Array.isArray(child.material)) child.material.forEach(m => m.dispose()); else child.material?.dispose(); });
    cone = new THREE.Group(); scene.add(cone);
  }
  function buildCone() {
    clearCone();
    if (!showCone || projection !== 'pca' || !selected || !coneData?.cones) return;
    const entry = coneData.cones[selected];
    if (!entry || !Array.isArray(entry.origin) || !Array.isArray(entry.median_path) || !entry.median_path.length) return;
    const toVec = coords => new THREE.Vector3(...coords).multiplyScalar(scale);
    const originVec = toVec(entry.origin);
    const medianVecs = entry.median_path.filter(p => Array.isArray(p) && p.length === 3).map(toVec);
    if (!medianVecs.length) return;

    // Subtle translucent sample trajectories branching from origin
    if (Array.isArray(entry.sample_paths) && entry.sample_paths.length) {
      const sampleSegments = [];
      for (const path of entry.sample_paths) {
        if (!Array.isArray(path) || !path.length) continue;
        let prev = originVec;
        for (const step of path) {
          if (!Array.isArray(step) || step.length !== 3) continue;
          const next = toVec(step);
          sampleSegments.push(prev, next);
          prev = next;
        }
      }
      if (sampleSegments.length) {
        cone.add(new THREE.LineSegments(
          new THREE.BufferGeometry().setFromPoints(sampleSegments),
          new THREE.LineBasicMaterial({ color: 0x6fd0ce, transparent: true, opacity: 0.22, depthWrite: false })
        ));
      }
    }

    // Bright cyan-amber median forward line (origin -> t+1 -> t+2 -> t+3)
    const medianLine = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([originVec, ...medianVecs]),
      new THREE.LineBasicMaterial({ color: 0x66d6d2, transparent: true, opacity: 0.95 })
    );
    cone.add(medianLine);
    cone.add(new THREE.Points(
      new THREE.BufferGeometry().setFromPoints(medianVecs),
      new THREE.PointsMaterial({ color: 0xf0b868, size: 0.09, sizeAttenuation: true, transparent: true, opacity: 0.95 })
    ));

    // Translucent 50% and 90% uncertainty spheres at each forward horizon
    const r50 = Array.isArray(entry.radius_50) ? entry.radius_50 : [];
    const r90 = Array.isArray(entry.radius_90) ? entry.radius_90 : [];
    medianVecs.forEach((center, i) => {
      if (Number.isFinite(r50[i]) && r50[i] > 0) {
        const inner = new THREE.Mesh(
          new THREE.SphereGeometry(r50[i] * scale, 18, 12),
          new THREE.MeshBasicMaterial({ color: 0x66d6d2, transparent: true, opacity: 0.16, depthWrite: false })
        );
        inner.position.copy(center);
        cone.add(inner);
      }
      if (Number.isFinite(r90[i]) && r90[i] > 0) {
        const outer = new THREE.Mesh(
          new THREE.SphereGeometry(r90[i] * scale, 18, 12),
          new THREE.MeshBasicMaterial({ color: 0xf0b868, wireframe: true, transparent: true, opacity: 0.16, depthWrite: false })
        );
        outer.position.copy(center);
        cone.add(outer);
      }
    });
  }
  function rebuild() {
    if (!atlas) return;
    visible = atlas.observations.filter(o => o.year === year && Array.isArray(o.positions?.[projection]));
    if (cloud) { scene.remove(cloud); cloud.dispose(); }
    cloud = new THREE.InstancedMesh(sphereGeometry, sphereMaterial, visible.length);
    visible.forEach((o, i) => {
      dummy.position.copy(position(o)); dummy.scale.setScalar(o.country === selected ? 1.25 : 1); dummy.updateMatrix();
      cloud.setMatrixAt(i, dummy.matrix);
      cloud.setColorAt(i, new THREE.Color(colorFor(atlas.countries.find(c => c.id === o.country)?.region)));
    });
    if (visible.length) { cloud.instanceMatrix.needsUpdate = true; cloud.instanceColor.needsUpdate = true; cloud.computeBoundingSphere(); }
    scene.add(cloud);
    const chosen = visible.find(o => o.country === selected);
    selection.visible = Boolean(chosen);
    if (chosen) selection.position.copy(position(chosen));
    labelLayer.replaceChildren();
    labels = visible.filter(o => o.country === selected || atlas.countries.find(c => c.id === o.country)?.focus).map(o => {
      const el = document.createElement('span'); el.className = `point-label${o.country === selected ? ' selected' : ''}`;
      el.textContent = atlas.countries.find(c => c.id === o.country)?.source_code || o.country; labelLayer.appendChild(el);
      return { el, position: position(o) };
    });
    for (let dimension = 0; dimension < 3; dimension++) {
      const el = document.createElement('span'); el.className = 'point-label axis-label';
      el.textContent = `${projection === 'pca' ? 'PC' : projection.toUpperCase() + ' '}${dimension + 1}`;
      labelLayer.appendChild(el);
      labels.push({ el, position: new THREE.Vector3().setComponent(dimension, 9.2) });
    }
    buildTrail();
    buildCone();
    onHover(null);
  }
  function hit(event) {
    if (!cloud) return null;
    const box = renderer.domElement.getBoundingClientRect();
    pointer.set((event.clientX - box.left) / box.width * 2 - 1, -((event.clientY - box.top) / box.height) * 2 + 1);
    raycaster.setFromCamera(pointer, camera);
    const matches = raycaster.intersectObject(cloud);
    return matches.length ? visible[matches[0].instanceId] : null;
  }
  function pointerDown(event) { down = { x: event.clientX, y: event.clientY }; }
  function pointerUp(event) {
    if (down && Math.hypot(event.clientX - down.x, event.clientY - down.y) < 5) onSelect(hit(event)?.country ?? null);
    down = null;
  }
  function pointerMove(event) { hoverEvent = event; }
  function pointerLeave() { hoverEvent = null; onHover(null); }
  renderer.domElement.addEventListener('pointerdown', pointerDown);
  renderer.domElement.addEventListener('pointerup', pointerUp);
  renderer.domElement.addEventListener('pointermove', pointerMove);
  renderer.domElement.addEventListener('pointerleave', pointerLeave);
  function animate() {
    if (destroyed || !running) return;
    frame = requestAnimationFrame(animate);
    if (!host.clientWidth || !host.clientHeight) return;
    controls.update();
    for (const label of labels) {
      temp.copy(label.position).project(camera);
      label.el.style.transform = `translate(${(temp.x + 1) * host.clientWidth / 2 + 10}px, ${(-temp.y + 1) * host.clientHeight / 2 - 7}px)`;
      label.el.hidden = temp.z > 1 || temp.z < -1;
    }
    if (hoverEvent && !down) {
      const found = hit(hoverEvent);
      renderer.domElement.style.cursor = found ? 'pointer' : 'grab';
      onHover(found, hoverEvent);
      hoverEvent = null;
    }
    renderer.render(scene, camera);
  }
  animate();
  return {
    update({ data, embedding, activeYear, selectedCountry, trails, trajectoryCones, showTrajectoryCone }) {
      atlas = data; projection = embedding; year = activeYear; selected = selectedCountry; showTrails = trails;
      if (trajectoryCones !== undefined) coneData = trajectoryCones;
      if (showTrajectoryCone !== undefined) showCone = Boolean(showTrajectoryCone);
      let extent = Number.isFinite(atlas.global_scale_extent) && atlas.global_scale_extent > 0 ? atlas.global_scale_extent : 1;
      for (const observation of atlas.observations) for (const coordinate of observation.positions?.[projection] || []) extent = Math.max(extent, Math.abs(coordinate));
      scale = 8 / extent;
      rebuild();
    },
    reset() { controls.reset(); },
    zoom(factor) { camera.position.sub(controls.target).multiplyScalar(factor).add(controls.target); controls.update(); },
    setActive(value) {
      if (destroyed || running === Boolean(value)) return;
      running = Boolean(value);
      if (running) { size(); animate(); } else { cancelAnimationFrame(frame); hoverEvent = null; onHover(null); }
    },
    dispose() {
      destroyed = true; cancelAnimationFrame(frame); resizeObserver.disconnect(); controls.dispose(); clearTrail(); clearCone();
      renderer.domElement.removeEventListener('pointerdown', pointerDown); renderer.domElement.removeEventListener('pointerup', pointerUp);
      renderer.domElement.removeEventListener('pointermove', pointerMove); renderer.domElement.removeEventListener('pointerleave', pointerLeave);
      cloud?.dispose(); sphereGeometry.dispose(); sphereMaterial.dispose();
      guides.traverse(child => { child.geometry?.dispose(); child.material?.dispose(); });
      selection.geometry.dispose(); selection.material.dispose(); renderer.dispose(); renderer.domElement.remove(); labelLayer.remove();
    },
  };
}
