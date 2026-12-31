/* Dimensional Typography 实验室前端：Three.js WebGL 渲染器 + API 客户端。
   状态模型：state.mesh / state.currentCfg 只在构建成功时更新；
   构建失败保留旧模型并标记过期；buildToken 防止旧响应覆盖新结果。 */
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const $ = (s) => document.querySelector(s);
const state = {
  mesh: null,           // {vertices, faces, groups, best_view_A, best_view_B}
  currentCfg: null,     // 上一次成功构建的配置（导出命名依据）
  cameraMode: 'persp',
  shading: 'flat',
  targetDim: 3,
  stale: false,
};
let buildToken = 0;
let buildTimer = null;
const PALETTE = [[56,189,248],[251,146,60],[52,211,153],[244,114,182],
                 [253,224,71],[167,139,250],[248,113,113],[45,212,191]];

const DEFAULTS = {
  text_a: "A", text_b: "B", geometry: "contour", reduction: "tensor", target_dim: 3,
  tensor_kind: "factor", tensor_couple: 1.0, fiber_tol: 0.08,
  dual_phi: 85, dual_scale_b: [0.85, 1.1], dual_offset_b: [0, 0], dual_res3: 96,
  resolution: 24, loop_res: 48, voxel_res: 48, seed: 42, primary_only: false,
  surface: "topology", connectivity: 4, boundary_only: false,
  smacof_metric: "euclidean", smacof_init: "random", max_iter: 300,
  perspective_c: 2.0, perplexity: 30,
  angles: { xy: 0, xz: 0, xw: 0, yz: 0, yw: 0, zw: 0 },
};

const PRESETS = [
  { label: "A × B — 张量提升（新主线）", cfg: { text_a:"A", text_b:"B", geometry:"contour", reduction:"tensor", target_dim:3, tensor_kind:"factor", loop_res:32, resolution:24 } },
  { label: "O × O — 张量提升双环", cfg: { text_a:"O", text_b:"O", geometry:"contour", reduction:"tensor", target_dim:3, tensor_kind:"factor", loop_res:32, resolution:24 } },
  { label: "中 × 文 — CJK 张量提升", cfg: { text_a:"中", text_b:"文", geometry:"contour", reduction:"tensor", target_dim:3, tensor_kind:"factor", loop_res:32, resolution:24 } },
  { label: "A × B — 纤维积 + 张量提升", cfg: { text_a:"A", text_b:"B", geometry:"fiber", reduction:"tensor", target_dim:3, surface:"voxel", voxel_res:40, resolution:16 } },
  { label: "A × B — 张量提升 + SMACOF 对照", cfg: { text_a:"A", text_b:"B", geometry:"contour", reduction:"tensor", target_dim:3, tensor_kind:"full", loop_res:32, resolution:24 } },
  { label: "A × B — 双挤出求交（当前最优）", cfg: { text_a:"A", text_b:"B", geometry:"dual", target_dim:3, dual_phi:85, dual_scale_b:[0.85,1.1], dual_res3:96 } },
  { label: "O × O — 双环求交", cfg: { text_a:"O", text_b:"O", geometry:"dual", target_dim:3, dual_phi:85, dual_scale_b:[0.85,1.1], dual_res3:96 } },
  { label: "H × E — 双挤出求交", cfg: { text_a:"H", text_b:"E", geometry:"dual", target_dim:3, dual_phi:85, dual_scale_b:[0.85,1.1], dual_res3:96 } },
  { label: "A × B — φ=100°", cfg: { text_a:"A", text_b:"B", geometry:"dual", target_dim:3, dual_phi:100, dual_scale_b:[0.9,1.0], dual_res3:96 } },
  { label: "A × A — 自乘环面（PCA）", cfg: { text_a:"A", text_b:"A", geometry:"contour", reduction:"pca", target_dim:3, loop_res:48, resolution:24 } },
  { label: "A × B — 经典组合（PCA）", cfg: { text_a:"A", text_b:"B", geometry:"contour", reduction:"pca", target_dim:3, loop_res:48, resolution:24 } },
  { label: "O × O — 双环孔洞", cfg: { text_a:"O", text_b:"O", geometry:"contour", reduction:"pca", target_dim:3, loop_res:48, resolution:24 } },
  { label: "A × B — Edge×Edge + SMACOF（考古）", cfg: { text_a:"A", text_b:"B", geometry:"edge", reduction:"smacof", target_dim:3, resolution:12, max_iter:300 } },
  { label: "A × B — Edge×Edge + PCA", cfg: { text_a:"A", text_b:"B", geometry:"edge", reduction:"pca", target_dim:3, resolution:12 } },
  { label: "A × B — 拉伸交集（正对照）", cfg: { text_a:"A", text_b:"B", geometry:"intersection", target_dim:3, resolution:24 } },
  { label: "A — 单字形拉伸（负对照）", cfg: { text_a:"A", text_b:"B", geometry:"extrude", target_dim:3, resolution:24 } },
  { label: "A × B — 和/差基", cfg: { text_a:"A", text_b:"B", geometry:"contour", reduction:"sumdiff", target_dim:3, loop_res:48, resolution:24 } },
  { label: "A × B — 4D 透视 c=2", cfg: { text_a:"A", text_b:"B", geometry:"contour", reduction:"perspective", target_dim:3, loop_res:48, resolution:24, perspective_c:2.0 } },
  { label: "A × A — 区域体素外壳", cfg: { text_a:"A", text_b:"A", geometry:"region", reduction:"pca", target_dim:3, voxel_res:48, resolution:24 } },
  { label: "A × B — 混合网", cfg: { text_a:"A", text_b:"B", geometry:"hybrid", reduction:"pca", target_dim:3, loop_res:48, resolution:24 } },
  { label: "A × B — 2D 融合（PCA）", cfg: { text_a:"A", text_b:"B", geometry:"contour", reduction:"pca", target_dim:2, loop_res:48, resolution:24 } },
  { label: "A × B — 随机基", cfg: { text_a:"A", text_b:"B", geometry:"contour", reduction:"random", target_dim:3, seed:7, loop_res:48, resolution:24 } },
];

const REDUCTION_HINTS = {
  pca: "PCA：最大方差线性投影；乘积协方差 block-diagonal，特征向量只活在各自 2D 平面内。",
  mds: "Classical MDS（欧氏）：与 PCA 等价（特征向量相同），仅数值路径不同。",
  smacof: "Metric MDS（SMACOF）：迭代优化应力；顶点 ≤3000。面连接原样保留。",
  nonmetric: "Non-metric MDS：仅保留距离秩次；顶点 ≤3000。",
  sumdiff: "和/差基：(xa+xb, ya+yb, xa−xb, ya−yb)/√2 的前 3 行。",
  axes: "坐标轴投影：取 (ax, ay, bx)。",
  random: "随机正交基：QR 分解取前 3 行（seed 可复现）。",
  rotate: "4D 六个坐标平面旋转后取前 3 行（xy/xz/xw/yz/yw/zw 均可调）。",
  whiten: "白化 PCA：逐坐标标准化后再 PCA。",
  perspective: "4D 透视：(ax, ay, bx)/(c − by)，非线性耦合。",
  tensor: "张量提升：Φ=(coords, 因子间 a⊗b) 后 PCA；提升提供二次特征基（独立因子下交叉协方差为均值伪影，非跨因子耦合）。",
  graph: "图测地 Classical MDS：面邻接图 BFS 距离；需要面。",
  tsne: "t-SNE：局部邻域保持；顶点 ≤2500，慢。",
  isomap: "Isomap：k 近邻图测地 + MDS；顶点 ≤6000。",
};

/* ---------- Three.js 场景 ---------- */
const holder = $("#view");
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(window.devicePixelRatio || 1);
holder.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x050a14);
const perspCam = new THREE.PerspectiveCamera(40, 1, 0.01, 100);
const orthoCam = new THREE.OrthographicCamera(-1.2, 1.2, 1.2, -1.2, 0.01, 100);
let camera = perspCam;
scene.add(new THREE.HemisphereLight(0xbfd9ff, 0x223044, 0.9));
const key = new THREE.DirectionalLight(0xffffff, 1.6); key.position.set(3, 4, 2); scene.add(key);
const rim = new THREE.DirectionalLight(0x88aaff, 0.6); rim.position.set(-3, -2, -3); scene.add(rim);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true; controls.dampingFactor = 0.12;
controls.enableRotate = false;               // 左键拖动改为“抓取模型”旋转
controls.mouseButtons = { LEFT: null, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.PAN };
controls.touches = { ONE: null, TWO: THREE.TOUCH.DOLLY_PAN };
controls.autoRotateSpeed = 1.2;

let modelGroup = null;

function resize() {
  const r = holder.getBoundingClientRect();
  renderer.setSize(Math.max(r.width, 1), Math.max(r.height, 1));
  perspCam.aspect = r.width / Math.max(r.height, 1); perspCam.updateProjectionMatrix();
  const half = 1.35;
  orthoCam.left = -half * r.width / Math.max(r.height, 1); orthoCam.right = half * r.width / Math.max(r.height, 1);
  orthoCam.top = half; orthoCam.bottom = -half; orthoCam.updateProjectionMatrix();
}
window.addEventListener("resize", resize);

function disposeGroup(g) {
  g.traverse((o) => {
    if (o.geometry) o.geometry.dispose();
    if (o.material) (Array.isArray(o.material) ? o.material : [o.material]).forEach(m => m.dispose());
  });
}

function buildObjects({ vertices, faces, groups }) {
  const dim = vertices[0].length;
  const pos = new Float32Array(vertices.length * 3);
  const col = new Float32Array(vertices.length * 3);
  vertices.forEach((v, i) => {
    pos[i * 3] = v[0]; pos[i * 3 + 1] = v[1]; pos[i * 3 + 2] = dim === 3 ? v[2] : 0;
    const c = PALETTE[(groups[i] || 0) % PALETTE.length];
    col[i * 3] = c[0] / 255; col[i * 3 + 1] = c[1] / 255; col[i * 3 + 2] = c[2] / 255;
  });
  const g = new THREE.Group();
  let meshObj = null, linesObj = null, pointsObj = null;
  if (faces.length) {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
    geo.setIndex(faces.flat());
    if (state.shading === "smooth") geo.computeVertexNormals();
    meshObj = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
      vertexColors: true, flatShading: state.shading === "flat",
      side: THREE.DoubleSide, roughness: 0.55, metalness: 0.1 }));
    const edgeSet = new Set(), edgePos = [];
    for (const [a, b, c] of faces) for (const [u, v] of [[a, b], [b, c], [c, a]]) {
      const k = u < v ? `${u}_${v}` : `${v}_${u}`;
      if (!edgeSet.has(k)) { edgeSet.add(k); edgePos.push(pos[u * 3], pos[u * 3 + 1], pos[u * 3 + 2], pos[v * 3], pos[v * 3 + 1], pos[v * 3 + 2]); }
    }
    const egeo = new THREE.BufferGeometry();
    egeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(edgePos), 3));
    linesObj = new THREE.LineSegments(egeo, new THREE.LineBasicMaterial({ color: 0xdceeff, transparent: true, opacity: 0.55 }));
    g.add(meshObj, linesObj);
  }
  // 点云对象始终创建：有面的模型切换 points 显示时也有对应对象
  const pgeo = new THREE.BufferGeometry();
  pgeo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  pointsObj = new THREE.Points(pgeo, new THREE.PointsMaterial({ color: 0x38bdf8, size: 0.035, sizeAttenuation: true }));
  g.add(pointsObj);
  return { group: g, meshObj, linesObj, pointsObj };
}

function applyDisplay() {
  if (!modelGroup) return;
  const mode = $("#display").value;
  const { meshObj, linesObj, pointsObj } = modelGroup;
  if (meshObj) meshObj.visible = mode === "solid" || mode === "both";
  if (linesObj) linesObj.visible = mode === "wire" || mode === "both";
  if (pointsObj) pointsObj.visible = mode === "points";
}

function bboxOf() {
  const vs = state.mesh.vertices;
  const box = new THREE.Box3();
  vs.forEach(v => box.expandByPoint(new THREE.Vector3(v[0], v[1], v.length === 3 ? v[2] : 0)));
  return box;
}

function placeCamera(dirVec) {
  const box = bboxOf();
  const center = box.getCenter(new THREE.Vector3());
  const radius = Math.max(box.getSize(new THREE.Vector3()).length() / 2, 0.5);
  const dist = radius / Math.tan(THREE.MathUtils.degToRad(20)) * 1.25;
  const d = dirVec.clone().normalize();
  camera.position.copy(center).addScaledVector(d, dist);
  controls.target.copy(center); controls.update();
}

function fitCamera() {
  if (!state.mesh) return;
  if (modelGroup) modelGroup.group.quaternion.identity();
  placeCamera(new THREE.Vector3(1, 0.6, 1));
}

const VIEW_DIRS = {
  front: [0, 0, 1], back: [0, 0, -1], right: [1, 0, 0],
  left: [-1, 0, 0], top: [0, 1, 0], bottom: [0, -1, 0], iso: [1, 0.6, 1],
};
function setView(name) {
  if (!state.mesh || !modelGroup) return;
  modelGroup.group.quaternion.identity();
  placeCamera(new THREE.Vector3(...VIEW_DIRS[name]));
}
function setBestView(which) {
  if (!state.mesh || !modelGroup) return;
  const d = state.mesh[which === "A" ? "best_view_A" : "best_view_B"];
  if (!d) return;
  modelGroup.group.quaternion.identity();
  placeCamera(new THREE.Vector3(...d));
}

function setCameraMode(mode) {
  state.cameraMode = mode;
  camera = mode === "ortho" ? orthoCam : perspCam;
  controls.object = camera;
  resize(); fitCamera();
}

function renderLoop() {
  requestAnimationFrame(renderLoop);
  if ($("#autorotate").checked && modelGroup && state.mesh) {
    modelGroup.group.rotateY(0.0035);
  }
  controls.update();
  renderer.render(scene, camera);
}

/* 抓取式拖拽：左键/单指拖动直接旋转模型（正面跟随光标），
   滚轮缩放、右键平移交由 OrbitControls。 */
let drag = null;
renderer.domElement.addEventListener("pointerdown", (e) => {
  if (e.button !== 0 && e.pointerType === "mouse") return;
  if (!modelGroup) return;
  drag = { x: e.clientX, y: e.clientY };
  renderer.domElement.setPointerCapture(e.pointerId);
});
renderer.domElement.addEventListener("pointermove", (e) => {
  if (!drag || !modelGroup) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  drag = { x: e.clientX, y: e.clientY };
  const q = camera.quaternion;
  const right = new THREE.Vector3(1, 0, 0).applyQuaternion(q);
  const up = new THREE.Vector3(0, 1, 0).applyQuaternion(q);
  const dq = new THREE.Quaternion().setFromAxisAngle(up, dx * 0.006)
    .multiply(new THREE.Quaternion().setFromAxisAngle(right, dy * 0.006));
  modelGroup.group.quaternion.premultiply(dq);
});
const endDrag = () => { drag = null; };
renderer.domElement.addEventListener("pointerup", endDrag);
renderer.domElement.addEventListener("pointercancel", endDrag);

/* ---------- 配置与构建 ---------- */
function collectCfg() {
  const geom = document.querySelector('input[name="geometry"]:checked').value;
  return {
    text_a: $("#textA").value.trim() || "A", text_b: $("#textB").value.trim() || "B",
    font: $("#font").value || undefined,
    geometry: geom, reduction: $("#reduction").value, target_dim: state.targetDim,
    seed: +$("#seed").value, loop_res: +$("#loopRes").value,
    primary_only: $("#primaryOnly").checked, voxel_res: +$("#voxelRes").value,
    resolution: +$("#resolution").value, surface: $("#surface").value,
    connectivity: +$("#connectivity").value, boundary_only: $("#boundaryOnly").checked,
    smacof_metric: $("#smacofMetric").value, smacof_init: $("#smacofInit").value,
    max_iter: +$("#maxIter").value, perspective_c: +$("#perspectiveC").value,
    perplexity: +$("#perplexity").value,
    angles: { xy: +$("#angleXY").value, xz: +$("#angleXZ").value, xw: +$("#angleXW").value,
              yz: +$("#angleYZ").value, yw: +$("#angleYW").value, zw: +$("#angleZW").value },
    dual_phi: +$("#dualPhi").value,
    dual_scale_b: [+$("#dualSx").value, +$("#dualSy").value],
    dual_offset_b: [+$("#dualOffX").value, +$("#dualOffY").value],
    dual_res3: +$("#dualRes3").value,
    tensor_kind: $("#tensorKind") ? $("#tensorKind").value : "factor",
    tensor_couple: $("#tensorCouple") ? +$("#tensorCouple").value : 1.0,
    fiber_tol: $("#fiberTol") ? +$("#fiberTol").value : 0.08,
  };
}

function resetControls() {
  $("#textA").value = DEFAULTS.text_a; $("#textB").value = DEFAULTS.text_b;
  document.querySelector(`input[name="geometry"][value="${DEFAULTS.geometry}"]`).checked = true;
  $("#reduction").value = DEFAULTS.reduction;
  $("#resolution").value = String(DEFAULTS.resolution);
  $("#loopRes").value = DEFAULTS.loop_res; $("#voxelRes").value = DEFAULTS.voxel_res;
  $("#seed").value = DEFAULTS.seed; $("#primaryOnly").checked = DEFAULTS.primary_only;
  $("#surface").value = DEFAULTS.surface;
  $("#connectivity").value = String(DEFAULTS.connectivity);
  $("#boundaryOnly").checked = DEFAULTS.boundary_only;
  $("#smacofMetric").value = DEFAULTS.smacof_metric;
  $("#smacofInit").value = DEFAULTS.smacof_init;
  $("#maxIter").value = DEFAULTS.max_iter;
  $("#perspectiveC").value = DEFAULTS.perspective_c;
  $("#perplexity").value = DEFAULTS.perplexity;
  $("#angleXY").value = 0; $("#angleXZ").value = 0; $("#angleXW").value = 0;
  $("#angleYZ").value = 0; $("#angleYW").value = 0; $("#angleZW").value = 0;
  $("#dualPhi").value = DEFAULTS.dual_phi;
  $("#dualSx").value = DEFAULTS.dual_scale_b[0];
  $("#dualSy").value = DEFAULTS.dual_scale_b[1];
  $("#dualOffX").value = 0; $("#dualOffY").value = 0;
  $("#dualRes3").value = String(DEFAULTS.dual_res3);
  setDim(DEFAULTS.target_dim);
  syncDualOutputs(); updateParamRows();
}

function applyCfg(cfg) {
  resetControls();                       // 先全量重置，杜绝残留参数
  if (cfg.text_a) $("#textA").value = cfg.text_a;
  if (cfg.text_b) $("#textB").value = cfg.text_b;
  if (cfg.font) $("#font").value = cfg.font;
  if (cfg.geometry) document.querySelector(`input[name="geometry"][value="${cfg.geometry}"]`).checked = true;
  if (cfg.reduction) $("#reduction").value = cfg.reduction;
  if (cfg.resolution) $("#resolution").value = String(cfg.resolution);
  if (cfg.loop_res) $("#loopRes").value = cfg.loop_res;
  if (cfg.voxel_res) $("#voxelRes").value = cfg.voxel_res;
  if (cfg.seed != null) $("#seed").value = cfg.seed;
  if (cfg.perplexity) $("#perplexity").value = cfg.perplexity;
  if (cfg.primary_only) $("#primaryOnly").checked = cfg.primary_only;
  if (cfg.max_iter) $("#maxIter").value = cfg.max_iter;
  if (cfg.perspective_c) $("#perspectiveC").value = cfg.perspective_c;
  if (cfg.connectivity) $("#connectivity").value = String(cfg.connectivity);
  if (cfg.surface) $("#surface").value = cfg.surface;
  if (cfg.dual_phi != null) $("#dualPhi").value = cfg.dual_phi;
  if (cfg.dual_scale_b) { $("#dualSx").value = cfg.dual_scale_b[0]; $("#dualSy").value = cfg.dual_scale_b[1]; }
  if (cfg.dual_offset_b) { $("#dualOffX").value = cfg.dual_offset_b[0]; $("#dualOffY").value = cfg.dual_offset_b[1]; }
  if (cfg.dual_res3) $("#dualRes3").value = String(cfg.dual_res3);
  if (cfg.angles) {
    $("#angleXY").value = cfg.angles.xy || 0; $("#angleXZ").value = cfg.angles.xz || 0;
    $("#angleXW").value = cfg.angles.xw || 0; $("#angleYZ").value = cfg.angles.yz || 0;
    $("#angleYW").value = cfg.angles.yw || 0; $("#angleZW").value = cfg.angles.zw || 0;
  }
  if (cfg.target_dim) setDim(cfg.target_dim);
  syncDualOutputs(); updateParamRows();
  build();
}

function setDim(d) {
  state.targetDim = d;
  document.querySelectorAll(".seg button").forEach(b => b.classList.toggle("on", +b.dataset.dim === d));
}
document.querySelectorAll(".seg button").forEach(b => b.addEventListener("click", () => { setDim(+b.dataset.dim); scheduleBuild(); }));

function syncDualOutputs() {
  $("#phiOut").textContent = $("#dualPhi").value + "°";
  $("#sxOut").textContent = (+$("#dualSx").value).toFixed(2);
  $("#syOut").textContent = (+$("#dualSy").value).toFixed(2);
}

function updateParamRows() {
  const geom = document.querySelector('input[name="geometry"]:checked').value;
  const isDual = geom === "dual";
  $("#dualPanel").style.display = isDual ? "" : "none";
  $("#researchRows").style.display = isDual ? "none" : "";
  if (isDual) return;
  const r = $("#reduction").value;
  $("#perpRow").hidden = r !== "tsne";
  $("#angleRows").hidden = r !== "rotate";
  $("#smacofMetricRow").hidden = r !== "smacof";
  $("#smacofInitRow").hidden = r !== "smacof";
  $("#smacofIterRow").hidden = !(r === "smacof" || r === "nonmetric");
  $("#perspRow").hidden = r !== "perspective";
  $("#tensorRows").hidden = r !== "tensor";
  $("#fiberRows").hidden = geom !== "fiber";
  $("#reductionHint").textContent = REDUCTION_HINTS[r] || "";
  $("#connRow").hidden = geom !== "edge";
  $("#bndRow").hidden = geom !== "edge";
  // 兼容性：2D 时 voxel 不适用
  $("#surface").querySelector('option[value="voxel"]').disabled = state.targetDim !== 3;
}
$("#reduction").addEventListener("change", () => { updateParamRows(); scheduleBuild(); });
document.querySelectorAll('input[name="geometry"]').forEach(el => el.addEventListener("change", () => { updateParamRows(); scheduleBuild(); }));

function scheduleBuild() {
  clearTimeout(buildTimer);
  buildTimer = setTimeout(build, 280);
}

function showError(msg) { const el = $("#error"); el.hidden = !msg; el.textContent = msg || ""; }
function setStale(v) {
  state.stale = v;
  $("#stale").hidden = !v;
  $("#viewBestA").disabled = !state.mesh || !state.mesh.best_view_A;
  $("#viewBestB").disabled = !state.mesh || !state.mesh.best_view_B;
}
function fmtStats(result) {
  const s = result.stats, b = result.basis;
  const rows = [
    ["A × B", `${s.text_a} × ${s.text_b}`], ["几何", s.geometry],
    ["降维", s.reduction], ["Surface", s.surface || "—"],
    ["顶点 / 面", `${result.vertices.length} / ${result.faces.length}`],
  ];
  if (s.fusion) rows.push(["融合 φ", `${s.fusion.phi_deg}° · scale (${s.fusion.scale_b.join(", ")}) · res3 ${s.fusion.res3}`]);
  if (s.glyph_a) rows.push(["A", `${s.glyph_a.loops} 个环 · 前景 ${s.glyph_a.foreground}px`]);
  if (s.glyph_b) rows.push(["B", `${s.glyph_b.loops} 个环 · 前景 ${s.glyph_b.foreground}px`]);
  if (b.eigenvalues) rows.push(["特征值", b.eigenvalues.map(v => v.toFixed(4)).join("  ")]);
  if (b.explained_variance != null) rows.push(["解释方差", (b.explained_variance * 100).toFixed(1) + "%"]);
  if (s.distance_correlation != null) rows.push(["距离相关", s.distance_correlation]);
  if (s.knn_overlap != null) rows.push(["kNN 重合", s.knn_overlap]);
  if (s.boundary_edges != null) rows.push(["边界边", s.boundary_edges]);
  if (s.nonmanifold_edges != null) rows.push(["非流形边", s.nonmanifold_edges]);
  if (s.degenerate_face_fraction != null) rows.push(["退化面占比", s.degenerate_face_fraction]);
  rows.push(["耗时", s.elapsed_s + " s"]);
  if (s.note) rows.push(["说明", s.note]);
  if (b.note) rows.push(["注", b.note]);
  $("#stats").innerHTML = rows.map(([k, v]) => `<b>${k}</b> ${v}`).join("\n");
}

async function build() {
  const token = ++buildToken;
  const cfg = collectCfg();
  showError(""); $("#status").textContent = "构建中…";
  try {
    const resp = await fetch("/api/build", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(cfg) });
    const data = await resp.json();
    if (token !== buildToken) return;             // 已有更新的请求，丢弃旧响应
    if (!resp.ok) throw new Error(data.error || resp.status);
    state.mesh = { vertices: data.vertices, faces: data.faces, groups: data.groups,
                   best_view_A: data.stats.best_view_A || null,
                   best_view_B: data.stats.best_view_B || null };
    state.currentCfg = cfg;                        // 仅成功时更新（导出命名依据）
    setStale(false);
    if (modelGroup) { scene.remove(modelGroup.group); disposeGroup(modelGroup.group); }
    modelGroup = buildObjects(state.mesh);
    scene.add(modelGroup.group);
    applyDisplay(); fitCamera();
    $("#imgA").src = data.glyph_a.preview; $("#imgB").src = data.glyph_b.preview;
    $("#densityFig").hidden = !(data.density_png && state.targetDim === 2);
    if (data.density_png) $("#densityImg").src = data.density_png;
    fmtStats(data);
    $("#status").textContent = `完成：${cfg.text_a} × ${cfg.text_b} · ${cfg.geometry} · ${data.vertices.length} 顶点 / ${data.faces.length} 面`;
  } catch (err) {
    if (token !== buildToken) return;
    showError(String(err.message || err));
    $("#status").textContent = "构建失败";
    if (state.mesh) setStale(true);               // 保留旧模型/统计，明确标记过期
  }
}
$("#build").addEventListener("click", build);
$("#swap").addEventListener("click", () => { const a = $("#textA").value; $("#textA").value = $("#textB").value; $("#textB").value = a; build(); });
$("#resetView").addEventListener("click", fitCamera);
$("#display").addEventListener("change", applyDisplay);
$("#shading").addEventListener("change", () => {
  state.shading = $("#shading").value;
  if (state.mesh && modelGroup) {
    scene.remove(modelGroup.group); disposeGroup(modelGroup.group);
    modelGroup = buildObjects(state.mesh); scene.add(modelGroup.group); applyDisplay();
  }
});
$("#cameraMode").addEventListener("change", () => setCameraMode($("#cameraMode").value));
document.querySelectorAll("[data-view]").forEach(btn => btn.addEventListener("click", () => setView(btn.dataset.view)));
$("#viewBestA").addEventListener("click", () => setBestView("A"));
$("#viewBestB").addEventListener("click", () => setBestView("B"));
$("#viewBestA").disabled = true; $("#viewBestB").disabled = true;

// 主面板自动重建（防抖）
["#dualPhi", "#dualSx", "#dualSy"].forEach(id => $(id).addEventListener("input", () => { syncDualOutputs(); scheduleBuild(); }));
["#dualRes3", "#textA", "#textB", "#font"].forEach(id => $(id).addEventListener("change", scheduleBuild));
document.querySelectorAll("#advanced input, #advanced select").forEach(el => {
  el.addEventListener("change", scheduleBuild);
});

/* ---------- 导出 ---------- */
function download(name, blob) {
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
function baseName() {
  const c = state.currentCfg || {};   // 只用上一次成功构建的配置
  const geom = c.geometry || "dual";
  const extra = geom === "dual" ? `_phi${c.dual_phi || 85}` : `_${c.reduction || "pca"}`;
  return `${c.text_a || "A"}x${c.text_b || "B"}_${geom}${extra}_${c.target_dim || 3}D`;
}
document.querySelectorAll("[data-export]").forEach(btn => btn.addEventListener("click", () => {
  if (!state.mesh) return alert("请先构建模型");
  if (state.stale) console.warn("导出的是过期模型（上一次成功构建）");
  const { vertices, faces, groups } = state.mesh, kind = btn.dataset.export;
  if (kind === "obj") {
    let txt = "# dimensional-typography\n";
    vertices.forEach(v => txt += `v ${v.join(" ")}\n`);
    faces.forEach(f => txt += `f ${f.map(i => i + 1).join(" ")}\n`);
    download(baseName() + ".obj", new Blob([txt], { type: "text/plain" }));
  } else if (kind === "ply") {
    let txt = `ply\nformat ascii 1.0\nelement vertex ${vertices.length}\nproperty float x\nproperty float y\nproperty float z\nelement face ${faces.length}\nproperty list uchar int vertex_indices\nend_header\n`;
    vertices.forEach(v => txt += `${v.join(" ")}\n`);
    faces.forEach(f => txt += `3 ${f.join(" ")}\n`);
    download(baseName() + ".ply", new Blob([txt], { type: "text/plain" }));
  } else if (kind === "stl") {
    if (vertices[0].length !== 3 || !faces.length) return alert("STL 需要 3D 面模型");
    const buf = new ArrayBuffer(84 + faces.length * 50), dv = new DataView(buf);
    dv.setUint32(80, faces.length, true);
    let off = 84;
    for (const [ia, ib, ic] of faces) {
      const a = vertices[ia], b = vertices[ib], c = vertices[ic];
      const ux = b[0]-a[0], uy = b[1]-a[1], uz = b[2]-a[2], vx = c[0]-a[0], vy = c[1]-a[1], vz = c[2]-a[2];
      let nx = uy*vz-uz*vy, ny = uz*vx-ux*vz, nz = ux*vy-uy*vx;
      const n = Math.hypot(nx, ny, nz) || 1;
      [nx/n, ny/n, nz/n, ...a, ...b, ...c].forEach(v => { dv.setFloat32(off, v, true); off += 4; });
      dv.setUint16(off, 0, true); off += 2;
    }
    download(baseName() + ".stl", new Blob([buf], { type: "application/octet-stream" }));
  } else if (kind === "png") {
    renderer.render(scene, camera);
    const a = document.createElement("a"); a.href = renderer.domElement.toDataURL("image/png"); a.download = baseName() + ".png"; a.click();
  } else if (kind === "svg") {
    if (vertices[0].length !== 2) return alert("SVG 需要 2D 结果");
    let svg = `<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512"><rect width="100%" height="100%" fill="#0b1220"/>`;
    for (const [x, y] of vertices) svg += `<circle cx="${(x*0.5+0.5)*512}" cy="${(1-(y*0.5+0.5))*512}" r="1.2" fill="#38bdf8"/>`;
    download(baseName() + ".svg", new Blob([svg + "</svg>"], { type: "image/svg+xml" }));
  }
}));

/* ---------- 26×26 联系表 ---------- */
$("#batch").addEventListener("click", async () => {
  $("#status").textContent = "生成 26×26 联系表中（3D 环面，约数十秒）…";
  try {
    const resp = await fetch("/api/batch", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ font: $("#font").value, resolution: 16, loop_res: 8, cell: 48, seed: +$("#seed").value }) });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error);
    $("#batchImg").src = data.png; $("#batchModal").hidden = false;
    $("#status").textContent = "联系表已生成";
  } catch (err) { showError(String(err.message || err)); }
});
$("#closeBatch").addEventListener("click", () => $("#batchModal").hidden = true);
$("#downloadBatch").addEventListener("click", () => { const a = document.createElement("a"); a.href = $("#batchImg").src; a.download = "contact_sheet_26x26_3d.png"; a.click(); });

/* ---------- 案例库 ---------- */
async function loadCases() {
  try {
    const resp = await fetch("/api/cases"); const data = await resp.json();
    const list = $("#caseList");
    list.innerHTML = "";
    for (const c of data.cases || []) {
      const btn = document.createElement("button");
      btn.textContent = `${c.name} · ${c.stats.text_a}×${c.stats.text_b} · ${c.stats.geometry}/${c.stats.reduction}`;
      btn.title = JSON.stringify(c.config, null, 1);
      btn.addEventListener("click", () => applyCfg(c.config));
      list.appendChild(btn);
    }
  } catch { /* 案例库不可用时不阻塞构建 */ }
}

/* ---------- 初始化 ---------- */
async function init() {
  const presetSel = $("#preset");
  PRESETS.forEach((p, i) => { const o = document.createElement("option"); o.value = i; o.textContent = p.label; presetSel.appendChild(o); });
  $("#applyPreset").addEventListener("click", () => applyCfg(PRESETS[+presetSel.value].cfg));
  try {
    const resp = await fetch("/api/fonts"); const data = await resp.json();
    const sel = $("#font");
    const preferred = data.fonts.slice(0, 12);
    preferred.forEach(f => { const o = document.createElement("option"); o.value = f.path; o.textContent = f.label; sel.appendChild(o); });
    const rest = data.fonts.slice(12);
    if (rest.length) { const sep = document.createElement("optgroup"); sep.label = `全部 ${rest.length}`;
      rest.forEach(f => { const o = document.createElement("option"); o.value = f.path; o.textContent = f.label; sep.appendChild(o); });
      sel.appendChild(sep); }
    if (data.default) sel.value = data.default;
  } catch { /* 离线字体列表失败时仍可构建（服务端默认字体） */ }
  resetControls(); resize(); renderLoop(); loadCases();
  build();
}
init();
