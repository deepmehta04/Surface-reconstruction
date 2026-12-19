/**
 * ViewerEngine - framework-free Three.js engine behind the 3D workspace.
 *
 * Frame: the backend writes PLY files in millimetres in the "viewer frame" (+X right, +Y up,
 * camera at the origin looking down -Z). Both the point cloud and the mesh are shifted by ONE
 * shared origin so they stay perfectly aligned; `origin` lets callers map back to mm.
 */
import * as THREE from 'three';
import { PLYLoader } from 'three/examples/jsm/loaders/PLYLoader.js';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';

export type DisplayMode = 'points' | 'mesh' | 'wire';
export type ColorMode = 'rgb' | 'depth' | 'normal' | 'solid';
export type Layout = 'single' | 'split';
export type ViewPreset = 'front' | 'top' | 'left' | 'iso';

export interface ModelStats {
  points: number;
  triangles: number;
  sizeMm: [number, number, number];
  depthMinMm: number;
  depthMaxMm: number;
}

export interface Measurement {
  id: number;
  a: [number, number, number];
  b: [number, number, number];
  distanceMm: number;
  dxyz: [number, number, number];
}

export interface Marker {
  id: string;
  center: [number, number, number]; // mm, viewer frame
  label: string;
}

const L_POINTS = 1;
const L_MESH = 2;

/** Approximation of the Turbo colour map (Google), t in [0,1]. */
export function turbo(t: number): [number, number, number] {
  const x = Math.min(1, Math.max(0, t));
  const r = 0.13572138 + x * (4.6153926 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943))));
  const g = 0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604))));
  const b = 0.1066733 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973))));
  return [Math.min(1, Math.max(0, r)), Math.min(1, Math.max(0, g)), Math.min(1, Math.max(0, b))];
}

/** Vertex colours are sRGB (photos, colour maps); three.js shades in linear light, so convert. */
function srgbToLinear(arr: Float32Array): Float32Array {
  for (let i = 0; i < arr.length; i++) {
    const c = arr[i];
    arr[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
  }
  return arr;
}

export interface EngineEvents {
  onMeasurements?: (m: Measurement[]) => void;
  onHover?: (p: [number, number, number] | null) => void;
  onLoading?: (state: { what: 'points' | 'mesh'; loading: boolean; error?: string }) => void;
}

export class ViewerEngine {
  readonly origin = new THREE.Vector3();
  stats: ModelStats | null = null;

  private container: HTMLElement;
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera: THREE.PerspectiveCamera;
  private controls: OrbitControls;
  private root = new THREE.Group();
  private overlay = new THREE.Group();
  private grid: THREE.GridHelper | null = null;
  private axes = new THREE.AxesHelper(1);
  private bbox: THREE.Box3Helper | null = null;
  private points: THREE.Points | null = null;
  private mesh: THREE.Mesh | null = null;
  private wire: THREE.Mesh | null = null;
  private pointColors: Float32Array | null = null;
  private meshColors: Float32Array | null = null;
  private box = new THREE.Box3();
  private diag = 1000;
  private raf = 0;
  private disposed = false;
  private ray = new THREE.Raycaster();
  private clip = new THREE.Plane(new THREE.Vector3(0, 0, -1), 0);
  private ro: ResizeObserver;
  private events: EngineEvents;
  private measuring = false;
  private pending: THREE.Vector3 | null = null;
  private measurements: Measurement[] = [];
  private measureSeq = 1;
  private markerSprites = new Map<string, THREE.Object3D>();
  private autoRotate = false;
  private dirty = true;

  private mode: DisplayMode = 'mesh';
  private colorMode: ColorMode = 'rgb';
  private layout: Layout = 'single';
  private pointSize = 2;
  private opacity = 1;
  private depthRange: [number, number] = [0, 1];

  constructor(container: HTMLElement, events: EngineEvents = {}) {
    this.container = container;
    this.events = events;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.localClippingEnabled = true;
    this.renderer.autoClear = false;
    container.appendChild(this.renderer.domElement);
    this.renderer.domElement.style.display = 'block';
    this.renderer.domElement.style.touchAction = 'none';

    this.camera = new THREE.PerspectiveCamera(40, 1, 1, 100000);
    this.camera.layers.enableAll();
    this.scene.add(this.camera);
    this.scene.add(this.root, this.overlay);

    this.scene.add(new THREE.AmbientLight(0xffffff, 0.9));
    const headlight = new THREE.DirectionalLight(0xffffff, 1.6);
    headlight.position.set(0.3, 0.6, 1);
    this.camera.add(headlight); // light follows the camera so every angle is lit

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.screenSpacePanning = true;
    this.controls.addEventListener('change', () => (this.dirty = true));

    const el = this.renderer.domElement;
    el.addEventListener('pointerdown', this.onPointerDown);
    el.addEventListener('pointermove', this.onPointerMove);
    el.addEventListener('dblclick', this.onDoubleClick);

    this.setBackground('dark');
    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(container);
    this.resize();
    this.loop();
  }

  /* ---------------------------------------------------------------- loading */

  async load(pointUrl?: string, meshUrl?: string): Promise<void> {
    this.clearModel();
    const loader = new PLYLoader();

    const fetchGeo = (url: string, what: 'points' | 'mesh') =>
      new Promise<THREE.BufferGeometry | null>((resolve) => {
        this.events.onLoading?.({ what, loading: true });
        loader.load(
          url,
          (g) => {
            this.events.onLoading?.({ what, loading: false });
            resolve(g);
          },
          undefined,
          () => {
            this.events.onLoading?.({ what, loading: false, error: `Could not load the ${what === 'points' ? 'point cloud' : 'mesh'}.` });
            resolve(null);
          },
        );
      });

    const [pg, mg] = await Promise.all([
      pointUrl ? fetchGeo(pointUrl, 'points') : Promise.resolve(null),
      meshUrl ? fetchGeo(meshUrl, 'mesh') : Promise.resolve(null),
    ]);
    if (this.disposed) return;
    const first = pg || mg;
    if (!first) return;

    first.computeBoundingBox();
    first.boundingBox!.getCenter(this.origin);
    for (const g of [pg, mg]) {
      if (!g) continue;
      g.translate(-this.origin.x, -this.origin.y, -this.origin.z);
      // Open3D writes 64-bit doubles; WebGL cannot upload Float64Array. Narrow AFTER recentring
      // so values are small and no precision is lost.
      for (const name of ['position', 'normal', 'color']) {
        const a = g.getAttribute(name);
        if (a && (a.array instanceof Float64Array)) {
          g.setAttribute(name, new THREE.BufferAttribute(new Float32Array(a.array), a.itemSize));
        }
      }
    }

    let triangles = 0;
    if (pg) {
      this.pointColors = this.readColors(pg);
      const col = this.pointColors;
      const mat = new THREE.PointsMaterial({ size: this.pointSize, sizeAttenuation: false, vertexColors: !!col, color: col ? 0xffffff : 0x9fb3c0 });
      this.points = new THREE.Points(pg, mat);
      this.points.layers.set(L_POINTS);
      this.root.add(this.points);
    }
    if (mg) {
      if (!mg.getAttribute('normal')) mg.computeVertexNormals();
      this.meshColors = this.readColors(mg);
      const col = this.meshColors;
      const idx = mg.getIndex();
      triangles = idx ? idx.count / 3 : 0;
      const mat = new THREE.MeshStandardMaterial({ vertexColors: !!col, color: col ? 0xffffff : 0xb8c4cc, roughness: 0.85, metalness: 0, side: THREE.DoubleSide });
      this.mesh = new THREE.Mesh(mg, mat);
      this.mesh.layers.set(L_MESH);
      this.wire = new THREE.Mesh(mg, new THREE.MeshBasicMaterial({ color: 0x31c3d4, wireframe: true, transparent: true, opacity: 0.55 }));
      this.wire.layers.set(L_MESH);
      this.root.add(this.mesh, this.wire);
    }

    this.box = new THREE.Box3().setFromObject(this.root);
    const size = this.box.getSize(new THREE.Vector3());
    this.diag = Math.max(size.length(), 1);
    const zs = this.zRangeMm();
    this.depthRange = zs;
    this.stats = {
      points: pg ? pg.getAttribute('position').count : 0,
      triangles,
      sizeMm: [size.x, size.y, size.z],
      depthMinMm: zs[0],
      depthMaxMm: zs[1],
    };

    this.bbox = new THREE.Box3Helper(this.box, new THREE.Color(0x31c3d4));
    this.overlay.add(this.bbox);
    this.buildGrid();
    this.axes.scale.setScalar(this.diag * 0.08);
    this.axes.position.copy(this.box.min);
    this.overlay.add(this.axes);

    this.controls.minDistance = this.diag * 0.02;
    this.controls.maxDistance = this.diag * 12;
    this.camera.near = this.diag * 0.005;
    this.camera.far = this.diag * 40;
    this.camera.updateProjectionMatrix();

    if (!this.mesh && this.mode !== 'points') this.mode = 'points';
    if (!this.points && this.mode === 'points') this.mode = 'mesh';
    this.applyAll();
    this.setView('front');
  }

  /** Depth of vertices from the camera plane, in mm (viewer z is negative in front of the camera). */
  private zRangeMm(): [number, number] {
    const g = (this.points?.geometry || this.mesh?.geometry) as THREE.BufferGeometry | undefined;
    if (!g) return [0, 1];
    const p = g.getAttribute('position');
    let lo = Infinity;
    let hi = -Infinity;
    const stride = Math.max(1, Math.floor(p.count / 50000));
    for (let i = 0; i < p.count; i += stride) {
      const d = -(p.getZ(i) + this.origin.z);
      if (d < lo) lo = d;
      if (d > hi) hi = d;
    }
    return [lo, hi === lo ? lo + 1 : hi];
  }

  /**
   * Reads the PLY colour attribute into linear-light floats in [0,1] and re-installs it as a
   * Float32 attribute. PLYLoader hands back a Uint8Array flagged `normalized` (the GPU would
   * divide by 255), so the divisor must come from the array TYPE, not from that flag.
   */
  private readColors(g: THREE.BufferGeometry): Float32Array | null {
    const col = g.getAttribute('color');
    if (!col) return null;
    const src = col.array as ArrayLike<number>;
    const div = col.array instanceof Uint8Array ? 255 : col.array instanceof Uint16Array ? 65535 : 1;
    const out = new Float32Array(src.length);
    for (let i = 0; i < src.length; i++) out[i] = src[i] / div;
    srgbToLinear(out);
    g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(out), col.itemSize));
    return out;
  }

  private clearModel() {
    for (const o of [this.points, this.mesh, this.wire]) {
      if (!o) continue;
      this.root.remove(o);
      const m = o.material as THREE.Material;
      m.dispose();
    }
    (this.points?.geometry as THREE.BufferGeometry | undefined)?.dispose();
    (this.mesh?.geometry as THREE.BufferGeometry | undefined)?.dispose();
    this.points = this.mesh = this.wire = null;
    this.pointColors = this.meshColors = null;
    if (this.grid) this.overlay.remove(this.grid);
    if (this.bbox) this.overlay.remove(this.bbox);
    this.overlay.remove(this.axes);
    this.clearMeasurements();
    this.stats = null;
  }

  private buildGrid() {
    if (this.grid) this.overlay.remove(this.grid);
    const size = Math.max(this.diag * 1.4, 1);
    this.grid = new THREE.GridHelper(size, 24, 0x3a4a57, 0x26323c);
    this.grid.position.set((this.box.min.x + this.box.max.x) / 2, this.box.min.y - this.diag * 0.02, (this.box.min.z + this.box.max.z) / 2);
    this.overlay.add(this.grid);
  }

  /* ---------------------------------------------------------------- display state */

  setDisplayMode(mode: DisplayMode) {
    this.mode = mode;
    this.applyAll();
  }
  setColorMode(mode: ColorMode) {
    this.colorMode = mode;
    this.applyAll();
  }
  setLayout(layout: Layout) {
    this.layout = layout;
    this.applyAll(); // split shows both layers, so visibility must be recomputed
    this.resize();
    this.setView(this.lastView); // re-frame for the new viewport width
  }
  setPointSize(px: number) {
    this.pointSize = px;
    if (this.points) (this.points.material as THREE.PointsMaterial).size = px;
    this.dirty = true;
  }
  setOpacity(v: number) {
    this.opacity = v;
    this.applyAll();
  }
  setBackground(theme: 'dark' | 'light' | 'black') {
    const c = theme === 'dark' ? 0x0e151c : theme === 'light' ? 0xe9eef1 : 0x000000;
    this.scene.background = new THREE.Color(c);
    this.dirty = true;
  }
  setHelpers(opts: { grid?: boolean; axes?: boolean; bbox?: boolean }) {
    if (opts.grid !== undefined && this.grid) this.grid.visible = opts.grid;
    if (opts.axes !== undefined) this.axes.visible = opts.axes;
    if (opts.bbox !== undefined && this.bbox) this.bbox.visible = opts.bbox;
    this.dirty = true;
  }
  setAutoRotate(on: boolean) {
    this.autoRotate = on;
    this.controls.autoRotate = on;
    this.controls.autoRotateSpeed = 1.2;
  }

  /**
   * Clipping slab: removes everything beyond `fraction` (0-1 of the model's extent) along an axis.
   * Three.js keeps points where  normal . p + constant >= 0.
   */
  setClip(axis: 'off' | 'x' | 'y' | 'z', fraction: number, flip = false) {
    const mats = this.materials();
    if (axis === 'off') {
      for (const m of mats) m.clippingPlanes = [];
    } else {
      const pos = this.box.min[axis] + (this.box.max[axis] - this.box.min[axis]) * fraction;
      const n = new THREE.Vector3(axis === 'x' ? 1 : 0, axis === 'y' ? 1 : 0, axis === 'z' ? 1 : 0);
      // keep p <= pos  ->  (-axis) . p + pos >= 0 ;  flipped: keep p >= pos  ->  axis . p - pos >= 0
      this.clip.normal.copy(flip ? n : n.negate());
      this.clip.constant = flip ? -pos : pos;
      for (const m of mats) m.clippingPlanes = [this.clip];
    }
    this.dirty = true;
  }

  private materials(): THREE.Material[] {
    return [this.points?.material, this.mesh?.material, this.wire?.material].filter(Boolean) as THREE.Material[];
  }

  private applyAll() {
    const split = this.layout === 'split';
    if (this.points) this.points.visible = split || this.mode === 'points';
    if (this.mesh) this.mesh.visible = split || this.mode === 'mesh' || this.mode === 'wire';
    if (this.wire) this.wire.visible = this.mode === 'wire';
    if (this.mesh) {
      const m = this.mesh.material as THREE.MeshStandardMaterial;
      m.transparent = this.opacity < 1;
      m.opacity = this.opacity;
      m.depthWrite = this.opacity >= 1;
      if (this.mode === 'wire') {
        m.transparent = true;
        m.opacity = Math.min(this.opacity, 0.25);
      }
    }
    this.paint();
    this.dirty = true;
  }

  /** Recolours the vertices for the active colour mode. */
  private paint() {
    const targets: [THREE.Points | THREE.Mesh | null, Float32Array | null][] = [
      [this.points, this.pointColors],
      [this.mesh, this.meshColors],
    ];
    for (const [obj, original] of targets) {
      if (!obj) continue;
      const geo = obj.geometry as THREE.BufferGeometry;
      const pos = geo.getAttribute('position');
      const mat = obj.material as THREE.MeshStandardMaterial | THREE.PointsMaterial;
      const setColors = (arr: Float32Array) => {
        geo.setAttribute('color', new THREE.BufferAttribute(arr, 3));
        mat.vertexColors = true;
        mat.color.set(0xffffff);
      };

      if (this.colorMode === 'depth') {
        const [lo, hi] = this.depthRange;
        const arr = new Float32Array(pos.count * 3);
        for (let i = 0; i < pos.count; i++) {
          const [r, g, b] = turbo((-(pos.getZ(i) + this.origin.z) - lo) / (hi - lo));
          arr[i * 3] = r;
          arr[i * 3 + 1] = g;
          arr[i * 3 + 2] = b;
        }
        setColors(srgbToLinear(arr));
      } else if (this.colorMode === 'normal' && obj === this.mesh) {
        const n = geo.getAttribute('normal');
        const arr = new Float32Array(pos.count * 3);
        for (let i = 0; i < pos.count; i++) {
          arr[i * 3] = n.getX(i) * 0.5 + 0.5;
          arr[i * 3 + 1] = n.getY(i) * 0.5 + 0.5;
          arr[i * 3 + 2] = n.getZ(i) * 0.5 + 0.5;
        }
        setColors(srgbToLinear(arr));
      } else if (this.colorMode === 'solid' || !original) {
        if (geo.getAttribute('color')) geo.deleteAttribute('color');
        mat.vertexColors = false;
        mat.color.set(0xb8c4cc);
      } else {
        setColors(new Float32Array(original)); // original photographic colours
      }
      mat.needsUpdate = true;
    }
  }

  depthLegend(): { minMm: number; maxMm: number } {
    return { minMm: this.depthRange[0], maxMm: this.depthRange[1] };
  }

  /* ---------------------------------------------------------------- camera */

  private lastView: ViewPreset = 'front';

  setView(preset: ViewPreset) {
    this.lastView = preset;
    const c = this.box.getCenter(new THREE.Vector3());
    // Distance at which the whole model fits both the vertical and the (aspect-dependent) horizontal field of view.
    const size = this.box.getSize(new THREE.Vector3());
    const t = Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2));
    const [w, h] = preset === 'top' ? [size.x, size.z] : preset === 'left' ? [size.z, size.y] : [size.x, size.y];
    const fit = Math.max(h / 2 / t, w / 2 / (t * this.camera.aspect));
    const d = preset === 'iso' ? this.diag * 1.05 : Math.max(fit * 1.12, this.diag * 0.35);
    const dir = {
      front: new THREE.Vector3(0, 0, 1),
      top: new THREE.Vector3(0, 1, 0.001),
      left: new THREE.Vector3(-1, 0, 0),
      iso: new THREE.Vector3(0.7, 0.55, 0.9),
    }[preset];
    this.camera.up.set(0, preset === 'top' ? 0 : 1, preset === 'top' ? -1 : 0);
    this.camera.position.copy(c).add(dir.normalize().multiplyScalar(d));
    this.controls.target.copy(c);
    this.controls.update();
    this.dirty = true;
  }

  focusOn(center: [number, number, number]) {
    const t = new THREE.Vector3(...center).sub(this.origin);
    const offset = this.camera.position.clone().sub(this.controls.target);
    this.controls.target.copy(t);
    this.camera.position.copy(t).add(offset.multiplyScalar(0.55));
    this.controls.update();
    this.dirty = true;
  }

  /* ---------------------------------------------------------------- markers (findings) */

  setMarkers(markers: Marker[], selectedId: string | null) {
    for (const o of this.markerSprites.values()) this.overlay.remove(o);
    this.markerSprites.clear();
    for (const m of markers) {
      const sel = m.id === selectedId;
      const r = this.diag * (sel ? 0.03 : 0.02);
      const ring = new THREE.Mesh(
        new THREE.RingGeometry(r * 0.78, r, 40),
        new THREE.MeshBasicMaterial({ color: sel ? 0xff6a3d : 0xffc247, side: THREE.DoubleSide, depthTest: false, transparent: true, opacity: 0.95 }),
      );
      ring.position.set(m.center[0], m.center[1], m.center[2]).sub(this.origin);
      ring.renderOrder = 10;
      this.overlay.add(ring);
      this.markerSprites.set(m.id, ring);
    }
    this.dirty = true;
  }

  /* ---------------------------------------------------------------- measuring */

  setMeasureMode(on: boolean) {
    this.measuring = on;
    this.pending = null;
    this.renderer.domElement.style.cursor = on ? 'crosshair' : 'grab';
  }

  clearMeasurements() {
    this.measurements = [];
    this.pending = null;
    for (const o of [...this.overlay.children]) if (o.userData.measure) this.overlay.remove(o);
    this.events.onMeasurements?.([]);
    this.dirty = true;
  }

  private pick(ev: PointerEvent | MouseEvent): THREE.Vector3 | null {
    const rect = this.renderer.domElement.getBoundingClientRect();
    let x = (ev.clientX - rect.left) / rect.width;
    const y = (ev.clientY - rect.top) / rect.height;
    // In split view the right half shows the mesh, the left half the point cloud.
    let useMesh = this.mode !== 'points';
    if (this.layout === 'split') {
      useMesh = x >= 0.5;
      x = (x % 0.5) * 2;
    }
    this.ray.setFromCamera(new THREE.Vector2(x * 2 - 1, -(y * 2 - 1)), this.camera);
    this.ray.params.Points = { threshold: this.diag / 500 };
    const target = useMesh && this.mesh ? this.mesh : this.points || this.mesh;
    if (!target) return null;
    this.ray.layers.set(target === this.mesh ? L_MESH : L_POINTS);
    const hits = this.ray.intersectObject(target, false);
    return hits.length ? hits[0].point.clone() : null;
  }

  private downAt = { x: 0, y: 0 };
  private onPointerDown = (ev: PointerEvent) => {
    this.downAt = { x: ev.clientX, y: ev.clientY };
    const up = (e: PointerEvent) => {
      window.removeEventListener('pointerup', up);
      if (!this.measuring || Math.hypot(e.clientX - this.downAt.x, e.clientY - this.downAt.y) > 4) return;
      const p = this.pick(e);
      if (p) this.addMeasurePoint(p);
    };
    window.addEventListener('pointerup', up);
  };

  private lastHover = 0;
  private onPointerMove = (ev: PointerEvent) => {
    if (!this.events.onHover || ev.buttons) return; // skip while orbiting
    const now = performance.now();
    if (now - this.lastHover < 120) return; // raycasting a large mesh is costly: throttle
    this.lastHover = now;
    const p = this.pick(ev);
    this.events.onHover(p ? [p.x + this.origin.x, p.y + this.origin.y, p.z + this.origin.z] : null);
  };

  private onDoubleClick = (ev: MouseEvent) => {
    const p = this.pick(ev);
    if (p) {
      this.controls.target.copy(p);
      this.controls.update();
      this.dirty = true;
    }
  };

  private dot(p: THREE.Vector3, color: number) {
    const s = new THREE.Mesh(new THREE.SphereGeometry(this.diag * 0.006, 16, 12), new THREE.MeshBasicMaterial({ color, depthTest: false }));
    s.position.copy(p);
    s.renderOrder = 11;
    s.userData.measure = true;
    this.overlay.add(s);
  }

  private addMeasurePoint(p: THREE.Vector3) {
    if (!this.pending) {
      this.pending = p;
      this.dot(p, 0xffc247);
    } else {
      const a = this.pending;
      this.pending = null;
      this.dot(p, 0xffc247);
      const line = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([a, p]),
        new THREE.LineBasicMaterial({ color: 0xffc247, depthTest: false }),
      );
      line.renderOrder = 11;
      line.userData.measure = true;
      this.overlay.add(line);
      const d = p.clone().sub(a);
      this.measurements.push({
        id: this.measureSeq++,
        a: [a.x + this.origin.x, a.y + this.origin.y, a.z + this.origin.z],
        b: [p.x + this.origin.x, p.y + this.origin.y, p.z + this.origin.z],
        distanceMm: d.length(),
        dxyz: [Math.abs(d.x), Math.abs(d.y), Math.abs(d.z)],
      });
      this.events.onMeasurements?.([...this.measurements]);
    }
    this.dirty = true;
  }

  /* ---------------------------------------------------------------- output */

  screenshot(): string {
    this.renderFrame();
    return this.renderer.domElement.toDataURL('image/png');
  }

  private resize() {
    const w = this.container.clientWidth || 1;
    const h = this.container.clientHeight || 1;
    this.renderer.setSize(w, h, false);
    this.renderer.domElement.style.width = '100%';
    this.renderer.domElement.style.height = '100%';
    this.camera.aspect = (this.layout === 'split' ? w / 2 : w) / h;
    this.camera.updateProjectionMatrix();
    this.dirty = true;
  }

  private renderFrame() {
    // three.js setViewport/setScissor take CSS pixels and multiply by the renderer's pixel ratio
    // themselves. Passing device pixels here doubled the image on Retina (ratio 2) screens and
    // pushed part of the model outside the canvas.
    const size = this.renderer.getSize(new THREE.Vector2());
    const W = size.x;
    const H = size.y;
    const bg = this.scene.background as THREE.Color;
    this.renderer.setScissorTest(true);
    this.renderer.setViewport(0, 0, W, H);
    this.renderer.setScissor(0, 0, W, H);
    this.renderer.setClearColor(bg, 1);
    this.renderer.clear();

    const draw = (x: number, w: number, layer: number) => {
      this.renderer.setViewport(x, 0, w, H);
      this.renderer.setScissor(x, 0, w, H);
      this.camera.layers.set(0);
      this.camera.layers.enable(layer);
      this.camera.layers.enable(0);
      this.renderer.render(this.scene, this.camera);
    };

    if (this.layout === 'split') {
      draw(0, W / 2, L_POINTS);
      draw(W / 2, W / 2, L_MESH);
    } else {
      this.renderer.setViewport(0, 0, W, H);
      this.renderer.setScissor(0, 0, W, H);
      this.camera.layers.enableAll();
      this.renderer.render(this.scene, this.camera);
    }
    this.renderer.setScissorTest(false);
  }

  private loop = () => {
    if (this.disposed) return;
    this.raf = requestAnimationFrame(this.loop);
    const moved = this.controls.update();
    if (this.dirty || moved || this.autoRotate) {
      this.renderFrame();
      this.dirty = false;
    }
  };

  dispose() {
    this.disposed = true;
    cancelAnimationFrame(this.raf);
    this.ro.disconnect();
    const el = this.renderer.domElement;
    el.removeEventListener('pointerdown', this.onPointerDown);
    el.removeEventListener('pointermove', this.onPointerMove);
    el.removeEventListener('dblclick', this.onDoubleClick);
    this.clearModel();
    this.controls.dispose();
    this.renderer.dispose();
    if (el.parentElement === this.container) this.container.removeChild(el);
  }
}
