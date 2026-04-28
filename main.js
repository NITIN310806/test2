import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';

// =========================================================
// SHADER SOURCES
// =========================================================
const DISK_VERT = `
varying vec2 vUv;
varying vec3 vPos;
void main() {
    vUv = uv;
    vPos = position;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const DISK_FRAG = `
uniform float time;
uniform float diskEnabled;
uniform float viewMode; // 0=realistic 1=wireframe 2=xray
varying vec2 vUv;
varying vec3 vPos;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
    vec2 i = floor(p); vec2 f = fract(p);
    f = f*f*(3.0-2.0*f);
    return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+vec2(1,1)),f.x),f.y);
}
float fbm(vec2 p) {
    float v=0.0; float a=0.5;
    mat2 rot=mat2(cos(0.5),sin(0.5),-sin(0.5),cos(0.5));
    for(int i=0;i<6;i++){v+=a*noise(p);p=rot*p*2.0+vec2(100.0);a*=0.5;}
    return v;
}

void main() {
    if(diskEnabled<0.5) discard;
    float r = length(vPos.xz);
    float inner = 5.6, outer = 40.0;
    if(r<inner||r>outer) discard;

    // X-Ray mode: simple semi-transparent blue
    if(viewMode > 1.5) {
        float t2 = (r-inner)/(outer-inner);
        float alpha = smoothstep(outer,outer-10.0,r)*smoothstep(inner,inner+3.5,r)*(0.5-t2*0.3);
        gl_FragColor = vec4(0.2, 0.6, 1.0, alpha * 0.55);
        return;
    }

    float angle = atan(vPos.z, vPos.x);
    float swirl = angle - time*1.6/(r*0.12);

    float n1 = fbm(vec2(r*0.07, swirl*1.4+time*0.25));
    float n2 = fbm(vec2(r*0.18-time*0.08, swirl*2.8));
    float n3 = noise(vec2(r*0.45+time*0.04, swirl*7.0));
    float n = n1*0.5+n2*0.3+n3*0.2;

    float t = (r-inner)/(outer-inner);
    vec3 c1 = vec3(1.0,0.97,0.82);
    vec3 c2 = vec3(1.0,0.62,0.08);
    vec3 c3 = vec3(0.85,0.18,0.02);
    vec3 c4 = vec3(0.18,0.02,0.0);
    vec3 col = mix(mix(c1,c2,smoothstep(0.0,0.2,t)),mix(c3,c4,smoothstep(0.0,1.0,(t-0.2)/0.8)),smoothstep(0.2,0.21,t));

    float brightness = 5.0*exp(-t*2.4)*(0.4+0.9*n)+0.25*(1.0-t)*n2;
    float yFade = pow(max(0.0,1.0-abs(vPos.y)/1.8), 0.4);
    float alpha = smoothstep(outer,outer-10.0,r)*smoothstep(inner,inner+3.5,r)*yFade*(0.55+0.55*n);

    gl_FragColor = vec4(col*brightness, clamp(alpha,0.0,1.0));
}
`;

const LENSING_VERT = `
varying vec2 vUv;
void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }
`;

const LENSING_FRAG = `
uniform sampler2D tDiffuse;
uniform vec2 blackHolePos;
uniform float strength;
uniform float enabled;
varying vec2 vUv;

void main() {
    if(enabled < 0.5) { gl_FragColor = texture2D(tDiffuse, vUv); return; }
    vec2 uv = vUv;
    vec2 delta = uv - blackHolePos;
    float dist = length(delta);
    float lensR = 0.22;
    if(dist < lensR && dist > 0.001) {
        float factor = strength * 0.035 / (dist*dist);
        factor = min(factor, 0.12);
        uv += -normalize(delta) * factor * (lensR-dist)/lensR;
    }
    gl_FragColor = texture2D(tDiffuse, clamp(uv, 0.001, 0.999));
}
`;

// =========================================================
// SCENE SETUP
// =========================================================
let scene, camera, renderer, controls, composer;
let blackHoleGroup, diskMesh, particleSystem, starField;
let lensingPass, bloomPass;
let clock = new THREE.Clock();

// Track all materials so we can switch view modes on them
let allMaterials = [];
// Store originals for restoring from wireframe/xray
let materialOriginals = new Map();

// State
const state = {
    rotateSpeed: 0.5,
    scale: 1.0,
    translateX: 0,
    timeSpeed: 1.0,
    diskEnabled: true,
    lensingEnabled: true,
    starFieldEnabled: true,
    particlesEnabled: true,
    viewMode: 'realistic',  // 'realistic' | 'wireframe' | 'xray'
    autoRotate: false,
    highlightMode: null,    // null | 'disk' | 'horizon' | 'singularity'
};

function init() {
    scene = new THREE.Scene();
    scene.background = new THREE.Color(0x05070d);

    camera = new THREE.PerspectiveCamera(55, window.innerWidth / window.innerHeight, 0.1, 50000);
    camera.position.set(0, 45, 165);

    const canvas = document.getElementById('bhCanvas');
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.2;

    controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.minDistance = 20;
    controls.maxDistance = 800;
    controls.autoRotate = false;

    // Postprocessing
    composer = new EffectComposer(renderer);
    composer.addPass(new RenderPass(scene, camera));

    bloomPass = new UnrealBloomPass(
        new THREE.Vector2(window.innerWidth, window.innerHeight),
        1.8, 0.45, 0.6
    );
    composer.addPass(bloomPass);

    lensingPass = new ShaderPass({
        uniforms: {
            tDiffuse: { value: null },
            blackHolePos: { value: new THREE.Vector2(0.5, 0.5) },
            strength: { value: 1.0 },
            enabled: { value: 1.0 }
        },
        vertexShader: LENSING_VERT,
        fragmentShader: LENSING_FRAG
    });
    composer.addPass(lensingPass);

    createStarField();
    createBlackHole();
    createParticles();

    scene.add(new THREE.AmbientLight(0x0a0814, 0.5));

    setupUI();
    window.addEventListener('resize', onResize);
    animate();
}

// =========================================================
// STAR FIELD
// =========================================================
function createStarField() {
    const count = 20000;
    const geo = new THREE.BufferGeometry();
    const positions = new Float32Array(count * 3);
    const colors = new Float32Array(count * 3);
    const sizes = new Float32Array(count);

    for (let i = 0; i < count; i++) {
        const r = 4000 + Math.random() * 12000;
        const theta = Math.random() * Math.PI * 2;
        const phi = Math.acos(2 * Math.random() - 1);
        positions[i*3]   = r * Math.sin(phi) * Math.cos(theta);
        positions[i*3+1] = r * Math.sin(phi) * Math.sin(theta);
        positions[i*3+2] = r * Math.cos(phi);
        const temp = Math.random();
        const col = new THREE.Color();
        if (temp < 0.2) col.setRGB(0.7, 0.8, 1.0);
        else if (temp < 0.5) col.setRGB(1.0, 1.0, 0.95);
        else if (temp < 0.8) col.setRGB(1.0, 0.9, 0.7);
        else col.setRGB(1.0, 0.6, 0.4);
        colors[i*3] = col.r; colors[i*3+1] = col.g; colors[i*3+2] = col.b;
        sizes[i] = 1.5 + Math.random() * 3.0;
    }

    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geo.setAttribute('color',    new THREE.BufferAttribute(colors, 3));
    geo.setAttribute('size',     new THREE.BufferAttribute(sizes, 1));

    const mat = new THREE.ShaderMaterial({
        uniforms: { enabled: { value: 1.0 } },
        vertexShader: `
            attribute float size; varying vec3 vColor; uniform float enabled;
            void main() {
                vColor = color;
                vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
                gl_PointSize = size * (300.0 / -mvPos.z);
                gl_Position = projectionMatrix * mvPos;
            }
        `,
        fragmentShader: `
            varying vec3 vColor; uniform float enabled;
            void main() {
                if(enabled < 0.5) discard;
                float d = length(gl_PointCoord - vec2(0.5));
                if(d > 0.5) discard;
                float intensity = pow(1.0 - d*2.0, 1.5);
                gl_FragColor = vec4(vColor * intensity, intensity);
            }
        `,
        vertexColors: true, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending
    });

    starField = new THREE.Points(geo, mat);
    scene.add(starField);
}

// =========================================================
// BLACK HOLE
// =========================================================
function createBlackHole() {
    blackHoleGroup = new THREE.Group();

    // ── Event Horizon (opaque black sphere) ──────────────
    const ehMat = new THREE.MeshBasicMaterial({ color: 0x000000 });
    const eventHorizon = new THREE.Mesh(new THREE.SphereGeometry(5.5, 128, 128), ehMat);
    eventHorizon.userData.part = 'horizon';
    blackHoleGroup.add(eventHorizon);
    allMaterials.push({ mesh: eventHorizon, mat: ehMat, type: 'solid' });

    // ── Photon sphere rim glow ────────────────────────────
    const photonMat = new THREE.ShaderMaterial({
        uniforms: { time: { value: 0 } },
        vertexShader: `
            varying vec3 vNormal; varying vec3 vViewDir;
            void main() {
                vNormal = normalize(normalMatrix * normal);
                vViewDir = normalize(cameraPosition - (modelMatrix * vec4(position,1.0)).xyz);
                gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0);
            }
        `,
        fragmentShader: `
            varying vec3 vNormal; varying vec3 vViewDir; uniform float time;
            void main() {
                float rim = pow(1.0 - max(0.0, dot(vNormal, vViewDir)), 3.0);
                vec3 col = mix(vec3(0.55,0.3,1.0), vec3(1.0,0.6,0.1), rim * 0.5);
                gl_FragColor = vec4(col * rim * 2.5, rim * 0.9);
            }
        `,
        transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.FrontSide
    });
    const photonSphere = new THREE.Mesh(new THREE.SphereGeometry(5.8, 128, 128), photonMat);
    photonSphere.userData.part = 'horizon';
    blackHoleGroup.add(photonSphere);
    allMaterials.push({ mesh: photonSphere, mat: photonMat, type: 'shader' });

    // ── Outer glow ────────────────────────────────────────
    const glowMat = new THREE.ShaderMaterial({
        vertexShader: `varying vec3 vNormal; varying vec3 vView;
            void main() { vNormal=normalize(normalMatrix*normal); vView=normalize(cameraPosition-(modelMatrix*vec4(position,1.0)).xyz); gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0); }`,
        fragmentShader: `varying vec3 vNormal; varying vec3 vView;
            void main() { float r=pow(1.0-max(0.0,dot(vNormal,vView)),2.5); gl_FragColor=vec4(vec3(0.7,0.25,0.0)*r*3.0,r*0.6); }`,
        transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.BackSide
    });
    const glowSphere = new THREE.Mesh(new THREE.SphereGeometry(12.0, 64, 64), glowMat);
    blackHoleGroup.add(glowSphere);
    allMaterials.push({ mesh: glowSphere, mat: glowMat, type: 'shader' });

    // ── Singularity indicator (tiny glowing core) ─────────
    const singMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    const singularity = new THREE.Mesh(new THREE.SphereGeometry(0.8, 32, 32), singMat);
    singularity.userData.part = 'singularity';
    blackHoleGroup.add(singularity);
    allMaterials.push({ mesh: singularity, mat: singMat, type: 'solid' });

    // ── Main Accretion Disk ───────────────────────────────
    const diskMatUniforms = {
        time:        { value: 0 },
        diskEnabled: { value: 1.0 },
        viewMode:    { value: 0.0 }
    };
    const diskMat = new THREE.ShaderMaterial({
        uniforms: diskMatUniforms,
        vertexShader: DISK_VERT,
        fragmentShader: DISK_FRAG,
        transparent: true, side: THREE.DoubleSide, depthWrite: false, blending: THREE.AdditiveBlending
    });

    diskMesh = new THREE.Mesh(new THREE.RingGeometry(5.6, 40, 512, 2), diskMat);
    diskMesh.rotation.x = Math.PI / 2;
    diskMesh.userData.part = 'disk';
    blackHoleGroup.add(diskMesh);
    allMaterials.push({ mesh: diskMesh, mat: diskMat, type: 'disk' });

    // ── Lensed arcs (disk material shared uniforms) ───────
    function makeArc(inner, outer, posY, scaleY) {
        const mat = new THREE.ShaderMaterial({
            uniforms: { time: diskMatUniforms.time, diskEnabled: diskMatUniforms.diskEnabled, viewMode: diskMatUniforms.viewMode },
            vertexShader: DISK_VERT, fragmentShader: DISK_FRAG,
            transparent: true, side: THREE.DoubleSide, depthWrite: false, blending: THREE.AdditiveBlending
        });
        const mesh = new THREE.Mesh(new THREE.RingGeometry(inner, outer, 512, 1), mat);
        mesh.rotation.x = Math.PI / 2;
        mesh.position.y = posY;
        mesh.scale.set(1.0, scaleY, 1.0);
        mesh.userData.part = 'disk';
        blackHoleGroup.add(mesh);
        allMaterials.push({ mesh, mat, type: 'disk' });
        return mat;
    }

    makeArc(5.8, 28, 3.5, 0.18);
    makeArc(5.8, 28, -3.5, 0.18);
    makeArc(5.6, 22, 6.0, 0.08);

    scene.add(blackHoleGroup);
}

// =========================================================
// PARTICLES
// =========================================================
function createParticles() {
    const count = 3000;
    const geo = new THREE.BufferGeometry();
    const positions = new Float32Array(count * 3);
    const phases    = new Float32Array(count);
    const radii     = new Float32Array(count);
    const velocities = new Float32Array(count * 3);

    for (let i = 0; i < count; i++) {
        const angle = Math.random() * Math.PI * 2;
        const r = 8 + Math.random() * 38;
        positions[i*3]   = Math.cos(angle) * r;
        positions[i*3+1] = (Math.random() - 0.5) * 4.0;
        positions[i*3+2] = Math.sin(angle) * r;
        radii[i]  = r;
        phases[i] = angle;
        velocities[i*3] = -(Math.random() + 0.3) / r;
    }

    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geo.setAttribute('aPhase',   new THREE.BufferAttribute(phases, 1));
    geo.setAttribute('aRadius',  new THREE.BufferAttribute(radii, 1));
    geo.setAttribute('aVel',     new THREE.BufferAttribute(velocities, 3));

    const mat = new THREE.ShaderMaterial({
        uniforms: { time: { value: 0 }, enabled: { value: 1.0 }, timeSpeed: { value: 1.0 } },
        vertexShader: `
            attribute float aPhase; attribute float aRadius; attribute vec3 aVel;
            uniform float time; uniform float enabled; uniform float timeSpeed;
            varying float vAlpha; varying vec3 vColor;
            void main() {
                if(enabled < 0.5) { gl_Position = vec4(9999.0); gl_PointSize = 0.0; return; }
                float angle = aPhase - time * timeSpeed * 0.8 / aRadius;
                float radius = max(aRadius - time * timeSpeed * 0.015, 0.5);
                vec3 pos = vec3(cos(angle)*radius, position.y, sin(angle)*radius);
                float t = 1.0 - radius/46.0;
                vAlpha = t * 0.85;
                vColor = mix(vec3(1.0,0.7,0.2), vec3(1.0,0.3,0.0), t);
                vec4 mvPos = modelViewMatrix * vec4(pos, 1.0);
                gl_PointSize = (2.0 + t * 2.5) * (200.0 / -mvPos.z);
                gl_Position = projectionMatrix * mvPos;
            }
        `,
        fragmentShader: `
            varying float vAlpha; varying vec3 vColor;
            void main() {
                float d = length(gl_PointCoord - vec2(0.5));
                if(d > 0.5) discard;
                float i = pow(1.0 - d*2.0, 2.0);
                gl_FragColor = vec4(vColor * 2.0, i * vAlpha);
            }
        `,
        transparent: true, depthWrite: false, blending: THREE.AdditiveBlending
    });

    particleSystem = new THREE.Points(geo, mat);
    scene.add(particleSystem);
}

// =========================================================
// VIEW MODE — apply rendering changes across all meshes
// =========================================================
function applyViewMode(mode) {
    state.viewMode = mode;

    // viewMode float for disk shaders: 0=realistic, 1=wireframe, 2=xray
    const vmf = mode === 'realistic' ? 0.0 : mode === 'wireframe' ? 1.0 : 2.0;

    blackHoleGroup.traverse(child => {
        if (!child.isMesh) return;

        const part = child.userData.part;

        if (mode === 'realistic') {
            // ── Restore original materials ──────────────────
            if (materialOriginals.has(child)) {
                child.material = materialOriginals.get(child);
                child.material.wireframe = false;
            }
        } else if (mode === 'wireframe') {
            // ── Save original, switch to wireframe ──────────
            if (!materialOriginals.has(child)) {
                materialOriginals.set(child, child.material);
            }
            const col = part === 'disk' ? 0xf97316
                      : part === 'horizon' ? 0x8b5cf6
                      : part === 'singularity' ? 0xffffff
                      : 0x00d4ff;
            const wfMat = new THREE.MeshBasicMaterial({
                color: col,
                wireframe: true,
                transparent: true,
                opacity: 0.85,
            });
            child.material = wfMat;
        } else if (mode === 'xray') {
            // ── Save original, switch to x-ray transparent ──
            if (!materialOriginals.has(child)) {
                materialOriginals.set(child, child.material);
            }
            const col = part === 'disk' ? new THREE.Color(0.2, 0.6, 1.0)
                      : part === 'horizon' ? new THREE.Color(0.5, 0.3, 1.0)
                      : part === 'singularity' ? new THREE.Color(1.0, 1.0, 1.0)
                      : new THREE.Color(0.1, 0.5, 0.9);
            const xrMat = new THREE.MeshBasicMaterial({
                color: col,
                transparent: true,
                opacity: part === 'disk' ? 0.25 : part === 'singularity' ? 0.9 : 0.15,
                side: THREE.DoubleSide,
                depthWrite: false,
                blending: THREE.AdditiveBlending,
            });
            child.material = xrMat;
        }
    });

    // Update disk shader viewMode uniform (still used for RingGeometry arcs in realistic mode)
    // In wireframe/xray we replaced materials so this only matters for realistic
    blackHoleGroup.traverse(child => {
        if (child.isMesh && child.material?.uniforms?.viewMode !== undefined) {
            child.material.uniforms.viewMode.value = vmf;
        }
    });

    // Bloom: reduce bloom in wireframe/xray for clarity
    if (bloomPass) {
        bloomPass.strength = mode === 'realistic' ? 1.8 : 0.5;
    }
}

// =========================================================
// HIGHLIGHT PART (hover on structure list)
// =========================================================
function highlightPart(part) {
    state.highlightMode = part;

    blackHoleGroup.traverse(child => {
        if (!child.isMesh) return;
        const p = child.userData.part;
        if (!part) {
            // Remove highlight tint — reset emissive if possible
            if (child.material?.emissive !== undefined) {
                child.material.emissive.setHex(0x000000);
                child.material.emissiveIntensity = 0;
            }
            child.material.opacity !== undefined && (child.material.opacity = child.material._baseOpacity ?? child.material.opacity);
            return;
        }
        if (p === part) {
            if (child.material?.emissive !== undefined) {
                const hcol = part === 'disk' ? 0xff6600
                           : part === 'horizon' ? 0xaa44ff
                           : 0xffffff;
                child.material.emissive.setHex(hcol);
                child.material.emissiveIntensity = 1.2;
            }
        } else {
            if (child.material?.emissive !== undefined) {
                child.material.emissive.setHex(0x000000);
                child.material.emissiveIntensity = 0;
            }
        }
    });

    // Visual pulse: scale singularity when highlighted
    const singMesh = blackHoleGroup.children.find(c => c.userData.part === 'singularity');
    if (singMesh) {
        singMesh.scale.setScalar(part === 'singularity' ? 3.5 : 1.0);
    }

    // Disk opacity boost
    blackHoleGroup.traverse(child => {
        if (!child.isMesh) return;
        if (child.userData.part === 'disk' && child.material?.uniforms) {
            // Boost brightness visually by tweaking diskEnabled to a higher value
            child.material.uniforms.diskEnabled.value = (!part || part === 'disk') ? 1.0 : 0.35;
        }
        if (child.userData.part === 'horizon') {
            const fade = (!part || part === 'horizon') ? 1.0 : 0.3;
            if (child.material?.uniforms) {
                // photon shader — no direct opacity, skip
            } else if (child.material?.opacity !== undefined && child.material?.transparent) {
                child.material.opacity = fade;
            }
        }
    });
}

// =========================================================
// UI SETUP
// =========================================================
function setupUI() {
    // ── Sliders ──────────────────────────────────────────
    const rotateSlider    = document.getElementById('rotateSlider');
    const scaleSlider     = document.getElementById('scaleSlider');
    const translateSlider = document.getElementById('translateSlider');
    const timeSlider      = document.getElementById('timeSlider');
    const rotateValue     = document.getElementById('rotateValue');
    const scaleValue      = document.getElementById('scaleValue');
    const translateValue  = document.getElementById('translateValue');
    const timeValue       = document.getElementById('timeValue');

    rotateSlider?.addEventListener('input', e => {
        state.rotateSpeed = parseFloat(e.target.value);
        if (rotateValue) rotateValue.textContent = parseFloat(e.target.value).toFixed(2);
        updateSliderFill(rotateSlider);
    });

    scaleSlider?.addEventListener('input', e => {
        state.scale = parseFloat(e.target.value);
        if (blackHoleGroup) blackHoleGroup.scale.setScalar(state.scale);
        if (scaleValue) scaleValue.textContent = state.scale.toFixed(1) + '×';
        updateSliderFill(scaleSlider);
    });

    translateSlider?.addEventListener('input', e => {
        state.translateX = parseFloat(e.target.value);
        if (blackHoleGroup) blackHoleGroup.position.x = state.translateX;
        if (translateValue) translateValue.textContent = state.translateX.toFixed(0);
        updateSliderFill(translateSlider);
    });

    timeSlider?.addEventListener('input', e => {
        state.timeSpeed = parseFloat(e.target.value);
        if (timeValue) timeValue.textContent = state.timeSpeed.toFixed(1) + '×';
        if (particleSystem) particleSystem.material.uniforms.timeSpeed.value = state.timeSpeed;
        updateSliderFill(timeSlider);
    });

    // Initialise all slider fills
    [rotateSlider, scaleSlider, translateSlider, timeSlider].forEach(s => s && updateSliderFill(s));

    // ── Effect Toggles ───────────────────────────────────
    setupToggle('diskToggle', val => {
        state.diskEnabled = val;
        blackHoleGroup?.traverse(c => {
            if (c.isMesh && c.material?.uniforms?.diskEnabled !== undefined)
                c.material.uniforms.diskEnabled.value = val ? 1.0 : 0.0;
        });
    });

    setupToggle('lensingToggle', val => {
        state.lensingEnabled = val;
        if (lensingPass) lensingPass.uniforms.enabled.value = val ? 1.0 : 0.0;
    });

    setupToggle('starFieldToggle', val => {
        state.starFieldEnabled = val;
        if (starField) starField.material.uniforms.enabled.value = val ? 1.0 : 0.0;
    });

    setupToggle('particlesToggle', val => {
        state.particlesEnabled = val;
        if (particleSystem) particleSystem.material.uniforms.enabled.value = val ? 1.0 : 0.0;
    });

    // ── Reset ─────────────────────────────────────────────
    document.getElementById('resetBtn')?.addEventListener('click', () => {
        if (blackHoleGroup) {
            blackHoleGroup.position.set(0, 0, 0);
            blackHoleGroup.scale.setScalar(1);
        }
        controls.reset();
        if (rotateSlider)    { rotateSlider.value    = 0.5;  updateSliderFill(rotateSlider); }
        if (scaleSlider)     { scaleSlider.value      = 1.0;  updateSliderFill(scaleSlider); }
        if (translateSlider) { translateSlider.value  = 0;    updateSliderFill(translateSlider); }
        if (timeSlider)      { timeSlider.value        = 1.0;  updateSliderFill(timeSlider); }
        if (rotateValue)    rotateValue.textContent    = '0.50';
        if (scaleValue)     scaleValue.textContent     = '1.0×';
        if (translateValue) translateValue.textContent = '0';
        if (timeValue)      timeValue.textContent      = '1.0×';
        state.scale = 1.0; state.rotateSpeed = 0.5; state.translateX = 0; state.timeSpeed = 1.0;
        if (particleSystem) particleSystem.material.uniforms.timeSpeed.value = 1.0;
    });

    // ── View Mode ─────────────────────────────────────────
    document.querySelectorAll('.view-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('.view-btn').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            applyViewMode(btn.dataset.mode);
        });
    });

    // ── Bottom Toolbar ────────────────────────────────────
    document.querySelectorAll('.tool-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('.tool-btn').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            const tool = btn.dataset.tool;
            if (tool === 'autorotate') {
                state.autoRotate = !state.autoRotate;
                controls.autoRotate = state.autoRotate;
                btn.classList.toggle('active', state.autoRotate);
            }
        });
    });

    // ── Nav Tabs ──────────────────────────────────────────
    document.querySelectorAll('.nav-tab').forEach(tab => {
        tab.addEventListener('click', () => {
            document.querySelectorAll('.nav-tab').forEach(t => t.classList.remove('active'));
            tab.classList.add('active');
            const isGuide = tab.dataset.tab === 'guide';
            const guidePage   = document.getElementById('guidePage');
            const leftPanel   = document.getElementById('leftPanel');
            const rightPanel  = document.getElementById('rightPanel');
            const bottomBar   = document.getElementById('bottomToolbar');
            const statusBar   = document.querySelector('.status-bar');

            if (isGuide) {
                guidePage?.classList.remove('hidden');
                leftPanel?.classList.add('hidden');
                rightPanel?.classList.add('hidden');
                bottomBar?.classList.add('hidden');
                statusBar?.classList.add('hidden');
            } else {
                guidePage?.classList.add('hidden');
                leftPanel?.classList.remove('hidden');
                rightPanel?.classList.remove('hidden');
                bottomBar?.classList.remove('hidden');
                statusBar?.classList.remove('hidden');
            }
        });
    });

    // ── Structure hover highlight ─────────────────────────
    document.querySelectorAll('.structure-item').forEach(item => {
        item.addEventListener('mouseenter', () => {
            highlightPart(item.dataset.highlight);
            item.classList.add('hovered');
        });
        item.addEventListener('mouseleave', () => {
            highlightPart(null);
            item.classList.remove('hovered');
        });
    });

    // ── Fullscreen ────────────────────────────────────────
    document.getElementById('fullscreenBtn')?.addEventListener('click', () => {
        if (!document.fullscreenElement) document.documentElement.requestFullscreen();
        else document.exitFullscreen();
    });

    animateStats();
}

function setupToggle(id, callback) {
    const el = document.getElementById(id);
    if (!el) return;
    el.addEventListener('change', () => callback(el.checked));
}

// Keep slider fill percentage up to date
function updateSliderFill(slider) {
    const min = parseFloat(slider.min);
    const max = parseFloat(slider.max);
    const val = parseFloat(slider.value);
    const pct = ((val - min) / (max - min)) * 100;
    slider.style.background = `linear-gradient(90deg, var(--accent) ${pct}%, rgba(255,255,255,0.08) ${pct}%)`;
}

function animateStats() {
    let t = 0;
    setInterval(() => {
        t += 0.01;
        const velEl  = document.getElementById('stat-velocity');
        const distEl = document.getElementById('stat-distance');
        const massEl = document.getElementById('stat-mass');
        const tempEl = document.getElementById('stat-temperature');
        if (velEl)  velEl.textContent  = (0.52 + Math.sin(t*0.7)*0.03).toFixed(2) + 'c';
        if (distEl) distEl.textContent = (245.3 + Math.sin(t*0.4)*2.1).toFixed(1) + ' M KM';
        if (massEl) massEl.textContent = (8.91  + Math.sin(t*0.3)*0.05).toFixed(2) + ' M☉';
        if (tempEl) tempEl.textContent = Math.round(10000 + Math.sin(t*0.5)*300).toLocaleString() + ' K';
    }, 100);
}

// =========================================================
// ANIMATION LOOP
// =========================================================
function animate() {
    requestAnimationFrame(animate);
    const elapsed = clock.getElapsedTime();
    const t = elapsed * state.timeSpeed;

    if (blackHoleGroup) {
        // Apply rotation from slider — multiply speed so visible change is obvious
        blackHoleGroup.rotation.y += 0.005 * state.rotateSpeed;

        // Update disk shader time on whichever children still have the original disk shader
        blackHoleGroup.traverse(child => {
            if (child.isMesh && child.material?.uniforms?.time !== undefined) {
                child.material.uniforms.time.value = t;
            }
        });
    }

    if (particleSystem) {
        particleSystem.material.uniforms.time.value = t;
    }

    if (lensingPass && blackHoleGroup) {
        const pos = new THREE.Vector3();
        blackHoleGroup.getWorldPosition(pos);
        pos.project(camera);
        lensingPass.uniforms.blackHolePos.value.set((pos.x+1)/2, (pos.y+1)/2);
    }

    controls.update();
    composer.render();
}

function onResize() {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
    composer.setSize(window.innerWidth, window.innerHeight);
}

window.addEventListener('DOMContentLoaded', init);
