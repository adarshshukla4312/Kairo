import { type MutableRefObject, useEffect, useRef, useState } from "react";

export type OrbMode =
  | "hero-home"
  | "peek-collapsed"
  | "peek-expanded"
  | "ducked"
  | "orb-floating"
  | "listening-voice"
  | "listening-video";

interface KairoOrbProps {
  mode: OrbMode;
  positioning?: "dock" | "inline";
  typingGaze?: boolean;
  audioBands?: number[];
  audioBandsRef?: MutableRefObject<number[]>;
  trayOffsetPx?: number;
  onClick?: () => void;
  onHoldStart?: () => void;
  onHoldEnd?: () => void;
}

const COBALT_PALETTE = {
  c1: [0.0, 0.03, 0.8] as [number, number, number],
  c2: [0.16, 0.34, 1.0] as [number, number, number],
  c3: [0.39, 0.55, 1.0] as [number, number, number],
  crest: [0.22, 0.74, 0.97] as [number, number, number],
  eye: [0.96, 0.965, 0.98] as [number, number, number],
};

const VERT_SRC = `
  attribute vec2 a_pos;
  void main() { gl_Position = vec4(a_pos, 0.0, 1.0); }
`;

const FRAG_SRC = `
  precision highp float;

  uniform vec2 u_res;
  uniform float u_time;
  uniform vec2 u_look;
  uniform float u_blink;
  uniform float u_peek;
  uniform float u_active;
  uniform float u_listen;
  uniform float u_energy;
  uniform float u_bands[5];
  uniform vec3 u_c1;
  uniform vec3 u_c2;
  uniform vec3 u_c3;
  uniform vec3 u_crest;
  uniform vec3 u_eye;

  float hash(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
  }

  float noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    float a = hash(i);
    float b = hash(i + vec2(1.0, 0.0));
    float c = hash(i + vec2(0.0, 1.0));
    float d = hash(i + vec2(1.0, 1.0));
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(a, b, u.x) + (c - a) * u.y * (1.0 - u.x) + (d - b) * u.x * u.y;
  }

  float fbm(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    mat2 m = mat2(1.6, 1.2, -1.2, 1.6);
    for (int i = 0; i < 4; i++) {
      v += a * noise(p);
      p = m * p;
      a *= 0.5;
    }
    return v;
  }

  vec3 orient(vec3 p, vec2 look) {
    float yaw = look.x * 0.85;
    float pitch = -look.y * 0.72;
    float cy = cos(yaw), sy = sin(yaw);
    float cp = cos(pitch), sp = sin(pitch);
    vec3 q = vec3(p.x, p.y * cp - p.z * sp, p.y * sp + p.z * cp);
    return vec3(q.x * cy + q.z * sy, q.y, -q.x * sy + q.z * cy);
  }

  float eyeMask(vec3 n, vec3 e, vec3 right, vec3 up, float halfH, float rad) {
    float facing = dot(n, e);
    float x = dot(n, right) - dot(e, right);
    float y = dot(n, up) - dot(e, up);
    y -= clamp(y, -halfH, halfH);
    float d = length(vec2(x, y)) - rad;
    float fill = 1.0 - smoothstep(-0.012, 0.012, d);
    return fill * smoothstep(0.12, 0.34, facing);
  }

  float viscousRadius(float ang, float t) {
    float calmWave =
      0.0060 * sin(2.0 * ang + t * 0.85) +
      0.0045 * cos(3.0 * ang - t * 0.68 + 0.7) +
      0.0028 * sin(4.0 * ang + t * 1.05 + 1.9);

    float interactWave =
      0.022 * sin(2.0 * ang + t * 1.45) +
      0.017 * cos(3.0 * ang - t * 1.18 + 0.7) +
      0.012 * sin(4.0 * ang + t * 1.85 + 1.9) +
      0.008 * cos(5.0 * ang - t * 2.20 + 0.3);

    float voiceWave =
      u_bands[0] * 0.068 * sin(2.0 * ang + t * 3.1) +
      u_bands[1] * 0.062 * cos(3.0 * ang - t * 3.8 + 1.1) +
      u_bands[2] * 0.056 * sin(4.0 * ang + t * 4.5 + 2.3) +
      u_bands[3] * 0.048 * cos(5.0 * ang - t * 5.2 + 0.5) +
      u_bands[4] * 0.038 * sin(7.0 * ang + t * 6.0);

    float baseR = mix(0.81, 0.80, u_listen) + u_energy * 0.055 * u_listen;
    float fluidEdge = mix(calmWave, interactWave, clamp(u_active, 0.0, 1.0));
    return baseR + fluidEdge + voiceWave * u_listen;
  }

  vec3 liquidWash(vec3 n, float t) {
    vec2 q = n.xy * 1.95 + n.z * 0.75;
    vec2 warp = vec2(
      fbm(q * 1.35 + vec2(t * 0.24, t * 0.17)),
      fbm(q * 1.35 + vec2(-t * 0.19, t * 0.26) + 3.7)
    );
    q += (warp - 0.5) * (0.72 + u_energy * 0.35);
    float f = fbm(q * 2.0 + vec2(0.0, t * 0.14));
    float g = fbm(q * 4.2 - vec2(t * 0.22, 0.0));

    vec3 col = mix(u_c1, u_c2, smoothstep(0.24, 0.76, f));
    col = mix(col, u_c3, pow(smoothstep(0.40, 0.90, g), 1.35));

    float fresnel = pow(1.0 - max(n.z, 0.0), 2.3);
    vec3 lightDir = normalize(vec3(-0.38, 0.55, 0.74));
    float spec = pow(max(dot(n, lightDir), 0.0), 18.0) * 0.26;
    col += u_crest * fresnel * (0.28 + u_listen * (0.34 + u_energy * 0.45));
    col += vec3(spec);
    return col;
  }

  void main() {
    vec2 uv = (gl_FragCoord.xy / u_res.xy) * 2.0 - 1.0;
    float aspect = u_res.x / max(u_res.y, 1.0);
    uv.x *= aspect;

    float dist = length(uv);
    float ang = atan(uv.y, uv.x);
    float rEdge = viscousRadius(ang, u_time);

    float normR = dist / max(rEdge, 0.001);
    float aa = 0.018;
    float alpha = 1.0 - smoothstep(1.0 - aa, 1.0 + aa, normR);
    float halo = exp(-max(normR - 0.96, 0.0) * 7.5) * (0.06 + u_listen * (0.14 + u_energy * 0.18));
    if (alpha <= 0.001 && halo <= 0.004) {
      gl_FragColor = vec4(0.0);
      return;
    }

    vec2 p = uv / max(rEdge, 0.001);
    float r2 = min(dot(p, p), 0.999);
    float z = sqrt(max(1.0 - r2, 0.0));
    vec3 n = normalize(vec3(p, z));

    vec2 look = u_look;
    float lm = length(look);
    if (lm > 1.0) look /= lm;

    vec3 right = orient(vec3(1.0, 0.0, 0.0), look);
    vec3 up = orient(vec3(0.0, 1.0, 0.0), look);
    float eyeY = mix(0.14, 0.42, u_peek);
    vec3 eL = orient(normalize(vec3(-0.29, eyeY, 1.0)), look);
    vec3 eR = orient(normalize(vec3( 0.29, eyeY, 1.0)), look);

    float baseEyeH = mix(0.122, 0.098, u_peek);
    float openH = mix(baseEyeH, 0.142, u_listen * (0.4 + u_energy * 0.6));
    float halfH = mix(openH, 0.012, u_blink);
    float rad = mix(mix(0.056, 0.050, u_peek), 0.064, u_blink);

    float eyes = max(
      eyeMask(n, eL, right, up, halfH, rad),
      eyeMask(n, eR, right, up, halfH, rad)
    );

    vec3 bodyCol = liquidWash(n, u_time);
    vec3 finalRgb = mix(bodyCol, u_eye, clamp(eyes, 0.0, 1.0));
    vec3 outRgb = mix(u_crest, finalRgb, clamp(alpha, 0.0, 1.0));
    float outA = clamp(max(alpha, halo), 0.0, 1.0);
    gl_FragColor = vec4(clamp(outRgb, 0.0, 1.0), outA);
  }
`;

export function KairoOrb({
  mode,
  positioning = "dock",
  typingGaze = false,
  audioBands,
  audioBandsRef,
  trayOffsetPx = 0,
  onClick,
  onHoldStart,
  onHoldEnd,
}: KairoOrbProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const actorRef = useRef<HTMLDivElement | null>(null);
  const pressRef = useRef<HTMLDivElement | null>(null);
  const driftRef = useRef<HTMLDivElement | null>(null);
  const audioBandsRefInternal = useRef(audioBandsRef);
  audioBandsRefInternal.current = audioBandsRef;

  const [isShortViewport, setIsShortViewport] = useState(
    typeof window !== "undefined" ? window.matchMedia("(max-height: 520px)").matches : false
  );
  const [prefersReduced, setPrefersReduced] = useState(
    typeof window !== "undefined" ? window.matchMedia("(prefers-reduced-motion: reduce)").matches : false
  );

  useEffect(() => {
    const shortMql = window.matchMedia("(max-height: 520px)");
    const redMql = window.matchMedia("(prefers-reduced-motion: reduce)");
    const onShort = (e: MediaQueryListEvent) => setIsShortViewport(e.matches);
    const onRed = (e: MediaQueryListEvent) => setPrefersReduced(e.matches);
    shortMql.addEventListener("change", onShort);
    redMql.addEventListener("change", onRed);
    return () => {
      shortMql.removeEventListener("change", onShort);
      redMql.removeEventListener("change", onRed);
    };
  }, []);

  const stateRef = useRef({
    mode,
    typingGaze,
    hovered: false,
    pressed: false,
    pulseUntil: 0,
    targetBands: [0, 0, 0, 0, 0],
    holdTimer: 0 as number | undefined,
    didHold: false,
    activePointerId: null as number | null,
  });

  stateRef.current.mode = mode;
  stateRef.current.typingGaze = typingGaze;
  if (audioBands && audioBands.length === 5) {
    stateRef.current.targetBands = audioBands;
  }

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const gl = canvas.getContext("webgl", { alpha: true, antialias: true, premultipliedAlpha: false });
    if (!gl) return;

    const compile = (type: number, src: string) => {
      const sh = gl.createShader(type);
      if (!sh) return null;
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      return sh;
    };

    const vs = compile(gl.VERTEX_SHADER, VERT_SRC);
    const fs = compile(gl.FRAGMENT_SHADER, FRAG_SRC);
    if (!vs || !fs) return;

    const prog = gl.createProgram()!;
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.useProgram(prog);

    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(prog, "a_pos");
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

    const u = {
      res: gl.getUniformLocation(prog, "u_res"),
      time: gl.getUniformLocation(prog, "u_time"),
      look: gl.getUniformLocation(prog, "u_look"),
      blink: gl.getUniformLocation(prog, "u_blink"),
      peek: gl.getUniformLocation(prog, "u_peek"),
      active: gl.getUniformLocation(prog, "u_active"),
      listen: gl.getUniformLocation(prog, "u_listen"),
      energy: gl.getUniformLocation(prog, "u_energy"),
      bands: gl.getUniformLocation(prog, "u_bands"),
      c1: gl.getUniformLocation(prog, "u_c1"),
      c2: gl.getUniformLocation(prog, "u_c2"),
      c3: gl.getUniformLocation(prog, "u_c3"),
      crest: gl.getUniformLocation(prog, "u_crest"),
      eye: gl.getUniformLocation(prog, "u_eye"),
    };

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    let peekVal = 1;
    let listenVal = 0;
    let activeVal = 0;
    const bands = new Float32Array([0, 0, 0, 0, 0]);
    const look = { x: 0, y: 0.06 };
    const targetLook = { x: 0, y: 0.06 };
    const glance = { x: 0, y: 0.06 };
    let pointerAt = -Infinity;
    let clock = 0;
    let last = performance.now();
    let nextBlink = 1800 + Math.random() * 2200;
    let blinkAt = -10000;
    let nextGlance = 700 + Math.random() * 1200;
    let rafId = 0;
    let isVisible = !document.hidden;
    let needsReducedDraw = true;
    const reducedMql = window.matchMedia("(prefers-reduced-motion: reduce)");
    let reduced = reducedMql.matches;
    const finePointerMql = window.matchMedia("(hover: hover) and (pointer: fine)");

    const onReducedChange = (e: MediaQueryListEvent) => {
      reduced = e.matches;
      needsReducedDraw = true;
    };
    reducedMql.addEventListener("change", onReducedChange);

    const onPointerMove = (e: PointerEvent) => {
      // Ignore touch/coarse drag moves so scrolling never hijacks eye gaze or wastes battery
      if (e.pointerType === "touch" || !finePointerMql.matches) return;
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0) return;
      const cx = rect.left + rect.width * 0.5;
      const cy = rect.top + rect.height * 0.5;
      targetLook.x = Math.max(-0.95, Math.min(0.95, (e.clientX - cx) / Math.max(rect.width * 1.4, 180)));
      targetLook.y = Math.max(-0.75, Math.min(0.75, (cy - e.clientY) / Math.max(rect.height * 1.4, 180)));
      pointerAt = performance.now();
    };
    window.addEventListener("pointermove", onPointerMove, { passive: true });

    const resize = () => {
      const parent = canvas.parentElement;
      if (!parent) return false;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(1, Math.floor(parent.clientWidth * dpr));
      const h = Math.max(1, Math.floor(parent.clientHeight * dpr));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
        gl.viewport(0, 0, w, h);
        needsReducedDraw = true;
        return true;
      }
      return false;
    };
    const ro = new ResizeObserver(resize);
    if (canvas.parentElement) ro.observe(canvas.parentElement);

    const onContextLost = (e: Event) => {
      e.preventDefault();
      cancelAnimationFrame(rafId);
      rafId = 0;
    };
    const onContextRestored = () => {
      needsReducedDraw = true;
      if (isVisible && !rafId) {
        last = performance.now();
        rafId = requestAnimationFrame(tick);
      }
    };
    canvas.addEventListener("webglcontextlost", onContextLost);
    canvas.addEventListener("webglcontextrestored", onContextRestored);

    const tick = (now: number) => {
      if (!isVisible) {
        rafId = 0;
        return;
      }
      const dt = Math.min(50, Math.max(0, now - last));
      last = now;
      if (!reduced) clock += dt;
      const t = clock / 1000;
      const st = stateRef.current;

      const isPeeking = st.mode === "peek-collapsed" || st.mode === "peek-expanded" || st.mode === "ducked";
      const isListening = st.mode === "listening-voice" || st.mode === "listening-video";
      const isHero = st.mode === "hero-home";
      const peekTarget = isPeeking ? 1.0 : 0.0;
      const listenTarget = isListening ? 1.0 : 0.0;

      const prevPeek = peekVal;
      const prevListen = listenVal;
      const prevActive = activeVal;
      const prevLookX = look.x;
      const prevLookY = look.y;

      peekVal += (peekTarget - peekVal) * 0.12;
      listenVal += (listenTarget - listenVal) * 0.11;

      const desiredActive =
        listenTarget > 0.5
          ? 1.0
          : isHero
          ? now < st.pulseUntil
            ? 1.0
            : st.hovered
            ? 0.96
            : 0.78
          : now < st.pulseUntil
          ? 0.85
          : st.hovered
          ? 0.55
          : st.typingGaze
          ? 0.35
          : 0.0;
      activeVal += (desiredActive - activeVal) * (desiredActive > activeVal ? 0.14 : 0.07);

      let energySum = 0;
      let bandDelta = 0;
      const liveBands = audioBandsRefInternal.current?.current ?? st.targetBands;
      for (let i = 0; i < 5; i++) {
        const prevB = bands[i];
        const tgt = isListening
          ? liveBands[i] || (reduced ? 0.25 : 0.28 + 0.22 * Math.sin(t * (3.0 + i) + i))
          : 0;
        bands[i] += (tgt - bands[i]) * 0.24;
        bandDelta += Math.abs(bands[i] - prevB);
        energySum += bands[i];
      }
      const energyVal = energySum / 5;

      const steering = now - pointerAt < 2600;
      if (st.mode === "listening-video") {
        const scanX = reduced ? 0 : Math.sin(t * 0.85) * 0.24 + Math.cos(t * 0.42) * 0.1;
        const scanY = reduced ? -0.45 : -0.48 + Math.sin(t * 1.15) * 0.06;
        look.x += (scanX - look.x) * 0.12;
        look.y += (scanY - look.y) * 0.12;
      } else if (st.typingGaze && !isListening) {
        const typeX = reduced ? 0 : Math.sin(t * 1.4) * 0.16;
        look.x += (typeX - look.x) * 0.12;
        look.y += (-0.2 - look.y) * 0.12;
      } else {
        if (!steering && !reduced && clock >= nextGlance) {
          const center = Math.random() < 0.35;
          glance.x = center ? 0 : (Math.random() * 2 - 1) * 0.72;
          glance.y = center ? 0.08 : (Math.random() * 2 - 1) * 0.42;
          nextGlance = clock + 1100 + Math.random() * 2200;
        }
        const goal = steering ? targetLook : glance;
        const ease = steering ? 0.15 : 0.08;
        look.x += (goal.x - look.x) * ease;
        look.y += (goal.y - look.y) * ease;
      }

      if (!reduced && clock >= nextBlink) {
        blinkAt = clock;
        nextBlink = clock + 2400 + Math.random() * 3400;
      }
      const bt = (clock - blinkAt) / 1000;
      let blink = 0;
      if (!reduced) {
        if (bt >= 0 && bt < 0.055) blink = bt / 0.055;
        else if (bt >= 0.055 && bt < 0.095) blink = 1;
        else if (bt >= 0.095 && bt < 0.18) blink = 1 - (bt - 0.095) / 0.085;
      }

      if (driftRef.current) {
        if (!reduced) {
          const driftAmp = isListening || st.mode === "ducked" ? 0 : isHero ? 1.35 : 0.85;
          const dx = (Math.sin(t * 0.72) * 3.0 * driftAmp).toFixed(2);
          const dy = (Math.cos(t * 1.05) * 3.4 * driftAmp).toFixed(2);
          driftRef.current.style.transform = `translate3d(${dx}px, ${dy}px, 0)`;
        } else {
          driftRef.current.style.transform = "translate3d(0px, 0px, 0)";
        }
      }

      const resized = resize();
      const uniformsMoved =
        Math.abs(peekVal - prevPeek) > 0.001 ||
        Math.abs(listenVal - prevListen) > 0.001 ||
        Math.abs(activeVal - prevActive) > 0.001 ||
        Math.abs(look.x - prevLookX) > 0.001 ||
        Math.abs(look.y - prevLookY) > 0.001 ||
        bandDelta > 0.002;

      if (!reduced || needsReducedDraw || resized || uniformsMoved) {
        needsReducedDraw = false;
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.uniform2f(u.res, canvas.width, canvas.height);
        gl.uniform1f(u.time, reduced ? 0 : t);
        gl.uniform2f(u.look, look.x, look.y);
        gl.uniform1f(u.blink, blink);
        gl.uniform1f(u.peek, peekVal);
        gl.uniform1f(u.active, activeVal);
        gl.uniform1f(u.listen, listenVal);
        gl.uniform1f(u.energy, energyVal);
        gl.uniform1fv(u.bands, bands);
        gl.uniform3fv(u.c1, COBALT_PALETTE.c1);
        gl.uniform3fv(u.c2, COBALT_PALETTE.c2);
        gl.uniform3fv(u.c3, COBALT_PALETTE.c3);
        gl.uniform3fv(u.crest, COBALT_PALETTE.crest);
        gl.uniform3fv(u.eye, COBALT_PALETTE.eye);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
      }

      rafId = requestAnimationFrame(tick);
    };

    const onVisibilityChange = () => {
      isVisible = !document.hidden;
      if (isVisible && !rafId) {
        last = performance.now();
        rafId = requestAnimationFrame(tick);
      } else if (!isVisible && rafId) {
        cancelAnimationFrame(rafId);
        rafId = 0;
      }
    };
    document.addEventListener("visibilitychange", onVisibilityChange);

    rafId = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(rafId);
      reducedMql.removeEventListener("change", onReducedChange);
      window.removeEventListener("pointermove", onPointerMove);
      document.removeEventListener("visibilitychange", onVisibilityChange);
      canvas.removeEventListener("webglcontextlost", onContextLost);
      canvas.removeEventListener("webglcontextrestored", onContextRestored);
      ro.disconnect();
      gl.deleteBuffer(buf);
      gl.deleteShader(vs);
      gl.deleteShader(fs);
      gl.deleteProgram(prog);
    };
  }, []);

  // Clear any pending hold timer or stuck active hold on unmount or window blur
  const onHoldEndRef = useRef(onHoldEnd);
  onHoldEndRef.current = onHoldEnd;
  useEffect(() => {
    const cancelPendingHold = () => {
      const st = stateRef.current;
      if (st.holdTimer) {
        window.clearTimeout(st.holdTimer);
        st.holdTimer = undefined;
      }
      if (st.pressed) {
        st.pressed = false;
        if (pressRef.current) pressRef.current.dataset.pressed = "false";
      }
      if (st.didHold) {
        st.didHold = false;
        st.activePointerId = null;
        onHoldEndRef.current?.();
      } else {
        st.activePointerId = null;
      }
    };
    window.addEventListener("blur", cancelPendingHold);
    return () => {
      window.removeEventListener("blur", cancelPendingHold);
      const st = stateRef.current;
      if (st.holdTimer) {
        window.clearTimeout(st.holdTimer);
        st.holdTimer = undefined;
      }
    };
  }, []);

  // Fixed base container size so WebGL canvas backbuffer is NEVER reallocated during mode transitions.
  // All placement & scale changes happen via GPU-composited transform + opacity only.
  const isInline = positioning === "inline";
  const baseSize = isInline ? 188 : 220;

  let actorTransform = "translate3d(88px, 58px, 0) scale(0.5)";
  let actorOpacity = 1;
  let zIndex = 0;

  if (mode === "hero-home") {
    zIndex = 10;
    actorTransform = isInline
      ? "translate3d(0px, 0px, 0) scale(1)"
      : "translate3d(0px, -18px, 0) scale(0.855)";
  } else if (mode === "peek-collapsed") {
    zIndex = 0;
    actorTransform = `translate3d(88px, ${58 - trayOffsetPx}px, 0) scale(0.5)`;
  } else if (mode === "peek-expanded") {
    zIndex = 0;
    actorTransform = `translate3d(88px, ${40 - trayOffsetPx}px, 0) scale(0.52)`;
  } else if (mode === "ducked") {
    zIndex = 0;
    actorTransform = "translate3d(0px, 18px, 0) scale(0.45)";
    actorOpacity = 0;
  } else if (mode === "orb-floating") {
    zIndex = 10;
    actorTransform = "translate3d(0px, -14px, 0) scale(0.68)";
  } else if (mode === "listening-voice") {
    zIndex = 10;
    const voiceScale = isShortViewport ? 0.72 : 0.92;
    actorTransform = `translate3d(0px, -18px, 0) scale(${voiceScale})`;
  } else if (mode === "listening-video") {
    zIndex = 25;
    actorTransform =
      "translate3d(0px, calc(-1 * (min(247.5px, (100vw - 32px) * 0.5625, max(110px, 100dvh - 240px)) - 10px)), 0) scale(0.5)";
  }

  const isDucked = mode === "ducked";

  const finishPointer = (e: React.PointerEvent<HTMLDivElement>, cancelled: boolean) => {
    const st = stateRef.current;
    if (st.activePointerId !== null && e.pointerId !== st.activePointerId) return;
    if (st.holdTimer) {
      window.clearTimeout(st.holdTimer);
      st.holdTimer = undefined;
    }
    if (st.pressed) {
      st.pressed = false;
      if (pressRef.current) pressRef.current.dataset.pressed = "false";
    }
    try {
      if (e.currentTarget.hasPointerCapture?.(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
    } catch {
      // Ignore release errors if pointer was already dropped by the browser
    }
    const wasHold = st.didHold;
    st.didHold = false;
    st.activePointerId = null;

    if (wasHold) {
      onHoldEnd?.();
    } else if (!cancelled) {
      onClick?.();
    }
  };

  return (
    <div
      ref={actorRef}
      role="button"
      tabIndex={isDucked ? -1 : 0}
      aria-hidden={isDucked ? true : undefined}
      onContextMenu={(e) => e.preventDefault()}
      onPointerEnter={(e) => {
        if (e.pointerType !== "touch") stateRef.current.hovered = true;
      }}
      onPointerLeave={(e) => {
        if (e.pointerType !== "touch") stateRef.current.hovered = false;
      }}
      onPointerDown={(e) => {
        if (isDucked) return;
        if (e.pointerType === "mouse" && e.button !== 0) return;
        if (stateRef.current.activePointerId !== null) return;
        stateRef.current.activePointerId = e.pointerId;
        stateRef.current.pulseUntil = performance.now() + 550;
        stateRef.current.didHold = false;
        stateRef.current.pressed = true;
        if (pressRef.current) pressRef.current.dataset.pressed = "true";
        try {
          e.currentTarget.setPointerCapture?.(e.pointerId);
        } catch {
          // Safe fallback if browser declines pointer capture
        }
        if (onHoldStart) {
          stateRef.current.holdTimer = window.setTimeout(() => {
            stateRef.current.holdTimer = undefined;
            stateRef.current.didHold = true;
            onHoldStart();
          }, 230);
        }
      }}
      onPointerUp={(e) => finishPointer(e, false)}
      onPointerCancel={(e) => finishPointer(e, true)}
      onLostPointerCapture={(e) => {
        if (stateRef.current.activePointerId === e.pointerId) {
          finishPointer(e, true);
        }
      }}
      onKeyDown={(e) => {
        if (isDucked) return;
        if (e.key === "Enter") {
          e.preventDefault();
          onClick?.();
        }
      }}
      style={{
        width: baseSize,
        height: baseSize,
        position: isInline ? "relative" : "absolute",
        left: isInline ? undefined : "50%",
        marginLeft: isInline ? undefined : -(baseSize / 2),
        bottom: isInline ? undefined : "100%",
        zIndex,
        transformOrigin: "50% 100%",
        transform: actorTransform,
        opacity: actorOpacity,
        transition: prefersReduced
          ? "opacity 160ms cubic-bezier(0.23, 1, 0.32, 1)"
          : "transform 340ms cubic-bezier(0.23, 1, 0.32, 1), opacity 200ms cubic-bezier(0.23, 1, 0.32, 1)",
        willChange: "transform, opacity",
        WebkitTouchCallout: "none",
        WebkitUserSelect: "none",
        userSelect: "none",
        touchAction: onHoldStart ? "none" : "manipulation",
      }}
      className={`select-none focus-visible:rounded-full focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] ${
        isDucked ? "pointer-events-none" : "pointer-events-auto cursor-pointer"
      }`}
      aria-label="Kairo interactive assistant orb — tap to type, press and hold to speak"
    >
      <div
        ref={pressRef}
        data-pressed="false"
        className="pointer-events-none h-full w-full transition-transform duration-100 ease-out data-[pressed=true]:scale-[0.96] motion-reduce:transition-none motion-reduce:data-[pressed=true]:scale-100"
      >
        <div
          ref={driftRef}
          className="pointer-events-none h-full w-full"
          style={{
            filter:
              mode === "listening-video"
                ? "drop-shadow(0 12px 14px rgba(0,0,0,0.24)) drop-shadow(0 3px 5px rgba(0,4,24,0.14))"
                : undefined,
          }}
        >
          <canvas ref={canvasRef} className="pointer-events-none block h-full w-full" />
        </div>
      </div>
    </div>
  );
}
