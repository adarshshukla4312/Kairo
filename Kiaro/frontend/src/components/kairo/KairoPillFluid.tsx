import { useEffect, useRef } from "react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import { Stop } from "@phosphor-icons/react";

interface KairoPillFluidProps {
  stage: string;
  settling?: boolean;
  showStop?: boolean;
  stopLabel?: string;
  onStop?: () => void;
}

const VERT_SRC = `
  attribute vec2 a_pos;
  void main() { gl_Position = vec4(a_pos, 0.0, 1.0); }
`;

const PILL_FRAG_SRC = `
  precision highp float;

  uniform vec2 u_res;
  uniform float u_time;
  uniform float u_intensity;
  uniform vec3 u_c1;
  uniform vec3 u_c2;
  uniform vec3 u_c3;
  uniform vec3 u_crest;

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

  void main() {
    vec2 uv = gl_FragCoord.xy / max(u_res, vec2(1.0));
    float t = u_time;
    vec3 baseDark = vec3(0.024, 0.028, 0.058);

    float edgeLift = pow(abs(uv.x - 0.5) * 2.0, 2.2) * 0.22;
    float w1 = 0.34 + edgeLift
      + 0.13 * sin(uv.x * 5.2 + t * 1.85)
      + 0.07 * cos(uv.x * 9.4 - t * 1.35 + 1.1)
      + 0.05 * (fbm(vec2(uv.x * 3.0 + t * 0.45, t * 0.3)) - 0.5);

    float w2 = 0.27 + edgeLift * 0.85
      + 0.11 * cos(uv.x * 4.4 - t * 1.55 + 0.6)
      + 0.06 * sin(uv.x * 8.1 + t * 2.1);

    float waveTop1 = mix(0.06, w1, u_intensity);
    float waveTop2 = mix(0.04, w2, u_intensity);

    float mask1 = smoothstep(waveTop1 + 0.19, waveTop1 - 0.11, uv.y);
    float mask2 = smoothstep(waveTop2 + 0.16, waveTop2 - 0.10, uv.y);

    float crestBand1 = exp(-pow((uv.y - waveTop1) * 7.8, 2.0)) * u_intensity;
    float crestBand2 = exp(-pow((uv.y - waveTop2) * 9.0, 2.0)) * u_intensity;

    vec2 q = vec2(uv.x * 3.6, uv.y * 2.2);
    vec2 warp = vec2(
      fbm(q + vec2(t * 0.35, -t * 0.22)),
      fbm(q + vec2(-t * 0.28, t * 0.31) + 4.2)
    );
    float m1 = fbm(q * 1.6 + (warp - 0.5) * 0.9);
    float m2 = fbm(q * 2.8 - (warp - 0.5) * 0.7);

    vec3 fluidCol = mix(u_c1, u_c2, smoothstep(0.22, 0.78, m1));
    fluidCol = mix(fluidCol, u_c3, smoothstep(0.36, 0.86, m2) * 0.85);
    float centerGlow = exp(-pow((uv.x - 0.5) * 2.4, 2.0));
    fluidCol += u_crest * (0.30 * centerGlow + 0.45 * crestBand1 + 0.32 * crestBand2);

    vec3 col = baseDark;
    col = mix(col, fluidCol * 0.85, mask1 * 0.82 * u_intensity);
    col = mix(col, fluidCol * 1.12, mask2 * 0.72 * u_intensity);
    col += u_crest * crestBand1 * 0.48;
    col += u_c3 * crestBand2 * 0.35;

    float bottomRim = smoothstep(0.22, 0.0, uv.y);
    vec3 rimTint = mix(vec3(0.76, 0.84, 1.0), u_c3 * 0.55 + vec3(0.55), 0.5);
    col += rimTint * pow(bottomRim, 2.1) * (0.14 + 0.42 * u_intensity);

    float topRim = smoothstep(0.86, 1.0, uv.y);
    col += vec3(0.45, 0.55, 0.85) * pow(topRim, 2.4) * 0.14;

    gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
  }
`;

export function KairoPillFluid({
  stage,
  settling = false,
  showStop = true,
  stopLabel = "Stop",
  onStop,
}: KairoPillFluidProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const settlingRef = useRef(settling);
  settlingRef.current = settling;
  const reducedMotion = useReducedMotion();

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const gl = canvas.getContext("webgl", { alpha: false, antialias: true, powerPreference: "low-power" });
    if (!gl) return;

    const compile = (type: number, src: string) => {
      const sh = gl.createShader(type);
      if (!sh) return null;
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      return sh;
    };
    const vs = compile(gl.VERTEX_SHADER, VERT_SRC);
    const fs = compile(gl.FRAGMENT_SHADER, PILL_FRAG_SRC);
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
      intensity: gl.getUniformLocation(prog, "u_intensity"),
      c1: gl.getUniformLocation(prog, "u_c1"),
      c2: gl.getUniformLocation(prog, "u_c2"),
      c3: gl.getUniformLocation(prog, "u_c3"),
      crest: gl.getUniformLocation(prog, "u_crest"),
    };

    let t = 0;
    let last = performance.now();
    let intensity = 0.9;
    let rafId = 0;
    let isVisible = !document.hidden;
    let needsReducedDraw = true;
    const reducedMql = window.matchMedia("(prefers-reduced-motion: reduce)");
    let reduced = reducedMql.matches;

    const onReducedChange = (e: MediaQueryListEvent) => {
      reduced = e.matches;
      needsReducedDraw = true;
    };
    reducedMql.addEventListener("change", onReducedChange);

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
      if (!reduced) t += dt / 1000;
      const target = settlingRef.current ? 0.08 : 1.0;
      const prevIntensity = intensity;
      intensity += (target - intensity) * 0.12;

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(1, Math.floor(canvas.clientWidth * dpr));
      const h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
      let resized = false;
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
        gl.viewport(0, 0, w, h);
        resized = true;
      }

      if (!reduced || needsReducedDraw || resized || Math.abs(intensity - prevIntensity) > 0.002) {
        needsReducedDraw = false;
        gl.uniform2f(u.res, canvas.width, canvas.height);
        gl.uniform1f(u.time, reduced ? 0 : t);
        gl.uniform1f(u.intensity, intensity);
        gl.uniform3fv(u.c1, [0.0, 0.03, 0.8]);
        gl.uniform3fv(u.c2, [0.16, 0.34, 1.0]);
        gl.uniform3fv(u.c3, [0.39, 0.55, 1.0]);
        gl.uniform3fv(u.crest, [0.22, 0.74, 0.97]);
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
      document.removeEventListener("visibilitychange", onVisibilityChange);
      canvas.removeEventListener("webglcontextlost", onContextLost);
      canvas.removeEventListener("webglcontextrestored", onContextRestored);
      gl.deleteBuffer(buf);
      gl.deleteShader(vs);
      gl.deleteShader(fs);
      gl.deleteProgram(prog);
    };
  }, []);

  return (
    <div className="flex w-full flex-col items-center">
      <div
        className="kairo-dock-bar is-running relative flex h-[58px] w-full max-w-[276px] items-center justify-center overflow-hidden rounded-[29px]"
        style={{
          transition: "background-color 180ms ease, border-color 180ms ease, box-shadow 180ms ease",
        }}
        role="status"
        aria-live="polite"
      >
        <canvas ref={canvasRef} className="pointer-events-none absolute inset-0 h-full w-full" />
        <motion.span
          key={stage}
          initial={reducedMotion ? { opacity: 0.7 } : { opacity: 0.25, y: 3 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: reducedMotion ? 0.1 : 0.18, ease: [0.23, 1, 0.32, 1] }}
          className="relative z-10 max-w-full -translate-y-[2px] truncate px-4 text-[16.5px] font-medium tracking-[-0.01em] text-white"
          style={{ textShadow: "0 1px 6px rgba(0, 0, 0, 0.65)" }}
        >
          {stage}
        </motion.span>
      </div>
      <AnimatePresence initial={false}>
        {showStop && onStop && (
          <motion.button
            key="fluid-stop-btn"
            type="button"
            onClick={onStop}
            aria-label="Stop generation"
            initial={reducedMotion ? { opacity: 0 } : { opacity: 0, y: -4, scale: 0.96 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={
              reducedMotion
                ? { opacity: 0, pointerEvents: "none" }
                : { opacity: 0, y: -4, scale: 0.96, pointerEvents: "none" }
            }
            transition={{ duration: reducedMotion ? 0.1 : 0.18, ease: [0.23, 1, 0.32, 1] }}
            className="relative mt-[10px] inline-flex h-[32px] touch-manipulation select-none items-center gap-1.5 rounded-full border border-[#262932] bg-[#181a1f] px-3.5 text-[12px] font-medium text-[#f5f6f8] transition-[background-color,border-color,transform] duration-100 ease-out before:absolute before:-inset-x-2 before:-inset-y-1.5 before:content-[''] active:scale-[0.96] active:bg-[#21242b] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] [@media(hover:hover)_and_(pointer:fine)]:hover:border-[#363b47] [@media(hover:hover)_and_(pointer:fine)]:hover:bg-[#21242b]"
          >
            <Stop weight="fill" size={11} className="text-[#ff5555]" />
            {stopLabel}
          </motion.button>
        )}
      </AnimatePresence>
    </div>
  );
}
