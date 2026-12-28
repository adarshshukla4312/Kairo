import { type MutableRefObject, forwardRef, useCallback, useEffect, useImperativeHandle, useRef, useState } from "react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import { Camera, X } from "@phosphor-icons/react";
import { uploadMedia } from "../../api/client";

export interface CapturedFrameInfo {
  mediaId: string;
  previewUrl: string;
  kb: number;
}

export interface KairoVideoStageHandle {
  captureFrame: (force?: boolean) => Promise<CapturedFrameInfo | null>;
}

interface KairoVideoStageProps {
  active: boolean;
  externalStream?: MediaStream | null;
  audioBands?: number[];
  audioBandsRef?: MutableRefObject<number[]>;
  onFrameUploaded: (frame: CapturedFrameInfo) => void;
  onClose: () => void;
}

function canvasToBlob(canvas: HTMLCanvasElement, type: string, quality: number): Promise<Blob | null> {
  return new Promise((resolve) => {
    canvas.toBlob((blob) => resolve(blob), type, quality);
  });
}

function isUninformativeFrame(px: number[]): boolean {
  let minVal = 255;
  let maxVal = 0;
  let maxChroma = 0;
  const lumaBuckets = new Set<number>();
  for (let i = 0; i < px.length; i += 4) {
    const r = px[i];
    const g = px[i + 1];
    const b = px[i + 2];
    const lo = Math.min(r, g, b);
    const hi = Math.max(r, g, b);
    if (lo < minVal) minVal = lo;
    if (hi > maxVal) maxVal = hi;
    if (hi - lo > maxChroma) maxChroma = hi - lo;
    const luma = Math.round((r + g + b) / 3);
    lumaBuckets.add(Math.floor(luma / 16));
  }
  // Reject flat/black warmup frames AND pure 2-tone monochrome split frames (e.g. black top / white bottom)
  if (maxVal - minVal < 8) return true;
  if (maxChroma < 8 && lumaBuckets.size <= 2) return true;
  return false;
}

function buildThumbnailDataUrl(source: HTMLCanvasElement): string {
  const tw = 160;
  const th = Math.max(1, Math.round((source.height / Math.max(source.width, 1)) * tw));
  const thumb = document.createElement("canvas");
  thumb.width = tw;
  thumb.height = th;
  const tctx = thumb.getContext("2d");
  if (!tctx) return source.toDataURL("image/jpeg", 0.72);
  tctx.drawImage(source, 0, 0, tw, th);
  return thumb.toDataURL("image/jpeg", 0.78);
}

export const KairoVideoStage = forwardRef<KairoVideoStageHandle, KairoVideoStageProps>(function KairoVideoStage(
  { active, externalStream, audioBands, audioBandsRef, onFrameUploaded, onClose },
  ref
) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const lastPatchRef = useRef<number[] | null>(null);
  const lastUploadAtRef = useRef<number>(0);
  const latestFrameRef = useRef<CapturedFrameInfo | null>(null);
  const inFlightRef = useRef<Promise<CapturedFrameInfo | null> | null>(null);
  const activeRef = useRef(active);
  const onFrameUploadedRef = useRef(onFrameUploaded);
  const barRefs = useRef<(HTMLSpanElement | null)[]>([]);
  const audioBandsRefInternal = useRef(audioBandsRef);
  const audioBandsPropRef = useRef(audioBands);
  const reducedMotion = useReducedMotion();

  activeRef.current = active;
  onFrameUploadedRef.current = onFrameUploaded;
  audioBandsRefInternal.current = audioBandsRef;
  audioBandsPropRef.current = audioBands;

  const [latestFrame, setLatestFrame] = useState<CapturedFrameInfo | null>(null);
  const [flash, setFlash] = useState(false);
  const [camError, setCamError] = useState<string | null>(null);

  const captureAndUpload = useCallback(async (force = false): Promise<CapturedFrameInfo | null> => {
    if (inFlightRef.current) {
      const prev = await inFlightRef.current;
      if (!force || performance.now() - lastUploadAtRef.current < 400) {
        return prev;
      }
    }

    const run = async (): Promise<CapturedFrameInfo | null> => {
      const video = videoRef.current;
      if (!video || video.readyState < 2 || video.videoWidth === 0 || video.videoHeight === 0) {
        return latestFrameRef.current;
      }

      const maxEdge = 1024;
      const scale = Math.min(1, maxEdge / Math.max(video.videoWidth, video.videoHeight));
      const w = Math.max(1, Math.round(video.videoWidth * scale));
      const h = Math.max(1, Math.round(video.videoHeight * scale));

      const canvas = document.createElement("canvas");
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d");
      if (!ctx) return latestFrameRef.current;
      ctx.fillStyle = "#000000";
      ctx.fillRect(0, 0, w, h);
      ctx.drawImage(video, 0, 0, w, h);

      // 8x8 patch-diff dedupe & uninitialized/blank sensor warmup guard
      const small = document.createElement("canvas");
      small.width = 8;
      small.height = 8;
      const sctx = small.getContext("2d");
      if (sctx) {
        sctx.drawImage(canvas, 0, 0, 8, 8);
        const px = Array.from(sctx.getImageData(0, 0, 8, 8).data);
        const uninformative = isUninformativeFrame(px);
        // Never upload unexposed/blank or split-bar sensor frames when we don't have to
        if (uninformative && (!force || latestFrameRef.current !== null)) {
          return latestFrameRef.current;
        }
        const now = performance.now();
        if (!force && lastPatchRef.current && latestFrameRef.current && now - lastUploadAtRef.current < 4000) {
          let diff = 0;
          for (let i = 0; i < px.length; i++) diff += Math.abs(px[i] - lastPatchRef.current[i]);
          const similarity = 1 - diff / (px.length * 255);
          if (similarity >= 0.96) return latestFrameRef.current;
        }
        lastPatchRef.current = px;
      }

      setFlash(true);
      window.setTimeout(() => setFlash(false), 180);

      let blob = await canvasToBlob(canvas, "image/webp", 0.82);
      let isWebp = Boolean(blob && blob.type === "image/webp");
      if (!isWebp) {
        blob = await canvasToBlob(canvas, "image/jpeg", 0.85);
        isWebp = false;
      }
      if (!blob || blob.size < 256) return latestFrameRef.current;

      const previewUrl = buildThumbnailDataUrl(canvas);
      try {
        const res = await uploadMedia(blob, isWebp ? "frame.webp" : "frame.jpg", { ephemeral: !force });
        lastUploadAtRef.current = performance.now();
        const info: CapturedFrameInfo = {
          mediaId: res.media_id,
          previewUrl,
          kb: res.stored_kb ?? res.raw_kb,
        };
        latestFrameRef.current = info;
        setLatestFrame(info);
        onFrameUploadedRef.current(info);
        return info;
      } catch {
        return latestFrameRef.current;
      }
    };

    const promise = run().finally(() => {
      if (inFlightRef.current === promise) {
        inFlightRef.current = null;
      }
    });
    inFlightRef.current = promise;
    return promise;
  }, []);

  useImperativeHandle(
    ref,
    () => ({
      captureFrame: (force = true) => captureAndUpload(force),
    }),
    [captureAndUpload]
  );

  // Depend ONLY on [active] so 60fps audioBands updates NEVER tear down & restart the webcam stream
  useEffect(() => {
    if (!active) {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
      }
      if (videoRef.current) {
        videoRef.current.srcObject = null;
      }
      lastPatchRef.current = null;
      lastUploadAtRef.current = 0;
      latestFrameRef.current = null;
      inFlightRef.current = null;
      setLatestFrame(null);
      setCamError(null);
      return;
    }

    let cancelled = false;
    let warmupTimer: number | null = null;
    let intervalId: number | null = null;
    setCamError(null);
    setLatestFrame(null);
    lastPatchRef.current = null;
    lastUploadAtRef.current = 0;
    latestFrameRef.current = null;

    if (!navigator.mediaDevices?.getUserMedia) {
      setCamError("Camera requires HTTPS or localhost");
      return;
    }

    const externalStreamRef = externalStream;
    const acquireCamera = async (): Promise<MediaStream> => {
      if (externalStreamRef && externalStreamRef.getVideoTracks().some((t) => t.readyState === "live")) {
        return externalStreamRef;
      }
      try {
        return await navigator.mediaDevices.getUserMedia({
          video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 720 } },
          audio: false,
        });
      } catch (err) {
        const name = (err as DOMException | undefined)?.name;
        // Fall back to any available camera when facingMode/resolution is rejected on mobile or desktop
        if (name === "OverconstrainedError" || name === "NotFoundError") {
          return navigator.mediaDevices.getUserMedia({ video: true, audio: false });
        }
        throw err;
      }
    };

    acquireCamera()
      .then((stream) => {
        if (cancelled) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        streamRef.current = stream;
        const video = videoRef.current;
        if (video) {
          let loopStarted = false;
          const startCaptureLoop = () => {
            if (cancelled || loopStarted) return;
            loopStarted = true;
            // Wait ~350ms for auto-exposure to settle, then poll until a valid non-blank frame lands
            const tryWarmupSnap = (attempt: number) => {
              if (cancelled || !activeRef.current) return;
              void captureAndUpload(false).then((frame) => {
                if (cancelled || !activeRef.current) return;
                if (!frame && attempt < 6) {
                  warmupTimer = window.setTimeout(() => tryWarmupSnap(attempt + 1), 250);
                } else if (!frame) {
                  void captureAndUpload(true);
                }
              });
            };
            warmupTimer = window.setTimeout(() => tryWarmupSnap(0), 350);

            if (intervalId === null) {
              intervalId = window.setInterval(() => {
                if (!cancelled && activeRef.current) {
                  void captureAndUpload(false);
                }
              }, 1200);
            }
          };
          video.muted = true;
          video.playsInline = true;
          video.onplaying = startCaptureLoop;
          video.onloadeddata = startCaptureLoop;
          video.srcObject = stream;
          if (video.readyState >= 2) {
            startCaptureLoop();
          }
          void video.play().catch(() => undefined);
        }
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        const name = (err as DOMException | undefined)?.name;
        if (name === "NotAllowedError" || name === "PermissionDeniedError") {
          setCamError("Camera permission denied — allow access in browser settings");
        } else if (name === "NotFoundError" || name === "DevicesNotFoundError") {
          setCamError("No camera found on this device");
        } else {
          setCamError("Camera unavailable — check permissions and try again");
        }
      });

    return () => {
      cancelled = true;
      if (warmupTimer !== null) window.clearTimeout(warmupTimer);
      if (intervalId !== null) window.clearInterval(intervalId);
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
      }
      if (videoRef.current) {
        videoRef.current.onplaying = null;
        videoRef.current.onloadeddata = null;
        videoRef.current.srcObject = null;
      }
    };
  }, [active, externalStream, captureAndUpload]);

  // Drive the 5 live audio meter bars directly via GPU scaleY() with zero React re-renders
  useEffect(() => {
    if (!active) return;
    let rafId = 0;
    const smooth = [0.25, 0.3, 0.28, 0.25, 0.22];
    let isVisible = !document.hidden;
    const reducedMql = window.matchMedia("(prefers-reduced-motion: reduce)");

    const drawStatic = () => {
      for (let i = 0; i < 5; i++) {
        const el = barRefs.current[i];
        if (el) el.style.transform = `scaleY(${[0.35, 0.55, 0.72, 0.5, 0.35][i]})`;
      }
    };

    const tick = () => {
      if (!isVisible) {
        rafId = 0;
        return;
      }
      if (reducedMql.matches) {
        drawStatic();
        rafId = 0;
        return;
      }
      const src = audioBandsRefInternal.current?.current ?? audioBandsPropRef.current;
      for (let i = 0; i < 5; i++) {
        const target = Math.max(0.22, Math.min(1, src?.[i] ?? 0.24));
        smooth[i] += (target - smooth[i]) * 0.3;
        const el = barRefs.current[i];
        if (el) el.style.transform = `scaleY(${smooth[i].toFixed(3)})`;
      }
      rafId = requestAnimationFrame(tick);
    };

    const onVisibility = () => {
      isVisible = !document.hidden;
      if (isVisible && !rafId && !reducedMql.matches) {
        rafId = requestAnimationFrame(tick);
      } else if (!isVisible && rafId) {
        cancelAnimationFrame(rafId);
        rafId = 0;
      }
    };
    const onReduced = () => {
      if (reducedMql.matches) {
        if (rafId) {
          cancelAnimationFrame(rafId);
          rafId = 0;
        }
        drawStatic();
      } else if (isVisible && !rafId) {
        rafId = requestAnimationFrame(tick);
      }
    };

    document.addEventListener("visibilitychange", onVisibility);
    reducedMql.addEventListener("change", onReduced);
    if (reducedMql.matches) drawStatic();
    else rafId = requestAnimationFrame(tick);

    return () => {
      cancelAnimationFrame(rafId);
      document.removeEventListener("visibilitychange", onVisibility);
      reducedMql.removeEventListener("change", onReduced);
    };
  }, [active]);

  return (
    <div className="pointer-events-none absolute inset-x-0 bottom-[calc(100%+12px)] z-[22] flex justify-center">
      <AnimatePresence initial={false}>
        {active && (
          <motion.div
            key="kairo-video-stage"
            initial={reducedMotion ? { opacity: 0 } : { opacity: 0, y: 12, scale: 0.96 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={
              reducedMotion
                ? { opacity: 0, pointerEvents: "none" }
                : { opacity: 0, y: 10, scale: 0.96, pointerEvents: "none" }
            }
            transition={{ duration: reducedMotion ? 0.12 : 0.22, ease: [0.23, 1, 0.32, 1] }}
            className="pointer-events-auto relative aspect-video origin-bottom overflow-hidden overscroll-contain rounded-[18px] border border-white/15 bg-[#07080c]"
            style={{
              width: "min(440px, calc(100vw - 32px), max(195.5px, calc((100dvh - 240px) * 1.7778)))",
              boxShadow: "0 20px 50px -12px rgba(0,0,0,0.78)",
            }}
          >
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              disablePictureInPicture
              className="h-full w-full object-cover"
            />
            {camError && (
              <div className="absolute inset-0 flex items-center justify-center bg-[#07080c]/92 p-4 text-center text-xs leading-relaxed text-[#a6aab4]">
                {camError}
              </div>
            )}
            {flash && (
              <div className="pointer-events-none absolute inset-0 bg-white/25 transition-opacity duration-150 motion-reduce:hidden" />
            )}

            {/* Top-left minimal Live Cam pill; top-center stays 100% empty for perched Kairo */}
            <div className="absolute left-3 top-3 flex items-center gap-1.5 rounded-full border border-white/10 bg-[#0f0f0f]/80 px-2.5 py-1 text-[11px] font-medium text-[#f5f6f8]">
              <span className="h-1.5 w-1.5 rounded-full bg-[#38bdf8]" />
              <span>Live Cam</span>
            </div>

            {/* Top-right Snap + Close — 36px visual with 44px non-overlapping touch targets */}
            <div className="absolute right-2.5 top-2.5 flex items-center gap-2">
              <button
                type="button"
                onClick={() => void captureAndUpload(true)}
                aria-label="Snap camera frame"
                title="Snap frame now"
                className="relative flex h-9 w-9 touch-manipulation select-none items-center justify-center rounded-full border border-white/15 bg-[#0f0f0f]/85 text-[#f5f6f8] transition-[background-color,transform] duration-100 ease-out before:absolute before:-inset-1 before:content-[''] active:scale-[0.94] active:bg-[#21242b] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] [@media(hover:hover)_and_(pointer:fine)]:hover:bg-[#21242b]"
              >
                <Camera size={16} />
              </button>
              <button
                type="button"
                onClick={onClose}
                aria-label="Cancel video session"
                title="Cancel video session"
                className="relative flex h-9 w-9 touch-manipulation select-none items-center justify-center rounded-full border border-white/15 bg-[#0f0f0f]/85 text-[#f5f6f8] transition-[background-color,color,transform] duration-100 ease-out before:absolute before:-inset-1 before:content-[''] active:scale-[0.94] active:bg-[#2e1214] active:text-[#ff5555] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] [@media(hover:hover)_and_(pointer:fine)]:hover:bg-[#2e1214] [@media(hover:hover)_and_(pointer:fine)]:hover:text-[#ff5555]"
              >
                <X size={16} />
              </button>
            </div>

            {/* Bottom-left 5-bar live audio meter (GPU scaleY only) */}
            <div
              aria-hidden="true"
              className="absolute bottom-3 left-3 flex h-5 items-end gap-1 rounded-full bg-[#0f0f0f]/75 px-2.5 py-1"
            >
              {[0, 1, 2, 3, 4].map((i) => (
                <span
                  key={i}
                  ref={(el) => {
                    barRefs.current[i] = el;
                  }}
                  className="h-3 w-[3px] origin-bottom rounded-full bg-[#38bdf8]"
                  style={{ transform: "scaleY(0.25)" }}
                />
              ))}
            </div>

            {/* Bottom-right live captured frame thumbnail + size readout */}
            <div className="absolute bottom-3 right-3 flex max-w-[calc(100%-84px)] items-center gap-2 rounded-full border border-white/10 bg-[#0f0f0f]/80 py-0.5 pl-1 pr-2.5">
              {latestFrame && (
                <img
                  src={latestFrame.previewUrl}
                  alt="Captured frame preview"
                  className="h-5 w-7 shrink-0 rounded-[4px] border border-white/20 object-cover"
                />
              )}
              <span className="font-mono-tabular truncate text-[10.5px] text-[#a6aab4]">
                {latestFrame ? `Snapped · ~${latestFrame.kb} KB` : "Waiting for frame..."}
              </span>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
});
