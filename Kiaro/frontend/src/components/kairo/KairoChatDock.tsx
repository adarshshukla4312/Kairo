import {
  type MutableRefObject,
  forwardRef,
  useCallback,
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
} from "react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import {
  ArrowUp,
  CaretDown,
  Globe,
  Microphone,
  Plus,
  SlidersHorizontal,
  Stop,
  VideoCamera,
  X,
} from "@phosphor-icons/react";
import { transcribeAudio, uploadMedia } from "../../api/client";
import { optimizeImageForUpload } from "../../lib/imageOptimize";
import { KairoLiveTranscriber, type LiveTranscriberStatus } from "../../lib/liveTranscriber";
import {
  checkCapturePermissions,
  preflightMediaAccess,
  queryMediaPermission,
  stopMediaStream,
} from "../../lib/mediaPermissions";
import {
  type CaptureTriggerMode,
  type SpeechPhase,
  VoiceCaptureController,
} from "../../lib/voiceCapture";
import type { InputMode, STTTelemetry } from "../../types/kairo";
import { KairoOrb, type OrbMode } from "./KairoOrb";
import { KairoPillFluid } from "./KairoPillFluid";
import { KairoVideoStage, type CapturedFrameInfo, type KairoVideoStageHandle } from "./KairoVideoStage";

const EASE_OUT = [0.23, 1, 0.32, 1] as const;

function LiveVoiceEqualizer({ audioBandsRef }: { audioBandsRef: MutableRefObject<number[]> }) {
  const barRefs = useRef<(HTMLSpanElement | null)[]>([]);

  useEffect(() => {
    let rafId = 0;
    const smooth = [0.35, 0.5, 0.42, 0.32];
    const staticScale = [0.42, 0.78, 0.58, 0.36];
    let isVisible = !document.hidden;
    const reducedMql = window.matchMedia("(prefers-reduced-motion: reduce)");

    const drawStatic = () => {
      for (let i = 0; i < 4; i++) {
        const el = barRefs.current[i];
        if (el) el.style.transform = `scaleY(${staticScale[i]})`;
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
      const src = audioBandsRef.current;
      for (let i = 0; i < 4; i++) {
        const target = Math.max(0.24, Math.min(1, src[i] ?? 0.28));
        smooth[i] += (target - smooth[i]) * 0.32;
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
  }, [audioBandsRef]);

  return (
    <span aria-hidden="true" className="inline-flex h-4 shrink-0 items-end gap-[2.5px] pb-[1px]">
      {[0, 1, 2, 3].map((i) => (
        <span
          key={i}
          ref={(el) => {
            barRefs.current[i] = el;
          }}
          className="h-3.5 w-[2.5px] origin-bottom rounded-full bg-[#38bdf8]"
          style={{ transform: "scaleY(0.35)" }}
        />
      ))}
    </span>
  );
}

export interface QueryImageThumb {
  previewUrl: string;
  kb?: number;
  label?: string;
}

interface AttachedImage {
  id: string;
  previewUrl: string;
  mediaId?: string;
  kb?: number;
  uploading: boolean;
  error?: string;
  name: string;
}

export interface KairoChatDockHandle {
  startVoice: () => void;
  stopVoice: (submitResult?: boolean) => void;
  expandComposer: () => void;
}

export interface KairoSubmitPayload {
  query: string;
  input_mode: InputMode;
  media_id?: string | null;
  media_ids?: string[];
  has_captured_frame?: boolean;
  explicit_image_upload?: boolean;
  images?: QueryImageThumb[];
  stt?: STTTelemetry | null;
}

interface KairoChatDockProps {
  isRunning: boolean;
  stageText: string;
  hideRestingOrb?: boolean;
  onVoiceActiveChange?: (active: boolean) => void;
  onAbort: () => void;
  onSubmit: (payload: KairoSubmitPayload) => void;
}

function fileToDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(typeof reader.result === "string" ? reader.result : "");
    reader.onerror = () => reject(new Error("Failed to read image"));
    reader.readAsDataURL(file);
  });
}

export const KairoChatDock = forwardRef<KairoChatDockHandle, KairoChatDockProps>(function KairoChatDock(
  {
    isRunning,
    stageText,
    hideRestingOrb = false,
    onVoiceActiveChange,
    onAbort,
    onSubmit,
  },
  ref
) {
  const [text, setText] = useState("");
  const [expanded, setExpanded] = useState(false);
  const [videoArmed, setVideoArmed] = useState(false);
  const [listeningMode, setListeningMode] = useState<"none" | "voice" | "video">("none");
  const [speechPhase, setSpeechPhase] = useState<SpeechPhase>("waiting");
  const [captureTrigger, setCaptureTrigger] = useState<CaptureTriggerMode>("handsfree");
  const [sttLang, setSttLang] = useState<"en" | "auto">(() => {
    if (typeof window === "undefined") return "en";
    try {
      return window.localStorage.getItem("kairo.stt.lang") === "auto" ? "auto" : "en";
    } catch {
      return "en";
    }
  });
  const [isTranscribing, setIsTranscribing] = useState(false);
  const [liveFinal, setLiveFinal] = useState("");
  const [liveInterim, setLiveInterim] = useState("");
  const [liveSttStatus, setLiveSttStatus] = useState<LiveTranscriberStatus>("connecting");
  const [handoffTranscript, setHandoffTranscript] = useState("");
  const [voiceNotice, setVoiceNotice] = useState<string | null>(null);
  const [requestingPerm, setRequestingPerm] = useState<"none" | "mic" | "cam_mic">("none");
  const [camStream, setCamStream] = useState<MediaStream | null>(null);
  const [attachments, setAttachments] = useState<AttachedImage[]>([]);
  const [lightboxUrl, setLightboxUrl] = useState<string | null>(null);
  const [mobileOrbFirst, setMobileOrbFirst] = useState(
    typeof window !== "undefined" ? window.matchMedia("(max-width: 767px)").matches : false
  );
  const reducedMotion = useReducedMotion();

  const dockWrapperRef = useRef<HTMLDivElement | null>(null);
  const audioBandsRef = useRef<number[]>([0.2, 0.3, 0.25, 0.2, 0.15]);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const captureCtrlRef = useRef<VoiceCaptureController | null>(null);
  const liveTranscriberRef = useRef<KairoLiveTranscriber | null>(null);
  const liveFullRef = useRef("");
  const sttAbortRef = useRef<AbortController | null>(null);
  const capturedFrameRef = useRef<CapturedFrameInfo | null>(null);
  const videoStageRef = useRef<KairoVideoStageHandle | null>(null);

  // Synchronous capture refs prevent Hold-Space race conditions & stale closures
  const captureActiveRef = useRef(false);
  const awaitingPermissionRef = useRef(false);
  const releasedDuringPermissionRef = useRef(false);
  const captureTokenRef = useRef(0);
  const captureTriggerRef = useRef<CaptureTriggerMode>("handsfree");
  const listeningModeRef = useRef<"none" | "voice" | "video">("none");
  const camStreamRef = useRef<MediaStream | null>(null);
  const isTranscribingRef = useRef(false);
  const isRunningRef = useRef(isRunning);
  const videoArmedRef = useRef(videoArmed);
  const sttLangRef = useRef<"en" | "auto">(sttLang);
  const spaceHeldRef = useRef(false);
  const noticeTimerRef = useRef<number | null>(null);
  const onSubmitRef = useRef(onSubmit);

  isRunningRef.current = isRunning;
  videoArmedRef.current = videoArmed;
  sttLangRef.current = sttLang;
  onSubmitRef.current = onSubmit;

  const getCaptureController = useCallback(() => {
    if (!captureCtrlRef.current) {
      captureCtrlRef.current = new VoiceCaptureController();
    }
    return captureCtrlRef.current;
  }, []);

  const getLiveTranscriber = useCallback(() => {
    if (!liveTranscriberRef.current) {
      liveTranscriberRef.current = new KairoLiveTranscriber();
    }
    return liveTranscriberRef.current;
  }, []);

  const clearLiveTranscript = useCallback(() => {
    liveFullRef.current = "";
    setLiveFinal("");
    setLiveInterim("");
    setHandoffTranscript("");
    setLiveSttStatus("connecting");
  }, []);

  const toggleSttLang = useCallback(() => {
    setSttLang((prev) => {
      const next = prev === "en" ? "auto" : "en";
      try {
        window.localStorage.setItem("kairo.stt.lang", next);
      } catch {
        // ignore storage restrictions
      }
      return next;
    });
  }, []);

  const isFluidCapsule = isRunning || isTranscribing;
  const isVoicePill = listeningMode !== "none" || isTranscribing;

  useEffect(() => {
    onVoiceActiveChange?.(isVoicePill);
  }, [isVoicePill, onVoiceActiveChange]);

  const showNotice = useCallback((msg: string) => {
    setVoiceNotice(msg);
    if (noticeTimerRef.current) window.clearTimeout(noticeTimerRef.current);
    noticeTimerRef.current = window.setTimeout(() => setVoiceNotice(null), 3500);
  }, []);

  useEffect(() => {
    const mql = window.matchMedia("(max-width: 767px)");
    const onChange = (e: MediaQueryListEvent) => {
      if (!e.matches) setMobileOrbFirst(false);
    };
    mql.addEventListener("change", onChange);
    return () => {
      mql.removeEventListener("change", onChange);
      if (noticeTimerRef.current) window.clearTimeout(noticeTimerRef.current);
      sttAbortRef.current?.abort();
      liveTranscriberRef.current?.stop();
      stopMediaStream(camStreamRef.current);
      camStreamRef.current = null;
      captureCtrlRef.current?.dispose();
    };
  }, []);

  const handleFrameUploaded = useCallback((frame: CapturedFrameInfo) => {
    capturedFrameRef.current = frame;
  }, []);

  const handleToggleVideoArmed = useCallback(async () => {
    if (videoArmedRef.current) {
      setVideoArmed(false);
      return;
    }
    const camPerm = await queryMediaPermission("camera");
    if (camPerm === "unsupported") {
      showNotice("Camera requires HTTPS or localhost");
      return;
    }
    if (camPerm === "denied") {
      showNotice("Camera is blocked — allow camera access in browser site settings");
      return;
    }
    setVideoArmed(true);
  }, [showNotice]);

  const stopVoiceCapture = async (
    submitResult: boolean,
    reason: "manual" | "auto_silence" | "auto_timeout" | "auto_max" | "escape" = "manual"
  ) => {
    if (!captureActiveRef.current) return;

    // Keep the permission dialog alive when focus/pointer drops mid-prompt (user tapping "Allow").
    // Only explicit Escape cancels an in-flight permission prompt.
    if (awaitingPermissionRef.current) {
      if (reason === "escape") {
        captureTokenRef.current += 1;
        awaitingPermissionRef.current = false;
        releasedDuringPermissionRef.current = false;
        captureActiveRef.current = false;
        setRequestingPerm("none");
        stopMediaStream(camStreamRef.current);
        camStreamRef.current = null;
        setCamStream(null);
      } else if (submitResult) {
        releasedDuringPermissionRef.current = true;
      }
      return;
    }

    captureActiveRef.current = false;
    captureTokenRef.current += 1;

    const wasVideo = listeningModeRef.current === "video";
    const wasHold = captureTriggerRef.current === "hold";

    // Capture a fresh frame from the live video stream BEFORE deactivating KairoVideoStage
    const finalFramePromise =
      submitResult && wasVideo && videoStageRef.current
        ? videoStageRef.current.captureFrame(true)
        : Promise.resolve(null);

    const tailGraceMs = !submitResult
      ? 0
      : reason === "auto_silence" || reason === "auto_max"
        ? 0
        : wasHold
          ? 200
          : 110;

    if (!submitResult) {
      listeningModeRef.current = "none";
      setListeningMode("none");
      setSpeechPhase("waiting");
    }

    const captureRes = await getCaptureController().stop({ submit: submitResult, tailGraceMs });
    liveTranscriberRef.current?.stop();
    const frozenLiveText = liveFullRef.current.trim();
    const finalFrame = await finalFramePromise;

    listeningModeRef.current = "none";
    setListeningMode("none");
    setSpeechPhase("waiting");
    stopMediaStream(camStreamRef.current);
    camStreamRef.current = null;
    setCamStream(null);

    if (!submitResult) {
      capturedFrameRef.current = null;
      clearLiveTranscript();
      if (reason === "auto_timeout") {
        showNotice("No speech detected — tap Mic when you're ready");
      }
      return;
    }

    if (!captureRes || !captureRes.hadSpeech || captureRes.blob.size === 0) {
      capturedFrameRef.current = null;
      clearLiveTranscript();
      showNotice("Didn't hear any speech — try speaking a bit closer");
      return;
    }

    if (frozenLiveText) {
      setHandoffTranscript(frozenLiveText);
    }
    isTranscribingRef.current = true;
    setIsTranscribing(true);
    const sttCtrl = new AbortController();
    sttAbortRef.current = sttCtrl;

    try {
      const { text: transcript, stt } = await transcribeAudio(captureRes.blob, {
        language: sttLangRef.current,
        hint: wasVideo ? "live camera visual object description" : undefined,
        signal: sttCtrl.signal,
      });
      const clean = transcript.trim() || frozenLiveText;
      if (!clean) {
        capturedFrameRef.current = null;
        clearLiveTranscript();
        showNotice("Didn't catch clear speech — try speaking a bit closer");
        return;
      }

      const frame = finalFrame ?? capturedFrameRef.current;
      capturedFrameRef.current = null;
      clearLiveTranscript();

      // Low-confidence safety net: let user review/edit instead of blindly submitting garbled STT
      const lowConfidence = stt.avg_logprob < -0.75 || stt.no_speech_prob >= 0.55;
      if (lowConfidence) {
        setText(clean);
        if (wasVideo && frame) {
          setAttachments((prev) => [
            ...prev,
            {
              id: Math.random().toString(36).slice(2),
              previewUrl: frame.previewUrl,
              mediaId: frame.mediaId,
              kb: frame.kb,
              uploading: false,
              name: "Live camera frame",
            },
          ]);
        }
        setExpanded(true);
        showNotice("Low audio clarity — review or tap Send");
        window.setTimeout(() => textareaRef.current?.focus(), 80);
        return;
      }

      onSubmitRef.current({
        query: clean,
        input_mode: wasVideo ? "voice_video" : "voice",
        media_id: wasVideo ? (frame?.mediaId ?? null) : null,
        media_ids: wasVideo && frame?.mediaId ? [frame.mediaId] : [],
        has_captured_frame: wasVideo && Boolean(frame?.mediaId),
        images:
          wasVideo && frame
            ? [{ previewUrl: frame.previewUrl, kb: frame.kb, label: "Live camera frame" }]
            : undefined,
        stt,
      });
    } catch (err) {
      capturedFrameRef.current = null;
      clearLiveTranscript();
      if ((err as Error | undefined)?.name !== "AbortError") {
        if (frozenLiveText) {
          setText(frozenLiveText);
          setExpanded(true);
          showNotice("Using live captions — review or tap Send");
        } else {
          showNotice("Couldn't transcribe voice — check connection and try again");
        }
      }
    } finally {
      if (sttAbortRef.current === sttCtrl) {
        sttAbortRef.current = null;
      }
      isTranscribingRef.current = false;
      setIsTranscribing(false);
    }
  };

  const startVoiceCapture = async (triggerMode: CaptureTriggerMode = "handsfree") => {
    if (
      isRunningRef.current ||
      captureActiveRef.current ||
      awaitingPermissionRef.current ||
      isTranscribingRef.current
    ) {
      return;
    }
    captureActiveRef.current = true;
    releasedDuringPermissionRef.current = false;
    captureTokenRef.current += 1;
    const token = captureTokenRef.current;
    captureTriggerRef.current = triggerMode;
    setCaptureTrigger(triggerMode);

    const wantVideo = videoArmedRef.current;
    const mode = wantVideo ? "video" : "voice";
    setVoiceNotice(null);
    capturedFrameRef.current = null;

    const controller = getCaptureController();
    // Unlock AudioContext synchronously in gesture before awaiting permissions/getUserMedia (iOS Safari)
    controller.primeInGesture();

    // Check mic/camera permissions BEFORE entering the blurred listening/video UI.
    // While the browser permission prompt is open, Kairo stays calmly on the composer.
    const perms = await checkCapturePermissions(wantVideo);
    if (captureTokenRef.current !== token) {
      captureActiveRef.current = false;
      return;
    }
    if (perms.mic === "unsupported") {
      captureActiveRef.current = false;
      showNotice(wantVideo ? "Camera and microphone require HTTPS or localhost" : "Microphone requires HTTPS or localhost");
      return;
    }
    if (perms.mic === "denied") {
      captureActiveRef.current = false;
      showNotice("Microphone is blocked — allow mic access in browser site settings");
      return;
    }
    if (wantVideo && perms.camera === "denied") {
      captureActiveRef.current = false;
      setVideoArmed(false);
      showNotice("Camera is blocked — allow camera access or tap Mic for voice");
      return;
    }

    const needsPrompt = perms.mic !== "granted" || (wantVideo && perms.camera !== "granted");
    if (needsPrompt) {
      awaitingPermissionRef.current = true;
      setRequestingPerm(wantVideo ? "cam_mic" : "mic");
    }

    const preflight = await preflightMediaAccess(wantVideo, perms);
    awaitingPermissionRef.current = false;
    setRequestingPerm("none");

    if (captureTokenRef.current !== token) {
      if (preflight.ok) {
        stopMediaStream(preflight.micStream);
        stopMediaStream(preflight.camStream);
      }
      captureActiveRef.current = false;
      return;
    }

    if (!preflight.ok) {
      captureActiveRef.current = false;
      if (wantVideo && (preflight.reason === "cam_denied" || preflight.reason === "no_camera")) {
        setVideoArmed(false);
      }
      showNotice(preflight.message);
      return;
    }

    // If the user released Space/orb while tapping "Allow", seamlessly continue in hands-free mode.
    const effectiveTrigger: CaptureTriggerMode =
      releasedDuringPermissionRef.current && triggerMode === "hold" ? "handsfree" : triggerMode;
    releasedDuringPermissionRef.current = false;
    captureTriggerRef.current = effectiveTrigger;
    setCaptureTrigger(effectiveTrigger);

    // Permission is granted and streams are live — transition smoothly into listening/video mode.
    camStreamRef.current = preflight.camStream;
    setCamStream(preflight.camStream);
    listeningModeRef.current = mode;
    setListeningMode(mode);
    setSpeechPhase("waiting");
    setMobileOrbFirst(false);
    clearLiveTranscript();

    const liveTx = getLiveTranscriber();
    liveTx.start({
      language: sttLangRef.current,
      onTranscript: ({ finalText, interimText, fullText }) => {
        if (captureActiveRef.current && captureTokenRef.current === token) {
          liveFullRef.current = fullText;
          setLiveFinal(finalText);
          setLiveInterim(interimText);
        }
      },
      onStatus: (status) => {
        if (captureActiveRef.current && captureTokenRef.current === token) {
          setLiveSttStatus(status);
        }
      },
    });

    const started = await controller.start({
      triggerMode: effectiveTrigger,
      isVideo: mode === "video",
      existingStream: preflight.micStream,
      audioBandsRef,
      onPcmFrame: (samples, sampleRate) => {
        if (captureActiveRef.current && captureTokenRef.current === token) {
          liveTx.pushFloatSamples(samples, sampleRate);
        }
      },
      onSpeechPhase: (phase) => {
        if (captureActiveRef.current && captureTokenRef.current === token) {
          setSpeechPhase(phase);
        }
      },
      onAutoStop: (reason) => {
        if (!captureActiveRef.current || captureTokenRef.current !== token) return;
        spaceHeldRef.current = false;
        if (reason === "timeout_silent") {
          void stopVoiceRef.current(false, "auto_timeout");
        } else if (reason === "max_duration") {
          void stopVoiceRef.current(true, "auto_max");
        } else {
          void stopVoiceRef.current(true, "auto_silence");
        }
      },
      onError: (msg) => {
        if (captureTokenRef.current === token) {
          showNotice(msg);
        }
      },
    });

    if (!started && captureTokenRef.current === token) {
      liveTranscriberRef.current?.stop();
      stopMediaStream(camStreamRef.current);
      camStreamRef.current = null;
      setCamStream(null);
      clearLiveTranscript();
      captureActiveRef.current = false;
      listeningModeRef.current = "none";
      setListeningMode("none");
      setSpeechPhase("waiting");
    }
  };

  const startVoiceRef = useRef(startVoiceCapture);
  const stopVoiceRef = useRef(stopVoiceCapture);
  startVoiceRef.current = startVoiceCapture;
  stopVoiceRef.current = stopVoiceCapture;

  useImperativeHandle(
    ref,
    () => ({
      startVoice: () => void startVoiceRef.current("hold"),
      stopVoice: (submit = true) => void stopVoiceRef.current(submit, "manual"),
      expandComposer: () => {
        setExpanded(true);
        window.setTimeout(() => textareaRef.current?.focus(), 60);
      },
    }),
    []
  );

  // Hold Space outside text inputs to summon voice/video listening
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.code === "Escape") {
        if (captureActiveRef.current) {
          spaceHeldRef.current = false;
          void stopVoiceRef.current(false, "escape");
          return;
        }
        if (isTranscribingRef.current) {
          sttAbortRef.current?.abort();
          return;
        }
      }
      if (e.code !== "Space") return;
      const el = e.target as HTMLElement | null;
      const tag = el?.tagName;
      if (tag === "TEXTAREA" || tag === "INPUT" || tag === "BUTTON" || tag === "SELECT" || el?.isContentEditable) {
        return;
      }
      e.preventDefault();
      if (e.repeat || spaceHeldRef.current) return;
      spaceHeldRef.current = true;
      void startVoiceRef.current("hold");
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code !== "Space" || !spaceHeldRef.current) return;
      spaceHeldRef.current = false;
      e.preventDefault();
      void stopVoiceRef.current(true, "manual");
    };
    const onBlur = () => {
      // Browser permission popups steal window focus — keep the prompt alive and continue in hands-free mode.
      if (awaitingPermissionRef.current) {
        if (spaceHeldRef.current) {
          spaceHeldRef.current = false;
          releasedDuringPermissionRef.current = true;
        }
        return;
      }
      if (!spaceHeldRef.current) return;
      spaceHeldRef.current = false;
      void stopVoiceRef.current(true, "manual");
    };
    const onVisibilityChange = () => {
      // Ignore mobile OS permission sheets momentarily reporting document.hidden during permission grant.
      if (document.hidden && captureActiveRef.current && !awaitingPermissionRef.current) {
        spaceHeldRef.current = false;
        void stopVoiceRef.current(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", onBlur);
    document.addEventListener("visibilitychange", onVisibilityChange);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", onBlur);
      document.removeEventListener("visibilitychange", onVisibilityChange);
    };
  }, []);

  // Dismiss attachment lightbox with Escape
  useEffect(() => {
    if (!lightboxUrl) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setLightboxUrl(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [lightboxUrl]);

  // Collapse empty expanded composer when tapping outside the dock (e.g. mobile dismiss)
  useEffect(() => {
    const isEmpty = text.trim().length === 0 && attachments.length === 0;
    if (!expanded || isVoicePill || isRunning || !isEmpty || lightboxUrl) return;
    const onPointerDown = (e: PointerEvent) => {
      const root = dockWrapperRef.current;
      if (!root) return;
      if (!root.contains(e.target as Node)) {
        setExpanded(false);
      }
    };
    document.addEventListener("pointerdown", onPointerDown);
    return () => document.removeEventListener("pointerdown", onPointerDown);
  }, [expanded, isVoicePill, isRunning, text, attachments.length, lightboxUrl]);

  const handleAttachFiles = async (files: FileList | null) => {
    if (!files?.length) return;
    setExpanded(true);
    for (const file of Array.from(files).slice(0, 3)) {
      const tempId = Math.random().toString(36).slice(2);
      const previewUrl = await fileToDataUrl(file).catch(() => URL.createObjectURL(file));
      setAttachments((prev) => [
        ...prev,
        { id: tempId, previewUrl, uploading: true, name: file.name || "image" },
      ]);
      try {
        const optimized = await optimizeImageForUpload(file, file.name || "upload.jpg");
        const res = await uploadMedia(optimized.blob, optimized.filename);
        setAttachments((prev) =>
          prev.map((a) =>
            a.id === tempId
              ? {
                  ...a,
                  mediaId: res.media_id,
                  kb: res.stored_kb ?? res.raw_kb,
                  uploading: false,
                  error: undefined,
                }
              : a
          )
        );
      } catch {
        setAttachments((prev) =>
          prev.map((a) =>
            a.id === tempId ? { ...a, uploading: false, error: "Upload failed" } : a
          )
        );
        showNotice(`Could not upload ${file.name || "image"} — check backend connection`);
      }
    }
  };

  const handleSendText = () => {
    if (isRunning) return;
    if (attachments.some((a) => a.uploading)) {
      showNotice("Still uploading image — please wait a moment");
      return;
    }
    const failed = attachments.filter((a) => a.error || !a.mediaId);
    if (failed.length > 0) {
      showNotice("Remove failed image attachments before sending");
      return;
    }

    const ready = attachments.filter((a): a is AttachedImage & { mediaId: string } => Boolean(a.mediaId));
    const clean = text.trim() || (ready.length > 0 ? "Describe what you see in this image." : "");
    if (!clean) return;

    onSubmit({
      query: clean,
      input_mode: "text",
      media_id: ready[0]?.mediaId ?? null,
      media_ids: ready.map((a) => a.mediaId),
      has_captured_frame: ready.length > 0,
      explicit_image_upload: ready.length > 0,
      images:
        ready.length > 0
          ? ready.map((a) => ({ previewUrl: a.previewUrl, kb: a.kb, label: a.name }))
          : undefined,
    });
    setText("");
    setAttachments([]);
    setExpanded(false);
  };

  const orbMode: OrbMode = isRunning || isTranscribing
    ? "ducked"
    : listeningMode === "video"
    ? "listening-video"
    : listeningMode === "voice"
    ? "listening-voice"
    : mobileOrbFirst
    ? "orb-floating"
    : expanded
    ? "peek-expanded"
    : "peek-collapsed";

  const showDockOrb = !hideRestingOrb || isVoicePill || isRunning;
  const hasText = text.trim().length > 0 || attachments.length > 0;
  const isUploading = attachments.some((a) => a.uploading);
  const showMobileOrbFirst = mobileOrbFirst && !isFluidCapsule && listeningMode === "none" && !hideRestingOrb;

  const enterInitial = reducedMotion ? { opacity: 0 } : { opacity: 0, y: 6, scale: 0.96 };
  const enterAnimate = { opacity: 1, y: 0, scale: 1 };
  const exitState = reducedMotion
    ? { opacity: 0, pointerEvents: "none" as const, transition: { duration: 0.12, ease: EASE_OUT } }
    : {
        opacity: 0,
        y: 6,
        scale: 0.96,
        pointerEvents: "none" as const,
        transition: { duration: 0.16, ease: EASE_OUT },
      };
  const enterTransition = { duration: reducedMotion ? 0.12 : 0.22, ease: EASE_OUT };

  return (
    <div className={`pointer-events-none relative flex w-full flex-col items-center pt-4 ${isVoicePill ? "z-[60]" : ""}`}>
      {/* Dimmed & blurred focus backdrop when Kairo voice/video mode is active */}
      <AnimatePresence initial={false}>
        {isVoicePill && (
          <motion.div
            key="voice-backdrop"
            aria-hidden="true"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{
              opacity: 0,
              pointerEvents: "none",
              transition: { duration: reducedMotion ? 0.1 : 0.16, ease: EASE_OUT },
            }}
            transition={{ duration: reducedMotion ? 0.1 : 0.2, ease: EASE_OUT }}
            onClick={() => {
              if (listeningMode !== "none") {
                spaceHeldRef.current = false;
                void stopVoiceCapture(false, "manual");
              } else if (isTranscribingRef.current) {
                sttAbortRef.current?.abort();
              }
            }}
            className="pointer-events-auto fixed inset-0 z-40 touch-none overscroll-none bg-black/55 backdrop-blur-[6px]"
          />
        )}
      </AnimatePresence>

      <div
        ref={dockWrapperRef}
        className={`pointer-events-auto relative flex w-full max-w-[480px] flex-col items-center ${
          isVoicePill ? "z-50" : ""
        }`}
      >
        {/* Kairo WebGL Orb anchored cleanly at fixed base size with GPU-only transforms */}
        {showDockOrb && (
          <KairoOrb
            mode={orbMode}
            typingGaze={expanded && text.length > 0}
            audioBandsRef={audioBandsRef}
            trayOffsetPx={0}
            onClick={() => {
              if (mobileOrbFirst) setMobileOrbFirst(false);
              else if (!expanded && !isVoicePill) {
                setExpanded(true);
                window.setTimeout(() => textareaRef.current?.focus(), 60);
              }
            }}
            onHoldStart={() => void startVoiceCapture("hold")}
            onHoldEnd={() => void stopVoiceCapture(true, "manual")}
          />
        )}

        {/* Pre-Armed Live Video Card (absolutely anchored above the pill so dock height never jumps) */}
        <KairoVideoStage
          ref={videoStageRef}
          active={listeningMode === "video"}
          externalStream={camStream}
          audioBandsRef={audioBandsRef}
          onFrameUploaded={handleFrameUploaded}
          onClose={() => void stopVoiceCapture(false)}
        />

        {/* Interruptible GPU state switcher: Fluid Capsule <-> Listening Pill <-> Mobile Orb Spacer <-> Composer */}
        <div className="relative z-20 flex w-full flex-col items-center">
          {/* Live Deepgram Transcript Stage (subtle Dessq-inspired two-tone caption slot, zero layout shift) */}
          <AnimatePresence initial={false}>
            {(listeningMode !== "none" || (isTranscribing && Boolean(handoffTranscript))) && (
              <motion.div
                key="live-transcript-stage"
                aria-live="polite"
                initial={reducedMotion ? { opacity: 0 } : { opacity: 0, y: 6, scale: 0.985 }}
                animate={
                  isTranscribing
                    ? { opacity: 0.78, y: 0, scale: 0.985 }
                    : { opacity: 1, y: 0, scale: 1 }
                }
                exit={
                  reducedMotion
                    ? { opacity: 0, pointerEvents: "none", transition: { duration: 0.1 } }
                    : { opacity: 0, y: 4, scale: 0.985, pointerEvents: "none", transition: { duration: 0.16, ease: EASE_OUT } }
                }
                transition={{ duration: reducedMotion ? 0.1 : 0.22, ease: EASE_OUT }}
                className="mb-3 flex min-h-[44px] w-full max-w-[420px] flex-col items-center justify-center rounded-[18px] border border-white/[0.08] bg-[#0b0d12]/72 px-4 py-2.5 text-center backdrop-blur-md"
              >
                {handoffTranscript && isTranscribing ? (
                  <p
                    dir="auto"
                    className="line-clamp-3 text-balance text-[14.5px] font-medium leading-[1.45] tracking-[-0.01em] text-[#d6d9e0]"
                  >
                    {handoffTranscript}
                  </p>
                ) : liveFinal || liveInterim ? (
                  <p
                    dir="auto"
                    className="line-clamp-3 text-balance text-[15px] font-medium leading-[1.45] tracking-[-0.01em]"
                  >
                    {liveFinal && <span className="text-[#f5f6f8]">{liveFinal}</span>}
                    {liveFinal && liveInterim && " "}
                    {liveInterim && <span className="text-[#9aa2b3]">{liveInterim}</span>}
                  </p>
                ) : (
                  <p className="inline-flex items-center gap-2 text-[13px] text-[#9aa2b3]">
                    <span
                      aria-hidden="true"
                      className={`h-1.5 w-1.5 rounded-full bg-[#38bdf8] ${
                        reducedMotion ? "" : "animate-pulse"
                      }`}
                    />
                    <span>
                      {liveSttStatus === "unavailable"
                        ? "Listening — words appear when you finish"
                        : liveSttStatus === "live"
                          ? "Speak now…"
                          : "Connecting live captions…"}
                    </span>
                  </p>
                )}
              </motion.div>
            )}
          </AnimatePresence>

          <AnimatePresence initial={false} mode="popLayout">
            {isFluidCapsule ? (
              <motion.div
                key="fluid-capsule"
                initial={enterInitial}
                animate={enterAnimate}
                exit={exitState}
                transition={enterTransition}
                className="flex w-full max-w-[360px] origin-bottom justify-center"
              >
                <KairoPillFluid
                  key="kairo-fluid-pill"
                  stage={isRunning ? stageText || "Routing..." : "Transcribing..."}
                  settling={isRunning && stageText === "Done"}
                  showStop={isRunning}
                  onStop={onAbort}
                />
              </motion.div>
            ) : listeningMode !== "none" ? (
              <motion.div
                key="listening-pill"
                initial={enterInitial}
                animate={enterAnimate}
                exit={exitState}
                transition={enterTransition}
                className="relative w-full max-w-[380px] origin-bottom"
              >
                {/* Subtle energy-reactive cobalt breath glow behind the listening pill */}
                <span
                  aria-hidden="true"
                  className={`pointer-events-none absolute -inset-x-3 -inset-y-2 -z-10 rounded-[32px] bg-[radial-gradient(ellipse_at_center,rgba(56,189,248,0.22),rgba(22,74,255,0.12)_48%,transparent_76%)] blur-md transition-[opacity,transform] duration-200 ease-out motion-reduce:transform-none motion-reduce:transition-none ${
                    speechPhase === "speaking" ? "scale-[1.03] opacity-100" : "scale-100 opacity-35"
                  }`}
                />
                <div
                  className="kairo-dock-bar relative flex h-[48px] w-full flex-col justify-center overflow-hidden rounded-[24px] px-3.5 py-0"
                  style={{
                    transition: "background-color 180ms ease, border-color 180ms ease, box-shadow 180ms ease",
                  }}
                >
                  <div className="flex h-full items-center justify-between gap-2">
                    <div className="flex min-w-0 items-center gap-2">
                      <span
                        className={`h-2 w-2 shrink-0 rounded-full transition-colors duration-150 ${
                          speechPhase === "speaking" ? "bg-[#33d17a]" : "bg-[#ff5555]"
                        }`}
                      />
                      <LiveVoiceEqualizer audioBandsRef={audioBandsRef} />
                      <span className="truncate text-[13px] font-medium text-[#f5f6f8]">
                        {speechPhase === "speaking" ? (
                          listeningMode === "video" ? "Hearing you + Cam..." : "Hearing you..."
                        ) : speechPhase === "quiet_nudge" ? (
                          "Speak clearly..."
                        ) : listeningMode === "video" ? (
                          "Listening + Live Cam..."
                        ) : captureTrigger === "hold" ? (
                          <>
                            <span className="hidden [@media(hover:hover)_and_(pointer:fine)]:inline">
                              Release Space to send
                            </span>
                            <span className="inline [@media(hover:hover)_and_(pointer:fine)]:hidden">
                              Release to send
                            </span>
                          </>
                        ) : (
                          "Listening..."
                        )}
                      </span>
                    </div>
                    <div className="flex shrink-0 items-center gap-1.5">
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          e.currentTarget.blur();
                          toggleSttLang();
                        }}
                        aria-label={`Voice language: ${sttLang === "en" ? "English" : "Auto-detect"}. Tap to switch.`}
                        title={sttLang === "en" ? "English STT (tap for Auto multilingual)" : "Auto multilingual STT (tap for English)"}
                        className="font-mono-tabular relative inline-flex h-[32px] shrink-0 touch-manipulation select-none items-center gap-1 rounded-full border border-white/12 bg-[#1c1f27] px-2 text-[10.5px] font-medium uppercase tracking-[0.04em] text-[#a6aab4] transition-[background-color,color,transform] duration-100 ease-out before:absolute before:-inset-1.5 before:content-[''] active:scale-[0.94] active:text-[#f5f6f8] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] [@media(hover:hover)_and_(pointer:fine)]:hover:text-[#f5f6f8]"
                      >
                        <Globe size={12} />
                        <span>{sttLang === "en" ? "EN" : "Auto"}</span>
                      </button>
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          e.currentTarget.blur();
                          spaceHeldRef.current = false;
                          void stopVoiceCapture(false, "manual");
                        }}
                        aria-label="Cancel voice recording"
                        title="Cancel"
                        className="relative flex h-[36px] w-[36px] shrink-0 touch-manipulation select-none items-center justify-center rounded-full bg-[#21242c] text-[#a6aab4] transition-[background-color,color,transform] duration-100 ease-out before:absolute before:-inset-1 before:content-[''] active:scale-[0.94] active:text-[#f5f6f8] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] [@media(hover:hover)_and_(pointer:fine)]:hover:text-[#f5f6f8]"
                      >
                        <X size={15} />
                      </button>
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          e.currentTarget.blur();
                          spaceHeldRef.current = false;
                          void stopVoiceCapture(true, "manual");
                        }}
                        aria-label="Finish speaking and send"
                        title="Finish speaking"
                        className="relative flex h-[36px] w-[36px] shrink-0 touch-manipulation select-none items-center justify-center rounded-full bg-[#ff5555] text-[#f5f6f8] transition-transform duration-100 ease-out before:absolute before:-inset-1 before:content-[''] active:scale-[0.94] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff]"
                      >
                        <Stop weight="fill" size={14} />
                      </button>
                    </div>
                  </div>
                </div>
              </motion.div>
            ) : showMobileOrbFirst ? (
              <motion.div
                key="mobile-orb-spacer"
                initial={reducedMotion ? { opacity: 0 } : { opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                exit={
                  reducedMotion
                    ? { opacity: 0, pointerEvents: "none", transition: { duration: 0.1 } }
                    : { opacity: 0, y: 8, pointerEvents: "none", transition: { duration: 0.16, ease: EASE_OUT } }
                }
                transition={{ duration: reducedMotion ? 0.1 : 0.2, ease: EASE_OUT }}
                className="h-[156px] w-full origin-bottom"
              />
            ) : !expanded ? (
              <motion.div
                key="composer-collapsed"
                initial={enterInitial}
                animate={enterAnimate}
                exit={exitState}
                transition={enterTransition}
                className="w-full origin-bottom"
              >
                <div
                  onClick={() => {
                    setExpanded(true);
                    window.setTimeout(() => textareaRef.current?.focus(), 40);
                  }}
                  className="kairo-dock-bar relative flex h-[54px] w-full cursor-text flex-col justify-center overflow-hidden rounded-[27px] px-4 py-2"
                  style={{
                    transition: "background-color 180ms ease, border-color 180ms ease, box-shadow 180ms ease",
                  }}
                >
                  <div className="flex h-full items-center justify-between gap-2">
                    <span className="truncate pl-1 text-[13.5px] text-[#828794]">
                      {videoArmed ? (
                        <>
                          <span className="hidden [@media(hover:hover)_and_(pointer:fine)]:inline">
                            Video armed — hold Space or tap Mic
                          </span>
                          <span className="inline [@media(hover:hover)_and_(pointer:fine)]:hidden">
                            Video armed — tap Mic to talk
                          </span>
                        </>
                      ) : (
                        "Ask Kairo anything..."
                      )}
                    </span>
                    <div className="flex shrink-0 items-center gap-2" onClick={(e) => e.stopPropagation()}>
                      <button
                        type="button"
                        onClick={(e) => {
                          e.currentTarget.blur();
                          void handleToggleVideoArmed();
                        }}
                        aria-label={videoArmed ? "Disarm live camera" : "Arm live camera for voice"}
                        aria-pressed={videoArmed}
                        title={videoArmed ? "Disarm camera" : "Arm live camera for voice"}
                        className={`relative flex h-[36px] w-[36px] touch-manipulation select-none items-center justify-center rounded-full transition-[background-color,color,transform] duration-100 ease-out before:absolute before:-inset-1 before:content-[''] active:scale-[0.94] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] ${
                          videoArmed
                            ? "bg-[#f5f6f8] text-[#0f0f0f]"
                            : "bg-[#21242c] text-[#a6aab4] [@media(hover:hover)_and_(pointer:fine)]:hover:text-[#f5f6f8]"
                        }`}
                      >
                        <VideoCamera size={16} weight={videoArmed ? "fill" : "regular"} />
                      </button>
                      <button
                        type="button"
                        onContextMenu={(e) => e.preventDefault()}
                        aria-busy={requestingPerm !== "none"}
                        onClick={(e) => {
                          e.currentTarget.blur();
                          void startVoiceCapture("handsfree");
                        }}
                        aria-label={requestingPerm !== "none" ? "Waiting for permission" : "Start voice input"}
                        title="Voice input (tap to speak, or hold Space)"
                        className={`relative flex h-[36px] w-[36px] touch-manipulation select-none items-center justify-center rounded-full bg-[#0007cd] text-[#f5f6f8] transition-[background-color,transform] duration-100 ease-out before:absolute before:-inset-1 before:content-[''] active:scale-[0.94] active:bg-[#0005a3] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] [@media(hover:hover)_and_(pointer:fine)]:hover:bg-[#1422e8] ${
                          requestingPerm !== "none" && !reducedMotion ? "animate-pulse" : ""
                        }`}
                      >
                        <Microphone size={16} />
                      </button>
                    </div>
                  </div>
                </div>
              </motion.div>
            ) : (
              <motion.div
                key="composer-expanded"
                initial={enterInitial}
                animate={enterAnimate}
                exit={exitState}
                transition={enterTransition}
                className="flex w-full origin-bottom flex-col items-center"
              >
                {/* Sliding Attachment Tray */}
                <AnimatePresence initial={false}>
                  {attachments.length > 0 && (
                    <motion.div
                      key="attachment-tray"
                      initial={reducedMotion ? { opacity: 0 } : { opacity: 0, y: 10, scale: 0.96 }}
                      animate={{ opacity: 1, y: 0, scale: 1 }}
                      exit={
                        reducedMotion
                          ? { opacity: 0, pointerEvents: "none", transition: { duration: 0.1 } }
                          : {
                              opacity: 0,
                              y: 8,
                              scale: 0.96,
                              pointerEvents: "none",
                              transition: { duration: 0.15, ease: EASE_OUT },
                            }
                      }
                      transition={{ duration: reducedMotion ? 0.1 : 0.2, ease: EASE_OUT }}
                      className="flex h-[76px] w-[calc(100%-24px)] max-w-[456px] origin-bottom items-center gap-3 overflow-x-auto overscroll-x-contain rounded-t-[16px] border border-b-0 border-white/10 bg-[#141518] px-3.5 pt-1"
                    >
                      {attachments.map((att) => (
                        <div
                          key={att.id}
                          className={`group relative h-[48px] w-[48px] shrink-0 rounded-[8px] border ${
                            att.error ? "border-[#ff5555]" : "border-white/15"
                          }`}
                        >
                          <button
                            type="button"
                            onClick={() => setLightboxUrl(att.previewUrl)}
                            aria-label={`Preview ${att.name}`}
                            className="relative h-full w-full touch-manipulation select-none overflow-hidden rounded-[7px] transition-transform duration-100 active:scale-[0.96] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff]"
                          >
                            <img
                              src={att.previewUrl}
                              alt={att.name}
                              className={`h-full w-full object-cover ${att.uploading ? "opacity-55" : ""}`}
                            />
                            {att.uploading && (
                              <div className="pointer-events-none absolute inset-0 flex items-center justify-center bg-black/50 text-[9px] font-medium text-[#f5f6f8]">
                                ...
                              </div>
                            )}
                            {att.error && (
                              <div className="pointer-events-none absolute inset-0 flex items-center justify-center bg-[#2e1214]/80 text-[9px] font-medium text-[#ff5555]">
                                Err
                              </div>
                            )}
                            {att.kb && !att.uploading && !att.error && (
                              <span className="font-mono-tabular pointer-events-none absolute inset-x-0 bottom-0 bg-black/65 text-center text-[8.5px] leading-tight text-[#d2d6df]">
                                {att.kb}KB
                              </span>
                            )}
                          </button>
                          <button
                            type="button"
                            onClick={() => {
                              setAttachments((prev) => prev.filter((x) => x.id !== att.id));
                            }}
                            aria-label={`Remove ${att.name}`}
                            className="absolute -right-2 -top-2 z-10 flex h-6 w-6 touch-manipulation select-none items-center justify-center rounded-full border border-white/20 bg-[#141518] text-white opacity-100 transition-[opacity,background-color,transform] duration-100 before:absolute before:-inset-2.5 before:content-[''] active:scale-[0.92] active:bg-[#2e1214] focus-visible:opacity-100 focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#638cff] [@media(hover:hover)_and_(pointer:fine)]:opacity-0 [@media(hover:hover)_and_(pointer:fine)]:group-hover:opacity-100 [@media(hover:hover)_and_(pointer:fine)]:hover:bg-[#2e1214]"
                          >
                            <X size={11} weight="bold" />
                          </button>
                        </div>
                      ))}
                    </motion.div>
                  )}
                </AnimatePresence>

                <div
                  className="kairo-dock-bar is-expanded relative flex min-h-[118px] w-full flex-col justify-between overflow-hidden rounded-[22px] px-4 py-3"
                  style={{
                    transition: "background-color 180ms ease, border-color 180ms ease, box-shadow 180ms ease",
                  }}
                >
                  <button
                    type="button"
                    onClick={() => setExpanded(false)}
                    aria-label="Collapse composer"
                    title="Collapse"
                    className="absolute right-2.5 top-2.5 z-10 flex h-8 w-8 touch-manipulation select-none items-center justify-center rounded-full text-[#828794] transition-[background-color,color,transform] duration-100 ease-out before:absolute before:-inset-2 before:content-[''] active:scale-[0.92] active:bg-[#21242c] active:text-[#f5f6f8] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] [@media(hover:hover)_and_(pointer:fine)]:hover:bg-[#21242c] [@media(hover:hover)_and_(pointer:fine)]:hover:text-[#f5f6f8]"
                  >
                    <CaretDown size={16} weight="bold" />
                  </button>

                  <textarea
                    ref={textareaRef}
                    value={text}
                    rows={2}
                    enterKeyHint="send"
                    onChange={(e) => setText(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                        e.preventDefault();
                        handleSendText();
                      } else if (e.key === "Escape" && !text.trim() && attachments.length === 0) {
                        setExpanded(false);
                      }
                    }}
                    placeholder={
                      videoArmed
                        ? "Video armed — tap Mic to talk live, or type here..."
                        : "Ask Kairo anything..."
                    }
                    className="max-h-[38dvh] w-full resize-none overflow-y-auto overscroll-contain bg-transparent pr-9 text-[16px] leading-relaxed text-[#f5f6f8] placeholder-[#828794] focus:outline-none [@media(hover:hover)_and_(pointer:fine)]:text-[14px]"
                  />

                  <div className="mt-2 flex items-center justify-between">
                    <div className="flex items-center gap-3">
                      <button
                        type="button"
                        onClick={() => fileInputRef.current?.click()}
                        aria-label="Attach image"
                        title="Attach image"
                        className="relative flex h-9 w-9 touch-manipulation select-none items-center justify-center rounded-full bg-[#21242c] text-[#a6aab4] transition-[background-color,color,transform] duration-100 ease-out before:absolute before:-inset-1 before:content-[''] active:scale-[0.94] active:text-[#f5f6f8] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] [@media(hover:hover)_and_(pointer:fine)]:hover:text-[#f5f6f8]"
                      >
                        <Plus size={16} />
                      </button>
                      <span
                        title="Automatic adaptive routing"
                        className="inline-flex items-center gap-1.5 text-[12.5px] font-medium text-[#828794]"
                      >
                        <SlidersHorizontal size={14} />
                        <span>Auto</span>
                      </span>
                    </div>

                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={(e) => {
                          e.currentTarget.blur();
                          void handleToggleVideoArmed();
                        }}
                        aria-label={videoArmed ? "Disarm live camera" : "Arm live camera for voice"}
                        aria-pressed={videoArmed}
                        title={videoArmed ? "Disarm camera" : "Arm live camera for voice"}
                        className={`relative flex h-[36px] w-[36px] touch-manipulation select-none items-center justify-center rounded-full transition-[background-color,color,transform] duration-100 ease-out before:absolute before:-inset-1 before:content-[''] active:scale-[0.94] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] ${
                          videoArmed
                            ? "bg-[#f5f6f8] text-[#0f0f0f]"
                            : "bg-[#21242c] text-[#a6aab4] [@media(hover:hover)_and_(pointer:fine)]:hover:text-[#f5f6f8]"
                        }`}
                      >
                        <VideoCamera size={16} weight={videoArmed ? "fill" : "regular"} />
                      </button>
                      {hasText ? (
                        <button
                          type="button"
                          onClick={handleSendText}
                          disabled={isUploading}
                          aria-label={isUploading ? "Uploading image" : "Send message"}
                          title={isUploading ? "Uploading image..." : "Send"}
                          className="relative flex h-[36px] w-[36px] touch-manipulation select-none items-center justify-center rounded-full bg-[#0007cd] text-[#f5f6f8] transition-[background-color,transform] duration-100 ease-out before:absolute before:-inset-1 before:content-[''] active:scale-[0.94] active:bg-[#0005a3] disabled:opacity-45 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] [@media(hover:hover)_and_(pointer:fine)]:hover:bg-[#1422e8]"
                        >
                          <ArrowUp size={16} weight="bold" />
                        </button>
                      ) : (
                        <button
                          type="button"
                          onContextMenu={(e) => e.preventDefault()}
                          aria-busy={requestingPerm !== "none"}
                          onClick={(e) => {
                            e.currentTarget.blur();
                            void startVoiceCapture("handsfree");
                          }}
                          aria-label={requestingPerm !== "none" ? "Waiting for permission" : "Start voice input"}
                          title="Voice input (tap to speak, or hold Space)"
                          className={`relative flex h-[36px] w-[36px] touch-manipulation select-none items-center justify-center rounded-full bg-[#0007cd] text-[#f5f6f8] transition-[background-color,transform] duration-100 ease-out before:absolute before:-inset-1 before:content-[''] active:scale-[0.94] active:bg-[#0005a3] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] [@media(hover:hover)_and_(pointer:fine)]:hover:bg-[#1422e8] ${
                            requestingPerm !== "none" && !reducedMotion ? "animate-pulse" : ""
                          }`}
                        >
                          <Microphone size={16} />
                        </button>
                      )}
                    </div>
                  </div>
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </div>
      </div>

      {requestingPerm !== "none" ? (
        <p className="relative z-50 mt-2.5 flex items-center justify-center gap-2 text-center text-[12px] text-[#8cb0ff]" role="status" aria-live="polite">
          <span aria-hidden="true" className={`h-1.5 w-1.5 rounded-full bg-[#638cff] ${reducedMotion ? "" : "animate-pulse"}`} />
          <span>
            {requestingPerm === "cam_mic"
              ? "Allow camera & microphone access to start…"
              : "Allow microphone access to start…"}
          </span>
        </p>
      ) : voiceNotice ? (
        <p className="relative z-50 mt-2.5 text-center text-[12px] text-[#f5f6f8]" role="status" aria-live="polite">
          {voiceNotice}
        </p>
      ) : !isRunning && !isVoicePill ? (
        <p className="mt-2.5 flex items-center justify-center gap-1.5 text-[12px] text-[#a6aab4]">
          {showMobileOrbFirst ? (
            <span>
              {videoArmed ? "Tap to type · Hold orb for voice + cam" : "Tap to type · Hold orb to speak"}
            </span>
          ) : (
            <>
              <span className="hidden items-center gap-1.5 [@media(hover:hover)_and_(pointer:fine)]:flex">
                <span>Hold</span>
                <kbd className="font-mono-tabular rounded-[5px] border border-white/22 bg-[#1a1c22] px-1.5 py-0.5 text-[11px] font-medium leading-none text-[#f5f6f8]">
                  Space
                </kbd>
                <span>{videoArmed ? "for voice + live camera search" : "to use voice search"}</span>
              </span>
              <span className="inline [@media(hover:hover)_and_(pointer:fine)]:hidden">
                {videoArmed ? "Tap Mic for voice + live camera" : "Tap Mic to speak · Hold orb for voice"}
              </span>
            </>
          )}
        </p>
      ) : null}

      <input
        ref={fileInputRef}
        type="file"
        accept="image/*"
        multiple
        className="hidden"
        onChange={(e) => {
          void handleAttachFiles(e.target.files);
          e.target.value = "";
        }}
      />

      <AnimatePresence initial={false}>
        {lightboxUrl && (
          <motion.div
            key="attachment-lightbox"
            role="dialog"
            aria-modal="true"
            aria-label="Attachment preview"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{
              opacity: 0,
              pointerEvents: "none",
              transition: { duration: reducedMotion ? 0.1 : 0.16, ease: EASE_OUT },
            }}
            transition={{ duration: reducedMotion ? 0.1 : 0.2, ease: EASE_OUT }}
            onClick={() => setLightboxUrl(null)}
            className="pointer-events-auto fixed inset-0 z-[70] flex items-center justify-center overscroll-contain bg-black/85 p-[max(1.25rem,env(safe-area-inset-top))] pb-[max(1.25rem,env(safe-area-inset-bottom))]"
          >
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                setLightboxUrl(null);
              }}
              aria-label="Close preview"
              className="fixed right-[max(1rem,env(safe-area-inset-right))] top-[max(1rem,env(safe-area-inset-top))] z-10 flex h-11 w-11 touch-manipulation select-none items-center justify-center rounded-full border border-white/20 bg-[#181a1f]/90 text-[#f5f6f8] transition-[background-color,transform] duration-100 active:scale-[0.94] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#638cff] [@media(hover:hover)_and_(pointer:fine)]:hover:bg-[#21242b]"
            >
              <X size={20} />
            </button>
            <motion.img
              src={lightboxUrl}
              alt="Attachment preview"
              initial={reducedMotion ? { opacity: 0 } : { opacity: 0, scale: 0.96 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={
                reducedMotion
                  ? { opacity: 0 }
                  : { opacity: 0, scale: 0.96, transition: { duration: 0.14, ease: EASE_OUT } }
              }
              transition={{ duration: reducedMotion ? 0.1 : 0.2, ease: EASE_OUT }}
              onClick={(e) => e.stopPropagation()}
              className="max-h-[82dvh] max-w-[92vw] rounded-xl border border-white/15 object-contain"
            />
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
});
