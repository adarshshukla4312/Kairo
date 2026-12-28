/**
 * Pre-flight browser permission checks and single-prompt stream acquisition
 * for microphone and camera capture (avoids UI flicker and overlapping popups).
 */
export type MediaPermState = "granted" | "prompt" | "denied" | "unsupported";

export interface CapturePermissionStatus {
  mic: MediaPermState;
  camera: MediaPermState;
}

export type PreflightMediaResult =
  | {
      ok: true;
      micStream: MediaStream;
      camStream: MediaStream | null;
      prompted: boolean;
    }
  | {
      ok: false;
      reason: "https" | "mic_denied" | "cam_denied" | "no_camera" | "unavailable";
      message: string;
    };

const MIC_CONSTRAINTS: MediaTrackConstraints = {
  echoCancellation: true,
  noiseSuppression: true,
  autoGainControl: true,
  channelCount: { ideal: 1 },
  sampleRate: { ideal: 16_000 },
};

const CAM_CONSTRAINTS: MediaTrackConstraints = {
  facingMode: { ideal: "environment" },
  width: { ideal: 1280 },
  height: { ideal: 720 },
};

export function isMediaCaptureSupported(): boolean {
  return typeof navigator !== "undefined" && Boolean(navigator.mediaDevices?.getUserMedia);
}

/**
 * Query current permission state without triggering a browser prompt.
 * Safari/older browsers that lack Permissions API for camera/microphone safely return "prompt".
 */
export async function queryMediaPermission(kind: "microphone" | "camera"): Promise<MediaPermState> {
  if (!isMediaCaptureSupported()) return "unsupported";
  try {
    if (!navigator.permissions?.query) return "prompt";
    const status = await navigator.permissions.query({ name: kind as PermissionName });
    if (status.state === "granted" || status.state === "denied" || status.state === "prompt") {
      return status.state;
    }
    return "prompt";
  } catch {
    return "prompt";
  }
}

export async function checkCapturePermissions(includeCamera: boolean): Promise<CapturePermissionStatus> {
  if (!includeCamera) {
    return { mic: await queryMediaPermission("microphone"), camera: "prompt" };
  }
  const [mic, camera] = await Promise.all([
    queryMediaPermission("microphone"),
    queryMediaPermission("camera"),
  ]);
  return { mic, camera };
}

export function stopMediaStream(stream: MediaStream | null | undefined): void {
  if (!stream) return;
  stream.getTracks().forEach((track) => {
    try {
      track.stop();
    } catch {
      // ignore already-stopped tracks
    }
  });
}

async function getUserMediaWithFallback(constraints: {
  audio: boolean | MediaTrackConstraints;
  video: boolean | MediaTrackConstraints;
}): Promise<MediaStream> {
  try {
    return await navigator.mediaDevices.getUserMedia(constraints);
  } catch (err) {
    const name = (err as DOMException | undefined)?.name;
    if (name === "OverconstrainedError" || name === "TypeError") {
      return navigator.mediaDevices.getUserMedia({
        audio: Boolean(constraints.audio),
        video: Boolean(constraints.video),
      });
    }
    throw err;
  }
}

/**
 * Acquire mic (and optionally camera) streams BEFORE Kairo enters the listening/video UI.
 * - Fails fast in <1 ms if already denied so the screen never blurs or flickers.
 * - When both mic and camera are needed, requests a single combined dialog instead of two competing popups.
 * - Splits tracks into separate mic/cam MediaStreams so closing one never kills the other.
 */
export async function preflightMediaAccess(
  includeCamera: boolean,
  knownPerms?: CapturePermissionStatus
): Promise<PreflightMediaResult> {
  if (!isMediaCaptureSupported()) {
    return {
      ok: false,
      reason: "https",
      message: includeCamera
        ? "Camera and microphone require HTTPS or localhost"
        : "Microphone requires HTTPS or localhost",
    };
  }

  const perms = knownPerms ?? (await checkCapturePermissions(includeCamera));
  if (perms.mic === "denied") {
    return {
      ok: false,
      reason: "mic_denied",
      message: "Microphone is blocked — allow mic access in browser site settings",
    };
  }
  if (includeCamera && perms.camera === "denied") {
    return {
      ok: false,
      reason: "cam_denied",
      message: "Camera is blocked — allow camera access or turn off Live Cam for voice",
    };
  }

  const prompted = perms.mic !== "granted" || (includeCamera && perms.camera !== "granted");

  try {
    if (includeCamera) {
      const combined = await getUserMediaWithFallback({
        audio: MIC_CONSTRAINTS,
        video: CAM_CONSTRAINTS,
      });
      const audioTracks = combined.getAudioTracks();
      const videoTracks = combined.getVideoTracks();
      if (audioTracks.length === 0) {
        stopMediaStream(combined);
        return {
          ok: false,
          reason: "unavailable",
          message: "Microphone unavailable — check browser mic permissions",
        };
      }
      return {
        ok: true,
        micStream: new MediaStream(audioTracks),
        camStream: videoTracks.length > 0 ? new MediaStream(videoTracks) : null,
        prompted,
      };
    }

    const micStream = await getUserMediaWithFallback({ audio: MIC_CONSTRAINTS, video: false });
    return {
      ok: true,
      micStream,
      camStream: null,
      prompted,
    };
  } catch (err) {
    const name = (err as DOMException | undefined)?.name;
    if (name === "NotAllowedError" || name === "PermissionDeniedError") {
      return {
        ok: false,
        reason: includeCamera ? "cam_denied" : "mic_denied",
        message: includeCamera
          ? "Camera or microphone permission denied — allow access in browser settings"
          : "Microphone permission denied — allow mic access in browser settings",
      };
    }
    if (name === "NotFoundError" || name === "DevicesNotFoundError") {
      return {
        ok: false,
        reason: includeCamera ? "no_camera" : "unavailable",
        message: includeCamera
          ? "No camera found — turn off Live Cam to use voice"
          : "No microphone found on this device",
      };
    }
    return {
      ok: false,
      reason: "unavailable",
      message: includeCamera
        ? "Camera or microphone unavailable — check device permissions"
        : "Microphone unavailable — check browser mic permissions",
    };
  }
}
