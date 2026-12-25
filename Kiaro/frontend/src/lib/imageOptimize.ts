export interface OptimizeImageOptions {
  maxEdge?: number;
  quality?: number;
}

export interface OptimizedImageResult {
  blob: Blob;
  filename: string;
  optimized: boolean;
}

function replaceExtension(filename: string, ext: string): string {
  const clean = filename.trim() || "upload";
  const dot = clean.lastIndexOf(".");
  const base = dot > 0 ? clean.slice(0, dot) : clean;
  return `${base}.${ext}`;
}

function canvasToBlob(canvas: HTMLCanvasElement, mime: string, quality: number): Promise<Blob | null> {
  return new Promise((resolve) => {
    canvas.toBlob((blob) => resolve(blob), mime, quality);
  });
}

function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Image decode failed"));
    img.src = url;
  });
}

/**
 * Downscale oversized images and encode as lean WebP (JPEG fallback) before network upload.
 * Falls back safely to the original file if decoding fails or encoding enlarges a small image.
 */
export async function optimizeImageForUpload(
  file: Blob,
  filename: string,
  options: OptimizeImageOptions = {}
): Promise<OptimizedImageResult> {
  const maxEdge = options.maxEdge ?? 1600;
  const quality = options.quality ?? 0.84;

  if (file.type && !file.type.startsWith("image/")) {
    return { blob: file, filename, optimized: false };
  }
  if (file.type === "image/gif") {
    return { blob: file, filename, optimized: false };
  }

  const objectUrl = URL.createObjectURL(file);
  try {
    const img = await loadImage(objectUrl);
    const srcW = img.naturalWidth || img.width;
    const srcH = img.naturalHeight || img.height;
    if (srcW <= 0 || srcH <= 0) {
      return { blob: file, filename, optimized: false };
    }

    const longest = Math.max(srcW, srcH);
    const needsResize = longest > maxEdge;
    const scale = needsResize ? maxEdge / longest : 1;
    const outW = Math.max(1, Math.round(srcW * scale));
    const outH = Math.max(1, Math.round(srcH * scale));

    const canvas = document.createElement("canvas");
    canvas.width = outW;
    canvas.height = outH;
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      return { blob: file, filename, optimized: false };
    }
    ctx.drawImage(img, 0, 0, outW, outH);

    let encoded = await canvasToBlob(canvas, "image/webp", quality);
    let ext = "webp";
    if (!encoded || encoded.type !== "image/webp") {
      encoded = await canvasToBlob(canvas, "image/jpeg", 0.85);
      ext = "jpg";
    }
    if (!encoded || encoded.size === 0) {
      return { blob: file, filename, optimized: false };
    }
    if (!needsResize && encoded.size >= file.size) {
      return { blob: file, filename, optimized: false };
    }
    return {
      blob: encoded,
      filename: replaceExtension(filename, ext),
      optimized: true,
    };
  } catch {
    return { blob: file, filename, optimized: false };
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}
