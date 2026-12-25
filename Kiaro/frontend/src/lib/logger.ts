export type ClientLogLevel = "debug" | "info" | "warn" | "error";

export interface ClientLogEntry {
  ts: string;
  level: ClientLogLevel;
  component: string;
  event: string;
  session_id: string;
  request_id?: string;
  trace_id?: string;
  duration_ms?: number;
  fields?: Record<string, unknown>;
}

const MAX_BUFFER = 200;
const SESSION_KEY = "kairo_session_id";
const DEBUG_KEY = "kairo_debug";

let fallbackSessionId = "";
const buffer: ClientLogEntry[] = [];

function randomHex(bytes = 6): string {
  const arr = new Uint8Array(bytes);
  if (typeof crypto !== "undefined" && typeof crypto.getRandomValues === "function") {
    crypto.getRandomValues(arr);
  } else {
    for (let i = 0; i < bytes; i++) arr[i] = Math.floor(Math.random() * 256);
  }
  return Array.from(arr, (b) => b.toString(16).padStart(2, "0")).join("");
}

export function getSessionId(): string {
  try {
    const existing = window.sessionStorage.getItem(SESSION_KEY);
    if (existing) return existing;
    const created = `sess_${randomHex(6)}`;
    window.sessionStorage.setItem(SESSION_KEY, created);
    return created;
  } catch {
    if (!fallbackSessionId) fallbackSessionId = `sess_${randomHex(6)}`;
    return fallbackSessionId;
  }
}

export function createRequestId(): string {
  return `req_${randomHex(6)}`;
}

function shouldEmitConsole(level: ClientLogLevel): boolean {
  if (level === "warn" || level === "error") return true;
  if (!import.meta.env.PROD) return true;
  try {
    return window.localStorage.getItem(DEBUG_KEY) === "1";
  } catch {
    return false;
  }
}

export function logClientEvent(
  level: ClientLogLevel,
  component: string,
  event: string,
  fields?: Record<string, unknown>,
  meta?: { request_id?: string; trace_id?: string; duration_ms?: number }
): ClientLogEntry {
  const entry: ClientLogEntry = {
    ts: new Date().toISOString(),
    level,
    component,
    event,
    session_id: getSessionId(),
    ...(meta?.request_id ? { request_id: meta.request_id } : {}),
    ...(meta?.trace_id ? { trace_id: meta.trace_id } : {}),
    ...(typeof meta?.duration_ms === "number" ? { duration_ms: Math.round(meta.duration_ms * 10) / 10 } : {}),
    ...(fields ? { fields } : {}),
  };

  buffer.push(entry);
  if (buffer.length > MAX_BUFFER) {
    buffer.splice(0, buffer.length - MAX_BUFFER);
  }

  if (shouldEmitConsole(level)) {
    const tag = `[KAIRO:${component}] ${event}`;
    const fn = level === "error" ? console.error : level === "warn" ? console.warn : console.info;
    fn(tag, {
      ...(entry.request_id ? { request_id: entry.request_id } : {}),
      ...(entry.trace_id ? { trace_id: entry.trace_id } : {}),
      ...(entry.duration_ms !== undefined ? { duration_ms: entry.duration_ms } : {}),
      ...(entry.fields || {}),
    });
  }
  return entry;
}

export function getClientLogs(): ClientLogEntry[] {
  return buffer.slice();
}

export function exportClientLogs(): string {
  return buffer.map((e) => JSON.stringify(e)).join("\n");
}

export function clearClientLogs(): void {
  buffer.length = 0;
}

declare global {
  interface Window {
    __KAIRO_LOGS__?: {
      get: () => ClientLogEntry[];
      export: () => string;
      clear: () => void;
    };
  }
}

if (typeof window !== "undefined") {
  window.__KAIRO_LOGS__ = {
    get: getClientLogs,
    export: exportClientLogs,
    clear: clearClientLogs,
  };
}
