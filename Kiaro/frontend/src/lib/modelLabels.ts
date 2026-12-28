/**
 * Single source of truth for model, provider, router, search, and STT labels across KAIRO's UI.
 */

export function isLlmProvider(provider: string | undefined): boolean {
  return provider === "groq" || provider === "sarvam" || provider === "openrouter";
}

export function humanizeModelName(model: string): string {
  const m = (model || "").toLowerCase();
  // Active v5 stack
  if (m.includes("gemma4") || m.includes("gemma-4-31b") || m.includes("gemma-4")) {
    return "Gemma 4 31B (Sarvam AI)";
  }
  if (m.includes("sarvam-105b-conversations")) return "Sarvam 105B Conversations";
  if (
    m.includes("deepseekv4.1-flash-1017-interactive") ||
    m.includes("deepseek-v4.1-flash-1017-interactive")
  ) {
    return "DeepSeek V4.1 Flash 1017 Interactive (Sarvam AI)";
  }
  if (m.includes("deepseekv4.1-flash-1017") || m.includes("deepseek-v4.1-flash-1017")) {
    return "DeepSeek V4.1 Flash 1017 (Sarvam)";
  }
  if (m.includes("deepseekv4.1-flash-1214") || m.includes("deepseek-v4.1-flash-1214")) {
    return "DeepSeek V4.1 Flash 1214 (Vision)";
  }
  if (m.includes("qwen3.8-27b")) return "Qwen 3.8 27B (Groq)";
  if (m.includes("gpt-oss-120b")) return "GPT-OSS 120B (Groq)";
  if (m.includes("gpt-oss-20b")) return "GPT-OSS 20B (Groq)";
  if (m.includes("drex-max-v2.5") || m.includes("drex")) return "Drex Max v2.5 (Nace)";
  if (m.includes("clef-omni")) return "Clef-Omni (Cloudflare)";
  if (m === "clef" || m.includes("sarvam:clef")) return "Clef (Sarvam)";
  if (m.includes("firecrawl-instant-cache")) return "Firecrawl Instant (cache)";
  if (m.includes("firecrawl")) return "Firecrawl Instant Search";
  if (m.includes("tavily-fast-cache")) return "Tavily Fast (cache)";
  if (m.includes("tavily")) return "Tavily Fast Search";
  if (m.includes("nova-3") || m.includes("deepgram")) return "Deepgram Nova-3";
  if (m.includes("prompt-guard-2-22m")) return "Prompt Guard 2 22M";
  // Historical / comparison baselines
  if (m.includes("deepseek-chat-v3")) return "DeepSeek V3 685B (OpenRouter baseline)";
  if (m.includes("gpt-4.1")) return "OpenAI GPT-4.1 (OpenRouter baseline)";
  if (m.includes("deepseek-v4-flash-vision")) return "DeepSeek V4 Vision (legacy)";
  if (m.includes("whisper-large-v3-turbo")) return "Whisper Large v3 Turbo (Groq)";
  if (m.includes("whisper-large-v3")) return "Whisper Large v3 (Groq)";
  return model || "Unknown model";
}

export function shortModelName(model: string): string {
  const m = (model || "").toLowerCase();
  if (m.includes("gemma4") || m.includes("gemma-4-31b") || m.includes("gemma-4")) {
    return "Gemma 4 31B";
  }
  if (m.includes("sarvam-105b-conversations")) return "Sarvam 105B";
  if (
    m.includes("deepseekv4.1-flash-1017-interactive") ||
    m.includes("deepseek-v4.1-flash-1017-interactive")
  ) {
    return "DeepSeek V4.1 Interactive";
  }
  if (m.includes("deepseekv4.1-flash-1017") || m.includes("deepseek-v4.1-flash-1017")) {
    return "DeepSeek V4.1 1017";
  }
  if (m.includes("deepseekv4.1-flash-1214") || m.includes("deepseek-v4.1-flash-1214")) {
    return "DeepSeek V4.1 Vision";
  }
  if (m.includes("qwen3.8-27b")) return "Qwen 3.8 27B";
  if (m.includes("gpt-oss-120b")) return "GPT-OSS 120B";
  if (m.includes("gpt-oss-20b")) return "GPT-OSS 20B";
  if (m.includes("drex-max-v2.5") || m.includes("drex")) return "Drex Max v2.5";
  if (m.includes("clef-omni")) return "Clef-Omni";
  if (m === "clef" || m.includes("sarvam:clef")) return "Sarvam Clef";
  if (m.includes("firecrawl")) return "Firecrawl Instant";
  if (m.includes("tavily")) return "Tavily Fast";
  if (m.includes("nova-3") || m.includes("deepgram")) return "Deepgram Nova-3";
  // Historical / comparison baselines
  if (m.includes("deepseek-chat-v3")) return "DeepSeek V3 685B";
  if (m.includes("gpt-4.1")) return "GPT-4.1";
  if (m.includes("deepseek-v4-flash-vision")) return "DeepSeek V4 Vision";
  return model.split("/").pop() || model;
}

export function timelineModelName(model: string): string {
  const m = (model || "").toLowerCase();
  if (m.includes("gemma4") || m.includes("gemma-4-31b") || m.includes("gemma-4")) return "Gemma 4";
  if (m.includes("sarvam-105b-conversations")) return "Sarvam 105B";
  if (
    m.includes("deepseekv4.1-flash-1017-interactive") ||
    m.includes("deepseek-v4.1-flash-1017-interactive")
  ) {
    return "DS V4.1 Int";
  }
  if (m.includes("deepseekv4.1-flash-1017") || m.includes("deepseek-v4.1-flash-1017")) return "DS V4.1";
  if (m.includes("deepseekv4.1-flash-1214") || m.includes("deepseek-v4.1-flash-1214")) return "Vision V4.1";
  if (m.includes("qwen3.8-27b")) return "Qwen 27B";
  if (m.includes("gpt-oss-120b")) return "120B";
  if (m.includes("gpt-oss-20b")) return "20B";
  if (m.includes("deepseek-chat-v3")) return "DeepSeek V3";
  if (m.includes("gpt-4.1")) return "GPT-4.1";
  if (m.includes("deepseek-v4-flash-vision")) return "Vision V4";
  return shortModelName(model);
}

export function friendlyModelDesc(model: string): string {
  const m = (model || "").toLowerCase();
  if (m.includes("gemma4") || m.includes("gemma-4-31b") || m.includes("gemma-4")) {
    return "Gemma 4 31B (Sarvam AI multimodal vision)";
  }
  if (m.includes("sarvam-105b-conversations")) {
    return "Sarvam 105B Conversations (cross-family verifier & failover)";
  }
  if (
    m.includes("deepseekv4.1-flash-1017-interactive") ||
    m.includes("deepseek-v4.1-flash-1017-interactive")
  ) {
    return "DeepSeek V4.1 Flash 1017 Interactive (Sarvam AI vision fallback)";
  }
  if (m.includes("deepseekv4.1-flash-1017") || m.includes("deepseek-v4.1-flash-1017")) {
    return "DeepSeek V4.1 Flash 1017 (Sarvam reasoning failover)";
  }
  if (m.includes("deepseekv4.1-flash-1214") || m.includes("deepseek-v4.1-flash-1214")) {
    return "DeepSeek V4.1 Flash 1214 (Sarvam multimodal vision)";
  }
  if (m.includes("qwen3.8-27b")) return "Qwen 3.8 27B (Groq fast & vision fallback)";
  if (m.includes("gpt-oss-120b")) return "GPT-OSS 120B (Groq deep reasoning)";
  if (m.includes("gpt-oss-20b")) return "GPT-OSS 20B (Groq fast hedge)";
  if (m.includes("drex-max-v2.5") || m.includes("drex")) return "Drex Max v2.5 (Nace decision router)";
  if (m.includes("clef-omni")) return "Clef-Omni (Cloudflare decision router)";
  if (m === "clef" || m.includes("sarvam:clef")) return "Clef (Sarvam decision router)";
  if (m.includes("deepseek-chat-v3")) return "DeepSeek V3 685B (baseline cloud model)";
  if (m.includes("deepseek-v4-flash-vision")) return "DeepSeek V4 Vision (legacy vision reader)";
  return shortModelName(model);
}

export function humanizeSearchProvider(call?: { provider?: string; model?: string }): string {
  const p = (call?.provider || "").toLowerCase();
  const m = (call?.model || "").toLowerCase();
  if (p === "firecrawl" || m.includes("firecrawl")) return "Firecrawl";
  if (p === "tavily" || m.includes("tavily")) return "Tavily";
  return "Live web search";
}

export function humanizeRouterName(model?: string): string {
  const m = (model || "").toLowerCase();
  if (m.includes("drex")) return "Drex Max v2.5";
  if (m === "clef" || m.includes("sarvam:clef")) return "Sarvam Clef";
  if (m.includes("clef-omni")) return "Clef-Omni";
  return "the cloud intent router";
}

export function humanizeSttEngine(engine?: string): string {
  const e = (engine || "").toLowerCase();
  if (e.includes("deepgram") || e.includes("nova-3") || e.includes("nova3")) return "Deepgram Nova-3";
  if (e.includes("turbo")) return "Groq Whisper Large v3 Turbo";
  if (e.includes("large-v3") || e.includes("large_v3")) return "Groq Whisper Large v3";
  if (e.includes("cloudflare")) return "Cloudflare Whisper";
  if (e.includes("silence")) return "Local Silence Gate";
  return engine || "Voice transcript";
}
