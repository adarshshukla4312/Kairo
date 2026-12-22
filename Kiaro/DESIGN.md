---
name: KAIRO-Design-System
description: Dark-mode-only AI agent and Operate Control Room design system for KAIRO. Anchored by Kairo, a viscous-fluid WebGL orb whose expressive eyes peek over the morphing chat bar and expand into real-time fluid waveforms when listening, set on an obsidian floor (#0f0f0f) with cool-slate brightness-step panels, deep electric blue (#0007cd) + WCAG-AA signal blue (#638cff), Geist/Inter + tabular JetBrains Mono typography, and Phosphor Icons (regular & duotone).

colors:
  primary: "#0007cd"
  primary-hover: "#1422e8"
  primary-active: "#0005a3"
  primary-glow: "#1a26ff"
  primary-ink: "#638cff"
  on-primary: "#f5f6f8"
  canvas: "#0f0f0f"
  canvas-deep: "#000000"
  surface-panel: "#141518"
  surface-card: "#181a1f"
  surface-card-elevated: "#21242b"
  surface-strong: "#2b2f38"
  hairline-soft: "#1c1e24"
  hairline: "#262932"
  hairline-strong: "#363b47"
  ink: "#f5f6f8"
  body-strong: "#f5f6f8"
  body: "#a6aab4"
  muted: "#828794"
  muted-disabled: "#5a5e68"
  semantic-success: "#33d17a"
  semantic-success-bg: "#10281c"
  semantic-warning: "#f5a524"
  semantic-warning-bg: "#2b1f0d"
  semantic-error: "#ff5555"
  semantic-error-bg: "#2e1214"
  semantic-info: "#38bdf8"
  semantic-info-bg: "#0e2230"
  semantic-skipped: "#525661"

typography:
  workspace-title:
    fontFamily: "'Geist', 'Inter', ui-sans-serif, system-ui, sans-serif"
    fontSize: "24px"
    fontWeight: 500
    lineHeight: 1.2
    letterSpacing: "-0.48px"
  section-heading:
    fontFamily: "'Geist', 'Inter', ui-sans-serif, system-ui, sans-serif"
    fontSize: "18px"
    fontWeight: 500
    lineHeight: 1.3
    letterSpacing: "-0.27px"
  panel-title:
    fontFamily: "'Geist', 'Inter', ui-sans-serif, system-ui, sans-serif"
    fontSize: "15px"
    fontWeight: 600
    lineHeight: 1.35
    letterSpacing: "-0.1px"
  body-md:
    fontFamily: "'Geist', 'Inter', ui-sans-serif, system-ui, sans-serif"
    fontSize: "14px"
    fontWeight: 400
    lineHeight: 1.55
    letterSpacing: "0px"
  body-sm:
    fontFamily: "'Geist', 'Inter', ui-sans-serif, system-ui, sans-serif"
    fontSize: "13px"
    fontWeight: 400
    lineHeight: 1.45
    letterSpacing: "0px"
  caption-uppercase:
    fontFamily: "'Geist', 'Inter', ui-sans-serif, system-ui, sans-serif"
    fontSize: "11px"
    fontWeight: 600
    lineHeight: 1.3
    letterSpacing: "0.88px"
  button:
    fontFamily: "'Geist', 'Inter', ui-sans-serif, system-ui, sans-serif"
    fontSize: "13px"
    fontWeight: 500
    lineHeight: 1.0
    letterSpacing: "0px"
  nav-tab:
    fontFamily: "'Geist', 'Inter', ui-sans-serif, system-ui, sans-serif"
    fontSize: "13px"
    fontWeight: 500
    lineHeight: 1.3
    letterSpacing: "0px"
  mono-metric:
    fontFamily: "'JetBrains Mono', ui-monospace, SFMono-Regular, monospace"
    fontSize: "20px"
    fontWeight: 500
    lineHeight: 1.15
    letterSpacing: "-0.4px"
  mono-code:
    fontFamily: "'JetBrains Mono', ui-monospace, SFMono-Regular, monospace"
    fontSize: "12.5px"
    fontWeight: 400
    lineHeight: 1.5
    letterSpacing: "0px"
  mono-label:
    fontFamily: "'JetBrains Mono', ui-monospace, SFMono-Regular, monospace"
    fontSize: "11px"
    fontWeight: 500
    lineHeight: 1.25
    letterSpacing: "0.3px"

rounded:
  none: "0px"
  xs: "4px"
  sm: "6px"
  md: "8px"
  lg: "12px"
  xl: "16px"
  pill: "9999px"

spacing:
  xxs: "4px"
  xs: "8px"
  sm: "12px"
  base: "16px"
  md: "20px"
  lg: "24px"
  xl: "32px"

components:
  top-nav-control:
    backgroundColor: "{colors.canvas}"
    textColor: "{colors.body-strong}"
    typography: "{typography.nav-tab}"
    height: "56px"
    padding: "0px 20px"
  button-primary:
    backgroundColor: "{colors.primary}"
    textColor: "{colors.on-primary}"
    typography: "{typography.button}"
    rounded: "{rounded.md}"
    padding: "9px 16px"
    height: "36px"
  button-primary-hover:
    backgroundColor: "{colors.primary-hover}"
    textColor: "{colors.on-primary}"
    rounded: "{rounded.md}"
  button-primary-active:
    backgroundColor: "{colors.primary-active}"
    textColor: "{colors.on-primary}"
    rounded: "{rounded.md}"
  button-secondary:
    backgroundColor: "{colors.surface-card-elevated}"
    textColor: "{colors.body-strong}"
    typography: "{typography.button}"
    rounded: "{rounded.md}"
    padding: "9px 14px"
    height: "36px"
  button-outline:
    backgroundColor: "transparent"
    textColor: "{colors.body-strong}"
    typography: "{typography.button}"
    rounded: "{rounded.md}"
    padding: "8px 14px"
    height: "36px"
  button-ptt:
    backgroundColor: "{colors.surface-card-elevated}"
    textColor: "{colors.body-strong}"
    typography: "{typography.button}"
    rounded: "{rounded.md}"
    padding: "9px 14px"
    height: "36px"
  button-ptt-recording:
    backgroundColor: "{colors.semantic-error}"
    textColor: "{colors.on-primary}"
    typography: "{typography.button}"
    rounded: "{rounded.md}"
    padding: "9px 14px"
    height: "36px"
  mode-segmented-control:
    backgroundColor: "{colors.surface-panel}"
    textColor: "{colors.body}"
    typography: "{typography.nav-tab}"
    rounded: "{rounded.md}"
    padding: "3px"
    height: "36px"
  query-composer-dock:
    backgroundColor: "{colors.surface-card}"
    textColor: "{colors.body-strong}"
    typography: "{typography.body-md}"
    rounded: "{rounded.lg}"
    padding: "12px 14px"
  preset-chip:
    backgroundColor: "{colors.surface-card-elevated}"
    textColor: "{colors.body}"
    typography: "{typography.body-sm}"
    rounded: "{rounded.sm}"
    padding: "6px 10px"
    height: "30px"
  dag-canvas:
    backgroundColor: "{colors.canvas-deep}"
    textColor: "{colors.body-strong}"
    typography: "{typography.mono-code}"
    rounded: "{rounded.xl}"
    padding: "20px"
  dag-node-idle:
    backgroundColor: "{colors.surface-panel}"
    textColor: "{colors.muted}"
    typography: "{typography.mono-label}"
    rounded: "{rounded.md}"
    padding: "10px 12px"
  dag-node-running:
    backgroundColor: "{colors.semantic-info-bg}"
    textColor: "{colors.semantic-info}"
    typography: "{typography.mono-label}"
    rounded: "{rounded.md}"
    padding: "10px 12px"
  dag-node-succeeded:
    backgroundColor: "{colors.semantic-success-bg}"
    textColor: "{colors.semantic-success}"
    typography: "{typography.mono-label}"
    rounded: "{rounded.md}"
    padding: "10px 12px"
  dag-node-escalated:
    backgroundColor: "{colors.semantic-warning-bg}"
    textColor: "{colors.semantic-warning}"
    typography: "{typography.mono-label}"
    rounded: "{rounded.md}"
    padding: "10px 12px"
  dag-node-blocked:
    backgroundColor: "{colors.semantic-error-bg}"
    textColor: "{colors.semantic-error}"
    typography: "{typography.mono-label}"
    rounded: "{rounded.md}"
    padding: "10px 12px"
  telemetry-card:
    backgroundColor: "{colors.surface-card}"
    textColor: "{colors.body}"
    typography: "{typography.body-sm}"
    rounded: "{rounded.lg}"
    padding: "16px"
  compare-grid:
    backgroundColor: "{colors.canvas-deep}"
    textColor: "{colors.body-strong}"
    typography: "{typography.mono-code}"
    rounded: "{rounded.xl}"
    padding: "16px"
  compare-pane:
    backgroundColor: "{colors.surface-card}"
    textColor: "{colors.body}"
    typography: "{typography.body-md}"
    rounded: "{rounded.lg}"
    padding: "20px"
  security-termination-banner:
    backgroundColor: "{colors.semantic-error-bg}"
    textColor: "{colors.semantic-error}"
    typography: "{typography.body-sm}"
    rounded: "{rounded.lg}"
    padding: "14px 16px"
  kairo-orb-stage:
    backgroundColor: "transparent"
    textColor: "{colors.ink}"
    rounded: "{rounded.pill}"
    size: "160px"
  kairo-chat-dock:
    backgroundColor: "{colors.surface-card}"
    textColor: "{colors.body-strong}"
    typography: "{typography.body-md}"
    rounded: "{rounded.xl}"
    padding: "12px 16px"
  kairo-attachment-tray:
    backgroundColor: "{colors.surface-panel}"
    textColor: "{colors.body}"
    rounded: "{rounded.lg}"
    padding: "8px"
  status-badge:
    backgroundColor: "{colors.surface-card-elevated}"
    textColor: "{colors.body-strong}"
    typography: "{typography.caption-uppercase}"
    rounded: "{rounded.pill}"
    padding: "3px 9px"
---

# Design System: KAIRO

## Overview

**Creative North Star: "The Living Fluid Instrument"**

KAIRO is a **dark-mode-only AI agent web application** backed by an **Operate-mode** adaptive inference Control Room rather than a marketing landing page. It pairs a near-black obsidian floor (`{colors.canvas}`) and a single accent of deep electric blue (`{colors.primary}`) with a centerpiece mascot: **Kairo**, a viscous fluid WebGL orb whose blinking, pointer-tracking eyes peek from behind the morphing chat bar.

Depth comes from subtle cool-slate brightness steps rather than drop shadows. Pure black (`{colors.canvas-deep}`) is reserved exclusively for KAIRO's high-salience telemetry wells: the **Live Execution DAG**, the **Side-by-Side Fixed Baseline Comparator**, and raw tool/trace JSON inspection. Every routing probability, confidence threshold, latency millisecond, and cost delta renders in tabular monospace, while **Phosphor Icons** (`@phosphor-icons/react` in `regular` and `duotone` weights) give every control a tactile, premium, non-generic finish.

**Key Characteristics:**
- **Dark-mode only:** Obsidian floor (`#0f0f0f`) + cool-slate elevation steps; zero light-mode compromises.
- **Kairo, the Living Viscous Orb:** Constantly and subtly morphing fluid WebGL silhouette with expressive capsule eyes peeking behind the chat bar, ducking cleanly out of sight whenever a query is running, and expanding into reactive radial fluid waveforms when listening.
- **Unified Morphing Physics:** Every shape transition (floating Kairo orb ↔ collapsed chat bar ↔ expanded multi-line composer ↔ attachment tray ↔ hold-to-listen waveform orb) uses continuous shared-geometry morphing rather than abrupt swaps.
- **Single electric-blue brand voltage:** `{colors.primary}` on filled primary CTAs and Kairo's viscous core; `{colors.primary-ink}` for WCAG-AA dark-surface focus rings, links, and active edges.
- **Premium Iconography (`@phosphor-icons/react`):** Consistent optical geometry using `regular` weight for inline actions and `duotone` weight for active mode indicators, tool badges, and empty states.
- **State-rich semantic telemetry:** Distinct dark-mode hues for running (`info`), verified/saved (`success`), escalated/caution (`warning`), hard security block / abstention (`error`), and `0 ms` skipped compute (`skipped`).

---

## Colors

The palette is strictly **Restrained Dark**: neutral obsidian and cool-tinted charcoal surfaces carry 90%+ of every viewport so electric blue marks user action and semantic hues communicate live execution state unmistakably.

### Primary
- **Kairo Voltage Blue** (`{colors.primary}` — `#0007cd`): Filled primary action buttons (`Send`, `Run Compare`, `Verify`), wordmark accent mark, and subtle active-surface anchor. White ink (`{colors.on-primary}`) achieves `11.1:1` (WCAG AAA).
- **Voltage Hover** (`{colors.primary-hover}` — `#1422e8`): Hover lift on primary buttons.
- **Voltage Active** (`{colors.primary-active}` — `#0005a3`): Pressed state on primary buttons.
- **Signal Blue Ink** (`{colors.primary-ink}` — `#638cff`): WCAG-AA (`6.7:1` on `{colors.canvas}`) electric blue for text links, active navigation underlines, keyboard `:focus-visible` rings, active mode segments, and active DAG connector paths. *(Replaces raw `#0007cd` on dark backgrounds where `#0007cd` alone fails contrast at `1.7:1`.)*
- **Spotlight Core** (`{colors.primary-glow}` — `#1a26ff`): Used at `<= 12%` opacity strictly behind the active DAG or Compare container header during live execution — never as decorative page wallpaper.

### Neutral
- **Obsidian Floor** (`{colors.canvas}` — `#0f0f0f`): Primary application shell and top navigation bar.
- **Optical Well** (`{colors.canvas-deep}` — `#000000`): Pure black reserved strictly for the Live Execution DAG canvas, Side-by-Side Baseline Comparator outer frame, and raw JSON/tool trace inspector.
- **Rail Surface** (`{colors.surface-panel}` — `#141518`): Slightly cooler neutral layer for left/right telemetry sidebars, segmented control tracks, and idle DAG nodes.
- **Card Surface** (`{colors.surface-card}` — `#181a1f`): Default telemetry cards, composer dock, and answer cards.
- **Elevated Control** (`{colors.surface-card-elevated}` — `#21242b`): Secondary buttons, preset chips, hover states, and active trace rows.
- **Popover Surface** (`{colors.surface-strong}` — `#2b2f38`): Tooltips, dropdown menus, and command overlays.
- **Hairlines** (`{colors.hairline-soft}` `#1c1e24`, `{colors.hairline}` `#262932`, `{colors.hairline-strong}` `#363b47`): Crisp `1px` structural panel borders separating brightness steps cleanly.
- **Text Hierarchy:** **Ink / Body Strong** (`{colors.ink}` `#f5f6f8` — off-white to prevent OLED/dark-mode halation), **Body** (`{colors.body}` `#a6aab4`, `8.2:1` AAA), **Muted** (`{colors.muted}` `#828794`, `5.3:1` AA for labels and timestamps), **Disabled / Skipped** (`{colors.muted-disabled}` `#5a5e68`, strictly for disabled controls and skipped nodes).

### Semantic
- **Verified / Saved (`{colors.semantic-success}` `#33d17a` on `{colors.semantic-success-bg}` `#10281c`):** Completed DAG nodes, Cross-Family Verifier `PASS`, `SUFFICIENT_CONFIDENCE` stop badge, and latency/cost/pixel savings deltas.
- **Escalated / Caution (`{colors.semantic-warning}` `#f5a524` on `{colors.semantic-warning-bg}` `#2b1f0d`):** Automatic escalation transitions (`E1–E5`, `Hop 0 -> Hop 1`), `PASS_WITH_CAVEAT`, borderline Prompt Guard (`0.50–0.84`), `TERMINATE_DEGRADED`, and Quota Conservation Mode.
- **Blocked / Abstain (`{colors.semantic-error}` `#ff5555` on `{colors.semantic-error-bg}` `#2e1214`):** Hard air-gap `STOP_PROMPT_INJECTION` termination banner, Verifier `CONTRADICT`, `ABSTAIN_SAFE` medical/hazard refusal, live Push-to-Talk recording indicator, and `OPEN` circuit breakers.
- **Active Stream (`{colors.semantic-info}` `#38bdf8` on `{colors.semantic-info-bg}` `#0e2230`):** Currently executing SSE node pulse (`RUNNING`), active Cloudflare Clef-Omni routing pass, and live webcam stream badge.
- **Skipped Compute (`{colors.semantic-skipped}` `#525661`):** Dashed `0 ms — skipped` DAG nodes and greyed-out inactive model tiers proving dynamic savings visually.

### Named Rules
**The Contrast-Split Blue Rule.** `{colors.primary}` (`#0007cd`) is used *only* as a filled surface under `{colors.on-primary}` white text; any blue border, text, icon, or focus ring sitting directly on a dark surface MUST use `{colors.primary-ink}` (`#638cff`).

**The Earned Signal Rule.** Full-saturation semantic colors appear *only* on active state badges, node borders, metric deltas, and security alerts, never as decorative card backgrounds or idle chrome. Decorative violet gradients are prohibited.

---

## Typography

**Primary UI Font:** `'Geist'`, `'Inter'` (fallback: `ui-sans-serif, system-ui, sans-serif`) — replaces licensed `abcDiatype` with an open-source technical neo-grotesk of identical geometric poise.
**Telemetry & Code Font:** `'JetBrains Mono'` (fallback: `ui-monospace, SFMono-Regular, monospace`).

**Character:** Compact, fixed-scale Operate-mode hierarchy (tight `1.15–1.25` step ratio, zero `72px` marketing headlines) paired with strict tabular numerals so live millisecond counters, probabilities, and dollar deltas never jitter horizontally while streaming.

### Hierarchy
- **Workspace Title** (`{typography.workspace-title}` — `24px`, `500`, `1.2`, `-0.48px`): Top-level view header (Compare Baselines, Benchmarks).
- **Section Heading** (`{typography.section-heading}` — `18px`, `500`, `1.3`, `-0.27px`): Major answer headings and comparator column headers.
- **Panel Title** (`{typography.panel-title}` — `15px`, `600`, `1.35`): Telemetry card headers (`Execution DAG`, `Clef Router`, `Confidence Calibration`, `Budget Envelope`).
- **Body Medium** (`{typography.body-md}` — `14px`, `400`, `1.55`): Assistant replies, composer input, and citation prose (capped at `68ch` max measure for fast scanning).
- **Body Small** (`{typography.body-sm}` — `13px`, `400`, `1.45`): Tool summaries, secondary descriptions, preset chips, and trace list rows.
- **Caption Uppercase** (`{typography.caption-uppercase}` — `11px`, `600`, `1.3`, `0.88px`, uppercase): Status pills, `StopReason` badges, and telemetry group eyebrows.
- **Mono Metric** (`{typography.mono-metric}` — `20px`, `500`, `1.15`): Primary KPI readouts (`182 ms`, `0.94`, `\$0.0004`, `100% px saved`).
- **Mono Code / Label** (`{typography.mono-code}` `12.5px` / `{typography.mono-label}` `11px`): Model IDs, DAG node tags, Clef probability values (`0.94`), tool arguments, and latency waterfalls.

### Named Rules
**The Tabular Telemetry Rule.** Every numeric readout (`ms`, `KB`, `USD`, `%`, `C_t`, Clef probabilities, token counts) MUST set `font-variant-numeric: tabular-nums` in JetBrains Mono and right-align inside metric tables.

**The Fixed-Scale Operate Rule.** Never use fluid `clamp()` display headings inside Control Room sidebars or cards; step sizes remain fixed across desktop densities so telemetry panels align horizontally.

---

## Layout

KAIRO uses a **viewport-locked Operate cockpit** (`100dvh` desktop frame, zero marketing vertical sprawl) built on a **`4px` base spacing unit** (`{spacing.xxs}` 4px through `{spacing.xl}` 32px; oversized `96px` marketing section padding is prohibited).

### Desktop Workspace Structure (`>= 1280px`)
- **Top Control Bar (`56px` fixed):** KAIRO wordmark + live provider health dots (`ONNX`, `Clef`, `Groq`, `OR`) left; Surface Switcher (`Agent Chat` | `Compare` | `Benchmarks`) centered; Policy Mode (`Auto` / `Eco` / `High Assurance`) + Telemetry Rail & Trace History toggles right.
- **Main Agent Workspace (2-Column Asymmetric Grid, `gap: 16px`, `padding: 16px`):**
  - **Primary Stage (`minmax(0, 1.35fr)`):** Top: collapsible **Live Execution DAG** (`{components.dag-canvas}`); Middle: **Conversation & Verified Answer Stream** (citations, tool pills, security termination banners); Bottom: **Kairo Morphing Chat Dock** (desktop defaults to the chat bar with **Kairo's viscous dome & blinking eyes peeking behind its top rim**; holding `Space` summons Kairo's full listening orb on screen; on compact/mobile viewports, Kairo starts as the playful floating viscous orb — tap once to morph into the chat bar, press & hold to speak).
  - **Telemetry Inspector Rail (`380px–420px` fixed right column on `{colors.surface-panel}`):** Stacked `12px`-gap cards: (1) **Routing & Clef Probability Bars**, (2) **Budget Envelope & Model Tier**, (3) **Confidence Gauge (`C_t` vs `τ`) & `StopReason`**, (4) **Latency Waterfall & Dual Cost / Image-KB Ledger**.
- **Compare View (`Compare` tab):** Recessed 2-up `{components.compare-grid}` comparing **KAIRO Adaptive** (left) against selected Fixed Baseline (`FIXED_HEAVY` / `FIXED_SMALL` / `FIXED_RAG_MID`, right) with a unified delta strip pinned across the top.

### Responsive Breakpoints (Structural Collapse)
- **Wide Desktop (`>= 1280px`):** Full 2-column Control Room (`Primary Stage + 400px Telemetry Rail`); 2-up Baseline Compare grid.
- **Compact Desktop / Tablet (`768px–1279px`):** Telemetry Rail collapses into a toggleable right drawer or 2-column card strip below the Primary Stage; DAG switches to horizontal scroll if needed.
- **Mobile (`< 768px`):** Single-column stacked workspace; Top Nav compresses view switcher to segmented icon-tabs; Compare view stacks vertically (`KAIRO` card on top, Baseline below); Composer dock stays thumb-reachable at bottom with `44px` touch targets for Push-to-Talk.

---

## Elevation & Depth

**Flat-by-default brightness-step elevation** (no drop shadows on resting panels). Hierarchy comes from controlled luminance steps paired with `1px` hairlines (`{colors.hairline}`):

| Level | Surface Token | Border | Role |
|---|---|---|---|
| **Recessed Well** | `{colors.canvas-deep}` (`#000000`) | `1px solid {colors.hairline}` | Live Execution DAG, Baseline Compare frame, raw trace JSON |
| **Floor** | `{colors.canvas}` (`#0f0f0f`) | — | App shell, top control bar |
| **Rail** | `{colors.surface-panel}` (`#141518`) | `1px solid {colors.hairline-soft}` | Right telemetry rail, segmented tracks, idle DAG nodes |
| **Card** | `{colors.surface-card}` (`#181a1f`) | `1px solid {colors.hairline}` | Telemetry cards, answer bubbles, composer dock |
| **Elevated** | `{colors.surface-card-elevated}` (`#21242b`) | `1px solid {colors.hairline-strong}` | Secondary buttons, preset chips, hovered rows |
| **Overlay / Portal** | `{colors.surface-strong}` (`#2b2f38`) | `1px solid {colors.hairline-strong}` | Tooltips, dropdowns, Trace History drawer (rendered via portal / `position: fixed` so `overflow: auto` never clips them) |

### Motion & Atmospheric Glow
- **Restrained Spotlight:** A single faint radial gradient (`radial-gradient(ellipse at 50% 0%, rgba(26, 38, 255, 0.14), transparent 65%)`) activates *only* at the top edge of `{components.dag-canvas}` while an SSE turn is actively streaming, fading smoothly in `200ms` on completion.
- **State-Only Motion (`150ms–220ms`, `cubic-bezier(0.2, 0, 0, 1)`):** Zero orchestrated page-load animations. Motion strictly signals live state: pulsing border on `RUNNING` DAG nodes, smooth width fill on Clef probability bars, animated dash travel on active/escalated DAG edges, and skeleton shimmers during initial trace load (honoring `prefers-reduced-motion: reduce`).

### Named Rules
**The Flat-By-Default Rule.** Resting cards never cast drop shadows; separation comes strictly from `{colors.surface-card}` brightness step + `1px` `{colors.hairline}` stroke.

---

## Shapes

Compact, developer-ergonomic radii with **strict concentric nesting** (`R_inner = R_outer - Padding/Gap` approximation) so nested panels feel machined rather than accidental:

| Token | Value | Role |
|---|---|---|
| `{rounded.xs}` | `4px` | Inline code chips, mini probability bar fills, latency waterfall segments |
| `{rounded.sm}` | `6px` | Preset chips, compact table badges, segmented control active thumb |
| `{rounded.md}` | `8px` | Primary/secondary buttons, inputs, individual DAG nodes, Push-to-Talk control |
| `{rounded.lg}` | `12px` | Telemetry cards, composer dock, Compare inner panes, Security Termination banner |
| `{rounded.xl}` | `16px` | Outer recessed wells (`dag-canvas`, `compare-grid`), expanded morphing chat dock (`24px` pill-card on Kairo dock) |
| `{rounded.pill}` | `9999px` | Compact status pills (`B1_MICRO`, `PASS`, `0 px saved`, `STOP_PROMPT_INJECTION`) — **never full pills on primary CTA buttons** |

---

## Components

Every interactive control ships with complete state coverage: **default, hover, `:focus-visible` (`2px solid {colors.primary-ink}`, `2px` offset), active, disabled (`opacity: 0.45`, `cursor: not-allowed`), loading (inline skeleton/bar), and error**.

### Brand Mark & Logo Kit (`Liquid Kairo`)
KAIRO's official identity mark is **Liquid Kairo** (Concept A — organic viscous fluid silhouette in electric cobalt `#0007cd` → `#1d3cff` → `#638cff` with two crisp `#f5f6f8` capsule eyes, paired with custom geometric path lettering for `KAIRO` — zero `<text>` tags):
- **App Header (`top-nav-control`):** Use `kairo-symbol-fluid.svg` (`24–28px`) or `kairo-lockup-dark.svg` (`height: 24px`) on `#0f0f0f`.
- **GitHub README Hero:** Use `<picture>` switching automatically between `kairo-lockup-dark.svg` (dark mode) and `kairo-lockup-light.svg` (light mode), or `kairo-stacked-dark.svg` for centered banners.
- **Favicons & App Icons:** Use the optical small-size cut (`kairo-symbol-small.svg` / `favicon.ico` / `favicon.svg`, bolder eyes for `16–32 px` legibility) and `kairo-app-icon-cobalt.svg` / `kairo-symbol-app-icon.svg` on `#0f0f0f` rounded tiles (`rx=56` on `256×256`).
- **Clear Space & Minimum Size:** Maintain clear space equal to `1×` eye height around all sides; never render the full horizontal lockup below `120px` wide (switch to `kairo-symbol-small.svg` below `32px`).

### Iconography (`@phosphor-icons/react`)
All UI icons come exclusively from **Phosphor Icons** (`@phosphor-icons/react`, MIT) — zero emoji stand-ins and zero mixed stroke libraries:
- **`regular` weight (`16–18px`):** Standard inline controls (Send, Mic, Stop, Camera, Plus, Close, Expand/Collapse).
- **`duotone` weight (`16–20px`):** Active mode badges, routing policy icons, tool execution pills, and empty states (provides subtle layered depth on dark surfaces).
- **`fill` weight (`12–14px`):** Status indicators, lock/shield alerts, and active recording dot.

### Top Control Navigation (`top-nav-control`)
Single `56px` dark bar with bottom `1px solid {colors.hairline}`. Left: KAIRO wordmark + live provider status dots (`ONNX`, `Clef`, `Groq`, `OR` in `6px` semantic circles with hover latency tooltips). Center: 3-view segmented navigation (`Agent Chat`, `Compare`, `Benchmarks`). Right: Policy selector (`Auto` / `Eco` / `High Assurance`) and `Traces` drawer trigger.

### Signature Face of the Product: Kairo Viscous Orb & Morphing Chat Dock (`kairo-orb-stage` + `kairo-chat-dock`)
The unmistakable heart of KAIRO — blending an organic WebGL viscous-fluid character with spring-morphed input ergonomics:
- **Viscous Fluid Shader:** Multi-harmonic angular boundary displacement + fbm liquid marbling in Kairo's electric cobalt/cyan palette (`#0007cd` → `#2d58ff` → `#638cff`) with crisp off-white capsule eyes (`#f5f6f8`) that track the pointer, glance around autonomously when idle, and blink naturally.
- **Calm-Circle Rest vs. Interactive Viscous Fluidity:** At rest, Kairo stays close to a clean circle (`< 1.5%` subtle micro-breathing); hovering, poking, typing, morphing, or speaking smoothly ramps up viscous multi-harmonic edge deformation, culminating in live 5-band radial fluid waveforms while listening.
- **Right-Side Peeking Behind the Chat Bar (Desktop Default & Post-Tap Mobile):** Kairo rests tucked on the righter side (`left: 74%`) behind `{components.kairo-chat-dock}` with **~35% of his viscous dome** (just above his blinking, pointer-tracking eyes) peeking cleanly over the collapsed rim, perking up slightly to **~40%** when the chat box expands.
- **Dive-Into-Liquid Processing Capsule While Running:** The moment a query runs, Kairo ducks completely out of sight behind the chat bar while the chat bar fluidly morphs into a compact `276px × 58px` dark liquid-glass pill (`border-radius: 999px`) filled with Kairo's own marbled cobalt/cyan WebGL liquid wave sloshing along the bottom rim. Centered white stage text cross-morphs through `Routing...` → `Searching...` / `Looking...` → `Thinking...` → `Writing...` → `Done` (with a clean `Stop` pill directly underneath); on `Done`, the wave calmly subsides before morphing back into the chat bar and popping Kairo up with a blink.
- **Consistent Shape Morphing Across Devices:**
  - **Desktop / PC:** Chat bar is the default resting state with Kairo peeking behind it; **holding `Space`** (outside text focus, or holding the Mic/Orb control) smoothly morphs Kairo upward into the full centered viscous listening orb and morphs the bar into a sleek live-transcript listening pill. Releasing `Space` morphs seamlessly back.
  - **Mobile / Orb-First Mode:** Starts as the playful floating viscous Kairo orb; **single tap** fluidly morphs Kairo into the rounded chat box (with Kairo peeking behind it); **press & hold** keeps Kairo as the orb and immediately activates live fluid-waveform voice listening.
- **Chat Dock Controls (Tailored for KAIRO):**
  - Expanding `24px`-radius `{colors.surface-card}` bar (`320px` compact → `520px` expanded) with smooth height resize and top/bottom scroll fades.
  - Sliding **Attachment Tray** rising behind the bar (automatically lifting Kairo's peeking position so his eyes never collide with image thumbnails) + shared-element FLIP lightbox preview.
  - Bottom action bar with Phosphor icons: left side carries **Attach Image (`+`)** and a clean borderless **`Auto`** label with Phosphor sliders icon (no dot, no pill container); right side pairs a circular **Camera Pre-Arm Toggle** (crisp inverted `#f5f6f8` circle with `#0f0f0f` icon when armed — zero neon glow/dot) right beside the `#0007cd` **Kairo Voltage Blue** morphing **Mic / Send / Stop** circle. Active/focused composer uses machined dark-surface elevation (`#1b1d23`, crisp `1px` top specular edge, deep ambient shadow — zero heavy blue form-outline ring).
- **Pre-Armed Video + Audio Session & Attentive Kairo Shadow:** Toggling the Camera button beforehand **only arms Video + Audio mode** (updating the composer hint to *"Video armed — tap Mic to talk live"*, without opening the camera yet). Pressing **Mic** (or holding `Space`) starts the locked session:
  - **Voice-Only (video unarmed):** Full `236px` centered fluid waveform orb; camera toggle is hidden/locked for the session.
  - **Video + Audio (video pre-armed):** Opens the `16:9` Live Video Preview cleanly below Kairo (`132px`, perched above the top edge with only a small lower overlap), casts a real alpha-matched **deforming shadow** (`filter: drop-shadow(...)` on `#kairoCanvas`) directly onto the top of the camera frame in sync with Kairo's viscous ripples, and keeps Kairo's eyes **attentively gazing down & scanning into the camera frame**. The exact moment audio stops, the video section immediately folds away and releases the webcam.

### Assistant Reply Streaming (`AiStreamingText` — `components/ui/streaming-text.tsx`)
Kairo's completed or SSE-buffered text replies animate into the conversation stream using the `AiStreamingText` component (`data-slot="ai-streaming-text"`, `role="status"`, `aria-live="polite"`):
- **Pacing & Mode:** Default to `mode="word"` at `speed={18}` ms (or `mode="character"` at `12` ms for short 1-sentence answers) so replies feel crisp and responsive rather than sluggish.
- **Cursor Treatment:** `2px × 1.15em` pulsing vertical caret tinted in `{colors.primary-ink}` (`#638cff`), disappearing cleanly when `isComplete` is `true`.
- **Production Hardening (vs. raw 21st.dev snippet):** Keep `onComplete` in a ref (prevents re-triggering the animation on parent re-renders), track the latest `requestAnimationFrame` ID in a ref for leak-free cleanup, and render the full text immediately under `prefers-reduced-motion: reduce`.

### Signature Component 1: Live Execution DAG (`dag-canvas`)
Recessed `{colors.canvas-deep}` (`#000000`) instrument well displaying KAIRO's live SSE node flow horizontally (`Prompt Guard 22M` → `Stage 2a / Vision Gate` → `Clef-Omni` → `Model Tier + Tools` → `Confidence` → `Verifier / Stop`):
- **Skipped nodes** render dashed with `{colors.semantic-skipped}` text and a crisp `0 ms — skipped` tag.
- **Running node** pulses with `{components.dag-node-running}` (`{colors.semantic-info}`).
- **Succeeded node** locks to `{components.dag-node-succeeded}` with exact `ms` + token/KB badge.
- **Escalation (`E1–E5`)** animates an amber `{colors.semantic-warning}` curved edge (`Hop 0 -> Hop 1`) linking the initial tier to the upgraded tier (`{components.dag-node-escalated}`).
- **Prompt Injection Hard Block** illuminates `Prompt Guard 22M` in `{components.dag-node-blocked}` (`#ff5555`) with an explicit `X — TERMINATED` barrier before Clef/LLMs, leaving every downstream node dark (`0 calls`).

### Signature Component 2: Telemetry Inspector Cards (`telemetry-card`)
Four tightly stacked `{colors.surface-card}` panels in the right rail:
1. **Clef Decision & Tool Probabilities:** Compact horizontal bars (`height: 6px`, `{rounded.xs}`) showing `is_incoherent`, `needs_camera`, `tool_calculator`, `tool_unit_converter`, `tool_kb`, `tool_datetime`, `tool_web_search`, and `high_risk` with vertical dashed threshold ticks (`0.55` / `0.65` / `0.85`).
2. **Budget Envelope:** Displays assigned band pill (`B0_ZERO`..`B4_CRITICAL`), `reasoning_effort`, `max_tokens`, `max_hops`, `image_profile`, and live `budget_utilization_pct` bar.
3. **Confidence Calibration Gauge:** Horizontal meter plotting $C_t \in [0, 1]$ with vertical markers at $\tau_{\text{abstain}}$ and $\tau_{\text{accept}}(r)$, `<= 0.72` uncalibrated cap indicator when active, 5-signal mini bars (`s_tool`, `s_grounding`, `s_verifier`, `s_router`, `s_answer_quality`), and final `StopReason` pill.
4. **Latency Waterfall & Dual Cost Ledger:** Stacked horizontal ms bar per stage (`Prompt Guard`, `Clef`, `Tools`, `LLM`, `Verifier`, `TTS`) plus tabular KPIs (`Actual USD`, `Shadow USD`, `Tokens`, `Image KB Saved`).

### Signature Component 3: Hard Security Termination Banner (`security-termination-banner`)
Renders immediately in the conversation stream when local ONNX Prompt Guard 2 (`22M`) blocks direct or indirect injection: `{colors.semantic-error-bg}` surface, `1px solid {colors.semantic-error}`, shield-slash icon, exact source badge (`DIRECT_TEXT` / `INDIRECT_WEB_SEARCH` / etc.), `p_malicious` score, deterministic refusal message, and an explicit `0 Models Called • Stream Closed` pill.

### Signature Component 4: Side-by-Side Baseline Comparator (`compare-grid` + `compare-pane`)
2-pane dark engineering comparison board: left `{components.compare-pane}` runs **KAIRO Adaptive**; right pane runs the selected baseline (`FIXED_HEAVY` / `FIXED_SMALL` / `FIXED_RAG_MID`). The top delta strip highlights green `{colors.semantic-success}` savings pills (`-2,410 ms`, `-84% shadow cost`, `0 px vs 78 KB`) alongside answer and safety parity badges.

---

## Do's and Don'ts

### Do
- **Do** preserve dark-mode-only obsidian discipline (`{colors.canvas}` floor, `{colors.surface-panel}` rail, `{colors.surface-card}` cards, `{colors.canvas-deep}` exclusively for DAG/Compare/Trace wells).
- **Do** use **Phosphor Icons** (`@phosphor-icons/react`) consistently across every control (`regular` inline, `duotone` active/badges).
- **Do** keep Kairo's viscous orb morphing continuous across every state change (`orb ↔ chat bar ↔ peeking ↔ ducked-on-run ↔ hold-to-listen waveform`), respecting `prefers-reduced-motion`.
- **Do** use `{colors.primary}` (`#0007cd`) exclusively on filled primary buttons and `{colors.primary-ink}` (`#638cff`) on dark-surface focus rings, links, and active edges so every interactive element clears WCAG AA.
- **Do** render every millisecond, probability, token count, KB size, and USD figure in `JetBrains Mono` with `font-variant-numeric: tabular-nums`.
- **Do** display skipped `0 ms` DAG nodes explicitly in `{colors.semantic-skipped}` so dynamic compute savings are immediately visible in live traces.
- **Do** provide inline skeleton loading states and teaching empty states (suggesting the one-click demo presets) rather than blank panels or centered spinners.

### Don't
- **Don't** add marketing page artifacts (72px heroes, testimonial cards, SaaS pricing tables, 5-column footers, or 96px section gaps) into the Control Room.
- **Don't** place raw `#0007cd` text, icons, or thin borders directly on `#0f0f0f` or `#181a1f` surfaces (fails WCAG contrast).
- **Don't** use full pills (`9999px`) on primary or secondary buttons—keep buttons crisp at `{rounded.md}` (`8px`) and reserve pills strictly for status badges.
- **Don't** add drop shadows to resting cards, decorative violet gradients, or gratuitous page-load animations.
- **Don't** let Kairo's peeking eyes collide with the sliding image attachment tray or remain visible while a chat query is actively executing.
