import { Component, type ReactNode, useEffect, useState } from "react";
import { GrainGradient } from "@paper-design/shaders-react";

interface GrainBackdropProps {
  /**
   * "home": slightly fuller peripheral atmosphere behind the hero Kairo orb.
   * "workspace": extra-restrained backdrop for long-form reading, tables, and DAG inspection.
   */
  variant?: "home" | "workspace";
}

class ShaderBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  render() {
    return this.state.failed ? null : this.props.children;
  }
}

/**
 * Subtle, non-distracting obsidian + deep-cobalt GrainGradient backdrop tailored to KAIRO.
 * Keeps the central reading corridor dark and high-contrast while lending tactile depth.
 */
export function GrainBackdrop({ variant = "workspace" }: GrainBackdropProps) {
  const [reducedMotion, setReducedMotion] = useState(
    () =>
      typeof window !== "undefined" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );

  useEffect(() => {
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    setReducedMotion(mq.matches);
    const onChange = (e: MediaQueryListEvent) => setReducedMotion(e.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  const isHome = variant === "home";

  return (
    <div
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 z-0 select-none overflow-hidden bg-[#0f0f0f]"
    >
      <ShaderBoundary>
        <div
          className={`pointer-events-none absolute inset-0 transition-opacity duration-500 ${
            isHome ? "opacity-[0.44]" : "opacity-[0.24]"
          }`}
        >
          <GrainGradient
            colorBack="#0f0f0f"
            colors={["#0b0f22", "#142257", "#0d172e", "#192d6b"]}
            shape="corners"
            softness={0.96}
            intensity={0.28}
            noise={0.3}
            scale={1.15}
            speed={reducedMotion ? 0 : 0.16}
            style={{ width: "100%", height: "100%", pointerEvents: "none" }}
          />
        </div>
      </ShaderBoundary>

      {/* Soft obsidian reading-corridor vignette so central text & telemetry stay razor-sharp */}
      <div
        className="pointer-events-none absolute inset-0 transition-opacity duration-500"
        style={{
          background: isHome
            ? "radial-gradient(ellipse 72% 62% at 50% 46%, rgba(15,15,15,0.48) 0%, rgba(15,15,15,0.16) 70%, rgba(15,15,15,0.55) 100%)"
            : "radial-gradient(ellipse 76% 68% at 50% 48%, rgba(15,15,15,0.72) 0%, rgba(15,15,15,0.34) 75%, rgba(15,15,15,0.62) 100%)",
        }}
      />
    </div>
  );
}
