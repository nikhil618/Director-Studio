import { useEffect, useState } from "react";

export type ColorMode = "dark" | "light";

const STORAGE_KEY = "director-studio:color-mode";

export function readColorMode(): ColorMode {
  try {
    return window.localStorage.getItem(STORAGE_KEY) === "light" ? "light" : "dark";
  } catch {
    return "dark";
  }
}

export function applyColorMode(mode: ColorMode) {
  document.documentElement.setAttribute("data-color-mode", mode);
}

/** Dark is the default; the choice persists across visits. */
export function ColorModeToggle() {
  const [mode, setMode] = useState<ColorMode>(readColorMode);

  useEffect(() => {
    applyColorMode(mode);
    try {
      window.localStorage.setItem(STORAGE_KEY, mode);
    } catch {
      /* storage unavailable: the choice lasts for this visit only */
    }
  }, [mode]);

  const next: ColorMode = mode === "dark" ? "light" : "dark";
  return (
    <button
      type="button"
      className="color-mode-toggle"
      aria-label={`Switch to ${next} mode`}
      title={`Switch to ${next} mode`}
      onClick={() => setMode(next)}
    >
      {mode === "dark" ? (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" aria-hidden="true">
          <circle cx="12" cy="12" r="4" />
          <path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" />
        </svg>
      ) : (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z" />
        </svg>
      )}
    </button>
  );
}
