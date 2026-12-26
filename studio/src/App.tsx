import { useEffect, useState } from "react";
import { EngineStatusBar } from "./components/EngineStatusBar";
import type { LabId, NavSection, ThemeMode } from "./engine/types";
import { workerManager, type EngineState } from "./engine/workerManager";
import { Lab01Roots } from "./labs/Lab01Roots";
import { Lab02Integration } from "./labs/Lab02Integration";
import { Lab03LinearAlgebra } from "./labs/Lab03LinearAlgebra";
import { Lab04Interpolation } from "./labs/Lab04Interpolation";
import { Lab05ODE } from "./labs/Lab05ODE";
import { Lab06Stability } from "./labs/Lab06Stability";
import { AboutPage } from "./pages/AboutPage";
import { AcademyPage } from "./pages/AcademyPage";
import { AppliedSciencePage } from "./pages/AppliedSciencePage";
import { BenchmarksPage } from "./pages/BenchmarksPage";
import { DocsPage } from "./pages/DocsPage";
import { HomePage } from "./pages/HomePage";

const NAV_ITEMS: Array<{ id: NavSection; label: string }> = [
  { id: "home", label: "Home" },
  { id: "labs", label: "Laboratories" },
  { id: "applied", label: "Applied Science" },
  { id: "academy", label: "Academy" },
  { id: "benchmarks", label: "Benchmarks" },
  { id: "docs", label: "Documentation" },
  { id: "about", label: "About & Limitations" },
];

const LAB_ITEMS: Array<{ id: LabId; num: string; label: string }> = [
  { id: "roots", num: "LAB 01", label: "Root Finding" },
  { id: "integration", num: "LAB 02", label: "Numerical Integration" },
  { id: "linalg", num: "LAB 03", label: "Linear Algebra" },
  { id: "interpolation", num: "LAB 04", label: "Interpolation" },
  { id: "ode", num: "LAB 05", label: "Differential Equations" },
  { id: "stability", num: "LAB 06", label: "Numerical Stability" },
];

function readSaved<T extends string>(key: string, fallback: T): T {
  try {
    const val = window.localStorage.getItem(key);
    return (val as T) || fallback;
  } catch {
    return fallback;
  }
}

export function App() {
  const [theme, setTheme] = useState<ThemeMode>(() => readSaved<ThemeMode>("numerion_theme", "dark"));
  const [section, setSection] = useState<NavSection>(() => readSaved<NavSection>("numerion_section", "home"));
  const [activeLab, setActiveLab] = useState<LabId>(() => readSaved<LabId>("numerion_lab", "roots"));
  const [engineState, setEngineState] = useState<EngineState>(() => workerManager.getState());

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      window.localStorage.setItem("numerion_theme", theme);
    } catch {
      /* ignore storage errors */
    }
  }, [theme]);

  useEffect(() => {
    try {
      window.localStorage.setItem("numerion_section", section);
      window.localStorage.setItem("numerion_lab", activeLab);
    } catch {
      /* ignore storage errors */
    }
  }, [section, activeLab]);

  useEffect(() => {
    return workerManager.subscribe(setEngineState);
  }, []);

  const handleNavigate = (nextSection: NavSection, lab?: LabId) => {
    setSection(nextSection);
    if (lab) setActiveLab(lab);
  };

  return (
    <div className="app-shell">
      <a className="skip-link" href="#main-content">
        Skip to laboratory workspace
      </a>

      <header className="top-header">
        <div className="header-inner">
          <button
            type="button"
            className="brand-mark"
            onClick={() => handleNavigate("home")}
            aria-label="NUMERION Studio Home"
          >
            <span className="brand-name">NUMERION</span>
            <span className="brand-sub">Studio · 0.5.0-dev</span>
          </button>

          <nav className="primary-nav" aria-label="Primary navigation">
            {NAV_ITEMS.map((item) => (
              <button
                key={item.id}
                type="button"
                className={`nav-btn ${section === item.id ? "active" : ""}`}
                aria-current={section === item.id ? "page" : undefined}
                onClick={() => handleNavigate(item.id)}
                data-testid={`nav-${item.id}`}
              >
                {item.label}
              </button>
            ))}
          </nav>

          <div className="header-actions">
            <button
              type="button"
              className="icon-btn"
              onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
              data-testid="btn-theme-toggle"
              aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
            >
              {theme === "dark" ? "Warm Light" : "Obsidian Dark"}
            </button>
          </div>
        </div>
      </header>

      <EngineStatusBar
        state={engineState}
        onInitialize={() => void workerManager.ensureInitialized().catch(() => {})}
        onRecover={() => workerManager.terminateAndRecover()}
      />

      <main id="main-content" className="main-content" tabIndex={-1}>
        {section === "home" ? <HomePage engineState={engineState} onNavigate={handleNavigate} /> : null}

        {section === "labs" ? (
          <div className="lab-shell" data-testid="page-labs">
            <aside className="lab-sidebar" aria-label="Laboratory selector">
              {LAB_ITEMS.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  className={`lab-tab-btn ${activeLab === item.id ? "active" : ""}`}
                  aria-current={activeLab === item.id ? "true" : undefined}
                  onClick={() => setActiveLab(item.id)}
                  data-testid={`lab-tab-${item.id}`}
                >
                  <span className="lab-tab-num">{item.num}</span>
                  <span>{item.label}</span>
                </button>
              ))}
            </aside>
            <div>
              {activeLab === "roots" ? <Lab01Roots theme={theme} /> : null}
              {activeLab === "integration" ? <Lab02Integration theme={theme} /> : null}
              {activeLab === "linalg" ? <Lab03LinearAlgebra /> : null}
              {activeLab === "interpolation" ? <Lab04Interpolation theme={theme} /> : null}
              {activeLab === "ode" ? <Lab05ODE theme={theme} /> : null}
              {activeLab === "stability" ? <Lab06Stability theme={theme} /> : null}
            </div>
          </div>
        ) : null}

        {section === "applied" ? <AppliedSciencePage theme={theme} /> : null}
        {section === "academy" ? <AcademyPage /> : null}
        {section === "benchmarks" ? <BenchmarksPage theme={theme} /> : null}
        {section === "docs" ? <DocsPage /> : null}
        {section === "about" ? <AboutPage /> : null}
      </main>

      <footer className="site-footer">
        <div className="footer-inner">
          <span>PROJECT FORGE — NUMERION Studio (1.0.0-preview) · Frozen Core 0.5.0.dev0</span>
          <span>Owner: Ashwin Vibhuti · Pre-1.0 Educational Scientific Instrument</span>
        </div>
      </footer>
    </div>
  );
}
export default App;
