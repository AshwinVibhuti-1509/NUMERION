import { useEffect, useRef } from "react";
import Plotly from "plotly.js-dist-min";
import type { ThemeMode } from "../engine/types";

interface SciPlotProps {
  data: Record<string, unknown>[];
  layout?: Record<string, unknown>;
  theme: ThemeMode;
  height?: number;
  ariaLabel?: string;
}

export function SciPlot({
  data,
  layout = {},
  theme,
  height = 340,
  ariaLabel = "Scientific figure",
}: SciPlotProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const isDark = theme === "dark";
    const bg = isDark ? "#171614" : "#F7F3EC";
    const grid = isDark ? "#332E29" : "#DDD3C3";
    const fg = isDark ? "#F5EFE5" : "#1C1916";
    const muted = isDark ? "#CBBCA9" : "#4A4239";

    const mergedLayout = {
      autosize: true,
      height,
      paper_bgcolor: bg,
      plot_bgcolor: bg,
      font: {
        family: '"IBM Plex Sans", "Segoe UI", sans-serif',
        color: fg,
        size: 12,
      },
      margin: { t: 38, r: 22, b: 48, l: 58 },
      colorway: isDark
        ? ["#C78355", "#E9B89C", "#90B883", "#D97365", "#A89B8C"]
        : ["#9C582D", "#4A4239", "#2E6B3E", "#A33329", "#7D6B59"],
      legend: {
        orientation: "h",
        yanchor: "bottom",
        y: 1.02,
        xanchor: "left",
        x: 0,
        font: { size: 11, color: muted },
      },
      xaxis: {
        gridcolor: grid,
        zerolinecolor: grid,
        linecolor: grid,
        tickfont: { family: '"IBM Plex Mono", Consolas, monospace', size: 11 },
        ...((layout.xaxis as Record<string, unknown> | undefined) ?? {}),
      },
      yaxis: {
        gridcolor: grid,
        zerolinecolor: grid,
        linecolor: grid,
        tickfont: { family: '"IBM Plex Mono", Consolas, monospace', size: 11 },
        ...((layout.yaxis as Record<string, unknown> | undefined) ?? {}),
      },
      ...layout,
    };

    void Plotly.react(el, data as never, mergedLayout as never, {
      responsive: true,
      displaylogo: false,
      modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"],
    });

    const onResize = () => {
      if (containerRef.current) {
        Plotly.Plots.resize(containerRef.current);
      }
    };
    window.addEventListener("resize", onResize);
    return () => {
      window.removeEventListener("resize", onResize);
    };
  }, [data, layout, theme, height]);

  return (
    <div
      ref={containerRef}
      className="plot-box"
      role="img"
      aria-label={ariaLabel}
      style={{ minHeight: `${height}px` }}
    />
  );
}
