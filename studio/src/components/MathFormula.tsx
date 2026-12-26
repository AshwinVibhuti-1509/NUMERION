import { useMemo } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";

interface MathFormulaProps {
  tex: string;
  display?: boolean;
  className?: string;
}

export function MathFormula({ tex, display = false, className }: MathFormulaProps) {
  const html = useMemo(() => {
    try {
      return katex.renderToString(tex, {
        displayMode: display,
        throwOnError: false,
        strict: "ignore",
      });
    } catch {
      return tex;
    }
  }, [tex, display]);

  if (display) {
    return (
      <div
        className={className}
        style={{ overflowX: "auto", padding: "0.35rem 0" }}
        aria-label={tex}
        dangerouslySetInnerHTML={{ __html: html }}
      />
    );
  }
  return <span className={className} aria-label={tex} dangerouslySetInnerHTML={{ __html: html }} />;
}
