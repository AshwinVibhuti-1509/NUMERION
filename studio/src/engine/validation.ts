import {
  ALLOWED_MATH_CONSTANTS,
  ALLOWED_MATH_FUNCTIONS,
  STUDIO_LIMITS,
} from "./limits";

export interface ValidationOutcome {
  valid: boolean;
  error?: string;
}

/**
 * Validates a mathematical expression string before sending it to the Pyodide AST parser.
 * Rejects any Python/JS syntax, attributes, subscripts, imports, or disallowed identifiers.
 */
export function validateSafeMathExpression(expr: string): ValidationOutcome {
  const trimmed = expr.trim();
  if (!trimmed) {
    return { valid: false, error: "Expression cannot be empty." };
  }
  if (trimmed.length > STUDIO_LIMITS.EXPR_MAX_LENGTH) {
    return {
      valid: false,
      error: `Expression exceeds maximum length of ${STUDIO_LIMITS.EXPR_MAX_LENGTH} characters.`,
    };
  }
  // Only allow numbers, identifiers, basic arithmetic operators, parentheses, spaces, commas
  if (!/^[0-9a-zA-Z_+\-*/().,\s]+$/.test(trimmed)) {
    return {
      valid: false,
      error: "Expression contains disallowed characters. Use arithmetic operators and standard math functions only.",
    };
  }
  // Disallow dunder or attribute access (e.g. __import__, obj.attr)
  if (trimmed.includes("__") || /[a-zA-Z_]\s*\./.test(trimmed)) {
    return {
      valid: false,
      error: "Attribute access and dunder identifiers are not permitted.",
    };
  }
  // Check balanced parentheses
  let depth = 0;
  for (const ch of trimmed) {
    if (ch === "(") depth += 1;
    else if (ch === ")") depth -= 1;
    if (depth < 0) {
      return { valid: false, error: "Unbalanced closing parenthesis." };
    }
  }
  if (depth !== 0) {
    return { valid: false, error: "Unclosed parenthesis in expression." };
  }
  // Validate every identifier token against the strict whitelist
  const idents = trimmed.match(/[a-zA-Z_][a-zA-Z0-9_]*/g) ?? [];
  for (const id of idents) {
    if (!ALLOWED_MATH_FUNCTIONS.has(id) && !ALLOWED_MATH_CONSTANTS.has(id)) {
      return {
        valid: false,
        error: `Unsupported identifier '${id}'. Allowed variable: x; constants: pi, e; functions: sin, cos, tan, exp, log, sqrt, abs, cosh, sinh, tanh, atan.`,
      };
    }
  }
  return { valid: true };
}

export function validateFiniteNumber(
  value: number,
  label: string,
  min?: number,
  max?: number,
): ValidationOutcome {
  if (!Number.isFinite(value)) {
    return { valid: false, error: `${label} must be a finite real number.` };
  }
  if (min !== undefined && value < min) {
    return { valid: false, error: `${label} must be at least ${min}.` };
  }
  if (max !== undefined && value > max) {
    return { valid: false, error: `${label} must not exceed ${max}.` };
  }
  return { valid: true };
}

export function validateIntegerRange(
  value: number,
  label: string,
  min: number,
  max: number,
): ValidationOutcome {
  if (!Number.isInteger(value)) {
    return { valid: false, error: `${label} must be an integer.` };
  }
  if (value < min || value > max) {
    return { valid: false, error: `${label} must be between ${min} and ${max}.` };
  }
  return { valid: true };
}

export function validateSquareMatrix(A: number[][], b: number[]): ValidationOutcome {
  const n = A.length;
  if (n < STUDIO_LIMITS.LINALG_DIM_MIN || n > STUDIO_LIMITS.LINALG_API_DIM_MAX) {
    return {
      valid: false,
      error: `Matrix dimension must be between ${STUDIO_LIMITS.LINALG_DIM_MIN} and ${STUDIO_LIMITS.LINALG_API_DIM_MAX}.`,
    };
  }
  if (b.length !== n) {
    return { valid: false, error: `RHS vector length (${b.length}) must match matrix dimension (${n}).` };
  }
  for (let i = 0; i < n; i += 1) {
    if (!Array.isArray(A[i]) || A[i].length !== n) {
      return { valid: false, error: `Row ${i + 1} must contain exactly ${n} entries.` };
    }
    if (!Number.isFinite(b[i])) {
      return { valid: false, error: `RHS entry b[${i + 1}] must be finite.` };
    }
    for (let j = 0; j < n; j += 1) {
      if (!Number.isFinite(A[i][j])) {
        return { valid: false, error: `Matrix entry A[${i + 1},${j + 1}] must be finite.` };
      }
    }
  }
  return { valid: true };
}
