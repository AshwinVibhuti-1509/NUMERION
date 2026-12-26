import { describe, expect, it } from "vitest";
import { STUDIO_LIMITS } from "../../src/engine/limits";
import {
  validateFiniteNumber,
  validateIntegerRange,
  validateSafeMathExpression,
  validateSquareMatrix,
} from "../../src/engine/validation";

describe("Safe Mathematical Expression Validator", () => {
  it("accepts standard whitelisted mathematical expressions", () => {
    expect(validateSafeMathExpression("x**2 - 2").valid).toBe(true);
    expect(validateSafeMathExpression("cos(x) - x").valid).toBe(true);
    expect(validateSafeMathExpression("exp(-x) + sin(pi * x) / (1 + abs(x))").valid).toBe(true);
  });

  it("rejects arbitrary Python/JS injection attempts", () => {
    expect(validateSafeMathExpression("__import__('os').system('ls')").valid).toBe(false);
    expect(validateSafeMathExpression("eval('1+1')").valid).toBe(false);
    expect(validateSafeMathExpression("window.alert(1)").valid).toBe(false);
    expect(validateSafeMathExpression("open('/etc/passwd')").valid).toBe(false);
    expect(validateSafeMathExpression("lambda x: x").valid).toBe(false);
    expect(validateSafeMathExpression("x; import sys").valid).toBe(false);
  });

  it("rejects unbalanced parentheses and overly long expressions", () => {
    expect(validateSafeMathExpression("sin(x").valid).toBe(false);
    expect(validateSafeMathExpression("sin(x))").valid).toBe(false);
    expect(validateSafeMathExpression("x+".repeat(70) + "1").valid).toBe(false);
  });
});

describe("Resource Limits & Numeric Validation", () => {
  it("enforces integer bounds for iterations, subintervals, and steps", () => {
    expect(validateIntegerRange(50, "Max iter", 1, STUDIO_LIMITS.ROOT_MAX_ITER_MAX).valid).toBe(true);
    expect(validateIntegerRange(501, "Max iter", 1, STUDIO_LIMITS.ROOT_MAX_ITER_MAX).valid).toBe(false);
    expect(validateIntegerRange(3.5, "Steps", 1, 4000).valid).toBe(false);
  });

  it("rejects non-finite numbers", () => {
    expect(validateFiniteNumber(Number.NaN, "a").valid).toBe(false);
    expect(validateFiniteNumber(Number.POSITIVE_INFINITY, "b").valid).toBe(false);
    expect(validateFiniteNumber(1.25, "x0", -10, 10).valid).toBe(true);
  });

  it("validates square matrices and RHS dimensions", () => {
    expect(validateSquareMatrix([[1, 0], [0, 1]], [1, 2]).valid).toBe(true);
    expect(validateSquareMatrix([[1]], [1]).valid).toBe(false);
    expect(validateSquareMatrix([[1, 0], [0, 1]], [1]).valid).toBe(false);
    expect(validateSquareMatrix([[1, Number.NaN], [0, 1]], [1, 2]).valid).toBe(false);
  });
});
