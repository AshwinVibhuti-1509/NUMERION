# NUMERION Studio (`NU-STUDIO-M01`) — Source Preservation Report

## 1. Authoritative Development Source

- **Source Archive:** `NUMERION-M05-0.5.0-dev-R2-Handoff.zip`
- **Archive Size:** `17,245,954` bytes
- **Verified Archive SHA-256:** `302254686224b251a01b94e6d39c158a2e82b8b088a46d11a4377ca57807e7b4`
- **Preservation Status:** The original M05-R2 archive and the prior M05-R2 verification workspace were preserved completely untouched. All NUMERION Studio development was conducted in a separate isolated workspace (`NUMERION-Studio-Workspace/NUMERION`).

---

## 2. Ten Frozen Computational Files (M03-R2 Baseline Parity)

All ten frozen computational files under `src/numerion/` remain **10/10 byte-identical** to the accepted `NUMERION-M03-R2` computational baseline and the `NUMERION-M05-R2` handoff:

| File (`src/numerion/`) | Verified SHA-256 | Status |
|---|---|---|
| `_array_validation.py` | `cb3d111595283106ef5a450b68be603f79607adc0c35126a09b634bc5f9bfcd8` | Byte-identical |
| `_validation.py` | `cc97b476c9e9f4bc3b7186e71ed7d45c8ed142cecbbab7babe02bef3fe4e7b17` | Byte-identical |
| `analysis.py` | `8dbe58d87bb0e15f39737f67e69fb26221f6f0d93e6bfe4e514df1c70fdc22a4` | Byte-identical |
| `exceptions.py` | `0006d60d47a88e75bc152832fb74a542b8a2271cd3fe7d6e35de585532c9d1dd` | Byte-identical |
| `integration.py` | `b601f151b7aca31bdf564d09bb072d9c35d78faa1fb39435b2268fc41c966704` | Byte-identical |
| `interpolation.py` | `06ff2b9c486e84b2b367f2213f8ba9c4961dc52622e4296d9e306a4f423505dd` | Byte-identical |
| `linalg.py` | `2d7e3170611c3a6d7b4a28cc50b10d7b4522fcd2ad47ce893e78cf81880b83b4` | Byte-identical |
| `ode.py` | `cbed2512fe63a766dc6e8eb33c77757d0e6421a0b5572a5f895694d4c9672dac` | Byte-identical |
| `py.typed` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | Byte-identical |
| `roots.py` | `f6a99aa3784fbc11c4561d13243eb40701c58431e64f00ed90fc740303fddb0a` | Byte-identical |

The eleventh package file, `__init__.py` (public exports and version metadata, SHA-256 `9c5c9c3c83894b8f7b0179419d1e4d42721ee1c1b40dea8e4ca03e3b1804c5ed`), is byte-identical to the `NUMERION-M05-R2` handoff. All **11/11** package files are also byte-identical to the copies inside the bundled wheel.

---

## 3. Browser Runtime Wheel Integrity

NUMERION Studio does **not** rewrite any numerical algorithms in JavaScript or TypeScript. Instead, it installs and executes the unmodified Python distribution wheel inside a dedicated Pyodide Web Worker:

- **Wheel Artifact:** `studio/public/wheels/numerion-0.5.0.dev0-py3-none-any.whl`
- **Size:** `53,363` bytes
- **SHA-256:** `c1227fbed0409d9720c6b1026bb27ae6270669e7d4c83328128c0e258ff2e129`
- **Parity:** Byte-identical to `dist/numerion-0.5.0.dev0-py3-none-any.whl` in `NUMERION-M05-0.5.0-dev-R2-Handoff.zip`.
- **Entry Point Coverage:** All 19 public numerical entry points (`bisect`, `newton`, `secant`, `trapezoidal`, `simpson`, `lu_factor`, `forward_substitute`, `backward_substitute`, `lu_solve`, `gaussian_solve`, `residual`, `normalized_backward_error`, `BarycentricInterpolator`, `euler`, `rk2`, `rk4`, `absolute_error`, `relative_error`, `estimate_convergence_order`) were verified live inside Pyodide `0.29.5` (Python `3.13.2`, NumPy `2.2.5`).

---

## 4. Separation of Verification Scope

- **NUMERION Studio (`NU-STUDIO-M01`)** verification covers the interactive browser frontend, Pyodide worker runtime integration, input validation, resource limits, worker recovery, real-browser E2E flows, themes, and responsive layout.
- **NUMERION Python Library (`M05-R2`)** verification remains governed by the M05-R2 verification record. Passing Studio E2E checks does **not** alter or close open M05-R2 Python release-engineering items (see `KNOWN_LIMITATIONS.md`).
