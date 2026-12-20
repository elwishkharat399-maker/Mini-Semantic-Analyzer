# Mini Semantic Analyzer for Error Detection

A compiler-grade semantic analyzer web application for Python and JavaScript, featuring offline rule-based semantic analysis and optional Gemini AI reasoning.

## Features (11 Semantic Analysis Groups)

1. **Type Checking**: Type inference, compatibility, return type validation, illegal type mix detection.
2. **Scope & Binding Resolution**: Lexical scoping, nested scopes, global/nonlocal binding, shadowing detection.
3. **Symbol Table Management**: Complete symbol tracking (names, types, visibility, lifetime, parameters).
4. **Name Checking**: Undefined variable detection, duplicate function/import definitions.
5. **Type Conversion & Coercion Handling**: Flags illegal conversions (e.g. string & integer operations).
6. **Function Validation**: Parameter count checking at call sites, return consistency, infinite recursion detection.
7. **Flow & Control Checks**: Unreachable code, break/continue outside loops, return outside functions, infinite loops.
8. **Constant & Literal Validation**: Constant re-assignment detection (`UPPER_CASE`), division by zero.
9. **Operator Semantics**: Bitwise operators on non-integers, unary operations, string concatenation inside loops.
10. **Array & Structure Validation**: Out-of-bounds indexing, none-attribute access, subscripts on non-subscriptables.
11. **Semantic Error Reporting**: Line-numbered diagnostics with severity levels (Critical, Warning, Info) and actionable suggestions.

## How to Run

### Option 1: Standalone Windows Executable (.exe)
Download `MiniSemanticAnalyzer.exe` from the Releases section and double-click to run. No Python installation required!

### Option 2: Run with Python
```bash
pip install -r requirements.txt
python app.py
```
Then visit `http://127.0.0.1:5000` in your web browser.
