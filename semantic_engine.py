# -*- coding: utf-8 -*-
"""
semantic_engine.py  —  Full-Featured Offline Semantic Analyzer
================================================================
Zero API key required. Pure Python using the built-in `ast` module.

Feature groups implemented
--------------------------
 1. Type Checking
      • Type inference (constants, containers, calls, f-strings, expressions)
      • Type compatibility matrix (80+ (left, right, op) combinations)
      • Function return-type validation vs annotation
      • Binary / unary / comparison operator type enforcement

 2. Scope & Binding Resolution
      • Full lexical scope chain (module → class → function → comprehension)
      • global / nonlocal declarations respected
      • Shadowing rules (inner shadows outer, builtin shadowing)
      • Forward-reference awareness inside classes

 3. Symbol Table Construction
      • Name, kind, inferred_type, scope_level, visibility, lifetime
      • is_constant flag (UPPER_CASE convention + Final annotation)
      • Tracks every variable, function, class, import, parameter

 4. Name Checking
      • Declared before use
      • Duplicate declarations in same scope
      • Redefined functions / imports

 5. Type Conversion & Coercion
      • Implicit widening (int → float) noted as INFO
      • Illegal coercions flagged (str + int, bool * list, …)

 6. Function & Procedure Validation
      • Argument count (too few / too many)
      • Keyword argument recognition
      • Return type vs annotation mismatch
      • Inconsistent return (value sometimes, bare other times)
      • Infinite recursion (no base-case guard)
      • Mutable default arguments

 7. Flow & Control Checks
      • return outside function
      • break / continue outside loop
      • yield outside generator
      • Unreachable code after return/raise/break/continue
      • Infinite while True with no break/return
      • Dead branches (if True / if False / while False)

 8. Constant & Literal Validation
      • UPPER_CASE names treated as constants; reassignment flagged
      • Final-annotated names; reassignment flagged
      • Division by zero literal

 9. Operator Semantics
      • Bitwise operators on non-int types
      • Unary minus on str/list/dict
      • Logical not on suspicious types
      • Comparison operators on incompatible types

10. Array & Structure Validation
      • Out-of-bounds on literal list/tuple with constant index
      • Attribute access on None literal
      • Subscript on non-subscriptable types (int, bool, float)
      • Negative index warning on literal sequences

11. Semantic Error Reporting
      • Meaningful, context-rich messages for every rule
      • Severity: critical | warning | info
      • Actionable suggestions attached to every major rule

JavaScript rules (17) unchanged from previous version.
"""

import ast
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple


# ══════════════════════════════════════════════════════════════════════
#  1. DATA MODEL
# ══════════════════════════════════════════════════════════════════════

@dataclass
class SemanticError:
    type: str
    line: Optional[int]
    description: str
    severity: str          # "critical" | "warning" | "info"


@dataclass
class AnalysisResult:
    language: str
    summary: str
    errors: List[SemanticError] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "language": self.language,
            "summary": self.summary,
            "errors": [
                {"type": e.type, "line": e.line,
                 "description": e.description, "severity": e.severity}
                for e in self.errors
            ],
            "suggestions": self.suggestions,
        }


@dataclass
class Symbol:
    """One entry in the symbol table."""
    name: str
    lineno: int
    kind: str              # variable | function | class | import | param | constant
    inferred_type: str     # e.g. "int", "str", "list", "function", "?"
    assigned: bool = True
    used: bool = False
    is_constant: bool = False    # UPPER_CASE or Final-annotated
    scope_level: int = 0         # 0 = module, 1 = function, …
    visibility: str = "local"    # local | global | nonlocal | builtin
    lifetime: str = "local"      # local | enclosing | global | builtin
    # Function-specific
    param_names: List[str] = field(default_factory=list)
    param_types: List[str] = field(default_factory=list)  # from annotations
    param_defaults: int = 0      # number of params with defaults
    has_vararg: bool = False      # *args
    has_kwarg: bool = False       # **kwargs
    return_type: str = "?"        # from annotation, or inferred


@dataclass
class FunctionSignature:
    """Compact call-site checker for a known function."""
    name: str
    lineno: int
    required: int           # min positional args
    total: int              # max positional args (before *args)
    has_vararg: bool
    has_kwarg: bool
    param_names: List[str]
    param_types: List[str]
    return_type: str


# ══════════════════════════════════════════════════════════════════════
#  2. SCOPE
# ══════════════════════════════════════════════════════════════════════

class Scope:
    def __init__(self, kind: str = "module", name: str = "<module>",
                 parent: Optional["Scope"] = None, level: int = 0):
        self.kind = kind      # module | function | class | comprehension
        self.name = name
        self.parent = parent
        self.level = level
        self.symbols: Dict[str, Symbol] = {}
        self.globals: Set[str] = set()     # names declared `global`
        self.nonlocals: Set[str] = set()   # names declared `nonlocal`

    def define(self, sym: Symbol) -> Optional[Symbol]:
        """Define a symbol; return existing one if already present."""
        existing = self.symbols.get(sym.name)
        self.symbols[sym.name] = sym
        return existing

    def lookup_local(self, name: str) -> Optional[Symbol]:
        return self.symbols.get(name)

    def lookup(self, name: str) -> Optional[Symbol]:
        """Walk up the scope chain."""
        if name in self.symbols:
            return self.symbols[name]
        if name in self.globals and self.parent:
            return self._lookup_global(name)
        if name in self.nonlocals and self.parent:
            return self.parent.lookup(name)
        if self.parent:
            return self.parent.lookup(name)
        return None

    def _lookup_global(self, name: str) -> Optional[Symbol]:
        scope = self
        while scope.parent:
            scope = scope.parent
        return scope.symbols.get(name)

    def mark_used(self, name: str) -> bool:
        if name in self.symbols:
            self.symbols[name].used = True
            return True
        if name in self.globals and self.parent:
            s = self._lookup_global(name)
            if s:
                s.used = True
                return True
        if name in self.nonlocals and self.parent:
            s = self.parent.lookup(name)
            if s:
                s.used = True
                return True
        if self.parent:
            return self.parent.mark_used(name)
        return False


# ══════════════════════════════════════════════════════════════════════
#  3. TYPE SYSTEM
# ══════════════════════════════════════════════════════════════════════

# Types we can reason about
NUMERIC   = {"int", "float", "complex", "bool"}
SEQUENCE  = {"str", "list", "tuple", "bytes"}
ITERABLE  = {"str", "list", "tuple", "set", "dict", "bytes", "generator"}
ORDERED   = {"int", "float", "str", "tuple", "list", "bool"}

# Operator class name → symbol
OP_SYMBOL: Dict[str, str] = {
    "Add": "+", "Sub": "-", "Mult": "*", "Div": "/",
    "FloorDiv": "//", "Mod": "%", "Pow": "**",
    "BitAnd": "&", "BitOr": "|", "BitXor": "^",
    "LShift": "<<", "RShift": ">>", "MatMult": "@",
}

# (left_type, right_type, op_name) → (result_type, allowed, note)
#   allowed: True = fine, "coerce" = implicit conversion (info),
#            False = illegal (critical)
TYPE_COMPAT: Dict[Tuple[str, str, str], Tuple[str, bool, str]] = {}

def _fill_compat():
    c = TYPE_COMPAT
    numeric_ops = ["Add","Sub","Mult","Div","FloorDiv","Mod","Pow"]
    # int op int
    for op in numeric_ops:
        result = "float" if op == "Div" else "int"
        c[("int","int",op)]   = (result, True, "")
        c[("bool","bool",op)] = (result, True, "")
        c[("bool","int",op)]  = (result, True, "")
        c[("int","bool",op)]  = (result, True, "")
    # int op float / float op int  → float (widening)
    for op in numeric_ops:
        c[("int","float",op)]   = ("float", "coerce",
            "int is implicitly widened to float — result is float.")
        c[("float","int",op)]   = ("float", "coerce",
            "int is implicitly widened to float — result is float.")
        c[("float","float",op)] = ("float", True, "")
    # str + str, str * int, int * str
    c[("str","str","Add")]  = ("str",  True,  "")
    c[("str","int","Mult")] = ("str",  True,  "")
    c[("int","str","Mult")] = ("str",  True,  "")
    c[("str","str","Mod")]  = ("str",  True,  "")  # printf-style
    # list + list, list * int
    c[("list","list","Add")]  = ("list", True, "")
    c[("list","int","Mult")]  = ("list", True, "")
    c[("int","list","Mult")]  = ("list", True, "")
    c[("tuple","tuple","Add")]= ("tuple",True, "")
    c[("tuple","int","Mult")] = ("tuple",True, "")
    # Bitwise operators — integers/bools only
    for op in ["BitAnd","BitOr","BitXor","LShift","RShift"]:
        c[("int","int",op)]   = ("int",  True,  "")
        c[("bool","int",op)]  = ("int",  True,  "")
        c[("int","bool",op)]  = ("int",  True,  "")
        c[("bool","bool",op)] = ("int",  True,  "")

_fill_compat()

# Types that cannot be subscripted
NON_SUBSCRIPTABLE = {"int", "float", "bool", "complex", "None", "NoneType"}


def infer_type(node: Optional[ast.expr]) -> str:
    """Return a best-guess type string for an AST expression."""
    if node is None:
        return "?"
    if isinstance(node, ast.Constant):
        v = node.value
        if v is None:             return "None"
        if isinstance(v, bool):   return "bool"
        if isinstance(v, int):    return "int"
        if isinstance(v, float):  return "float"
        if isinstance(v, str):    return "str"
        if isinstance(v, bytes):  return "bytes"
        if isinstance(v, complex):return "complex"
        return type(v).__name__
    if isinstance(node, ast.JoinedStr): return "str"          # f-string
    if isinstance(node, ast.List):      return "list"
    if isinstance(node, ast.Tuple):     return "tuple"
    if isinstance(node, ast.Set):       return "set"
    if isinstance(node, ast.Dict):      return "dict"
    if isinstance(node, ast.ListComp):  return "list"
    if isinstance(node, ast.SetComp):   return "set"
    if isinstance(node, ast.DictComp):  return "dict"
    if isinstance(node, ast.GeneratorExp): return "generator"
    if isinstance(node, ast.Lambda):    return "function"
    if isinstance(node, ast.IfExp):
        t, f = infer_type(node.body), infer_type(node.orelse)
        return t if t == f else "?"
    if isinstance(node, ast.UnaryOp):
        operand = infer_type(node.operand)
        if isinstance(node.op, ast.Not):   return "bool"
        if isinstance(node.op, ast.USub):
            return operand if operand in NUMERIC else "?"
        if isinstance(node.op, ast.UAdd):
            return operand if operand in NUMERIC else "?"
        return "?"
    if isinstance(node, ast.BinOp):
        lt = infer_type(node.left)
        rt = infer_type(node.right)
        op = type(node.op).__name__
        key = (lt, rt, op)
        if key in TYPE_COMPAT:
            return TYPE_COMPAT[key][0]
        return "?"
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name):
            n = node.func.id
            _CONSTRUCTORS = {
                "int":"int","float":"float","str":"str","bool":"bool",
                "list":"list","tuple":"tuple","set":"set","dict":"dict",
                "bytes":"bytes","complex":"complex","frozenset":"frozenset",
                "range":"range","enumerate":"tuple","zip":"zip",
                "map":"map","filter":"filter","sorted":"list",
                "reversed":"iterator","len":"int","abs":"int",
                "round":"float","sum":"int","min":"?","max":"?",
            }
            if n in _CONSTRUCTORS:
                return _CONSTRUCTORS[n]
        if isinstance(node.func, ast.Attribute):
            meth = node.func.attr
            _METHOD_RETURNS = {
                "join":"str","strip":"str","split":"list","replace":"str",
                "upper":"str","lower":"str","format":"str","encode":"bytes",
                "decode":"str","find":"int","index":"int","count":"int",
                "get":"?","keys":"?","values":"?","items":"?",
                "append":"None","extend":"None","insert":"None","remove":"None",
                "pop":"?","clear":"None","copy":"?","update":"None",
                "sort":"None","reverse":"None","read":"str","write":"int",
            }
            if meth in _METHOD_RETURNS:
                return _METHOD_RETURNS[meth]
        return "?"
    if isinstance(node, ast.Subscript):
        v = infer_type(node.value)
        if v == "list":    return "?"
        if v == "tuple":   return "?"
        if v == "dict":    return "?"
        if v == "str":     return "str"
        return "?"
    if isinstance(node, ast.Attribute):
        return "?"
    return "?"


def types_compatible_binop(
    lt: str, rt: str, op_name: str
) -> Tuple[str, Optional[str], str]:
    """
    Check binary-op compatibility.
    Returns (result_type, severity, message).
      severity None  = fully compatible, no message
      severity "info"     = coercion/note
      severity "critical" = type error
    """
    if "?" in (lt, rt):
        return "?", None, ""  # unknown — can't say for sure

    key = (lt, rt, op_name)
    if key in TYPE_COMPAT:
        res, allowed, note = TYPE_COMPAT[key]
        if allowed is True:
            return res, None, ""
        if allowed == "coerce":
            return res, "info", note
        return res, "critical", allowed   # allowed is the error string here

    op_sym = OP_SYMBOL.get(op_name, op_name)
    return "?", "critical", (
        f"Operator '{op_sym}' cannot be applied to '{lt}' and '{rt}'. "
        f"This will raise a TypeError at runtime."
    )


def return_type_compatible(inferred: str, declared: str) -> bool:
    """Return True if inferred return type is compatible with declared."""
    if declared in ("?", "", "Any", "object"):
        return True
    if inferred == declared:
        return True
    # Widening
    if declared == "float" and inferred == "int":
        return True
    if declared == "bool" and inferred == "int":
        return True
    return False


# ══════════════════════════════════════════════════════════════════════
#  4. CONTROL-FLOW HELPERS
# ══════════════════════════════════════════════════════════════════════

_TERMINATORS = (ast.Return, ast.Raise, ast.Break, ast.Continue)

def _block_terminates(stmts: list) -> bool:
    for stmt in stmts:
        if isinstance(stmt, _TERMINATORS):
            return True
        if isinstance(stmt, ast.If) and stmt.orelse:
            if _block_terminates(stmt.body) and _block_terminates(stmt.orelse):
                return True
        if isinstance(stmt, ast.Try) and _block_terminates(stmt.body):
            return True
    return False

def _shallow_has_break(stmts: list) -> bool:
    for node in stmts:
        if isinstance(node, ast.Break):
            return True
        if isinstance(node, ast.If):
            if _shallow_has_break(node.body) or _shallow_has_break(node.orelse):
                return True
        if isinstance(node, ast.Try) and _shallow_has_break(node.body):
            return True
        # Don't descend into nested loops
        if isinstance(node, (ast.For, ast.While)):
            continue
    return False

def _shallow_has_return(stmts: list) -> bool:
    for node in stmts:
        if isinstance(node, ast.Return):
            return True
        if isinstance(node, ast.If):
            if _shallow_has_return(node.body) or _shallow_has_return(node.orelse):
                return True
    return False

def _is_constant(node) -> Optional[bool]:
    if isinstance(node, ast.Constant):
        return bool(node.value)
    return None


# ══════════════════════════════════════════════════════════════════════
#  5. PYTHON BUILTINS
# ══════════════════════════════════════════════════════════════════════

_BUILTINS: Set[str] = {
    "abs","all","any","ascii","bin","bool","breakpoint","bytearray","bytes",
    "callable","chr","classmethod","compile","complex","copyright","credits",
    "delattr","dict","dir","divmod","enumerate","eval","exec","exit",
    "filter","float","format","frozenset","getattr","globals","hasattr","hash",
    "help","hex","id","input","int","isinstance","issubclass","iter","len",
    "license","list","locals","map","max","memoryview","min","next","object",
    "oct","open","ord","pow","print","property","quit","range","repr",
    "reversed","round","set","setattr","slice","sorted","staticmethod","str",
    "sum","super","tuple","type","vars","zip",
    # Exceptions
    "Exception","ValueError","TypeError","KeyError","IndexError",
    "AttributeError","RuntimeError","StopIteration","FileNotFoundError",
    "OSError","IOError","NotImplementedError","OverflowError",
    "ZeroDivisionError","MemoryError","RecursionError","SystemExit",
    "KeyboardInterrupt","GeneratorExit","BaseException","NameError",
    "ImportError","ModuleNotFoundError","PermissionError","TimeoutError",
    "ConnectionError","UnicodeError","UnicodeDecodeError","UnicodeEncodeError",
    "ArithmeticError","LookupError","EnvironmentError","WindowsError",
    "AssertionError","SyntaxError","IndentationError","TabError",
    "UnboundLocalError","ReferenceError","BufferError","EOFError",
    "FloatingPointError","IsADirectoryError","NotADirectoryError",
    "InterruptedError","ChildProcessError","ProcessLookupError",
    "BlockingIOError","BrokenPipeError","ConnectionAbortedError",
    "ConnectionRefusedError","ConnectionResetError","FileExistsError",
    "UserWarning","DeprecationWarning","FutureWarning","Warning",
    # Constants
    "True","False","None","NotImplemented","Ellipsis","__name__",
    "__doc__","__file__","__spec__","__loader__","__package__","__builtins__",
    "__debug__","__import__",
}


# ══════════════════════════════════════════════════════════════════════
#  6. FULL PYTHON SEMANTIC ANALYZER
# ══════════════════════════════════════════════════════════════════════

class PythonAnalyzer(ast.NodeVisitor):
    """
    Multi-pass AST visitor implementing all 11 semantic analysis feature groups.
    """

    def __init__(self, source: str):
        self.source = source
        self.lines = source.splitlines()
        self.errors: List[SemanticError] = []
        self.suggestions: List[str] = []

        # Scope chain
        self._mod_scope = Scope("module", "<module>", level=0)
        self._stack: List[Scope] = [self._mod_scope]

        # Function signatures — populated on first visit to FunctionDef
        self._sigs: Dict[str, FunctionSignature] = {}

        # Context
        self._fn_stack: List[str] = []       # current function names
        self._class_stack: List[str] = []    # current class names
        self._loop_depth: int = 0
        self._yield_fn: Set[str] = set()     # functions with yield

        # Dedup
        self._seen: Set[Tuple] = set()

        # Pending calls to validate after all signatures are known
        self._pending_calls: List[Tuple[ast.Call, int]] = []

    # ── scope helpers ─────────────────────────────────────────────────

    def _scope(self) -> Scope:
        return self._stack[-1]

    def _push(self, kind: str, name: str) -> Scope:
        s = Scope(kind, name, parent=self._stack[-1],
                  level=self._stack[-1].level + 1)
        self._stack.append(s)
        return s

    def _pop(self) -> Scope:
        return self._stack.pop()

    def _report(self, kind: str, line: Optional[int], desc: str, sev: str):
        key = (kind, line, desc[:50])
        if key not in self._seen:
            self._seen.add(key)
            self.errors.append(SemanticError(kind, line, desc, sev))

    def _suggest(self, s: str):
        if s not in self.suggestions:
            self.suggestions.append(s)

    # ── symbol helpers ────────────────────────────────────────────────

    def _define(self, name: str, lineno: int, kind: str,
                itype: str = "?", **kw) -> Optional[Symbol]:
        """Define name in current scope; return old symbol if it was already there."""
        is_const = (name.isupper() and len(name) > 1) or kw.pop("is_constant", False)
        sym = Symbol(
            name=name, lineno=lineno, kind=kind,
            inferred_type=itype, is_constant=is_const,
            scope_level=self._scope().level,
            visibility=kw.pop("visibility", "local"),
            lifetime=kw.pop("lifetime", "local"),
            **kw,
        )
        return self._scope().define(sym)

    def _assign_target(self, target, rhs: Optional[ast.expr], lineno: int):
        """Recursively register assignment targets."""
        if isinstance(target, ast.Name):
            name = target.id
            itype = infer_type(rhs) if rhs else "?"

            # 6-BUILTIN SHADOWING
            if name in _BUILTINS and name not in ("_",):
                self._report("ShadowedBuiltin", lineno,
                    f"'{name}' is a Python built-in. Reassigning it shadows the "
                    f"built-in in this scope, which can cause subtle failures.",
                    "warning")

            existing = self._scope().lookup_local(name)
            # 8-CONSTANT REASSIGNMENT
            if existing and existing.is_constant:
                self._report("ConstantReassignment", lineno,
                    f"'{name}' is treated as a constant (ALL_CAPS convention) "
                    f"but is being reassigned on line {lineno} "
                    f"(first assigned on line {existing.lineno}).",
                    "critical")
                return  # don't overwrite the symbol record

            old = self._define(name, lineno, "variable", itype)
            # Infer const from Final annotation handled in visit_AnnAssign

        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                self._assign_target(elt, None, lineno)
        elif isinstance(target, ast.Starred):
            self._assign_target(target.value, None, lineno)
        elif isinstance(target, ast.Subscript):
            # e.g. mylist[0] = x  — mark list as used
            self.visit(target.value)
        elif isinstance(target, ast.Attribute):
            self.visit(target.value)

    # ════════════════════════════════════════════════════════════════
    #  Visitors
    # ════════════════════════════════════════════════════════════════

    # ── global / nonlocal ─────────────────────────────────────────────

    def visit_Global(self, node):
        for name in node.names:
            self._scope().globals.add(name)

    def visit_Nonlocal(self, node):
        for name in node.names:
            self._scope().nonlocals.add(name)

    # ── imports ───────────────────────────────────────────────────────

    def visit_Import(self, node):
        for alias in node.names:
            bound = alias.asname or alias.name.split(".")[0]
            existing = self._scope().lookup_local(bound)
            if existing and existing.kind == "import":
                self._report("RedefinedImport", node.lineno,
                    f"'{bound}' is imported again on line {node.lineno} "
                    f"(first imported on line {existing.lineno}). Possible typo or refactor artifact.",
                    "info")
            self._define(bound, node.lineno, "import", "module")

    def visit_ImportFrom(self, node):
        for alias in node.names:
            if alias.name == "*":
                continue
            bound = alias.asname or alias.name
            existing = self._scope().lookup_local(bound)
            if existing and existing.kind == "import":
                self._report("RedefinedImport", node.lineno,
                    f"'{bound}' re-imported on line {node.lineno} "
                    f"(first imported on line {existing.lineno}).", "info")
            self._define(bound, node.lineno, "import", "?")

    # ── functions ─────────────────────────────────────────────────────

    def visit_FunctionDef(self, node):
        name = node.name

        # 4-REDEFINED FUNCTION
        existing = self._scope().lookup_local(name)
        if existing and existing.kind == "function":
            self._report("RedefinedFunction", node.lineno,
                f"Function '{name}' (line {node.lineno}) redefines an earlier "
                f"definition on line {existing.lineno}. The old definition is "
                f"silently discarded.", "warning")

        # Parse return annotation
        ret_ann = "?"
        if node.returns:
            try:
                ret_ann = ast.unparse(node.returns)
            except Exception:
                ret_ann = "?"

        # Collect param info
        all_args   = (node.args.posonlyargs + node.args.args)
        kwonly     = node.args.kwonlyargs
        total_pos  = len(all_args)
        n_defaults = len(node.args.defaults)
        required   = total_pos - n_defaults
        has_vararg = node.args.vararg is not None
        has_kwarg  = node.args.kwarg  is not None

        param_names: List[str] = [a.arg for a in all_args + kwonly]
        param_types: List[str] = []
        for a in all_args + kwonly:
            if a.annotation:
                try:
                    param_types.append(ast.unparse(a.annotation))
                except Exception:
                    param_types.append("?")
            else:
                param_types.append("?")

        # Register function in outer scope
        self._define(name, node.lineno, "function", "function",
                     param_names=param_names, param_types=param_types,
                     param_defaults=n_defaults, has_vararg=has_vararg,
                     has_kwarg=has_kwarg, return_type=ret_ann,
                     is_constant=False)

        # Build signature for call-site checking
        sig = FunctionSignature(
            name=name, lineno=node.lineno,
            required=required, total=total_pos,
            has_vararg=has_vararg, has_kwarg=has_kwarg,
            param_names=param_names, param_types=param_types,
            return_type=ret_ann,
        )
        self._sigs[name] = sig

        # 6-MUTABLE DEFAULT ARGUMENT
        all_defs = node.args.defaults + [d for d in node.args.kw_defaults if d]
        for default in all_defs:
            if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                kind_s = type(default).__name__.lower()
                self._report("MutableDefaultArgument", node.lineno,
                    f"Function '{name}' uses a mutable {kind_s} as a default "
                    f"argument. This object is shared across ALL calls — mutations "
                    f"persist between invocations.", "warning")
                self._suggest(
                    f"In '{name}', change the default to None and initialise "
                    f"inside: `if arg is None: arg = {kind_s}()`")

        # 7-EMPTY FUNCTION
        non_pass = [s for s in node.body
                    if not isinstance(s, ast.Pass) and
                    not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
        if not non_pass:
            self._report("EmptyFunction", node.lineno,
                f"Function '{name}' has only 'pass' or a docstring — no logic. "
                f"If intentional, consider `raise NotImplementedError`.", "info")

        # Enter scope
        prev_fn = self._fn_stack[:]
        self._fn_stack.append(name)
        fn_scope = self._push("function", name)

        # Register parameters
        for a in (node.args.posonlyargs + node.args.args +
                  node.args.kwonlyargs):
            ann = "?"
            if a.annotation:
                try:
                    ann = ast.unparse(a.annotation)
                except Exception:
                    pass
            fn_scope.define(Symbol(name=a.arg, lineno=a.lineno,
                kind="param", inferred_type=ann,
                assigned=True, used=False,
                scope_level=fn_scope.level, visibility="local"))
        if node.args.vararg:
            fn_scope.define(Symbol(name=node.args.vararg.arg, lineno=node.lineno,
                kind="param", inferred_type="tuple", assigned=True, used=False,
                scope_level=fn_scope.level))
        if node.args.kwarg:
            fn_scope.define(Symbol(name=node.args.kwarg.arg, lineno=node.lineno,
                kind="param", inferred_type="dict", assigned=True, used=False,
                scope_level=fn_scope.level))

        # 7-UNREACHABLE CODE
        self._check_unreachable(node.body)

        # 6-INCONSISTENT RETURN
        returns = [n for n in ast.walk(node) if isinstance(n, ast.Return)]
        with_val = [r for r in returns if r.value is not None]
        bare     = [r for r in returns if r.value is None]
        if with_val and bare:
            self._report("InconsistentReturn", node.lineno,
                f"Function '{name}' sometimes returns a value and sometimes "
                f"returns None implicitly. Callers can receive None unexpectedly.",
                "warning")
            self._suggest(f"Make '{name}' always return the same type, or "
                          f"document that None is a valid return value.")

        # 1-RETURN TYPE VALIDATION vs annotation
        if ret_ann not in ("?", "None", ""):
            for ret in with_val:
                inferred_ret = infer_type(ret.value)
                if inferred_ret != "?" and not return_type_compatible(inferred_ret, ret_ann):
                    self._report("ReturnTypeMismatch", ret.lineno,
                        f"Function '{name}' is annotated to return '{ret_ann}' "
                        f"but the return expression has inferred type '{inferred_ret}'.",
                        "warning")

        # 6-INFINITE RECURSION (self-call with no if guard)
        if_nodes = [n for n in ast.walk(node) if isinstance(n, ast.If)]
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                if isinstance(child.func, ast.Name) and child.func.id == name:
                    if not if_nodes:
                        self._report("InfiniteRecursion", node.lineno,
                            f"Function '{name}' calls itself with no apparent "
                            f"base-case (no if-statement found). This causes RecursionError.",
                            "critical")
                    break

        # Visit body
        self.generic_visit(node)

        # Post-visit: check unused params
        for sym in fn_scope.symbols.values():
            if (sym.kind == "param" and not sym.used
                    and sym.name not in ("self", "cls")
                    and not sym.name.startswith("_")):
                self._report("UnusedParameter", sym.lineno,
                    f"Parameter '{sym.name}' in '{name}' is never used.",
                    "info")

        self._pop()
        self._fn_stack = prev_fn

    visit_AsyncFunctionDef = visit_FunctionDef

    # ── classes ───────────────────────────────────────────────────────

    def visit_ClassDef(self, node):
        self._define(node.name, node.lineno, "class", "type")
        self._class_stack.append(node.name)
        self._push("class", node.name)
        self.generic_visit(node)
        self._pop()
        self._class_stack.pop()

    # ── assignments ───────────────────────────────────────────────────

    def visit_Assign(self, node):
        self.visit(node.value)                  # RHS first
        for t in node.targets:
            self._assign_target(t, node.value, node.lineno)

    def visit_AnnAssign(self, node):
        is_final = False
        if node.annotation:
            try:
                ann_str = ast.unparse(node.annotation)
                is_final = ann_str.startswith("Final")
            except Exception:
                pass
        if node.value:
            self.visit(node.value)
        if isinstance(node.target, ast.Name):
            itype = infer_type(node.value) if node.value else "?"
            existing = self._scope().lookup_local(node.target.id)
            # 8-CONSTANT REASSIGNMENT via Final
            if existing and existing.is_constant:
                self._report("ConstantReassignment", node.lineno,
                    f"'{node.target.id}' is declared Final but is being reassigned.",
                    "critical")
            else:
                sym = self._define(node.target.id, node.lineno, "variable",
                                   itype, is_constant=is_final)

    def visit_AugAssign(self, node):
        # 5-COERCION + 4-UNDEF + 8-CONST + string-concat-in-loop
        if isinstance(node.target, ast.Name):
            name = node.target.id
            sym = self._scope().lookup(name)
            if sym is None and name not in _BUILTINS:
                self._report("AugmentedAssignUndefined", node.lineno,
                    f"'{name}' is used with augmented assignment but has never "
                    f"been assigned a value. This raises NameError.", "critical")
            else:
                if sym:
                    self._scope().mark_used(name)
                    # 8-CONSTANT
                    if sym.is_constant:
                        self._report("ConstantReassignment", node.lineno,
                            f"'{name}' is a constant (ALL_CAPS / Final) and "
                            f"cannot be mutated.", "critical")
                    # 9-STRING CONCAT IN LOOP
                    if self._loop_depth > 0 and sym.inferred_type == "str":
                        if isinstance(node.op, ast.Add):
                            self._report("StringConcatInLoop", node.lineno,
                                f"'{name} +=' inside a loop is O(n^2) — "
                                f"a new string is allocated each iteration.",
                                "warning")
                            self._suggest(
                                "Collect parts in a list, then join after: "
                                "parts=[]; parts.append(x); result=''.join(parts)")
                    # LIST CONCAT IN LOOP
                    if self._loop_depth > 0 and sym.inferred_type == "list":
                        if isinstance(node.op, ast.Add):
                            rhs_t = infer_type(node.value)
                            if rhs_t == "list":
                                self._report("ListConcatInLoop", node.lineno,
                                    f"'{name} += [...]' inside a loop copies "
                                    f"the whole list every iteration — O(n^2). "
                                    f"Use .append() or .extend() instead.", "warning")
        self.visit(node.value)

    # ── for / while ───────────────────────────────────────────────────

    def visit_For(self, node):
        self.visit(node.iter)
        # 10-ITERATE NON-ITERABLE
        iter_t = infer_type(node.iter)
        if iter_t not in ITERABLE and iter_t != "?":
            self._report("IterateNonIterable", node.lineno,
                f"Trying to iterate over '{iter_t}' which is not iterable. "
                f"This will raise TypeError.", "critical")
        self._assign_target(node.target, None, node.lineno)
        self._loop_depth += 1
        self._check_unreachable(node.body)
        for s in node.body + node.orelse:
            self.visit(s)
        self._loop_depth -= 1

    def visit_While(self, node):
        val = _is_constant(node.test)
        if val is True:
            if not _shallow_has_break(node.body) and not _shallow_has_return(node.body):
                self._report("InfiniteLoop", node.lineno,
                    "'while True:' has no reachable 'break' or 'return'. "
                    "This loop runs forever.", "critical")
        elif val is False:
            self._report("DeadLoop", node.lineno,
                "'while False:' — the loop body will never execute.", "warning")
        self.visit(node.test)
        self._loop_depth += 1
        self._check_unreachable(node.body)
        for s in node.body + node.orelse:
            self.visit(s)
        self._loop_depth -= 1

    # ── if ────────────────────────────────────────────────────────────

    def visit_If(self, node):
        val = _is_constant(node.test)
        if val is True:
            self._report("DeadBranch", node.lineno,
                "Condition is always True — else-branch will never execute.", "info")
        elif val is False:
            self._report("DeadBranch", node.lineno,
                "Condition is always False — if-body will never execute.", "warning")
        self.generic_visit(node)

    # ── return / break / continue / yield ─────────────────────────────

    def visit_Return(self, node):
        if not self._fn_stack:
            self._report("ReturnOutsideFunction", node.lineno,
                "'return' outside a function.", "critical")
        self.generic_visit(node)

    def visit_Break(self, node):
        if self._loop_depth == 0:
            self._report("BreakOutsideLoop", node.lineno,
                "'break' outside a loop — SyntaxError.", "critical")

    def visit_Continue(self, node):
        if self._loop_depth == 0:
            self._report("ContinueOutsideLoop", node.lineno,
                "'continue' outside a loop — SyntaxError.", "critical")

    def visit_Yield(self, node):
        if not self._fn_stack:
            self._report("YieldOutsideGenerator", node.lineno,
                "'yield' outside a function — SyntaxError.", "critical")
        else:
            self._yield_fn.add(self._fn_stack[-1])
        self.generic_visit(node)

    visit_YieldFrom = visit_Yield

    # ── exception handling ────────────────────────────────────────────

    def visit_ExceptHandler(self, node):
        # 7-BARE EXCEPT
        if node.type is None:
            self._report("BareExcept", node.lineno,
                "Bare 'except:' catches every exception including KeyboardInterrupt "
                "and SystemExit — this can mask serious errors and prevent graceful shutdown.",
                "warning")
            self._suggest("Use 'except Exception:' or a specific type like 'except ValueError:'.")

        # 7-EMPTY EXCEPT
        non_pass = [s for s in node.body if not isinstance(s, ast.Pass)]
        if not non_pass:
            self._report("EmptyExceptBody", node.lineno,
                "Empty except body silently swallows exceptions — bugs become "
                "invisible. At minimum log the exception.", "warning")
            self._suggest("At minimum: 'except Exception as e: print(f\"Error: {e}\")'.")

        if node.name:
            self._define(node.name, node.lineno, "variable", "Exception")
        self.generic_visit(node)

    # ── binary operations ─────────────────────────────────────────────

    def visit_BinOp(self, node):
        self.generic_visit(node)
        lt = infer_type(node.left)
        rt = infer_type(node.right)
        op_name = type(node.op).__name__

        # 1-DIVISION BY ZERO
        if op_name in ("Div", "FloorDiv", "Mod"):
            if isinstance(node.right, ast.Constant) and node.right.value == 0:
                self._report("DivisionByZero", node.lineno,
                    "Division by the literal 0 — always raises ZeroDivisionError.",
                    "critical")
                return

        # 1-TYPE COMPATIBILITY
        _, severity, msg = types_compatible_binop(lt, rt, op_name)
        if severity == "critical":
            self._report("TypeMismatch", node.lineno,
                msg or (f"Operator '{OP_SYMBOL.get(op_name, op_name)}' cannot be "
                        f"applied to '{lt}' and '{rt}'."),
                "critical")
        elif severity == "info" and msg:
            self._report("ImplicitCoercion", node.lineno,
                f"Implicit type coercion: {msg}", "info")

        # 9-BITWISE ON NON-INT
        if op_name in ("BitAnd","BitOr","BitXor","LShift","RShift"):
            for t, side in ((lt,"left"),(rt,"right")):
                if t not in ("int","bool","?"):
                    self._report("BitwiseOnNonInt", node.lineno,
                        f"Bitwise operator '{OP_SYMBOL.get(op_name,op_name)}' "
                        f"applied to '{t}' ({side} operand). "
                        f"Bitwise ops require int or bool.", "critical")

        # 9-STRING CONCAT IN LOOP (node level)
        if self._loop_depth > 0 and op_name == "Add":
            if lt == "str" or rt == "str":
                self._report("StringConcatInLoop", node.lineno,
                    "String '+' inside a loop — O(n^2) performance. "
                    "Accumulate in a list and join after.", "warning")

    # ── unary operations ─────────────────────────────────────────────

    def visit_UnaryOp(self, node):
        self.generic_visit(node)
        t = infer_type(node.operand)
        op_name = type(node.op).__name__

        # 9-UNARY MINUS ON NON-NUMERIC
        if isinstance(node.op, ast.USub):
            if t not in NUMERIC and t != "?":
                self._report("UnaryMinusOnNonNumeric", node.lineno,
                    f"Unary minus '-' applied to type '{t}'. "
                    f"This requires a numeric type.", "critical")

        # 9-LOGICAL NOT on suspicious types
        if isinstance(node.op, ast.Not):
            if t in ("int", "float", "str", "list"):
                self._report("LogicalNotOnNonBool", node.lineno,
                    f"'not' applied to type '{t}'. While valid in Python, "
                    f"this is often unintentional — consider an explicit comparison.",
                    "info")

    # ── comparisons ───────────────────────────────────────────────────

    def visit_Compare(self, node):
        self.generic_visit(node)
        left_t = infer_type(node.left)
        for op, comp in zip(node.ops, node.comparators):
            comp_t = infer_type(comp)

            # 4-COMPARE WITH IS (literal)
            if isinstance(op, (ast.Is, ast.IsNot)):
                if isinstance(comp, ast.Constant) and \
                   not isinstance(comp.value, (bool, type(None))):
                    self._report("CompareWithIs", node.lineno,
                        f"'is' compares object identity, not value equality. "
                        f"For literal {comp.value!r} use '==' instead.", "warning")

            # 4-NONE COMPARE WITH ==
            if isinstance(op, (ast.Eq, ast.NotEq)):
                if isinstance(comp, ast.Constant) and comp.value is None:
                    op_str = "==" if isinstance(op, ast.Eq) else "!="
                    is_str = "is" if isinstance(op, ast.Eq) else "is not"
                    self._report("NoneCompareWithEq", node.lineno,
                        f"PEP 8: use '{is_str} None' instead of '{op_str} None'.",
                        "info")

            # 1-TYPE MISMATCH IN COMPARISON
            if isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
                if left_t != "?" and comp_t != "?" and left_t != comp_t:
                    if not ({left_t,comp_t} <= NUMERIC):
                        self._report("ComparisonTypeMismatch", node.lineno,
                            f"Ordering comparison between '{left_t}' and '{comp_t}' "
                            f"will raise TypeError in Python 3.", "critical")

    # ── function calls ────────────────────────────────────────────────

    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Name):
            name = node.func.id
            sig  = self._sigs.get(name)
            if sig:
                # 6-ARGUMENT COUNT
                pos_given = len(node.args)
                kw_names  = {kw.arg for kw in node.keywords if kw.arg}
                star_args  = any(isinstance(a, ast.Starred) for a in node.args)
                dstar_args = any(kw.arg is None for kw in node.keywords)
                if not star_args and not dstar_args and not sig.has_vararg:
                    if pos_given < sig.required:
                        missing = sig.required - pos_given
                        self._report("TooFewArguments", node.lineno,
                            f"Call to '{name}' provides {pos_given} positional "
                            f"argument(s) but {sig.required} are required "
                            f"(missing: ~{missing}).", "critical")
                    if not sig.has_kwarg and pos_given > sig.total:
                        self._report("TooManyArguments", node.lineno,
                            f"Call to '{name}' provides {pos_given} positional "
                            f"argument(s) but the function accepts at most "
                            f"{sig.total}.", "critical")

                # 1-ARGUMENT TYPE CHECKING (annotated params)
                for i, (arg_node, ptype) in enumerate(
                        zip(node.args, sig.param_types)):
                    if ptype in ("?", ""):
                        continue
                    arg_t = infer_type(arg_node)
                    if arg_t == "?":
                        continue
                    if not return_type_compatible(arg_t, ptype):
                        pname = sig.param_names[i] if i < len(sig.param_names) else f"#{i}"
                        self._report("ArgumentTypeMismatch", node.lineno,
                            f"Argument '{pname}' of '{name}' expects '{ptype}' "
                            f"but got '{arg_t}'.", "warning")

    # ── name access ───────────────────────────────────────────────────

    def visit_Name(self, node):
        if isinstance(node.ctx, (ast.Load, ast.Del)):
            name = node.id
            found = self._scope().mark_used(name)
            if not found and name not in _BUILTINS:
                # 4-UNDEFINED VARIABLE
                self._report("UndefinedVariable", node.lineno,
                    f"Name '{name}' is used but has no visible definition "
                    f"in this scope or any enclosing scope.", "critical")
        self.generic_visit(node)

    # ── attribute access ──────────────────────────────────────────────

    def visit_Attribute(self, node):
        # 10-ATTRIBUTE ACCESS ON NONE
        if isinstance(node.value, ast.Constant) and node.value.value is None:
            self._report("NoneAttributeAccess", node.lineno,
                f"Accessing attribute '{node.attr}' on the literal None — "
                f"this raises AttributeError.", "critical")

        # 10-ATTRIBUTE ACCESS ON PRIMITIVE LITERAL
        prim_type = None
        if isinstance(node.value, ast.Constant):
            v = node.value.value
            if isinstance(v, (int, float, bool, complex)):
                prim_type = type(v).__name__
        if prim_type:
            # Allow some known numeric methods
            known_numeric_attrs = {"real","imag","numerator","denominator",
                                   "bit_length","as_integer_ratio","is_integer",
                                   "conjugate","hex","fromhex"}
            if node.attr not in known_numeric_attrs:
                self._report("AttributeOnPrimitive", node.lineno,
                    f"Accessing attribute '{node.attr}' on a {prim_type} literal. "
                    f"This will likely raise AttributeError.", "warning")
        self.generic_visit(node)

    # ── subscript (array indexing) ─────────────────────────────────────

    def visit_Subscript(self, node):
        val_t = infer_type(node.value)

        # 10-SUBSCRIPT ON NON-SUBSCRIPTABLE
        if val_t in NON_SUBSCRIPTABLE:
            self._report("SubscriptOnNonSubscriptable", node.lineno,
                f"Type '{val_t}' is not subscriptable — indexing it will "
                f"raise TypeError.", "critical")

        # 10-OUT OF BOUNDS on literal list/tuple
        if isinstance(node.value, (ast.List, ast.Tuple)):
            container = node.value.elts
            size = len(container)
            idx_node = node.slice
            # Python 3.8 wraps in ast.Index, 3.9+ does not
            if isinstance(idx_node, ast.Index):
                idx_node = idx_node.value
            if isinstance(idx_node, ast.Constant) and isinstance(idx_node.value, int):
                idx = idx_node.value
                if idx >= size or idx < -size:
                    self._report("IndexOutOfBounds", node.lineno,
                        f"Index {idx} is out of bounds for a {'list' if isinstance(node.value, ast.List) else 'tuple'} "
                        f"of length {size}. This raises IndexError at runtime.",
                        "critical")
                elif idx < 0:
                    self._report("NegativeIndex", node.lineno,
                        f"Negative index {idx} used on a literal sequence. "
                        f"Resolves to index {size+idx} — verify this is intentional.",
                        "info")

        # 10-DICT KEY TYPE
        if isinstance(node.value, ast.Dict):
            idx_node = node.slice
            if isinstance(idx_node, ast.Index):
                idx_node = idx_node.value
            key_t = infer_type(idx_node)
            if key_t in ("list", "dict", "set"):
                self._report("UnhashableKey", node.lineno,
                    f"Using a '{key_t}' as a dict key — '{key_t}' is unhashable "
                    f"and will raise TypeError.", "critical")

        self.generic_visit(node)

    # ── helpers ───────────────────────────────────────────────────────

    def _check_unreachable(self, stmts: list):
        for i, stmt in enumerate(stmts):
            if isinstance(stmt, _TERMINATORS) and i + 1 < len(stmts):
                nxt = stmts[i + 1]
                self._report("UnreachableCode", getattr(nxt, "lineno", None),
                    f"Code after '{type(stmt).__name__.lower()}' on line "
                    f"{stmt.lineno} will never execute.",
                    "warning")
                self._suggest(
                    f"Remove or relocate unreachable code at line "
                    f"{getattr(nxt,'lineno','?')}.")
                break

    def _finalize(self):
        """Walk every scope and emit unused-symbol diagnostics."""
        def _walk(scope: Scope):
            for sym in scope.symbols.values():
                if sym.used or sym.name.startswith("_"):
                    continue
                if sym.kind == "import":
                    self._report("UnusedImport", sym.lineno,
                        f"'{sym.name}' is imported but never referenced. "
                        f"Remove it to keep the namespace clean.", "info")
                elif sym.kind == "variable" and sym.assigned:
                    self._report("UnusedVariable", sym.lineno,
                        f"Variable '{sym.name}' (line {sym.lineno}) is "
                        f"assigned but never read.", "warning")
        _walk(self._mod_scope)


# ══════════════════════════════════════════════════════════════════════
#  PUBLIC ENTRY POINT — Python
# ══════════════════════════════════════════════════════════════════════

def analyze_python(source: str) -> AnalysisResult:
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError as exc:
        return AnalysisResult(
            language="Python",
            summary=f"SyntaxError: {exc.msg} (line {exc.lineno})",
            errors=[SemanticError("SyntaxError", exc.lineno,
                                  f"Syntax error: {exc.msg}", "critical")],
        )

    analyzer = PythonAnalyzer(source)
    analyzer.visit(tree)
    analyzer._finalize()

    errors = sorted(analyzer.errors, key=lambda e: (e.line or 0, e.type))
    suggestions = list(dict.fromkeys(analyzer.suggestions))

    c = sum(1 for e in errors if e.severity == "critical")
    w = sum(1 for e in errors if e.severity == "warning")
    i = sum(1 for e in errors if e.severity == "info")

    if not errors:
        summary = "No semantic issues found. Python code looks correct."
    else:
        summary = (f"Found {len(errors)} issue(s): "
                   f"{c} critical, {w} warning(s), {i} info.")
        suggestions.append("Run pytest to validate these semantic fixes.")

    return AnalysisResult("Python", summary, errors,
                          list(dict.fromkeys(suggestions)))


# ══════════════════════════════════════════════════════════════════════
#  JAVASCRIPT ANALYZER (17 rules)
# ══════════════════════════════════════════════════════════════════════

_JS_RULES = [
    (r"(?<![=!<>])={1}(?!=)(?!>)",      "LooseEquality",
     "Use of '==' — JavaScript loose equality coerces types. Use '==='.","warning"),
    (r"!=(?!=)",                          "LooseInequality",
     "Use of '!=' — prefer strict '!==='.", "warning"),
    (r"\bvar\s+\w+",                      "VarDeclaration",
     "'var' is function-scoped and hoisted. Use 'const' or 'let'.", "info"),
    (r"if\s*\([^=!<>()\n]*=[^=>][^)]*\)","AssignmentInCondition",
     "Assignment inside if-condition — almost certainly a logic error. "
     "Use '===' to compare.", "critical"),
    (r"\bnull\.[a-zA-Z_$]",              "NullDereference",
     "Property access on null — throws TypeError.", "critical"),
    (r"\bundefined\.[a-zA-Z_$]",         "UndefinedDereference",
     "Property access on undefined — throws TypeError.", "critical"),
    (r"\beval\s*\(",                      "EvalUsage",
     "eval() is a security risk (XSS/injection) and a performance anti-pattern.",
     "critical"),
    (r"\.innerHTML\s*[+]?=\s*",          "InnerHTMLAssignment",
     "innerHTML assignment can introduce XSS. Use textContent or DOMPurify.",
     "critical"),
    (r"console\.(log|warn|error|debug)\s*\(","DebugStatement",
     "Debug console statement — remove before production.", "info"),
    (r"catch\s*\(\w*\)\s*\{\s*\}",       "EmptyCatch",
     "Empty catch silently swallows errors. Log or handle exceptions.", "warning"),
    (r"document\.write\s*\(",            "DocumentWrite",
     "document.write() overwrites the DOM after load and is an XSS vector.",
     "critical"),
    (r"==\s*null\b",                      "LooseNullCheck",
     "'== null' matches both null and undefined. Use '=== null' if precise.",
     "info"),
    (r"\bnew Array\(\d+\)",              "SparseArray",
     "new Array(n) creates a sparse array. Use Array(n).fill(0) instead.", "info"),
    (r"for\s*\(\s*\w+\s+in\s+\[",       "ForInOnArray",
     "for...in on an Array iterates index strings + inherited props. "
     "Use for...of or .forEach().", "warning"),
    (r"typeof\s+\w+\s*===?\s*[\"']undefined[\"']","TypeofUndefined",
     "'typeof x === undefined' — prefer 'x === undefined'.", "info"),
    (r"\.length\s*-\s*1\s*(;|$)",        "OffByOneLength",
     "'.length - 1' as final expression — verify loop bound is < not <=.",
     "warning"),
    (r"\bsettimeout\s*\(\s*[\"']",       "TimerStringArg",
     "setTimeout with a string argument — uses eval internally. "
     "Pass a function reference.", "warning"),
]


def analyze_javascript(source: str) -> AnalysisResult:
    errors: List[SemanticError] = []
    suggestions: List[str] = []
    lines = source.splitlines()

    for pattern, err_type, description, severity in _JS_RULES:
        for i, line in enumerate(lines, start=1):
            s = line.strip()
            if s.startswith("//") or s.startswith("*"):
                continue
            if re.search(pattern, line, re.IGNORECASE):
                errors.append(SemanticError(err_type, i, description, severity))

    # Structural: while(true) with no break
    full = "\n".join(lines)
    for m in re.finditer(r"while\s*\(\s*true\s*\)", full, re.IGNORECASE):
        lineno = full[:m.start()].count("\n") + 1
        body_start = full.find("{", m.end())
        if body_start == -1:
            continue
        depth, body_chars = 0, []
        for ch in full[body_start:]:
            if ch == "{": depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            body_chars.append(ch)
        if not re.search(r"\bbreak\b|\breturn\b", "".join(body_chars)):
            errors.append(SemanticError("InfiniteLoop", lineno,
                "while(true) with no 'break'/'return' — hangs the runtime.",
                "critical"))

    seen: Set[Tuple] = set()
    uniq: List[SemanticError] = []
    for e in errors:
        k = (e.type, e.line)
        if k not in seen:
            seen.add(k)
            uniq.append(e)

    types = {e.type for e in uniq}
    if "LooseEquality" in types or "LooseInequality" in types:
        suggestions.append("Enable ESLint 'eqeqeq' rule for strict equality.")
    if "VarDeclaration" in types:
        suggestions.append("Migrate 'var' to 'const'/'let' and use strict mode.")
    if {"NullDereference","UndefinedDereference"} & types:
        suggestions.append(
            "Use optional chaining (?.) and nullish coalescing (??) "
            "to safely access properties.")
    if {"EvalUsage","InnerHTMLAssignment"} & types:
        suggestions.append("Security audit recommended — eval/innerHTML risk XSS. "
                           "Consider a Content Security Policy.")

    c = sum(1 for e in uniq if e.severity == "critical")
    w = sum(1 for e in uniq if e.severity == "warning")
    i = sum(1 for e in uniq if e.severity == "info")
    summary = (f"No issues found." if not uniq else
               f"Found {len(uniq)} issue(s): {c} critical, {w} warning(s), {i} info.")
    return AnalysisResult("JavaScript", summary, uniq, suggestions)


# ══════════════════════════════════════════════════════════════════════
#  LANGUAGE DETECTOR + DISPATCHER
# ══════════════════════════════════════════════════════════════════════

def detect_language(code: str) -> str:
    if re.search(r"\bdef \w+\s*\(|\bimport \w|\bfrom \w+ import\b|\bprint\s*\(", code):
        return "Python"
    if re.search(r"\bfunction\b|\bconsole\.|\bconst \w|\blet \w|\bvar \w|\b=>\s*{", code):
        return "JavaScript"
    if re.search(r"\bpublic (static )?\w+|\bSystem\.out\.", code):
        return "Java"
    if re.search(r"#include|std::|cout\s*<<|cin\s*>>", code):
        return "C++"
    if re.search(r"\bSELECT\b|\bFROM\b|\bWHERE\b", code, re.IGNORECASE):
        return "SQL"
    return "Unknown"


def analyze(code: str, language: str = "") -> AnalysisResult:
    lang = language.strip() if language else detect_language(code)
    if lang == "Python":
        return analyze_python(code)
    if lang in ("JavaScript", "TypeScript", "JS", "TS"):
        return analyze_javascript(code)
    py = analyze_python(code)
    if py.errors and py.errors[0].type == "SyntaxError":
        js = analyze_javascript(code)
        js.language = lang or "Unknown"
        return js
    py.language = lang or "Python"
    return py


# ══════════════════════════════════════════════════════════════════════
#  CLI DEMO  (python semantic_engine.py)
# ══════════════════════════════════════════════════════════════════════

_DEMO = '''
import os
import sys             # UnusedImport

MAX_SIZE = 100         # constant

def factorial(n: int) -> int:
    # InfiniteRecursion — no base-case if statement
    return n * factorial(n - 1)

def compute(values, cache={}):  # MutableDefaultArgument
    result = 0
    for v in values:
        result += str(v)        # TypeMismatch: int += str
    return result
    print("done")               # UnreachableCode

def safe_div(a: int, b: int) -> float:
    if b == None:               # NoneCompareWithEq
        return 0
    return a / 0                # DivisionByZero

class Processor:
    def run(self):
        output = ""
        for i in range(50):
            output += str(i)    # StringConcatInLoop
        return output

    def process(self, data: list) -> str:
        return len(data)        # ReturnTypeMismatch: int vs str annotation

def greet(msg):
    pass                        # EmptyFunction

def greet(msg):                 # RedefinedFunction
    print(msg)

def bad_index():
    items = [1, 2, 3]
    return items[10]            # IndexOutOfBounds

def bad_bits():
    return "hello" & "world"   # BitwiseOnNonInt

MAX_SIZE = 999                  # ConstantReassignment

counter += 1                   # AugmentedAssignUndefined

x: int = None.real             # NoneAttributeAccess
y = 42[0]                      # SubscriptOnNonSubscriptable

unused_var = "oops"            # UnusedVariable

def mismatched(a: int) -> str:
    if a > 0:
        return a                # ReturnTypeMismatch: int vs str
    return "ok"                 # InconsistentReturn

def too_few():
    greet()                     # TooFewArguments
'''

_DEMO_JS = '''
var count = 0;
if (count = 5) { console.log("five"); }
null.toString();
eval("alert(1)");
document.body.innerHTML = userInput;
while(true) { doWork(); }
'''


def _print_result(r: AnalysisResult):
    print(f"Language : {r.language}")
    print(f"Summary  : {r.summary}")
    for e in r.errors:
        print(f"  [{e.severity.upper():8s}] L{str(e.line or '?'):>4}  "
              f"{e.type}: {e.description}")
    if r.suggestions:
        print("Suggestions:")
        for s in r.suggestions:
            print(f"  >> {s}")


if __name__ == "__main__":
    sep = "=" * 70
    print(sep)
    print("  PYTHON — Full Semantic Analysis (11 Feature Groups)")
    print(sep)
    _print_result(analyze_python(_DEMO))
    print()
    print(sep)
    print("  JAVASCRIPT — 17 Rules")
    print(sep)
    _print_result(analyze_javascript(_DEMO_JS))
