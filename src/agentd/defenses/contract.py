"""AST static whitelist, Policy class contract, and telemetry firewall for AgentD."""
from __future__ import annotations

import ast
import math
from typing import Any

MAX_SOURCE_BYTES = 24_576
MAX_PARAMS = 16
MAX_TELEMETRY_KEYS = 24
MAX_TELEMETRY_LIST_LEN = 16

REQUIRED_METHODS = ("init", "respond", "update", "telemetry")
ALLOWED_IMPORTS = frozenset({"math", "numpy"})

BANNED_NAMES = frozenset({
    "open", "eval", "exec", "compile", "__import__", "globals", "locals", "vars",
    "dir", "getattr", "setattr", "delattr", "hasattr", "input", "breakpoint",
    "memoryview", "super", "help", "exit", "quit", "print",
    "os", "sys", "subprocess", "socket", "pathlib", "pickle", "ctypes",
    "shutil", "tempfile", "urllib", "requests", "http", "importlib", "builtins",
})

BANNED_ATTRIBUTES = frozenset({
    "load", "loads", "fromfile", "loadtxt", "genfromtxt", "fromregex", "memmap",
    "save", "savez", "savez_compressed", "savetxt", "tofile", "DataSource",
    "ctypeslib", "f2py", "distutils", "testing", "system", "popen",
})

ALLOWED_NP_RANDOM_CONSTRUCTORS = frozenset({"default_rng", "RandomState", "SeedSequence"})


class PolicyContractError(ValueError):
    """Structured rejection with a machine-readable error code."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        self.detail = detail
        msg = f"{code}: {detail}" if detail else code
        super().__init__(msg)


def _is_np_random_attr(node: ast.AST, np_aliases: set[str]) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "random"
        and isinstance(node.value, ast.Name)
        and node.value.id in np_aliases
    )


def validate_policy_source(source: str) -> dict[str, Any]:
    """Statically validate candidate Policy Python source via AST hygiene rules.

    Raises PolicyContractError on violation; returns admission summary dict on pass.
    """
    if not isinstance(source, str) or not source.strip():
        raise PolicyContractError("EMPTY_SOURCE")
    raw_bytes = len(source.encode("utf-8"))
    if raw_bytes > MAX_SOURCE_BYTES:
        raise PolicyContractError("SOURCE_TOO_LARGE", f"{raw_bytes} > {MAX_SOURCE_BYTES}")

    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError as exc:
        raise PolicyContractError("SYNTAX_ERROR", f"line {exc.lineno}: {exc.msg}") from exc

    np_aliases = {"np", "numpy"}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if alias.name not in ALLOWED_IMPORTS or root_mod not in ALLOWED_IMPORTS:
                    raise PolicyContractError("BANNED_IMPORT", alias.name)
                if root_mod == "numpy" and alias.asname:
                    np_aliases.add(alias.asname)
        elif isinstance(node, ast.ImportFrom):
            raise PolicyContractError("BANNED_IMPORT_FROM", str(node.module))

    # Walk full AST for banned names, banned attributes, dunders, and global RNG calls
    valid_rng_attr_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if node not in tree.body:
                raise PolicyContractError("NESTED_IMPORT_FORBIDDEN")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and _is_np_random_attr(node.func.value, np_aliases):
                if node.func.attr not in ALLOWED_NP_RANDOM_CONSTRUCTORS:
                    raise PolicyContractError("UNSEEDED_GLOBAL_RNG", f"np.random.{node.func.attr}")
                if not node.args and not any(kw.arg == "seed" for kw in node.keywords):
                    raise PolicyContractError("RNG_MISSING_EXPLICIT_SEED", node.func.attr)
                valid_rng_attr_ids.add(id(node.func.value))

    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if node.id in BANNED_NAMES:
                raise PolicyContractError("BANNED_NAME", node.id)
            if node.id.startswith("__") and node.id.endswith("__"):
                raise PolicyContractError("BANNED_DUNDER_NAME", node.id)
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                raise PolicyContractError("BANNED_DUNDER_ATTR", node.attr)
            if node.attr in BANNED_ATTRIBUTES:
                raise PolicyContractError("BANNED_ATTRIBUTE", node.attr)
            if _is_np_random_attr(node, np_aliases) and id(node) not in valid_rng_attr_ids:
                raise PolicyContractError("BARE_NP_RANDOM_ALIAS")
        elif isinstance(node, (ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.Await, ast.Yield, ast.YieldFrom)):
            raise PolicyContractError("BANNED_SYNTAX_CONSTRUCT", type(node).__name__)

    # Locate top-level class Policy
    policy_classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Policy"]
    if len(policy_classes) != 1:
        raise PolicyContractError("MISSING_POLICY_CLASS", "Expected exactly one top-level `class Policy`")
    pcls = policy_classes[0]
    if pcls.bases or pcls.keywords or pcls.decorator_list:
        raise PolicyContractError("POLICY_INHERITANCE_FORBIDDEN")

    methods: dict[str, ast.FunctionDef] = {}
    has_params_assign = False
    for item in pcls.body:
        if isinstance(item, ast.FunctionDef):
            if item.name.startswith("__") and item.name != "__init__":
                raise PolicyContractError("BANNED_DUNDER_METHOD", item.name)
            if item.decorator_list:
                raise PolicyContractError("METHOD_DECORATOR_FORBIDDEN", item.name)
            methods[item.name] = item
        elif isinstance(item, ast.Assign):
            for tgt in item.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "PARAMS":
                    has_params_assign = True
        elif isinstance(item, ast.AnnAssign):
            if isinstance(item.target, ast.Name) and item.target.id == "PARAMS":
                has_params_assign = True

    if not has_params_assign:
        raise PolicyContractError("MISSING_PARAMS_DECLARATION", "Policy must declare class attribute PARAMS")

    for req in REQUIRED_METHODS:
        if req not in methods:
            raise PolicyContractError("MISSING_REQUIRED_METHOD", req)

    expected_arg_counts = {"init": 5, "respond": 3, "update": 4, "telemetry": 2}
    for m_name, count in expected_arg_counts.items():
        fn = methods[m_name]
        if len(fn.args.args) != count:
            raise PolicyContractError(
                "INVALID_METHOD_SIGNATURE",
                f"Policy.{m_name} must take {count} positional args (including self), got {len(fn.args.args)}",
            )

    return {
        "admitted_syntax": True,
        "bytes": raw_bytes,
        "has_catalog_responses": "catalog_responses" in methods,
    }


def validate_params_spec(params_spec: Any) -> dict[str, tuple[str, float | int, float | int, float | int]]:
    """Validate Policy.PARAMS schema: name -> ('float'|'int', low, high, default)."""
    if not isinstance(params_spec, dict):
        raise PolicyContractError("INVALID_PARAMS_SPEC", "PARAMS must be a dict")
    if len(params_spec) > MAX_PARAMS:
        raise PolicyContractError("TOO_MANY_PARAMS", f"{len(params_spec)} > {MAX_PARAMS}")

    cleaned: dict[str, tuple[str, float | int, float | int, float | int]] = {}
    for key, spec in params_spec.items():
        if not isinstance(key, str) or not key.isidentifier() or key.startswith("_"):
            raise PolicyContractError("INVALID_PARAM_NAME", repr(key))
        if not isinstance(spec, (tuple, list)) or len(spec) != 4:
            raise PolicyContractError("INVALID_PARAM_TUPLE", f"{key}: expected (type_str, low, high, default)")
        t_str, low, high, default = spec
        if t_str not in ("float", "int"):
            raise PolicyContractError("INVALID_PARAM_TYPE", f"{key}: type must be 'float' or 'int'")
        if isinstance(low, bool) or isinstance(high, bool) or isinstance(default, bool):
            raise PolicyContractError("INVALID_PARAM_BOOL", key)
        if not (isinstance(low, (int, float)) and isinstance(high, (int, float)) and isinstance(default, (int, float))):
            raise PolicyContractError("INVALID_PARAM_BOUNDS", key)
        if not (math.isfinite(low) and math.isfinite(high) and math.isfinite(default)):
            raise PolicyContractError("NONFINITE_PARAM_BOUNDS", key)
        if t_str == "int":
            low_v, high_v, def_v = int(low), int(high), int(default)
        else:
            low_v, high_v, def_v = float(low), float(high), float(default)
        if low_v > high_v or not (low_v <= def_v <= high_v):
            raise PolicyContractError("PARAM_OUT_OF_RANGE", f"{key}: ({low_v}, {high_v}, default={def_v})")
        cleaned[key] = (t_str, low_v, high_v, def_v)
    return cleaned


def coerce_and_validate_params(
    params_spec: dict[str, tuple[str, float | int, float | int, float | int]],
    override_params: dict[str, Any] | None = None,
) -> dict[str, float | int]:
    """Merge user/adjuster parameter overrides strictly within declared PARAMS bounds."""
    resolved = {k: spec[3] for k, spec in params_spec.items()}
    if not override_params:
        return resolved
    if not isinstance(override_params, dict):
        raise PolicyContractError("INVALID_OVERRIDE_PARAMS")
    for k, val in override_params.items():
        if k not in params_spec:
            raise PolicyContractError("UNKNOWN_PARAM_OVERRIDE", repr(k))
        t_str, low_v, high_v, _ = params_spec[k]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise PolicyContractError("INVALID_PARAM_VALUE", f"{k}={val!r}")
        v = int(round(val)) if t_str == "int" else float(val)
        if not (low_v <= v <= high_v):
            raise PolicyContractError("PARAM_OVERRIDE_OUT_OF_BOUNDS", f"{k}={v} not in [{low_v}, {high_v}]")
        resolved[k] = v
    return resolved


def validate_telemetry_payload(payload: Any) -> dict[str, Any]:
    """Information firewall: only finite scalar numbers/bools or <=16-element numeric quantile lists."""
    if not isinstance(payload, dict):
        raise PolicyContractError("TELEMETRY_NOT_DICT")
    if len(payload) > MAX_TELEMETRY_KEYS:
        raise PolicyContractError("TELEMETRY_TOO_MANY_KEYS", f"{len(payload)} > {MAX_TELEMETRY_KEYS}")

    clean: dict[str, Any] = {}
    for k, v in payload.items():
        if not isinstance(k, str) or len(k) > 64:
            raise PolicyContractError("TELEMETRY_INVALID_KEY", repr(k))
        if isinstance(v, bool):
            clean[k] = bool(v)
        elif isinstance(v, (int, float)):
            fv = float(v)
            if not math.isfinite(fv):
                raise PolicyContractError("TELEMETRY_NONFINITE_SCALAR", k)
            clean[k] = int(v) if isinstance(v, int) else round(fv, 6)
        elif isinstance(v, (list, tuple)):
            if len(v) > MAX_TELEMETRY_LIST_LEN:
                raise PolicyContractError("TELEMETRY_LIST_TOO_LONG", f"{k}: len={len(v)} > {MAX_TELEMETRY_LIST_LEN}")
            arr_out = []
            for item in v:
                if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(float(item)):
                    raise PolicyContractError("TELEMETRY_INVALID_LIST_ITEM", k)
                arr_out.append(round(float(item), 6))
            clean[k] = arr_out
        else:
            raise PolicyContractError("TELEMETRY_BANNED_VALUE_TYPE", f"{k}: {type(v).__name__}")
    return clean
