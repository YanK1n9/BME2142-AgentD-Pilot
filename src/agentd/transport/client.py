"""LLM Transport Layer with hard live-call gate, SHA-256 cache, append-only CallJournal, and offline Mock."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Protocol

import requests

MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "deepseek-flash": {
        "endpoint": "https://api.deepseek.com/chat/completions",
        "env_key": "DEEPSEEK_API_KEY",
        "credential_field": "DEEPSEEK_API_KEY",
        "default_max_completion_tokens": 32768,
        "default_reasoning_effort": "low",
    },
    "qwen-plus": {
        "endpoint": "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
        "env_key": "QWEN_API_KEY",
        "credential_field": "QWEN_API_KEY",
        "default_max_completion_tokens": 16384,
        "default_reasoning_effort": None,
    },
}


class ModelTransportError(RuntimeError):
    """Raised when live gate, token ceiling, credential format, or HTTP response fails."""


class ChatClient(Protocol):
    model_name: str
    total_tokens_used: int

    def complete_json(self, *, role_tag: str, system_prompt: str, user_prompt: str) -> tuple[dict[str, Any], dict[str, Any]]:
        ...


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse strict JSON object from model output (stripping markdown fences if present)."""
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ModelTransportError("MODEL_OUTPUT_MISSING_JSON_OBJECT")
    try:
        obj = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ModelTransportError(f"MODEL_OUTPUT_INVALID_JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ModelTransportError("MODEL_OUTPUT_NOT_JSON_DICT")
    return obj


def load_api_key_strictly(model_name: str, credential_json_path: Path | None = None) -> str:
    """Read API key from env var or external JSON field without ever logging or storing the value."""
    preset = MODEL_PRESETS.get(model_name, {})
    env_name = preset.get("env_key", "AGENTD_MODEL_API_KEY")
    val = os.environ.get(env_name, "").strip()
    if not val and credential_json_path is not None and Path(credential_json_path).exists():
        doc = json.loads(Path(credential_json_path).read_text(encoding="utf-8"))
        values = doc.get("values", doc) if isinstance(doc, dict) else {}
        field = preset.get("credential_field", env_name)
        if isinstance(values, dict):
            # Try exact field, or API_KEY fallback inside values envelope
            raw_v = values.get(field) or values.get("API_KEY") or values.get("DEEPSEEK_API_KEY")
            if isinstance(raw_v, str):
                val = raw_v.strip()
    if not val:
        raise ModelTransportError(
            f"MISSING_CREDENTIAL: Set environment variable {env_name} or pass --credential-json"
        )
    if any(ord(ch) < 33 or ord(ch) > 126 for ch in val):
        raise ModelTransportError("CREDENTIAL_FORMAT_INVALID: whitespace or non-ASCII control char in key")
    return val


class OpenAICompatibleLiveClient:
    """Gated live LLM client with append-only CallJournal, token ceiling, and disk response cache."""

    def __init__(
        self,
        model_name: str = "deepseek-flash",
        *,
        allow_live: bool = False,
        max_total_tokens: int = 120_000,
        journal_path: Path,
        cache_dir: Path,
        credential_json_path: Path | None = None,
        endpoint_override: str | None = None,
        reasoning_effort: str | None = "AUTO",
        temperature: float = 0.2,
        timeout_seconds: float = 300.0,
    ) -> None:
        if not allow_live:
            raise ModelTransportError(
                "LIVE_API_DISABLED_BY_DEFAULT: Pass allow_live=True explicitly after user token-cap authorization."
            )
        self.model_name = model_name
        self.max_total_tokens = int(max_total_tokens)
        self.journal_path = Path(journal_path)
        self.journal_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.credential_json_path = credential_json_path
        preset = MODEL_PRESETS.get(model_name, {})
        self.endpoint = endpoint_override or preset.get("endpoint")
        if not self.endpoint:
            raise ModelTransportError(f"Unknown endpoint for model {model_name!r}")
        self.max_completion_tokens = int(preset.get("default_max_completion_tokens", 16384))
        if reasoning_effort == "AUTO":
            self.reasoning_effort = preset.get("default_reasoning_effort")
        elif reasoning_effort in (None, "none", "off", ""):
            self.reasoning_effort = None
        elif reasoning_effort in ("low", "high", "max"):
            self.reasoning_effort = reasoning_effort
        else:
            raise ModelTransportError(f"Invalid reasoning_effort: {reasoning_effort!r}")
        self.temperature = float(temperature)
        self.timeout_seconds = float(timeout_seconds)
        self.total_tokens_used = 0
        self.calls_made = 0

    def _append_journal(self, event: dict[str, Any]) -> None:
        line = json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n"
        with self.journal_path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())

    def complete_json(self, *, role_tag: str, system_prompt: str, user_prompt: str) -> tuple[dict[str, Any], dict[str, Any]]:
        cache_key = _sha256(
            json.dumps(
                {
                    "model": self.model_name,
                    "reasoning_effort": self.reasoning_effort,
                    "max_completion": self.max_completion_tokens,
                    "temp": self.temperature,
                    "role": role_tag,
                    "sys": system_prompt,
                    "usr": user_prompt,
                },
                sort_keys=True,
            )
        )
        cache_file = self.cache_dir / f"{cache_key}.json"
        if cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            meta = {"cached": True, "tokens": 0, "cache_key": cache_key, "model": self.model_name}
            self._append_journal(
                {
                    "event": "CACHE_HIT",
                    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "role_tag": role_tag,
                    "cache_key": cache_key,
                }
            )
            return cached["parsed"], meta

        min_headroom = 22_000 if role_tag == "generator" else 3_000
        if (self.max_total_tokens - self.total_tokens_used) < min_headroom:
            raise ModelTransportError(
                f"TOKEN_CAP_EXCEEDED: remaining {self.max_total_tokens - self.total_tokens_used} < required {min_headroom}"
            )

        api_key = load_api_key_strictly(self.model_name, self.credential_json_path)
        call_id = f"{self.model_name}-{int(time.time()*1000)}-{self.calls_made}"
        self._append_journal(
            {
                "event": "INTENT",
                "call_id": call_id,
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "model": self.model_name,
                "role_tag": role_tag,
                "prompt_sha256": cache_key,
                "remaining_token_cap": self.max_total_tokens - self.total_tokens_used,
            }
        )

        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": min(self.max_completion_tokens, max(2048, self.max_total_tokens - self.total_tokens_used)),
            "response_format": {"type": "json_object"},
        }
        if self.reasoning_effort is not None:
            payload["reasoning_effort"] = self.reasoning_effort
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        t0 = time.time()
        resp = requests.post(self.endpoint, headers=headers, json=payload, timeout=self.timeout_seconds)
        latency = round(time.time() - t0, 3)
        if resp.status_code != 200:
            detail = resp.text[:300]
            self._append_journal(
                {
                    "event": "FAILED",
                    "call_id": call_id,
                    "status_code": resp.status_code,
                    "detail": detail,
                    "latency_seconds": latency,
                }
            )
            raise ModelTransportError(f"HTTP_{resp.status_code}: {detail}")

        body = resp.json()
        choice = body["choices"][0]
        content = choice["message"].get("content") or ""
        finish_reason = choice.get("finish_reason", "unknown")
        usage = body.get("usage", {})
        total_tok = int(usage.get("total_tokens", 0))
        reasoning_tok = int(usage.get("completion_tokens_details", {}).get("reasoning_tokens", 0))
        self.total_tokens_used += total_tok
        self.calls_made += 1

        self._append_journal(
            {
                "event": "SETTLED",
                "call_id": call_id,
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "finish_reason": finish_reason,
                "tokens": total_tok,
                "reasoning_tokens": reasoning_tok,
                "cumulative_tokens": self.total_tokens_used,
                "latency_seconds": latency,
                "response_sha256": _sha256(content),
            }
        )
        print(
            f"[live] role={role_tag} finish={finish_reason} tokens={total_tok} (reason={reasoning_tok}) "
            f"cumulative={self.total_tokens_used}/{self.max_total_tokens} latency={latency}s",
            flush=True,
        )
        parsed = extract_json_object(content)
        cache_file.write_text(
            json.dumps({"parsed": parsed, "usage": usage, "model": self.model_name}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return parsed, {"cached": False, "tokens": total_tok, "cache_key": cache_key, "model": self.model_name}


class MockScriptedClient:
    """Offline zero-key deterministic mock client for end-to-end verification and collaborator T audit.

    Exercises full Design-Layer + Reflector + Online-Monitor pipeline, including one intentional
    AST-rejected candidate on generator step 2 to verify failed-admission budget charging and error recovery.
    """

    def __init__(self, seed: int = 0) -> None:
        self.model_name = "mock-scripted-v1"
        self.total_tokens_used = 0
        self.seed = int(seed)
        self._gen_step = 0

    def complete_json(self, *, role_tag: str, system_prompt: str, user_prompt: str) -> tuple[dict[str, Any], dict[str, Any]]:
        # Verify prompt firewall: ensure no raw genotype matrices or atk_ref leaked into prompt!
        for forbidden in ("atk_ref", "heldout_split", "zenodo_in_pop_member_rows"):
            if forbidden in user_prompt:
                raise AssertionError(f"PROMPT_FIREWALL_BREACH: forbidden token {forbidden!r} in LLM prompt")

        if role_tag == "reflector":
            return (
                {
                    "strongest_attack": "lrt_sequential_rare",
                    "diagnosis": (
                        "Unique and doubleton alleles queried in ascending MAF order drive rapid negative LRT "
                        "drift while naive flips also shift the defense-reference tail."
                    ),
                    "next_action": (
                        "Prioritize worst-deficit members with differential reference penalty and add an online "
                        "running-LRT guardrail bound to deterministic locus PRF coins."
                    ),
                },
                {"cached": False, "tokens": 0, "model": self.model_name},
            )

        if role_tag == "monitor":
            return (
                {
                    "adjust": True,
                    "new_params": {"online_pos_leak_cap": 45.0},
                    "reason": "Mock monitor tightened online positive-evidence cap upon member exposure telemetry.",
                },
                {"cached": False, "tokens": 0, "model": self.model_name},
            )

        # Generator role: cycle through progressively stronger Policy designs (with step 2 testing AST rejection recovery!)
        self._gen_step += 1
        step = self._gen_step
        if step == 2:
            # Intentional AST violation (uses unseeded np.random.rand) -> tests rejection charging & feedback recovery!
            bad_code = (
                "import numpy as np\n"
                "class Policy:\n"
                "    PARAMS = {'p': ('float', 0.0, 1.0, 0.1)}\n"
                "    def init(self, panel_stats, member_view, params, seed):\n"
                "        c = np.random.rand(10)\n"
                "        return {'b': member_view['truthful']}\n"
                "    def respond(self, locus, state): return int(state['b'][locus])\n"
                "    def update(self, locus, answer, state): pass\n"
                "    def telemetry(self, state): return {'queries': 0}\n"
            )
            return (
                {"rationale": "Mock step 2 intentional unseeded RNG probe", "policy_source": bad_code, "params": {"p": 0.1}},
                {"cached": False, "tokens": 0, "model": self.model_name},
            )

        from agentd.defenses.baselines import REFERENCE_EXPOSURE_POLICY_SOURCE, RF_POLICY_SOURCE, SF_POLICY_SOURCE

        if step == 1:
            return (
                {
                    "rationale": "Start with unique-carrier random flipping baseline calibrated to utility target.",
                    "policy_source": RF_POLICY_SOURCE,
                    "params": {"flip_prob": 0.25},
                },
                {"cached": False, "tokens": 0, "model": self.model_name},
            )
        if step == 3:
            return (
                {
                    "rationale": "Recover from RNG admission rejection using deterministic differential SF ranking.",
                    "policy_source": SF_POLICY_SOURCE,
                    "params": {"flip_fraction": 0.012},
                },
                {"cached": False, "tokens": 0, "model": self.model_name},
            )

        # Steps 4..B: explore exposure-weighted + LD-coflip + online-guard family across budget shares
        shares = [0.006, 0.010, 0.016, 0.024, 0.035, 0.050, 0.008, 0.013]
        sh = shares[(step - 4) % len(shares)]
        leak_cap = 35.0 + 25.0 * ((step - 4) % 5)
        return (
            {
                "rationale": f"Step {step}: deficit-weighted differential priority + LD co-flip + online pos-leak guard (share={sh}).",
                "policy_source": REFERENCE_EXPOSURE_POLICY_SOURCE,
                "params": {
                    "flip_budget_share": sh,
                    "c1_weight": 2.6,
                    "c2_weight": 1.2,
                    "ref_penalty_lambda": 1.25,
                    "ld_coflip_vote": 0.72,
                    "online_pos_leak_cap": leak_cap,
                    "online_aaf_cap": 0.03,
                },
            },
            {"cached": False, "tokens": 0, "model": self.model_name},
        )
