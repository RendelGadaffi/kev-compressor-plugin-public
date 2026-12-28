"""Kev context engine: fast decision-model compressor for Hermes.

Scores each history chunk with a local Kev (JEV-class) llama.cpp server; keeps the
top-confidence chunks to fit the budget instead of summarizing with the big model.
Enable with  context.engine: kev  in config.yaml.
"""
from __future__ import annotations

import json
import math
import os
import re
import urllib.request
from urllib.error import HTTPError
from urllib.parse import urlsplit, urlunsplit
from typing import Any, Dict, List, Optional

from agent.context_engine import ContextEngine

SCORER_URL = os.environ.get("CC_SCORER_URL", "http://127.0.0.1:8123/v1/systemone")
# Fallbacks / overrides only. The engine's REAL knobs are read from config.yaml at
# launch (KevEngine._load_compression_settings): threshold <- compression.threshold,
# keep_ratio <- compression.keep_ratio, falling back to compression.target_ratio
# (the built-in compressor's keep-fraction knob), falling back to these constants.
# An explicitly-set CC_KEEP_RATIO env wins over config for special-case launches.
KEEP_RATIO = float(os.environ.get("CC_KEEP_RATIO", "0.30"))
KEEP_RATIO_EXPLICIT = "CC_KEEP_RATIO" in os.environ
THRESHOLD_PERCENT_DEFAULT = 0.5   # matches compression.threshold default in config
# Built-in parity constants (agent.context_compressor): MINIMUM_CONTEXT_LENGTH floor
# (model_metadata.py:273) and the raise-only small-context percent floor (context_
# compressor.py: _SMALL_CTX_WINDOW_LIMIT/_SMALL_CTX_THRESHOLD_PERCENT). The plugin MUST
# mirror _compute_threshold_tokens exactly: the built-in floors the trigger at
# max(pct*budget, 64_000) so big-context sessions can't overflow, and floors the percent
# at 0.75 for windows under 512K. The old plugin formula (ctx*pct, 0.5 on 256K) fired at
# ~50% utilization — roughly 2x too often — which is what users experienced as "kev
# compressing as it goes".
MINIMUM_CONTEXT_LENGTH = 64_000
# v1.6.2: default token reservation for the largest tool schema in the registry.
# Tool schemas ride EVERY request; an 85%-of-window trigger leaves 15% headroom
# (~39K on a 262K window), which a 20K schema-plus-overshoot can consume, letting
# a schema-heavy session sit permanently just below its trigger (observed: 42
# tokens short, full payloads resent forever). The reservation moves the trigger
# down by the schema size so compaction fires BEFORE the window is full.
# Override via compression.tool_schema_reserve (0 disables = built-in parity).
TOOL_SCHEMA_RESERVE_DEFAULT = 20_000
_SMALL_CTX_WINDOW_LIMIT = 512_000
_SMALL_CTX_THRESHOLD_PERCENT = 0.75
_MIN_CTX_TRIGGER_RATIO = 0.85  # built-in parity (ContextCompressor._MIN_CTX_TRIGGER_RATIO)
STATE_PREFIX = (
    "You are Kev, a decision model for an agent context compressor.\n"
    "You receive the agent's task state and one history chunk. The agent can ask the "
    "user or rerun anything later, so most routine output is NOT needed.\n"
    "Answer exactly 'true' if the chunk must be kept verbatim to continue the task, "
    "else 'false'.\n"
)
# Elision replaces content with NOTHING (v1.6). A visible "[elided by kev: ...]"
# stub is model-facing text: the desktop renders persisted rows mid-stream (the
# live streaming channel bypasses display_kind), so the only leak-proof contract is
# an empty content string. API-safety: an assistant row with tool_calls stays valid
# with content="" (OpenAI chat-completions standard); content-less assistant rows
# WITHOUT tool_calls are healed by the core's repair_empty_non_final_messages on the
# per-call wire copy only (interrupted-turn placeholder), never persisted.
DROP_STUB = ""
STUB_PREFIX = "[elided by kev:"
# Rows elided by pre-v1.6 engines: persisted content starting with this prefix.
# normalize_elision_stubs converts them (content -> "", sidecar -> "" so the
# prompt-cache replay in build_api_messages cannot restore the old stub bytes).
LEGACY_STUB_PREFIX = "[elided by kev:"


def is_elision_stub(content: Any) -> bool:
    """True for this engine's own elision stubs (and the deterministic fallback's).

    Prefix-only by design: user turns can embed the stub text mid-content (quoted
    transcripts), and prefix-lstrip matching keeps those rows visible. In this
    deployment 0 user-role rows start with the prefix (audited in state.db).
    """
    text = _text_of(content).lstrip("\u200b \t\n")
    return text.startswith(STUB_PREFIX) or text.startswith("[elided: old tool output]")


def _is_legacy_stub(msg) -> bool:
    return (msg.get("role") in ("assistant", "tool")
            and _text_of(msg.get("content")).lstrip("\u200b \t\n").startswith(LEGACY_STUB_PREFIX))


def normalize_elision_stubs(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Idempotently normalize elided rows to the v1.6 contract.

    Why: archive_and_compact() inserts the compress() output as fresh durable rows;
    the display_kind on the dict is the ONLY projection signal that reaches the row.
    A compaction of a history that already contains older stubs must re-stamp them
    (they may have been persisted before the stamp existed), otherwise the desktop/TUI
    renders them as chat bubbles. Stamps BOTH display channels: display_kind='hidden'
    (server-side history projection — catches persisted rows) and
    streaming_end_hidden=True (client-side live-render suppression — catches streaming
    rows, which bypass the projection). Assistant-role-only for both: user turns can
    embed the stub text as quoted transcripts and must stay visible (audited: 0
    user-role rows in state.db start with the stub prefix); tool rows render as tool
    details, not bubbles (audited: 0 visible). Strips whitespace + zero-width (U+200B)
    prefixes: historical stub rows in state.db carry a ZWSP prefix.

    v1.6 adds CONTENT SWEEP: rows carrying a pre-v1.6 textual stub
    ("[elided by kev: ...]") are rewritten to content="" AND their api_content
    sidecar is set to "" — build_api_messages replays the sidecar verbatim on the
    wire (prompt-cache byte-stability), so clearing content alone would still send
    the old stub text to the model. Role-guarded to assistant/tool like the stamping:
    user rows quoting stub text mid-content (audited: 0) stay untouched.

    The sweep also RE-STAMPS legacy rows: persisted stub rows never received
    streaming_end_hidden (the flag postdates them), so their streaming channel was
    never suppressed.
    """
    changed = None
    for idx, m in enumerate(messages):
        if not isinstance(m, dict):
            continue
        legacy = _is_legacy_stub(m)
        stamp_needed = (m.get("role") == "assistant"
                        and (m.get("display_kind") != "hidden"
                             or not m.get("streaming_end_hidden")))
        if not (legacy or stamp_needed):
            continue
        if (not legacy and not is_elision_stub(m.get("content"))):
            continue  # only touch rows this engine elided, never live content
        if changed is None:
            changed = list(messages)
        nm = dict(m)
        nm["display_kind"] = "hidden"
        nm["kev_elided"] = True   # wire-contract marker: core apply_kev_elisions empties it
        if m.get("role") == "assistant":
            nm["streaming_end_hidden"] = True
        if legacy:
            # v1.6.1 final contract: a legacy stub row's content IS a marker with
            # zero information (real text lives in the paired assistant row; verified
            # in state.db) — safe to delete the text outright:
            # - plain-text/thinking stubs (no tool_calls): row DELETED (no wire
            #   information at all; role-alternation safe; their answers live in
            #   sibling rows of the same turn).
            # - tool_call carriers: content -> "" + sidecar popped + marker; the
            #   row/shell persists (deleting it would orphan the tool results).
            #   Their real answer text, if any, is re-attached by
            #   _restore_legacy_stub_text on every read (see module docstring) —
            #   the transcript never loses a visible reply.
            if m.get("tool_calls"):
                nm.pop("api_content", None)   # beat the prompt-cache sidecar replay
                nm["content"] = ""
            else:
                nm.pop("api_content", None)
                nm["content"] = ""            # cleared; the delete below drops the row
            if m.get("role") == "tool":
                # v1.6.1 contract: blanked tool results are " ", NEVER "" — strict
                # endpoints 400 on empty tool content (contract pinned in tests).
                nm.pop("api_content", None)
                nm["content"] = " "
        changed[idx] = nm
    out = changed if changed is not None else messages
    # v1.6.1 row pruning: legacy assistant_text/thinking stubs (no tool_calls) are
    # pure dead weight — role-alternation safe to delete (they sit between user and
    # assistant/tool rows; user->user adjacency is tolerated by ChatML-style servers
    # and the core's sanitizer pair passes never key off them). Only LEGACY stub
    # rows qualify: a tool_calls-carrying row is never dropped, pairing is preserved.
    drops = [i for i, m in enumerate(out)
             if isinstance(m, dict) and _is_legacy_stub(m)
             and m.get("role") == "assistant" and not m.get("tool_calls")]
    if drops:
        keep_mask = [i not in set(drops) for i in range(len(out))]
        out = [m for m, k in zip(out, keep_mask) if k]
    return out


def _restore_legacy_stub_text(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """v1.6.1 read-time restoration: a persisted pre-v1.6 stub row whose content is
    empty (swept by normalize_elision_stubs at an earlier compaction, persisted that
    way) gets its transcript text back: the text the engine's elision destroyed,
    reconstructed from the tool_call ids the row still carries:
    ``Called terminal: {...}, Called write_file: {...}`` (arguments from the persisted
    tool_calls JSON; truncated at 400 chars per call like the engine's own sketch).

    Why this exists: v1.6.0 cleared legacy stub content to "" — visible chat bubbles
    gone, but the user-visible ANSWER text that rode on the stub row (verified in
    state.db: a callexecute_code stub carrying its full code block) vanished from the
    transcript render. Restoring a "Called <tool>: <args>" shape keeps a visible,
    honest trace of what happened without the legacy marker string (which the desktop
    renders as a bubble). Idempotent: rows with non-empty content are untouched.
    """
    changed = None
    for idx, m in enumerate(messages):
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        if m.get("content") not in (None, ""):
            continue
        tcs = m.get("tool_calls") or []
        if not tcs:
            continue
        parts = []
        for tc in tcs:
            fn = tc.get("function", {}) if isinstance(tc, dict) else {}
            name = fn.get("name", "?")
            args = _text_of(fn.get("arguments"))[:400]
            parts.append(f"Called {name}: {args}" if args else f"Called {name}")
        if not parts:
            continue
        if changed is None:
            changed = list(messages)
        nm = dict(m)
        nm["content"] = "\n".join(parts)
        # The text is display transcript, never wire payload: api_content "" pins
        # build_api_messages to send empty content for this row.
        nm["api_content"] = ""
        changed[idx] = nm
    return changed if changed is not None else messages


_PATH_RE = re.compile(r"[\w./~-]{6,}")


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in content)
    return "" if content is None else str(content)


def chunks_from_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Preparse: tool_use -> call chunk, tool result -> output chunk, assistant
    reasoning vs visible text separated, everything else one chunk per message."""
    out: List[Dict[str, Any]] = []
    for i, m in enumerate(messages):
        role = m.get("role", "user")
        if role == "tool":
            out.append({"i": i, "kind": "tool_output", "tool": "", "pin": False,
                        "text": _text_of(m.get("content"))})
        elif role == "assistant":
            tcs = m.get("tool_calls") or []
            text = _text_of(m.get("content"))
            rc = m.get("reasoning_content") or m.get("reasoning") or ""
            if tcs:
                call_txt = " ; ".join(
                    f"{tc.get('function', {}).get('name', '?')}({_text_of(tc.get('function', {}).get('arguments'))[:400]})"
                    for tc in tcs)
                out.append({"i": i, "kind": "tool_call", "tool": ",".join(
                    tc.get("function", {}).get("name", "") for tc in tcs), "pin": False,
                    "text": ("ASSISTANT: " + text[:500] + "\nCALLS: " + call_txt) if text else "CALLS: " + call_txt})
            if text and not tcs:
                out.append({"i": i, "kind": "assistant_text", "tool": "", "pin": False, "text": text})
            if rc:
                out.append({"i": i, "kind": "thinking", "tool": "", "pin": False, "text": _text_of(rc)})
            if not tcs and not text and not rc:
                out.append({"i": i, "kind": "assistant_other", "tool": "", "pin": False, "text": ""})
        else:
            out.append({"i": i, "kind": role, "tool": "", "pin": role in ("system", "user"),
                        "text": _text_of(m.get("content"))})
    for c in out:
        c["tokens_est"] = max(1, len(c["text"]) // 4)
    return out


def state_sketch(chunks: List[Dict[str, Any]]) -> str:
    """Same shape as the bench/training state: task_goal line + one line per chunk
    (head-only for distant chunks), middle-elided to stay inside the scorer context."""
    task = next((c["text"][:500] for c in chunks if c["kind"] == "user"), "(no task found)")
    tag = {"tool_call": "call", "tool_output": "result", "thinking": "think",
           "assistant_text": "text"}.get
    lines = [f"task_goal: {task}"]
    for j, c in enumerate(chunks):
        who = c.get("tool") or c.get("role", c["kind"])
        body = c["text"][:90].replace("\n", " ")
        lines.append(f"[{j}] {who} {tag(c['kind'], c['kind'])}: {body}")
    sk = "\n".join(lines)
    if len(sk) > 7500:                       # keep head + tail lines, elide middle
        keep_head, keep_tail = lines[:40], lines[-60:]
        sk = "\n".join(keep_head + ["[... middle lines elided ...]"] + keep_tail)
    return sk[:8000]


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Scorer:
    STATE_MAX_CHARS = 3000
    CHUNK_MAX_CHARS = 680
    BATCH_SIZE = 8
    REQUEST_TIMEOUT = 180
    MAX_RESPONSE_BYTES = 1 << 20

    def __init__(self, url: str = SCORER_URL):
        parts = urlsplit(url)
        if (parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None
                or parts.password is not None or parts.query or parts.fragment
                or not parts.path.endswith("/v1/systemone")):
            raise ValueError("CC_SCORER_URL must be an HTTP(S) /v1/systemone endpoint without credentials")
        self.url = url
        self.health_url = urlunsplit(parts._replace(path=parts.path.removesuffix("/v1/systemone") + "/health"))
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())

    def alive(self) -> bool:
        try:
            with self.opener.open(self.health_url, timeout=2) as response:
                return response.status == 200
        except HTTPError as exc:
            exc.close()
            return False
        except (OSError, ValueError):
            return False

    def score(self, state: str, texts: List[str]) -> List[float]:
        out = []
        try:
            for start in range(0, len(texts), self.BATCH_SIZE):
                questions = {
                    f"q{index}": {
                        "type": "noul",
                        "instructions": "Is this chunk needed verbatim to continue the task, rather than redundant or superseded?",
                        "criteria": {"false": "The chunk is not needed verbatim.", "true": text[:self.CHUNK_MAX_CHARS].strip() or "(empty history chunk)"},
                    }
                    for index, text in enumerate(texts[start:start + self.BATCH_SIZE], start)
                }
                body = json.dumps({"state": STATE_PREFIX + state[:self.STATE_MAX_CHARS], "questions": questions}).encode()
                request = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
                with self.opener.open(request, timeout=self.REQUEST_TIMEOUT) as response:
                    raw = response.read(self.MAX_RESPONSE_BYTES + 1)
                if len(raw) > self.MAX_RESPONSE_BYTES:
                    return []
                answers = json.loads(raw)["answers"]
                if not isinstance(answers, dict) or answers.keys() != questions.keys():
                    return []
                scores = [answers[key]["noul"] for key in questions]
                if any(type(score) not in (int, float) or not 0 <= score <= 1 or not math.isfinite(score)
                       for score in scores):
                    return []
                out.extend(scores)
        except HTTPError as exc:
            exc.close()
            return []
        except (OSError, ValueError, KeyError, TypeError):
            return []
        return out


class KevEngine(ContextEngine):
    name = "kev"
    protect_first_n = 3
    protect_last_n = 8
    threshold_percent = THRESHOLD_PERCENT_DEFAULT  # overridden from config.yaml at launch

    def __init__(self) -> None:
        self.scorer = Scorer()
        self._model = ""
        self._host = None
        self.last_prompt_tokens = 0
        self.last_completion_tokens = 0
        self.last_total_tokens = 0
        # Real-usage lifecycle state (built-in parity; see update_from_response).
        self.last_real_prompt_tokens = 0
        self.awaiting_real_usage_after_compression = False
        self._provider_omits_usage = False
        self._verify_compaction_cleared_threshold = False
        # Output-budget reservation fed to the threshold formula (built-in parity:
        # ContextCompressor.max_tokens, set via update_model/apply_compression_config).
        self.max_output_tokens = 0
        # Config-sourced knobs (overridden by config.yaml at launch below, then by
        # apply_compression_config live syncs). Defaults = built-in parity.
        self.threshold_percent = THRESHOLD_PERCENT_DEFAULT
        self.keep_ratio = KEEP_RATIO
        self.tool_schema_reserve = TOOL_SCHEMA_RESERVE_DEFAULT
        self._load_compression_settings()
        self._recompute_threshold()

    # -- config wiring ---------------------------------------------------------
    # The engine's thresholds/keep-ratio reference config.yaml at launch (the same
    # knobs the built-in compressor reads), so tuning compression is a config edit,
    # not a plugin edit. Precedence: CC_KEEP_RATIO env (explicit) >
    # compression.keep_ratio (kev-specific override key) > compression.target_ratio
    # (built-in knob) > module default.
    @staticmethod
    def _read_config() -> dict:
        try:
            try:
                import yaml
                def _load(text): return yaml.safe_load(text)
            except ImportError:
                from ruamel.yaml import YAML
                import io
                _ry = YAML(typ="safe")
                def _load(text): return _ry.load(io.StringIO(text))
            from pathlib import Path
            p = Path(os.environ.get("HERMES_HOME", os.path.expanduser("~/.hermes"))) / "config.yaml"
            return _load(p.read_text(encoding="utf-8-sig")) or {}
        except Exception:
            return {}

    @staticmethod
    def _coerce_ratio(value, fallback: float) -> float:
        """Keep-fraction: clamped to the built-in compressor's [0.10, 0.80] window
        (parity with ContextCompressor.summary_target_ratio)."""
        try:
            v = float(value)
        except (TypeError, ValueError):
            return fallback
        return max(0.10, min(0.80, v))

    @staticmethod
    def _coerce_percent(value, fallback: float) -> float:
        """Threshold percent: unclamped like the built-in (ContextCompressor passes
        compression.threshold through; values >1 simply delay compaction)."""
        try:
            v = float(value)
        except (TypeError, ValueError):
            return fallback
        return v if v > 0 else fallback

    def _apply_compression_section(self, comp: dict) -> None:
        comp = comp or {}
        self.threshold_percent = self._coerce_percent(comp.get("threshold"), THRESHOLD_PERCENT_DEFAULT)
        cap = self._coerce_threshold_tokens_cap(comp.get("threshold_tokens"))
        if comp.get("threshold_tokens") is not None:
            self.threshold_tokens_cap = cap
        # v1.6.2 headroom reservation (compression.tool_schema_reserve).
        raw_reserve = comp.get("tool_schema_reserve")
        if raw_reserve is not None:
            try:
                self.tool_schema_reserve = max(0, int(raw_reserve))
            except (TypeError, ValueError):
                pass
        # keep_ratio: kev key first, then the built-in's target_ratio, then default.
        if KEEP_RATIO_EXPLICIT:
            self.keep_ratio = KEEP_RATIO
        else:
            raw = comp.get("keep_ratio")
            if raw is None:
                raw = comp.get("target_ratio")
            self.keep_ratio = self._coerce_ratio(raw, KEEP_RATIO)

    def _load_compression_settings(self) -> None:
        cfg = self._read_config()
        self._apply_compression_section((cfg.get("compression", {}) or {}))

    # -- token bookkeeping ---------------------------------------------------
    def update_from_response(self, usage: Dict[str, Any]) -> None:
        self.last_prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
        self.last_completion_tokens = int(usage.get("completion_tokens", 0) or 0)
        self.last_total_tokens = int(usage.get("total_tokens", 0) or 0)
        # Built-in parity (ContextCompressor.update_from_response): the provider's REAL
        # prompt count is the trigger measure. Without this the engine triggers on
        # rough char//4 estimates, which overstate by 15-40% on tool-heavy transcripts
        # -> premature compaction (the "compresses as it goes" complaint).
        if self.last_prompt_tokens > 0:
            self.last_real_prompt_tokens = self.last_prompt_tokens
            self._provider_omits_usage = False
            self.awaiting_real_usage_after_compression = False
        # Built-in: consume the verify-armed flag once real usage arrives.
        self._verify_compaction_cleared_threshold = False

    # --- real-usage lifecycle parity (ContextCompressor) ---------------------
    # The host calls these on engine-owned events; without them the one-response
    # deferral latch (should_defer_preflight_to_real_usage) can never arm.

    def mark_compression_attempt(self) -> None:
        """Host hook: arm the real-usage latch after a compaction commit.
        (Built-in: called at compression start; sets the awaiting latch.)"""
        self.awaiting_real_usage_after_compression = True

    def note_usage_less_response(self) -> None:
        """A completed response carried no usage: rough estimates decide instead of
        waiting for a real reading that will never arrive (built-in parity, #2153)."""
        self._provider_omits_usage = True

    def real_usage_pending(self) -> bool:
        """True while a real provider reading is outstanding for the current request."""
        return self.awaiting_real_usage_after_compression

    def reset_real_usage_state(self) -> None:
        """Forget real-usage state (built-in parity; host calls on session reset)."""
        self.last_real_prompt_tokens = 0
        self.awaiting_real_usage_after_compression = False
        self._provider_omits_usage = False

    def should_defer_preflight_to_real_usage(self, rough_tokens: int) -> bool:
        """Built-in parity (ContextCompressor.should_defer_preflight_to_real_usage):
        a rough estimate over threshold must wait one provider response so the real
        usage adjudicates. Prevents the char//4 overestimate from firing compression
        mid-turn on transcripts that are actually under the wire budget.
        NOTE: this is NOT in the ContextEngine ABC — the host getattr-guards it, so
        engines without it lose the deferral (the premature-trigger bug).
        """
        if rough_tokens < self.threshold_tokens:
            return False
        if self.awaiting_real_usage_after_compression:
            return True
        if self.last_real_prompt_tokens >= self.threshold_tokens:
            return False
        return not self._provider_omits_usage

    def snapshot_preflight_display_tokens(self) -> int:
        """Built-in parity (display-only): capture last_prompt_tokens before a
        speculative preflight seed; the -1 sentinel stays protected for the rollback."""
        return self.last_prompt_tokens

    def rollback_interrupted_preflight_display_tokens(self, snapshot: int) -> None:
        """Built-in parity: restore a speculative display seed."""
        if self.awaiting_real_usage_after_compression and self.last_prompt_tokens == -1:
            return
        self.last_prompt_tokens = snapshot

    def maybe_seed_preflight_display_tokens(self, preflight_tokens: int) -> None:
        """Built-in parity: seed last_prompt_tokens from the preflight estimate ONLY
        from the 0 state (never overwriting a real provider reading)."""
        if self.last_prompt_tokens == 0 and preflight_tokens > 0:
            self.last_prompt_tokens = preflight_tokens

    def update_model(self, model, context_length, base_url="", api_key="",
                     provider="", api_mode="", max_tokens=None) -> None:
        self._model = model
        self.context_length = int(context_length or 0)
        # Built-in parity (ContextCompressor.update_model): max_tokens=None keeps the
        # existing output reservation; a real value updates it.
        if max_tokens is not None:
            self.max_output_tokens = self._coerce_max_tokens(max_tokens)
        self._recompute_threshold()

    # -- threshold helpers -----------------------------------------------------
    # Mirror agent.context_compressor.ContextCompressor's derivation so the plugin triggers at the
    # same point as the built-in (issue: Kev sessions were compressing ~2.5x later than the built-in's
    # aux-capped threshold, and tui_gateway's live-compression sync crashed on the missing attributes).
    @staticmethod
    def _coerce_max_tokens(value):
        try:
            ivalue = int(value) if value is not None else 0
        except (TypeError, ValueError):
            return None
        return ivalue if ivalue > 0 else None

    _coerce_threshold_tokens_cap = _coerce_max_tokens

    def _aux_context_ceiling(self):
        raw = getattr(self, "_aux_ceiling_cache", None)
        if raw is not None and raw[0] == self._config_sig():
            return raw[1]
        cfg = self._read_config()
        try:
            ceiling = int((cfg.get("auxiliary", {}) or {}).get("compression", {})
                          .get("context_length", 0) or 0)
            ceiling = ceiling if ceiling > 0 else None
        except (TypeError, ValueError, AttributeError):
            ceiling = None
        self._aux_ceiling_cache = (self._config_sig(), ceiling)
        return ceiling

    @staticmethod
    def _config_sig():
        try:
            import os
            from pathlib import Path
            p = Path(os.environ.get("HERMES_HOME", os.path.expanduser("~/.hermes"))) / "config.yaml"
            st = p.stat()
            return (int(st.st_mtime_ns), st.st_size)
        except Exception:
            return None

    def _effective_threshold_percent(self, context_length: int, base: float) -> float:
        """Built-in parity (ContextCompressor._effective_threshold_percent): raise-only
        floor at 0.75 for windows under 512K. Users set compression.threshold as a
        fraction of the window; the built-in honors config exactly when pct >= floor
        (config 0.85 > 0.75), so config semantics are preserved for sane settings."""
        if context_length and context_length < _SMALL_CTX_WINDOW_LIMIT:
            return max(base, _SMALL_CTX_THRESHOLD_PERCENT)
        return base

    def _compute_threshold_tokens(self, context_length: int, pct: float,
                                  max_tokens: int | None = None) -> int:
        """Byte-for-byte parity with agent.context_compressor.ContextCompressor.
        _compute_threshold_tokens (see docstring there: MINIMUM_CONTEXT_LENGTH floor,
        85% trigger cap when the floor binds, max_tokens input-budget reservation,
        degenerate-window guard). Mirrored here so the plugin fires at exactly the
        built-in's trigger point."""
        effective_window = context_length - (max_tokens or 0)
        if effective_window <= 0:
            effective_window = context_length
        pct_value = int(effective_window * pct)
        floored = max(pct_value, MINIMUM_CONTEXT_LENGTH)
        trigger_cap = int(effective_window * _MIN_CTX_TRIGGER_RATIO)
        if effective_window > 0 and floored > pct_value and floored > trigger_cap:
            floored = max(pct_value, trigger_cap)
        if effective_window > 0 and floored >= effective_window:
            return max(1, min(trigger_cap, effective_window - 1))
        return floored

    def _recompute_threshold(self) -> None:
        base = getattr(self, "threshold_percent", 0.5)
        ctx = int(getattr(self, "context_length", 0) or 0)
        pct = self._effective_threshold_percent(ctx, base)
        max_tokens = int(getattr(self, "max_output_tokens", 0) or 0) or None
        if ctx > 0:
            t = self._compute_threshold_tokens(ctx, pct, max_tokens)
        else:
            t = 0
        cap = getattr(self, "threshold_tokens_cap", None)
        if cap:
            t = min(t, cap) if t else cap
        aux = self._aux_context_ceiling()
        if aux and (t == 0 or aux < t):
            t = aux
        # Built-in parity (MINIMUM_CONTEXT_LENGTH, 64K): never trigger below it. The
        # engine's own computed trigger is always >= MIN for any config (pct-floor 0.75
        # of a <64K window reaches the floor via max(pct_value, MIN)). Explicit caps
        # (threshold_tokens_cap / aux ceiling) are clamped at the degenerate-window
        # trigger cap (85% of the effective window) so a tiny cap can never mean
        # per-turn compression — a 64K window triggers at 54.4K (85%), never at 100%
        # (provider-400 wedge) and never per-turn.
        floor = max(MINIMUM_CONTEXT_LENGTH, int(ctx * _MIN_CTX_TRIGGER_RATIO))
        if t and t < floor:
            t = floor
        self.threshold_tokens = t
        # v1.6.2 trigger: headroom-aware effective trigger (plugin-side).
        # The raw threshold (85% of window) has no hysteresis: a session that
        # lands just below it after a compaction pays full price on every request
        # and can NEVER re-trigger (turn growth < the gap). The trigger must fire
        # BEFORE the window is full, so reserve the realistic worst-case single
        # request: the largest tool schema in the registry (tool payloads ride
        # every request; a 20K-token schema silently invalidates the 85% trigger
        # on schema-heavy sessions — observed: a 222,780-token session 42 tokens
        # below its 222,822 trigger, compacting never, full payloads forever).
        # Floor the result at 64K (MINIMUM_CONTEXT_LENGTH parity with the built-in
        # safety floor; the built-in caps at 85%, so lowering is strictly safer —
        # earlier compaction, never a provider 400).
        self.threshold_tokens = self._effective_trigger(t, ctx)

    def _effective_trigger(self, raw: int, ctx: int) -> int:
        """Trigger = min(85%-cap, max(64K-floor, raw − largest tool schema)).

        The tool registry lives on the agent process; the plugin has no handle to
        it at engine-construction time, so the reservation is a config knob
        (compression.tool_schema_reserve, default 20,000 tokens) applied via
        apply_compression_config's live-sync path. 0 disables the reservation
        (pure built-in parity). Bounds: never below MINIMUM_CONTEXT_LENGTH (the
        built-in's hard floor), never above 85% of the effective window (the
        built-in's anti-400 cap).
        """
        if not raw:
            return 0
        reserve = max(0, int(getattr(self, "tool_schema_reserve", TOOL_SCHEMA_RESERVE_DEFAULT) or 0))
        eff_ctx = ctx - (int(getattr(self, "max_output_tokens", 0) or 0))
        if eff_ctx <= 0:
            eff_ctx = ctx
        cap = int(eff_ctx * _MIN_CTX_TRIGGER_RATIO) if eff_ctx > 0 else raw
        return max(min(raw - reserve, cap), MINIMUM_CONTEXT_LENGTH, 1)

    def apply_compression_config(self, cfg: dict, agent=None) -> None:
        """Adopt compression.* / model.context_length edits at turn start
        (tui_gateway.session_compression._apply_live_compression_config contract).
        Delegates to the same section-applier the launch path uses, so live edits to
        compression.threshold / target_ratio / keep_ratio reach the engine too."""
        cfg = cfg or {}
        self._apply_compression_section(cfg.get("compression", {}) or {})
        try:
            mdl = cfg.get("model", {}) or {}
            cl = int(mdl.get("context_length", 0) or 0)
            if cl > 0:
                self.context_length = cl
            mt = mdl.get("max_tokens")
            if mt is not None:
                self.max_output_tokens = self._coerce_max_tokens(mt)
        except (TypeError, ValueError, AttributeError):
            pass
        self._recompute_threshold()

    def should_compress(self, prompt_tokens: int = None) -> bool:
        pt = self.last_prompt_tokens if prompt_tokens is None else int(prompt_tokens)
        return bool(self.threshold_tokens) and pt >= self.threshold_tokens

    # -- compression ----------------------------------------------------------
    def compress(self, messages, current_tokens=None, focus_topic=None,
                 force=False, memory_context="") -> List[Dict[str, Any]]:
        # Re-stamp every pre-existing elision stub as display-hidden before this
        # compaction's rows are persisted (see normalize_elision_stubs).
        fallback = (current_tokens, focus_topic, force, memory_context)
        messages = normalize_elision_stubs(messages)
        if not self.scorer.alive():
            return self._fallback_compress(messages, *fallback)
        chunks = chunks_from_messages(messages)
        if len(chunks) <= self.protect_first_n + self.protect_last_n + 4:
            return self._fallback_compress(messages, *fallback)
        state = state_sketch(chunks)
        head = [c["i"] for c in chunks[:self.protect_first_n]]
        tail = [c["i"] for c in chunks[-self.protect_last_n:]]
        scored = [c for c in chunks if not c["pin"] and c["i"] not in head + tail]
        scores = self.scorer.score(state, [c["text"] for c in scored])
        if not scores:
            return self._fallback_compress(messages, *fallback)
        pre = sum(c["tokens_est"] for c in chunks)
        # Budget is a fraction of the ACTUAL history the engine can elide (chunk tokens),
        # NOT the request token count — the latter includes the system prompt + tool schemas
        # (often ~20k+), which inflates the budget past the whole mid-history so nothing gets
        # dropped and the host logs "no progress". Keep_ratio means "keep N% of history".
        budget = max(1000, int(pre * self.keep_ratio))
        keep = set(head) | set(tail) | {c["i"] for c in chunks if c["pin"]}
        used = sum(c["tokens_est"] for c in chunks if c["i"] in keep)
        by_score = sorted(zip(scored, scores), key=lambda z: -z[1])
        for c, s in by_score:
            if s < 0.35 or used >= budget:
                break
            keep.add(c["i"]); used += c["tokens_est"]
        calls = {}
        results = {}
        tool_rows = set()
        for index, row in enumerate(messages):
            if row.get("role") == "assistant" and row.get("tool_calls"):
                tool_rows.add(index)
                for call in row["tool_calls"]:
                    calls.setdefault(call.get("id"), []).append(index)
            elif row.get("role") == "tool":
                tool_rows.add(index)
                results.setdefault(row.get("tool_call_id"), []).append(index)
        if (None in calls or None in results or "" in calls or "" in results
                or calls.keys() != results.keys()
                or any(len(calls[key]) != 1 or len(results[key]) != 1 or calls[key][0] >= results[key][0]
                       for key in calls)):
            keep.update(tool_rows)
        else:
            groups = {}
            for key, (owner,) in calls.items():
                groups.setdefault(owner, {owner}).update(results[key])
            for group in groups.values():
                if group & keep:
                    keep.update(group)
        out = [row for index, row in enumerate(messages) if index in keep]
        if len(out) < len(messages):
            self.awaiting_real_usage_after_compression = True
        self.compression_count += 1
        return out

    def prune_tool_results_only(self, messages, current_tokens=None):
        return messages, 0

    def get_status(self):
        d = {"engine": self.name, "scorer": self.scorer.url,
             "scorer_alive": self.scorer.alive(), "keep_ratio": self.keep_ratio,
             "threshold_percent": self.threshold_percent,
             "threshold_tokens": self.threshold_tokens,
             "context_length": getattr(self, "context_length", 0),
             "max_output_tokens": getattr(self, "max_output_tokens", 0),
             "last_real_prompt_tokens": getattr(self, "last_real_prompt_tokens", 0),
             "compressions": self.compression_count}
        return d

    def bind_host(self, host):
        self._host = host

    def _fallback_compress(self, messages, current_tokens, focus_topic, force, memory_context):
        if self._host is None:
            return messages
        try:
            fallback = self._host.stock_compressor()
        except RuntimeError:
            return messages
        out = fallback.compress(messages, current_tokens=current_tokens, focus_topic=focus_topic,
                                force=force, memory_context=memory_context)
        self.compression_count += 1
        return out


def register(ctx):
    ctx.register_context_engine(KevEngine())