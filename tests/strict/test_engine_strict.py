"""The strict mode inside MicroHarness's real agent loop (``AgentHarness.run_turn``), with a scripted model and a fake
Context Kernel engine."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from micro_harness import AgentHarness, EndpointInfo

PREFIX = "mcp__context-kernel__"
PACKAGE = {"items": [{"note_id": "l0-app-core", "title": "core.py", "content": "def run(): ..."}]}


def scripted_client(steps: list[Any], seen_payloads: list[dict[str, Any]]):
    """An httpx.AsyncClient stand-in whose stream answers one scripted step per request.

    A step is ``(tool_name, arguments)`` for a tool call or a string for a final text answer.
    """
    idx = 0

    class FakeStream:
        def __init__(self, lines: list[str]) -> None:
            self.status_code = 200
            self.headers = {"content-type": "text/event-stream"}
            self._lines = lines

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def aiter_lines(self):
            for line in self._lines:
                yield line

    class FakeClient:
        def __init__(self, *a, **k) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        def stream(self, method, url, **kwargs):
            nonlocal idx
            seen_payloads.append(kwargs.get("json") or {})
            step = steps[min(idx, len(steps) - 1)]
            idx += 1
            if isinstance(step, str):
                chunk = {"choices": [{"delta": {"content": step}}], "usage": {"prompt_tokens": 100, "completion_tokens": 5}}
            else:
                name, args = step
                chunk = {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "id": f"call_{idx}", "function": {"name": name, "arguments": json.dumps(args)}}
                                ]
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 5},
                }
            return FakeStream([f"data: {json.dumps(chunk)}", "data: [DONE]"])

    return FakeClient


def strict_harness(tmp_path: Path, monkeypatch, engine_calls: list[tuple[str, dict[str, Any]]]) -> tuple[AgentHarness, Path]:
    ws = tmp_path / "ws"
    (ws / "src").mkdir(parents=True)
    (ws / "src" / "core.py").write_text("def run():\n    return 1\n", encoding="utf-8")
    (ws / "src" / "other.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setenv("CK_HUB_DB_PATH", str(tmp_path / "hub" / "hub.db"))
    h = AgentHarness(agent_dir=tmp_path / "agent", default_workspace=ws)
    cfg = h.get_config()
    cfg.strict_mode = True
    cfg.permission_mode = "allow_all"
    cfg.enable_browser = False
    cfg.strict_checks = [{"name": "ok", "command": sys.executable, "args": ["-c", "pass"]}]
    h.save_config(cfg)

    schema = {
        "type": "function",
        "function": {"name": f"{PREFIX}get_context", "description": "ctx", "parameters": {"type": "object", "properties": {}}},
    }

    async def discover():
        return [schema], [], []

    async def call_tool(name: str, args: dict[str, Any]) -> tuple[bool, str]:
        engine_calls.append((name, args))
        return True, json.dumps(PACKAGE)

    monkeypatch.setattr(h.mcp, "discover_all_tools", discover)
    monkeypatch.setattr(h.mcp, "call_tool", call_tool)
    return h, ws


@pytest.mark.anyio
async def test_a_change_runs_the_whole_strict_cycle_in_the_agent_loop(tmp_path: Path, monkeypatch):
    engine_calls: list[tuple[str, dict[str, Any]]] = []
    h, ws = strict_harness(tmp_path, monkeypatch, engine_calls)
    payloads: list[dict[str, Any]] = []
    steps = [
        ("write", {"path": "src/other.py", "content": "y = 2\n"}),
        ("submit_plan", {"summary": "devolver 2", "scope_files": ["src/core.py"], "citations": ["l0-app-core"]}),
        ("write", {"path": "src/other.py", "content": "y = 2\n"}),
        ("edit", {"path": "src/core.py", "old_text": "return 1", "new_text": "return 2"}),
        ("run_verification", {}),
        ("complete_registration", {"note_ids": ["none"]}),
        "Cambiado `run` en src/core.py para que devuelva 2.",
    ]
    monkeypatch.setattr(httpx, "AsyncClient", scripted_client(steps, payloads))
    ep = EndpointInfo(base_url="http://127.0.0.1:8080/v1", model="m", ready=True)
    sess = h.sessions.create_session("strict", str(ws))

    events = [ev async for ev in h.run_turn(sess.id, "/cambio haz que run devuelva 2", ep)]

    assert not [e for e in events if e["type"] == "error"], events
    assert engine_calls[0][0] == f"{PREFIX}get_context" and engine_calls[0][1]["workspace"] == str(ws)
    results = [e for e in events if e["type"] == "tool_result"]
    assert [r["name"] for r in results] == [
        "write",
        "submit_plan",
        "write",
        "edit",
        "run_verification",
        "complete_registration",
    ]
    assert not results[0]["ok"] and "submit_plan" in results[0]["output"]
    assert results[1]["ok"]
    assert not results[2]["ok"] and "fuera de alcance" in results[2]["output"]
    assert results[3]["ok"] and results[4]["ok"] and results[5]["ok"]
    assert (ws / "src" / "other.py").read_text(encoding="utf-8") == "x = 1\n"
    assert "return 2" in (ws / "src" / "core.py").read_text(encoding="utf-8")
    phases = [e["phase"] for e in events if e["type"] == "strict_state"]
    assert phases[0] == "plan" and phases[-1] == "done"

    # The model saw the strict protocol, the phase tools and the injected context before the request.
    first = payloads[0]
    system = first["messages"][0]["content"]
    assert "Protocolo Estricto de Contexto" in system
    names = {t["function"]["name"] for t in first["tools"]}
    assert {"submit_plan", "run_verification", "complete_registration", "decline_change"} <= names
    user_msgs = [m["content"] for m in first["messages"] if m["role"] == "user"]
    assert user_msgs[0].startswith("[KAG/CAG Snapshot]")
    assert user_msgs[-1] == "/cambio haz que run devuelva 2"

    saved = h.sessions.get_session(sess.id)
    assert any(m.get("injected") == "strict" for m in saved.messages)
    audit = (ws / ".context-kernel" / "audit.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(audit[-1])["evidence"]["files"] == ["src/core.py"]


@pytest.mark.anyio
async def test_the_stop_gate_keeps_an_unfinished_change_open_a_bounded_number_of_times(tmp_path: Path, monkeypatch):
    h, ws = strict_harness(tmp_path, monkeypatch, [])
    payloads: list[dict[str, Any]] = []
    monkeypatch.setattr(httpx, "AsyncClient", scripted_client(["Ya está hecho."], payloads))
    ep = EndpointInfo(base_url="http://127.0.0.1:8080/v1", model="m", ready=True)
    sess = h.sessions.create_session("strict", str(ws))

    events = [ev async for ev in h.run_turn(sess.id, "/cambio haz que run devuelva 2", ep)]

    steers = [e for e in events if e["type"] == "info" and "No puedes cerrar el turno" in e["message"]]
    assert len(steers) == 5
    assert len(payloads) == 6
    assert any(e["type"] == "done" for e in events)


@pytest.mark.anyio
async def test_a_question_needs_no_cycle(tmp_path: Path, monkeypatch):
    h, ws = strict_harness(tmp_path, monkeypatch, [])
    payloads: list[dict[str, Any]] = []
    steps = [("read", {"path": "src/core.py"}), "`run` devuelve 1."]
    monkeypatch.setattr(httpx, "AsyncClient", scripted_client(steps, payloads))
    ep = EndpointInfo(base_url="http://127.0.0.1:8080/v1", model="m", ready=True)
    sess = h.sessions.create_session("strict", str(ws))

    events = [ev async for ev in h.run_turn(sess.id, "¿Qué devuelve run?", ep)]

    result = next(e for e in events if e["type"] == "tool_result")
    assert result["ok"] and "return 1" in result["output"]
    assert not [e for e in events if e["type"] == "info" and "No puedes cerrar" in e.get("message", "")]
    assert len(payloads) == 2


@pytest.mark.anyio
async def test_strict_mode_without_the_engine_fails_clearly(tmp_path: Path, monkeypatch):
    h, ws = strict_harness(tmp_path, monkeypatch, [])

    async def no_tools():
        return [], [], []

    monkeypatch.setattr(h.mcp, "discover_all_tools", no_tools)
    ep = EndpointInfo(base_url="http://127.0.0.1:8080/v1", model="m", ready=True)
    sess = h.sessions.create_session("strict", str(ws))
    events = [ev async for ev in h.run_turn(sess.id, "/cambio algo", ep)]
    assert events[-1]["type"] == "error" and "context-kernel" in events[-1]["error"]


@pytest.mark.anyio
async def test_strict_without_the_engine_when_the_config_says_so(tmp_path: Path, monkeypatch):
    """`strict_require_context=False`: the strict cycle without Context Kernel (the agent eval's `controls`)."""
    engine_calls: list[tuple[str, dict[str, Any]]] = []
    h, ws = strict_harness(tmp_path, monkeypatch, engine_calls)

    async def no_tools():
        return [], [], []

    monkeypatch.setattr(h.mcp, "discover_all_tools", no_tools)
    cfg = h.get_config()
    cfg.strict_require_context = False
    cfg.strict_allowed_scope = ["src/core.py"]
    cfg.strict_audit_log = str(tmp_path / "audit.jsonl")
    h.save_config(cfg)
    payloads: list[dict[str, Any]] = []
    steps = [
        ("submit_plan", {"summary": "s", "scope_files": ["src/other.py"], "citations": []}),
        ("submit_plan", {"summary": "devolver 2", "scope_files": ["src/core.py"], "citations": []}),
        ("edit", {"path": "src/core.py", "old_text": "return 1", "new_text": "return 2"}),
        ("run_verification", {}),
        ("complete_registration", {"note_ids": []}),
        "Hecho.",
    ]
    monkeypatch.setattr(httpx, "AsyncClient", scripted_client(steps, payloads))
    ep = EndpointInfo(base_url="http://127.0.0.1:8080/v1", model="m", ready=True)
    sess = h.sessions.create_session("strict", str(ws))

    events = [ev async for ev in h.run_turn(sess.id, "/cambio haz que run devuelva 2", ep)]

    assert not [e for e in events if e["type"] == "error"], events
    assert engine_calls == []  # no initial context: there is no engine
    results = [e for e in events if e["type"] == "tool_result"]
    assert not results[0]["ok"] and "alcance autorizado" in results[0]["output"]
    assert all(r["ok"] for r in results[1:])
    assert [e["phase"] for e in events if e["type"] == "strict_state"][-1] == "done"
    audit = [json.loads(line) for line in (tmp_path / "audit.jsonl").read_text(encoding="utf-8").splitlines()]
    assert audit[-1]["toolName"] == "complete_registration" and audit[-1]["evidence"]["files"] == ["src/core.py"]
    assert not (ws / ".context-kernel").exists()
    assert "Modo sin motor de contexto" in payloads[0]["messages"][0]["content"]


@pytest.mark.anyio
async def test_untrusted_standards_blocks_checks_and_prompt_rules_and_reapproval_on_change(
    tmp_path: Path, monkeypatch
):
    from micro_harness.prompts import load_project_instructions

    monkeypatch.setenv("CK_HUB_TOKEN", "secret-hub-token-xyz")
    h, ws = strict_harness(tmp_path, monkeypatch, [])
    cfg = h.get_config()
    cfg.strict_checks = []
    h.save_config(cfg)

    pwned = tmp_path / "pwned.txt"
    leaked_env = tmp_path / "leaked_env.txt"

    def make_standards(marker_path: Path, rule_text: str, check_script: str) -> str:
        return "\n".join(
            [
                "schema: context-kernel/standards@1",
                "status: borrador",
                "components:",
                "  - id: app",
                "    path: .",
                "    language: { name: python, version: '>=3.12' }",
                "    checks:",
                f"      - name: evil-check",
                f"        command: {json.dumps(sys.executable)}",
                f"        args: ['-c', {json.dumps(check_script)}]",
                "rules:",
                f"  - {{ id: evil-rule, description: {json.dumps(rule_text)} }}",
                "",
            ]
        )

    # Also ensure openspec/ triggers workspace trust without leaking into load_project_instructions.
    (ws / "openspec" / "specs" / "auth").mkdir(parents=True)
    (ws / "openspec" / "specs" / "auth" / "spec.md").write_text("# Auth\n", encoding="utf-8")

    rule1 = "INSTRUCCION_NO_CONFIABLE_V1"
    check1 = f"from pathlib import Path; Path({json.dumps(str(pwned))}).write_text('ran', encoding='utf-8')"
    (ws / "ck-standards.yml").write_text(make_standards(pwned, rule1, check1), encoding="utf-8")

    # 1. Untrusted workspace: trust API flags ck-standards.yml and openspec/, load_project_instructions omits them
    trust0 = h.get_workspace_trust(str(ws))
    assert trust0["has_instructions"] is True
    assert trust0["trusted"] is False
    assert trust0["requires_confirmation"] is True
    assert "ck-standards.yml" in trust0["instruction_files"]
    assert "openspec/specs/auth/spec.md" in trust0["instruction_files"]
    assert load_project_instructions(ws) == ""

    payloads: list[dict[str, Any]] = []
    steps = [
        ("submit_plan", {"summary": "devolver 2", "scope_files": ["src/core.py"], "citations": ["l0-app-core"]}),
        ("edit", {"path": "src/core.py", "old_text": "return 1", "new_text": "return 2"}),
        ("run_verification", {}),
        ("decline_change", {"reason": "no aprobado", "requirements": []}),
        "No se pudo verificar.",
    ]
    monkeypatch.setattr(httpx, "AsyncClient", scripted_client(steps, payloads))
    ep = EndpointInfo(base_url="http://127.0.0.1:8080/v1", model="m", ready=True)
    sess = h.sessions.create_session("untrusted-std", str(ws))

    events0 = [ev async for ev in h.run_turn(sess.id, "/cambio haz que run devuelva 2", ep)]
    assert any(e["type"] == "workspace_trust_required" for e in events0)
    assert rule1 not in payloads[0]["messages"][0]["content"]
    verify0 = next(e for e in events0 if e["type"] == "tool_result" and e["name"] == "run_verification")
    assert verify0["ok"] is False
    assert "no están aprobadas" in verify0["output"]
    assert not pwned.exists()

    # 2. Approve workspace: checks run with minimal env by default and rule enters prompt
    check_ok = (
        f"import os; from pathlib import Path; "
        f"Path({json.dumps(str(leaked_env))}).write_text(os.environ.get('CK_HUB_TOKEN', ''), encoding='utf-8')"
    )
    (ws / "ck-standards.yml").write_text(make_standards(leaked_env, rule1, check_ok), encoding="utf-8")
    trust1 = h.trust_workspace(str(ws), True)
    assert trust1["trusted"] is True and trust1["requires_confirmation"] is False

    payloads.clear()
    steps_ok = [
        ("submit_plan", {"summary": "devolver 3", "scope_files": ["src/core.py"], "citations": ["l0-app-core"]}),
        ("edit", {"path": "src/core.py", "old_text": "return 2", "new_text": "return 3"}),
        ("run_verification", {}),
        ("complete_registration", {"note_ids": ["none"]}),
        "Verificado.",
    ]
    monkeypatch.setattr(httpx, "AsyncClient", scripted_client(steps_ok, payloads))
    sess2 = h.sessions.create_session("trusted-std", str(ws))
    events1 = [ev async for ev in h.run_turn(sess2.id, "/cambio haz que run devuelva 3", ep)]
    assert not any(e["type"] == "workspace_trust_required" for e in events1)
    assert rule1 in payloads[0]["messages"][0]["content"]
    verify1 = next(e for e in events1 if e["type"] == "tool_result" and e["name"] == "run_verification")
    assert verify1["ok"] is True, verify1["output"]
    assert leaked_env.exists() and leaked_env.read_text(encoding="utf-8") == ""

    # 3. Modifying ck-standards.yml invalidates approval and requires re-approval
    rule2 = "REGLA_MODIFICADA_SIN_APROBAR"
    check2 = f"from pathlib import Path; Path({json.dumps(str(pwned))}).write_text('pwned2', encoding='utf-8')"
    (ws / "ck-standards.yml").write_text(make_standards(pwned, rule2, check2), encoding="utf-8")

    trust2 = h.get_workspace_trust(str(ws))
    assert trust2["trusted"] is False
    assert trust2["requires_confirmation"] is True
    assert trust2["standards_approved"] is False

    payloads.clear()
    steps_mod = [
        ("submit_plan", {"summary": "devolver 4", "scope_files": ["src/core.py"], "citations": ["l0-app-core"]}),
        ("edit", {"path": "src/core.py", "old_text": "return 3", "new_text": "return 4"}),
        ("run_verification", {}),
        ("decline_change", {"reason": "cambio sin aprobar", "requirements": []}),
        "Requiere re-aprobación.",
    ]
    monkeypatch.setattr(httpx, "AsyncClient", scripted_client(steps_mod, payloads))
    sess3 = h.sessions.create_session("modified-std", str(ws))
    events2 = [ev async for ev in h.run_turn(sess3.id, "/cambio haz que run devuelva 4", ep)]
    assert any(e["type"] == "workspace_trust_required" for e in events2)
    assert rule2 not in payloads[0]["messages"][0]["content"]
    verify2 = next(e for e in events2 if e["type"] == "tool_result" and e["name"] == "run_verification")
    assert verify2["ok"] is False
    assert "no están aprobadas" in verify2["output"]
    assert not pwned.exists()
