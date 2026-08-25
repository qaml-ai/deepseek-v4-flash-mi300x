"""Failing fixture for Codex /v1/responses exec and MCP DSML recovery.

Production serving uses a dual adapter: ``--reasoning-parser deepseek_v4``
with ``skip_tool_parsing=True``, then ``--tool-call-parser deepseek_v4`` on
the remaining text. Current main recovers a bare invoke from CONTENT only.
A thinking request that omits ``</think>`` and the outer ``tool_calls``
wrapper leaves ``exec`` / MCP invokes in REASONING (or leaks raw DSML) and
never forms a Responses function_call with name + JSON args.

These tests load the production overlays with a text-only lexer so they
run without vLLM or a GPU. They must fail on current main and pass only
after the narrow recovery change.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import sys
import types
import unittest
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PATCHES = ROOT / "patches"


class EventType(Enum):
    TEXT_CHUNK = auto()
    REASONING_START = auto()
    REASONING_CHUNK = auto()
    REASONING_END = auto()
    TOOL_CALL_START = auto()
    TOOL_NAME = auto()
    ARG_VALUE_CHUNK = auto()
    TOOL_CALL_END = auto()


@dataclass(slots=True)
class SemanticEvent:
    type: EventType
    value: str = ""
    tool_index: int = -1


CONTENT_TERMINAL = "__CONTENT__"
DROP_TERMINAL = "__DROP__"


@dataclass(slots=True)
class TerminalDef:
    name: str
    pattern: re.Pattern[str]
    is_literal: bool = False
    literal: str = ""


@dataclass(slots=True)
class LexToken:
    terminal: str
    value: str


class LexerShape:
    def __init__(self, terminals: list[TerminalDef]) -> None:
        self.terminals = sorted(
            terminals,
            key=lambda t: (not t.is_literal, -len(t.literal or t.pattern.pattern)),
        )
        literal_strings = [(t.literal, t.name) for t in self.terminals if t.is_literal]
        self.literal_strings = literal_strings
        self.max_literal_len = max((len(lit) for lit, _ in literal_strings), default=0)
        self.literal_first_chars = frozenset(lit[0] for lit, _ in literal_strings if lit)
        self.has_only_literals = all(t.is_literal for t in terminals)
        prefix_set: set[str] = set()
        for lit, _ in literal_strings:
            for i in range(1, len(lit)):
                prefix_set.add(lit[:i])
        self.prefix_set = frozenset(prefix_set)
        by_first: dict[str, list[tuple[str, str]]] = {}
        for lit, name in literal_strings:
            if lit:
                by_first.setdefault(lit[0], []).append((lit, name))
        self.literals_by_first = by_first


class IncrementalLexer:
    def __init__(
        self,
        terminals: list[TerminalDef] | LexerShape,
        content_terminal: str = CONTENT_TERMINAL,
    ) -> None:
        shape = terminals if isinstance(terminals, LexerShape) else LexerShape(terminals)
        self._shape = shape
        self.terminals = shape.terminals
        self.content_terminal = content_terminal
        self.buffer = ""
        self._literal_strings = shape.literal_strings
        self._max_literal_len = shape.max_literal_len
        self._literal_first_chars = shape.literal_first_chars
        self._has_only_literals = shape.has_only_literals
        self._prefix_set = shape.prefix_set
        self._literals_by_first = shape.literals_by_first

    def reset(self) -> None:
        self.buffer = ""

    def feed(self, text: str) -> list[LexToken]:
        if not self.buffer and self._has_only_literals and self._literal_first_chars:
            if all(ch not in self._literal_first_chars for ch in text):
                return [LexToken(self.content_terminal, text)]
        self.buffer += text
        return self._drain()

    def flush(self) -> list[LexToken]:
        tokens: list[LexToken] = []
        if self.buffer:
            tokens.extend(self._drain(final=True))
        if self.buffer:
            tokens.append(LexToken(self.content_terminal, self.buffer))
            self.buffer = ""
        return tokens

    def _drain(self, *, final: bool = False) -> list[LexToken]:
        tokens: list[LexToken] = []
        while self.buffer:
            if self._has_only_literals and self._literal_first_chars:
                if all(ch not in self._literal_first_chars for ch in self.buffer):
                    tokens.append(LexToken(self.content_terminal, self.buffer))
                    self.buffer = ""
                    break
            best_match: tuple[str, str, int] | None = None
            first = self.buffer[0]
            for lit, name in self._literals_by_first.get(first, ()):
                if self.buffer.startswith(lit) and (
                    best_match is None or len(lit) > best_match[2]
                ):
                    best_match = (name, lit, len(lit))
            if self.buffer in self._prefix_set and not final:
                if best_match is not None:
                    longer = any(
                        len(lit) > best_match[2] and lit.startswith(self.buffer)
                        for lit, _ in self._literals_by_first.get(first, ())
                    )
                    if not longer:
                        tokens.append(LexToken(best_match[0], best_match[1]))
                        self.buffer = self.buffer[best_match[2] :]
                        continue
                    break
                break
            if best_match is not None:
                tokens.append(LexToken(best_match[0], best_match[1]))
                self.buffer = self.buffer[best_match[2] :]
            else:
                content_end = self._find_content_boundary()
                if content_end > 0:
                    tokens.append(
                        LexToken(self.content_terminal, self.buffer[:content_end])
                    )
                    self.buffer = self.buffer[content_end:]
                else:
                    tokens.append(LexToken(self.content_terminal, self.buffer[0]))
                    self.buffer = self.buffer[1:]
        return tokens

    def _find_content_boundary(self) -> int:
        buf = self.buffer
        n = len(buf)
        for i in range(1, n):
            if buf[i] not in self._literal_first_chars:
                continue
            remaining = n - i
            for lit, _ in self._literal_strings:
                check_len = min(remaining, len(lit))
                if buf[i : i + check_len] == lit[:check_len]:
                    return i
        return n


def terminals_from_literals(literals: dict[str, str]) -> list[TerminalDef]:
    return [
        TerminalDef(
            name=name,
            pattern=re.compile(re.escape(lit)),
            is_literal=True,
            literal=lit,
        )
        for name, lit in literals.items()
    ]


@dataclass(slots=True)
class TextChunk:
    text: str


@dataclass(slots=True)
class PreLexedTerminal:
    terminal: str
    token_id: int
    text: str


LexerInput = TextChunk | PreLexedTerminal


class TokenIDScanner:
    def __init__(self, token_id_to_terminal, tokenizer) -> None:
        self.token_id_to_terminal = token_id_to_terminal
        self.tokenizer = tokenizer
        self._deferred_terminals: list[PreLexedTerminal] = []

    def reset(self) -> None:
        self._deferred_terminals.clear()

    def scan(self, delta_text: str, delta_token_ids) -> list[LexerInput]:
        return [TextChunk(delta_text)] if delta_text else []

    def flush_pending(self) -> list[LexerInput]:
        return []


def _load_overlay(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _install_parser_stubs() -> None:
    if "vllm.parser.engine.streaming_parser_engine" in sys.modules:
        return

    events = types.ModuleType("vllm.parser.engine.events")
    events.EventType = EventType
    events.SemanticEvent = SemanticEvent

    lexer = types.ModuleType("vllm.parser.engine.incremental_lexer")
    lexer.CONTENT_TERMINAL = CONTENT_TERMINAL
    lexer.IncrementalLexer = IncrementalLexer
    lexer.LexerShape = LexerShape
    lexer.LexToken = LexToken
    lexer.TerminalDef = TerminalDef
    lexer.terminals_from_literals = terminals_from_literals

    scanner = types.ModuleType("vllm.parser.engine.token_id_scanner")
    scanner.DROP_TERMINAL = DROP_TERMINAL
    scanner.LexerInput = LexerInput
    scanner.PreLexedTerminal = PreLexedTerminal
    scanner.TextChunk = TextChunk
    scanner.TokenIDScanner = TokenIDScanner

    for name in (
        "vllm",
        "vllm.parser",
        "vllm.parser.engine",
        "vllm.parser.deepseek_v4",
        "vllm.tool_parsers",
        "vllm.tokenizers",
        "vllm.tool_parsers.abstract_tool_parser",
    ):
        sys.modules.setdefault(name, types.ModuleType(name))

    sys.modules["vllm.parser.engine.events"] = events
    sys.modules["vllm.parser.engine.incremental_lexer"] = lexer
    sys.modules["vllm.parser.engine.token_id_scanner"] = scanner
    sys.modules.setdefault("regex", re)

    config_mod = _load_overlay(
        "vllm.parser.engine.parser_engine_config",
        PATCHES / "parser-engine-config.dsml-orphan.py",
    )
    sys.modules["vllm.parser.engine.parser_engine_config"] = config_mod

    engine_mod = _load_overlay(
        "vllm.parser.engine.streaming_parser_engine",
        PATCHES / "streaming-parser-engine.dsml-orphan.py",
    )
    sys.modules["vllm.parser.engine.streaming_parser_engine"] = engine_mod

    parser_engine = types.ModuleType("vllm.parser.engine.parser_engine")

    class ParserEngineStub:
        def __init__(
            self,
            tokenizer,
            tools=None,
            *,
            parser_engine_config,
            **kwargs,
        ) -> None:
            self.model_tokenizer = tokenizer
            self._tools = tools
            self._tool_slots = []
            self.parser_engine_config = parser_engine_config

    parser_engine.ParserEngine = ParserEngineStub
    sys.modules["vllm.parser.engine.parser_engine"] = parser_engine

    utils = types.ModuleType("vllm.tool_parsers.utils")
    utils.find_tool_properties = lambda *args, **kwargs: {}
    sys.modules["vllm.tool_parsers.utils"] = utils

    _load_overlay(
        "vllm.parser.deepseek_v4",
        PATCHES / "parser-deepseek-v4.dsml-orphan.py",
    )


_install_parser_stubs()

from vllm.parser.deepseek_v4 import (  # noqa: E402
    DSML_INVOKE_END,
    DSML_INVOKE_NAME_END,
    DSML_INVOKE_PREFIX,
    DSML_THINK_END,
    DSML_TOOL_END,
    DSML_TOOL_START,
    _dsml_arg_converter,
    deepseek_v4_config,
)
from vllm.parser.engine.parser_engine_config import ParserState  # noqa: E402
from vllm.parser.engine.streaming_parser_engine import (  # noqa: E402
    StreamingParserEngine,
)


_DSML = "｜DSML｜"
_PARAM_CLOSE = f"</{_DSML}parameter>"
_EXEC_CMD = "ls -la /tmp"
_MCP_QUERY = "list open files"


def _param(name: str, is_str: str, value: str) -> str:
    return (
        f'<{_DSML}parameter name="{name}" string="{is_str}">'
        f"{value}{_PARAM_CLOSE}"
    )


def _invoke(name: str, *params: tuple[str, str, str]) -> str:
    body = "\n".join(_param(n, s, v) for n, s, v in params)
    return (
        f"{DSML_INVOKE_PREFIX}{name}{DSML_INVOKE_NAME_END}\n"
        f"{body}\n"
        f"{DSML_INVOKE_END}"
    )


def _wrapped(*invokes: str) -> str:
    return DSML_TOOL_START + "\n".join(invokes) + DSML_TOOL_END


def _make_engine(
    *,
    thinking: bool = True,
    allowed: frozenset[str] | None = frozenset({"exec"}),
    suppress: bool = False,
    skip_tool_parsing: bool = False,
) -> StreamingParserEngine:
    engine = StreamingParserEngine(deepseek_v4_config(thinking=thinking), tokenizer=None)
    engine.allowed_tool_names = allowed
    engine.suppress_tool_calls = suppress
    engine.skip_tool_parsing = skip_tool_parsing
    return engine


def _event_types(events: list[SemanticEvent]) -> list[EventType]:
    return [event.type for event in events]


def _joined(events: list[SemanticEvent], event_type: EventType) -> str:
    return "".join(event.value for event in events if event.type == event_type)


def _tool_names(events: list[SemanticEvent]) -> list[str]:
    names: dict[int, list[str]] = {}
    for event in events:
        if event.type == EventType.TOOL_NAME:
            names.setdefault(event.tool_index, []).append(event.value)
    return ["".join(parts) for _, parts in sorted(names.items())]


def _json_args(events: list[SemanticEvent]) -> list[dict]:
    args: dict[int, list[str]] = {}
    for event in events:
        if event.type == EventType.ARG_VALUE_CHUNK:
            args.setdefault(event.tool_index, []).append(event.value)
    parsed: list[dict] = []
    for _, parts in sorted(args.items()):
        raw = "".join(parts)
        value = json.loads(_dsml_arg_converter(raw, False))
        if not isinstance(value, dict):
            raise AssertionError(f"expected JSON object args, got {value!r}")
        parsed.append(value)
    return parsed


def _assert_committed_call(
    events: list[SemanticEvent],
    *,
    name: str,
    args: dict,
) -> None:
    types = _event_types(events)
    if EventType.TOOL_CALL_START not in types:
        raise AssertionError(
            "expected a structured tool call; raw DSML stayed in "
            f"reasoning={_joined(events, EventType.REASONING_CHUNK)!r} "
            f"content={_joined(events, EventType.TEXT_CHUNK)!r}"
        )
    self_names = _tool_names(events)
    if self_names != [name]:
        raise AssertionError(f"expected tool name {[name]}, got {self_names}")
    parsed = _json_args(events)
    if parsed != [args]:
        raise AssertionError(f"expected JSON args {[args]}, got {parsed}")
    visible = _joined(events, EventType.TEXT_CHUNK)
    if DSML_INVOKE_PREFIX in visible:
        raise AssertionError(
            "raw DSML_INVOKE_PREFIX leaked into visible TEXT_CHUNK after "
            f"a committed call: {visible!r}"
        )


def _dual_adapter_parse(
    text: str,
    *,
    allowed: frozenset[str] | None,
) -> tuple[list[SemanticEvent], list[SemanticEvent]]:
    """Match production: reasoning adapter, then tool parser on remaining text."""
    reasoning_engine = _make_engine(
        thinking=True,
        allowed=allowed,
        skip_tool_parsing=True,
    )
    reasoning_events = reasoning_engine.parse_complete(text)
    remaining = _joined(reasoning_events, EventType.TEXT_CHUNK)
    tool_engine = _make_engine(thinking=False, allowed=allowed)
    tool_events = tool_engine.parse_complete(remaining) if remaining else []
    return reasoning_events, tool_events


def _load_collect_tool_names():
    tree = ast.parse((PATCHES / "tool-parser-utils.dsml-orphan.py").read_text())
    wanted = {
        "_NAMESPACE_TOOL_SEPARATOR",
        "flat_namespace_tool_name",
        "_mcp_tool_entries",
        "iter_response_function_tool_info",
        "_is_function_tool",
        "_extract_tool_info",
        "collect_tool_names",
        "find_tool_name",
    }
    body = [
        node
        for node in tree.body
        if getattr(node, "name", None) in wanted
        or (
            isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id in wanted
                for target in node.targets
            )
        )
    ]
    namespace = {
        "Any": object,
        "FunctionTool": type("FunctionTool", (), {}),
        "NamespaceTool": type("NamespaceTool", (), {}),
        "ChatCompletionToolsParam": type("ChatCompletionToolsParam", (), {}),
        "ResponsesTool": object,
    }
    exec(
        compile(ast.Module(body=body, type_ignores=[]), str(PATCHES), "exec"),
        namespace,
    )
    return namespace


class _McpTool:
    def __init__(
        self,
        allowed_tools,
        *,
        server_label: str = "codex",
        name: str | None = None,
    ) -> None:
        self.type = "mcp"
        self.server_label = server_label
        self.allowed_tools = allowed_tools
        if name is not None:
            self.name = name


class DualAdapterExecOrphanFixtureTests(unittest.TestCase):
    """Exact failing fixture: thinking on, no </think>, no wrapper, dual adapter."""

    def test_exec_orphan_in_reasoning_dual_adapter_forms_named_call(self) -> None:
        invoke = _invoke("exec", ("cmd", "true", _EXEC_CMD))
        text = "Need to inspect the workspace before editing.\n" + invoke

        _reasoning_events, tool_events = _dual_adapter_parse(
            text,
            allowed=frozenset({"exec"}),
        )

        _assert_committed_call(tool_events, name="exec", args={"cmd": _EXEC_CMD})

    def test_mcp_orphan_in_reasoning_dual_adapter_forms_named_call(self) -> None:
        invoke = _invoke("search_docs", ("query", "true", _MCP_QUERY))
        text = "Looking up the MCP tool next.\n" + invoke
        names = _load_collect_tool_names()["collect_tool_names"](
            [_McpTool(["search_docs"])]
        )

        _reasoning_events, tool_events = _dual_adapter_parse(text, allowed=names or None)

        _assert_committed_call(
            tool_events,
            name="search_docs",
            args={"query": _MCP_QUERY},
        )


class ExecOrphanSkipToolParsingTests(unittest.TestCase):
    def test_exec_orphan_recovers_when_skip_tool_parsing_is_off(self) -> None:
        invoke = _invoke("exec", ("cmd", "true", _EXEC_CMD))
        events = _make_engine(skip_tool_parsing=False).parse_complete(
            "Checking files.\n" + invoke
        )
        _assert_committed_call(events, name="exec", args={"cmd": _EXEC_CMD})
        self.assertIn("Checking files.", _joined(events, EventType.REASONING_CHUNK))
        self.assertNotIn(DSML_INVOKE_PREFIX, _joined(events, EventType.REASONING_CHUNK))

    def test_exec_orphan_is_promoted_as_one_raw_block_when_skipping_tools(self) -> None:
        invoke = _invoke("exec", ("cmd", "true", _EXEC_CMD))
        events = _make_engine(skip_tool_parsing=True).parse_complete(
            "Checking files.\n" + invoke
        )

        self.assertNotIn(EventType.TOOL_CALL_START, _event_types(events))
        self.assertIn(EventType.REASONING_END, _event_types(events))
        self.assertEqual(_joined(events, EventType.TEXT_CHUNK), invoke)
        self.assertIn("Checking files.", _joined(events, EventType.REASONING_CHUNK))
        self.assertNotIn(DSML_INVOKE_PREFIX, _joined(events, EventType.REASONING_CHUNK))


class McpDeclaredNameTests(unittest.TestCase):
    def test_collect_tool_names_includes_responses_mcp_allowed_tools(self) -> None:
        helpers = _load_collect_tool_names()
        names = helpers["collect_tool_names"]([_McpTool(["search_docs", "exec"])])
        self.assertEqual(names, frozenset({"search_docs", "exec"}))

    def test_iter_response_function_tool_info_includes_mcp_names(self) -> None:
        helpers = _load_collect_tool_names()
        info = helpers["iter_response_function_tool_info"](_McpTool(["search_docs"]))
        self.assertEqual([name for name, _params in info], ["search_docs"])

    def test_mcp_names_are_collected_when_chat_style_function_tools_are_absent(
        self,
    ) -> None:
        helpers = _load_collect_tool_names()
        function_tool = helpers["FunctionTool"]()
        function_tool.name = "unused_fn"
        function_tool.parameters = {}
        names = helpers["collect_tool_names"](
            [_McpTool(["search_docs"]), function_tool]
        )
        self.assertIn("search_docs", names)
        self.assertIn("unused_fn", names)

    def test_content_recovery_is_not_skipped_for_mcp_only_tools(self) -> None:
        helpers = _load_collect_tool_names()
        names = helpers["collect_tool_names"]([_McpTool(["search_docs"])]) or None
        invoke = _invoke("search_docs", ("query", "true", _MCP_QUERY))
        text = "Done thinking." + DSML_THINK_END + "\n" + invoke

        events = _make_engine(allowed=names).parse_complete(text)
        _assert_committed_call(events, name="search_docs", args={"query": _MCP_QUERY})


class TruncatedAndRejectedCandidateTests(unittest.TestCase):
    def test_truncated_exec_invoke_does_not_become_empty_structured_call(self) -> None:
        raw = DSML_INVOKE_PREFIX + "exec" + DSML_INVOKE_NAME_END
        events = _make_engine().parse_complete("Still deciding.\n" + raw)

        self.assertNotIn(EventType.TOOL_CALL_START, _event_types(events))
        self.assertEqual(_tool_names(events), [])
        self.assertEqual(_json_args(events), [])
        reasoning = _joined(events, EventType.REASONING_CHUNK)
        self.assertIn("Still deciding.", reasoning)
        self.assertIn(raw, reasoning)
        self.assertEqual(_joined(events, EventType.TEXT_CHUNK), "")

    def test_truncated_exec_stays_in_reasoning_when_skip_tool_parsing(self) -> None:
        raw = DSML_INVOKE_PREFIX + "exec" + DSML_INVOKE_NAME_END
        events = _make_engine(skip_tool_parsing=True).parse_complete(raw)

        self.assertNotIn(EventType.TOOL_CALL_START, _event_types(events))
        self.assertEqual(_joined(events, EventType.TEXT_CHUNK), "")
        self.assertIn(raw, _joined(events, EventType.REASONING_CHUNK))

    def test_undeclared_orphan_stays_in_reasoning(self) -> None:
        invoke = _invoke("not_a_real_tool", ("cmd", "true", "rm -rf /"))
        events = _make_engine().parse_complete(invoke)

        self.assertNotIn(EventType.TOOL_CALL_START, _event_types(events))
        self.assertIn(invoke, _joined(events, EventType.REASONING_CHUNK))

    def test_tool_choice_none_keeps_exec_orphan_as_reasoning(self) -> None:
        invoke = _invoke("exec", ("cmd", "true", _EXEC_CMD))
        events = _make_engine(suppress=True).parse_complete(invoke)

        self.assertNotIn(EventType.TOOL_CALL_START, _event_types(events))
        self.assertIn(invoke, _joined(events, EventType.REASONING_CHUNK))
        self.assertEqual(_joined(events, EventType.TEXT_CHUNK), "")


class WrappedToolCallsUnchangedTests(unittest.TestCase):
    def test_wrapped_tool_calls_after_think_end_still_parse(self) -> None:
        invoke = _invoke("exec", ("cmd", "true", _EXEC_CMD))
        text = "Done reasoning." + DSML_THINK_END + "\n" + _wrapped(invoke)
        events = _make_engine().parse_complete(text)

        _assert_committed_call(events, name="exec", args={"cmd": _EXEC_CMD})
        self.assertIn("Done reasoning.", _joined(events, EventType.REASONING_CHUNK))
        self.assertNotIn(DSML_TOOL_START, _joined(events, EventType.REASONING_CHUNK))

    def test_wrapped_tool_calls_from_open_reasoning_still_use_tool_start(self) -> None:
        invoke = _invoke("exec", ("cmd", "true", _EXEC_CMD))
        text = "Let me run a command.\n" + _wrapped(invoke)
        events = _make_engine().parse_complete(text)

        _assert_committed_call(events, name="exec", args={"cmd": _EXEC_CMD})
        self.assertIn("Let me run a command.", _joined(events, EventType.REASONING_CHUNK))
        self.assertNotIn(DSML_TOOL_START, _joined(events, EventType.REASONING_CHUNK))


class ReasoningInvokeTransitionPresenceTests(unittest.TestCase):
    def test_reasoning_invoke_prefix_is_a_provisional_recovery_edge(self) -> None:
        config = deepseek_v4_config(thinking=True)
        self.assertIn((ParserState.REASONING, "INVOKE_PREFIX"), config.transitions)
        reasoning = config.transitions[(ParserState.REASONING, "INVOKE_PREFIX")]
        self.assertEqual(reasoning.next_state, ParserState.TOOL_NAME)
        self.assertEqual(
            reasoning.events,
            (EventType.REASONING_END, EventType.TOOL_CALL_START),
        )
        self.assertTrue(
            getattr(reasoning, "provisional_tool_call", False)
            or getattr(reasoning, "validate_tool_name", False)
        )


if __name__ == "__main__":
    unittest.main()
