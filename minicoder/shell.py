"""Interactive shell — a coder's REPL on top of the tiny LM.

Design goals:

  - Looks like a terminal coding agent (prompt, slash commands,
    highlighted output, persistent history).
  - Zero required deps beyond what the rest of minicoder uses.
    `prompt_toolkit` gives a nicer input (arrow-key history,
    multi-line editing); `pygments` colourises the output. Both are
    optional and the shell degrades cleanly without them.
  - The model stays what it is: a small next-token predictor. The
    shell does not pretend to accept natural-language instructions.
    The `/file` command is how you feed it real context.

Commands:

  /file PATH          seed the next generation from the contents of PATH
  /save PATH          write the last generation to PATH
  /temp N             set sampling temperature (default 0.8)
  /tokens N           set max_new_tokens (default 300)
  /topk N             set top-k (default 40; 0 disables)
  /stop "STR"         add a stop string (repeatable; /stop clears them)
  /seed [STR]         replace the next seed with STR (no model call yet)
  /show               print current settings
  /clear              clear the screen
  /help               show the command list
  /quit               exit
"""

from __future__ import annotations

import os
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from .generate import _sample_with, load_model
from .tokenizer import Tokenizer
from .model import MiniCoder


# ---- optional deps ------------------------------------------------------

try:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.history import FileHistory
    _HAS_PTK = True
except ImportError:
    _HAS_PTK = False

try:
    from pygments import highlight
    from pygments.lexers import PythonLexer, guess_lexer
    from pygments.formatters import TerminalFormatter
    from pygments.util import ClassNotFound
    _HAS_PYGMENTS = True
except ImportError:
    _HAS_PYGMENTS = False


# ---- state --------------------------------------------------------------


@dataclass
class ShellState:
    temperature: float = 0.8
    tokens: int = 300
    top_k: int = 40
    stops: List[str] = field(default_factory=list)
    next_seed: Optional[str] = None
    last_output: str = ""


# ---- helpers ------------------------------------------------------------


def _colour(text: str, code: str) -> str:
    """ANSI colouriser that no-ops when stdout isn't a TTY."""
    if not sys.stdout.isatty():
        return text
    return f"\033[{code}m{text}\033[0m"


def _highlight(text: str) -> str:
    """Syntax-highlight output if pygments is installed, else return as-is."""
    if not _HAS_PYGMENTS or not sys.stdout.isatty():
        return text
    try:
        lexer = guess_lexer(text)
    except ClassNotFound:
        lexer = PythonLexer()
    return highlight(text, lexer, TerminalFormatter())


def _unescape(s: str) -> str:
    return s.replace("\\n", "\n").replace("\\t", "\t").replace("\\r", "\r")


def _history_path() -> Path:
    # Honour XDG on Linux, fall back to the home dir elsewhere.
    base = os.environ.get("XDG_STATE_HOME") or str(Path.home())
    return Path(base) / ".minicoder_history"


# ---- command dispatch ---------------------------------------------------


def _print_help() -> None:
    print(_colour("commands:", "1;36"))
    print("""  /file PATH          seed the next generation from the contents of PATH
  /save PATH          write the last generation to PATH
  /temp N             set sampling temperature
  /tokens N           set max_new_tokens
  /topk N             set top-k (0 disables)
  /stop "STR"         add a stop string (bare /stop clears them)
  /seed [STR]         replace the next seed with STR
  /show               print current settings
  /clear              clear the screen
  /help               show this list
  /quit               exit""")


def _print_show(st: ShellState) -> None:
    print(f"  temperature = {st.temperature}")
    print(f"  tokens      = {st.tokens}")
    print(f"  top_k       = {st.top_k}")
    print(f"  stops       = {st.stops or '(none)'}")
    seed_preview = st.next_seed if st.next_seed is None else (
        st.next_seed[:60] + ("..." if len(st.next_seed) > 60 else "")
    )
    print(f"  next_seed   = {seed_preview!r}")


def _handle_command(line: str, st: ShellState) -> bool:
    """Return True if the line was a slash-command (handled)."""
    if not line.startswith("/"):
        return False
    try:
        parts = shlex.split(line)
    except ValueError as e:
        print(_colour(f"  parse error: {e}", "31"))
        return True
    cmd, *args = parts
    cmd = cmd.lower()
    if cmd in ("/quit", "/exit"):
        raise SystemExit(0)
    if cmd == "/help":
        _print_help(); return True
    if cmd == "/show":
        _print_show(st); return True
    if cmd == "/clear":
        print("\033[2J\033[H", end=""); return True
    if cmd == "/file":
        if not args:
            print(_colour("  usage: /file PATH", "31")); return True
        path = Path(args[0]).expanduser()
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as e:
            print(_colour(f"  cannot read {path}: {e}", "31"))
            return True
        # Prepend the same file marker the corpus uses — gives the
        # model a familiar structural cue that "code goes next".
        st.next_seed = f"\n\n# ===== file: {path.name} =====\n\n{text}"
        print(_colour(f"  loaded {len(text):,} chars from {path}", "32"))
        return True
    if cmd == "/save":
        if not args:
            print(_colour("  usage: /save PATH", "31")); return True
        if not st.last_output:
            print(_colour("  nothing to save yet", "31")); return True
        path = Path(args[0]).expanduser()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(st.last_output, encoding="utf-8")
        except OSError as e:
            print(_colour(f"  cannot write {path}: {e}", "31"))
            return True
        print(_colour(f"  wrote {len(st.last_output):,} chars to {path}", "32"))
        return True
    if cmd == "/temp":
        if not args:
            print(_colour("  usage: /temp N", "31")); return True
        try:
            st.temperature = max(0.01, float(args[0]))
        except ValueError:
            print(_colour("  temperature must be a number", "31"))
        return True
    if cmd == "/tokens":
        if not args:
            print(_colour("  usage: /tokens N", "31")); return True
        try:
            st.tokens = max(1, int(args[0]))
        except ValueError:
            print(_colour("  tokens must be an integer", "31"))
        return True
    if cmd == "/topk":
        if not args:
            print(_colour("  usage: /topk N", "31")); return True
        try:
            v = int(args[0])
        except ValueError:
            print(_colour("  top-k must be an integer", "31")); return True
        st.top_k = v
        return True
    if cmd == "/stop":
        if not args:
            st.stops = []
            print(_colour("  stops cleared", "32"))
        else:
            st.stops.append(_unescape(args[0]))
            print(_colour(f"  stops = {st.stops}", "32"))
        return True
    if cmd == "/seed":
        st.next_seed = _unescape(" ".join(args)) if args else None
        print(_colour("  next seed set" if st.next_seed else "  next seed cleared", "32"))
        return True
    print(_colour(f"  unknown command: {cmd}  (try /help)", "31"))
    return True


# ---- the loop -----------------------------------------------------------


def _read_line(session, prompt: str) -> str:
    """One logical prompt. prompt_toolkit handles multi-line / history
    when available; otherwise fall back to plain input()."""
    if session is not None:
        return session.prompt(prompt)
    return input(prompt)


def run_shell(model_dir: Path, device: str = "cpu") -> int:
    print(_colour("loading model...", "33"))
    model: MiniCoder
    tok: Tokenizer
    model, tok = load_model(model_dir, device=device)
    print(_colour(
        f"minicoder shell — {model.num_parameters():,} params, "
        f"tokenizer={type(tok).__name__}. Type /help.",
        "1;36",
    ))
    if not _HAS_PTK:
        print(_colour(
            "  (install prompt_toolkit for arrow-key history + multi-line)",
            "33",
        ))
    if not _HAS_PYGMENTS:
        print(_colour(
            "  (install pygments for syntax-highlighted output)",
            "33",
        ))

    state = ShellState()
    session = None
    if _HAS_PTK:
        try:
            session = PromptSession(history=FileHistory(str(_history_path())))
        except OSError:
            session = PromptSession()

    while True:
        try:
            line = _read_line(session, ">>> ")
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line.strip():
            continue
        if line.startswith("/"):
            try:
                _handle_command(line, state)
            except SystemExit:
                return 0
            continue

        seed = state.next_seed if state.next_seed is not None else line
        if state.next_seed is not None:
            # The user may have run /file; the typed line becomes a
            # continuation after the file contents, not a replacement.
            if line.strip():
                seed = state.next_seed + "\n" + line
            state.next_seed = None

        try:
            out = _sample_with(
                model, tok, seed,
                max_new_tokens=state.tokens,
                temperature=state.temperature,
                top_k=state.top_k if state.top_k > 0 else None,
                stops=state.stops or None,
                device=device,
            )
        except Exception as e:  # pragma: no cover
            print(_colour(f"  generation failed: {e}", "31"))
            continue
        # Strip the seed echo for display; keep the full text as the
        # saveable last_output so /save produces a complete file.
        tail = out[len(seed):] if out.startswith(seed) else out
        state.last_output = out
        print(_highlight(tail))
