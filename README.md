# minicoder

A tiny character-level transformer that generates Python-shaped code.
No OpenAI, no Hugging Face hub, no network. Everything trains and
runs on your own machine.

Honest about what it is: a ~1–3M-parameter model learns Python's
syntax (keywords, indentation, bracket matching, variable naming)
from a corpus you assemble. It produces continuations that read like
Python and sometimes do something sensible. It does **not** solve
problems — no model this small can. Think "autocomplete that
hallucinates in-style" rather than Copilot.

Useful as: a hands-on way to understand transformers end to end —
tokenizer, embedding, attention, training loop, sampling.

## Install

```bash
python -m venv .venv
. .venv/bin/activate              # .\.venv\Scripts\Activate.ps1 on Windows
pip install -e .
```

PyTorch is the only dependency.

## Use it

```bash
# 1. Build a training corpus from your local Python standard library.
#    No internet required; walks the stdlib on this machine.
minicoder build-corpus --out data/corpus.txt

# 2. Train a small model. Default config: ~1M parameters, 3000 steps.
#    On a modern CPU this takes 30–60 minutes; on a GPU, a few minutes.
minicoder train --corpus data/corpus.txt --out runs/stdlib

# 3. Generate code continuing from a prompt.
minicoder generate --model runs/stdlib --prompt "def fibonacci("
minicoder generate --model runs/stdlib --prompt "class Stack:\n" --tokens 300
```

The model saves two checkpoints: `model.pt` (best validation loss)
and `model_final.pt` (end of training).

## What you can tune

```bash
minicoder train --corpus data/corpus.txt --out runs/bigger \
  --n-layer 6 --n-head 6 --n-embed 192 --block-size 256 \
  --max-iters 6000 --batch-size 64
```

Doubling `n-embed` / `n-head` / `n-layer` roughly 8×'s training time.
`block-size` is the context window — longer means the model sees
more code at once but attention is O(n²).

## Different corpus

The stdlib is a decent default. Any text file works:

```bash
# Train on a single library's source
find /path/to/repo -name "*.py" -exec cat {} + > data/my_corpus.txt
minicoder train --corpus data/my_corpus.txt --out runs/mine
```

## What it looks like after training

After a few thousand steps on ~5 MB of Python, a prompt of `def ` is
likely to produce something like:

```python
def _resolve(self, path, context=None):
    if context is None:
        context = self._context
    for name in path:
        context = context.get(name)
        if context is None:
            return None
    return context
```

Structurally correct, often syntactically valid, sometimes
semantically plausible. Occasionally it emits a half-finished bracket
or a variable it never defined. That's the honest ceiling.

## Interactive shell

A coder's REPL on top of the trained model:

```bash
pip install -e .[shell]      # optional: nicer input + syntax highlight
minicoder shell --model runs/latest
```

Commands at the prompt:

- `/file PATH` — seed the next generation from the contents of PATH
- `/save PATH` — write the last generation to PATH
- `/temp N`, `/tokens N`, `/topk N` — live sampling knobs
- `/stop "STR"` — add a stop string (repeat; bare `/stop` clears)
- `/seed [STR]` — replace the next seed
- `/show`, `/clear`, `/help`, `/quit`

The shell is a terminal interface, not an agent. The model continues
code you give it; it does not interpret natural-language commands.
Treat it like a code completion engine with a familiar surface.

## Safety notes

minicoder trains and runs locally — no network calls, no external
APIs, no `eval`. A few things are still worth knowing:

- **Generated text is not trusted code.** The model emits whatever
  its corpus looked like, statistically remixed. Read it before you
  run it. Don't pipe `minicoder generate` output into `python`,
  `sh`, or an interpreter.
- **Checkpoints from strangers.** Only load `model.pt` /
  `tokenizer.json` files you produced or trust. `torch.load` is
  invoked with `weights_only=True`, and configs / tokenizer vocab
  are bound-checked on load, but a crafted archive remains an
  untrusted input.
- **Corpus source.** `build-corpus --src DIR` walks a directory you
  point it at. Symlinks that escape the root are skipped and single
  files larger than 8 MiB are ignored.

## License

MIT. See [`LICENSE`](LICENSE).
