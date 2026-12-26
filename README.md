# intelligraph-mini — superseded

This repository held a local-only cut of the first Intelligraph engine (hybrid keyword + embedding search over
graphify and code-review-graph output, with a bundled 87 MB embedding model).

**Use [Intelligraph](https://github.com/kfireew/Intelligraph) instead.** Its `intelligraph` package is now the
small local tool this repository was meant to be:

- pure Python standard library — no model download, no torch, no `mcp` package, nothing to install besides Python 3.10+
- an MCP server with five tools (`find`, `show`, `usages`, `map`, `trace`), an index that follows the files on
  disk, several repositories behind one server
- the pod, web UI and chat in that repository are optional; the package runs without them

```bash
git clone https://github.com/kfireew/Intelligraph
cd your-project
python /path/to/Intelligraph/run.py init      # builds the index, prints the opencode / Claude Code config
```

or `pip install /path/to/Intelligraph` and then `intelligraph init`.

## Why it was retired

The engine here is a subset of the one Intelligraph shipped before its rewrite. That engine was measured against
the TypeScript compiler's own "find all references" on three open-source repositories
(see `bench/README.md` in Intelligraph):

| | previous engine | rewrite |
|---|---:|---:|
| finds where a symbol is defined | 36–80% | 100% |
| files reported as using a symbol that really do | 5–13% | 91–99% |
| tokens to read one symbol | 1,300–3,400 | 170–320 |

The code in this repository was not benchmarked separately; it shares its search, traversal and impact functions
with the engine that was. The last version of it is the commit before this one.

## License

MIT
