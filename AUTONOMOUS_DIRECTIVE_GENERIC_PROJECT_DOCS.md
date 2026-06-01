# Autonomous Execution Directive — Generic Project Documentation
#
# REUSABLE: drop this file into any repo and run it unchanged.
# It discovers the project structure first, then writes documentation
# based on what it actually finds — no hardcoded names or paths.

**Date created**: 2026-05-31
**Output**: `docs/PROJECT_DOCUMENTATION.md`
**Reusable**: yes — works on any Python, JavaScript/TypeScript, or mixed repo.

---

## What "done" means

1. `docs/PROJECT_DOCUMENTATION.md` exists and contains all 7 sections.
2. Every code citation was verified against actual file contents —
   no invented class or function names.
3. Every ASCII diagram renders in a monospace font.
4. `git diff --stat HEAD` shows only `docs/PROJECT_DOCUMENTATION.md` added.

---

## Phase 1 — Discovery (run ALL of these before writing a single line)

Discovery produces a mental model of the project. Do not skip steps or
combine them. Record the answers — you will use them in Phase 2.

### Step 1.1 — Language and entry points

```bash
# What languages are present?
find . -name "*.py" -o -name "*.ts" -o -name "*.js" -o -name "*.go" -o -name "*.rs" \
  | grep -v node_modules | grep -v ".venv" | grep -v dist \
  | sed 's/.*\.//' | sort | uniq -c | sort -rn | head -10

# What are the likely entry points? (main files, CLI scripts, servers)
find . -name "main.py" -o -name "app.py" -o -name "server.py" -o -name "index.ts" \
  -o -name "index.js" -o -name "cli.py" -o -name "run*.py" \
  | grep -v node_modules | grep -v ".venv"

# Is there a package.json / pyproject.toml / Cargo.toml / go.mod?
ls pyproject.toml setup.py setup.cfg package.json Cargo.toml go.mod 2>/dev/null
```

Record: primary language, secondary languages, entry point files.

### Step 1.2 — Directory structure and packages

```bash
# Top-level directory tree (2 levels deep, no hidden dirs, no venvs)
find . -maxdepth 2 -type d \
  | grep -v "^\./\." \
  | grep -v node_modules | grep -v ".venv" | grep -v __pycache__ \
  | grep -v ".git" | grep -v dist | grep -v build \
  | sort
```

Record: package/module names and their apparent purpose from the name alone.

### Step 1.3 — Class and function inventory per package

For each top-level directory that contains source files, run:

```bash
# Python: extract classes and public functions
python3 -c "
import ast, os, sys

target = sys.argv[1] if len(sys.argv) > 1 else '.'
for root, dirs, files in os.walk(target):
    dirs[:] = [d for d in dirs
               if not d.startswith('.')
               and d not in ('__pycache__','node_modules','dist','build')
               and '.venv' not in d]
    for f in sorted(files):
        if not f.endswith('.py'): continue
        path = os.path.join(root, f)
        try:
            tree = ast.parse(open(path).read())
        except:
            continue
        classes = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
        fns = [n.name for n in ast.walk(tree)
               if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
               and not n.name.startswith('_')]
        mod_doc = ast.get_docstring(tree)
        if classes or fns:
            print(f'{path}')
            if classes: print(f'  classes: {classes}')
            if fns:     print(f'  funcs:   {fns[:6]}{\" ...\" if len(fns)>6 else \"\"}')
            if mod_doc: print(f'  docstring: {mod_doc[:80]}')
" .
```

For JavaScript/TypeScript repos, use instead:
```bash
grep -r "^export\s\(class\|function\|const\|interface\|type\)" \
  --include="*.ts" --include="*.js" -l \
  | grep -v node_modules | grep -v dist \
  | head -30
```

Record: which directories contain the core domain logic vs utilities vs tests
vs config vs scripts.

### Step 1.4 — Import graph (what depends on what)

```bash
# Find the most-imported internal modules
grep -r "^from \.\|^import \." --include="*.py" -h \
  | grep -v ".venv" | grep -v __pycache__ \
  | sed 's/from \.\([a-z_]*\).*/\1/' \
  | sed 's/import \.\([a-z_]*\).*/\1/' \
  | sort | uniq -c | sort -rn | head -20

# For absolute imports, find which internal packages are imported most
grep -r "^from \|^import " --include="*.py" -h \
  | grep -v ".venv" | grep -v __pycache__ \
  | awk '{print $2}' | cut -d'.' -f1 \
  | sort | uniq -c | sort -rn | head -20
```

Record: which packages are at the top of the dependency graph (imported by many)
and which are at the bottom (import many others = orchestrators).

### Step 1.5 — Entry point inspection

Read the 1-3 most likely entry point files identified in Step 1.1.
For each, answer:
- What does `main()` / the top-level code do?
- What classes/modules does it instantiate or call?
- What is the primary data flow? (input → transform → output)

### Step 1.6 — Test inventory

```bash
find . -name "test_*.py" -o -name "*_test.py" -o -name "*.spec.ts" \
  | grep -v ".venv" | grep -v node_modules | sort
```

For each test file, read its first 20 lines to understand what component it covers.

### Step 1.7 — Configuration and environment

```bash
# Config files
find . -name "*.yaml" -o -name "*.yml" -o -name "*.toml" -o -name "*.env.example" \
  | grep -v ".venv" | grep -v node_modules | grep -v ".git"

# README
ls README.md readme.md README.rst README.txt 2>/dev/null
```

Read any README and the primary config file. Record:
- What external services or models does this project depend on?
- What environment variables or config keys are required?
- What is the deployment target (CLI tool, web server, library, notebook)?

### Step 1.8 — Synthesise before writing

Before starting Phase 2, answer these questions from your discovery:

1. **What is this project?** (one sentence)
2. **What is the primary pipeline or data flow?** (A → B → C)
3. **What are the 3-6 core components?** (by directory or class cluster)
4. **What is the entry point a user or developer would call first?**
5. **What are the key data structures that flow between components?**
6. **What are the main external dependencies?**
7. **How is the project tested?**

Write these answers down explicitly before Phase 2. They will anchor every
section of the documentation.

---

## Phase 2 — Write `docs/PROJECT_DOCUMENTATION.md`

Use the answers from Phase 1. Write sections in order. Read source files
before writing any section that cites them — do not rely on memory.

---

### Section 1 — Project Overview

**Title**: `# <Project Name>`

Content:
- One paragraph: what the project does, for whom, and what problem it solves.
  Derive this from the README, entry points, and module docstrings.
- The deployment target (CLI / web API / library / data pipeline / etc.)
- Primary language and key external dependencies (≤5 lines)

Then an ASCII diagram of the **top-level pipeline** discovered in Step 1.5.
Use this template and fill in the actual components:

```
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│   Input / Entry  │────▶│  Core Transform  │────▶│  Output / Sink   │
│  (file/class)    │     │  (file/class)    │     │  (file/class)    │
└──────────────────┘     └──────────────────┘     └──────────────────┘
```

Expand to as many stages as the actual pipeline has. Label each box with
the file and class/function that implements that stage.

---

### Section 2 — Package / Module Map

**Title**: `## Package Map`

A table: one row per top-level package or directory.

| Package / Directory | Role (one sentence) | Key files |
|---------------------|---------------------|-----------|
| `name/` | what it does | `file1.py`, `file2.py` |

Then an ASCII import dependency diagram. Draw arrows from importers to
imported (A → B means A imports B). Only include internal packages —
skip stdlib and third-party. Derive this from Step 1.4.

```
orchestrator/          ← imports everything below
 ├── domain_a/
 ├── domain_b/
 │    └── shared/      ← imported by both domain_a and domain_b
 └── utils/
```

---

### Section 3 — Core Data Structures

**Title**: `## Core Data Structures`

For each key dataclass / interface / schema / model found in Step 1.3:
- Where it is defined (`file.py · ClassName`)
- Its key fields (3-6 fields, with types if available)
- Which layer produces it and which layer consumes it

Use ASCII boxes:

```
file.py
┌──────────────────────────────────────────┐
│  ClassName                               │
│  ──────────────────────────────────────  │
│  field_a: type   ← brief note if needed  │
│  field_b: type                           │
│  field_c: type                           │
└──────────────────┬───────────────────────┘
                   │ consumed by
                   ▼
             OtherClass
```

Only include data structures that cross component boundaries. Internal
implementation details don't belong here.

---

### Section 4 — Feature-to-Code Map

**Title**: `## Feature-to-Code Map`

This is the core of the document. For every named feature or capability
of the system, state exactly which file, class, and method implements it.

**Format for each entry:**

```
### Feature Name
`path/to/file.py · ClassName.method_name()`
Calls into: `other/file.py · OtherClass.method()` (if it delegates)
One sentence describing what this code does.
```

**How to decide what counts as a "feature":**
- Any capability a user or developer would ask about ("how does X work?")
- Any integration point with an external system
- Any non-trivial algorithm or transformation
- Any configuration-driven behaviour

**Minimum coverage**: every public class and every public method that is
not a simple getter/setter must appear somewhere in Section 4 — either
as its own entry, or as a "Calls into" citation inside another entry.

Group features by component (use `###` subsections matching the packages
from Section 2).

---

### Section 5 — Data Flow: End-to-End Example

**Title**: `## Data Flow: End-to-End Example`

Pick the single most representative use case — the "golden path" through
the system. Walk through it step by step:

```
1. <What the caller does>
   └── file.py · ClassName.method()

2. <What happens next>
   └── file.py · ClassName.method()
       returns: ExampleType(field=value, ...)

3. <Next stage>
   └── ...
```

Show the actual data type at each boundary, with a realistic example value.
This section should make it possible to trace any bug back to the responsible
component without reading the code.

---

### Section 6 — Configuration Reference

**Title**: `## Configuration`

For every config file or environment variable discovered in Step 1.7:
- File path and format
- Key settings and what they control
- Which code reads them (`file.py · ClassName` or function name)
- Default values if known

---

### Section 7 — Running the Project

**Title**: `## Running the Project`

Every runnable entry point, discovered from Step 1.1 and Step 1.5:

```bash
# Setup
<install command>

# Primary entry point
<command>

# Other entry points
<command>   # what this does

# Tests
<test command>
```

Include any required environment variables or config setup before the
first command can run.

---

## Writing standards

- Every code citation uses the format: `path/to/file.py · ClassName.method()`
- ASCII diagrams use box-drawing characters (┌ ─ ┐ │ └ ┘ ├ ┤ ▼ ▶) or
  plain ASCII (+-->, |, ---) — be consistent within the document
- Maximum 4 sentences of prose per sub-section — this is a reference, not a tutorial
- Do not invent: if a feature's implementation is unclear after reading the
  source, write `[source: see file.py]` rather than guessing
- Do not copy docstrings verbatim — synthesise into reference format
- If a class/function name changes between discovery and writing, use
  the name from the source file, not the directive

---

## Verification (run after writing)

```bash
# 1. Confirm the file exists and has reasonable size
wc -l docs/PROJECT_DOCUMENTATION.md

# 2. Spot-check: pick 5 code citations from Section 4 and verify each exists
grep -n "def method_name\|class ClassName" path/to/file.py

# 3. Check no placeholder text was left in
grep -n "TODO\|PLACEHOLDER\|TBD\|\[source:" docs/PROJECT_DOCUMENTATION.md
```

Fix any `[source: see file.py]` placeholders found in step 3 by reading
the relevant file and filling in the actual citation.

---

## Commit

```bash
mkdir -p docs
git add docs/PROJECT_DOCUMENTATION.md
git commit -m "Add project-wide documentation with architecture diagrams and feature-to-code map

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

## Stop conditions

- If the repo has no Python/JS/TS source files: stop and report what
  languages were found; the discovery commands may need adapting.
- If Step 1.8 cannot produce a coherent one-sentence project description
  after reading the README and entry points: write what was found and flag
  the ambiguity rather than inventing a purpose.
- If the repo is a monorepo with >5 top-level packages: limit Section 4
  to the 3-5 most central packages and note which were omitted.
