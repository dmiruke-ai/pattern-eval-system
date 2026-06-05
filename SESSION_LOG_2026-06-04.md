# Session Log — 2026-06-04

## GitHub account sync

Confirmed both repos in sync at `fd0353f`:
- `mirdattamir/pattern-eval-system` — archived; accessible when gh switched to mirdattamir
- `dmiruke-ai/pattern-eval-system` — primary active account

Updated `~/bin/code-push.sh`: detects `pattern-eval-system` repo name and pushes to
both accounts automatically (mirdattamir: unarchive→push→archive; dmiruke-ai: direct push).

## MATS GitHub Pages site

Created `dmiruke-ai/dmiruke-ai.github.io` — live at https://dmiruke-ai.github.io

Initial version: dark-theme HTML with inline transformer architecture diagram,
7 research figures (Q1 heatmap, control, scale, logit lens; Q2 probe/CBI/steer; Q3
faithfulness/truncation), full Q1/Q2/Q3 sections.

Final version: replaced `index.html` with `README.md` in badge+table format matching
`dmiruke.github.io` style — 4 badges, Q1/Q2/Q3 findings tables, unified narrative
table, artefacts section.

## PDF fixes

Two issues in `scripts/generate_report_pdf.py`:

1. **GitHub URL**: `github.com/mirdattamir/pattern-eval-system` → `github.com/dmiruke-ai/pattern-eval-system`
   (lines 74 and 188)

2. **Text wrap formula**: `int(w / (fs * 0.006))` → `int((w * FIG_W) / (fs * 0.013))`
   — `w` is a figure fraction (0.44), not inches; the old formula gave wrap_w=8 chars,
   creating the narrow two-column text on the overview page. Fixed to ~41 chars per column.

`RESEARCH_REPORT.pdf` regenerated. Both fixes committed and pushed to both accounts.

## MATS policy research

Confirmed: LLMs may not be used to write application text (monitored, may disqualify).
Prior codebase and research findings are fine. Application statement + LW posts must be
in user's own voice.

## LW draft voice review

Q1 voice notes:
- Strong: "I would have made that claim a month ago. The control did real work." (§4)
- Strong: "Less catchy than the original 'L0/P2 is everything' version, but truer." (§8)
- Needs: one personal sentence in §1 connecting to actual motivation
- Needs: §8 expand on what Gärdenfors-background person expected vs found
- Sprint labels in headers (1A/1A.5/1B) are mechanical — consider softening

Q3 known issue: line 227 display text still says `mirdattamir` (URL is correct).

## Still pending

1. User writes application statement (human-written, MATS policy)
2. User revises MY-VIEWS.md personal paragraph (5 specific edits suggested)
3. Review + post Q1 on LessWrong
4. Review + post Q2 on LessWrong
5. Fill Q3 placeholders (give Claude both LW URLs) → post Q3
6. Regenerate HF token (huggingface.co/settings/tokens)
7. Submit fellowship application

## Commits this session

- `fd0353f` — Fix PDF GitHub URL + text wrap formula in generate_report_pdf.py
