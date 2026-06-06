# Posting & Submission Instructions

## Part 1 — Post Q1, Q2, Q3 to LessWrong

### Prerequisites
- LessWrong account logged in at lesswrong.com
- GitHub repo is public: https://github.com/dmiruke-ai/pattern-eval-system

---

### Step 1 — Post Q1

**File:** `Q1_LESSWRONG_DRAFT.md`
**Title:** `Where Does Retrieved Pattern Context Enter the Residual Stream? A Mech-Interp Sprint on Pythia-160m`

1. Open `Q1_LESSWRONG_DRAFT.md`. Copy everything from the `#` H1 title (line 9) through end of file. Do **not** copy the HTML comment header (lines 1–7).
2. Go to lesswrong.com → **New Post**.
3. Paste the copied text into the body editor.
4. Set title: `Where Does Retrieved Pattern Context Enter the Residual Stream? A Mech-Interp Sprint on Pythia-160m`
5. Tags to add: `Interpretability`, `Mechanistic Interpretability`, `Alignment`, `AI Safety` (add any that match; LW tag suggestions will appear as you type).
6. Set **Crosspost to Alignment Forum**: yes (toggle in post settings).
7. **Do not publish yet** — click **Save Draft**.
8. Open the saved draft. Copy the draft URL from your browser. It will look like `https://www.lesswrong.com/posts/XXXXXXXX/where-does-retrieved...`
9. **Publish Q1.** Copy the final published URL (format: `https://www.lesswrong.com/posts/XXXXXXXX/...`).

---

### Step 2 — Post Q2

**File:** `Q2_LESSWRONG_DRAFT.md`
**Title:** `Can You Read "Did the Model Use Its Context?" From a Single Layer? A Probing + Steering Sprint`

> Post Q2 **after** Q1 is published (Q2 body references Q1 as a companion post).

1. Open `Q2_LESSWRONG_DRAFT.md`. Copy everything from the `#` H1 title (line 9) through end of file. Skip lines 1–7.
2. Go to lesswrong.com → **New Post**.
3. Paste; set title as above.
4. Same tags as Q1.
5. Crosspost to Alignment Forum: yes.
6. **Publish Q2.** Copy the final published URL.

---

### Step 3 — Fill placeholders in Q3, then post Q3

**File:** `Q3_LESSWRONG_DRAFT.md`
**Placeholders to replace:**
- Line 25: `PLACEHOLDER_Q1_LW_URL` → Q1 published URL
- Line 227: `PLACEHOLDER_Q2_LW_URL` → Q2 published URL

**Command to apply (replace URLs inline):**

```bash
# From repo root — substitute your actual URLs
Q1_URL="https://www.lesswrong.com/posts/XXXXXXXX/where-does-retrieved..."
Q2_URL="https://www.lesswrong.com/posts/YYYYYYYY/can-you-read..."

sed -i "s|PLACEHOLDER_Q1_LW_URL|${Q1_URL}|g" Q3_LESSWRONG_DRAFT.md
sed -i "s|PLACEHOLDER_Q2_LW_URL|${Q2_URL}|g" Q3_LESSWRONG_DRAFT.md
```

Or ask Claude Code to do it: paste both URLs into the chat with:
> "Fill Q3 placeholders: Q1 URL = <url>, Q2 URL = <url>"

**Then post Q3:**

**Title:** `Does Chain-of-Thought Reasoning Actually Drive the Answer? A Faithfulness Sprint on Pythia-160m`

1. Copy from the `#` H1 title through end of `Q3_LESSWRONG_DRAFT.md`.
2. New Post → paste → set title → same tags → crosspost Alignment Forum → Publish.
3. Save the Q3 URL.

**Commit the updated Q3 draft:**

```bash
git add Q3_LESSWRONG_DRAFT.md
git commit -m "Fill Q3 LW placeholder URLs with published post links"
bash scripts/code-push.sh dmiruke-ai/pattern-eval-system
```

---

### LessWrong Series (optional but recommended)

After all three are posted, create a **Sequence** on LessWrong to link them as a series:

1. Go to your profile → **New Sequence**.
2. Title: `Mechanistic Interpretability Sprint: RAG, Probing, and CoT Faithfulness on Pythia-160m`
3. Add Q1, Q2, Q3 posts in order.
4. Copy the Sequence URL — include it in the fellowship application.

---

## Part 2 — Submit the Fellowship Application

### What you need before submitting

| Item | Status | Where to get it |
|------|--------|-----------------|
| GitHub repo URL | Ready | `https://github.com/dmiruke-ai/pattern-eval-system` |
| Q1 LessWrong URL | After Step 1 above | Published post URL |
| Q2 LessWrong URL | After Step 2 above | Published post URL |
| Q3 LessWrong URL | After Step 3 above | Published post URL |
| HuggingFace token | **Regenerate** — old one was exposed 2026-05-30 | huggingface.co/settings/tokens |
| HuggingFace Space URL | If you created one | huggingface.co/spaces/mirdattamir/... |

### Regenerate HF token (do this first)

1. Go to https://huggingface.co/settings/tokens
2. Find the old token (created before 2026-05-30) → **Revoke** it.
3. Create a new token → **Write** permission → copy and store securely (do NOT paste into any repo file).

### Fellowship application checklist

1. Go to the Anthropic Fellows Program application page.
2. Fill in:
   - **Research summary**: use the unified narrative from `ANTHROPIC_FELLOWSHIP_RESEARCH_PLAN_2.md` (§ "The picture that emerges").
     > "Three mech-interp questions on a RAG-based design system: (Q1) where retrieved context enters the residual stream — localised to L0/P2, scale-invariant; (Q2) whether a linear probe can read grounding from a single layer — AUC=1.000 at L3, causally asymmetric steering; (Q3) whether CoT faithfully drives the answer — 100% direct/CoT agreement, CoT is post-hoc confabulation."
   - **GitHub URL**: `https://github.com/dmiruke-ai/pattern-eval-system`
   - **LessWrong / writing samples**: paste Q1, Q2, Q3 LW URLs
   - **HuggingFace Space** (if applicable): your Space URL

3. For the research statement, the key framing from `ANTHROPIC_FELLOWSHIP_RESEARCH_PLAN_2.md`:
   - Lead with the causal, mechanistic result (not the infrastructure).
   - The three questions form a closed loop: *where* context enters (Q1) → *whether* it's linearly readable and steerable (Q2) → *whether* CoT reflects or confabulates that internal state (Q3).
   - The deflationary findings (L0/P2, post-hoc CoT) are more interesting to alignment reviewers than positive results would be — state them directly.
   - The three forward proposals (L3 hallucination monitor, commitment-point shift under RLHF, interpretability observability stack) are in §"Research Proposal" of the same file.

4. Submit.

---

### Post-submission

After submitting, update `project_state.md` memory and commit a final session log:

```bash
# Add final session log
SESSION_LOG_TEMPLATE="SESSION_LOG_$(date +%Y-%m-%d).md"
# (or ask Claude Code: "save the session")

git add SESSION_LOG_*.md
git commit -m "Save session log $(date +%Y-%m-%d)"
bash scripts/code-push.sh dmiruke-ai/pattern-eval-system
```
