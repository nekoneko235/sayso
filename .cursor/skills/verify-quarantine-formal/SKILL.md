---
name: verify-quarantine-formal
description: Formally verify sayso quarantine, VoiceLock generation, SQLite checkpoint resume isolation, and verify_voice_lock integrity across exhaustive token equivalence classes and stateful execution orders. Use after modifying src/sayso/agent/quarantine.py, is_punctuation_token in src/sayso/agent/match.py, src/sayso/lock/models.py, or src/sayso/store/checkpointer.py.
---

# Verify Quarantine and VoiceLock Formal Invariants

This skill checks every case within stated bounds against the real `sayso` Python code (`LangGraph` `StateGraph`, `SqliteSaver`, and `verify_voice_lock`). It pairs bounded exhaustive enumeration over token equivalence classes and human decision sequences with a Hypothesis `RuleBasedStateMachine` over interleaved SQLite checkpoint sessions.

## Coverage Record

- **Sync commit:** `1550770a46c16cda98f6141c464b81ca5158c91c`
- **Covered files and symbols:**
  - `src/sayso/agent/quarantine.py`: `build_quarantine_graph`, `start_quarantine`, `resume_quarantine`, `has_pending_interrupt`, `quarantine_origin`, `_pending_indices`, `_decision_surface`, `_locked_token`
  - `src/sayso/agent/match.py`: `is_punctuation_token`
  - `src/sayso/lock/models.py`: `VoiceLock`, `LockedToken`, `verify_voice_lock`, `sha256_file`
  - `src/sayso/store/checkpointer.py`: `open_checkpointer`, `list_checkpoint_threads`

Only advance the **Sync commit** above after confirming that the properties and script in `scripts/verify_quarantine.py` accurately describe the covered code at the new commit.

## Check Whether a Change Touches Verified Code

Run:

```bash
git diff --name-only 1550770a46c16cda98f6141c464b81ca5158c91c..HEAD -- \
  src/sayso/agent/quarantine.py \
  src/sayso/agent/match.py \
  src/sayso/lock/models.py \
  src/sayso/store/checkpointer.py
```

If any of those files changed (or if you are editing them now), run the verification command below. Note that `src/sayso/agent/match.py` also contains candidate fuzzy matching and `rule_spoken`; changes solely to those functions do not affect `is_punctuation_token`, while any edit to `is_punctuation_token` or `_PUNCTUATION_CHARS` directly affects quarantine vs. verify agreement.

## Run the Check

Run one command from the repository root (uses pinned `hypothesis==6.170.36`; `PYTHONPATH` must be unset so Nix Python packages do not shadow the `.venv`):

```bash
env -u PYTHONPATH uv run --with hypothesis==6.170.36 python .cursor/skills/verify-quarantine-formal/scripts/verify_quarantine.py
```

The command prints `[PASS]` or `[FAIL]` with a minimal counterexample for each property:

- **P1 (`quarantine_verify_agreement`):** Every completed `VoiceLock` verifies cleanly (`ok=True`) when the audio file is intact (and with `strict_ignored=True` when no token was ignored).
  - *Baseline finding at sync commit `1550770a46c16cda98f6141c464b81ca5158c91c`:* **FAILS** on `TranscriptToken(written='、', confidence=0.2, spoken=None)` because `_pending_indices` in `src/sayso/agent/quarantine.py` skips tokens via `is_punctuation_token(token)`, whereas `verify_voice_lock` in `src/sayso/lock/models.py` only skips `token.spoken == "_"`. Do not weaken P1 to silence this finding.
- **P2 (`no_low_confidence_auto_pass`):** No non-punctuation token below `confidence_threshold` ever finishes as `auto_passed`.
- **P3 (`token_order_and_non_target_preservation`):** `VoiceLock.tokens` preserves token count, original order, `raw_written`, `confidence`, timestamps, transcript prompt order, and leaves high-confidence, threshold-equal, `confidence=None`, and punctuation tokens `auto_passed` and unmodified.
- **P4 (`decision_semantics_and_transcript`):** `keep`, `replace`, and `ignore` decisions map accurately to `human_confirmed`, `human_overridden`, and `ignored`, and `locked_transcript` equals the concatenation of `VoiceLock.tokens[].written`.
- **P5 (`sqlite_lifecycle_and_thread_isolation`):** Interleaving `start_quarantine` (`transcribe` or `lock` origin), `resume_quarantine` across reopened `open_checkpointer` SQLite connections, reuse of existing `thread_id`s, and rejected resumes on non-interrupted threads preserves thread isolation, pending state, and `origin_command`.
- **P6 (`verify_audio_and_strict_integrity`):** `verify_voice_lock` rejects missing audio (`audio_missing`), any 1-byte audio mutation (`audio_hash_mismatch`), injected low-confidence `auto_passed` tokens (`unresolved_low_confidence`), and `ignored` tokens under `strict_ignored=True`.

## Triage Failures: Real Bug vs. Modeling Error

1. **Read the counterexample line** printed under the failing property. It lists the exact token sequence `(written, conf, spoken)`, `decisions`, or stateful violation in code terms.
2. **Real bug:** A change broke one of P1–P6 under the current contract (for example, changing `< threshold` to `<= threshold`, altering prompt ordering, dropping tokens on resume, or skipping hash verification). Fix the product code and rerun until only intended findings (or all passes, once P1 is fixed) remain.
3. **Intended contract change (modeling error):** You intentionally changed the specification (for example, changing the punctuation rule, adding a new `QuarantineStatus`, or changing how `locked_transcript` is joined). Update the corresponding expectation or archetype in `scripts/verify_quarantine.py` to match the new contract, rerun the script, inspect `git diff`, and update **Sync commit** in this file after committing.

## Verified Scope and Assumptions

- **Bounded exhaustive check (P1–P4):** Exhaustively checks all sequences of length 1–3 from 6 token equivalence classes (high-confidence, low-confidence, threshold-equal, `confidence=None`, punctuation with `spoken="_"`, punctuation with `spoken=None`) and all $3^k$ (`keep`/`replace`/`ignore`) decision combinations (584 total executions at `confidence_threshold=0.65`).
- **Stateful check (P5):** Hypothesis `RuleBasedStateMachine` runs 30 derandomized examples × up to 12 interleaved `start_thread` / `resume_thread` steps across 3 thread IDs on a real SQLite checkpoint file.
- **Integrity check (P6):** Runs 50 Hypothesis random binary payloads (1–256 bytes) with single-byte XOR mutations plus targeted `unresolved_low_confidence` and `strict_ignored` checks.
- **Out of scope:** local term extraction and rule readings, AmiVoice STT parsing/WebSocket transport, and CLI argument/TUI wiring in `src/sayso/cli/app.py` (use `.cursor/skills/verify-sayso/SKILL.md` and `pytest` for those).
