# Project instructions for Claude Code

## Prompt log

Every prompt given to Claude Code in this repo is recorded in `prompts/<developer>.jsonl`
by the `UserPromptSubmit` hook (`.claude/prompt_log.py`). The logs are committed to git
for traceability, so they must never contain secrets.

At the start of every turn, check the developer's prompt for secrets: API keys, tokens,
passwords, private keys, credentials, connection strings, or the contents of `.env`.
If it contains any:

1. Before doing anything else, edit the most recent record in that developer's
   `prompts/<developer>.jsonl` and replace each secret value with `[REDACTED]`. Change
   nothing else in the record, and leave the rest of the file untouched.
2. Tell the developer what you redacted, and that a secret shared in a prompt should
   be treated as exposed and rotated.
3. Do not repeat the secret in your replies, in files, or in commit messages.

Before committing, check any staged `prompts/*.jsonl` changes for secrets the same way.

Do not otherwise edit, reorder or delete prompt log records.
