# How the prompt log works

The [README](../README.md#prompt-log) covers what developers need to do. This page
explains what happens inside the pipeline, for anyone who needs to change it, debug it,
or check whether a log can be trusted.

The pipeline has three parts:

| Part | File | Runs |
| --- | --- | --- |
| Live recording | `.claude/settings.json` hook → `.claude/prompt_log.py hook` | Automatically, on every prompt |
| Redaction | `CLAUDE.md` instructions | When Claude reads a prompt that contains a secret, and before a commit |
| Backfill | `.claude/prompt_log.py backfill` | By hand, once per developer and environment |

```mermaid
flowchart LR
    A[Developer submits prompt] --> B[UserPromptSubmit hook]
    B --> C["prompt_log.py hook<br/>clean + build record"]
    C --> D["prompts/&lt;developer&gt;.jsonl"]
    A --> E[Claude reads prompt]
    E -- contains a secret --> F["Claude replaces it with [REDACTED]<br/>in the latest record"]
    F --> D
    G["~/.claude/projects/&lt;repo&gt;/*.jsonl<br/>(old transcripts)"] --> H[prompt_log.py backfill]
    H --> D
    D --> I[Committed to git with the code]
```

## 1. Live recording

### Trigger

`.claude/settings.json` registers one hook:

```json
"UserPromptSubmit": [{ "hooks": [{ "type": "command",
  "command": "python \"$CLAUDE_PROJECT_DIR/.claude/prompt_log.py\" hook",
  "timeout": 15 }] }]
```

Claude Code runs this command each time a prompt is submitted, before Claude sees the
prompt. It passes a JSON payload on stdin that includes `prompt`, `session_id` and
`cwd`. Because the settings file is committed, every clone gets the hook, but each
developer must accept the project's hooks the first time Claude Code opens the repo.

### What the script does (`run_hook`)

1. **Reads the payload** from stdin.
2. **Cleans the prompt** with `clean()`:
   - Removes context Claude Code adds that the developer did not type:
     `<ide_opened_file>`, `<ide_selection>` and `<system-reminder>` blocks.
   - Drops entries that are not prompts: those starting with `[Request interrupted`,
     `<local-command-`, or `Caveat: The messages below`.
   - Turns slash commands back into what was typed. For example, the
     `<command-name>`/`<command-args>` markup becomes `/review 12`.
   - If nothing is left, nothing is recorded.
3. **Works out the developer**: `$PROMPT_LOG_DEVELOPER`, otherwise `git config
   user.name`, otherwise `unknown`. The name is reduced to `[A-Za-z0-9._-]` to make
   the file name, so `prompts/<developer>.jsonl`.
4. **Reads git state** in the payload's `cwd`: the current branch
   (`git rev-parse --abbrev-ref HEAD`) and the short `HEAD` commit.
5. **Appends one JSON line** to the developer's file (UTF-8, `\n` line endings,
   non-ASCII kept as-is). The file and the `prompts/` folder are created if missing.

### Failure behaviour

The hook must never get in the way of a prompt. Every error inside `run_hook` is
caught, printed to stderr as `prompt_log: could not record prompt: ...`, and the
script exits 0, so the prompt goes ahead and **is simply not logged**. The same
happens if Python is not on `PATH` or the hook takes longer than 15 seconds. Git
commands time out after 10 seconds each and give an empty string on failure, so a
broken git setup leaves `branch` or `commit` empty rather than losing the record.

### What a record means

| Field | Notes |
| --- | --- |
| `timestamp` | UTC, to the second, taken when the hook runs |
| `developer` | See step 3 above |
| `branch` | `HEAD` if the repo was in detached-HEAD state |
| `commit` | `HEAD` **before** Claude acted on the prompt. The code the prompt produced is in a later commit. |
| `session_id` | Matches the Claude Code transcript file name, so a prompt can be traced to its full conversation on the developer's machine |
| `source` | `hook` |
| `prompt` | The cleaned text |

A prompt is logged when it is submitted, so prompts that were later interrupted or
whose changes were thrown away are still in the log.

## 2. Redaction

The hook writes the prompt to disk before Claude sees it, so a secret pasted into a
prompt is always in the log at first. Removing it depends on instructions in
`CLAUDE.md`, which Claude Code loads into every session:

- At the start of each turn, Claude checks the prompt for secrets. If it finds any, it
  first replaces each secret in the most recent record of that developer's log with
  `[REDACTED]`, changing nothing else, then tells the developer to rotate it.
- Before committing, Claude checks staged `prompts/*.jsonl` changes the same way.

This is guidance for the model, not code. No git hook or script enforces it, so it can
miss a secret, and it does nothing for commits made without Claude. Developers should
still check their log before committing.

## 3. Backfill

`python .claude/prompt_log.py backfill [TRANSCRIPT.jsonl ...]` recovers prompts from
sessions that ran before the hook existed, or while it was not working.

### Finding transcripts

With no arguments, it reads every `*.jsonl` in the Claude config directory's
`projects/<repo path>` folder. The config directory is `$CLAUDE_CONFIG_DIR` if set
(the container sets it to `/home/jovyan/.claude-config`), otherwise `~/.claude`. The
folder name is the absolute repo path with every non-alphanumeric character replaced
by `-`, for example `c--Users-name-Group-67` on Windows or `-home-jovyan-work` in the
container. If no folder matches exactly, it tries a case-insensitive match, because
Claude Code and Python can spell the Windows drive letter differently. The host and
the container have separate transcript folders, so backfill must be run in each.

### Picking out the developer's prompts (`prompts_in`)

Each transcript line is a JSON event. A line counts as a prompt if it is either:

- a `user` message from a person (`userType` is `external`), or
- a `queued_command` attachment whose origin is `human`, which is a message typed while
  Claude was still working.

Subagent traffic (`isSidechain`) and text Claude Code injects, such as skill
instructions (`isMeta`), are skipped. Each prompt then goes through the same `clean()`
as the hook, so records from both sources look the same.

### Avoiding duplicates

- **Across transcripts**: forked or resumed sessions repeat earlier prompts with the
  same timestamp, so prompts are de-duplicated by `(timestamp, prompt)`.
- **Against the existing log**: a prompt is skipped if the log already has a record
  with the same `(session_id, prompt)`. This is counted, not just checked, so if
  someone really did send the same prompt twice in one session, both copies survive.

Running backfill again therefore adds nothing new.

### Filling in git state

Transcripts store the branch but not the commit. `commit_at` uses the last commit on
that branch before the prompt's timestamp (`git rev-list -1 --before=<ts> <branch>`).
If the branch no longer exists, it uses the last commit on any branch. This is an
estimate: it does not see uncommitted work, and may be wrong if the branch was
rebased.

### Writing

If there is anything new, backfill reads the existing log, adds the new records, sorts
everything by `timestamp`, and rewrites the file. This is the only step that reorders
the log. New records have `source: "backfill"`. The script prints how many transcripts
it read and how many prompts it added.

## Known limitations

- **Developer name must match across environments.** In the container git has no
  `user.name`, so without `PROMPT_LOG_DEVELOPER` prompts go to `prompts/unknown.jsonl`.
  This happened once and was fixed by hand in commit `b835dac`.
- **Logging can fail without warning.** If hooks were not accepted, or Python is
  missing, nothing is recorded and the only sign is the missing records. Backfill can
  recover them if the transcripts still exist. Claude Code deletes transcripts after
  30 days by default.
- **Redaction is best-effort** (see [Redaction](#2-redaction)).
- **Only Claude Code prompts are recorded.** Claude's replies, tool calls and prompts
  given to other tools are not.
- **Logs are append-only by convention.** Nothing stops a record being edited, so the
  log is evidence of what was asked, not proof.
