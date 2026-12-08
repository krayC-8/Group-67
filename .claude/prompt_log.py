"""Record every prompt given to Claude Code in prompts/<developer>.jsonl.

Two modes:

    python .claude/prompt_log.py hook
        Run by the UserPromptSubmit hook in .claude/settings.json. Reads the hook
        payload from stdin and appends one record. It never blocks a prompt: any
        error is reported on stderr and the script still exits 0.

    python .claude/prompt_log.py backfill [TRANSCRIPT.jsonl ...]
        One-off import of prompts from earlier Claude Code sessions. With no
        arguments it reads this repo's transcripts from the Claude config dir
        (~/.claude, or $CLAUDE_CONFIG_DIR). Prompts already in the log are skipped,
        so it is safe to run more than once.

Each record is one JSON object per line:
    timestamp   ISO 8601, UTC
    developer   $PROMPT_LOG_DEVELOPER, else `git config user.name`, else "unknown"
    branch      git branch the prompt was given on
    commit      HEAD at that time (backfill: last commit on the branch before it)
    session_id  Claude Code session ID
    source      "hook" or "backfill"
    prompt      the prompt text as submitted
"""

import json
import os
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = REPO_ROOT / "prompts"

# Context Claude Code adds around a prompt, which the developer did not type.
_CONTEXT_TAGS = ("ide_opened_file", "ide_selection", "system-reminder")
_CONTEXT_RE = re.compile(r"<(%s)>.*?</\1>" % "|".join(_CONTEXT_TAGS), re.DOTALL)
_SKIP_PREFIXES = ("[Request interrupted", "<local-command-", "Caveat: The messages below")


def git(*args, cwd=REPO_ROOT):
    """Run a git command and return its output, or "" if it fails.

    Process:
        Runs `git <args>` in `cwd` with a 10 second timeout. If git exits 0, returns
        its stdout with surrounding whitespace removed. Any failure gives "", so a
        missing or broken git leaves a field empty instead of stopping the caller.

    Args:
        *args: Arguments passed to git, e.g. ("rev-parse", "--short", "HEAD").
        cwd: Directory to run git in. Defaults to the repository root.

    Returns:
        The command's stdout string.
    """
    try:
        out = subprocess.run(["git", *args], cwd=cwd, capture_output=True,
                             text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def developer():
    """Return the name of the developer whose log the prompts go to.

    Process:
        Uses $PROMPT_LOG_DEVELOPER if it is set and not empty (the container sets it
        from .env, because git has no user there). Otherwise uses
        `git config user.name`. If neither gives a name, uses "unknown".

    Args:
        None.

    Returns:
        The developer name, never empty. 
        It is not yet safe for use as a file name; see log_path().

    Raises:
        Nothing. git() returns "" on failure.
    """
    name = os.environ.get("PROMPT_LOG_DEVELOPER") or git("config", "user.name")
    return name or "unknown"


def log_path(dev):
    """Return the path of a developer's log file, prompts/<name>.jsonl.

    Process:
        Replaces every run of characters other than letters, digits, ".", "_" and
        "-" with a single "_", then strips leading and trailing "." and "_" so the
        name cannot be hidden or point outside prompts/. If nothing is left, uses
        "unknown". Does not create the file.

    Args:
        dev: Developer name, as returned by developer().

    Returns:
        A pathlib.Path inside LOG_DIR, e.g. prompts/Jane_Doe.jsonl for "Jane Doe".

    Raises:
        TypeError: If `dev` is not a string.
    """
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", dev).strip("._") or "unknown"
    return LOG_DIR / f"{safe}.jsonl"


def clean(text):
    """Strip IDE and system context; return the prompt, or "" if there is none.

    Used by both the hook and backfill, so records from both look the same and
    backfill can recognise prompts the hook already logged.

    Process:
        1. Removes <ide_opened_file>, <ide_selection> and <system-reminder> blocks,
           which Claude Code adds and the developer did not type, then strips
           surrounding whitespace.
        2. Returns "" if what is left starts with "[Request interrupted",
           "<local-command-" or "Caveat: The messages below". These are transcript
           entries Claude Code writes, not prompts.
        3. If the text contains <command-name>, it is a slash command. Returns the
           command and its <command-args> as typed, e.g. "/review 12". Any other
           text in the message is dropped.

    Args:
        text: Raw prompt text from the hook payload or a transcript.

    Returns:
        The cleaned prompt, or "" if nothing the developer typed is left.

    Raises:
        TypeError: If `text` is not a string.
    """
    text = _CONTEXT_RE.sub("", text).strip()
    if text.startswith(_SKIP_PREFIXES):
        return ""
    cmd = re.search(r"<command-name>(.*?)</command-name>", text, re.DOTALL)
    if cmd:  # slash command: keep it as typed, e.g. "/init" or "/review 12"
        args = re.search(r"<command-args>(.*?)</command-args>", text, re.DOTALL)
        text = f"{cmd.group(1).strip()} {args.group(1).strip() if args else ''}".strip()
    return text


def append(path, records):
    """Append records to a JSON Lines file, one JSON object per line.

    Process:
        Creates the parent folder if needed, opens `path` in append mode (creating
        it if missing) and writes each record as one line. The file is UTF-8 with
        "\\n" line endings on every platform, and non-ASCII characters are written
        as-is rather than escaped, so the log stays readable and diffs cleanly.

    Args:
        path: pathlib.Path of the log file.
        records: Iterable of JSON-serialisable dicts, written in order.

    Raises:
        OSError: If the folder or file cannot be created or written.
        TypeError: If a record contains a value json cannot serialise. Records
            before it have already been written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_hook():
    """Record the submitted prompt. Entry point for the UserPromptSubmit hook.

    Process:
        1. Reads the hook payload (JSON) from stdin. Claude Code sends it before
           Claude sees the prompt.
        2. Cleans payload["prompt"] with clean(). Stops without writing if nothing
           is left.
        3. Builds one record: current UTC time to the second, developer, branch and
           short HEAD commit (read in payload["cwd"], else the repository root),
           session ID, source "hook" and the cleaned prompt.
        4. Appends it to the developer's log file.

    Args:
        None. Input comes from stdin: a JSON object with at least "prompt", and
        normally "session_id" and "cwd".

    Raises:
        Nothing. Any Exception (bad JSON, unwritable log, ...) is caught and
        reported on stderr as "prompt_log: could not record prompt: ...", so the
        script exits 0 and the developer's prompt always goes ahead, unlogged.
    """
    try:
        payload = json.load(sys.stdin)
        prompt = clean(payload.get("prompt", ""))
        if not prompt:
            return
        cwd = payload.get("cwd") or REPO_ROOT
        dev = developer()
        append(log_path(dev), [{
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "developer": dev,
            "branch": git("rev-parse", "--abbrev-ref", "HEAD", cwd=cwd),
            "commit": git("rev-parse", "--short", "HEAD", cwd=cwd),
            "session_id": payload.get("session_id", ""),
            "source": "hook",
            "prompt": prompt,
        }])
    except Exception as e:  # never block the developer's prompt
        print(f"prompt_log: could not record prompt: {e}", file=sys.stderr)


# ---------------------------------------------------------------- backfill

def default_transcripts():
    """Find this repository's Claude Code session transcripts.

    Process:
        Claude Code stores one transcript per session in
        <config dir>/projects/<repo path>/<session id>.jsonl, where:
        - <config dir> is $CLAUDE_CONFIG_DIR if set (the container sets it),
          otherwise ~/.claude.
        - <repo path> is the absolute repository path with every character other
          than a letter or digit replaced by "-", e.g. "-home-jovyan-work".
        If that folder does not exist, tries a folder whose name matches ignoring
        case, because Claude Code and Python can spell a Windows drive letter
        differently.

    Args:
        None.

    Returns:
        A sorted list of transcript paths. Empty if the folder is not found.

    Raises:
        RuntimeError: If $CLAUDE_CONFIG_DIR is unset and the home directory cannot
            be determined.
        OSError: If the projects folder exists but cannot be read.
    """
    config = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
    project = re.sub(r"[^A-Za-z0-9]", "-", str(REPO_ROOT))
    folder = config / "projects" / project
    if not folder.is_dir():
        # Drive-letter case can differ between how Claude and Python spell the path.
        matches = [p for p in (config / "projects").glob("*") if p.name.lower() == project.lower()]
        folder = matches[0] if matches else folder
    return sorted(folder.glob("*.jsonl"))


def prompts_in(transcript):
    """Yield (timestamp, session_id, branch, prompt) for each prompt the developer typed.

    Process:
        Reads the transcript line by line; each line is one JSON event. Skips lines
        that are not valid JSON, subagent traffic ("isSidechain") and text Claude
        Code injected, such as skill instructions ("isMeta"). Keeps:
        - "user" events from a person ("userType" is "external", the default).
          Content is either a string or a list of blocks; only "text" blocks are
          used.
        - "attachment" events of type "queued_command" whose origin is "human":
          messages typed while Claude was still working.
        Each text block is cleaned with clean(), and the non-empty results are
        joined with blank lines. Events that leave no text are skipped.

    Args:
        transcript: Path to a Claude Code transcript (.jsonl).

    Yields:
        Tuples of (timestamp, session_id, branch, prompt), all strings, in file
        order. timestamp is ISO 8601 as written in the transcript (e.g. ending in
        "Z"); any missing field is "".

    Raises:
        OSError: If the file cannot be opened (e.g. FileNotFoundError).
        UnicodeDecodeError: If the file is not valid UTF-8.
        KeyError, AttributeError: If an event does not have the structure described
            above, e.g. an "attachment" event without an "attachment" key.
        As this is a generator, errors are raised during iteration, not on the call.
    """
    with open(transcript, encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get("isSidechain") or d.get("isMeta"):
                continue  # subagent traffic and injected skill text
            if d.get("type") == "user" and d.get("userType", "external") == "external":
                content = d.get("message", {}).get("content")
                if isinstance(content, str):
                    blocks = [content]
                else:
                    blocks = [b.get("text", "") for b in content or [] if b.get("type") == "text"]
            elif d.get("type") == "attachment" and d["attachment"].get("type") == "queued_command":
                # A message typed while Claude was still working.
                a = d["attachment"]
                if a.get("origin", {}).get("kind") != "human":
                    continue
                p = a.get("prompt")
                blocks = [p] if isinstance(p, str) else [b.get("text", "") for b in p or []]
            else:
                continue
            prompt = "\n\n".join(t for t in (clean(b) for b in blocks) if t)
            if prompt:
                yield d.get("timestamp", ""), d.get("sessionId", ""), d.get("gitBranch", ""), prompt


def commit_at(branch, timestamp):
    """Estimate the commit a backfilled prompt was given against.

    Transcripts record the branch but not the commit, so backfill has to estimate
    it. The result does not reflect uncommitted work, and can be wrong if the
    branch was rebased or reset after the prompt.

    Process:
        Looks for the last commit before `timestamp` on `branch`
        (`git rev-list -1 --before=<timestamp> <branch>`). If `branch` is empty,
        "HEAD" (detached) or no longer exists, looks across all refs instead.

    Args:
        branch: Branch name from the transcript; may be "" or "HEAD".
        timestamp: Time the prompt was given, in a format git understands
            (ISO 8601, as in the transcript).

    Returns:
        The short hash of that commit, or "" if none was found.

    Raises:
        Nothing. git() returns "" on failure.
    """
    for ref in ([branch] if branch and branch != "HEAD" else []) + ["--all"]:
        sha = git("rev-list", "-1", f"--before={timestamp}", ref)
        if sha:
            return git("rev-parse", "--short", sha)
    return ""


def run_backfill(paths):
    """Import prompts from earlier sessions' transcripts into the developer's log.

    Safe to run more than once: prompts already in the log are not added again.

    Process:
        1. Uses the given transcripts, or default_transcripts() if none are given.
        2. Collects every prompt with prompts_in(). Forked or resumed sessions
           repeat earlier prompts with the same timestamp, so prompts are
           de-duplicated by (timestamp, prompt), keeping the first one found.
        3. Counts the (session_id, prompt) pairs already in the log and skips that
           many matching prompts. Counting rather than only checking means a
           prompt really sent twice in one session is kept twice.
        4. Builds a record for each remaining prompt: timestamp converted to
           "+00:00" form, developer, branch, commit estimated with commit_at(),
           session ID, source "backfill" and the prompt.
        5. If there are new records, merges them with the existing log, sorts all
           records by timestamp (a stable sort, so ties keep their order), deletes
           the file and writes it again. This is the only step that reorders the
           log.
        6. Prints how many transcripts were read and how many prompts were added.

    Args:
        paths: List of transcript paths (strings) from the command line. An empty
            list means use default_transcripts().

    Raises:
        SystemExit: If no transcripts are found.
        json.JSONDecodeError: If a line in the existing log is not valid JSON.
        ValueError: If a transcript timestamp is not valid ISO 8601.
        OSError: If a transcript or the log cannot be read or written. The log is
            deleted before it is written again, so a failure while writing (step
            5) leaves it incomplete; restore it from git.
        Errors from prompts_in() are not caught either.
    """
    dev = developer()
    path = log_path(dev)
    transcripts = [Path(p) for p in paths] or default_transcripts()
    if not transcripts:
        sys.exit("No transcripts found. Pass transcript .jsonl paths explicitly.")

    # Forked or resumed sessions repeat earlier prompts with the same timestamp.
    found = {}
    for t in transcripts:
        for ts, sid, branch, prompt in prompts_in(t):
            found.setdefault((ts, prompt), (ts, sid, branch, prompt))

    # Skip prompts already logged (by the hook or an earlier backfill).
    logged = Counter()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                logged[(r.get("session_id"), r.get("prompt"))] += 1

    new = []
    for ts, sid, branch, prompt in sorted(found.values()):
        if logged[(sid, prompt)]:
            logged[(sid, prompt)] -= 1
            continue
        new.append({
            "timestamp": datetime.fromisoformat(ts.replace("Z", "+00:00"))
                                 .isoformat(timespec="seconds") if ts else "",
            "developer": dev,
            "branch": branch,
            "commit": commit_at(branch, ts),
            "session_id": sid,
            "source": "backfill",
            "prompt": prompt,
        })

    if new:
        existing = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        rows = [json.loads(l) for l in existing if l.strip()] + new
        rows.sort(key=lambda r: r.get("timestamp", ""))
        path.unlink(missing_ok=True)
        append(path, rows)
    print(f"Read {len(transcripts)} transcript(s); added {len(new)} prompt(s) to {path}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "hook":
        run_hook()
    elif mode == "backfill":
        run_backfill(sys.argv[2:])
    else:
        sys.exit(__doc__)
