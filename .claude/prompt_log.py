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
    try:
        out = subprocess.run(["git", *args], cwd=cwd, capture_output=True,
                             text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def developer():
    name = os.environ.get("PROMPT_LOG_DEVELOPER") or git("config", "user.name")
    return name or "unknown"


def log_path(dev):
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", dev).strip("._") or "unknown"
    return LOG_DIR / f"{safe}.jsonl"


def clean(text):
    """Strip IDE and system context; return the prompt, or "" if there is none."""
    text = _CONTEXT_RE.sub("", text).strip()
    if text.startswith(_SKIP_PREFIXES):
        return ""
    cmd = re.search(r"<command-name>(.*?)</command-name>", text, re.DOTALL)
    if cmd:  # slash command: keep it as typed, e.g. "/init" or "/review 12"
        args = re.search(r"<command-args>(.*?)</command-args>", text, re.DOTALL)
        text = f"{cmd.group(1).strip()} {args.group(1).strip() if args else ''}".strip()
    return text


def append(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_hook():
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
    config = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
    project = re.sub(r"[^A-Za-z0-9]", "-", str(REPO_ROOT))
    folder = config / "projects" / project
    if not folder.is_dir():
        # Drive-letter case can differ between how Claude and Python spell the path.
        matches = [p for p in (config / "projects").glob("*") if p.name.lower() == project.lower()]
        folder = matches[0] if matches else folder
    return sorted(folder.glob("*.jsonl"))


def prompts_in(transcript):
    """Yield (timestamp, session_id, branch, prompt) for each prompt the developer typed."""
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
    for ref in ([branch] if branch and branch != "HEAD" else []) + ["--all"]:
        sha = git("rev-list", "-1", f"--before={timestamp}", ref)
        if sha:
            return git("rev-parse", "--short", sha)
    return ""


def run_backfill(paths):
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
