"""
check_secrets.py -- the last gate before the public push (hackathon checklist item 9:
"No API keys or licensed raw data committed").

It looks at the files that WOULD be committed (the same list git uses, so the project .gitignore
is applied) and fails if it finds any of these. A file is read twice when it has to be: as it is on the disk, and as it was
staged (git add), because a commit takes the staged text, also of a file that was cleaned or deleted afterwards. Text in UTF-16
(what > writes in Windows PowerShell) is read like any other text. Older commits are NOT read: a key that was committed once is
still in the history, whatever this check says.

  1. a secret in the text of a file
       - a Databento key ("db-" plus a long token), an OpenSky clientSecret, a bearer token,
         a private key block, a GitHub / AWS / Slack / Google / OpenAI-style key, a JSON web token,
       - the exact key strings stored in the local files .env, credentials.json and
         "import databento as db.py" (compared WITHOUT ever printing them), or in the
         environment variable DATABENTO_API_KEY;
  2. a forbidden file: a credential file, anything under data/, results/, docs/ or notes/, a data file
       (.csv, .pdf, .parquet, .xls, .zip, ...), an image, a build output, a handoff bundle;
  3. a file outside the owner's rule of 2026-10-04 (last block of .gitignore): the public repo holds all code
       (src, cpp, tests, the scripts of sandbox), the README and the pictures in screenshots/, nothing else;
  4. a file bigger than 50 MB (GitHub refuses 100 MB; we keep a wide margin);
  5. a text file that carries more than 100 rows of time-stamped numbers (a price table pasted
       into code or documentation would be licensed market data in disguise);
  6. a personal mail address (Gmail, Outlook, Yahoo, ...), for example inside a User-Agent line.
     A local Windows user path (C:\\Users\\<name>) in a document is only a WARNING: it is printed but does not fail the check.

It prints ONLY file names and a short rule name, never the matched text. Exit code 0 = clean,
1 = at least one finding, 2 = the check itself could not run (for example git is missing).

Run from the project root:
    python -m src.check_secrets            # scan the commit set
    python -m src.check_secrets --list     # only print the commit set
    python -m src.check_secrets --files a.py b.txt    # scan exactly these files (used by the tests)
"""
from __future__ import annotations

import argparse
import fnmatch
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
MAX_FILE_MB = 50                      # no committed file may be bigger than this
EMBEDDED_ROWS_LIMIT = 100             # more time-stamped numeric rows than this in one text file = a data table

# --------------------------------------------------------------------------------------------------
# 1. secrets that look like secrets (patterns). Each pattern is checked against the bytes of a file.
#    The pattern text is written so that it can never match its own source line.
# --------------------------------------------------------------------------------------------------
SECRET_PATTERNS = [
    ("databento-key", rb"\bdb-[A-Za-z0-9]{20,}"),
    ("opensky-client-secret", rb"""client_?[Ss]ecret["']?\s*[:=]\s*["'][A-Za-z0-9._\-]{16,}["']"""),
    ("bearer-token", rb"\bBearer\s+[A-Za-z0-9\-._~+/]{24,}={0,2}"),
    ("private-key-block", rb"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    ("github-token", rb"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}|\bgithub_pat_[A-Za-z0-9_]{30,}"),
    ("aws-access-key", rb"\bAKIA[0-9A-Z]{16}\b"),
    ("slack-token", rb"\bxox[baprs]-[A-Za-z0-9\-]{10,}"),
    ("google-api-key", rb"\bAIza[0-9A-Za-z\-_]{35}"),
    ("openai-style-key", rb"\bsk-[A-Za-z0-9_\-]{32,}"),
    ("json-web-token", rb"\beyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}"),
    # NAME = "value" with a name that contains api key, app key, secret, token or password anywhere (WEBULL_APP_SECRET, appKey):
    # plain and typed assignments, keyword arguments, JSON and dict entries, os.environ["NAME"] = "value"
    ("assigned-secret", rb"""(?i)(?:(?:api|app|access)[_-]?key|secret|token|passwd|password)[A-Za-z0-9_\-]{0,40}(?:["']\s*\]?|\[\])?"""
                        rb"""\s*(?::\s*[A-Za-z]{1,20}\s*)?[:=,]\s*["'][A-Za-z0-9/+_\-=]{24,}["']"""),
    # the same without quotes, as in a .env file or a shell script: capital letters, and a value with letters and digits
    ("assigned-secret", rb"(?m)^[ \t]*(?:export |set |\$env:)?[A-Z0-9_]*(?:API_?KEY|APP_?KEY|ACCESS_?KEY|SECRET|TOKEN|PASSWD|PASSWORD)[A-Z0-9_]*"
                        rb"[ \t]*=[ \t]*(?=\S*\d)(?=\S*[A-Za-z])[A-Za-z0-9/+_\-=]{24,}[ \t]*\r?$"),
]
COMPILED_PATTERNS = [(name, re.compile(rx)) for name, rx in SECRET_PATTERNS]

# --------------------------------------------------------------------------------------------------
# 1b. private details that must not be published although they are not keys
#     (a personal mail address in a User-Agent line is the typical case; a local Windows user path is only a warning)
# --------------------------------------------------------------------------------------------------
PRIVACY_PATTERNS = [
    ("personal-email-address", rb"(?i)[A-Za-z0-9._%+\-]+@(?:gmail\.com|googlemail\.com|outlook\.com|hotmail\.com|live\.com|msn\.com|yahoo\.com|ymail\.com"
                              rb"|icloud\.com|me\.com|aol\.com|proton\.me|protonmail\.com|qq\.com|163\.com|126\.com|gmx\.com|gmx\.net|zoho\.com)\b"),
]
WARNING_PATTERNS = [
    ("local-user-path", rb"(?i)\b[A-Za-z]:[\\/]{1,2}Users[\\/]{1,2}(?!you\b|user\b|username\b|name\b|<)[A-Za-z0-9._\-]{2,}"),
]
COMPILED_PRIVACY = [(name, re.compile(rx)) for name, rx in PRIVACY_PATTERNS]
COMPILED_WARNINGS = [(name, re.compile(rx)) for name, rx in WARNING_PATTERNS]

# local files that hold the owner's real keys; their values are compared with every committed file
SECRET_SOURCE_FILES = [".env", "credentials.json", "import databento as db.py"]
SECRET_ENV_VARS = ["DATABENTO_API_KEY", "OPENSKY_CLIENT_SECRET", "WEBULL_APP_KEY", "WEBULL_APP_SECRET", "WEBULL_ID", "WEBULL_ACCOUNT_ID"]
PLAIN_SETTINGS = {"WEBULL_ENV", "WEBULL_REGION", "WEBULL_ACCOUNT_TYPE"}      # lines of .env with an ordinary word as value
MIN_SECRET_LENGTH = 8                 # shorter values (like "true" or "1") are not treated as keys

# --------------------------------------------------------------------------------------------------
# 2. forbidden paths and file types (decisions D45, D49, D50)
# --------------------------------------------------------------------------------------------------
# file names (any folder). Matched with fnmatch against the last part of the path, lower case.
FORBIDDEN_NAMES = [
    ".env", ".env.*", "credentials*.json", "secrets.*", "*.secret", "import databento as db.py",
    "*.key", "*.pem", "*.p12", "*.pfx", "id_rsa", "id_rsa.*", "id_ed25519", "id_ed25519.*", "*.token", ".netrc",
    "gqh-webull-backtrader-starter*",              # the organisers' starter code (third party)
]
# whole folders (first part of the path): data, results and everything that is not the owner's code
FORBIDDEN_TOP_DIRS = {"data", "results", "docs", "notes", "examples", "ai_handoffs", "ai_handoffs_2", "demo_output",
                      "_framework", "_cleanup", ".vscode", ".idea", ".claude", ".venv", "venv"}
# folders that must not appear anywhere in a path (exact names, and name patterns for test scratch folders)
FORBIDDEN_ANY_DIRS = {"raw", "tmp", "__pycache__", ".pytest_cache", "build", "dist", "node_modules"}
FORBIDDEN_DIR_PATTERNS = ["_*tmp*", "_tmp*", "ml_fail_*"]
# file endings that mean "data file, picture, archive, build output or log"
FORBIDDEN_SUFFIXES = {
    ".csv", ".tsv", ".pdf", ".parquet", ".feather", ".xls", ".xlsx", ".h5", ".hdf5", ".pkl", ".pickle", ".npy", ".npz",
    ".sqlite", ".db", ".dbn", ".zst", ".zip", ".gz", ".tgz", ".tar", ".7z", ".rar",
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".svg", ".ico",
    ".exe", ".dll", ".obj", ".pdb", ".ilk", ".lib", ".o", ".a", ".so", ".dylib", ".pyc",
    ".log", ".tmp", ".bak", ".swp",
}
# single files the owner keeps private
FORBIDDEN_FILES = {"handoff.md", "get_market_data.py"}

# --------------------------------------------------------------------------------------------------
# 3. the "code only" policy (D50, last block of .gitignore): where may a published file live?
# --------------------------------------------------------------------------------------------------
ALLOWED_TOP_FILES = {
    "readme.md", "requirements.txt", "requirements-optional.txt", ".gitignore", "pytest.ini",
    "license", "license.md", "license.txt", "notice", "citation.cff", "pyproject.toml",
}
ALLOWED_TOP_DIRS = {"src", "tests", "cpp", "sandbox"}
ALLOWED_PICTURES = "screenshots/*.png"           # the only pictures (and the only files of that folder) that are published
ALLOWED_TEXT_SUFFIXES = {
    ".py", ".md", ".txt", ".json", ".css", ".html", ".cpp", ".hpp", ".h", ".c", ".cc", ".sh", ".bat", ".ps1", ".cfg",
    ".toml", ".yml", ".yaml", ".ini", ".cmake", ".rst", "",
}

TEXT_SUFFIXES_FOR_ROWS = {".py", ".md", ".txt", ".json", ".html", ".js", ".css", ".rst", ".cpp", ".hpp"}
ROW_RE = re.compile(rb"^[\s\"\[]*\d{4}-\d{2}-\d{2}[T ,]?(?:\d{2}:\d{2}[^,\n]*)?(?:,\s*-?\d+(?:\.\d+)?){3,}", re.M)

CHUNK = 8 * 1024 * 1024
OVERLAP = 2048
STAGED = " (as staged)"               # added to the path of a finding that is in the staged text and may be gone from the disk


class Finding:
    """One problem: a path (as written in the commit set) and a short rule name. Never the matched text."""

    def __init__(self, path: str, rule: str):
        self.path = path
        self.rule = rule

    def __repr__(self) -> str:
        return f"Finding({self.path!r}, {self.rule!r})"

    def __eq__(self, other) -> bool:
        return isinstance(other, Finding) and (self.path, self.rule) == (other.path, other.rule)

    def __hash__(self) -> int:
        return hash((self.path, self.rule))


# ==================================================================================================
# the commit set
# ==================================================================================================
def _ls_files(root: Path, *options: str) -> list[bytes]:
    try:
        out = subprocess.run(["git", "ls-files", "-z", *options, "--", "."], cwd=str(root), capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"could not run git ls-files: {exc}") from exc
    return [p for p in out.split(b"\0") if p]


def _name(path: bytes) -> str:
    return os.fsdecode(path).replace("\\", "/")


def commit_set(root: Path = ROOT) -> list[str]:
    """Paths (posix style, relative to root) of every file git would commit and that is on the disk: tracked files plus
    untracked files that .gitignore does not hide. Raises RuntimeError if git cannot be run."""
    # --exclude-per-directory=.gitignore (not --exclude-standard) so that ONLY the project's own .gitignore files count:
    # machine-specific rules (.git/info/exclude, a global exclude file) would not exist in a fresh repository
    names = sorted({_name(p) for p in _ls_files(root, "--cached", "--others", "--exclude-per-directory=.gitignore")})
    return [n for n in names if (root / n).is_file()]


def staged_texts(root: Path = ROOT):
    """(path, bytes) of every file as git holds it for the next commit, where that is not what is on the disk (or nothing is on
    the disk any more). Of a link git holds the name it points to. Raises RuntimeError if git cannot tell."""
    entries = [(*head.split()[:2], path) for head, _, path in (e.partition(b"\t") for e in _ls_files(root, "--stage"))]
    entries = [(blob, path) for mode, blob, path in entries if mode != b"160000"]          # another repository: only its number is committed
    if not entries:
        return
    try:
        git = subprocess.Popen(["git", "cat-file", "--batch"], cwd=str(root), stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    except OSError as exc:
        raise RuntimeError(f"could not run git cat-file: {exc}") from exc
    with git:
        for blob, path in entries:
            git.stdin.write(blob + b"\n")
            git.stdin.flush()
            head = git.stdout.readline().split()                                           # number, kind, size; or number, "missing"
            if len(head) != 3:
                raise RuntimeError(f"git cannot read the staged text of {_name(path)}")
            text = git.stdout.read(int(head[2]) + 1)[:-1]
            full = root / os.fsdecode(path)
            try:
                same = not full.is_symlink() and full.read_bytes() == text
            except OSError:
                same = False
            if not same:
                yield _name(path), text


# ==================================================================================================
# known secrets (read from the owner's local files, kept in memory, never printed)
# ==================================================================================================
def _strings_in_json(obj) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [s for v in obj.values() for s in _strings_in_json(v)]
    if isinstance(obj, list):
        return [s for v in obj for s in _strings_in_json(v)]
    return []


def _all_readings(raw: bytes) -> list[str]:
    """The text of a key file in every way it may have been written: UTF-8, UTF-16 or UTF-32 with the mark at the beginning,
    UTF-16 without it, or UTF-8 with lines in UTF-16 added by >>."""
    out = [raw.decode("utf-8-sig", errors="replace")]
    if b"\0" in raw:
        marked = "utf-32" if raw[:4] in (b"\xff\xfe\0\0", b"\0\0\xfe\xff") else "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else None
        out.append(raw.decode(marked or ("utf-16-be" if raw[::2].count(0) > raw[1::2].count(0) else "utf-16-le"), errors="replace"))
        # Read with the bytes the wrong way round a run lacks a letter: take the reading with the most letters in the fewest runs.
        out.append(max(_wide_text(raw), key=lambda v: len(v) - 2 * v.count(b"\xff")).decode("utf-8", errors="replace"))
    return out


def load_known_secrets(root: Path = ROOT, extra_files: list[str] | None = None) -> set[bytes]:
    """The exact secret strings stored in the local key files and in the environment."""
    found: set[str] = set()
    for name in list(SECRET_SOURCE_FILES) + list(extra_files or []):
        path = root / name
        if not path.is_file():
            continue
        for text in _all_readings(path.read_bytes()):
            if name.endswith(".json"):
                try:
                    found.update(_strings_in_json(json.loads(text)))
                except ValueError:
                    pass
            elif name.endswith(".py"):
                found.update(re.findall(r"db-[A-Za-z0-9]{16,}", text))                       # Databento key
                found.update(re.findall(r"[\"']([A-Za-z0-9_\-]{20,})[\"']", text))           # any long quoted token
            else:                                                                             # KEY=VALUE lines
                for line in text.splitlines():
                    key, sep, value = line.partition("=")
                    if sep and not line.lstrip().startswith("#") and re.search(r"[A-Za-z0-9_]*$", key.strip()).group() not in PLAIN_SETTINGS:
                        found.add(value.strip().strip("\"'"))
    found = {s for s in found if "\0" not in s and "\ufffd" not in s}                         # pieces of a wrong reading
    for var in SECRET_ENV_VARS:
        if os.environ.get(var):
            found.add(os.environ[var])
    return {s.encode("utf-8") for s in found if len(s) >= MIN_SECRET_LENGTH}


def _fragments(secret: bytes) -> list[bytes]:
    """A long secret is also searched for by its first and last 12 characters (a truncated key in a log)."""
    if len(secret) >= 24:
        return [secret[:12], secret[-12:]]
    return []


# ==================================================================================================
# the checks
# ==================================================================================================
def check_path(path: str) -> list[str]:
    """Rule names broken by the PATH alone (no file content needed)."""
    rules = []
    if fnmatch.fnmatchcase(path, ALLOWED_PICTURES) and path.count("/") == 1:
        return rules
    parts = PurePosixPath(path).parts
    name = parts[-1].lower()
    low = path.lower()
    suffix = PurePosixPath(name).suffix
    if any(fnmatch.fnmatch(name, pat.lower()) for pat in FORBIDDEN_NAMES):
        rules.append("forbidden-name")
    if parts[0].lower() in FORBIDDEN_TOP_DIRS:
        rules.append("forbidden-folder")
    if any(p.lower() in FORBIDDEN_ANY_DIRS for p in parts[:-1]):
        rules.append("forbidden-folder")
    if any(fnmatch.fnmatch(p.lower(), pat) for p in parts[:-1] for pat in FORBIDDEN_DIR_PATTERNS):
        rules.append("forbidden-folder")
    if suffix in FORBIDDEN_SUFFIXES or any(name.endswith(s) for s in (".dbn.zst", ".csv.gz", ".tar.gz")):
        rules.append("forbidden-extension")
    if low in FORBIDDEN_FILES:
        rules.append("forbidden-private-file")
    # the code-only policy: a file must sit in an allowed folder (or be an allowed top-level file)
    if len(parts) == 1:
        if name not in ALLOWED_TOP_FILES:
            rules.append("outside-code-only-policy")
    elif parts[0].lower() not in ALLOWED_TOP_DIRS or (parts[0].lower() == "sandbox" and suffix != ".py"):
        rules.append("outside-code-only-policy")
    elif suffix not in ALLOWED_TEXT_SUFFIXES and "forbidden-extension" not in rules:
        rules.append("outside-code-only-policy")
    return sorted(set(rules))


# runs of plain letters written with 2 or 4 bytes each (UTF-16 and UTF-32, low byte first or last), wherever they are in a file
WIDE_RUNS = [re.compile(rx) for rx in (rb"(?:[\x01-\x7f]\0)+", rb"(?:\0[\x01-\x7f])+", rb"(?:[\x01-\x7f]\0\0\0)+", rb"(?:\0\0\0[\x01-\x7f])+")]


def _wide_text(data: bytes) -> list[bytes]:
    """The same bytes read as UTF-16 and UTF-32: every run of plain letters, with 0xff in place of all that is between them.
    No mark at the beginning is needed, and a file may change its writing half-way (>> of PowerShell does that)."""
    if b"\0" not in data:
        return []
    return [b"\xff".join(run.replace(b"\0", b"") for run in rx.findall(data)) for rx in WIDE_RUNS]


def _chunks(source: Path | bytes):
    """Yield a file, or a text in memory, in pieces that overlap a little, so a match cannot hide on a piece boundary."""
    with io.BytesIO(source) if isinstance(source, bytes) else open(source, "rb") as f:
        tail = b""
        while True:
            block = f.read(CHUNK)
            if not block:
                break
            data = tail + block
            yield data
            tail = data[-OVERLAP:]


def scan_content(source: Path | bytes, known: set[bytes], suffix: str | None = None) -> set[str]:
    """Rule names found in the BYTES of one file (secret patterns, known keys, embedded data rows). `suffix`: its ending, when
    the bytes themselves are given."""
    rules: set[str] = set()
    n_rows = [0] * (1 + len(WIDE_RUNS))
    wants_rows = (source.suffix if suffix is None else suffix).lower() in TEXT_SUFFIXES_FOR_ROWS
    # a key with other than plain letters is no run of _wide_text
    wide_known = [s.decode("utf-8").encode(c) for s in known if not s.isascii() for c in ("utf-16-le", "utf-16-be")]
    for piece in _chunks(source):
        if any(s in piece for s in wide_known):
            rules.add("known-secret")
        for i, data in enumerate([piece, *_wide_text(piece)]):
            for name, rx in COMPILED_PATTERNS:
                if rx.search(data):
                    rules.add(f"secret:{name}")
            for name, rx in COMPILED_PRIVACY:
                if rx.search(data):
                    rules.add(name)
            for secret in known:
                if secret in data:
                    rules.add("known-secret")
                elif any(frag in data for frag in _fragments(secret)):
                    rules.add("known-secret-fragment")
            if wants_rows:
                n_rows[i] += len(ROW_RE.findall(data))
    if max(n_rows) > EMBEDDED_ROWS_LIMIT:
        rules.add("embedded-data-rows")
    return rules


def scan_warnings(paths: list[str], root: Path = ROOT) -> list[Finding]:
    """Things worth a look that do NOT fail the check (for example a local Windows user path in a document)."""
    out = []
    for rel in paths:
        try:
            names = set()
            for data in _chunks(root / rel):
                names.update(name for name, rx in COMPILED_WARNINGS if any(rx.search(x) for x in [data, *_wide_text(data)]))
        except OSError:
            continue
        out.extend(Finding(rel, name) for name in sorted(names))
    return out


def _check_name(rel: str, shown: str, known: set[bytes], policy: bool, findings: list[Finding]) -> str:
    """Adds what is wrong with the name of a file to the findings; returns the name that may be printed."""
    # a file name that itself looks like a key is a leak too, and must not be printed
    name_bytes = rel.encode("utf-8", "replace")
    if any(rx.search(name_bytes) for _, rx in COMPILED_PATTERNS) or any(s in name_bytes for s in known):
        shown = "<name hidden: it looks like a secret>"
        findings.append(Finding(shown, "secret-in-file-name"))
    if policy:
        findings.extend(Finding(shown, rule) for rule in check_path(rel))
    return shown


def scan_staged(root: Path = ROOT, known: set[bytes] | None = None, max_mb: float = MAX_FILE_MB, policy: bool = True,
                ignore_rules: tuple = ()) -> tuple[int, list[Finding]]:
    """The same checks for the staged texts that differ from the disk. -> how many there are, the findings (the path with STAGED behind it)."""
    known = load_known_secrets(root) if known is None else known
    n, findings = 0, []
    for rel, text in staged_texts(root):
        n += 1
        shown = _check_name(rel, rel + STAGED, known, policy, findings)
        if len(text) > max_mb * 1024 * 1024:
            findings.append(Finding(shown, "too-large"))
        findings.extend(Finding(shown, rule) for rule in scan_content(text, known, PurePosixPath(rel).suffix))
    return n, sorted({f for f in findings if f.rule not in ignore_rules}, key=lambda f: (f.path, f.rule))


def scan_files(paths: list[str], root: Path = ROOT, known: set[bytes] | None = None,
               max_mb: float = MAX_FILE_MB, policy: bool = True, ignore_rules: tuple = ()) -> list[Finding]:
    """Check every path. `policy=False` skips the path rules (the tests use it for temporary files);
    `ignore_rules` drops findings with those rule names (a deliberate, visible decision of the person who pushes)."""
    known = load_known_secrets(root) if known is None else known
    findings: list[Finding] = []
    for rel in paths:
        full = root / rel
        shown = _check_name(rel, rel, known, policy, findings)
        try:
            size = full.stat().st_size
        except OSError:
            findings.append(Finding(shown, "unreadable"))
            continue
        if size > max_mb * 1024 * 1024:
            findings.append(Finding(shown, "too-large"))
        try:
            for rule in sorted(scan_content(full, known)):
                findings.append(Finding(shown, rule))
        except OSError:
            findings.append(Finding(shown, "unreadable"))
    findings = [f for f in findings if f.rule not in ignore_rules]
    return sorted(set(findings), key=lambda f: (f.path, f.rule))


# ==================================================================================================
# command line
# ==================================================================================================
def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="python -m src.check_secrets", description=__doc__.split("\n\n")[0])
    p.add_argument("--root", default=str(ROOT), help="project folder (default: %(default)s)")
    p.add_argument("--files", nargs="+", metavar="PATH", help="check exactly these files (relative to --root) instead of the commit set")
    p.add_argument("--list", action="store_true", help="only print the commit set (and the staged texts that differ from the disk) and stop")
    p.add_argument("--max-mb", type=float, default=MAX_FILE_MB, help="largest allowed file in MB (default: %(default)s)")
    p.add_argument("--no-policy", action="store_true", help="skip the folder / extension / code-only rules (secret and size checks stay on)")
    p.add_argument("--ignore-rule", action="append", default=[], metavar="RULE",
                   help="do not fail on this rule name (for example personal-email-address); use only after a deliberate decision")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    root = Path(args.root).resolve()
    try:
        paths = [p.replace("\\", "/") for p in args.files] if args.files else commit_set(root)
        if args.list:
            print("\n".join(paths + [rel + STAGED for rel, _ in ([] if args.files else staged_texts(root))]))
            return 0
    except RuntimeError as exc:
        print(f"check_secrets: {exc}", file=sys.stderr)
        return 2
    known = load_known_secrets(root)
    rules = {"max_mb": args.max_mb, "policy": not args.no_policy, "ignore_rules": tuple(args.ignore_rule)}
    findings, n_staged = scan_files(paths, root, known, **rules), 0
    if not args.files:
        try:
            n_staged, staged = scan_staged(root, known, **rules)
        except RuntimeError as exc:
            print(f"check_secrets: {exc}", file=sys.stderr)
            return 2
        findings += staged
    warnings = scan_warnings(paths, root)
    total_mb = sum((root / p).stat().st_size for p in paths if (root / p).is_file()) / 1e6
    print(f"check_secrets: scanned {len(paths)} files ({total_mb:.2f} MB)"
          f"{f' and {n_staged} staged text(s) that differ from the disk' if n_staged else ''}; "
          f"compared against {len(known)} known key string(s) from the local key files (not shown)")
    if warnings:
        print(f"check_secrets: warning (does not fail the check): {len(warnings)} file(s) contain a local Windows user path:")
        for w in warnings:
            print(f"  {w.path}  [{w.rule}]")
    if not findings:
        print("check_secrets: OK - no secret, no forbidden file, no private mail address, nothing over "
              f"{args.max_mb:g} MB, nothing outside the code-only policy")
        return 0
    bad_files = sorted({f.path for f in findings})
    print(f"check_secrets: FAILED - {len(findings)} finding(s) in {len(bad_files)} file(s):")
    for f in findings:
        print(f"  {f.path}  [{f.rule}]")
    return 1


if __name__ == "__main__":
    sys.exit(main())
