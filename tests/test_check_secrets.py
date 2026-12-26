"""
tests/test_check_secrets.py -- tests for src/check_secrets.py (the last gate before the public push).

Run:  python -m pytest tests/test_check_secrets.py -q

Every "secret" below is made up while the test runs (pieces glued together), so this file itself never
contains something that looks like a real key and the scanner stays quiet about its own tests.
"""
import json
import subprocess
from pathlib import Path

import pytest

from src import check_secrets as cs

ROOT = cs.ROOT


# ------------------------------------------------------------------------------------------ helpers
def fake_databento_key() -> str:
    return "db-" + "A1b2C3d4E5" * 3          # 'db-' + 30 characters


def make_files(folder: Path, files: dict) -> list:
    """Write {relative path: text} under folder and return the relative paths."""
    for rel, text in files.items():
        path = folder / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return list(files)


def rules_for(findings, path):
    return sorted(f.rule for f in findings if f.path == path)


def scan(tmp_path, files, **kwargs):
    paths = make_files(tmp_path, files)
    kwargs.setdefault("policy", False)
    kwargs.setdefault("known", set())
    return cs.scan_files(paths, tmp_path, **kwargs)


# ------------------------------------------------------------------------------------------ path rules
@pytest.mark.parametrize("path", [
    ".env", "sub/.env", ".env.local", "credentials.json", "docs/credentials_backup.json",
    "import databento as db.py", "secrets.json", "server.pem", "id_rsa",
])
def test_credential_file_names_are_forbidden(path):
    assert "forbidden-name" in cs.check_path(path)


@pytest.mark.parametrize("path", [
    "data/model_data.csv", "data/raw/databento/x.txt", "results/headline/headline.json", "results/repo_audit/summary.md",
    "_framework/gqh-webull-backtrader-starter/main.py", ".vscode/settings.json", ".claude/scheduled_tasks.lock",
    "docs/THESIS.md", "docs/data/model_data.md", "notes/ANALYSIS_PLAN.md", "notes/OWNER_DIRECTIVES.md", "examples/demo.md",
    "AI_handoffs/bundle.md", "AI_handoffs_2/bundle.md", "demo_output/report.html",
    "tests/fixtures/ml_fail_logit_hessian_order_seed40111/info.json", "tests/_ml_equiv_tmp_2136/attr_1/config_py.txt",
])
def test_data_and_result_folders_are_forbidden(path):
    assert "forbidden-folder" in cs.check_path(path)


@pytest.mark.parametrize("path", [
    "x.csv", "docs/quant_note.pdf", "a/b.parquet", "TFMSC-Report-98189.xls", "gqh-webull-backtrader-starter.zip",
    "image.png", "cpp/ml_trainer/build/ml_trainer.exe", "x.dbn", "x.dbn.zst", "run.log", "src/__pycache__/x.pyc",
    "src/picture.png", "screenshots/private/x.png", "screenshots/prices.csv", "screenshots/notes.txt",
])
def test_data_picture_archive_and_build_files_are_forbidden(path):
    assert cs.check_path(path), path          # at least one rule fires


@pytest.mark.parametrize("path", ["HANDOFF.md", "get_market_data.py"])
def test_single_files_the_owner_keeps_private_are_forbidden(path):
    assert "forbidden-private-file" in cs.check_path(path)


@pytest.mark.parametrize("path", [
    "src/reproduce.py", "src/lib/engine.py", "tests/test_x.py", "README.md", "requirements.txt", "pytest.ini",
    "requirements-optional.txt", ".gitignore", "cpp/ml_trainer/src/main.cpp", "cpp/ml_trainer/CMakeLists.txt",
    "cpp/ml_trainer/build.sh", "tests/fixtures/sweep_pre_stream_oracle.py", "src/cme/holdout.py",
    "cpp/cme_engine/src/main.cpp", "cpp/cme_engine/README.md", "sandbox/mft/sizing/search.py", "screenshots/demo_report.png",
])
def test_the_published_code_and_pictures_pass_the_path_rules(path):
    assert cs.check_path(path) == []


def test_files_outside_the_code_only_policy_are_reported():
    assert "outside-code-only-policy" in cs.check_path("scripts/run_me.py")        # unknown folder
    assert "outside-code-only-policy" in cs.check_path("notes_to_self.txt")        # unknown top-level file
    assert "outside-code-only-policy" in cs.check_path("src/model.bin")            # unknown file type inside src
    assert "outside-code-only-policy" in cs.check_path("sandbox/mft/notes.md")     # sandbox: only its scripts


# ------------------------------------------------------------------------------------------ secret patterns
def test_each_secret_pattern_is_detected(tmp_path):
    fakes = {
        "databento.txt": "key = " + fake_databento_key(),
        "opensky.json": '{"clientSecret": "' + "Zq9x" * 8 + '"}',
        "bearer.txt": "Authorization: Bearer " + "abcDEF0123" * 3,
        "private.txt": "-----BEGIN " + "RSA PRIVATE KEY-----\nMIIE...",
        "github.txt": "token ghp_" + "a1B2" * 9,
        "aws.txt": "id AKIA" + "ABCDEFGHIJKLMNOP",
        "slack.txt": "xoxb-" + "1234567890-abcdef",
        "google.txt": "AIza" + "SyA-1234567890abcdefghijklmnopqrstu",
        "openai.txt": "sk-" + "proj_abcdefghijklmnopqrstuvwxyz0123456789",
        "jwt.txt": "eyJ" + "hbGciOiJIUzI1NiJ9" + ".eyJ" + "zdWIiOiIxMjM0NTY3ODkwIn0" + ".abcdefghij1234567890",
        "assigned.py": 'api_key = "' + "k3y/" * 8 + '"',
    }
    expected = {
        "databento.txt": "secret:databento-key", "opensky.json": "secret:opensky-client-secret",
        "bearer.txt": "secret:bearer-token", "private.txt": "secret:private-key-block",
        "github.txt": "secret:github-token", "aws.txt": "secret:aws-access-key", "slack.txt": "secret:slack-token",
        "google.txt": "secret:google-api-key", "openai.txt": "secret:openai-style-key", "jwt.txt": "secret:json-web-token",
        "assigned.py": "secret:assigned-secret",
    }
    findings = scan(tmp_path, fakes)
    for name, rule in expected.items():
        assert rule in rules_for(findings, name), (name, rules_for(findings, name))


FORMS = {                                          # ways to write a key into a file; {v} = 32 letters and digits
    "plain name": "secret = '{v}'",
    "prefixed secret": "WEBULL_APP_SECRET = '{v}'",
    "prefixed key": 'WEBULL_APP_KEY = "{v}"',
    "key without its usual start": "DATABENTO_API_KEY = '{v}'",
    "keyword argument": "client = C(app_secret='{v}')",
    "dict or JSON": '{{"app_secret": "{v}"}}',
    "camel case": 'const appSecret = "{v}";',
    "environment": "os.environ['WEBULL_APP_SECRET'] = '{v}'",
    "environment default": "os.environ.setdefault('WEBULL_APP_SECRET', '{v}')",
    "typed": 'APP_SECRET: str = "{v}"',
    "C++": 'const char APP_SECRET[] = "{v}";',
    ".env line": "WEBULL_APP_SECRET={v}",
    "shell": "export WEBULL_APP_KEY={v}",
    ".env line, Windows": "A=1\r\nWEBULL_APP_SECRET={v}\r\nB=2",
    "Databento": 'KEY = "db-{v}"',
}


@pytest.mark.parametrize("form", FORMS)
def test_a_key_is_found_in_every_usual_way_of_writing_it(tmp_path, form):
    value = "f3A9" * 8
    findings = scan(tmp_path, {"leak.py": "x = 1\n" + FORMS[form].format(v=value) + "\ny = 2\n"})
    assert findings, form
    assert scan(tmp_path, {"clean.py": "x = 1\n" + FORMS[form].format(v="") + "\ny = 2\n"}) == []


def test_harmless_text_is_not_flagged(tmp_path):
    clean = {
        "a.py": 'headers = {"Authorization": f"Bearer {token}"}\nkey = os.environ["DATABENTO_API_KEY"]\n',
        "b.md": "Set `DATABENTO_API_KEY` to your key (it starts with `db-`). The word password, token and secret are fine.\n",
        "c.txt": "db-short and db-" + "x" * 10 + " are too short to be keys\n",
        "d.json": json.dumps({"api_key": "", "secret": "<your secret>", "token": "TODO"}),
        "e.md": "WEBULL_APP_KEY=<your App Key>\nWEBULL_APP_SECRET=...   required, created together with the App Key\n",
        "f.py": "TOKEN_FOLDER = RESULTS_FOLDER_OF_THE_LIVE_PROGRAM\napp_key = settings['the key of the app']\n",
    }
    assert scan(tmp_path, clean) == []


def test_matched_text_never_appears_in_the_findings_or_the_output(tmp_path, capsys):
    key = fake_databento_key()
    make_files(tmp_path, {"leak.txt": "my key is " + key})
    code = cs.main(["--root", str(tmp_path), "--files", "leak.txt", "--no-policy"])
    out = capsys.readouterr().out
    assert code == 1
    assert "leak.txt" in out and "[secret:databento-key]" in out
    assert key not in out and key[3:12] not in out


def test_a_file_name_that_looks_like_a_key_is_hidden(tmp_path, capsys):
    key = fake_databento_key()
    make_files(tmp_path, {key + ".txt": "x"})
    code = cs.main(["--root", str(tmp_path), "--files", key + ".txt", "--no-policy"])
    out = capsys.readouterr().out
    assert code == 1 and key not in out


# ------------------------------------------------------------------------------------------ known keys from the key files
def test_exact_values_from_the_local_key_files_are_found_and_not_printed(tmp_path, capsys):
    databento, client_id, client_secret = "db-" + "Q7w8E9r0T1" * 3, "client-id-" + "m" * 12, "S3cr3t" + "9" * 20
    make_files(tmp_path, {
        ".env": f"DATABENTO_API_KEY={databento}\n# comment\nFLAG=1\n",
        "credentials.json": json.dumps({"clientId": client_id, "clientSecret": client_secret}),
        "import databento as db.py": f'import databento as db\nc = db.Historical("{databento}")\n',
    })
    known = cs.load_known_secrets(tmp_path)
    assert {databento.encode(), client_id.encode(), client_secret.encode()} <= known
    assert b"1" not in known                       # the value "1" is far too short to count as a key

    # a doc that leaked the plain secret (no db- pattern, so only the exact comparison can catch it)
    make_files(tmp_path, {"docs/leak.md": "the secret is " + client_secret, "docs/fine.md": "no key here"})
    code = cs.main(["--root", str(tmp_path), "--files", "docs/leak.md", "docs/fine.md", "--no-policy"])
    out = capsys.readouterr().out
    assert code == 1
    assert "docs/leak.md  [known-secret]" in out and "docs/fine.md" not in out.split("FAILED")[1]
    assert client_secret not in out and client_id not in out and databento not in out


def test_plain_settings_of_the_key_file_are_not_secrets(tmp_path):
    make_files(tmp_path, {".env": "WEBULL_ENV=production\nexport WEBULL_REGION=somewhere\nWEBULL_ACCOUNT_ID=1234567890\n"})
    assert cs.load_known_secrets(tmp_path) == {b"1234567890"}


@pytest.mark.parametrize("name", ["DATABENTO_API_KEY", "OPENSKY_CLIENT_SECRET", "WEBULL_APP_KEY", "WEBULL_APP_SECRET", "WEBULL_ACCOUNT_ID"])
def test_a_key_that_exists_only_in_the_environment_is_compared(tmp_path, monkeypatch, name):
    monkeypatch.setenv(name, "only-in-the-environment")
    assert b"only-in-the-environment" in cs.load_known_secrets(tmp_path)


def test_a_cut_off_key_is_found_as_a_fragment(tmp_path):
    secret = "S3cr3t" + "A9" * 14                   # 34 characters
    make_files(tmp_path, {".env": f"MY_TOKEN={secret}\n"})
    findings = scan(tmp_path, {"log.txt": "cut: " + secret[:12] + " ... " + secret[-12:]}, known=cs.load_known_secrets(tmp_path))
    assert rules_for(findings, "log.txt") == ["known-secret-fragment"]


def test_environment_variable_value_counts_as_a_known_secret(tmp_path, monkeypatch):
    value = "env-" + "Z8" * 12
    monkeypatch.setenv("DATABENTO_API_KEY", value)
    assert value.encode() in cs.load_known_secrets(tmp_path)


# ------------------------------------------------------------------------------------------ size and embedded data
def test_size_gate(tmp_path):
    findings = scan(tmp_path, {"big.txt": "x" * 3000, "small.txt": "x"}, max_mb=0.002)
    assert rules_for(findings, "big.txt") == ["too-large"] and rules_for(findings, "small.txt") == []


def test_a_pasted_price_table_is_reported(tmp_path):
    table = "\n".join(f"2024-{m:02d}-{d:02d},10.5,11.0,9.9,10.1" for m in range(1, 7) for d in range(1, 29))   # 168 rows
    stamped = "\n".join(f'"2024-01-02 09:{m:02d}:00-05:00",100.1,100.4,99.9,100.2,5000' for m in range(0, 60))
    findings = scan(tmp_path, {"docs/table.md": table, "docs/few.md": stamped, "docs/prose.md": "We buy MGM on 2024-01-02.\n" * 300})
    assert rules_for(findings, "docs/table.md") == ["embedded-data-rows"]
    assert rules_for(findings, "docs/few.md") == []                 # 60 rows is a small example, not a data file
    assert rules_for(findings, "docs/prose.md") == []


# ------------------------------------------------------------------------------------------ the policy switch and the exit codes
def test_policy_findings_and_exit_codes(tmp_path, capsys):
    make_files(tmp_path, {"data/prices.csv": "a,b\n1,2\n", "src/ok.py": "x = 1\n"})
    assert cs.main(["--root", str(tmp_path), "--files", "src/ok.py"]) == 0
    capsys.readouterr()
    code = cs.main(["--root", str(tmp_path), "--files", "src/ok.py", "data/prices.csv"])
    out = capsys.readouterr().out
    assert code == 1
    assert "data/prices.csv  [forbidden-extension]" in out and "data/prices.csv  [forbidden-folder]" in out
    assert "src/ok.py" not in out.split("FAILED")[1]


def test_exit_code_2_when_git_cannot_run(tmp_path, monkeypatch, capsys):
    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")
    monkeypatch.setattr(cs.subprocess, "run", no_git)
    assert cs.main(["--root", str(tmp_path)]) == 2
    assert "could not run git" in capsys.readouterr().err


def test_unreadable_file_is_a_finding(tmp_path):
    findings = cs.scan_files(["missing.txt"], tmp_path, known=set(), policy=False)
    assert rules_for(findings, "missing.txt") == ["unreadable"]


# ------------------------------------------------------------------------------------------ the real project
def git_ok() -> bool:
    try:
        out = subprocess.run(["git", "rev-parse", "--is-inside-work-tree"], cwd=str(ROOT), capture_output=True, text=True)
        return out.returncode == 0 and out.stdout.strip() == "true"
    except OSError:
        return False


needs_git = pytest.mark.skipif(not git_ok(), reason="git is not available here")


def ignored_by_git(rel: str) -> bool:
    """True if the project .gitignore hides this path (the file does not have to exist)."""
    res = subprocess.run(["git", "check-ignore", "-q", "--no-index", "--", rel], cwd=str(ROOT))
    return res.returncode == 0


# ------------------------------------------------------------------------------------------ what is staged, and other ways of writing
@pytest.fixture
def repo(tmp_path):
    """An empty git project; git add works in it, nothing is ever committed."""
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    make_files(tmp_path, {"src/ok.py": "x = 1\n"})
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    return tmp_path


def gate(folder, capsys, *options):
    code = cs.main(["--root", str(folder), *options])
    return code, capsys.readouterr().out


@needs_git
def test_a_key_that_is_still_staged_is_found_after_the_file_was_cleaned_or_deleted(repo, capsys):
    key = fake_databento_key()
    assert gate(repo, capsys)[0] == 0
    make_files(repo, {"src/cleaned.py": f"k = '{key}'\n", "src/deleted.py": f"k = '{key}'\n", "src/kept.py": f"k = '{key}'\n"})
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    make_files(repo, {"src/cleaned.py": "k = ''\n"})
    (repo / "src/deleted.py").unlink()
    code, out = gate(repo, capsys)
    assert code == 1 and key not in out
    assert [line.strip() for line in out.splitlines() if line.startswith("  ")] == [
        "src/kept.py  [secret:databento-key]", "src/cleaned.py (as staged)  [secret:databento-key]", "src/deleted.py (as staged)  [secret:databento-key]"]
    assert gate(repo, capsys, "--list")[1].split("\n")[-3:-1] == ["src/cleaned.py (as staged)", "src/deleted.py (as staged)"]
    (repo / "src/kept.py").unlink()
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)          # now the staged text is clean as well
    code, out = gate(repo, capsys)
    assert code == 0 and "staged" not in out


@needs_git
def test_the_other_rules_hold_for_staged_files_too(repo, capsys):
    """A data file and a big one, forced into the next commit and deleted on the disk; a link to a place that is not there; a key that only .env knows."""
    secret = "S3cr3t" + "9" * 20
    make_files(repo, {"data/prices.csv": "a,b\n1,2\n", "src/big.py": "#" * 5000, "src/id.py": "x = '" + secret + "'\n", ".env": f"MY_ID={secret}\n"})
    (repo / "src/link.py").symlink_to("C:/" + secret)
    subprocess.run(["git", "add", "-f", "data", "src"], cwd=repo, check=True)
    for f in ("data/prices.csv", "src/big.py", "src/id.py"):
        (repo / f).unlink()
    (repo / ".gitignore").write_text(".env\n")
    code, out = gate(repo, capsys, "--max-mb", "0.002")
    assert code == 1 and secret not in out
    for line in ("data/prices.csv (as staged)  [forbidden-folder]", "data/prices.csv (as staged)  [forbidden-extension]", "src/big.py (as staged)  [too-large]",
                 "src/id.py (as staged)  [known-secret]", "src/link.py (as staged)  [known-secret]"):
        assert line in out
    code, out = gate(repo, capsys, "--no-policy", "--ignore-rule", "known-secret")
    assert code == 0


WIDE = {"utf-16 with a mark": lambda t: t.encode("utf-16"), "utf-16-be with a mark": lambda t: b"\xfe\xff" + t.encode("utf-16-be"),
        "utf-16-le": lambda t: t.encode("utf-16-le"), "utf-16-be": lambda t: t.encode("utf-16-be"), "utf-32": lambda t: t.encode("utf-32"),
        "utf-32-be": lambda t: t.encode("utf-32-be"), "added to a plain file": lambda t: b"x = 1\n" + t.encode("utf-16-le"),
        "after a letter with an odd number of bytes": lambda t: "\u4e2d".encode() + t.encode("utf-16-be")}


@pytest.mark.parametrize("how", WIDE)
@pytest.mark.parametrize("form", ["Databento", "plain name", ".env line, Windows", ".env line"])
def test_a_key_is_found_in_wide_letters(tmp_path, how, form):
    (tmp_path / "a.txt").write_bytes(WIDE[how]("# \u4e2d\u6587 \u5173\r\n" + FORMS[form].format(v="f3A9" * 8)))
    assert cs.scan_files(["a.txt"], tmp_path, known=set(), policy=False), form
    (tmp_path / "a.txt").write_bytes(WIDE[how]("# \u4e2d\u6587 \u5173\r\n" + FORMS[form].format(v="")))
    assert cs.scan_files(["a.txt"], tmp_path, known=set(), policy=False) == []


def test_a_price_table_and_a_user_path_are_found_in_wide_letters(tmp_path):
    table = "\r\n".join(f"2024-{m:02d}-{d:02d},10.5,11.0,9.9,10.1" for m in range(1, 7) for d in range(1, 29))
    (tmp_path / "t.md").write_bytes((table + "\r\nC:\\Users\\" + "somebody\r\n").encode("utf-16"))
    assert rules_for(cs.scan_files(["t.md"], tmp_path, known=set(), policy=False), "t.md") == ["embedded-data-rows"]
    assert cs.scan_warnings(["t.md"], tmp_path) == [cs.Finding("t.md", "local-user-path")]


def test_a_wide_key_on_the_border_between_two_pieces_is_found(tmp_path, monkeypatch):
    monkeypatch.setattr(cs, "CHUNK", 4096)
    for start in (4090, 4033, 4051):
        (tmp_path / "a.txt").write_bytes(b"\n" * start + fake_databento_key().encode("utf-16-le") + b"\n" * 3000)
        assert cs.scan_files(["a.txt"], tmp_path, known=set(), policy=False)


@pytest.mark.parametrize("how", ["utf-8-sig", *(k for k in WIDE if "utf-32-be" not in k and "odd" not in k)])
def test_key_files_in_every_way_of_writing_are_understood(tmp_path, how):
    write = WIDE.get(how, lambda t: t.encode("utf-8-sig"))
    ident, word, client = "id" + "7" * 9, "p\u00e4ss" + "w0rt" * 3, "client" + "5" * 12
    (tmp_path / ".env").write_bytes(write(f"WEBULL_ENV=production\r\nWEBULL_ID={ident}\r\nMY_WORD={word}"))
    if "plain file" not in how:
        (tmp_path / "credentials.json").write_bytes(write(json.dumps({"clientSecret": client})))
    known = cs.load_known_secrets(tmp_path)
    assert ident.encode() in known and b"production" not in known and ("plain file" in how or {client.encode(), word.encode()} <= known)
    for code in ("utf-8", "utf-16-le", "utf-16"):
        (tmp_path / "a.py").write_bytes(f"x = '{ident}'\n".encode(code))
        assert "known-secret" in rules_for(cs.scan_files(["a.py"], tmp_path, policy=False), "a.py")
        (tmp_path / "a.py").write_bytes(f"x = '{word}'\n".encode(code))
        assert "plain file" in how or "known-secret" in rules_for(cs.scan_files(["a.py"], tmp_path, policy=False), "a.py")
    (tmp_path / "a.py").write_text("x = 'production'\n")
    assert cs.scan_files(["a.py"], tmp_path, policy=False) == []


@needs_git
@pytest.mark.parametrize("rel", [
    ".env", "credentials.json", "import databento as db.py", "data/raw/databento/ohlcv-1m/MGM.parquet", "data/model_data.csv",
    "data/public_prices/MGM.csv", "results/headline/headline.json", "notes/OWNER_DIRECTIVES.md", "image.png",
    "TFMSC-Report-98189.xls", "OPSNET Report.pdf", "gqh-webull-backtrader-starter.zip", "cpp/ml_trainer/build/ml_trainer.exe",
    "results/tmp/x.txt", "tests/_ml_equiv_tmp_1/data.txt", "run.log", "some/folder/key.pem", ".claude/scheduled_tasks.lock",
    "tests/fixtures/ml_fail_logit_hessian_order_seed40111/data.csv", "tests/fixtures/ml_fail_logit_hessian_order_seed40111/info.json",
    "docs/THESIS.md", "docs/data/model_data.md", "docs/quant_note/numbers_map.json", "notes/ANALYSIS_PLAN.md", "HANDOFF.md",
    "AI_handoffs/bundle.md", "examples/demo.md", "demo_output/report.html", "get_market_data.py", "sandbox/mft/notes.md",
    "data/cme/panel_dev.txt", "results/cme/holdout/log.jsonl", "cpp/cme_engine/build/cme_engine",
])
def test_gitignore_hides_everything_the_checker_forbids(rel):
    assert ignored_by_git(rel), rel
    assert cs.check_path(rel), f"the checker has no rule for {rel}"


@needs_git
@pytest.mark.parametrize("rel", [
    "src/reproduce.py", "src/check_secrets.py", "tests/test_check_secrets.py", "README.md", "requirements.txt", "pytest.ini",
    "requirements-optional.txt", "cpp/ml_trainer/src/main.cpp", ".gitignore", "tests/fixtures/sweep_pre_stream_oracle.py",
    "src/cme/holdout.py", "cpp/cme_engine/src/main.cpp", "cpp/cme_engine/README.md", "sandbox/mft/sizing/search.py",
    "screenshots/demo_report.png",
])
def test_gitignore_does_not_hide_the_code_we_publish(rel):
    assert not ignored_by_git(rel), rel
    assert cs.check_path(rel) == [], rel


@needs_git
def test_the_four_never_unignore_entries_are_still_in_gitignore():
    lines = [ln.strip() for ln in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()]
    for entry in (".env", "credentials.json", "import databento as db.py", "data/raw/"):
        assert entry in lines, entry
    # and no later "!" line brings any of them back
    for rel in (".env", "credentials.json", "import databento as db.py", "data/raw/x.txt"):
        assert ignored_by_git(rel), rel


@needs_git
def test_the_live_commit_set_is_clean():
    """The files git would commit right now: no secret, no forbidden file, nothing over 50 MB."""
    paths = cs.commit_set(ROOT)
    assert len(paths) > 50
    findings = cs.scan_files(paths, ROOT)
    findings += cs.scan_staged(ROOT)[1]
    assert findings == [], [f"{f.path} [{f.rule}]" for f in findings]
