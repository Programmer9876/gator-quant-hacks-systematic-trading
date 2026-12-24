"""tests/test_mft_readme.py -- skeptical checks of README.md for the code-only public repo (verifier, round 1).

What is checked (plain words):
  * the README is plain ASCII and names no secret (no key-shaped strings, none of the real .env values);
  * every `python -m src.X` command names a module file that exists, and every --flag it uses is in that
    module's --help (one subprocess per CLI, --help only, so nothing is written);
  * every src/... or cpp/... path the README names exists (globs allowed), and no markdown link points at a
    file that is not in the repo or at a folder the code-only repo does not publish (docs/, notes/, tests/, ...);
  * the numbers of the table "Version 2" equal src/bot/inventory.py DEFAULTS;
  * the v1 numbers of the results table appear in the local results/checkpoint_holdout.md (skipped if absent);
  * the C++ claims: `inventory` subcommand with --steps/--params/--out, -ffp-contract=off in build.sh, and the
    cpp/ml_trainer/README.md that the README says documents the inventory file formats.
Run: python -m pytest -q tests/test_mft_readme.py
"""
import src  # noqa: F401  (every python process imports src first: memory guard)

import glob
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
TEXT = README.read_text(encoding="utf-8")


# ----------------------------------------------------------------------------------------------- helpers
def code_lines():
    """Lines inside ``` fenced blocks."""
    out, inside = [], False
    for line in TEXT.splitlines():
        if line.strip().startswith("```"):
            inside = not inside
            continue
        if inside:
            out.append(line)
    return out


def module_commands():
    """(module, [flags]) for every `python -m src.X ...` in a code block (comments after # removed)."""
    cmds = []
    for line in code_lines():
        line = line.split("#")[0]
        m = re.search(r"python -m (src(?:\.\w+)+)(.*)$", line)
        if m:
            flags = re.findall(r"(?<!\S)(--[A-Za-z][\w-]*)", m.group(2))
            cmds.append((m.group(1), flags))
    return cmds


def module_file(mod):
    rel = Path(*mod.split("."))
    for cand in (ROOT / (str(rel) + ".py"), ROOT / rel / "__main__.py"):
        if cand.exists():
            return cand
    return None


# ----------------------------------------------------------------------------------------------- hygiene
def test_ascii_only():
    bad = [(i + 1, ch) for i, line in enumerate(TEXT.splitlines()) for ch in line if ord(ch) > 127]
    assert not bad, "non-ASCII characters at README lines %s" % bad[:5]


def test_no_secret_shaped_strings():
    patterns = [r"db-[A-Za-z0-9]{16,}", r"AKIA[0-9A-Z]{16}", r"ghp_[A-Za-z0-9]{20,}", r"sk-[A-Za-z0-9]{20,}",
                r"-----BEGIN [A-Z ]*PRIVATE KEY-----"]
    for p in patterns:
        assert not re.search(p, TEXT), "secret-shaped string matching %s in README" % p


def test_no_real_env_value_in_readme():
    """Compare against the real .env values without ever printing them."""
    env = ROOT / ".env"
    if not env.exists():
        pytest.skip("no .env")
    leaked = 0
    for line in env.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "=" in line and not line.strip().startswith("#"):
            value = line.split("=", 1)[1].strip().strip('"').strip("'")
            if len(value) >= 8 and value.lower() not in ("paper", "live") and value in TEXT:
                leaked += 1
    assert leaked == 0, "%d .env value(s) appear verbatim in README.md" % leaked


def test_env_names_match_code():
    """Key names the README tells you to set are the ones the code reads."""
    config = (ROOT / "src" / "config.py").read_text(encoding="utf-8")
    webull = (ROOT / "src" / "bot" / "webull_paper.py").read_text(encoding="utf-8")
    assert "DATABENTO_API_KEY" in config
    for name in ("WEBULL_APP_KEY", "WEBULL_APP_SECRET", "WEBULL_ACCOUNT_TYPE"):
        assert name in webull, name


# ----------------------------------------------------------------------------------------------- links and paths
PUBLISHED_EXCLUDED = ("docs/", "notes/", "tests/", "data/", "results/", "sandbox/", "AI_handoffs", "HANDOFF.md")


def test_markdown_links_resolve_and_are_published():
    links = re.findall(r"\[[^\]]*\]\(([^)]+)\)", TEXT)
    for target in links:
        if re.match(r"https?://|mailto:|#", target):
            continue
        path = target.split("#")[0]
        assert (ROOT / path).exists(), "README links to a missing file: %s" % target
        assert not path.startswith(PUBLISHED_EXCLUDED), "README links to an unpublished folder: %s" % target


def test_named_modules_exist():
    missing = sorted({mod for mod, _ in module_commands() if module_file(mod) is None})
    assert not missing, "README commands name modules that do not exist: %s" % missing


def test_named_repo_paths_exist():
    """Every src/... or cpp/... path in backticks or the repo map must exist (cpp/ml_trainer/build/ is a build output)."""
    names = set(re.findall(r"\b((?:src|cpp)/[\w./*\-]+)", TEXT))
    missing = []
    for name in sorted(names):
        name = name.rstrip(".,;:)")
        if name.startswith("cpp/ml_trainer/build/"):
            continue
        if "*" in name or ".." in name:
            pat = re.sub(r"\w\.\.\w", "*", name)        # 'c1..c5' / '3a..e' are range shorthand
            if not glob.glob(str(ROOT / pat)):
                missing.append(name)
        elif not (ROOT / name).exists():
            missing.append(name)
    assert not missing, "README names paths that do not exist: %s" % missing


def test_v2_research_modules_named_in_prose_exist():
    """Section 3/4/6 prose names these v2 files; each must exist or be removed from the README."""
    wanted = ["src/mft/kill_switch.py", "src/mft/costs.py", "src/mft/backtest.py", "src/mft/ml.py",
              "src/mft/ml_backtest.py"]
    missing = [w for w in wanted if w in TEXT and not (ROOT / w).exists()]
    if "sweep_decay" in TEXT and not glob.glob(str(ROOT / "src" / "mft" / "sweep_decay*.py")):
        missing.append("src/mft/sweep_decay*.py")
    assert not missing, "README names v2 files that are not in the repo: %s" % missing


def test_cpp_readme_documents_inventory():
    """README section 6 says the inventory file formats are described in cpp/ml_trainer/README.md."""
    if "inventory` file formats are described in `cpp/ml_trainer/README.md" not in TEXT.replace("\n", " "):
        pytest.skip("README no longer makes that claim")
    cpp_readme = (ROOT / "cpp" / "ml_trainer" / "README.md").read_text(encoding="utf-8")
    assert "inventory" in cpp_readme, "cpp/ml_trainer/README.md has no inventory section"


# ----------------------------------------------------------------------------------------------- CLIs
HELP_SAFE = ["src.reproduce", "src.step4_final", "src.bot.run_bot", "src.ml.compare_py_cpp", "src.bot.webull_paper",
             "src.check_secrets"]


@pytest.fixture(scope="module")
def help_texts():
    out = {}
    for mod in HELP_SAFE:
        if module_file(mod) is None:
            continue
        r = subprocess.run([sys.executable, "-m", mod, "--help"], cwd=ROOT, capture_output=True, text=True,
                           timeout=180)
        out[mod] = (r.returncode, r.stdout + r.stderr)
    return out


def test_flags_match_help(help_texts):
    problems = []
    for mod, flags in module_commands():
        if mod not in help_texts:
            continue
        code, text = help_texts[mod]
        if code != 0:
            problems.append("%s --help exit %d" % (mod, code))
            continue
        for f in flags:
            if f not in text:
                problems.append("%s has no %s" % (mod, f))
    assert not problems, problems


def test_cpp_inventory_cli_and_build_flags():
    main_cpp = (ROOT / "cpp" / "ml_trainer" / "src" / "main.cpp").read_text(encoding="utf-8")
    assert 'sub == "inventory"' in main_cpp
    for flag in ("--steps", "--params", "--out"):
        assert flag in main_cpp
    assert "-ffp-contract=off" in (ROOT / "cpp" / "ml_trainer" / "build.sh").read_text(encoding="utf-8")
    assert "build/ml_trainer.exe" in (ROOT / "cpp" / "ml_trainer" / "build.sh").read_text(encoding="utf-8")


def test_webull_claims():
    src_text = (ROOT / "src" / "bot" / "webull_paper.py").read_text(encoding="utf-8")
    assert "dt.time(10, 0), dt.time(15, 30)" in src_text          # quiet window quoted in README
    assert 'WEBULL_ACCOUNT_TYPE", "").lower() != "paper"' in src_text
    assert '"--send"' in src_text


def test_holdout_lock_claim():
    assert "RUN_HOLDOUT=1" in (ROOT / "src" / "step8_holdout.py").read_text(encoding="utf-8")


# ----------------------------------------------------------------------------------------------- numbers
def test_inventory_defaults_match_the_table_of_version_2():
    from src.bot.inventory import DEFAULTS as d
    flat, tau = TEXT.replace("\n", " "), d["tau_sessions"]
    for said in (f"${d['base_usd'] / 1000:g}k per unit of decayed signal",
                 f"hold cap {100 * d['tier']:g}% of the 5-day average hourly dollar volume x {d['unwind_hours']:g} hours",
                 f"trade at most {100 * d['part_cap']:g}% of the hour's dollar volume per step; ${d['gross_cap_usd'] / 1000:g}k gross cap",
                 f"half-lives of {tau['A']} (A), {tau['B_live']} (B), {tau['C20']} (C) and {tau['weekly']} (weekly) trading sessions",
                 f"stop at {d['k_stop']:g} daily sigmas, long and short sides within {100 * d['neutral_tol']:g}% of gross"):
        assert said in flat, said


def _read(rel):
    p = ROOT / rel
    if not p.exists():
        pytest.skip("%s not present (code-only checkout)" % rel)
    return p.read_text(encoding="utf-8")


def test_v1_holdout_numbers_match_checkpoint():
    hold = _read("results/checkpoint_holdout.md")
    flat = TEXT.replace("\n", " ")
    # in-sample combined primary cell
    assert "| combined (10% vol target) | 2016-24 | 177 | 0.29 (0.37) | -32.3%" in hold and "| +0.29 (about -0.19 without the leverage) |" in flat
    # holdout
    assert "| combined (10% vol target) | holdout | 42 | -0.64 (0.82)" in hold
    assert "**-0.64** (42 trades); -0.19 without the 8 trades that overlap the MGM take-private bid" in flat
    assert "-0.19 (primary cell)" in hold
    assert "all 12 cells (Sharpe between -0.4 and -0.8)" in hold.replace("\n", " ") and "12 size and entry variants" in flat and "(Sharpe -0.41 to -0.76)" in flat
    # per sleeve, in-sample
    for row, said in (("| A | 2016-24 | 72 | 0.30", "| **+0.30** (72 trades;"), ("| B_live | 2016-24 | 72 | -0.36", "| -0.36 (72 trades) |"),
                      ("| C20 | 2016-24 | 33 | -0.09", "| -0.09 (33 trades) |")):
        assert row in hold and said in flat, said


# ----------------------------------------------------------------------------------------------- round 2 (verifier)
def test_inventory_example_matches_python_and_cpp(tmp_path):
    """One step worked out by hand (step, stock, wish, position, limit, dollar volume of the hour) in Python and (if built) C++."""
    from src.bot.inventory import DEFAULTS, allocate, orders
    lines = ["1,MGM,60000,0,150000,4000000", "1,WYNN,40000,0,150000,4000000", "1,RRR,-60000,-15000,150000,4000000", "1,BYD,-40000,0,150000,4000000"]
    rows = [line.split(",") for line in lines]
    net, cur, lim, hv = ({r[1]: float(r[k]) for r in rows} for k in (2, 3, 4, 5))
    params = dict(DEFAULTS, gross_cap_usd=800000.0, part_cap=0.05, neutral_tol=0.05)
    tgt = allocate(net, cur, lim, params)
    od = {o["stock"]: o["usd"] for o in orders(cur, tgt, hv, params)}
    assert [tgt[s] for s in ("MGM", "WYNN", "RRR", "BYD")] == [60000.0, 40000.0, -60000.0, -40000.0]
    assert [od[s] for s in ("MGM", "WYNN", "RRR", "BYD")] == [60000.0, 40000.0, -45000.0, -40000.0]
    build = ROOT / "cpp" / "ml_trainer" / "build"
    exe = next((f for f in (build / "ml_trainer.exe", build / "ml_trainer") if f.is_file()), None)
    if exe is None:
        pytest.skip("C++ trainer not built")
    (tmp_path / "steps.csv").write_text("step_id,stock,net_usd,current_usd,limit_usd,hour_usd_volume_now\n" + "\n".join(lines) + "\n")
    (tmp_path / "params.csv").write_text("key,value\ngross_cap_usd,800000\npart_cap,0.05\nneutral_tol,0.05\n")
    r = subprocess.run([str(exe), "inventory", "--steps", str(tmp_path / "steps.csv"), "--params",
                        str(tmp_path / "params.csv"), "--out", str(tmp_path / "out.csv")], capture_output=True, text=True,
                       timeout=60)
    assert r.returncode == 0, r.stderr
    import pandas as pd
    out = pd.read_csv(tmp_path / "out.csv").set_index("stock")
    for s in ("MGM", "WYNN", "RRR", "BYD"):
        assert out.loc[s, "target_usd"] == tgt[s] and out.loc[s, "order_usd"] == od[s], s


def test_v2_command_flags_declared_in_source():
    """v2 research CLIs are not --help-safe (some rebuild on run), so check their flags against argparse in the source."""
    for mod, flags in module_commands():
        if not mod.startswith("src.mft."):
            continue
        src_text = module_file(mod).read_text(encoding="utf-8")
        for f in flags:
            assert '"%s"' % f in src_text, "%s does not declare %s" % (mod, f)


def test_webull_install_line_and_send_window():
    """The SDK package name in the README is the one the script prints; the --send gate uses the real exchange calendar and the README no longer says holidays go unchecked."""
    src_text = (ROOT / "src" / "bot" / "webull_paper.py").read_text(encoding="utf-8")
    assert "webull-openapi-python-sdk" in src_text and "webull-openapi-python-sdk" in TEXT
    assert "holidays are not checked" not in src_text and "holidays are not checked" not in TEXT   # old limitation, now fixed
    assert "src/lib/calendar.py" in src_text and "xcal.is_trading_day" in src_text     # the send gate reads the NYSE calendar
    assert "exchange holiday" in src_text


def test_readme_names_no_unpublished_doc_files():
    """No file the code-only repo does not publish is named (the folders docs/ and notes/ may be: the README says they are kept out)."""
    no_urls = re.sub(r"https?://\S+", "", TEXT)
    for bad in ("HANDOFF", r"docs/\w", r"notes/\w", r"DECISIONS\.md", "AI_handoffs"):
        assert not re.search(bad, no_urls), bad
