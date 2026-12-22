"""Le workflow de réentraînement (`.github/workflows/retrain.yml`, ticket #31, étape 6).

On lit le YAML : déclencheurs, environnement, droits, secrets, et les points où il dépend de ce que
les commandes affichent ou acceptent (la révision publiée, les options de `tag-suggest-retrain`). Les
scripts des étapes qui décident (codes de la collecte, branche de publication, rappel de la PR) sont
lancés avec bash, `uv` et `gh` remplacés par de faux programmes qui notent leurs appels.
"""

from __future__ import annotations

import inspect
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml  # PyYAML : pas déclaré dans pyproject.toml, il vient de huggingface-hub (dépendance principale)

from tag_suggest import dataset_hub, release, retrain
from tag_suggest.cli import collect as collect_cli
from tag_suggest.cli import retrain as retrain_cli
from tag_suggest.paths import REPO_ROOT

WORKFLOW = REPO_ROOT / ".github" / "workflows" / "retrain.yml"
SECRETS = {"HF_TOKEN", "STACKEXCHANGE_KEY"}
# Les PR de réentraînement du dépôt (pas celles d'un fork), dans les deux recherches de PR.
RETRAIN_PR_FILTER = 'select(.isCrossRepository == false and (.headRefName | startswith("retrain/")))'
BASH = shutil.which("bash")
needs_bash = pytest.mark.skipif(BASH is None, reason="bash est introuvable")

FAKE_UV = """#!/usr/bin/env bash
printf '%s|key=%s\\n' "$*" "${STACKEXCHANGE_KEY-<absente>}" >> "$FAKE_LOG"
n=$(wc -l < "$FAKE_LOG")
codes=($FAKE_UV_CODES)
exit "${codes[$((n - 1))]:-0}"
"""
FAKE_GH = """#!/usr/bin/env bash
printf '%s\\n' "$FAKE_GH_OUTPUT"
"""


@pytest.fixture(scope="module")
def text() -> str:
    return WORKFLOW.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def workflow(text) -> dict:
    return yaml.safe_load(text)


@pytest.fixture(scope="module")
def job(workflow) -> dict:
    assert list(workflow["jobs"]) == ["retrain"]
    return workflow["jobs"]["retrain"]


def step_running(job: dict, command: str) -> dict:
    """La seule étape dont le script lance `command`."""
    steps = [
        step for step in job["steps"] if re.search(rf"{re.escape(command)}(?![\w-])", step.get("run", ""))
    ]
    assert len(steps) == 1, command
    return steps[0]


def step_with_id(job: dict, step_id: str) -> dict:
    return next(step for step in job["steps"] if step.get("id") == step_id)


def all_envs(workflow: dict, job: dict) -> list[tuple[str, dict]]:
    envs = [("workflow", workflow.get("env", {})), ("job", job.get("env", {}))]
    return envs + [(step.get("name", "?"), step.get("env", {})) for step in job["steps"]]


@dataclass
class Run:
    code: int
    stdout: str
    uv_calls: list[str]  # « arguments|key=... » à chaque appel de uv
    summary: str
    output: str


def run_step(step: dict, tmp_path: Path, env: dict[str, str], uv_codes: str = "", gh_output: str = "") -> Run:
    """Lance le script de `step` comme le runner (`bash -eo pipefail`), avec de faux `uv` et `gh`."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    for name, content in (("uv", FAKE_UV), ("gh", FAKE_GH)):
        (bin_dir / name).write_text(content, encoding="utf-8", newline="\n")
        (bin_dir / name).chmod(0o755)
    script = tmp_path / "step.sh"
    script.write_text(step["run"], encoding="utf-8", newline="\n")
    files = {name: tmp_path / f"{name}.txt" for name in ("log", "summary", "output")}
    for file in files.values():
        file.write_text("", encoding="utf-8")
    full_env = {key: value for key, value in os.environ.items() if key.upper() not in SECRETS}
    full_env.update(
        PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        FAKE_LOG=files["log"].as_posix(),
        FAKE_UV_CODES=uv_codes,
        FAKE_GH_OUTPUT=gh_output,
        GITHUB_STEP_SUMMARY=files["summary"].as_posix(),
        GITHUB_OUTPUT=files["output"].as_posix(),
        RUNNER_TEMP=tmp_path.as_posix(),
        **env,
    )
    result = subprocess.run(
        [BASH, "--noprofile", "--norc", "-eo", "pipefail", script.as_posix()],
        env=full_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    read = {name: file.read_text(encoding="utf-8") for name, file in files.items()}
    return Run(result.returncode, result.stdout, read["log"].splitlines(), read["summary"], read["output"])


def test_triggers_are_only_schedule_and_manual(workflow):
    triggers = workflow[True]  # PyYAML lit la clé `on` comme le booléen True
    assert set(triggers) == {"schedule", "workflow_dispatch"}
    assert triggers["schedule"] == [{"cron": "0 4 1 * *"}]


def test_manual_inputs(workflow):
    inputs = workflow[True]["workflow_dispatch"]["inputs"]
    assert set(inputs) == {"publish", "models"}
    assert inputs["publish"]["type"] == "boolean" and inputs["publish"]["default"] is True
    assert inputs["models"]["type"] == "choice"
    assert inputs["models"]["default"] == " ".join(retrain.MODELS)
    assert set(inputs["models"]["options"]) == {" ".join(retrain.MODELS), *retrain.MODELS}


def test_job_settings(workflow, job):
    assert workflow["name"] == "Retrain"
    assert workflow["concurrency"] == {"group": "retrain", "cancel-in-progress": False}
    assert job["runs-on"] == "ubuntu-latest"
    assert job["environment"] == "retrain"
    assert job["permissions"] == {"contents": "write", "pull-requests": "write"}
    assert "permissions" not in workflow  # aucun droit en plus pour un éventuel autre job
    assert job["timeout-minutes"] < 360
    assert workflow["env"]["PYTHONUNBUFFERED"] == "1"


def test_checkout_is_a_local_branch_without_lfs(job):
    checkout = next(step for step in job["steps"] if step.get("uses", "").startswith("actions/checkout@"))
    options = checkout.get("with", {})
    assert options.get("lfs") is False
    assert "ref" not in options  # la branche qui lance le workflow, en branche locale
    assert options.get("persist-credentials", True) is not False  # le push de la branche en a besoin


def test_actions_are_those_of_the_ci(job):
    ci = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    for step in job["steps"]:
        if "uses" in step:
            assert step["uses"] in ci, step["uses"]


def test_the_dataset_is_never_pinned_here(text):
    assert "--pin" not in text


def test_secrets_only_come_from_the_secrets_context(workflow, job, text):
    assert set(re.findall(r"secrets\.(\w+)", text)) == SECRETS
    for where, env in all_envs(workflow, job):
        for name in SECRETS & set(env):
            assert env[name] == f"${{{{ secrets.{name} }}}}", (where, name)
    for step in job["steps"]:
        assert "secrets." not in step.get("run", ""), step.get("name")  # par l'environnement seulement


def test_the_stack_exchange_key_is_only_given_to_the_collection(workflow, job):
    collect = step_running(job, "tag-suggest-collect")
    holders = [where for where, env in all_envs(workflow, job) if "STACKEXCHANGE_KEY" in env]
    assert holders == [collect["name"]]


def test_the_hub_token_is_only_given_to_the_steps_that_use_the_private_dataset(workflow, job):
    for where, env in all_envs(workflow, job)[:2]:
        assert "HF_TOKEN" not in env, where
    for step in job["steps"]:
        run = step.get("run", "")
        needs = "tag-suggest-dataset" in run or "tag-suggest-retrain" in run
        assert ("HF_TOKEN" in step.get("env", {})) == needs, step.get("name")


def test_inputs_reach_the_scripts_through_the_environment(job):
    for step in job["steps"]:
        assert "${{" not in step.get("run", ""), step.get("name")


def test_steps_order(job):
    names = [step.get("name") for step in job["steps"]]
    order = [
        step_running(job, "tag-suggest-dataset download-state"),
        step_running(job, "tag-suggest-collect"),
        step_running(job, "tag-suggest-dataset publish-state"),
        step_running(job, "tag-suggest-prepare"),
        step_running(job, "tag-suggest-dataset publish"),
        step_with_id(job, "open-pr"),
        step_running(job, "tag-suggest-retrain"),
    ]
    positions = [names.index(step["name"]) for step in order]
    assert positions == sorted(positions)


def test_prepare_reads_the_historical_test_of_the_downloaded_classic_model(job):
    download = step_running(job, "tag-suggest-download")["run"]
    prepare = step_running(job, "tag-suggest-prepare")["run"]
    assert "--model classic" in download
    dest = re.search(r'--dest "([^"]+)"', download).group(1)
    assert f'--reference "{dest}/classic"' in prepare


@needs_bash
@pytest.mark.parametrize(
    ("key", "codes", "exit_code", "keys_seen"),
    [
        ("k", "0", 0, ["k"]),
        ("k", "3", 0, ["k"]),
        ("k", "2", 2, ["k"]),
        ("", "1", 1, [""]),  # sans clé, rien à réessayer
        ("k", "1 0", 0, ["k", "<absente>"]),  # clé refusée ou expirée : une fois sans elle
        ("k", "1 3", 0, ["k", "<absente>"]),
        ("k", "1 1", 1, ["k", "<absente>"]),
        ("k", "1 2", 2, ["k", "<absente>"]),
    ],
)
def test_collection_codes(job, tmp_path, key, codes, exit_code, keys_seen):
    run = run_step(step_running(job, "tag-suggest-collect"), tmp_path, {"STACKEXCHANGE_KEY": key}, codes)

    assert run.code == exit_code
    assert [call.split("|key=")[1] for call in run.uv_calls] == keys_seen
    assert all(call.startswith("run tag-suggest-collect --incremental|") for call in run.uv_calls)
    assert ("relancée sans clé" in run.summary) == (len(keys_seen) == 2)
    assert ("incomplète (code 3)" in run.summary) == codes.endswith("3")


def test_a_key_left_empty_is_no_key():
    # Le nouvel essai retire la clé ; une clé vide (secret absent) doit aussi compter comme absente.
    source = inspect.getsource(collect_cli.main)
    assert 'os.environ.get(KEY_VARIABLE, "").strip() or None' in source


def test_the_published_revision_is_read_from_what_dataset_publish_prints(job, monkeypatch, capsys):
    run = step_running(job, "tag-suggest-dataset publish")["run"]
    prefix = re.search(r"prefix='([^']+)'", run).group(1)
    assert r"s/^${prefix}\([0-9a-f]\{40\}\)\$/\1/p" in run
    assert 'echo "revision=$revision" >> "$GITHUB_OUTPUT"' in run

    sha = "0123456789abcdef0123456789abcdef01234567"
    monkeypatch.setattr(dataset_hub, "publish", lambda source, pin=False: sha)
    dataset_hub.main(["publish"])

    assert f"{prefix}{sha}" in capsys.readouterr().out.splitlines()


def test_both_pull_request_searches_ignore_forks(job):
    searches = [step for step in job["steps"] if "gh pr list" in step.get("run", "")]
    assert len(searches) == 2
    for step in searches:
        assert "--state open" in step["run"]
        assert re.search(r"--json [\w,]*isCrossRepository", step["run"])
        assert RETRAIN_PR_FILTER in step["run"]
    assert 'branch = f"retrain/' in inspect.getsource(release.propose)  # le préfixe des branches


@needs_bash
@pytest.mark.parametrize(("branches", "open_"), [("retrain/20270101-040000", "true"), ("", "false")])
def test_an_open_retrain_pull_request_stops_before_training(job, tmp_path, branches, open_):
    check = step_with_id(job, "open-pr")
    run = run_step(check, tmp_path, {"REVISION": "abc"}, gh_output=branches)

    assert run.code == 0
    assert f"open={open_}" in run.output
    assert ("retrain/20270101-040000" in run.summary) == bool(branches)
    assert step_running(job, "tag-suggest-retrain")["if"] == "steps.open-pr.outputs.open == 'false'"


def test_retrain_options(job):
    step = step_running(job, "tag-suggest-retrain")
    run, env = step["run"], step["env"]
    assert '--summary "$GITHUB_STEP_SUMMARY"' in run
    assert env["REVISION"] == "${{ steps.publish.outputs.revision }}"
    assert env["BASE"] == "${{ github.ref_name }}"
    assert env["DEFAULT_BRANCH"] == "${{ github.event.repository.default_branch }}"
    assert env["GH_TOKEN"] == "${{ github.token }}"
    assert env["MODELS"] == "${{ inputs.models }}"
    # Sous schedule, inputs.publish est vide (et `null == false` est vrai dans les expressions) : publier.
    assert job["env"]["PUBLISH"] == "${{ github.event_name != 'workflow_dispatch' || inputs.publish }}"


RETRAIN_ENV = {"REVISION": "f" * 40, "DEFAULT_BRANCH": "main", "MODELS": ""}


@needs_bash
@pytest.mark.parametrize(
    ("publish", "base", "models", "expected"),
    [
        (
            "true",
            "main",
            "",
            "--models classic bert --dataset-revision {rev} --summary {summary} --base main",
        ),
        ("true", "main", "classic bert", "--models classic bert"),
        ("true", "main", "bert", "--models bert --dataset-revision"),
        ("false", "main", "classic", "--models classic --dataset-revision"),
        ("false", "dev", "", "--base dev --no-publish"),  # un essai, depuis n'importe quelle branche
    ],
)
def test_retrain_command(job, tmp_path, publish, base, models, expected):
    env = {**RETRAIN_ENV, "PUBLISH": publish, "BASE": base, "MODELS": models}
    run = run_step(step_running(job, "tag-suggest-retrain"), tmp_path, env)

    assert run.code == 0
    [call] = run.uv_calls
    command = call.split("|")[0]
    summary = (tmp_path / "summary.txt").as_posix()
    assert command.startswith("run tag-suggest-retrain ")
    assert expected.format(rev="f" * 40, summary=summary) in command
    assert command.endswith("--no-publish") == (publish == "false")


@needs_bash
@pytest.mark.parametrize(("publish", "models"), [("", ""), ("true", "tout"), ("vrai", "")])
def test_unexpected_inputs_stop_before_training(job, tmp_path, publish, models):
    env = {**RETRAIN_ENV, "PUBLISH": publish, "BASE": "main", "MODELS": models}
    run = run_step(step_running(job, "tag-suggest-retrain"), tmp_path, env)

    assert run.code == 1 and "::error::" in run.stdout
    assert run.uv_calls == []


@needs_bash
def test_publishing_only_from_the_default_branch(job, tmp_path):
    env = {**RETRAIN_ENV, "PUBLISH": "true", "BASE": "dev"}
    run = run_step(step_running(job, "tag-suggest-retrain"), tmp_path, env)

    assert run.code == 1
    assert "::error title=Publication refusée::" in run.stdout and "main" in run.stdout
    assert run.uv_calls == []


def test_the_approval_reminder_only_follows_a_publishing_retrain(job):
    reminder = job["steps"][-1]
    assert "gh pr list" in reminder["run"]
    assert reminder["if"] == "steps.retrain.outcome == 'success' && env.PUBLISH == 'true'"
    assert step_running(job, "tag-suggest-retrain")["id"] == "retrain"
    assert reminder["env"] == {"GH_TOKEN": "${{ github.token }}"}


@needs_bash
@pytest.mark.parametrize("url", ["https://github.com/o/r/pull/7", ""])
def test_the_approval_reminder_links_the_pull_request(job, tmp_path, url):
    run = run_step(job["steps"][-1], tmp_path, {}, gh_output=url)

    assert run.code == 0
    if url:
        assert url in run.summary and "« Approve workflows to run »" in run.summary
        assert "merge" in run.summary
    else:
        assert run.summary == ""


def test_retrain_accepts_the_options_of_the_workflow(capsys):
    with pytest.raises(SystemExit) as stop:
        retrain_cli.main(["--help"])
    assert stop.value.code == 0
    help_text = capsys.readouterr().out
    for option in ("--models", "--dataset-revision", "--summary", "--base", "--no-publish"):
        assert option in help_text
