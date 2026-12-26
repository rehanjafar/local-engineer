from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
import time
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import (
    activity,
    assistant,
    checks,
    dataset,
    evaluate,
    macos,
    manifest,
    memory,
    models,
    portable,
    repo,
    worker,
    workflows,
)
from .store import Store, WorkerBusy, home


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description="Local engineering tasks and portable checkpoints")
    sub = cli.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor")
    sub.add_parser("activity", help="Show the Mini’s current activity")
    sub.add_parser("dashboard", help="List configured projects and recent tasks for the Mini")
    sub.add_parser("history", help="Show recent assistant conversations")
    sub.add_parser("clear", help="Clear assistant conversation memory")
    memory_folder = sub.add_parser("memory-folder", help="Show or configure a synced folder for assistant history")
    memory_folder.add_argument("path", nargs="?", type=Path)
    ask = sub.add_parser("ask", help="Ask how to use Engineer or start a local chat")
    ask.add_argument("question", nargs="?")
    ask.add_argument("--clipboard", action="store_true", help="Share copied text with this question")
    ask.add_argument("--speak", action="store_true", help="Read the response out loud on macOS")
    ask.add_argument("--model")
    window = sub.add_parser("assistant", help="Open a Mac dialog for typing or dictation")
    window.add_argument("--speak", action="store_true")
    window.add_argument("--model")
    smoke = sub.add_parser("model-smoke", help="Test local inference and JSON output")
    smoke.add_argument("models", nargs="+")
    bench = sub.add_parser(
        "eval",
        aliases=["model-eval"],
        help="Evaluate local models across the 20-task stratified suite and emit Markdown/JSON leaderboards or ablations",
    )
    bench.add_argument("models", nargs="*", help="Installed Ollama model tags (or omit with --mock)")
    bench.add_argument("--mock", action="store_true", help="Run deterministic offline mock profiles through the real Git/check pipeline")
    bench.add_argument("--split", choices=["all", "dev", "heldout-test"], default="all", help="Benchmark split (default: all; ablation defaults to heldout-test)")
    bench.add_argument("--category", action="append", choices=list(evaluate.CATEGORIES), help="Filter by benchmark category")
    bench.add_argument("--fixture", action="append", choices=[fixture["name"] for fixture in evaluate.SUITE], help="Filter to specific task(s)")
    bench.add_argument("--ablation", action="store_true", help="Run 3-arm ablation (Base 0-repair vs Base + Repair vs LoRA + Repair)")
    bench.add_argument("--finetuned-model", help="Fine-tuned Ollama model tag for the 3rd ablation arm")
    bench.add_argument("--backend", default="local", help="Check backend: local (default), macos, or a Docker image")
    bench.add_argument("--format", choices=["markdown", "json"], default="markdown", dest="output_format")
    bench.add_argument("--out-json", type=Path, help="Write full structured JSON benchmark report to this path")
    bench.add_argument("--out-md", type=Path, help="Write Markdown leaderboard or ablation report to this path")
    bench.add_argument("--max-repairs", type=int, default=worker.DEFAULT_MAX_REPAIRS)
    bench.add_argument("--temperature", type=float, default=models.DEFAULT_TEMPERATURE)
    bench.add_argument("--seed", type=int, default=models.DEFAULT_SEED)
    bench.add_argument("--check-timeout", type=float, default=30.0)
    brief = sub.add_parser("brief", help="Discover stack and check commands without inference")
    brief.add_argument("directory", type=Path)
    baseline = sub.add_parser("baseline", help="Run an existing check on a trusted committed repository")
    baseline.add_argument("directory", type=Path)
    baseline.add_argument("check")
    baseline.add_argument(
        "--reuse-deps",
        action="store_true",
        help="Copy installed node_modules into the temporary project",
    )
    register = sub.add_parser("register")
    register.add_argument("name")
    register.add_argument("directory", type=Path)
    attach = sub.add_parser("attach", help="Add a Git project without replacing an existing configuration")
    attach.add_argument("directory", type=Path)
    register.add_argument(
        "--check",
        action="append",
        default=[],
        help='JSON argv, e.g. \'["python","-m","unittest","discover"]\'',
    )
    engine = register.add_mutually_exclusive_group()
    engine.add_argument("--image", help="Already installed Docker image")
    engine.add_argument("--native-checks", action="store_true", help="Use the restricted macOS check runner")
    engine.add_argument(
        "--local-checks",
        action="store_true",
        help="Use the cross-platform isolated local subprocess check runner",
    )
    queue = sub.add_parser("queue")
    queue.add_argument("project")
    queue.add_argument("objective")
    queue.add_argument("--mode", choices=["edit", "inspect", "check", "manage"], default="edit")
    queue.add_argument("--model")
    queue.add_argument("--priority", type=int, default=0)
    queue.add_argument("--depends")
    queue.add_argument("--workflow", choices=list(workflows.OBJECTIVES))
    queue.add_argument("--focus", action="append", default=[], metavar="PATH")
    queue.add_argument("--recipe", help="Include a saved recipe in this task")
    queue.add_argument("--run", action="store_true", help="Run this task after adding it to the queue")
    queue.add_argument("--max-repairs", type=int, default=None, help="Maximum check-repair iterations (0-5)")
    queue.add_argument("--temperature", type=float, default=models.DEFAULT_TEMPERATURE)
    queue.add_argument("--seed", type=int, default=models.DEFAULT_SEED)
    queue.add_argument("--allow-tests", action="store_true", help="Allow edits to test files when running")
    queue.add_argument("--check-timeout", type=float, default=None, help="Per-check timeout in seconds")
    observe = sub.add_parser("observe", help="Queue a read-only review when a registered Git HEAD changes")
    observe.add_argument("project")
    observe.add_argument("objective")
    observe.add_argument("--watch", action="store_true")
    observe.add_argument("--interval", type=int, default=30)
    run = sub.add_parser("run")
    run.add_argument("id", nargs="?")
    run.add_argument("--drain", action="store_true")
    run.add_argument("--watch", action="store_true", help="Wait for newly queued tasks")
    run.add_argument("--max-repairs", type=int, default=None, help="Maximum check-repair iterations (0-5)")
    run.add_argument("--temperature", type=float, default=models.DEFAULT_TEMPERATURE)
    run.add_argument("--seed", type=int, default=models.DEFAULT_SEED)
    run.add_argument("--allow-tests", action="store_true", help="Allow edits to test files")
    run.add_argument("--check-timeout", type=float, default=None, help="Per-check timeout in seconds")
    for name in ("status", "review"):
        command = sub.add_parser(name)
        command.add_argument("id", nargs="?" if name == "status" else None)
        if name == "review":
            command.add_argument("--markdown", action="store_true")
    show_manifest = sub.add_parser("manifest", help="Print the verified deterministic run manifest for a task")
    show_manifest.add_argument("id")
    show_manifest.add_argument("--path", action="store_true", help="Print only the manifest file path")
    replay_cmd = sub.add_parser(
        "replay",
        help="Deterministically replay checks or inference from a recorded task ID or manifest file",
    )
    replay_cmd.add_argument("target", help="Task ID or path to a .manifest.json file")
    replay_cmd.add_argument(
        "--mode",
        choices=["checks", "inference"],
        default="checks",
        help="Replay recorded patch checks (default) or re-run inference with pinned parameters",
    )
    replay_cmd.add_argument("--repo", type=Path, help="Override repository path for standalone manifest files")
    replay_cmd.add_argument("--check-timeout", type=float, default=None, help="Per-check timeout in seconds")
    ds = sub.add_parser("dataset", help="Build leakage-checked SFT/DPO datasets from verified run manifests")
    ds_sub = ds.add_subparsers(dest="dataset_command", required=True)
    ds_build = ds_sub.add_parser("build", help="Export sft.jsonl, dpo.jsonl, and dataset_card.json")
    ds_build.add_argument("--out", type=Path, required=True, help="Output directory for JSONL and dataset_card.json")
    ds_build.add_argument(
        "--manifests",
        type=Path,
        action="append",
        default=[],
        help="Additional manifest directory to scan (repeatable)",
    )
    ds_build.add_argument("--state", type=Path, help="Override ENGINEER_HOME state directory to scan")
    ds_build.add_argument("--exclude-id", action="append", default=[], help="Extra task IDs to exclude")
    ds_build.add_argument(
        "--include-v1-fallback",
        action="store_true",
        help="Allow v1 manifests without stored prompts to emit minimal SFT fallback records",
    )
    for name, description in (
        ("pause", "Keep a queued job from starting"),
        ("resume", "Put a paused job back into the queue"),
        ("cancel", "Cancel a queued or paused job"),
    ):
        action = sub.add_parser(name, help=description)
        action.add_argument("id")
    recover = sub.add_parser("recover", help="Requeue a blocked, failed or interrupted job")
    recover.add_argument("id")
    recover.add_argument("--worker-stopped", action="store_true")
    note = sub.add_parser("note")
    note.add_argument("project")
    note.add_argument("label")
    note.add_argument("body", nargs="?")
    save_recipe = sub.add_parser("save-recipe", help="Save instructions derived from a verified patch")
    save_recipe.add_argument("id")
    save_recipe.add_argument("name")
    save_recipe.add_argument("instructions")
    recipes = sub.add_parser("recipes", help="List saved engineering recipes")
    recipes.add_argument("name", nargs="?")
    checkpoint = sub.add_parser("checkpoint")
    checkpoint.add_argument("archive", type=Path)
    checkpoint.add_argument("--recipient", help="Encrypt an .age checkpoint to an age public key")
    checkpoint.add_argument(
        "--include-history",
        action="store_true",
        help="Include recent conversation memory in an encrypted checkpoint",
    )
    restore = sub.add_parser("restore")
    restore.add_argument("archive", type=Path)
    restore.add_argument("new_state_directory", type=Path)
    restore.add_argument("--identity", type=Path, help="Read the age private key from this file")
    model = sub.add_parser("copy-model")
    model.add_argument("tag")
    model.add_argument("destination", type=Path)
    model.add_argument(
        "--source",
        type=Path,
        default=Path(os.environ.get("OLLAMA_MODELS", Path.home() / ".ollama" / "models")),
    )
    install = sub.add_parser("install-usb")
    install.add_argument("volume", type=Path)
    install.add_argument("--model")
    install.add_argument("--source", type=Path, default=model.get_default("source"))
    windows = sub.add_parser("install-windows", help="Install a Windows launcher without enabling startup")
    windows.add_argument("--destination", type=Path, help="A fresh toolkit folder, optional")
    verify = sub.add_parser("verify-usb", help="Check the toolkit files in a portable package")
    verify.add_argument("directory", type=Path)
    return cli


def emit(item: Any) -> None:
    print(json.dumps(item, indent=2, ensure_ascii=True), flush=True)


def doctor() -> None:
    detail: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "state": str(home()),
        "git": shutil.which("git"),
        "git_version": repo.git_version(),
        "ollama": shutil.which("ollama"),
        "ollama_version": models.server_version(),
        "docker": shutil.which("docker"),
        "age": shutil.which("age"),
    }
    try:
        detail["local_models"] = list(models.installed())
    except ValueError as exc:
        detail["ollama_status"] = str(exc)
    cached = Path(os.environ.get("OLLAMA_MODELS", Path.home() / ".ollama" / "models"))
    registry = cached / "manifests" / "registry.ollama.ai"
    detail["cached_model_tags"] = sorted(
        f"{'' if rel.parts[0] == 'library' else rel.parts[0] + '/'}{rel.parts[1]}:{rel.parts[2]}"
        for path in registry.glob("*/*/*")
        if path.is_file()
        for rel in [path.relative_to(registry)]
    )
    emit(detail)


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    command = args.command
    if command == "activity":
        print(activity.current())
        return 0
    if command == "history":
        emit(memory.snapshot())
        return 0
    if command == "clear":
        memory.clear()
        print("Conversation memory cleared.")
        return 0
    if command == "memory-folder":
        print(memory.configure(args.path) if args.path else memory.folder())
        return 0
    if command == "ask":
        assistant.terminal(args.question, clipboard=args.clipboard, read_aloud=args.speak, model=args.model)
        return 0
    if command == "assistant":
        assistant.window(read_aloud=args.speak, model=args.model)
        return 0
    if command in {"eval", "model-eval"}:
        eval_backend = evaluate.resolve_backend(args.backend)
        if args.ablation:
            effective_split = "heldout-test" if args.split == "all" and not args.fixture else args.split
            selected = evaluate.select_fixtures(
                split=effective_split,
                categories=args.category,
                names=args.fixture,
            )
            base_tag = args.models[0] if args.models else None
            ft_tag = args.finetuned_model or (args.models[1] if len(args.models) > 1 else None)
            report = evaluate.run_ablation(
                base_model=base_tag,
                finetuned_model=ft_tag,
                fixtures=selected,
                split=effective_split,
                backend=eval_backend,
                max_repairs=args.max_repairs,
                temperature=args.temperature,
                seed=args.seed,
                mock=args.mock,
                timeout=args.check_timeout,
            )
            markdown_table = evaluate.render_ablation_markdown(report)
            passed_any = any(arm["passed"] > 0 for arm in report["arms"])
        else:
            selected = evaluate.select_fixtures(
                split=args.split,
                categories=args.category,
                names=args.fixture,
            )
            report = evaluate.run_benchmark(
                args.models,
                fixtures=selected,
                split=args.split,
                backend=eval_backend,
                max_repairs=args.max_repairs,
                temperature=args.temperature,
                seed=args.seed,
                mock=args.mock,
                timeout=args.check_timeout,
            )
            markdown_table = evaluate.render_markdown(report)
            passed_any = any(row["passed"] > 0 for row in report["leaderboard"])
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        if args.out_md:
            args.out_md.parent.mkdir(parents=True, exist_ok=True)
            args.out_md.write_text(markdown_table, encoding="utf-8")
        if args.output_format == "json":
            emit(report)
        else:
            print(markdown_table, end="", flush=True)
        return 0 if passed_any else 1
    if command == "model-smoke":
        results = models.smoke(args.models)
        emit(results)
        return int(any(row["status"] != "passed" for row in results))
    if command == "dataset" and args.dataset_command == "build":
        state_dir = args.state.resolve() if args.state else home()
        card = dataset.build_dataset(
            args.out,
            manifests_dirs=args.manifests,
            store_dir=state_dir,
            extra_excluded_ids=args.exclude_id,
            include_v1_fallback=args.include_v1_fallback,
        )
        emit(card)
        return 0
    if command == "doctor":
        doctor()
        return 0
    if command == "restore":
        emit(
            {
                "state": str(
                    portable.restore(args.archive, args.new_state_directory.resolve(), identity=args.identity)
                )
            }
        )
        return 0
    if command == "copy-model":
        emit(portable.copy_model(args.source, args.destination, args.tag))
        return 0
    if command == "install-usb":
        emit(portable.install_usb(args.volume, args.source, args.model))
        return 0
    if command == "install-windows":
        if os.name != "nt":
            raise ValueError("Run install-windows on Windows; use start-macos.command on the Mac")
        local = os.environ.get("LOCALAPPDATA")
        if not args.destination and not local:
            raise ValueError("LOCALAPPDATA is not set; pass a fresh --destination")
        destination = args.destination or Path(local or "") / "Programs" / "Local Engineer Toolkit"
        emit(portable.install_windows(destination))
        return 0
    if command == "verify-usb":
        emit(portable.verify_usb(args.directory))
        return 0
    if command == "brief":
        emit(workflows.inspect(args.directory))
        return 0
    if command == "baseline":
        result = workflows.baseline(args.directory, args.check, args.reuse_deps)
        emit(result)
        return 0 if result["exit"] == 0 else 1
    store = Store()
    if command == "dashboard":
        emit(store.dashboard())
    elif command in {"attach", "register"}:
        directory = args.directory.resolve(strict=True)
        repo.revision(directory)
        root = Path(os.fsdecode(repo.git(directory, "rev-parse", "--show-toplevel").rstrip(b"\n"))).resolve()
        if command == "attach":
            emit({"project": store.attach(root), "repository": str(root)})
            return 0
        try:
            contracts = [json.loads(value) for value in args.check]
        except ValueError as exc:
            raise ValueError("Every --check must be a valid JSON array of argument strings") from exc
        if any(
            not isinstance(row, list)
            or not row
            or len(row) > 50
            or any(not isinstance(arg, str) or "\0" in arg or not arg for arg in row)
            for row in contracts
        ):
            raise ValueError("Every check must be a JSON array of nonempty argument strings")
        if args.image and (args.image.startswith("-") or any(c.isspace() for c in args.image)):
            raise ValueError("Invalid Docker image name")
        backend = (
            macos.BACKEND
            if args.native_checks
            else checks.LOCAL_BACKEND
            if args.local_checks
            else args.image
        )
        store.register(args.name, root, contracts, backend)
        emit({"project": args.name, "repository": str(root), "checks": contracts})
    elif command == "queue":
        project = store.project(args.project)
        if not project["path"] or not args.objective.strip() or len(args.objective) > 3000:
            raise ValueError("Supply a scoped objective and reconnect the repository if imported")
        if args.depends and not store.tasks(args.depends):
            raise ValueError("Unknown prerequisite task")
        base = repo.revision(project["path"])
        names = repo.snapshot(project["path"], base) if args.focus else {}
        if len(args.focus) > 6 or any(path not in names for path in args.focus):
            raise ValueError("Choose up to six supported files tracked at HEAD for --focus")
        wt_status = repo.working_tree_status(project["path"], args.focus)
        objective = args.objective
        if args.workflow:
            objective += "\n" + workflows.OBJECTIVES[args.workflow]
        if args.recipe:
            recipes = store.recipes(args.recipe)
            if not recipes:
                raise ValueError("Unknown recipe")
            objective += "\nReference recipe (verify it applies here): " + recipes[0]["instructions"]
        mode = "inspect" if args.workflow == "review" and args.mode != "manage" else args.mode
        task_id = store.enqueue(
            args.project,
            base,
            objective,
            mode,
            args.model,
            args.priority,
            args.depends,
            args.focus,
        )
        receipt: dict[str, Any] = {"id": task_id, "status": store.tasks(task_id)[0]["status"]}
        if wt_status["warnings"]:
            receipt["warnings"] = wt_status["warnings"]
        emit(receipt)
        if args.run:
            run_result = worker.run(
                store,
                task_id,
                max_repairs=args.max_repairs,
                temperature=args.temperature,
                seed=args.seed,
                allow_tests=args.allow_tests,
                check_timeout=args.check_timeout,
            )
            if run_result is None:
                raise ValueError(store.task_unavailable(task_id))
            emit(run_result)
            return int(run_result["status"] in {"blocked", "failed"})
    elif command == "observe":
        project = store.project(args.project)
        if not project["path"] or not args.objective.strip() or len(args.objective) > 3000 or args.interval < 5:
            raise ValueError("Supply a registered project, scoped objective and interval of at least five seconds")
        while True:
            event = store.observe(args.project, repo.revision(project["path"]), args.objective)
            if event["status"] != "unchanged" or not args.watch:
                emit(event)
            if not args.watch:
                return 0
            time.sleep(args.interval)
    elif command == "run":
        if args.id and (args.drain or args.watch):
            raise ValueError("Choose a specific task, drain, or watch")
        exit_code = 0
        while True:
            try:
                run_result = worker.run(
                    store,
                    args.id,
                    max_repairs=args.max_repairs,
                    temperature=args.temperature,
                    seed=args.seed,
                    allow_tests=args.allow_tests,
                    check_timeout=args.check_timeout,
                )
            except WorkerBusy:
                if not args.watch:
                    raise
                time.sleep(3)
                continue
            if run_result:
                emit(run_result)
                if run_result["status"] in {"blocked", "failed"}:
                    exit_code = 1
            if not run_result and args.id:
                raise ValueError(store.task_unavailable(args.id))
            if not (args.drain or args.watch) or (not run_result and not args.watch):
                return exit_code if run_result or args.drain else 1
            if not run_result:
                time.sleep(3)
    elif command == "manifest":
        rows = store.tasks(args.id)
        if not rows or not rows[0]["result"]:
            raise ValueError("Task has no completed run manifest")
        task_result = json.loads(rows[0]["result"])
        mname = task_result.get("manifest")
        if not mname:
            raise ValueError("Task does not have a recorded run manifest")
        mpath = store.home / "manifests" / mname
        data = manifest.load_manifest(mpath, expected_sha256=task_result.get("manifest_sha256"))
        if args.path:
            print(mpath)
        else:
            emit(data)
    elif command == "replay":
        candidate_path = Path(args.target)
        replay_contracts: list[list[str]] = []
        replay_backend: str | None = None
        repo_path: Path | None = args.repo
        if candidate_path.is_file():
            loaded_manifest = manifest.load_manifest(candidate_path)
            project_name = loaded_manifest.get("project")
            if isinstance(project_name, str):
                try:
                    proj = store.project(project_name)
                    replay_contracts = json.loads(proj["checks"])
                    replay_backend = proj["image"]
                    if repo_path is None and proj["path"]:
                        repo_path = Path(proj["path"])
                except ValueError:
                    pass
        else:
            rows = store.tasks(args.target)
            if not rows or not rows[0]["result"]:
                raise ValueError(f"Unknown task or manifest file: {args.target}")
            task_result = json.loads(rows[0]["result"])
            mname = task_result.get("manifest")
            if not mname:
                raise ValueError(f"Task {args.target} has no recorded run manifest")
            loaded_manifest = manifest.load_manifest(
                store.home / "manifests" / mname,
                expected_sha256=task_result.get("manifest_sha256"),
            )
            proj = store.project(rows[0]["project"])
            replay_contracts = json.loads(proj["checks"])
            replay_backend = proj["image"]
            if repo_path is None and proj["path"]:
                repo_path = Path(proj["path"])
        if repo_path is None:
            raise ValueError("Specify --repo PATH or register the project before replaying")
        if args.mode == "checks":
            replay_result = manifest.replay_checks(
                loaded_manifest,
                repo_path,
                contracts=replay_contracts,
                backend=replay_backend,
                timeout=args.check_timeout,
            )
            emit(replay_result)
            return 0 if replay_result["deterministic_match"] else 1
        replay_result = manifest.replay_inference(
            loaded_manifest,
            repo_path,
            contracts=replay_contracts,
            backend=replay_backend,
            timeout=args.check_timeout,
        )
        emit(replay_result)
        return 0 if replay_result["patch_exact_match"] else 1
    elif command in {"status", "review"}:
        rows = store.tasks(args.id)
        for row in rows:
            row["result"] = json.loads(row["result"]) if row["result"] else None
        if command == "review":
            if not rows:
                raise ValueError("Unknown task")
            task_result = rows[0]["result"]
            if task_result and task_result.get("patch"):
                path = store.home / "patches" / task_result["patch"]
                if portable.file_digest(path) != task_result["sha256"]:
                    raise ValueError("Patch checksum changed")
                rows[0]["patch_path"] = str(path)
        if command == "review" and args.markdown:
            print(workflows.markdown(rows[0]))
        else:
            emit(rows)
    elif command in {"pause", "resume", "cancel"}:
        emit({"id": args.id, "status": store.change_queued(args.id, command)})
    elif command == "recover":
        store.recover(args.id, args.worker_stopped)
        emit({"id": args.id, "status": "queued"})
    elif command == "note":
        if args.body is not None:
            store.note(args.project, args.label, args.body)
        emit(store.notes(args.project))
    elif command == "save-recipe":
        rows = store.tasks(args.id)
        if not rows or rows[0]["status"] != "verified" or not rows[0]["result"]:
            raise ValueError("Provide a verified patch task")
        if (
            not args.name.strip()
            or len(args.name) > 80
            or not args.instructions.strip()
            or len(args.instructions) > 1200
        ):
            raise ValueError("Provide a short recipe name and concrete instructions")
        row = rows[0]
        task_result = json.loads(row["result"])
        if (
            not task_result.get("patch")
            or portable.file_digest(store.home / "patches" / task_result["patch"]) != task_result.get("sha256")
        ):
            raise ValueError("The verified patch is missing or its checksum changed")
        provenance = {"project": row["project"], "base": row["base"], "sha256": task_result["sha256"]}
        store.save_recipe(args.name, args.id, args.instructions, provenance)
        emit(store.recipes(args.name)[0])
    elif command == "recipes":
        emit(store.recipes(args.name))
    elif command == "checkpoint":
        emit(
            {
                "checkpoint": str(
                    portable.export(
                        store,
                        args.archive,
                        recipient=args.recipient,
                        include_history=args.include_history,
                    )
                )
            }
        )
    return 0


def cli_main() -> None:
    try:
        sys.exit(main())
    except worker.WorkerTerminated:
        sys.exit(143)
    except KeyboardInterrupt:
        sys.exit(130)
    except (ValueError, OSError, KeyError, zipfile.BadZipFile) as exc:
        print(f"engineer: {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    cli_main()
