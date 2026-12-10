# Local Engineer

Local Engineer is an experimental local-first maintenance CLI. It queues tasks against Git commits and asks a local Ollama model to suggest edits. When the model produces a valid edit, the worker exports a Git patch for review. It does not apply the patch to your working tree. Python 3.11+ and Git are required. The CLI has no Python package dependencies.

The CLI test suite exercises the queue, the local HTTP request, diff generation and application, review, and checkpoint restore with an Ollama test fixture. That fixture does not test model quality or performance. Before relying on a model, use `model-smoke` and try a small task in a disposable repository, then inspect the resulting diff. Docker, the restricted macOS verifier, and the native Mac/Windows interfaces need separate checks on a supported host.

Optional extras include a Windows worker that runs at sign-in, a Mac Mini with chat and a task panel, and encrypted checkpoints for carrying work and optional recent chat between machines.

Install the Mini with `./install-mini.command` on macOS 14 or later with the Swift
toolchain available. Open **Engineer Mini** from your user Applications folder. The task panel can pause, resume, or cancel queued work and shows whether a finished run produced a review patch, passed its checks, or was blocked.

## Terminal workbench

```sh
./start-macos.command workbench /path/to/repo
python3 -m engineer workbench /path/to/repo
```

On Windows use `start-windows.cmd workbench C:\path\to\repo`. Leave out the path to select a registered project or attach a checkout from the workbench.

- **n** creates a task and shows the available local Ollama models. Choose inspect for read-only work, edit for a review patch, or check to run configured checks.
- **r** runs the selected job. **v** opens its summary, check status and patch location. **d** previews up to 160 lines of the checksum-verified diff without leaving the terminal. Open the patch file for the rest. Neither command applies the patch.
- **j** switches the active project; **f** toggles between all recent tasks and the selected project’s own recent tasks.
- **p** pauses or resumes queued work; **c** confirms cancellation; **k** retries a blocked, failed or review task. Retrying a task in review asks before replacing its current report. Use the separate `recover --worker-stopped` command after a hard kill.
- **m** checks which models are available. **q** exits. Commands are typed and confirmed with Enter, so this also works in plain terminals and over SSH.

The workbench uses the same queue and status as the Mini and the scriptable commands below. It works without extra Python packages. Attaching a project does not configure a verifier; use `register --check` and a verifier before trusting a task's checks.

## Start the toolkit

From this folder, run `./start-macos.command doctor`. On Windows, run `start-windows.cmd doctor` from a terminal. The examples below use the equivalent cross-platform command `python3 -m engineer`. On Windows use `py -3 -m engineer` when Python Launcher is installed.

Start Ollama locally if it is not already running. For a terminal-owned Ollama server on macOS:

```sh
OLLAMA_NO_CLOUD=1 ollama serve
```

From your regular Mac Terminal, confirm that Ollama responds and try the installed models one at a time:

```sh
ollama list
./start-macos.command model-smoke qwen3.5:9b gpt-oss:20b
```

The default selects the first installed model on the built-in preference list, starting with Qwen3.5 9B. Pass `--model TAG` to select a model shown by `ollama list`. The smoke check measures connectivity and a basic JSON response, not the quality of proposed patches. If you run a second local Ollama server, set `ENGINEER_OLLAMA_PORT` to its port; the host remains `127.0.0.1`.

Model downloads are separate from running tasks. The worker does not pull models or fall back to a hosted provider. Start Ollama in local-only mode if you want the server itself to stay offline.

```sh
python3 -m engineer register my-app /path/to/repo
python3 -m engineer note my-app architecture 'Put framework-independent logic in src/core.'
python3 -m engineer queue my-app 'Fix the rounding of the displayed cart subtotal. Keep the existing pricing contract.'
python3 -m engineer run --drain
python3 -m engineer status
python3 -m engineer review TASK_ID
```

Jobs carry a pinned Git commit. Review the result against that commit and inspect its diff before applying it. Use `git apply --check /path/to/task.patch` to check if a patch applies to your current tree. The system doesn't use uncommitted files as model context. The patch generator works in a temporary Git repository and exports a patch without writing to your repository.

From a fresh Windows checkout, run `start-windows.cmd install-windows` to copy the toolkit into `%LOCALAPPDATA%\Programs\Local Engineer Toolkit`. This creates `engineer.cmd` and leaves the startup worker off. The installer will not overwrite an existing toolkit; you can always use the launcher directly from an updated checkout.

The optional **Local Engineer Worker** scheduled task runs the local queue while you’re signed in and the computer is awake. From the stationary installation at the default location, run `install-windows-worker.ps1` only if you want it to start at sign-in. Add jobs without `--run` to leave them for the worker. Open Task Scheduler to check or stop the worker.

Use `--mode inspect` for read-only repository analysis and `--mode check` for project verification without inference. Pass `--priority` and `--depends TASK_ID` to order work. Prerequisites must be verified or completed; a cancelled prerequisite will not unlock dependent jobs.

- `python3 -m engineer pause TASK_ID` holds a queued job without losing it. `resume TASK_ID` makes it runnable again.
- `python3 -m engineer cancel TASK_ID` cancels a queued or paused job. Neither pause nor cancel interrupts active work.
- `run --watch` waits for runnable tasks. Ctrl+C or SIGTERM on macOS/Linux stops the worker and leaves an active task blocked, with a reason visible in `review`.
- `recover TASK_ID` requeues a blocked, failed or review job. After a hard kill or forced shutdown leaves a job marked running, confirm that its worker has stopped, then use `recover TASK_ID --worker-stopped`. A worker holding the state lock cannot be overridden. Update all launchers sharing an `ENGINEER_HOME` together; do not share an active state directory over a network filesystem.

## Verification

For a trusted project, register a check and an already installed Docker image. This example assumes the image can run Python tests against a source tree with no additional dependency installation.

```sh
python3 -m engineer register my-app /path/to/repo --image python:3.12-slim \
  --check '["python","-m","unittest","discover","-s","tests"]'
```

Use only check commands and images you control. The verifier mounts a disposable repository snapshot read-only and executes without a network or host credentials. Use `/tmp` for disposable output. For Node or Playwright, supply an image with the pinned project tools, dependencies and browser already installed, and configure a check suited to that image. Git submodules, symlinks, huge repositories and checks that require writing in the source tree can need a separate setup.

The report includes the check output for the base commit and the proposed patch. A passing candidate check marks a patch `verified`. That status only means the configured check commands exited successfully. Confirm that your commands actually discover tests and cover the stated task. When checks are missing or unavailable, the patch is marked `review`. Test or syntax failures do not count as verified. Checks run only from the list registered by the user. Model output provides source edits and a summary, never a command to execute.

## USB handoff

Install the toolkit and an existing local model onto the USB in one command:

```sh
./start-macos.command install-usb '/Volumes/Flash Drive' --model qwen3.5:9b
```

Omit `--model` if you only want the toolkit. The installer creates a fresh `LocalEngineering` folder and reserves at least 12 GB for other files. The bundle includes the Mac and Windows launchers and the Mac Mini installer. Run `verify-usb PATH_TO_LocalEngineering` with a trusted host copy to check the bundled toolkit files against its manifest. On a Mac with Python 3.11 or newer and Swift installed, run the bundled `install-mini.command` to install the Mini and the permanent `engineer` launcher. On Windows, use the bundled `start-windows.cmd`. Every host needs Python, Git and Ollama for model work. Keep the active queue, work files and model cache on the internal SSD. Set `ENGINEER_HOME` to select a different local state directory.

Export a checkpoint from the active host after draining its queue. On the receiving host, restore to a fresh **local** directory and re-register each repository with its local path and verification commands. The checkpoint carries task history, project notes, recipes and referenced patches. Patches retain their commit IDs, so their base commits must exist in the receiving clone. Add `--include-history` to carry recent chat in the encrypted checkpoint as well.

```sh
engineer checkpoint '/Volumes/Flash Drive/LocalEngineering/handoff-01.zip.age'
engineer restore handoff-01.zip.age /path/to/new-local-state
```

Use an `.age` suffix to encrypt with a passphrase prompted by age. Install [age](https://github.com/FiloSottile/age#installation) on both hosts. To use an existing age key, pass `--recipient PUBLIC_KEY` when exporting and `--identity /path/to/key.txt` when restoring. Keep the passphrase or private key off the drive. Plain `.zip` checkpoints are still supported and contain readable data.

To pack a model explicitly, use `python3 -m engineer copy-model mimo-v2.6:9b /path/to/usb/models`. This copies that model's verified blobs and manifest from your Ollama cache. Use the same command with `--source /path/to/usb/models` and the receiving host's model cache as the destination to stage them locally. Choose model artifacts compatible with both Ollama installations. Free space, file-size limits and backend support vary by host and drive.

## Evaluation

Queue identical tasks and base commits with two explicit `--model` tags. Compare check results, patch quality and human review time. Record time spent on corrections before deciding which model to use by default. You can compare a compatible modified model the same way. The application does not download or modify model weights during task runs.

Run `python3 -B -m unittest discover -s tests -v` for the offline regression suite. It runs the real CLI with a loopback HTTP fixture and disposable Git repositories. The encrypted checkpoint test requires `age`; live Ollama inference and Docker verification are separate checks.

For a real Ollama check, use an already installed model: `python3 tools/live_smoke.py --model qwen2.5-coder:0.5b`. Add `--fixture javascript` if Node.js is installed. Both fixtures create a disposable Git checkout, check that the model leaves it untouched, explicitly apply the proposed one-line patch, and run behavioral assertions. Both passed on Linux with Ollama 0.40.19 and that model. This is a smoke test, not a general patch quality benchmark.

## MacBook workflows

Run `./start-macos.command brief /path/to/repo` to discover the stack and the committed test, build, lint and type-check commands. It recognizes Next.js, React, npm/pnpm projects, Python and Racket. The detection does not execute anything or use an AI model.

For a repository whose committed code and installed dependencies you trust, run its existing checks on a temporary checkout. JavaScript checks can optionally copy your already installed dependencies without running an installer:

```sh
./start-macos.command baseline /path/to/repo test --reuse-deps
./start-macos.command baseline /path/to/python-repo python-test
```

The baseline runs the requested existing command as your local user with a reduced environment and a temporary home. To check a model-proposed patch, configure Docker or the restricted macOS verifier. A snapshot borrows local Git objects without inheriting remotes. Keep every referenced commit available locally.

For typical changes, use a workflow and pin files to the top of model context:

```sh
./start-macos.command queue my-app 'Find why the drawer closes on selection' --workflow ui --focus src/Drawer.tsx --run
./start-macos.command queue my-app 'Review the request lifecycle' --workflow review
./start-macos.command review TASK_ID --markdown
```

Open the toolkit folder in VS Code and select **Tasks: Run Task** for the repository brief, queue, worker and Markdown review. Register each project once through the CLI.

### Verify patches without Docker on this Mac

For a trusted project with self-contained checks, register the restricted macOS runner:

```sh
./start-macos.command register my-python /path/to/project --native-checks \
  --check '["python3","-m","unittest","discover","-s","tests"]'
./start-macos.command model-eval qwen3.5:9b gpt-oss:20b
```

The opt-in runner uses a macOS sandbox profile. It runs baseline and candidate checks against separate read-only source snapshots with a writable scratch directory and network access disabled. Installed dependencies, credentials and services are not imported into the check environment. For checks that need more tooling, use an appropriate Docker image. The runner is intended for registered projects you trust. The model evaluation uses two small independent Python and Node bug fixtures, and counts success only when the baseline fails, the patch stays within scope and the candidate passes.

For optional semantic retrieval, install `qwen3-embedding:0.6b` and set `ENGINEER_SEMANTIC=1` when starting a worker. The embedding model reranks a small list found through lexical search. Explicit focus files keep priority and lexical search is available if the embedding request fails. The result records the retrieval method and the selected source paths.

```sh
ENGINEER_SEMANTIC=1 ./start-macos.command run --drain
```

### Reuse a verified approach

After reviewing a verified patch, save a short recipe with the constraints and approach you would reuse:

```sh
./start-macos.command save-recipe TASK_ID brief-testing 'Preserve the public API and test invalid inputs through the public entry point.'
./start-macos.command recipes
./start-macos.command queue my-app 'Check the new input parser' --recipe brief-testing
```

The recipe keeps the source task, revision and patch checksum. Your instructions become task context when you explicitly select the recipe. The new task still needs its own checks.

To queue an inspect-only review when a registered project advances to a new commit, run `./start-macos.command observe my-app 'Review the input parser for behavior regressions' --watch`. It records the current revision on first launch. Run `run --watch` in a separate terminal to process queued work.

## Talk to Engineer

Run `engineer ask` in Mac Terminal for a local conversation. Ask questions such as
“What does queue mean?” or “How do I review a patch?” Use `/quit` to leave.
For a single question, use `engineer ask 'How do I register a project?'`.

Open **Local Engineer Assistant** from Spotlight or run `engineer assistant` for a native
input dialog. To speak a question, click the field and use your Mac’s configured
Dictation shortcut. Enable Dictation in **System Settings → Keyboard** if needed.
Wispr Flow, if you already use it, can enter text in the same field. Add `--speak`
if you want Engineer to read its answer aloud.

To ask about something on screen, select its text and press **Command+C**. Then
choose **Ask with Clipboard** in the dialog, or run
`engineer ask --clipboard 'Explain this in plain English'`. In a Terminal chat,
`/clip` attaches the clipboard to your next question only. Copied text is capped
at 6,000 characters. Questions and the selected text are sent to the local
Ollama model. The chat doesn’t operate other apps or run commands.

The Git observer and worker are separate from chat. Use `engineer observe PROJECT
'Review this project for regressions' --watch` and `engineer run --watch` in separate
terminals to queue read-only project reviews as new commits appear.

## Manager and specialists

Run `engineer queue iris 'Trace how Studio starts and identify any gaps in its startup tests' --mode manage --run`.
The manager chooses up to five distinct specialists from code tracing, behavior,
tests, interfaces and maintainability. Each receives its own question and excerpts
from the same pinned commit. They run sequentially. Use `engineer review ID --markdown`
for the combined report and the individual findings. Remove `--run` to leave the
job for an existing worker. Use `--model` to select the model used by this team.

This is a read-only team. It can report findings and suggest next steps. Submit a
separate edit task for a proposed patch. If interrupted, the standard recover
command restarts the task; the report shows progress until that restart.

### Engineer Mini and conversation memory

Open **Engineer Mini** from your Applications folder. Click the floating button at the
bottom-right of the screen to open the chat. Click again to tuck it away. The button
stays above ordinary windows while the Mini runs. The chat field supports your
existing Mac Dictation shortcut. Select **Attach copied text** to include your
clipboard with the next chat question. Use **Quit Mini** to remove the button.

Use **Tasks** from the chat footer to add a Git project, choose a task type and
queue a written objective. Select a recent task and click **Run task** to start
it. The report shows findings, test output when configured, and the patch path
when the task produced one. Configure project checks with `engineer register`.

`engineer history` shows the latest 16 saved exchanges, shared by Terminal and both
Mac interfaces. Each new answer receives the last three exchanges as context.
The model can change while keeping the same history. `engineer clear` clears the
conversation without changing project notes, task reports or recipes.

For cross-device history, install the same Engineer version on each device and
point `engineer memory-folder PATH` at each device's local copy of one private
synced folder. History is plain JSON in that folder. It syncs when the folder
provider syncs, and a clear marker hides earlier turns even if they arrive late.
Raw clipboard attachments are not saved separately; answers and questions can
still include details from them.

The source build includes native macOS icons for each task state. To use custom artwork
for a local install, place PNGs named `asleep`, `thinking`, `reading`, `typing`,
`planning`, `celebrating`, and `concerned` under `mac/snoopy/` before running
`install-mini.command`. Animations use the display's frame timing and respect macOS
Reduce Motion. Right-click to quit.
