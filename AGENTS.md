# Repository guidance

Run `python -B -m unittest discover -s tests -v`. Keep the existing OS/Python CI matrix. The Ollama fixture does not measure model quality; native UI, Docker and real-model checks require separate evidence. Preserve patch review before application.
Define an observable completion criterion before a behavior change. Use a small regression test or a real interaction when it provides meaningful evidence. Report checks actually run and any blockers; do not weaken checks to obtain a pass.

Keep persistent instructions limited to project facts, constraints and commands that are not reliably discoverable. Put enforceable requirements in tests or CI, and read detailed documentation only when relevant.
