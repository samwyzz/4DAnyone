@AGENTS.md

<!--
GUIDANCE (stripped before Claude sees it). CLAUDE.md is what Claude Code loads; AGENTS.md is the tool-neutral
entry other agents read. Keep shared content in AGENTS.md and only Claude Code specifics here.
-->
## Claude Code specifics

- Path-scoped rules with stable ids load from `.claude/rules/` when you touch matching files. Cite an id in a comment
  or test when it explains why; `sh .githooks/pre-commit` (hyperfuel-checks verify-agent-docs, pinned in .hyperfuel-checks.tag) fails on an id that is not defined.
- Recipes are the project skill `extend-4done`; use it before adding the things it lists.
- Update `docs/STATUS.md` at the end of every session, or say in one line why not.
- Subagents do not start subagents; briefs say so.
