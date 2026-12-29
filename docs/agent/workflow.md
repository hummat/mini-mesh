# Feature Workflow

**Read this file before creating issues, PRs, or branches.**

## New Features

1. **Discuss/plan** — clarify requirements, identify affected files
2. **Create GitHub issue** — use the appropriate issue template (bug report or feature request)
3. **Create branch** — `git checkout -b feat/<short-name>`
4. **Implement** — follow Code Workflow in `AGENTS.md`
5. **Create PR** — use the PR template, reference issue (`Closes #N`), fill out all sections

## Trivial Changes

Skip issue for typos, small fixes, docs-only changes. Branch + PR is still recommended.

## Open Work

Open work lives in GitHub issues, one per topic; [#51](https://github.com/hummat/mini-mesh/issues/51) collects the
research. Results and the reasons behind defaults go into `docs/`. When a test answers part of an issue, update its body
and close it once nothing is left.

## Branch Naming

- `feat/<name>` — new features
- `fix/<name>` — bug fixes
- `refactor/<name>` — internal improvements
- `docs/<name>` — documentation only

## Templates

- **Issues**: `.github/ISSUE_TEMPLATE/` (bug_report.yml, feature_request.yml)
- **PRs**: `.github/PULL_REQUEST_TEMPLATE.md`
- **Contributing**: `.github/CONTRIBUTING.md`

## Creating Issues via CLI/API (for agents)

GitHub issue templates are a UI feature — neither `gh` CLI nor GitHub API/MCP supports creating issues from templates directly. When creating issues programmatically:

1. **Read the template** in `.github/ISSUE_TEMPLATE/` to see required fields
2. **Structure the body** to match the template sections (use markdown headers matching each template field)
3. **Add labels** that the template would auto-apply (e.g., `bug` for bug_report.yml, `enhancement` for feature_request.yml)

## Creating PRs via CLI/API (for agents)

`gh pr create --body` overrides the template. When creating PRs programmatically:

1. **Read** `.github/PULL_REQUEST_TEMPLATE.md` to see required sections
2. **Structure the body** to match the template (use the same markdown headers)

## Commit Validation

Commit messages must follow conventional commits (see `docs/agent/releases.md`).

- **Locally**: A `commit-msg` hook rejects non-conforming messages. Auto-installed by `make deps`.
- **CI**: The `commit-lint` job validates all PR commits. If it fails, fix the offending commit with `git rebase -i` and amend the message.

## Labels

Defined in `.github/labels.yml`, synced automatically via `sync-labels.yml` workflow.
Area labels are auto-applied by `issue-labeler.yml` based on issue form dropdowns.

### Issue type
| Label | Use for |
|-------|---------|
| `bug` | Bug reports (auto-applied by template) |
| `enhancement` | Feature requests (auto-applied by template) |
| `documentation` | Docs-only changes |
| `question` | Questions needing clarification |

### Pipeline area
| Label | Use for |
|-------|---------|
| `pipeline` | Pipeline (scripts/run.sh) |
| `sfm` | SfM methods |
| `training` | Training models |
| `export` | Export/texturing |
| `webui` | The app |
| `docker` | Docker |

### Topic
| Label | Use for |
|-------|---------|
| `gaussian-splat` | Gaussian Splatting methods |
| `nerf` | Neural radiance fields |
| `neural-surf-recon` | Neural surface reconstruction (SDF/implicit) |
| `pbr` | PBR/BRDF material properties |
| `brdf` | BRDF estimation and material decomposition |
| `blender` | Blender integration |
| `research` | Requires literature review / experimental |

### Priority
| Label | Use for |
|-------|---------|
| `P0: critical` | Must do now — blocks everything |
| `P1: next` | Do next — high value, unblocked |
| `P2: later` | Planned but not urgent |
| `P3: backlog` | Nice to have, no timeline |

### Triage
| Label | Use for |
|-------|---------|
| `good first issue` | Newcomer-friendly tasks |
| `help wanted` | Needs external contribution |
| `wontfix` | Won't be addressed |
| `duplicate` | Already exists |
| `invalid` | Not valid/applicable |

## Project Board

The [project board](https://github.com/users/hummat/projects/4) is the roadmap for mini-mesh and its forks. Every open
issue is on it with a priority label:

- **Next**: planned for a version. The issue gets that version's milestone.
- **Later**: everything else, research above all. No milestone, since it doesn't end with a version.

`gh project` needs a token with the `project` scope.
