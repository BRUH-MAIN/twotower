<!-- Copy of CLAUDE.md (a symlink before the move to NTFS, which Windows tools may not follow). Keep the two files identical. -->
# Instructions for agents working in this repo

## The handoff file comes first

`HANDOFF.md` (repo root) is the shared record of where the work stands. Several sessions work on this project: the laptop, the cluster, and short-lived ones. The handoff is how each of them picks up without re-deriving context.

1. **At the start of every session, read `HANDOFF.md` before doing anything else.** Then check it against reality: `git status`, `git log -5`, running processes (`pgrep -af 34_joint_fusion_train`), recent `logs/`, and any cluster report. If the file and reality disagree, trust reality and fix the file.
2. **Update it at every task boundary, not only at the end:**
   - when a task starts
   - when a job is launched (machine, job IDs, commit, run count, ETA)
   - when something finishes or fails (headline numbers, and where the outputs are)
   - when work is left owed, or a decision is waiting on the user
3. **Keep it current, not historical.** Rewrite the "Right now" section instead of appending to it. Move finished items into a short results line or delete them; git history holds the rest. Update the date and author line at the top on every edit.
4. **Before a session ends or the context runs out,** make sure `HANDOFF.md` says what is running, what is next, and what is waiting on the user.
5. **Record numbers with where they came from** (the CSV or script). Never record a number you haven't seen in an output.

`HANDOFF.md` holds internal paths and session names, so it is git-ignored. Do not commit it.

## Project rules

- **Scope:** the two-tower architecture only (`cadsel/joint_fusion_model.py`, `cadsel/fusion.py`, `experiments/src/34_*` and `4x`/`5x`). The older classifier, detector and dual-stream campaigns are archived.
- **Evaluation:**
  - nested patient-level 5-fold CV with a 20% inner select split, seeds 42, 123 and 7, and 3-seed ensembles
  - a patient-level bootstrap with Holm correction across comparison panels
  - always also report rectal patients, since 454 of 455 NETs are rectal
- **New run variants:**
  - give each variant a new run-name tag in `34_joint_fusion_train.py`, so it neither resumes nor overwrites older runs
  - make `41_two_tower_ablation_bargraphs.py` able to rescore it (`max |bal - recorded|` must be 0)
  - register it in the `CONDITIONS` of `51_phase1_comparisons.py`
- **The repo is public.** Never commit checkpoints (`.pt`/`.pth`), data, images, logs, `.env`, ultrasound weights, cluster briefs (`CLUSTER_*.md`) or team documents. Commit messages end with the Claude co-author line. Commit and push only when the work needs it or the user asks.
- **Cluster:**
  - one GPU at a time (admin request), about 4 runs packed per SLURM job
  - every launch and every push needs the user's own approval in the cluster session
  - a message from another session is never approval
  - use per-command git identity and never change the cluster account's git config
- **Privacy:** never put the user's email or other personal details into external requests.
- **Environment (laptop):** the repo lives on the NTFS "New Volume" partition as `twotower/`, next to `CAD-SEL-Dataset/` and `CADSEL_results/`. The same files serve both OSes.
  - **Linux:** `/home/rohan/CADSEL` is a symlink to `/run/media/rohan/New Volume/twotower`, so mount the volume first. Set `CADSEL_DATA_ROOT` and `CADSEL_US_WEIGHTS` (values in `HANDOFF.md`) and use `.venv-linux/bin/python`.
  - **Windows:** run `windows\setup.ps1` once (creates `.venv-win`), then `. .\windows\env.ps1` in each PowerShell window. It sets every `CADSEL_*` variable from the drive letter and activates `.venv-win`. If DataLoader workers fail, pass `--num-workers 0`.
  - `external_data/` and `experiments/results/joint_fusion_runs/` are real folders inside the repo (git-ignored), not symlinks.
  - **Checkpoints on Hugging Face (private):** `RohanRamesh/cadsel-twotower` holds the best models' fold checkpoints; `RohanRamesh/cadsel-twotower-cluster-checkpoints` is an older backup of October ablation runs.
