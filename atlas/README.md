# dataset-desk: how it works

Mapped at 2027-01-02 from commit a7ebc39 by Atlas 1.28.0.

## What this is

dataset-desk: a review desk for visual datasets — duplicates, outliers, search, and a model-free description gate. (written by a person)

7 parts, mostly Python (37 files), shell (3), CSS (2), TypeScript (2), Astro (1) and JavaScript (1). Work enters through 5 doors; the busiest is CI, which reaches 5 parts. It publishes to PyPI. It deploys a site to GitHub Pages. People run dataset-desk.

## What changed since 2026-12-08 (0d1ec79)

- CI now also runs scripts/check_complexity.py.
- Release now also runs scripts/check_complexity.py and tests/.
- Release now also checks dataset_desk/, fuzz/ and scripts/.
- .github/workflows/release.yml is now read by tests/test_project_assets.py.
- dataset_desk/stopwords.txt is now also read by dataset_desk/caption_rules.py.
- 16 files added and 20 changed content, across 7 parts.

## What comes in

1. **CI.** On a pull request to main; on a push to main touching 10 paths; or by hand. Runs scripts/check_complexity.py, verify.sh and tests/; checks dataset_desk/, fuzz/ and scripts/.
2. **Release.** When a tag matching `v*` is pushed; or by hand. Runs scripts/check_complexity.py and tests/; checks dataset_desk/, fuzz/ and scripts/.
3. **Deploy site to GitHub Pages.** On a push to main touching 2 paths; or by hand. Runs site/astro.config.mjs and site/src/.
4. **OpenSSF Scorecard.** On a `branch_protection_rule` event; on a schedule (`13 19 * * 1`), Monday at 19:13 UTC; or by hand. Runs no file this map can see.
5. **dataset-desk** (a command people run). Runs dataset_desk/desk.py.

## What happens through CI

1. The workflow runs verify.sh in the repository root, scripts/check_complexity.py in scripts and tests/ in tests; it checks dataset_desk/ in dataset_desk, fuzz/ in fuzz and scripts/ in scripts.
2. It uploads coverage to Codecov.

## Who reads the results

CI writes nothing this map can see.

## The other doors

**Release** runs scripts/check_complexity.py and tests/, checks dataset_desk/, fuzz/ and scripts/, and publishes to PyPI, creates a GitHub release, and uploads dist/* to the release, on a tag push.

**Deploy site to GitHub Pages** runs site/astro.config.mjs and site/src/, and deploys the site.

**OpenSSF Scorecard** runs no file this map can see and uploads a SARIF report to code scanning.

**dataset-desk** (a command people run) runs dataset_desk/desk.py.

## What breaks what

- **dataset_desk** is imported by 2 parts (fuzz, scripts), and by 1 more only from tests; it sits on the path of 3 doors.
- **fuzz** is imported only from tests, by 1 part (tests), and sits on the path of 2 doors.
- **scripts** is imported by no other part and sits on the path of 2 doors.
- **tests** is imported by no other part and sits on the path of 2 doors.

## What tends to change together

- **tests/test_backends.py** and **tests/test_desk.py** changed together in 6 of 7 commits, inside the tests part.
- **dataset_desk/registry.py** and **tests/test_desk.py** changed together in 5 of 6 commits, and the tests part imports the dataset_desk part.
- **dataset_desk/registry.py** and **tests/test_backends.py** changed together in 5 of 7 commits, and the tests part imports the dataset_desk part.
- **dataset_desk/backends.py** and **tests/test_desk.py** changed together in 5 of 8 commits, and the tests part imports the dataset_desk part.
- **dataset_desk/__init__.py** and **site/src/site-config.ts** changed together in 6 of 10 commits, though neither part imports the other.

1 file changed together with its own test, as expected.

Confidence is low: fewer than 25 source files reach 10 revisions in the window.

Window: 180 days; a pair counts from 3 shared commits, since 1 source file reaches 10 revisions; the floor rises to 10 when 25 do.

## What no test touches

- **scripts** is imported by no test.

## Written but never read

No place this map can see is written, so none goes unread.

## Helpers that look duplicated

No two parts export a helper that looks alike.

## Generated, never hand-edited

Nothing in this repository writes to a tracked place this map can see.

## Hand-authored

People write .github/, the repository root and site/; 10 writes with paths built at run time may land here.

## Where to start

dataset_desk/desk.py → dataset_desk/pools.py → dataset_desk/assets.py → dataset_desk/errors.py

Read those in order to follow one run of dataset-desk end to end. This path follows dataset-desk (a command people run) from its entry, since CI runs only tests, scripts that import no code here and checks.

Beside the path, dataset_desk/desk.py also calls dataset_desk/records.py.

## What this map cannot see

- 3 imports could not be resolved: `scripts/colab/desk_bundle_now.py` imports a path built at run time; `tests/test_colab_draft_lane.py` imports a path built at run time; `tests/test_training_captions.py` imports a path built at run time.
- 10 writes and 9 reads use paths built at run time and are not named here.
- 42 writes and 94 reads go to a path their caller passes, not to this repository.
- 7 writes and 10 reads go to a temporary directory, not to this repository.
- 6 writes go to the directory the command is run in (desk-out/), not to this repository.
- 2 writes go to the directory the command is run in (desk-out/) or a path their caller passes, not to this repository.
- 1 write goes to the home directory (.cache/ and dataset-desk/), not to this repository.
- Statistics confidence is low: fewer than 25 source files reach 10 revisions in the window.

Regenerate with `npx --yes @dogfood-lab/atlas map`.
