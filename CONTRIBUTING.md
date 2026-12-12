# Contributing

Shankar Tikaram owns and maintains this repository. When it is public, anyone may view, clone, fork, and modify a copy under the [GNU Affero General Public License v3.0](LICENSE). To propose a change to the official repository, open a pull request from your fork. The maintainer decides whether to approve, request changes, close, or merge it. External changes require maintainer approval, and merges are manual.

## Report an issue

Search existing issues first. For a bug, describe the expected and actual behavior, the command and arguments used, the Python and dependency versions, the operating system, and the smallest inputs that reproduce it. Remove credentials, private paths, and personal data from logs. For a feature, explain the use case and how the change would be verified. Keep datasets, checkpoints, and full run outputs out of issues and pull requests.

## Propose a change

1. Fork the repository in GitHub and clone your fork. If the fork already exists, sync its `main` branch with the official repository first. Replace `YOUR-GITHUB-USERNAME` below with the owner of your fork.

   ```powershell
   git clone "https://github.com/YOUR-GITHUB-USERNAME/thermal-object-detection-yolov8.git"
   cd thermal-object-detection-yolov8
   git switch -c improve-dataset-validation
   ```

2. Make a focused change. Follow the existing Python and configuration patterns, update the relevant documentation, and add or update tests when behavior changes. Keep recorded metrics and historical figures intact. Label any new experiment results with their own provenance.
3. Set up the environment using the [README](README.md) and run the lightweight checks from the repository root. They run without model weights, training, or full notebook execution.

   ```powershell
   python -m pip check
   python -m unittest discover -s tests -v
   ```

4. Review the diff, stage only your intended changes, and push the feature branch to your fork. This example stages the dataset module. Substitute the files you actually changed.

   ```powershell
   git status --short
   git diff --check
   git diff
   git add -- src/dataset.py
   git diff --cached --check
   git diff --cached
   git commit -m "Improve dataset validation"
   git push -u origin improve-dataset-validation
   ```

5. Open a pull request from the feature branch in your fork to `main` in the official repository. Summarize the problem, the change, and the verification you ran. Link the issue if one exists, list skipped checks, and describe any compatibility impact. Respond to feedback and push revisions to the same branch. The maintainer reviews the final diff and merges approved changes.

## Contribution licence

Submit only material you have the right to contribute under [AGPL-3.0-only](LICENSE). Preserve existing copyright and licence notices and identify any third-party material and its terms in the pull request. Discuss proposed dependencies or third-party assets with the maintainer before including them. The repository licence grants rights in copies of the software. Write access to the official repository remains with its maintainer.
