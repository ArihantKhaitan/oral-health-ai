#!/usr/bin/env bash
# Publish the committed version of the app to the Hugging Face Space.
# Needs git-lfs and a git remote called "space". Run from the repository root: bash deploy_space.sh
set -euo pipefail

url=$(git remote get-url space)
version=$(git rev-parse --short HEAD)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

GIT_LFS_SKIP_SMUDGE=1 git clone -q --depth 1 "$url" "$work/space"
find "$work/space" -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} +
git archive HEAD app.py oral_ai model/oral_health_b0.onnx model/model_info.json .streamlit Dockerfile requirements.txt LICENSE README_HF.md | tar -x -C "$work/space"

cd "$work/space"
mv README_HF.md README.md
echo '*.onnx filter=lfs diff=lfs merge=lfs -text' > .gitattributes
git lfs install --local > /dev/null
git add -A
if git diff --cached --quiet; then echo "The Space is already up to date."; exit 0; fi
git commit -q -m "Deploy $version"
git push -q origin HEAD:main
echo "Deployed $version. The Space takes a few minutes to rebuild."
