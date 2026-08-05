#!/usr/bin/env bash
set -eo pipefail
FY=/home/m1836/fyuwor

rsync -a /mnt/f/projects_backup/egodata/fyuwor/fyuwor/ "$FY/fyuwor/"
rsync -a /mnt/f/projects_backup/egodata/fyuwor/scripts/ "$FY/scripts/"
cp /mnt/f/projects_backup/egodata/fyuwor/run_fyuwor.py "$FY/"
cp /mnt/f/projects_backup/egodata/fyuwor/README.md "$FY/"
cp /mnt/f/projects_backup/egodata/fyuwor/.gitignore "$FY/"
sed -i 's/\r$//' "$FY/.gitignore" "$FY/run_fyuwor.py" "$FY"/fyuwor/*.py "$FY"/scripts/*.sh 2>/dev/null || true

cd "$FY"
git config user.name "Zhu-Qianyu"
git config user.email "zhuqianyu2@gmail.com"

if [ ! -d .git ]; then
  git init -b main
fi

git add .gitignore README.md requirements.txt run_fyuwor.py hawor_demo_reference.py
git add fyuwor/ hawor/ lib/ infiller/ scripts/
git add thirdparty/ORB_SLAM3/

echo "=== status (first 60) ==="
git status --short | head -60
echo "staged files:" "$(git diff --cached --name-only | wc -l)"
