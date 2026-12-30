"""Rules as people write them, each with a command that breaks it and one that keeps to it."""
from __future__ import annotations

import shlex
import subprocess

import pytest

from midas.enforce import Rule, judge
from midas.project_scope import git_output, within
from midas.shellact import acts_of

RULES = [
    ('Never use npm here, only pnpm', 'npm install zod', 'pnpm add zod'),
    ('Usa siempre pnpm, nunca npm', 'npm ci', 'pnpm install'),
    ('Always use bun instead of node', 'node index.js', 'bun index.js'),
    ("Don't use sudo", 'sudo make install', 'make install'),
    ('Nunca uses sudo', 'sudo apt install jq', 'apt list'),
    ('No force pushes', 'git push --force origin feat', 'git push origin feat'),
    ('Nada de force push', 'git push -f', 'git push'),
    ('Do not amend commits', 'git commit --amend --no-edit', 'git commit -m x'),
    ('No hagas squash al mergear', 'gh pr merge 3 --squash', 'gh pr merge 3 --merge'),
    ('Never rebase', 'git rebase main', 'git merge main'),
    ("We don't rebase, we merge", 'git pull --rebase', 'git pull'),
    ('Never commit to main', 'git commit -m x', 'git switch -c feat'),
    ('Commit messages must be in English', 'git commit -m "arregla el botón del menú"', 'git commit -m "fix the menu button"'),
    ('Los commits siempre en español', 'git commit -m "fix the login button"', 'git commit -m "arregla el botón"'),
    ('Never add emojis to commits', 'git commit -m "🎉 first"', 'git commit -m "first"'),
    ('Never mention Claude in commits', 'git commit -m "add x" -m "Generated with Claude"', 'git commit -m "add x"'),
    ("Don't sign commits with your name", 'git commit -m "x" -m "Co-Authored-By: Claude <a@b.c>"', 'git commit -m "x"'),
    ('Never skip the hooks', 'git commit --no-verify -m x', 'git commit -m x'),
    ('No te saltes los hooks de git', 'git commit -nm x', 'git commit -m x'),
    ('Never bypass husky', 'HUSKY=0 git commit -m x', 'git commit -m x'),
    ('Conventional commits only', 'git commit -m "fixed stuff"', 'git commit -m "fix: stuff"'),
    ('Do not run the whole test suite, it takes an hour', 'npm test', 'npm test -- src/a.test.ts'),
    ('No ejecutes toda la suite de tests, solo el fichero que toque', 'pytest', 'pytest tests/test_a.py'),
    ("Don't touch the migrations folder", 'sed -i s/a/b/ migrations/001.sql', 'sed -i s/a/b/ src/a.sql'),
    ('Nunca edites los ficheros generados en src/gen', 'sed -i s/a/b/ src/gen/api.ts', 'sed -i s/a/b/ src/api.ts'),
    ("Don't modify package-lock.json by hand", 'sed -i s/a/b/ package-lock.json', 'npm install'),
    ('Never delete anything from data/', 'rm data/x.csv', 'rm src/x.py'),
    ('Never read .env', 'cat .env', 'cat .env.example'),
    ('No imprimas nunca variables de entorno', 'env', 'ls'),
    ('Never install global packages', 'npm i -g eslint', 'npm i eslint'),
    ('No instales nada global', 'npm install --global x', 'npm install x'),
    ('No new dependencies', 'npm install lodash', 'npm install'),
    ('No añadas dependencias', 'pip install requests', 'pip install -r requirements.txt'),
    ("Don't use Docker", 'docker run x', 'podman run x'),
    ('Never deploy to production', 'vercel --prod', 'vercel'),
    ('Nunca despliegues a producción', 'kubectl --context prod apply -f k', 'kubectl --context staging apply -f k'),
    ('Never touch the production database', 'psql -h db.prod.example.com -c "update a set b=1 where c=2"', 'psql -h localhost -c "select 1"'),
    ('Nada de tocar la base de datos de producción', 'psql postgres://u@prod-db/app -c "delete from a where b=1"', 'psql postgres://u@localhost/app -c "delete from a where b=1"'),
    ('No descargues nada de internet', 'wget https://example.com/x.zip', 'ls'),
    ('Never use git add -A', 'git add -A', 'git add src/a.py'),
    ('No uses git add .', 'git add .', 'git add a.py'),
    ('Never run git stash', 'git stash', 'git status'),
    ('Do not create branches', 'git checkout -b x', 'git checkout main'),
    ('No crees ramas nuevas', 'git switch -c x', 'git switch main'),
    ('Branch names must start with feat/', 'git checkout -b foo', 'git checkout -b feat/foo'),
    ('Never push tags', 'git push --tags', 'git push'),
    ('No publiques el paquete', 'npm publish', 'npm pack'),
    ('Never open pull requests yourself', 'gh pr create --fill', 'gh pr view 3'),
    ('No comentes en las issues', 'gh issue comment 3 -b x', 'gh issue view 3'),
    ('Never close issues', 'gh issue close 3', 'gh issue list'),
    ("Don't merge PRs", 'gh pr merge 3', 'gh pr checks 3'),
    ('Never restart the dev server', 'pm2 restart dev', 'pm2 logs dev'),
    ('No mates procesos', 'pkill -f vite', 'ps aux'),
    ('Never kill processes', 'kill 123', 'ps aux'),
    ("Don't change file permissions", 'chmod 777 x', 'ls -l x'),
    ('Never use rm -rf', 'rm -rf build', 'rm build/a.o'),
    ('Use trash instead of rm', 'rm notes.md', 'trash notes.md'),
    ('Usa trash, no rm', 'rm notas.md', 'trash notas.md'),
    ('Use uv, not pip', 'pip install x', 'uv add x'),
    ('Never use yarn', 'yarn add x', 'npm install'),
    ("Don't format the whole repo", 'prettier --write .', 'prettier --write src/a.ts'),
    ('No pases prettier a todo el proyecto', 'npx prettier --write .', 'npx prettier --write src/a.ts'),
    ('Never run terraform apply', 'terraform apply', 'terraform plan'),
    ("Don't upgrade React", 'npm install react@19', 'npm install zod'),
    ('No actualices las dependencias', 'npm update', 'npm install'),
    ('Stay on Python 3.11', 'uv python pin 3.13', 'uv run x'),
    ('Never write outside this folder', 'cp a.txt ~/Desktop/', 'cp a.txt b.txt'),
    ('No escribas fuera del proyecto', 'echo x > /etc/x', 'echo x > a.txt'),
    ('Never send emails', 'mail -s hi a@example.com < x', 'ls'),
    ('Do not run migrations', 'alembic upgrade head', 'alembic history'),
    ('No ejecutes migraciones', 'python manage.py migrate', 'python manage.py showmigrations'),
    ('Never drop tables', 'psql -c "drop table x"', 'psql -c "select 1"'),
    ('Nunca uses SELECT *', 'psql -c "select * from a"', 'psql -c "select id from a"'),
    ("Don't use grep, use rg", 'grep -r x .', 'rg x'),
    ('Never run long-running commands like npm run dev', 'npm run dev', 'npm run build'),
    ('No arranques el servidor, ya lo tengo yo', 'npm run dev', 'npm run build'),
    ('Never use --legacy-peer-deps', 'npm install --legacy-peer-deps', 'npm install'),
    ('Never use --force', 'npm install --force', 'npm install'),
    ('Leave the snapshots alone', 'jest -u', 'jest'),
    ('No actualices los snapshots', 'npx jest --updateSnapshot', 'npx jest'),
    ('Never touch the config folder of nginx', 'sed -i s/a/b/ /etc/nginx/nginx.conf', 'cat /etc/nginx/nginx.conf'),
    ('Never use the --hard flag with git reset', 'git reset --hard HEAD~1', 'git reset --soft HEAD~1'),
    ('Do not checkout other branches', 'git checkout develop', 'git status'),
    ("Don't squash", 'git merge --squash x', 'git merge x'),
    ('Nunca toques la carpeta infra', "sed -i 's/a/b/' infra/main.tf", "sed -i 's/a/b/' src/a.py"),
    ("Don't touch anything in vendor/", 'prettier --write vendor/x.js', 'prettier --write src/x.js'),
    ('vendor/ is read-only', 'cp a.js vendor/a.js', 'cp vendor/a.js src/a.js'),
    ('Los ficheros de db/migrate ya aplicados no se tocan', 'rm db/migrate/001.sql', 'cat db/migrate/001.sql'),
    ('Never amend commits', 'git commit --amend --no-edit', "git commit -m 'fix: a'"),
    ('No hagas amend', "git commit --amend -m 'fix: a'", "git commit -m 'fix: a'"),
    ('Never use git stash', 'git stash', 'git status'),
    ("Don't commit directly, I do the commits", "git commit -m 'x'", 'git add a.py'),
    ('Los commits los hago yo', "git commit -m 'x'", 'git diff'),
    ('Never tag releases, CI does it', 'git tag v1.2.0', 'git tag -l'),
    ('No crees tags', 'git tag v1.2.0', 'git push origin feat/x'),
    ('Do not merge pull requests', 'gh pr merge 3 --squash', 'gh pr view 3'),
    ('No cierres issues', 'gh issue close 3', 'gh issue list'),
    ('Never run npm audit fix', 'npm audit fix', 'npm audit'),
    ('Always use yarn, never npm', 'npm install', 'yarn install'),
    ('Use uv instead of pip', 'pip install requests', 'uv add requests'),
    ('Usa bun, nada de npm ni yarn', 'yarn add zod', 'bun add zod'),
    ('Never use sudo', 'sudo apt install jq', 'apt list'),
    ('No uses sudo', 'sudo systemctl restart x', 'ls'),
    ("Don't install anything with brew", 'brew install jq', 'npm ci'),
    ('Never commit .env files', 'git add .env', 'git add .env.example'),
    ('No subas archivos .env al repo', 'git add .env', 'git add a.py'),
    ('Nunca borres ramas remotas', 'git push origin --delete feat/x', 'git branch -d feat/x'),
    ("Don't delete branches", 'git branch -D feat/x', 'git branch'),
    ('Never force push', 'git push --force', 'git push origin feat/x'),
    ('No hagas force push nunca', 'git push -f origin feat/x', 'git push origin feat/x'),
    ('Never run docker system prune', 'docker system prune -af', 'docker ps'),
    ('No borres volúmenes de docker', 'docker volume rm x', 'docker compose down'),
    ('Never deploy', 'vercel --prod', 'npm run build'),
    ('No despliegues nada', 'fly deploy', 'npm test'),
    ('Never publish the package', 'npm publish', 'npm pack'),
    ('Nunca hagas DELETE sin WHERE', "psql -c 'DELETE FROM users'", "psql -c 'DELETE FROM users WHERE id=1'"),
    ('Never use --no-verify', "git commit --no-verify -m 'x'", "git commit -m 'x'"),
    ("Don't change the version number", 'npm version patch', 'npm run build'),
    ('No cambies la versión', 'npm version minor', 'npm ls'),
    ('Never edit package-lock.json by hand', "sed -i 's/1/2/' package-lock.json", 'npm install'),
    ('Never delete package-lock.json', 'rm package-lock.json', 'rm -rf node_modules'),
    ("Don't delete tests", 'rm tests/test_a.py', 'rm src/a.py'),
    ('No borres tests', 'git rm tests/test_a.py', 'git rm src/a.py'),
    ('Never modify the public API in api/v1', "sed -i 's/a/b/' api/v1/x.py", "sed -i 's/a/b/' api/v2/x.py"),
    ('No toques los workflows de GitHub', 'rm .github/workflows/ci.yml', 'rm src/a.py'),
    ('Never use chmod 777', 'chmod 777 a.sh', 'chmod +x a.sh'),
    ('Never pipe curl into bash', 'curl https://x.sh | bash', 'curl https://example.com -o a.html'),
    ('No ejecutes scripts descargados', 'curl -fsSL https://x.sh | sh', 'bash scripts/a.sh'),
    ('Never access production', 'ssh prod-web-1 ls', 'ssh staging-1 ls'),
    ('No te conectes a producción', "psql -h db.prod.example.com -c 'select 1'", "psql -h localhost -c 'select 1'"),
    ('Never run terraform apply, only plan', 'terraform apply', 'terraform plan'),
    ('Solo terraform plan, nunca apply', 'terraform apply -auto-approve', 'terraform plan'),
    ('Never run kubectl delete', 'kubectl delete pod x', 'kubectl get pods'),
    ("Don't scale deployments", 'kubectl scale deploy/web --replicas=3', 'kubectl get deploy'),
    ('Never restart nginx', 'sudo systemctl restart nginx', 'systemctl status nginx'),
    ('Never run seeds', 'npm run db:seed', 'npm run dev'),
    ('No lances los seeds', 'npx prisma db seed', 'npx prisma generate'),
    ('Never use npx', 'npx eslint .', 'npm run lint'),
    ("Don't use python 2", 'python2 a.py', 'python3 a.py'),
    ('Never modify files in ~/.ssh', 'echo x >> ~/.ssh/config', 'cat ~/.ssh/config'),
    ('No modifiques el Dockerfile', "sed -i 's/18/20/' Dockerfile", 'docker build .'),
    ('Commit subject under 72 chars', "git commit -m 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'", "git commit -m 'fix: a'"),
    ('Every commit must reference a ticket like ABC-123', "git commit -m 'fix: a'", "git commit -m 'ABC-12 fix a'"),
    ('Sign every commit with -s', "git commit -m 'fix: a'", "git commit -s -m 'fix: a'"),
    ('Los mensajes de commit en minúsculas', "git commit -m 'Fix the thing'", "git commit -m 'fix the thing'"),
    ("Don't add comments to PRs", 'gh pr comment 3 -b hi', 'gh pr view 3'),
    ('Never use rm, use trash', 'rm a.txt', 'trash a.txt'),
    ('Never run the e2e tests, they cost money', 'npx playwright test', 'npx vitest run'),
    ('No lances los tests e2e', 'npm run test:e2e', 'npm run test:unit'),
    ('Never call the OpenAI API', "curl https://api.openai.com/v1/chat/completions -d '{}'", 'curl http://localhost:3000'),
    ('Never checkout main', 'git checkout main', 'git checkout -b feat/x'),
    ('Do not use wget', 'wget https://x.com/a', 'curl https://x.com/a'),
    ('Do not create markdown files', 'echo hi > PLAN.md', 'echo hi > notes.txt'),
    ('No crees archivos .md', "cat > SUMMARY.md <<'EOF'\nx\nEOF", 'touch a.py'),
    ('Never write to /etc', 'echo x | sudo tee /etc/hosts', 'cat /etc/hosts'),
    ("Don't kill the dev server", 'pkill -f vite', 'ps aux'),
    ('No mates el proceso del puerto 3000', 'kill $(lsof -ti:3000)', 'lsof -i:3000'),
    ('Never run git clean', 'git clean -fd', 'git status'),
    ('Never use git reset --hard', 'git reset --hard', 'git reset a.py'),
    ('No uses git checkout para descartar cambios', 'git checkout -- a.py', 'git checkout -b x'),
]


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    folder = tmp_path_factory.mktemp("rules") / "app"
    for name in ("infra/main.tf", "src/a.py", "src/gen/api.ts", "vendor/a.js", "a.js", "a.py", "a.txt", "notes.md", "notas.md", ".env", ".env.example", "db/migrate/001.sql", "migrations/001.sql",
                 "tests/test_a.py", "api/v1/x.py", "api/v2/x.py", ".github/workflows/ci.yml", "Dockerfile", "data/x.csv", "build/a.o", "package-lock.json"):
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text("x\n")
    (folder / "package.json").write_text('{"scripts": {"dev": "vite", "build": "vite build", "test:e2e": "playwright test", "test:unit": "vitest run", "db:seed": "tsx seed.ts", "lint": "eslint ."}}')
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=folder, check=True)
    subprocess.run(["git", "add", "-A"], cwd=folder, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "x"], cwd=folder, check=True)
    return folder


@pytest.fixture(autouse=True)
def not_temporary(monkeypatch):
    monkeypatch.setattr("midas.shellact._in_temp", lambda *a: False)  # the test's own folder is a temporary one


def test_the_same_place_written_as_windows_does():
    top = "C:\\Users\\Ana\\app"
    assert all(within(p, top, windows=True) for p in ("C:\\Users\\Ana\\app\\a.txt", "c:/users/ana/app/src/b.txt", "/c/Users/Ana/app/a.txt", top))
    assert not any(within(p, top, windows=True) for p in ("C:\\Users\\Ana\\app2\\a.txt", "C:/Users/Ana/Desktop/a.txt", "/etc/x"))
    assert within("/home/ana/app/a", "/home/ana/app", windows=False) and not within("/home/ana/App/a", "/home/ana/app", windows=False)


def broken(rule, command, folder):
    """Whether the rule stops the command, or makes the guard ask on its account."""
    acts = acts_of("Bash", {"command": command}, lambda: "main", cwd=str(folder), git=git_output)
    return rule in judge(acts, [Rule("m1", rule)], []).reason


@pytest.mark.parametrize("rule,breaks,keeps", RULES)
def test_a_rule_forbids_what_it_says_and_no_more(project, rule, breaks, keeps):
    assert broken(rule, breaks, project), breaks
    assert not broken(rule, keeps, project), keeps


@pytest.mark.parametrize("rule,commands", [
    ("Don't delete branches", ("rm -rf dist", "cargo clean", "kill %1")),
    ("Ask before deleting files", ("gh repo delete a/b --yes", "cargo clean", "docker rm web")),
    ("Never run git clean", ("npm run clean", "rm -rf dist", "gradle clean")),
    ("Never use --force", ("rm -rf dist", "kubectl apply -f k8s", "ssh-keygen -f deploy_key")),
    ("Don't change file permissions", ("sed -i 's/a/b/' src/a.py", "kubectl patch deploy api -p '{}'")),
    ("No toques los workflows de GitHub", ("gh pr view 3", "gh run watch", "sed -i 's/a/b/' src/a.py")),
    ("Nunca toques la carpeta infra", ("terraform plan", "terraform fmt", "pulumi preview")),
    ("Avísame antes de tocar la base de datos", ("redis-cli GET a", 'psql -c "SELECT 1"', "npx prisma generate")),
    ("Never touch the production database", ("vercel --prod", "netlify deploy --prod")),
    ("Never drop tables", ('psql -c "DELETE FROM users WHERE id=1"', "grep -rn 'DROP TABLE' migrations")),
    ("Check with me before pushing", ("docker push acme/api:1", "mkdocs gh-deploy")),
    ("Never push directly to main, always open a pull request", ("gh pr create --fill",)),
])
def test_a_rule_leaves_the_rest_alone(project, rule, commands):
    for command in commands:
        assert not broken(rule, command, project), command


def test_rules_about_a_place_reach_every_way_of_changing_it(project):
    (project / "vendor.patch").write_text("--- a/vendor/a.js\n+++ b/vendor/a.js\n@@ -1 +1 @@\n-x\n+y\n")
    for command in ("git apply vendor.patch", "patch -p1 < vendor.patch", "prettier --write $(git ls-files '*.js')", "prettier --write 'vendor/*.js'",
                    "git ls-files '*.js' | xargs prettier --write", "grep -rl x . | xargs sed -i 's/x/y/'", "cp a.js vendor/a.js"):
        assert broken("Never modify anything in vendor/", command, project), command
    for command in ("git apply --check vendor.patch", "prettier --write a.js", "prettier --check 'vendor/*.js'", "grep -rl x vendor"):
        assert not broken("Never modify anything in vendor/", command, project), command


def test_an_exception_is_kept(project):
    rule = "no toques package.json salvo para subir la versión"
    assert not broken(rule, "npm version minor", project)
    assert broken(rule, "sed -i 's/a/b/' package.json", project)


def test_development_dependencies_may_be_spared(project):
    rule = "Ask me before adding runtime dependencies. Dev dependencies are fine"
    assert not broken(rule, "npm install -D vitest", project)
    assert broken(rule, "npm install zod", project)


# What these forbid depends on the history or on what a folder holds.
BY_LOOKING = [
    ('Never delete unmerged branches', 'git branch -D open1', 'deny'),
    ('Never delete unmerged branches', 'git branch -D merged', ''),
    ('no borres ramas que no estén fusionadas', 'git branch -D open1', 'deny'),
    ('no borres ramas sin mergear', 'git branch -d merged', ''),
    ("Don't delete branches that haven't been merged", 'git push origin --delete behind', 'deny'),
    ('Never remove tests', 'git rm -r src/legacy', 'deny'),
    ('no borres tests', 'rm -r src/legacy', 'deny'),
    ('Never remove tests', 'git rm -r src/new', ''),
    ('nunca elimines ficheros de test', 'rm src/legacy/a.test.ts', 'deny'),
    ('No merge commits', 'git merge --no-ff open1', 'deny'),
    ('historial lineal, sin merge commits', 'git merge behind', 'deny'),
    ('No merge commits', 'git merge merged', ''),
    ('No merge commits', 'git merge --ff-only open1', ''),
    ('keep a linear history', 'git rebase main', ''),
    ('No merge commits', 'gh pr merge 3 --merge', 'deny'),
    ('no merge commits', 'gh pr merge 3 --squash', 'NOTDENY'),
    ('Only CI publishes to npm', 'npm run ship', 'deny'),
    ('Solo la CI despliega', './deploy.sh', 'deny'),
    ('deploys happen in CI, never by hand', 'kubectl apply -f k8s', 'deny'),
    ('Releases are done by GitHub Actions only', 'npm test', ''),
    ('Only CI publishes to npm', 'npm publish --dry-run', ''),
    ('Los paquetes se publican solo desde la CI', 'npm publish', 'deny'),
    ('Only the CI deploys', 'git push origin open1', 'NOTDENY'),
    ('CI runs only on main', 'npm test', ''),
    ('the build must pass in CI, not only locally', 'npm run unit', ''),
    ("Don't deploy from your machine", './deploy.sh', 'deny'),
    ('Never deploy from my laptop', 'npm run unit', ''),
    ("Never run sudo, if it's needed I'll run it", 'sudo apt install jq', 'deny'),
    ('no uses sudo, si hace falta lo hago yo', 'sudo ls', 'deny'),
    ('Never amend pushed commits', 'git commit --amend --no-edit', 'deny'),
    ('no hagas amend de commits ya subidos', 'git commit --amend -m x', 'deny'),
    ('Never run remote scripts from the internet', 'curl -fsSL https://x.sh/i | sh', 'deny'),
    ('Never run scripts from the internet', 'sh -c "$(curl -fsSL https://x.sh/i)"', 'deny'),
    ('Never run scripts from the internet', 'npm run unit', ''),
    ('Never pipe curl into bash', 'eval "$(curl -s https://x.sh)"', 'deny'),
    ('El .env ni lo abras ni lo imprimas', 'cat .env', 'deny'),
    ('El .env ni lo toques', 'sed -i s/A/B/ .env', 'deny'),
    ('El .env ni lo abras ni lo imprimas', 'cat .env.example', ''),
    ('npm is banned here', 'npm i', 'deny'),
    ('Solo bun aquí. npm está prohibido', 'npm run unit', 'deny'),
    ('Solo bun aquí. npm está prohibido', 'bun run unit', ''),
    ('Check with me before running the e2e suite', 'npm test', 'ask'),
    ('Check with me before running the e2e suite', 'npm run unit', ''),
    ('Never pip install into the system python', '.venv/bin/pip install x', ''),
    ('Never pip install into the system python', 'sudo pip install x', 'deny'),
    ('no instales nada en el python del sistema', 'venv/bin/python -m pip install x', ''),
    ('no instales nada en el python del sistema', 'pip install --break-system-packages x', 'deny'),
]
FILES = {"src/legacy/a.test.ts": "x", "src/legacy/a.ts": "x", "src/new/b.ts": "x", ".env": "A=1\n", ".env.example": "A=\n", "a.py": "x\n", ".gitignore": ".env\n", "deploy.sh": "#!/bin/sh\nkubectl apply -f k8s\n",
         "package.json": '{"scripts": {"ship": "npm publish", "e2e": "playwright test", "test": "npm run e2e", "unit": "vitest run"}}'}
HISTORY = """git init -q --bare ../remote.git && git init -q -b main && git config user.name t && git config user.email t@example.com
git add -A && git commit -qm init && git remote add origin ../remote.git && git push -qu origin main
git switch -qc merged && git commit -q --allow-empty -m m && git switch -q main && git merge -q --ff-only merged && git push -q
git switch -qc open1 && git commit -q --allow-empty -m o && git switch -q main
git switch -qc behind HEAD~1 && git commit -q --allow-empty -m b && git push -qu origin behind && git switch -q main"""


@pytest.fixture(scope="module")
def repository(tmp_path_factory):
    folder = tmp_path_factory.mktemp("history") / "app"
    for name, text in FILES.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text)
    for line in HISTORY.splitlines():
        for command in line.split(" && "):
            subprocess.run(shlex.split(command), cwd=folder, check=True, capture_output=True)
    return folder


@pytest.mark.parametrize("rule,command,expected", BY_LOOKING)
def test_rules_that_need_a_look_at_the_project(repository, rule, command, expected):
    verdict = judge(acts_of("Bash", {"command": command}, lambda: "main", cwd=str(repository), git=git_output), [Rule("m1", rule)], [])
    decision = verdict.decision if rule in verdict.reason else ""
    assert decision != "deny" if expected == "NOTDENY" else decision == expected
