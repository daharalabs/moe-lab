PY ?= python

.PHONY: test e2e site check golden ablation manifest hooks skill-check

test:          ## unit + integration + regression, CPU, a few seconds
	$(PY) -m pytest tests -q -n auto --ignore=tests/e2e

e2e:           ## stub data -> 2 tiny runs -> results JSON -> site data
	$(PY) -m pytest tests/e2e -q

site:          ## README numbers == results, data.js fresh, local links resolve
	$(PY) tools/check_numbers.py
	$(PY) tools/check_site.py
	$(PY) tools/check_notebooks.py

check:         ## everything CI runs that needs no network
	$(PY) -m ruff check .
	$(PY) -m pytest tests -q -n auto
	$(PY) tools/make_manifest.py --check
	$(PY) tools/check_numbers.py
	$(PY) tools/check_site.py
	$(PY) tools/check_notebooks.py
	$(PY) tools/check_no_removal.py

golden:        ## regenerate tests/golden/*.json (review the diff before committing)
	$(PY) tools/make_golden.py

manifest:      ## add new result/log/figure files to results/MANIFEST.sha256 (never edits a listed one)
	$(PY) tools/make_manifest.py

ablation:      ## estimate the cost of a run first:  make ablation NAME=my-run [MAX_USD=5]
	@test -n "$(NAME)" || (echo "usage: make ablation NAME=<run name>"; exit 2)
	$(PY) tools/cost_guard.py $(NAME) --max-usd $(or $(MAX_USD),5) --volume moe-lab-data
	@echo "cost ok. launch: modal run tools/modal_app.py --task train --names $(NAME)"

hooks:         ## install the git hooks (ruff, commit-message guard)
	pre-commit install --install-hooks -t pre-commit -t commit-msg

skill-check:   ## the moe-lab skill: frontmatter, scripts, guards, CPU rehearsal
	$(PY) -m pytest tests/unit/test_skill.py -q -p no:cacheprovider
