# Run the package on a Colab GPU through the Colab CLI (dev dependency: `uv sync`).
#   make colab-up                          create the session
#   make colab-push                        install the current code on it
#   make colab-script SCRIPT=evaluate ARGS="fasterrcnn_ft --split test"
#                                          run one of scripts/ there, with arguments
#   make colab-run FILE=path/to/script.py  run any local script there
#   make colab-down                        stop the session

SESSION ?= indoor
GPU     ?= L4
COLAB   := uv run colab

PKG     := build/pkg.tgz
REMOTE  := /content/pkg

.PHONY: pack colab-up colab-push colab-script colab-run colab-status colab-down

pack:
	mkdir -p build
	tar czf $(PKG) --exclude='__pycache__' pyproject.toml uv.lock README.md src scripts

colab-up:
	$(COLAB) new -s $(SESSION) --gpu $(GPU)

# Upload, extract over a clean folder, install editable, restart the kernel so the install is importable
colab-push: pack
	$(COLAB) upload -s $(SESSION) $(PKG) $(REMOTE).tgz
	echo 'import shutil, subprocess, sys, tarfile; \
	shutil.rmtree("$(REMOTE)", ignore_errors=True); \
	tarfile.open("$(REMOTE).tgz").extractall("$(REMOTE)", filter="data"); \
	subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", "$(REMOTE)"], check=True)' \
	| $(COLAB) exec -s $(SESSION) --timeout 0
	$(COLAB) restart-kernel -s $(SESSION)

# colab exec -f can't pass arguments, so run the pushed copy of scripts/$(SCRIPT).py with runpy and our argv
colab-script:
	@test -n "$(SCRIPT)" || (echo 'usage: make colab-script SCRIPT=evaluate ARGS="fasterrcnn_ft"' && exit 1)
	echo 'import runpy, shlex, sys; \
	sys.argv = ["$(SCRIPT).py", *shlex.split("""$(ARGS)""")]; \
	runpy.run_path("$(REMOTE)/scripts/$(SCRIPT).py", run_name="__main__")' \
	| $(COLAB) exec -s $(SESSION) --timeout 0

colab-run:
	@test -n "$(FILE)" || (echo "usage: make colab-run FILE=path/to/script.py" && exit 1)
	$(COLAB) exec -s $(SESSION) --timeout 0 -f $(FILE)

colab-status:
	$(COLAB) status -s $(SESSION)

colab-down:
	$(COLAB) stop -s $(SESSION)
