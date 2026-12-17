# Run the package on a Colab GPU through the Colab CLI (dev dependency: `uv sync`).
#   make colab-up                          create the session
#   make colab-push                        install the current code on it
#   make colab-run FILE=path/to/script.py  run a local script there
#   make colab-down                        stop the session

SESSION ?= indoor
GPU     ?= L4
COLAB   := uv run colab

PKG     := build/pkg.tgz
REMOTE  := /content/pkg

.PHONY: pack colab-up colab-push colab-run colab-status colab-down

pack:
	mkdir -p build
	tar czf $(PKG) --exclude='__pycache__' pyproject.toml uv.lock README.md src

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

colab-run:
	@test -n "$(FILE)" || (echo "usage: make colab-run FILE=path/to/script.py" && exit 1)
	$(COLAB) exec -s $(SESSION) --timeout 0 -f $(FILE)

colab-status:
	$(COLAB) status -s $(SESSION)

colab-down:
	$(COLAB) stop -s $(SESSION)
