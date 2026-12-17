# General setup
VENV = .venv
PYTHON = $(VENV)/bin/python
PIP = $(VENV)/bin/pip

OUTPUT = data/processed
DATA_DIR = data/raw
VLLM_ZIP = $(DATA_DIR)/vllm-0.10.1.zip
VLLM_DIR = $(DATA_DIR)/vllm-0.10.1
VLLM_URL = https://github.com/vllm-project/vllm/archive/refs/tags/v0.10.1.zip

REQUIREMENTS = data/requirements/requirements.txt

MYPY_FLAGS = --strict --no-error-summary


# Caches
CACHE_ROOT = .cache
UV_CACHE = $(CACHE_ROOT)/uv
HF_CACHE = $(CACHE_ROOT)/huggingface
PIP_CACHE = $(CACHE_ROOT)/pip
XDG_CACHE = $(CACHE_ROOT)/xdg
TORCH_CACHE = $(CACHE_ROOT)/torch

UV_CACHE_DIR = $(CURDIR)/$(UV_CACHE)
HF_CACHE_DIR = $(CURDIR)/$(HF_CACHE)
PIP_CACHE_DIR = $(CURDIR)/$(PIP_CACHE)
XDG_CACHE_DIR = $(CURDIR)/$(XDG_CACHE)
TORCH_CACHE_DIR = $(CURDIR)/$(TORCH_CACHE)

HF_HUB_DISABLE_XET ?= 1
UV_SETUP = UV_CACHE_DIR="$(UV_CACHE_DIR)" UV_LINK_MODE=copy
HF_SETUP = HF_HOME="$(HF_CACHE_DIR)" HUGGINGFACE_HUB_CACHE="$(HF_CACHE_DIR)/hub" TRANSFORMERS_CACHE="$(HF_CACHE_DIR)/transformers" HF_HUB_DISABLE_XET="$(HF_HUB_DISABLE_XET)"
PIP_SETUP = PIP_CACHE_DIR="$(PIP_CACHE_DIR)"
TORCH_SETUP = TORCH_HOME="$(TORCH_CACHE_DIR)"

CACHE_SETUP = XDG_CACHE_HOME="$(XDG_CACHE_DIR)" $(UV_SETUP) $(HF_SETUP) $(PIP_SETUP) $(TORCH_SETUP)


# Make clean target files
TRASH = src/__pycache__ src/chunking/__pycache__ src/indexing/__pycache__ src/design/__pycache__ src/responses/__pycache__ __pycache__ \
		.mypy_cache \
		$(CACHE_ROOT) \
		$(VENV) $(OUTPUT)/bm25_index $(OUTPUT)/chunks data/output data/processed $(VLLM_DIR) $(VLLM_ZIP)


# ANSI codes
GREEN = \033[0;32m
RED = \033[0;31m
YELLOW = \033[0;33m
BOLD = \033[1m

SUCCESS = \033[1;92m
RESET = \033[0m


# Make targets

install:
	@echo "$(BOLD)Initializing project environment:$(RESET)"

	@mkdir -p "$(UV_CACHE_DIR)" "$(HF_CACHE_DIR)/hub" "$(HF_CACHE_DIR)/transformers" "$(PIP_CACHE_DIR)" "$(XDG_CACHE_DIR)" "$(TORCH_CACHE_DIR)"

	@echo "$(YELLOW)Creating virtual environment and installing dependencies...$(RESET)"
	@$(CACHE_SETUP) uv sync
	@echo "$(GREEN)All dependencies successfully installed$(RESET)"

	@echo "\n$(SUCCESS)Project can now be run safely!$(RESET)"


download-data:
	@echo "$(YELLOW)Downloading vLLM v0.10.1 source archive...$(RESET)"
	@mkdir -p $(DATA_DIR)
	@curl -L -o $(VLLM_ZIP) $(VLLM_URL)
	@echo "$(YELLOW)Extracting archive...$(RESET)"
	@unzip -q -o $(VLLM_ZIP) -d $(DATA_DIR)
	@echo "$(GREEN)vLLM source ready at $(VLLM_DIR)$(RESET)"


run:
	@$(CACHE_SETUP) uv run python -m src $(ARGS)

run-index:
	@$(CACHE_SETUP) uv run python -m src index $(ARGS)

run-search:
	@$(CACHE_SETUP) uv run python -m src search $(ARGS)

run-search-dataset:
	@$(CACHE_SETUP) uv run python -m src search-dataset $(ARGS)

run-answer:
	@$(CACHE_SETUP) uv run python -m src answer $(ARGS)

run-answer-dataset:
	@$(CACHE_SETUP) uv run python -m src answer-dataset $(ARGS)

run-evaluate:
	@$(CACHE_SETUP) uv run python -m src evaluate $(ARGS)


lint:
	@echo "$(BOLD)Verifying project source code:$(RESET)"

	@echo "$(YELLOW)Running flake8...$(RESET)"
	@$(CACHE_SETUP) $(PYTHON) -m flake8 src
	@echo "$(GREEN)No formatting errors found$(RESET)"

	@echo "\n$(YELLOW)Running mypy...$(RESET)"
	@$(CACHE_SETUP) $(PYTHON) -m mypy src $(MYPY_FLAGS)
	@echo "$(GREEN)No typing errors found$(RESET)"

	@echo "\n$(SUCCESS)Success: no errors found in source code!$(RESET)"


test:
	@echo "$(BOLD)Running test suite:$(RESET)"
	@$(CACHE_SETUP) $(PYTHON) -m pytest tests -v


debug:
	@$(CACHE_SETUP) $(PYTHON) -m pdb -m src


clean:
	@echo "$(YELLOW)Initiating cleanup operation...$(RESET)"
	@found=0; \
	for i in $(TRASH); do \
		if [ -d "$$i" ]; then \
			echo " - Removed directory $(RED)'$$i'$(RESET)"; \
			found=1; \
		elif [ -e "$$i" ]; then \
			echo " - Removed file $(RED)'$$i'$(RESET)"; \
			found=1; \
		fi; \
	done; \
	if [ $$found -eq 0 ]; then \
		echo "$(GREEN)Nothing to clean :)$(RESET)"; \
	fi
	@rm -rf $(TRASH)
	@echo "$(SUCCESS)\nCleanup complete!$(RESET)"
