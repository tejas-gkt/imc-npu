PYTHON ?= python3
export OMP_NUM_THREADS = 1
export OPENBLAS_NUM_THREADS = 1

.PHONY: all lint test run wave experiments synth clean
all: lint test synth

lint:
	verilator --lint-only -Wall -Wno-DECLFILENAME -Irtl rtl/*.sv --top imc_npu_top

test:            ## first run builds four simulators, about 1 min
	$(PYTHON) -m pytest -q -n 4 tests

run:             ## compile the residual CNN and run one image on the RTL
	$(PYTHON) compile_and_run.py

wave:            ## the same, and write build/wave.vcd
	$(PYTHON) compile_and_run.py --vcd

experiments:     ## regenerate results/, about 2 min
	cd experiments && $(PYTHON) run_all.py

synth:           ## about 2 min
	yosys -q syn/synth.ys && cat results/synth_stats.txt

clean:
	rm -rf build .pytest_cache && find . -name __pycache__ -exec rm -rf {} +
