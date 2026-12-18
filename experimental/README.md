# Experimental prototypes

These research prototypes are not part of the installed `fdprc` API and are
not supported by the C99 exporter. Run commands from the repository root
after `python -m pip install -e .`.

* Paired-strand and Gaussian-envelope experiments:
  `python -m experimental.benchmark_mirror_shock`. The experimental class is
  `experimental.reservoir.ExperimentalReservoir`.
* Template-hybrid ECG: `python -m experimental.mitbih_benchmark --offline`.
  The benchmark includes shared dataset utilities used by the edge example;
  its template model is not exported. Optional extras are `.[realdata]` and
  `.[accelerated]`.
* Quantum: install `.[quantum]`, then run
  `python -m experimental.quantum_benchmark`. The optional `--ibm` submits
  work to IBM Quantum and may incur charges.
* Interactive app: install `.[demo]`, then run
  `streamlit run experimental/streamlit_app.py`.

See [RESULTS.md](../RESULTS.md) for experimental protocols and limitations.
