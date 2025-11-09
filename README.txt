This repository hosts a custom simulator for an ASIC with all-to-all interconnect
built with monolithic 3D, developed alongside Stanford's Robust Systems
Group. 

Hardware parameters live in:
  • `HardwareSpec/system.toml` for array geometry, routing hierarchy, and resource counts
  • `HardwareSpec/tech.toml` for per-unit bandwidth, SRAM/RRAM energy, and refresh costs
Clone the defaults, edit the values, and pass the new filenames through your launcher or
environment to explore alternative fabrics.

`Testing/try_test_model.py` currently supports these workloads out of the box:
  • `mobilebert`
  • `llama3-1b`, `llama3-3b`, and `llama2-7b` for autoregressive decoders (set `--decode`
    to exercise the locally exported llama decode step)
  • `bert` (base uncased) 
  • `resnet50`

Invoke the simulator with:

```bash
python Testing/try_test_model.py \
  --model mobilebert \
  --max_length 128 \
  --num_pe 160 \
  --int_bw 0.1125 \
  --mem_bw 1.8 \
  --moe 1 \
  --csv_output Testing/simulation_logs/mobilebert.csv
```

Key arguments:
  • `--model` chooses the workload listed above
  • `--max_length` sets the token horizon for encoder runs
  • `--num_pe` overrides the number of processing elements instantiated from the 3D fabric
  • `--int_bw` / `--mem_bw` reshape the on-die all-to-all vs. off-chip bandwidth budget
  • `--moe` scales mixture-of-expert fan-out in the scheduling model
  • `--decode` switches llama3-1b into a single-token decode path exported via FX
  • `--csv_output` appends energy, latency, and EDP summaries for later analysis

Each run writes a timestamped text log under `Testing/simulation_logs/`; enabling
`--csv_output` captures structured metrics in the same directory, and MAC/PE utilization
plots land in `simulation_plots/` when matplotlib is available.

