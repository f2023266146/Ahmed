# CCP-1 SmogCast — 48-Hour Smog Forecast for Lahore (Phase 1)

## Team Members
- Ahmed — f2023266146
- Talha Rasheed — f2023266105
- Talha Tahir — f2023266106
- Maryam Fatima — f2023266063
- Danish Zafar — f2023266147

## Files
- `smog_serial.c` — Verified serial baseline + 9-check verification suite
- `smog_omp.c` — OpenMP parallel implementation

## Build & Run

### Serial Baseline
```bash
gcc -O3 -march=native -ffp-contract=off -o smog_serial smog_serial.c -lm
./smog_serial test
./smog_serial S 3

```

### OpenMP Version
```bash
gcc -O3 -march=native -fopenmp -ffp-contract=off -o smog_omp smog_omp.c -lm
./smog_omp test
./smog_omp S 3
```

## Data & Generator
Uses a self-made deterministic synthetic generator included in the source code. The instructor-supplied generator has not yet been supplied; `gen_*` functions will be replaced once provided.

## Honest Reporting & Notes
- Tier XL was not run in serial; characterized analytically in the Phase 1 report.
- Platform speedup numbers in Phase 1 are predictions/placeholders to be verified in Phase 2.
- AI assistant disclosure: [Write what you used AI for, or write "None."]
