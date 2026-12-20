# `urban-grid` (`v5.2.0`) — Standalone Microscopic Traffic, GTFS Transit, 50k+ `wgpu` Crowd & Multi-Hazard Urban Resilience Workbench

![Urban-Grid Headless Workbench](validation/headless_screenshot.png)

**`urban-grid` (`v5.2.0`)** is a standalone, pure-Rust urban planning, fixed-route public transit, 50k+ agent microscopic traffic, and multi-lifeline hazard/resilience workbench. It compiles [OpenStreetMap](https://wiki.openstreetmap.org/wiki/Key:highway) (`.osm` XML, `.osm.pbf`, and Overpass API) and [GTFS Schedule](https://gtfs.org/documentation/schedule/reference/) feeds into 3.5 m metric lane geometry, coupling [Wilson (1967)](https://www.semanticscholar.org/paper/A-statistical-theory-of-spatial-distribution-models-Wilson/2f8308996a9bf467ad7548fcdd357504938c2ad6) IPF gravity distribution, [McFadden (1974)](https://escholarship.org/uc/item/61s3q2xr) logit mode split, [Treiber et al. (2000) `IDM`](https://link.aps.org/doi/10.1103/PhysRevE.62.1805) + [Kesting et al. (2007) `MOBIL`](https://akesting.de/download/MOBIL_TRR_2007.pdf) traffic, [Varaiya (2013)](https://www.semanticscholar.org/paper/The-Max-Pressure-Controller-for-Arbitrary-Networks-Varaiya/abafcf4d5f1231c05d385dd36ed7fca420da293f) Max-Pressure adaptive signal control, emergency vehicle preemption & [Daskin (1983) `MEXCLP`](https://pubsonline.informs.org/doi/10.1287/trsc.17.1.48) / [Larson (1974) hypercube](https://www.researchgate.net/publication/222270336_A_hypercube_queuing_model_for_facility_location_and_redistricting_in_urban_emergency_services) siting, coupled power/water/wastewater/burn-scar/WTP lifelines, and FEMA recovery logistics across a custom 3-pass `wgpu` `@compute` + instanced WGSL workbench, `Ratatui` terminal console, and `Clap` CLI.

## Workspace Architecture

- **`crates/ug-core`**: `#![forbid(unsafe_code)]` pure-Rust zero-unwrap deterministic simulation, active-graph 15-minute multimodal routing (`environment.rs`), multi-siren corridor preemption & `IDM`-bounded emergency yielding (`emergency.rs`, `traffic.rs`), OSM/GTFS compilation (`osm.rs`, `network.rs`, `transit_gtfs.rs`), zoning & interactive CAD/undo (`zoning.rs`, `network_edit.rs`, `history.rs`), facility siting/redistricting/diurnal profiles (`mclp.rs`, `hypercube.rs`, `diurnal.rs`, `resilience.rs`), multi-scenario resilience scorecard diff analyzer (`Baseline` vs. `TOD` vs. `Max-Pressure` vs. `Contraflow`), coupled lifelines & multi-hazard resilience (`utilities.rs`, `seismic_mc.rs`, `ffe_conflagration.rs`, `hospital_surge.rs`, `aeromedical_medevac.rs`, `evacuation_contraflow.rs`, `emergency_shelters.rs`, `commodity_resupply.rs`, `transit_evacuation.rs`, `warning_mobilization.rs`, `fema_comms.rs`, `fema_isb_pods.rs`, `fema_usar_debris.rs`, `fema_gsb_drc_tdms.rs`, `wildfire_cameras.rs`, `burn_scar_debris_flow.rs`, `wtp_turbidity_storage.rs`), parallel A/B experiments (`batch_eval.rs`), JSON/CSV persistence (`persistence.rs`), and zero-allocation GPU packers (`gpu_pack.rs`).
- **`crates/ug-app`**: Unified binary (`urban-grid`) bundling the 5-domain `egui` + `wgpu` workbench (`gui.rs`, `wgpu_pass.rs`, `shaders/plume_compute.wgsl`, `shaders/urban_viewport.wgsl`), `Ratatui` terminal mode (`tui.rs`), and headless CLI (`main.rs`, `batch.rs`).

## Controls, Hotkeys & Viewport HUD

| Scope | Control / Hotkey | Behavior |
| :--- | :--- | :--- |
| Global | `F1` / `Home` | Toggle 5-domain Main Entrance Hub (`paused` at `t = 0.0 s`) |
| Global | `Ctrl + K` / `Escape` | Quick-Jump Command Palette / Dismiss active modal or palette |
| Simulation | `Space` | Play / Pause traffic & GPU `@compute` advection-diffusion (skips compute dispatch while paused) |
| Simulation | `[` / `]` | Halve / Double simulation speed (`0.25x .. 16.0x`) |
| Viewport | `R` / `0` / Left-Drag / Wheel | Fit camera to road network / Pan (or paint zones in Tool `5`) / Zoom (`0.18 .. 10.5 px/m`) |
| CAD Tools | `1` .. `7` | `Inspect`, `Draw Road`, `Edit Lanes`, `Convert Roundabout`, `Paint Zoning`, `Place Facility`, `Bridge/Road Closure` |
| Dispatch / Edit | `E` / `Ctrl + Z` / `Ctrl + Y` | Dispatch Emergency Responder / 64-step Undo & Redo |
| HUD & Buffers | Bottom-left / Bottom-right | Contextual units & swatches for all 22 active heatmap layers; dynamic metric scale bar + wind-rose arrow; lock-free double-buffered `gpu_recycle_pool` |

## Quick Start & CLI Subcommands

```bash
# Run full workspace unit & headless validation suite
cargo test --workspace --release

# Run Scawthorn / Hazus Fire-Following-Earthquake (FFE) MC with AWSS Cistern, AGSV Valve, PWSS Hose Tender & Firebreak BCR Portfolio Optimizer
cargo run --release -- ffe --scenario riverfront-bridges --mw 7.5 --wind-mps 10.0 --mitigation-budget-m 6.0 --cisterns 6 --pwss-units 3 --mitigation-csv-out exports/ffe_mitigation_bcr_portfolio.csv --mitigation-json-out exports/ffe_mitigation_bcr_portfolio.json

# Run post-earthquake emergency shelters MC with Clean-Air Shelter Retrofit BCR Portfolio Optimizer (HEPA, MERV-13, 72h microgrids, ATC-20)
cargo run --release -- shelters --scenario riverfront-bridges --filtration merv8 --mw 7.6 --retrofit-budget-m 3.5 --hepa-units 60 --mobile-generators 3 --retrofit-csv-out exports/shelter_clean_air_retrofit_bcr.csv --retrofit-json-out exports/shelter_clean_air_retrofit_bcr.json

# Run post-earthquake hospital ED surge Monte Carlo with ASPR/DMAT ACS surge-bed allocation & inter-hospital transfer optimization
cargo run --release -- surge --scenario riverfront-bridges --mw 7.6 --acs-beds 40 --transfer-ambulances 8 --acs-csv-out exports/hospital_acs_allocation.csv --transfer-csv-out exports/hospital_transfer_plan.csv --plan-json-out exports/hospital_acs_transfer_plan.json

# Run seismic bridge fragility Monte Carlo with Bruneau-triangle retrofit BCR optimization & Weighted Smith's-Rule repair crew scheduling
cargo run --release -- seismic-mc --scenario riverfront-bridges --mw 7.4 --retrofit-budget-m 25 --repair-crews 2 --retrofit-csv-out exports/seismic_retrofit_bcr.csv --retrofit-json-out exports/seismic_retrofit_bcr.json

# Run arterial bridge closure stress-test with budget-K corridor fortification & 3-grid utility protection
cargo run --release -- stress-test --scenario riverfront-bridges --fortify-budget 3 --fortify-csv exports/corridor_fortification.csv --fortify-json exports/corridor_fortification.json

# Run 24-hour solar PV duck-curve, EV evening ramp & N-1 substation microgrid cascade audit
cargo run --release -- utilities --scenario riverfront-bridges --sweep-24h --solar-pct 45 --ev-pct 35 --diurnal-csv-out exports/utility_24h_duck_curve.csv --contingency-csv-out exports/utility_n1_substation_audit.csv --json-out exports/utility_24h_n1_audit.json

# Launch the interactive 120+ FPS egui + wgpu desktop workbench
cargo run --release

# Launch Terminal Studio (Ratatui)
cargo run --release -- tui --scenario riverfront-bridges --gtfs assets/metro_gtfs --max-pressure

# Run headless simulation & export JSON snapshot + 1 Hz CSV telemetry
cargo run --release -- simulate --scenario riverfront-bridges --tod-upzone --seconds 180 --save-snapshot exports/riverfront_tod.json --csv-out exports/riverfront_tod.csv

# Parallel Rayon Fixed-Time vs. Max-Pressure vs. Roundabout sweep
cargo run --release -- batch --scenario harbor-peninsula --gtfs assets/metro_gtfs --seconds 180 --demand-scales 0.75,1.0,1.35 --replicates 2 --csv-out exports/harbor_scorecard.csv
```

Core CLI subcommands: `gui`, `tui`, `simulate`, `compare`, `batch`, `resilience-diff`, `mclp`, `stress-test`, `seismic-mc`, `hypercube`, `redistrict`, `diurnal`, `utilities`, `ffe`, `surge`, `medevac`, `evacuate`, `shelters`, `resupply`, `transit-evac`, `warning`, `fema-comms`, `fema-pods`, `fema-usar`, `fema-recovery`, `wildfire`, `debris-flow`, `wtp-turbidity`, `import` (key flags: `--scenario`, `--osm`, `--gtfs`, `--max-pressure`, `--tod-upzone`, `--seconds`, `--demand-scales`, `--replicates`, `--threads`, `--csv-out`, `--json-out`, `--save-snapshot`).

## Scientific Accuracy & Validation Metrics

- **Workspace Verification**: `cargo test --workspace --release` (`77 passed; 0 failed`: `62` `ug-core` unit tests, `3` `headless_validation` benchmarks, `12` `ug-app` unit/GUI tests; `#![forbid(unsafe_code)]` core with `0` non-test `.unwrap()` calls).
- **FFE Mitigation BCR Portfolio Optimizer (`ffe_conflagration.rs`, `FFE Conflagration` & `Ctrl+K`)**: `optimize_ffe_mitigation_portfolio` solves a budget-, cistern-, and PWSS-constrained marginal-`BCR` portfolio across 75k-gal buried `AWSS` seismic fire cisterns, `ASCE 25-16` automatic gas shutoff valves (`AGSV`), 5-inch `LDH` `PWSS` hose tenders, and Class-A cladding/parapet firebreaks coupled to Hamada directional downwind exposure and `< 20 psi` dry-hydrant risk, wired to `ffe --mitigation-budget-m --cisterns --pwss-units --mitigation-csv-out --mitigation-json-out`, the GUI **FFE Conflagration** panel, and `Ctrl+K`.
- **Clean-Air Shelter Retrofit BCR Portfolio Optimizer (`emergency_shelters.rs`, `Clean-Air Shelters` & `Ctrl+K`)**: `optimize_shelter_clean_air_retrofit_plan` solves a budget-, HEPA-unit-, and generator-constrained Benefit-Cost Ratio (`BCR`) portfolio across Portable `HEPA` banks, `MERV-13` HVAC + airlock retrofits, 72-hour backup microgrids, and `ATC-20` seismic bracing to project `ASHRAE 44` indoor `PM2.5` cuts, clean-air compliance lift, gained usable cots, and WHO 2021 / Reid-Aguilera avoided acute smoke-attributable respiratory ED visits, wired to `shelters --retrofit-budget-m --hepa-units --mobile-generators --retrofit-csv-out --retrofit-json-out`, the GUI **Clean-Air Shelters** panel, and `Ctrl+K`.
- **ASPR/DMAT ACS Surge-Bed & Inter-Hospital Transfer Optimizer (`hospital_surge.rs`, `ED Surge` & `Ctrl+K`)**: `optimize_hospital_surge_transfers_and_acs` couples greedy marginal-benefit `DMAT`/`ACS` tent-bed allocation with spatial-network inter-hospital load-balancing ambulance transfers to project Red/Burn ED wait reduction, Golden-Hour survival lift, and estimated lives saved, wired to `surge --acs-beds --transfer-ambulances --acs-csv-out --transfer-csv-out --plan-json-out`, the GUI **ED Surge** panel, and `Ctrl+K`.
- **Seismic Retrofit BCR & Repair Crew Scheduler (`seismic_mc.rs`, `Seismic MC` & `Ctrl+K`)**: `optimize_seismic_retrofit_and_crew_schedule` ranks unretrofitted bridges by Benefit-Cost Ratio (`BCR`) under a capital budget (`$M`) to project Bruneau 90-day Resilience Index (`R90`) gains and schedules parallel heavy bridge-repair crews via Weighted Smith's Rule (`w_i / p_i`) vs. FIFO, wired to `seismic-mc --retrofit-budget-m --repair-crews --retrofit-csv-out --retrofit-json-out`, the GUI **Seismic MC** panel, and `Ctrl+K`.
- **24h Duck-Curve & N-1 Substation Microgrid Audit (`utilities.rs`, `Utilities` & `Ctrl+K`)**: `evaluate_utility_24h_and_contingency_audit` sweeps 24-hour coupled solar PV duck-curve / EV charging ramps, 20-psi fire-hydrant pressure, and EPA RDII sewer `d/D` alongside exhaustive N-1 substation trip cascades (grid-only vs. microgrid/diesel backup recovery) with CLI (`utilities --sweep-24h --diurnal-csv-out --contingency-csv-out --json-out`), GUI **24h Duck-Curve & N-1** panel, and `Ctrl+K` quick-jump execution.
- **Corridor Fortification & Palette Navigation (`resilience.rs`, `gui.rs`)**: `plan_corridor_fortification_portfolio` implements Church-Scaparra-Middleton budget-`K` bridge/arterial hardening coupled with 3-grid utility lifeline protection (`stress-test --fortify-budget` CLI/CSV/JSON + `N-1/N-2` GUI panel), and `Ctrl+K` Command Palette adds `ArrowUp`/`ArrowDown` cursor selection.
- **Active-Graph 15-Min Routing & Acoustic Noise (`environment.rs`)**: Routes parcel 15-minute accessibility strictly across open road/bridge links (`!seg.closed`), lowering `access_15min_pct` cleanly when all river bridges close; corridor `noise_dba` scales physically with open lane density, fleet heavy mix, and rolling speed `(v_kph / 35)^2.4`.
- **Multi-Siren Yielding & Plume/Shader Fidelity (`emergency.rs`, `traffic.rs`, `plume_compute.wgsl`, `urban_viewport.wgsl`)**: Stores multiple sirens per segment (`Vec<Vec<f64>>`), caps yielding braking per step (`<= idm.hard_decel_mps2`), scales 2D stencil diffusion by `dt / dx^2` (CFL-clamped), zeroes wind drift on `AgentDensity`, derives GPU iso-contours directly from float32 scalar fields, and decouples vehicle LOD `px_radius` from `halo_scale`.
- **Headless Benchmarks ([`validation/README.md`](validation/README.md))**: T1 fundamental diagram (`240 -> 2,100 veh/h/ln` on `32.56` lane-km, `0` collisions, min bumper headway `1.929 m`); T2 NFPA 1710 siting (`100.0%` 4-min parcel coverage under MCLP, `p90 = 33.9 s` under 4-station `MEXCLP`/hypercube); T3 Cascadia M9.0 seismic lifelines + contraflow evacuation.

## Documentation & Citation

- **User Guide & Scientific Methods**: [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md), [`docs/SCIENTIFIC_METHODS.md`](docs/SCIENTIFIC_METHODS.md), [`docs/urban-grid-v5.2-user-guide.pdf`](docs/urban-grid-v5.2-user-guide.pdf)
- **CRV Science Apps Hub**: <https://crvscience.com/apps>
- **Companion Preprint (`APP-PREPRINT-11`)**: *Urban-Grid: Modeling City Traffic, Emergency Response Coverage, and Earthquake Evacuation* — <https://crvscience.com/apps/preprints/urban-grid-microscopic-traffic-resilience>
- **Concept DOI**: [`10.5281/zenodo.24222394`](https://doi.org/10.5281/zenodo.24222394)
- **Source Repository**: <https://github.com/bpwhite/crvscience-urban-grid>
- **Citation Metadata**: [CITATION.cff](CITATION.cff)
- **License**: GNU General Public License v3.0 or later (`GPL-3.0-or-later`).
