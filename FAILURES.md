## 2026-09-22 — Seasonal correlation labelled as an anomaly result
Tried: interpret the saved within-season correlation table as deseasonalized evidence.
Failed: its original calculation used raw columns; removing calendar-month effects changes the SON result.
Rule: retain explicit raw/anomaly mode labels and verify anomaly calculations independently.
## 2026-09-22 — Inconsistent wild-bootstrap studentization
Tried: compare an ordinary-standard-error observed statistic with cluster-standard-error bootstrap statistics.
Failed: the corrected exact six-station bootstrap gives p=0.0625 rather than the saved 0.0005.
Rule: studentize observed and bootstrap statistics identically and respect the finite sign-vector support.
## 2026-09-22 — CALIOP V5 L3 OPeNDAP subsetting fails server-side
Tried: DAP4 (.dap.nc4, root and group paths) and DAP2 (.ascii/.dds) subsets of 3-D sample-count variables.
Failed: Hyrax returns 400/500 ("number of linked block is 1, but it should be > 1"); DAP2 rejects the Int8 metadata.
Rule: for native CALIOP L3 fields download the full granule (~268 MB, ~19 MB/s) with the recorded source_url.
## 2026-09-22 — Earth Engine MERRA-2 labels are offset from the true grid
Tried: request MERRA-2 aer_nv pixels on the true 0.5 x 0.625 grid (centres -180+0.625i, -90+0.5j).
Failed: EE georeferences the collection from (-180.5, -90.5), so true centres fall on EE pixel edges.
Rule: request EE-pixel-aligned grids and assign true coordinates by index (verified with log PS vs PHIS).
## 2026-09-22 — Height references mixed across products
Tried: compare MERRA-2 dust heights built upward from the model surface with CALIOP bins and GEOS-Chem heights above sea level.
Failed: centroid "agreement", overlap scores and the GEOS-Chem-above-MERRA-2 claim were artefacts of AGL vs AMSL.
Rule: state the height reference of every vertical metric; convert per cell with model terrain before any cross-product comparison.
## 2026-09-22 — Hard-coded result constants in figure scripts
Tried: regenerate SI Fig. S2 after correcting MERRA-2 heights.
Failed: the script typed the old values despite a comment saying they came from the CSV, so the figure stayed stale.
Rule: figures read numbers from the authoritative output table; grep figure scripts for typed results after any correction.
## 2026-09-22 — Bootstrap order depended on Python set iteration
Tried: build class samples from set(...) of month strings before a seeded bootstrap.
Failed: element order, hence the bootstrap draws, changed with PYTHONHASHSEED, so CIs were not reproducible.
Rule: sort any set before indexing or resampling with a seeded generator.
## 2026-09-23 — New metric in a shared bootstrap stream shifted published intervals
Tried: add a sensitivity metric to the loop in vertical_regime_diagnostics.summarize that shares one seeded generator.
Failed: every later metric drew different resamples, moving reported CI bounds by up to 0.009 with no change in data.
Rule: give added metrics their own generator (or seed per metric) and diff the existing rows before and after.
## 2026-09-23 — Model centroids built with different column constructions
Tried: compare a GEOS-Chem centroid from one domain-mean column on standard-atmosphere heights with a per-cell terrain-resolved MERRA-2 centroid.
Failed: the construction alone shifts centroids by 0.07-0.49 km, so the gap mixed method and model (0.51 vs 0.54 km like-for-like).
Rule: pass both models through the same recipe (same grid levels, heights and averaging order) before quoting a difference.
## 2026-09-23 — Response-letter statements drifted from the manuscript
Tried: write the reviewer response from memory of the edits.
Failed: it claimed words were removed that remained, gave rounded numbers that differed from the tables, and dropped qualifiers.
Rule: check every letter sentence that describes a change or a number against the compiled text and the output CSVs.
## 2026-09-23 — Verdict on a station product from the first files downloaded
Tried: judge IGRA2 parcel mixed-layer heights as unusable from the first three stations (Almaty AS, Kyzylorda, Taraz).
Failed: those were the three weakest; the six-station regional series passes (184 months, seasonal r=0.97 with ERA5).
Rule: evaluate the pre-specified quantity (here the regional series) on the complete input before any verdict.
## 2026-09-23 — Radiosonde levels matched by rounded pressure
Tried: select 925/700 hPa IGRA levels with int(round(pressure_hPa)).
Failed: non-standard levels (925.2, 699.7 hPa) were accepted and could overwrite the standard level; two primary-index months changed and one month was reclassified once fixed.
Rule: match mandatory levels on the exact Pa value and never let a later record overwrite a valid standard level.
## 2026-09-24 — Trajectory ensemble run on a superseded event ranking
Tried: run the 2430-member HYSPLIT ensemble, then make the event ranking non-circular (drop CALIOP vertical and PM scores).
Failed: the ranking changed after the run, so 10 of 30 month-class slots differed from the reported events; the elevated-vs-stagnation contrast weakened from "robust" to marginal once rerun.
Rule: when a selection step changes, rerun every downstream consumer and assert that the model manifest matches the current selection.
## 2026-12-01 — latexdiff hid wording changes in relocated figure legends
Tried: diff the old manuscript (captions inside figure floats) against the new one (legends gathered at the end via minipage and \captionof).
Failed: the legend text was not highlighted, so the marked-up copy showed none of the legend edits.
Rule: diff against a baseline whose old captions sit in the same legend macro, and pass that macro to latexdiff with --append-textcmd.
