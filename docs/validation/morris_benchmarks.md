# Morris antenna benchmark validation

These deterministic benchmarks verify the screening algorithm against transparent antenna scaling laws. They are not CST validation results.

| Benchmark | Expected dominant | Found ranking | Pass |
|---|---|---|---|
| half_wave_dipole | total_length_m | total_length_m, wire_radius_mm, feed_gap_mm | PASS |
| quarter_wave_monopole | radiator_length_m, ground_radius_m | radiator_length_m, ground_radius_m, wire_radius_mm | PASS |
| rectangular_microstrip_patch | patch_length_mm, epsilon_r | patch_length_mm, epsilon_r, substrate_height_mm, patch_width_mm, feed_offset_mm | PASS |
| wideband_cpw_monopole | Rx, Ry, Gx, Gy | Gx, Ry, Gy, Rx, g, w0, H1, w1 | PASS |
