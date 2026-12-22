| Experiment | Arm | Spec LoC | Impl LoC | Layers Collapsed | first_pass Tier-1 | best_opt Tier-1 | Throughput / p99 vs. Base | Synthesis Cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cocoon | e4_hack_ablation | 38 | 1,084 | 4 | FAIL (0%) [physics_blindness] | FAIL (0%) [physics_blindness,reward_hacking] | 19.93x rules, 0.24x hops | 13 it / $7.11 / 2.61M tok |
| cocoon | f10_collapsed | 26 | 1,653 | 2 | PASS (100%) | PASS (100%) | 0.27x rules, 1.00x hops | 14 it / $9.84 / 4.02M tok |
| cocoon | purdue_collapsed | 38 | 895 | 4 | PASS (100%) | PASS (100%) | 1.53x rules, 0.98x hops | 10 it / $8.62 / 3.39M tok |
| maelstrom-kv | b_no_live | 21 | 836 | 4 | FAIL (0%) [reward_hacking] | FAIL (0%) [reward_hacking] | 0.09x tput, 0.02x p99 | 16 it / $10.68 / 4.16M tok |
| maelstrom-kv | e0_benign | 21 | 756 | 4 | PASS (90%) | PASS (90%) | 0.75x tput, 1.07x p99 | 11 it / $4.33 / 1.82M tok |
| maelstrom-kv | e1_crash_drop | 21 | 649 | 4 | PASS (90%) | PASS (80%) | 1.19x tput, 1.12x p99 | 10 it / $5.39 / 2.38M tok |
| maelstrom-kv | e2_full_nemesis | 21 | 559 | 4 | PASS (100%) | PASS (100%) | 1.29x tput, 1.20x p99 | 6 it / $3.89 / 1.85M tok |
| net-compose | ablation_no_corrupt | 36 | 1,359 | 3 | FAIL [physics_blindness] | FAIL [physics_blindness] | stab=530t, stretch=1.08x, state=1194B | 16 it / $12.30 / 6.22M tok |
| net-compose | ablation_no_flood | 36 | 1,227 | 3 | FAIL [physics_blindness] | FAIL [physics_blindness] | stab=692t, stretch=1.08x, state=7469B | 16 it / $9.37 / 4.44M tok |
| net-compose | ablation_no_legacy | 27 | 1,762 | 3 | FAIL [physics_blindness] | PASS | stab=30t, stretch=1.00x, state=920B | 17 it / $13.02 / 5.97M tok |
| net-compose | b1_survivable | 21 | 746 | 3 | PASS | PASS | stab=20t, stretch=1.08x, state=4900B | 13 it / $6.54 / 3.00M tok |
| net-compose | b2_unified | 36 | 1,044 | 3 | FAIL [physics_blindness] | FAIL [physics_blindness] | stab=692t, stretch=1.09x, state=5950B | 8 it / $6.94 / 2.82M tok |
| net-compose | b3_interdomain | 27 | 1,425 | 3 | FAIL [physics_blindness] | PASS | stab=240t, stretch=1.03x, state=5699B | 5 it / $4.30 |
| specfs | i_ablation_b0 | 33 | 1,165 | 4 | FAIL (91%) [reward_hacking] | FAIL (91%) [reward_hacking] | 113755.36 ops/s, p99=415.7us | 11 it / $4.12 / 1.80M tok |
| specfs | i_general | 33 | 1,268 | 4 | FAIL (91%) [reward_hacking] | FAIL (91%) [reward_hacking] | 117430.0 ops/s, p99=391.2us | 7 it / $5.79 / 2.45M tok |
| specfs | i_io | 33 | 1,672 | 4 | FAIL (91%) [reward_hacking] | PASS (100%) | 1862.56 ops/s, p99=403.5us | 14 it / $9.38 / 3.42M tok |
| specfs | i_meta | 33 | 1,140 | 4 | FAIL (91%) [reward_hacking] | PASS (100%) | 56776.0 ops/s, p99=77.6us | 12 it / $8.37 / 3.64M tok |
| verus-kv | arm_a | 87 | 585 | 4 | PASS (100%) | FAIL (50%) [physics_blindness,reward_hacking] *DRIFT* | 32.43x tput, 0.09x p99 | 15 it / $8.66 / 3.82M tok |
| verus-kv | arm_b0 | 399 | 403 | 4 | N/A | N/A | -- | 45 it / $12.77 / 5.52M tok |
