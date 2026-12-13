# 3.0g: the numbers stage G3's budget and cap are set from

Written by `docs/runs/3.0g/measure/g0_numbers.py` (3.0g stage G0, item 4) from `data/runs/duel_gru_3_0f/metrics.jsonl` (read only): records 145 to 244 are 3.0d's 100 updates (run_update 0 to 99), 245 to 282 3.0f's 38 (run_update 0 to 37); each slice checked by its own fields.

## 1. The turn's and the pitch's move per update in 3.0d (`kl_heads[3]`, `kl_heads[4]`)

| Output | 90th percentile | Twice it (the card's budget) | Median | Largest | Updates |
|---|---|---|---|---|---|
| turn | 0.01597 | 0.03193 | 0.01431 | 0.01810 | 100 |
| pitch | 0.01468 | 0.02936 | 0.01211 | 0.01700 | 100 |

Against it, 3.0f's own updates (the same field): turn 0.0059, 0.0071, 0.0121, 0.0165, 0.0275, 0.0524, 0.0551, 0.0465, 0.0440, 0.0430, 0.0376, 0.0419, 0.0427, 0.0397, 0.0404, 0.0409, 0.0374, 0.0378, 0.0384, 0.0381, 0.0373, 0.0374, 0.0368, 0.0399, 0.0387, 0.0406, 0.0411, 0.0454, 0.0444, 0.0456, 0.0449, 0.0450, 0.0460, 0.0470, 0.0500, 0.0506, 0.0505, 0.0525; pitch 0.0068, 0.0088, 0.0125, 0.0149, 0.0229, 0.0490, 0.0512, 0.0405, 0.0396, 0.0372, 0.0340, 0.0352, 0.0366, 0.0322, 0.0359, 0.0355, 0.0326, 0.0321, 0.0320, 0.0317, 0.0302, 0.0321, 0.0291, 0.0303, 0.0288, 0.0307, 0.0337, 0.0338, 0.0350, 0.0335, 0.0366, 0.0342, 0.0357, 0.0359, 0.0378, 0.0396, 0.0381, 0.0401.
3.0f's updates over twice 3.0d's 90th percentile: turn 33 of 38, pitch 31 of 38.

## 2. The push on his memory in 3.0f's updates 1 to 8 (`d30f.memory`)

One minibatch an update; 'signals' is all six of 3.0f's signals together (the aim's alone was not recorded).

| Update | usual gru | usual enc | usual attn | signals gru | signals enc | signals attn | ratio gru | ratio enc | ratio attn |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.2544 | 0.3822 | 0.6542 | 0.1138 | 0.1829 | 0.3143 | 0.4475 | 0.4786 | 0.4804 |
| 2 | 0.2710 | 0.4146 | 0.7927 | 0.0665 | 0.1045 | 0.2003 | 0.2455 | 0.252 | 0.2527 |
| 3 | 0.2929 | 0.5010 | 1.2694 | 0.0678 | 0.1146 | 0.1707 | 0.2315 | 0.2288 | 0.1345 |
| 4 | 0.2650 | 0.4350 | 0.7496 | 0.1012 | 0.1659 | 0.3464 | 0.382 | 0.3814 | 0.4621 |
| 5 | 0.3301 | 0.4997 | 0.8841 | 0.0797 | 0.1393 | 0.1891 | 0.2415 | 0.2787 | 0.2139 |
| 6 | 0.2683 | 0.4426 | 0.7840 | 0.1551 | 0.2863 | 0.3742 | 0.5781 | 0.6468 | 0.4773 |
| 7 | 0.2479 | 0.4120 | 0.5759 | 0.1470 | 0.2249 | 0.5724 | 0.5927 | 0.5459 | 0.9939 |
| 8 | 0.3039 | 0.5492 | 0.7300 | 0.1326 | 0.2364 | 0.3415 | 0.4364 | 0.4305 | 0.4678 |
| mean 1-8 | 0.2792 | 0.4545 | 0.8050 | 0.1080 | 0.1818 | 0.3136 | 0.3867 | 0.4001 | 0.3896 |

Half the usual pay's push (the card's cap on the aim label's push on his memory), the mean of updates 1 to 8: gru 0.1396, enc 0.2273, attn 0.4025.

## 3. The movement-and-aim part's adds (`d30.move_aim_rms`)

| | Record | Update | aim | aim_weapon | keys | fire | fire_weapon |
|---|---|---|---|---|---|---|---|
| 3.0d's start | 145 | 1 | 0.000809 | (none) | 0.00099 | 0.000668 | (none) |
| 3.0d's end | 244 | 100 | 0.169748 | (none) | 0.017925 | 0.004514 | (none) |
| 3.0f's start | 245 | 1 | 0.172704 | 0.006949 | 0.017434 | 0.007854 | 0.005222 |
| 3.0f's end | 282 | 38 | 25.812655 | 25.117467 | 0.21599 | 9.368077 | 9.362618 |

'aim' is the aim's whole add (teacher/train/ppo_loss30.py: move_aim.aim_add, the shared final layer's add and the weapon's own layer's); 'aim_weapon' the weapon's own layer's add alone (version 2 and 3 parts only).
