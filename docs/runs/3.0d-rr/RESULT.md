# 3.0d-rr: what it showed

Ran 2026-12-16 00:06 to 12:55, all 80 updates (crashed once at 05:33 after update 33: the graphics card's memory in pieces; resumed 05:38
from that save with `expandable_segments`, W-218). End check done 13:50; nothing of the run left running. Run folder
`data/runs/duel_gru_3_0d_rr`. Card: `CARD.md`. Not judged: the owner decides.

## Checks against 3.0d's end (200 games, 100 at 5 and 10)

| Run-update | Record | Frag share | Best / worst map (frag share) |
|---|---|---|---|
| 0 (the baseline, the ban untrained) | 0-200 | 10.5% | aerowalk 16% / campgrounds 7% |
| 5 | 0-100 | 13.3% | |
| 10 | 0-100 | 18.5% | |
| 20 | 8-192 | 23.1% | lostworld 34% / campgrounds 9% |
| 40 | 8-192 | 22.0% | lostworld 35% / campgrounds 4% |
| 60 | 7-193 | 24.7% | aerowalk 33% / campgrounds 6% |
| 80 (end) | 15-185 | 24.5% | bloodrun 37% / campgrounds 6% |

Rose to run-update 20, flat after (22 to 25%). His share of frags in training (`vs_anchor_kill_share`): 0.23 at the first update, 0.16 at
11, 0.25 to 0.28 from about 25 to the end.

## How he loses (his seat in the checks; baseline, update 20, end)

| | 0 | 20 | 80 |
|---|---|---|---|
| Frags: rockets / plasma / rail / MG | 73 / 5 / 3 / 17% | 78 / 12 / 1 / 8% | 75 / 13 / 4 / 7% |
| In hand: rockets / plasma / rail / MG | 56 / 3 / 1.8 / 38% | 74 / 7 / 1.7 / 17% | 68 / 10 / 4.0 / 17% |
| Hit rate rockets / rail | 45 / 45% | 45 / 45% | 45 / 46% |
| Owning a loaded rail; rail shots a minute then | 7.9%; 2.2 | 14.7%; 0.7 | 19.4%; 1.4 |
| LG as his item target; rail as it | 44%; 5% | 10%; 10% | 2.9%; 9.9% |
| Banned LG pad taken a minute | 4.3 | 1.1 | 0.46 |
| Mega / red shares | 18 / 22% | 36 / 36% | 26 / 35% |
| Fights begun by him | 25% | 22% | 25% |
| Contacts begun ahead per behind (3.0d: about 3.8) | 0.27 | 0.53 | 0.52 |
| His stack at the start of a fight he died in | 132 | 134 | 139 |
| Damage a minute inside 500: his rockets / 3.0d's LG to him | 158 / 310 | 185 / 252 | 159 / 233 |
| 3.0d's LG to him, 500 to 768 | 69 | 78 | 68 |
| His frames owning the LG | 0 | 0 | 0 |

## Against the card's "shown wrong if"

- Plasma in LG's place: plasma rose from 5% to 13% of his frags, 10% of his time in hand; rockets stay his weapon (75%).
- An exploit: none seen; no map above 37%, campgrounds lowest throughout.
- kl: 0.040 to 0.048 from update 2 on (3.0d's 0.026 to 0.038); under the 0.05 alarm all run.
- The aim label's bounds: rail's hit rate held at 45 to 51%.
- Flags all run: the enemy as his target in contact 0.03 (under 0.1; 3.0d's start the same); from about update 12 the aim's shared layers
  drifted from their start, growing to 14.6, 1.88 times their start's size at the end (alarm over 1.0).
