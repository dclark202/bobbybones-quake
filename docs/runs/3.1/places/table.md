# Places per map (W-104)

**Final (version 4, the live places in data/game/places/, key ebd9e191):** the owner's choices of 12-09: the finer grain (WAY_S 0.7 s, MERGE_AT 0.25), 4 points the least place, at most 64 places a map (furiousheights: 67 drawn, 3 joins by the cap). The affinity of two points is sight both ways x exp(-(way both ways halved / 0.7 s)^2) x exp(-(height difference / 47.27 units)^2); groups under 4 points join the touching place nearest by the shorter one-way way and height. Pictures: <map>_final.png; version 1: <map>.png; old zones: <map>_old_zones.png; the earlier trials: <map>_fine.png, <map>_finer.png (version 3, minimum 6 points). Logs: test_places_final.log (version 1: test_places.log).

## Final against version 1 and the old zones

| Map | Places: final / version 1 / old zones (with live points) | Seen within: final / version 1 / old zones | Largest way within, one way (s): final / version 1 / old zones | Median way within (s): final / version 1 / old zones |
|---|---|---|---|---|
| aerowalk | 22 / 16 / 16 (11) | 0.980 / 0.930 / 0.829 | 4.14 / 4.14 / 4.16 | 0.51 / 0.64 / 0.79 |
| battleforged | 41 / 23 / 21 (16) | 0.987 / 0.945 / 0.818 | 3.35 / 3.35 / 3.53 | 0.57 / 0.72 / 0.94 |
| bloodrun | 43 / 24 / 16 (16) | 0.984 / 0.932 / 0.767 | 6.87 / 6.87 / 7.20 | 0.55 / 0.76 / 0.90 |
| campgrounds | 64 / 29 / 22 (22) | 0.979 / 0.939 / 0.854 | 4.48 / 3.01 / 3.16 | 0.57 / 0.81 / 0.90 |
| cure | 49 / 23 / 20 (14) | 0.966 / 0.887 / 0.747 | 4.13 / 4.85 / 6.08 | 0.57 / 0.81 / 1.09 |
| furiousheights | 64 / 28 / 23 (22) | 0.961 / 0.856 / 0.750 | 3.56 / 5.80 / 5.62 | 0.51 / 0.84 / 0.97 |
| hektik | 38 / 20 / 16 (15) | 0.977 / 0.921 / 0.798 | 1.72 / 2.64 / 4.59 | 0.51 / 0.73 / 0.87 |
| lostworld | 49 / 24 / 17 (17) | 0.981 / 0.869 / 0.714 | 4.54 / 4.05 / 10.34 | 0.51 / 0.79 / 0.98 |
| sinister | 51 / 29 / 24 (20) | 0.971 / 0.945 / 0.814 | 7.59 / 7.15 / 7.82 | 0.57 / 0.79 / 0.94 |
| toxicity | 30 / 17 / 16 (16) | 0.962 / 0.911 / 0.886 | 3.54 / 2.92 / 7.91 | 0.51 / 0.67 / 0.72 |

## Final, in full

| Map | Places | Smallest, largest (points) | Seen within | Largest way within (s) | Largest way within, both ways halved (s) | Largest way within, shorter direction (s) | Median way within (s) | Largest height span (units) | Places over a jump's rise | Pairs with no way within | Places wider than 2.8 s (shorter direction) | Places with a member over two jumps from the median (apart, not a slope) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| aerowalk | 22 | 8, 64 | 0.980 | 4.14 | 3.17 | 2.20 | 0.51 | 72 | 2 | 11 | 0 | 0 (0) |
| battleforged | 41 | 4, 56 | 0.987 | 3.35 | 2.39 | 1.92 | 0.57 | 79 | 5 | 89 | 0 | 0 (0) |
| bloodrun | 43 | 5, 77 | 0.984 | 6.87 | 6.02 | 5.73 | 0.55 | 192 | 9 | 31 | 1 | 1 (1) |
| campgrounds | 64 | 4, 72 | 0.979 | 4.48 | 3.19 | 2.22 | 0.57 | 80 | 12 | 0 | 0 | 0 (0) |
| cure | 49 | 4, 67 | 0.966 | 4.13 | 3.66 | 3.63 | 0.57 | 96 | 10 | 122 | 1 | 0 (0) |
| furiousheights | 64 | 4, 62 | 0.961 | 3.56 | 2.63 | 1.95 | 0.51 | 72 | 8 | 138 | 0 | 0 (0) |
| hektik | 38 | 8, 51 | 0.977 | 1.72 | 1.72 | 1.71 | 0.51 | 64 | 5 | 28 | 0 | 0 (0) |
| lostworld | 49 | 6, 67 | 0.981 | 4.54 | 3.41 | 2.28 | 0.51 | 112 | 8 | 44 | 0 | 1 (1) |
| sinister | 51 | 4, 64 | 0.971 | 7.59 | 7.05 | 7.01 | 0.57 | 96 | 11 | 272 | 2 | 0 (0) |
| toxicity | 30 | 5, 53 | 0.962 | 3.54 | 2.54 | 3.03 | 0.51 | 104 | 8 | 77 | 1 | 0 (0) |

The rule: WAY_S 0.7 s, MERGE_AT 0.25, LEVEL_Z 47.27 units, MIN_POINTS 4, MAX_PLACES 64; version key ebd9e191. Places spanning more than a jump's rise (47.3 units): place (span, points, within-place sight share):

- aerowalk: 3 (72, 16, 1.0), 13 (72, 8, 1.0)
- battleforged: 2 (48, 9, 1.0), 9 (79, 10, 1.0), 11 (56, 37, 0.976), 25 (56, 9, 1.0), 28 (72, 40, 0.957)
- bloodrun: 2 (72, 16, 1.0), 3 (48, 32, 0.921), 13 (192, 34, 0.938), 14 (48, 23, 0.905), 21 (48, 10, 1.0), 24 (48, 24, 0.996), 26 (56, 18, 0.922), 37 (64, 23, 0.984), 39 (55, 9, 1.0)
- campgrounds: 2 (56, 20, 0.889), 9 (56, 16, 0.95), 13 (56, 32, 1.0), 16 (62, 28, 0.829), 26 (72, 12, 1.0), 31 (72, 12, 1.0), 49 (80, 56, 0.947), 52 (48, 15, 1.0), 53 (48, 15, 1.0), 56 (62, 42, 0.936), 62 (72, 10, 1.0), 63 (48, 25, 0.903)
- cure: 6 (80, 54, 0.902), 9 (48, 9, 1.0), 12 (88, 35, 1.0), 18 (48, 21, 1.0), 23 (56, 26, 0.943), 24 (84, 10, 1.0), 25 (96, 26, 1.0), 46 (72, 9, 1.0), 47 (56, 11, 1.0), 48 (48, 11, 1.0)
- furiousheights: 0 (48, 43, 0.893), 1 (48, 19, 0.751), 8 (56, 32, 0.95), 18 (49, 28, 0.995), 26 (72, 45, 0.861), 35 (48, 6, 1.0), 40 (72, 15, 1.0), 61 (64, 19, 0.947)
- hektik: 0 (48, 35, 0.861), 1 (64, 8, 1.0), 15 (48, 31, 1.0), 18 (48, 12, 1.0), 36 (48, 9, 1.0)
- lostworld: 1 (112, 23, 0.834), 4 (74, 10, 1.0), 6 (56, 16, 0.95), 24 (58, 9, 1.0), 26 (56, 29, 0.953), 30 (64, 16, 0.808), 40 (56, 14, 1.0), 42 (48, 28, 1.0)
- sinister: 0 (80, 39, 0.817), 11 (56, 28, 1.0), 12 (56, 15, 1.0), 13 (80, 24, 1.0), 14 (56, 60, 1.0), 17 (48, 47, 0.957), 20 (56, 18, 1.0), 23 (56, 14, 1.0), 38 (89, 32, 0.992), 42 (89, 36, 0.922), 47 (96, 30, 0.802)
- toxicity: 1 (104, 26, 1.0), 2 (50, 44, 0.899), 3 (48, 24, 0.998), 5 (67, 25, 0.982), 7 (48, 5, 1.0), 12 (72, 13, 0.923), 14 (48, 21, 0.924), 18 (98, 49, 0.964)

Places wider than 2.8 s by the shorter direction: place (largest shorter way in s, points):

- aerowalk: none
- battleforged: none
- bloodrun: 5 (5.73, 41)
- campgrounds: none
- cure: 20 (3.63, 39)
- furiousheights: none
- hektik: none
- lostworld: none
- sinister: 0 (4.37, 39), 42 (7.01, 36)
- toxicity: 17 (3.03, 43)

Members more than two jumps' rise from their place's median height: place (median, points): the member's height, 'slope' where a walkable slope inside the place joins it to the median level (a ramp or a stair), else 'apart':

- aerowalk: none
- battleforged: none
- bloodrun: 13 (88, 34): 240 apart
- campgrounds: none
- cure: none
- furiousheights: none
- hektik: none
- lostworld: 1 (312, 23): 216 apart
- sinister: none
- toxicity: none

Which place holds the big items:

- aerowalk: YA 18, RL 15, RG 8, LG 4, RL 0, MH 10, RA 2
- battleforged: MH 19, RG 10, RL 20, LG 30, YA 18, RA 35, RL 5
- bloodrun: YA 17, YA 25, RL 29, LG 35, MH 23, RG 8, RA 9
- campgrounds: YA 4, RA 47, RG 60, RL 24, MH 23, LG 20
- cure: LG 43, MH 45, RG 7, YA 28, RL 21, RA 27, RL 16
- furiousheights: RL 50, YA 59, RA 14, MH 63, LG 42, RG 22, YA 29, RL 6
- hektik: RG 4, RA 27, YA 10, MH 23, RL 21, LG 20, RL 5
- lostworld: LG 3, RL 11, MH 46, RA 22, YA 42, YA 6
- sinister: MH 14, RA 30, LG 25, RG 39, YA 0, RL 2, YA 48, RL 41
- toxicity: YA 18, RL 22, LG 13, RL 9, RA 3, MH 21, YA 8, RG 1


## Version 1 (WAY_S 1.0 s, MERGE_AT 0.25, no height factor, small places under 1.5% of the live points joined), against the old zones

| Map | Live points | Places (new) | Zones (old, with live points) | Smallest, largest place (points) | Seen within: new | Seen within: old | Largest way within, new (s) | Largest way within, old (s) | Median way within, new / old (s) | Pairs with no way within, new / old | Dead ends kept |
|---|---|---|---|---|---|---|---|---|---|---|---|
| aerowalk | 652 | 16 | 16 (11) | 12, 64 | 0.930 | 0.829 | 4.14 | 4.16 | 0.64 / 0.79 | 11 / 570 | 0 |
| battleforged | 1260 | 23 | 21 (16) | 25, 99 | 0.945 | 0.818 | 3.35 | 3.53 | 0.72 / 0.94 | 108 / 169 | 0 |
| bloodrun | 1112 | 24 | 16 (16) | 20, 115 | 0.932 | 0.767 | 6.87 | 7.20 | 0.76 / 0.90 | 51 / 56 | 0 |
| campgrounds | 1619 | 29 | 22 (22) | 29, 132 | 0.939 | 0.854 | 3.01 | 3.16 | 0.81 / 0.90 | 0 / 0 | 0 |
| cure | 1298 | 23 | 20 (14) | 25, 126 | 0.887 | 0.747 | 4.85 | 6.08 | 0.81 / 1.09 | 217 / 442 | 0 |
| furiousheights | 1597 | 28 | 23 (22) | 25, 143 | 0.856 | 0.750 | 5.80 | 5.62 | 0.84 / 0.97 | 235 / 304 | 0 |
| hektik | 1013 | 20 | 16 (15) | 21, 105 | 0.921 | 0.798 | 2.64 | 4.59 | 0.73 / 0.87 | 39 / 71 | 0 |
| lostworld | 1178 | 24 | 17 (17) | 18, 92 | 0.869 | 0.714 | 4.05 | 10.34 | 0.79 / 0.98 | 596 / 891 | 0 |
| sinister | 1534 | 29 | 24 (20) | 26, 103 | 0.945 | 0.814 | 7.15 | 7.82 | 0.79 / 0.94 | 352 / 504 | 0 |
| toxicity | 725 | 17 | 16 (16) | 20, 68 | 0.911 | 0.886 | 2.92 | 7.91 | 0.67 / 0.72 | 97 / 164 | 0 |

Seen within: the share of the ordered pairs of live points (a, b), a != b, in one group, where a sees b (both ways counted). Way within: the seconds of way from a to b over those pairs (ways_between), a pair with no way left out and counted. The rule: WAY_S 1.0 s, MERGE_AT 0.25, FLOOR_SHARE 0.015, DEAD_END_SEES 0.02 (game/places.py). Written by tests/tables/test_places.py --table.

Which place holds the big items (new places):

- aerowalk: YA 13, RL 11, RG 6, LG 3, RL 0, MH 4, RA 2
- battleforged: MH 10, RG 7, RL 12, LG 18, YA 11, RA 21, RL 4
- bloodrun: YA 10, YA 16, RL 19, LG 20, MH 15, RG 5, RA 4
- campgrounds: YA 3, RA 21, RG 27, RL 9, MH 10, LG 6
- cure: LG 22, MH 18, RG 5, YA 13, RL 8, RA 11, RL 10
- furiousheights: RL 23, YA 26, RA 4, MH 20, LG 18, RG 6, YA 14, RL 3
- hektik: RG 2, RA 9, YA 6, MH 11, RL 15, LG 16, RL 4
- lostworld: LG 0, RL 7, MH 20, RA 11, YA 21, YA 3
- sinister: MH 11, RA 15, LG 14, RG 20, YA 0, RL 2, YA 27, RL 25
- toxicity: YA 12, RL 14, LG 9, RL 4, RA 2, MH 13, YA 6, RG 0
