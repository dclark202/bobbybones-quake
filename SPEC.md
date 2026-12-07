# SPEC: what actually plays

Written by `tools/spec_writer.py` from the code and `settings/game.toml`; do not edit by hand (`--check` compares).
Inputs, outputs, goals, pay, the hand's and the senses' limits, and the names known not to do what they say.

## Inputs

44 groups, 907 inputs (game/inputs_declared.py). Senses: sight, hearing, own state, memory, map knowledge, truth.

### self

his own body: velocity, ground, stack, weapon cooldown, view pitch, death, crouch, respawn Made by `_in_self`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | velocity: forward | his own velocity, forward component, turned to his facing (game_inputs.observe: rot(vel) / 400) | 1/400 of units per second | about -3 to 3 (not clipped) | own state |  |
| 1 | velocity: left | his own velocity, left component, turned to his facing (game_inputs.observe: rot(vel) / 400) | 1/400 of units per second | about -3 to 3 (not clipped) | own state |  |
| 2 | velocity: up | his own velocity, up component, turned to his facing (game_inputs.observe: rot(vel) / 400) | 1/400 of units per second | about -3 to 3 (not clipped) | own state |  |
| 3 | on the ground | 1 while he stands on something (the physics' ground flag) | flag | 0 or 1 | own state |  |
| 4 | health | his health / 200 (game_inputs.observe: own) | health / 200 | up to 1; 0 or below once dead | own state |  |
| 5 | armor | his armor / 200 | armor / 200 | 0 to 1 | own state |  |
| 6 | weapon not ready | seconds until he can fire (refire or weapon change), capped at 1.5, / 1.5 | seconds / 1.5 | 0 to 1 | own state |  |
| 7 | view pitch | his view's pitch / 90 (Quake's sign: + = looking down) | degrees / 90 | -1 to 1 | own state |  |
| 8 | dead | 1 while his health is 0 or below (also while he waits to respawn) | flag | 0 or 1 | own state |  |
| 9 | mouse speed: turn | his view's left-right turn on this frame as his hand moved it (self.mv), degrees per frame of 25 ms / 30 | degrees per frame / 30 | not clipped | own state |  |
| 10 | mouse speed: pitch | his view's up-down turn on this frame as his hand moved it (self.mv), degrees per frame of 25 ms / 30 | degrees per frame / 30 | not clipped | own state |  |
| 11 | crouched | 1 while he is crouched (game_inputs._extra: self.duck) | flag | 0 or 1 | own state |  |
| 12 | focus left | his focus / 2 s, clipped: it runs down 1 s a second while the enemy is noticed in view and refills at 0.25 s a second, kept between -0.5 and 2 s; while above 0 his read delay is 100 ms, else 125 ms (game_inputs.observe, game_senses._mem) | share of 2 s | -0.25 to 1 | own state |  |

### walls

distance to the walls ahead of him, five level rays in his view Made by `_in_walls`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | wall distance at 0.0 deg | distance to the wall along a level ray from his origin at 0 deg from his facing (counted to the left), up to 512 units; -1 when that bearing is outside his field of view (50 deg each side, 20 zoomed; -1 also when he looks more than 37.5 deg, 15 zoomed, up or down) (game_inputs.observe) | units / 512 | -1, or 0 to 1 | sight |  |
| 1 | wall distance at 22.5 deg | distance to the wall along a level ray from his origin at 22.5 deg from his facing (counted to the left), up to 512 units; -1 when that bearing is outside his field of view (50 deg each side, 20 zoomed; -1 also when he looks more than 37.5 deg, 15 zoomed, up or down) (game_inputs.observe) | units / 512 | -1, or 0 to 1 | sight |  |
| 2 | wall distance at 45.0 deg | distance to the wall along a level ray from his origin at 45 deg from his facing (counted to the left), up to 512 units; -1 when that bearing is outside his field of view (50 deg each side, 20 zoomed; -1 also when he looks more than 37.5 deg, 15 zoomed, up or down) (game_inputs.observe) | units / 512 | -1, or 0 to 1 | sight |  |
| 3 | wall distance at 315.0 deg | distance to the wall along a level ray from his origin at 315 deg from his facing (counted to the left), up to 512 units; -1 when that bearing is outside his field of view (50 deg each side, 20 zoomed; -1 also when he looks more than 37.5 deg, 15 zoomed, up or down) (game_inputs.observe) | units / 512 | -1, or 0 to 1 | sight |  |
| 4 | wall distance at 337.5 deg | distance to the wall along a level ray from his origin at 337.5 deg from his facing (counted to the left), up to 512 units; -1 when that bearing is outside his field of view (50 deg each side, 20 zoomed; -1 also when he looks more than 37.5 deg, 15 zoomed, up or down) (game_inputs.observe) | units / 512 | -1, or 0 to 1 | sight |  |

### floor

the floor's depth at eight spots around him Made by `_in_floor`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | drop at 0 deg | how far down the floor is at a point 96 units out at 0 deg from his facing (counted to the left), traced down from his origin's height up to 256 units; every bearing whatever his view (game_inputs.observe: floors) | units / 256 | 0 to 1 | sight |  |
| 1 | drop at 45 deg | how far down the floor is at a point 96 units out at 45 deg from his facing (counted to the left), traced down from his origin's height up to 256 units; every bearing whatever his view (game_inputs.observe: floors) | units / 256 | 0 to 1 | sight |  |
| 2 | drop at 90 deg | how far down the floor is at a point 96 units out at 90 deg from his facing (counted to the left), traced down from his origin's height up to 256 units; every bearing whatever his view (game_inputs.observe: floors) | units / 256 | 0 to 1 | map knowledge |  |
| 3 | drop at 135 deg | how far down the floor is at a point 96 units out at 135 deg from his facing (counted to the left), traced down from his origin's height up to 256 units; every bearing whatever his view (game_inputs.observe: floors) | units / 256 | 0 to 1 | map knowledge |  |
| 4 | drop at 180 deg | how far down the floor is at a point 96 units out at 180 deg from his facing (counted to the left), traced down from his origin's height up to 256 units; every bearing whatever his view (game_inputs.observe: floors) | units / 256 | 0 to 1 | map knowledge |  |
| 5 | drop at 225 deg | how far down the floor is at a point 96 units out at 225 deg from his facing (counted to the left), traced down from his origin's height up to 256 units; every bearing whatever his view (game_inputs.observe: floors) | units / 256 | 0 to 1 | map knowledge |  |
| 6 | drop at 270 deg | how far down the floor is at a point 96 units out at 270 deg from his facing (counted to the left), traced down from his origin's height up to 256 units; every bearing whatever his view (game_inputs.observe: floors) | units / 256 | 0 to 1 | map knowledge |  |
| 7 | drop at 315 deg | how far down the floor is at a point 96 units out at 315 deg from his facing (counted to the left), traced down from his origin's height up to 256 units; every bearing whatever his view (game_inputs.observe: floors) | units / 256 | 0 to 1 | sight |  |

### enemy

the enemy as he sees or last saw him: where, how fast, where his aim is from him, weapon, facing, damage dealt Made by `_in_enemy`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | noticed in view | 1 when the enemy was noticed in view: inside his 55 deg view cone (22 deg zoomed), within 4,000 units, a clear line to his middle, for 3 frames; read as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent), so first set 175 ms after he came into view (game_step senses; observe: opp_hist). The whole group is 0 once 5 s have passed since he last noticed or heard the enemy. | flag | 0 or 1 | sight |  |
| 1 | seen or heard recently | exp(- seconds since he last noticed the enemy in view or heard his footstep or jump within 800 units), as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent). The whole group is 0 once 5 s have passed since he last noticed or heard the enemy. | exp(-seconds) | 0 to 1 | sight |  |
| 2 | last known position: forward | the enemy's place as he last knew it, forward component from his origin, turned to his facing: exact while noticed in view (as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent)), or the place a sound put him at (about 3 deg and 10% of distance off) when only heard. The whole group is 0 once 5 s have passed since he last noticed or heard the enemy. | thousands of units | about -4 to 4 (not clipped) | sight |  |
| 3 | last known position: left | the enemy's place as he last knew it, left component from his origin, turned to his facing: exact while noticed in view (as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent)), or the place a sound put him at (about 3 deg and 10% of distance off) when only heard. The whole group is 0 once 5 s have passed since he last noticed or heard the enemy. | thousands of units | about -4 to 4 (not clipped) | sight |  |
| 4 | last known position: up | the enemy's place as he last knew it, up component from his origin, turned to his facing: exact while noticed in view (as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent)), or the place a sound put him at (about 3 deg and 10% of distance off) when only heard. The whole group is 0 once 5 s have passed since he last noticed or heard the enemy. | thousands of units | about -4 to 4 (not clipped) | sight |  |
| 5 | velocity: forward | the enemy's velocity 100 ms ago, forward component, turned to his facing now; only while noticed in view, else 0. The whole group is 0 once 5 s have passed since he last noticed or heard the enemy. | 1/400 of units per second | about -3 to 3 (not clipped) | sight |  |
| 6 | velocity: left | the enemy's velocity 100 ms ago, left component, turned to his facing now; only while noticed in view, else 0. The whole group is 0 once 5 s have passed since he last noticed or heard the enemy. | 1/400 of units per second | about -3 to 3 (not clipped) | sight |  |
| 7 | velocity: up | the enemy's velocity 100 ms ago, up component, turned to his facing now; only while noticed in view, else 0. The whole group is 0 once 5 s have passed since he last noticed or heard the enemy. | 1/400 of units per second | about -3 to 3 (not clipped) | sight |  |
| 8 | direction: sin | sine of the angle from his crosshair to the enemy (left +), toward the place he sees him at: while noticed, the true place as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) plus his drifting sight error (sd 0.64 x 0.39 x the enemy's apparent half width in degrees, half width at most 5 deg; x 0.4 zoomed; plus a flinch of up to 0.25 deg after hits); else toward his last known place. The whole group is 0 once 5 s have passed since he last noticed or heard the enemy. | sine | -1 to 1 | sight |  |
| 9 | direction: cos | cosine of the angle from his crosshair to the enemy (left +), toward the place he sees him at: while noticed, the true place as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) plus his drifting sight error (sd 0.64 x 0.39 x the enemy's apparent half width in degrees, half width at most 5 deg; x 0.4 zoomed; plus a flinch of up to 0.25 deg after hits); else toward his last known place. The whole group is 0 once 5 s have passed since he last noticed or heard the enemy. | cosine | -1 to 1 | sight |  |
| 10 | direction up-down: cos | cosine of the up-down angle from his crosshair to the enemy's seen place (+ = the enemy is below his crosshair), as the direction inputs. The whole group is 0 once 5 s have passed since he last noticed or heard the enemy. | cosine | -1 to 1 | sight |  |
| 11 | direction up-down: sin | sine of the up-down angle from his crosshair to the enemy's seen place (+ = the enemy is below his crosshair), as the direction inputs. The whole group is 0 once 5 s have passed since he last noticed or heard the enemy. | sine | -1 to 1 | sight |  |
| 12 | crosshair error left-right, coarse | degrees from his crosshair to the enemy's seen place (with his sight error), left-right (+ = the enemy to the left), / 15, clipped. The whole group is 0 once 5 s have passed since he last noticed or heard the enemy. | degrees / 15 | -1 to 1 | sight |  |
| 13 | crosshair error left-right, fine | degrees from his crosshair to the enemy's seen place (with his sight error), left-right (+ = the enemy to the left), / 2, clipped. The whole group is 0 once 5 s have passed since he last noticed or heard the enemy. | degrees / 2 | -1 to 1 | sight |  |
| 14 | crosshair error up-down, coarse | degrees from his crosshair to the enemy's seen place (with his sight error), up-down (+ = the enemy below), / 15, clipped. The whole group is 0 once 5 s have passed since he last noticed or heard the enemy. | degrees / 15 | -1 to 1 | sight |  |
| 15 | crosshair error up-down, fine | degrees from his crosshair to the enemy's seen place (with his sight error), up-down (+ = the enemy below), / 2, clipped. The whole group is 0 once 5 s have passed since he last noticed or heard the enemy. | degrees / 2 | -1 to 1 | sight |  |
| 16 | crosshair on him | 1 when the line along his view (4,000 units) crosses the enemy's box at the place he sees him (with his sight error), while noticed. The whole group is 0 once 5 s have passed since he last noticed or heard the enemy. | flag | 0 or 1 | sight |  |
| 17 | apparent size | atan(20 / distance to the enemy's known place) in degrees / 10, clipped; also from the last known place when he is out of view. The whole group is 0 once 5 s have passed since he last noticed or heard the enemy. | degrees / 10 | 0 to 1 | sight |  |
| 18 | enemy holds rocket launcher | 1 when the weapon in the enemy's hand at the sighting, as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent), is the rocket launcher; only while noticed in view (game_inputs._extra; game_senses._sm_note) | flag | 0 or 1 | sight |  |
| 19 | enemy holds railgun | 1 when the weapon in the enemy's hand at the sighting, as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent), is the railgun; only while noticed in view (game_inputs._extra; game_senses._sm_note) | flag | 0 or 1 | sight |  |
| 20 | enemy holds lightning gun | 1 when the weapon in the enemy's hand at the sighting, as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent), is the lightning gun; only while noticed in view (game_inputs._extra; game_senses._sm_note) | flag | 0 or 1 | sight |  |
| 21 | enemy holds machine gun | 1 when the weapon in the enemy's hand at the sighting, as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent), is the machine gun; only while noticed in view (game_inputs._extra; game_senses._sm_note) | flag | 0 or 1 | sight |  |
| 22 | enemy holds shotgun | 1 when the weapon in the enemy's hand at the sighting, as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent), is the shotgun; only while noticed in view (game_inputs._extra; game_senses._sm_note) | flag | 0 or 1 | sight |  |
| 23 | enemy holds grenade launcher | 1 when the weapon in the enemy's hand at the sighting, as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent), is the grenade launcher; only while noticed in view (game_inputs._extra; game_senses._sm_note) | flag | 0 or 1 | sight |  |
| 24 | enemy holds plasma gun | 1 when the weapon in the enemy's hand at the sighting, as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent), is the plasma gun; only while noticed in view (game_inputs._extra; game_senses._sm_note) | flag | 0 or 1 | sight |  |
| 25 | enemy holds heavy machine gun | 1 when the weapon in the enemy's hand at the sighting, as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent), is the heavy machine gun; only while noticed in view (game_inputs._extra; game_senses._sm_note) | flag | 0 or 1 | sight |  |
| 26 | enemy holds gauntlet | 1 when the weapon in the enemy's hand at the sighting, as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent), is the gauntlet; only while noticed in view (game_inputs._extra; game_senses._sm_note) | flag | 0 or 1 | sight |  |
| 27 | enemy facing: sin | sine of the angle between the enemy's facing (his yaw at the sighting plus a drifting error of sd 15 deg) and the direction from the enemy's seen place to him; cosine 1 = facing him; only while noticed in view | sine | -1 to 1 | sight |  |
| 28 | enemy facing: cos | cosine of the angle between the enemy's facing (his yaw at the sighting plus a drifting error of sd 15 deg) and the direction from the enemy's seen place to him; cosine 1 = facing him; only while noticed in view | cosine | -1 to 1 | sight |  |
| 29 | damage he dealt since the enemy's spawn, own splash included | points he dealt since the enemy last spawned / 200, capped at 2, as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent); the count adds every point of his hits, his own splash on himself included (game_step.step: dmg_life += dealt) | points / 200 | 0 to 2 | memory |  |
| 30 | enemy crouched | 1 when the enemy was crouched at the sighting, as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent); only while noticed in view (game_inputs._fight: _sm_e) | flag | 0 or 1 | sight |  |
| 31 | enemy in the air | 1 when the enemy was in the air at the sighting, as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent); only while noticed in view (game_inputs._fight: _sm_e) | flag | 0 or 1 | sight |  |
| 32 | last known speed: forward | the enemy's velocity as last read while noticed in view (100 ms old), held after he leaves view, forward component turned to his facing now; 0 once 5 s have passed since he last noticed or heard him (game_inputs._more: last_vel) | 1/400 of units per second | about -3 to 3 (not clipped) | memory |  |
| 33 | last known speed: left | the enemy's velocity as last read while noticed in view (100 ms old), held after he leaves view, left component turned to his facing now; 0 once 5 s have passed since he last noticed or heard him (game_inputs._more: last_vel) | 1/400 of units per second | about -3 to 3 (not clipped) | memory |  |
| 34 | last known speed: up | the enemy's velocity as last read while noticed in view (100 ms old), held after he leaves view, up component turned to his facing now; 0 once 5 s have passed since he last noticed or heard him (game_inputs._more: last_vel) | 1/400 of units per second | about -3 to 3 (not clipped) | memory |  |

### projectiles

the projectiles in the air he sees: the enemy's and his own, where, how fast, what kind, what each is about to do Made by `_in_projectiles`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | nearest enemy projectile: position forward | the nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its place, forward component, from his origin, turned to his facing now; 0 with none | thousands of units | about -1.6 to 1.6 (not clipped) | sight |  |
| 1 | nearest enemy projectile: position left | the nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its place, left component, from his origin, turned to his facing now; 0 with none | thousands of units | about -1.6 to 1.6 (not clipped) | sight |  |
| 2 | nearest enemy projectile: position up | the nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its place, up component, from his origin, turned to his facing now; 0 with none | thousands of units | about -1.6 to 1.6 (not clipped) | sight |  |
| 3 | nearest enemy projectile: velocity forward | the nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its velocity, forward component, turned to his facing now; 0 with none | 1/1000 of units per second | about -2 to 2 (not clipped) | sight |  |
| 4 | nearest enemy projectile: velocity left | the nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its velocity, left component, turned to his facing now; 0 with none | 1/1000 of units per second | about -2 to 2 (not clipped) | sight |  |
| 5 | nearest enemy projectile: velocity up | the nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its velocity, up component, turned to his facing now; 0 with none | 1/1000 of units per second | about -2 to 2 (not clipped) | sight |  |
| 6 | nearest enemy projectile: is a rocket | the nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): 1 when it is a rocket | flag | 0 or 1 | sight |  |
| 7 | nearest enemy projectile: is a grenade | the nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): 1 when it is a grenade | flag | 0 or 1 | sight |  |
| 8 | nearest enemy projectile: is a plasma | the nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): 1 when it is a plasma | flag | 0 or 1 | sight |  |
| 9 | second nearest enemy projectile: position forward | the second nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its place, forward component, from his origin, turned to his facing now; 0 with none | thousands of units | about -1.6 to 1.6 (not clipped) | sight |  |
| 10 | second nearest enemy projectile: position left | the second nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its place, left component, from his origin, turned to his facing now; 0 with none | thousands of units | about -1.6 to 1.6 (not clipped) | sight |  |
| 11 | second nearest enemy projectile: position up | the second nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its place, up component, from his origin, turned to his facing now; 0 with none | thousands of units | about -1.6 to 1.6 (not clipped) | sight |  |
| 12 | second nearest enemy projectile: velocity forward | the second nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its velocity, forward component, turned to his facing now; 0 with none | 1/1000 of units per second | about -2 to 2 (not clipped) | sight |  |
| 13 | second nearest enemy projectile: velocity left | the second nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its velocity, left component, turned to his facing now; 0 with none | 1/1000 of units per second | about -2 to 2 (not clipped) | sight |  |
| 14 | second nearest enemy projectile: velocity up | the second nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its velocity, up component, turned to his facing now; 0 with none | 1/1000 of units per second | about -2 to 2 (not clipped) | sight |  |
| 15 | second nearest enemy projectile: is a rocket | the second nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): 1 when it is a rocket | flag | 0 or 1 | sight |  |
| 16 | second nearest enemy projectile: is a grenade | the second nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): 1 when it is a grenade | flag | 0 or 1 | sight |  |
| 17 | second nearest enemy projectile: is a plasma | the second nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): 1 when it is a plasma | flag | 0 or 1 | sight |  |
| 18 | his own nearest projectile: position forward | his own nearest rocket, grenade or plasma ball in flight that he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes), as it is now (game_inputs._more): its place, forward component from his origin, turned to his facing, clipped; 0 with none | thousands of units | -3 to 3 | sight |  |
| 19 | his own nearest projectile: position left | his own nearest rocket, grenade or plasma ball in flight that he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes), as it is now (game_inputs._more): its place, left component from his origin, turned to his facing, clipped; 0 with none | thousands of units | -3 to 3 | sight |  |
| 20 | his own nearest projectile: position up | his own nearest rocket, grenade or plasma ball in flight that he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes), as it is now (game_inputs._more): its place, up component from his origin, turned to his facing, clipped; 0 with none | thousands of units | -3 to 3 | sight |  |
| 21 | his own nearest projectile: velocity forward | his own nearest rocket, grenade or plasma ball in flight that he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes), as it is now (game_inputs._more): its velocity, forward component turned to his facing; 0 with none | 1/1000 of units per second | about -2 to 2 (not clipped) | sight |  |
| 22 | his own nearest projectile: velocity left | his own nearest rocket, grenade or plasma ball in flight that he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes), as it is now (game_inputs._more): its velocity, left component turned to his facing; 0 with none | 1/1000 of units per second | about -2 to 2 (not clipped) | sight |  |
| 23 | his own nearest projectile: velocity up | his own nearest rocket, grenade or plasma ball in flight that he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes), as it is now (game_inputs._more): its velocity, up component turned to his facing; 0 with none | 1/1000 of units per second | about -2 to 2 (not clipped) | sight |  |
| 24 | his own nearest projectile: is a rocket | his own nearest rocket, grenade or plasma ball in flight that he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes), as it is now (game_inputs._more): 1 when it is a rocket | flag | 0 or 1 | sight |  |
| 25 | his own nearest projectile: is a grenade | his own nearest rocket, grenade or plasma ball in flight that he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes), as it is now (game_inputs._more): 1 when it is a grenade | flag | 0 or 1 | sight |  |
| 26 | his own nearest projectile: is a plasma | his own nearest rocket, grenade or plasma ball in flight that he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes), as it is now (game_inputs._more): 1 when it is a plasma | flag | 0 or 1 | sight |  |
| 27 | his own second nearest projectile: position forward | his own second nearest rocket, grenade or plasma ball in flight that he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes), as it is now (game_inputs._more): its place, forward component from his origin, turned to his facing, clipped; 0 with none | thousands of units | -3 to 3 | sight |  |
| 28 | his own second nearest projectile: position left | his own second nearest rocket, grenade or plasma ball in flight that he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes), as it is now (game_inputs._more): its place, left component from his origin, turned to his facing, clipped; 0 with none | thousands of units | -3 to 3 | sight |  |
| 29 | his own second nearest projectile: position up | his own second nearest rocket, grenade or plasma ball in flight that he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes), as it is now (game_inputs._more): its place, up component from his origin, turned to his facing, clipped; 0 with none | thousands of units | -3 to 3 | sight |  |
| 30 | his own second nearest projectile: velocity forward | his own second nearest rocket, grenade or plasma ball in flight that he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes), as it is now (game_inputs._more): its velocity, forward component turned to his facing; 0 with none | 1/1000 of units per second | about -2 to 2 (not clipped) | sight |  |
| 31 | his own second nearest projectile: velocity left | his own second nearest rocket, grenade or plasma ball in flight that he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes), as it is now (game_inputs._more): its velocity, left component turned to his facing; 0 with none | 1/1000 of units per second | about -2 to 2 (not clipped) | sight |  |
| 32 | his own second nearest projectile: velocity up | his own second nearest rocket, grenade or plasma ball in flight that he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes), as it is now (game_inputs._more): its velocity, up component turned to his facing; 0 with none | 1/1000 of units per second | about -2 to 2 (not clipped) | sight |  |
| 33 | his own second nearest projectile: is a rocket | his own second nearest rocket, grenade or plasma ball in flight that he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes), as it is now (game_inputs._more): 1 when it is a rocket | flag | 0 or 1 | sight |  |
| 34 | his own second nearest projectile: is a grenade | his own second nearest rocket, grenade or plasma ball in flight that he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes), as it is now (game_inputs._more): 1 when it is a grenade | flag | 0 or 1 | sight |  |
| 35 | his own second nearest projectile: is a plasma | his own second nearest rocket, grenade or plasma ball in flight that he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes), as it is now (game_inputs._more): 1 when it is a plasma | flag | 0 or 1 | sight |  |
| 36 | third nearest enemy projectile: position forward | the third nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its place, forward component, from his origin, turned to his facing now; 0 with none | thousands of units | about -1.6 to 1.6 (not clipped) | sight |  |
| 37 | third nearest enemy projectile: position left | the third nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its place, left component, from his origin, turned to his facing now; 0 with none | thousands of units | about -1.6 to 1.6 (not clipped) | sight |  |
| 38 | third nearest enemy projectile: position up | the third nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its place, up component, from his origin, turned to his facing now; 0 with none | thousands of units | about -1.6 to 1.6 (not clipped) | sight |  |
| 39 | third nearest enemy projectile: velocity forward | the third nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its velocity, forward component, turned to his facing now; 0 with none | 1/1000 of units per second | about -2 to 2 (not clipped) | sight |  |
| 40 | third nearest enemy projectile: velocity left | the third nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its velocity, left component, turned to his facing now; 0 with none | 1/1000 of units per second | about -2 to 2 (not clipped) | sight |  |
| 41 | third nearest enemy projectile: velocity up | the third nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its velocity, up component, turned to his facing now; 0 with none | 1/1000 of units per second | about -2 to 2 (not clipped) | sight |  |
| 42 | third nearest enemy projectile: is a rocket | the third nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): 1 when it is a rocket | flag | 0 or 1 | sight |  |
| 43 | third nearest enemy projectile: is a grenade | the third nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): 1 when it is a grenade | flag | 0 or 1 | sight |  |
| 44 | third nearest enemy projectile: is a plasma | the third nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): 1 when it is a plasma | flag | 0 or 1 | sight |  |
| 45 | fourth nearest enemy projectile: position forward | the fourth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its place, forward component, from his origin, turned to his facing now; 0 with none | thousands of units | about -1.6 to 1.6 (not clipped) | sight |  |
| 46 | fourth nearest enemy projectile: position left | the fourth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its place, left component, from his origin, turned to his facing now; 0 with none | thousands of units | about -1.6 to 1.6 (not clipped) | sight |  |
| 47 | fourth nearest enemy projectile: position up | the fourth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its place, up component, from his origin, turned to his facing now; 0 with none | thousands of units | about -1.6 to 1.6 (not clipped) | sight |  |
| 48 | fourth nearest enemy projectile: velocity forward | the fourth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its velocity, forward component, turned to his facing now; 0 with none | 1/1000 of units per second | about -2 to 2 (not clipped) | sight |  |
| 49 | fourth nearest enemy projectile: velocity left | the fourth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its velocity, left component, turned to his facing now; 0 with none | 1/1000 of units per second | about -2 to 2 (not clipped) | sight |  |
| 50 | fourth nearest enemy projectile: velocity up | the fourth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its velocity, up component, turned to his facing now; 0 with none | 1/1000 of units per second | about -2 to 2 (not clipped) | sight |  |
| 51 | fourth nearest enemy projectile: is a rocket | the fourth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): 1 when it is a rocket | flag | 0 or 1 | sight |  |
| 52 | fourth nearest enemy projectile: is a grenade | the fourth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): 1 when it is a grenade | flag | 0 or 1 | sight |  |
| 53 | fourth nearest enemy projectile: is a plasma | the fourth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): 1 when it is a plasma | flag | 0 or 1 | sight |  |
| 54 | fifth nearest enemy projectile: position forward | the fifth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its place, forward component, from his origin, turned to his facing now; 0 with none | thousands of units | about -1.6 to 1.6 (not clipped) | sight |  |
| 55 | fifth nearest enemy projectile: position left | the fifth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its place, left component, from his origin, turned to his facing now; 0 with none | thousands of units | about -1.6 to 1.6 (not clipped) | sight |  |
| 56 | fifth nearest enemy projectile: position up | the fifth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its place, up component, from his origin, turned to his facing now; 0 with none | thousands of units | about -1.6 to 1.6 (not clipped) | sight |  |
| 57 | fifth nearest enemy projectile: velocity forward | the fifth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its velocity, forward component, turned to his facing now; 0 with none | 1/1000 of units per second | about -2 to 2 (not clipped) | sight |  |
| 58 | fifth nearest enemy projectile: velocity left | the fifth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its velocity, left component, turned to his facing now; 0 with none | 1/1000 of units per second | about -2 to 2 (not clipped) | sight |  |
| 59 | fifth nearest enemy projectile: velocity up | the fifth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its velocity, up component, turned to his facing now; 0 with none | 1/1000 of units per second | about -2 to 2 (not clipped) | sight |  |
| 60 | fifth nearest enemy projectile: is a rocket | the fifth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): 1 when it is a rocket | flag | 0 or 1 | sight |  |
| 61 | fifth nearest enemy projectile: is a grenade | the fifth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): 1 when it is a grenade | flag | 0 or 1 | sight |  |
| 62 | fifth nearest enemy projectile: is a plasma | the fifth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): 1 when it is a plasma | flag | 0 or 1 | sight |  |
| 63 | sixth nearest enemy projectile: position forward | the sixth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its place, forward component, from his origin, turned to his facing now; 0 with none | thousands of units | about -1.6 to 1.6 (not clipped) | sight |  |
| 64 | sixth nearest enemy projectile: position left | the sixth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its place, left component, from his origin, turned to his facing now; 0 with none | thousands of units | about -1.6 to 1.6 (not clipped) | sight |  |
| 65 | sixth nearest enemy projectile: position up | the sixth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its place, up component, from his origin, turned to his facing now; 0 with none | thousands of units | about -1.6 to 1.6 (not clipped) | sight |  |
| 66 | sixth nearest enemy projectile: velocity forward | the sixth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its velocity, forward component, turned to his facing now; 0 with none | 1/1000 of units per second | about -2 to 2 (not clipped) | sight |  |
| 67 | sixth nearest enemy projectile: velocity left | the sixth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its velocity, left component, turned to his facing now; 0 with none | 1/1000 of units per second | about -2 to 2 (not clipped) | sight |  |
| 68 | sixth nearest enemy projectile: velocity up | the sixth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): its velocity, up component, turned to his facing now; 0 with none | 1/1000 of units per second | about -2 to 2 (not clipped) | sight |  |
| 69 | sixth nearest enemy projectile: is a rocket | the sixth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): 1 when it is a rocket | flag | 0 or 1 | sight |  |
| 70 | sixth nearest enemy projectile: is a grenade | the sixth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): 1 when it is a grenade | flag | 0 or 1 | sight |  |
| 71 | sixth nearest enemy projectile: is a plasma | the sixth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): 1 when it is a plasma | flag | 0 or 1 | sight |  |
| 72 | nearest enemy projectile: a grenade's fuse left | the nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): for a grenade he has followed in sight since it left the gun, the share of its 2.5 s fuse left; 0 for a grenade he has not, a rocket, a plasma ball or none | share | 0 to 1 | sight |  |
| 73 | nearest enemy projectile: seconds until it passes closest to him | the nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): seconds until it passes closest to him if both kept their velocities (his own velocity now; bounces not foreseen), capped at 2, / 2; 0 with none | seconds / 2 | 0 to 1 | sight |  |
| 74 | nearest enemy projectile: how close it passes | the nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): how close it passes him then, in its splash radii (rocket 120, grenade 150, plasma 20 units), capped at 3, / 3 (under 1/3: inside its blast); 0 with none | radii / 3 | 0 to 1 | sight |  |
| 75 | second nearest enemy projectile: a grenade's fuse left | the second nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): for a grenade he has followed in sight since it left the gun, the share of its 2.5 s fuse left; 0 for a grenade he has not, a rocket, a plasma ball or none | share | 0 to 1 | sight |  |
| 76 | second nearest enemy projectile: seconds until it passes closest to him | the second nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): seconds until it passes closest to him if both kept their velocities (his own velocity now; bounces not foreseen), capped at 2, / 2; 0 with none | seconds / 2 | 0 to 1 | sight |  |
| 77 | second nearest enemy projectile: how close it passes | the second nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): how close it passes him then, in its splash radii (rocket 120, grenade 150, plasma 20 units), capped at 3, / 3 (under 1/3: inside its blast); 0 with none | radii / 3 | 0 to 1 | sight |  |
| 78 | third nearest enemy projectile: a grenade's fuse left | the third nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): for a grenade he has followed in sight since it left the gun, the share of its 2.5 s fuse left; 0 for a grenade he has not, a rocket, a plasma ball or none | share | 0 to 1 | sight |  |
| 79 | third nearest enemy projectile: seconds until it passes closest to him | the third nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): seconds until it passes closest to him if both kept their velocities (his own velocity now; bounces not foreseen), capped at 2, / 2; 0 with none | seconds / 2 | 0 to 1 | sight |  |
| 80 | third nearest enemy projectile: how close it passes | the third nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): how close it passes him then, in its splash radii (rocket 120, grenade 150, plasma 20 units), capped at 3, / 3 (under 1/3: inside its blast); 0 with none | radii / 3 | 0 to 1 | sight |  |
| 81 | fourth nearest enemy projectile: a grenade's fuse left | the fourth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): for a grenade he has followed in sight since it left the gun, the share of its 2.5 s fuse left; 0 for a grenade he has not, a rocket, a plasma ball or none | share | 0 to 1 | sight |  |
| 82 | fourth nearest enemy projectile: seconds until it passes closest to him | the fourth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): seconds until it passes closest to him if both kept their velocities (his own velocity now; bounces not foreseen), capped at 2, / 2; 0 with none | seconds / 2 | 0 to 1 | sight |  |
| 83 | fourth nearest enemy projectile: how close it passes | the fourth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): how close it passes him then, in its splash radii (rocket 120, grenade 150, plasma 20 units), capped at 3, / 3 (under 1/3: inside its blast); 0 with none | radii / 3 | 0 to 1 | sight |  |
| 84 | fifth nearest enemy projectile: a grenade's fuse left | the fifth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): for a grenade he has followed in sight since it left the gun, the share of its 2.5 s fuse left; 0 for a grenade he has not, a rocket, a plasma ball or none | share | 0 to 1 | sight |  |
| 85 | fifth nearest enemy projectile: seconds until it passes closest to him | the fifth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): seconds until it passes closest to him if both kept their velocities (his own velocity now; bounces not foreseen), capped at 2, / 2; 0 with none | seconds / 2 | 0 to 1 | sight |  |
| 86 | fifth nearest enemy projectile: how close it passes | the fifth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): how close it passes him then, in its splash radii (rocket 120, grenade 150, plasma 20 units), capped at 3, / 3 (under 1/3: inside its blast); 0 with none | radii / 3 | 0 to 1 | sight |  |
| 87 | sixth nearest enemy projectile: a grenade's fuse left | the sixth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): for a grenade he has followed in sight since it left the gun, the share of its 2.5 s fuse left; 0 for a grenade he has not, a rocket, a plasma ball or none | share | 0 to 1 | sight |  |
| 88 | sixth nearest enemy projectile: seconds until it passes closest to him | the sixth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): seconds until it passes closest to him if both kept their velocities (his own velocity now; bounces not foreseen), capped at 2, / 2; 0 with none | seconds / 2 | 0 to 1 | sight |  |
| 89 | sixth nearest enemy projectile: how close it passes | the sixth nearest enemy projectile he sees (inside his 55 deg view cone, within 1,500 units, a clear line from his eyes, in sight 100 ms on end), its numbers read 100 ms late (game_senses._proj, _proj_fix): how close it passes him then, in its splash radii (rocket 120, grenade 150, plasma 20 units), capped at 3, / 3 (under 1/3: inside its blast); 0 with none | radii / 3 | 0 to 1 | sight |  |

### weapons

the weapon in his hand, the weapons he owns, their ammunition Made by `_in_weapons`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | holding rocket launcher | 1 when the weapon in his hand is the rocket launcher | flag | 0 or 1 | own state |  |
| 1 | holding railgun | 1 when the weapon in his hand is the railgun | flag | 0 or 1 | own state |  |
| 2 | holding lightning gun | 1 when the weapon in his hand is the lightning gun | flag | 0 or 1 | own state |  |
| 3 | holding machine gun | 1 when the weapon in his hand is the machine gun | flag | 0 or 1 | own state |  |
| 4 | holding shotgun | 1 when the weapon in his hand is the shotgun | flag | 0 or 1 | own state |  |
| 5 | holding grenade launcher | 1 when the weapon in his hand is the grenade launcher | flag | 0 or 1 | own state |  |
| 6 | holding plasma gun | 1 when the weapon in his hand is the plasma gun | flag | 0 or 1 | own state |  |
| 7 | holding heavy machine gun | 1 when the weapon in his hand is the heavy machine gun | flag | 0 or 1 | own state |  |
| 8 | holding gauntlet | 1 when the weapon in his hand is the gauntlet | flag | 0 or 1 | own state |  |
| 9 | owns rocket launcher | 1 when he has the rocket launcher | flag | 0 or 1 | own state |  |
| 10 | owns railgun | 1 when he has the railgun | flag | 0 or 1 | own state |  |
| 11 | owns lightning gun | 1 when he has the lightning gun | flag | 0 or 1 | own state |  |
| 12 | owns machine gun | 1 when he has the machine gun | flag | 0 or 1 | own state |  |
| 13 | owns shotgun | 1 when he has the shotgun | flag | 0 or 1 | own state |  |
| 14 | owns grenade launcher | 1 when he has the grenade launcher | flag | 0 or 1 | own state |  |
| 15 | owns plasma gun | 1 when he has the plasma gun | flag | 0 or 1 | own state |  |
| 16 | owns heavy machine gun | 1 when he has the heavy machine gun | flag | 0 or 1 | own state |  |
| 17 | owns gauntlet | 1 when he has the gauntlet | flag | 0 or 1 | own state |  |
| 18 | ammo: rocket launcher | his ammo for the rocket launcher / its maximum (25) | share of the maximum | 0 to 1 | own state |  |
| 19 | ammo: railgun | his ammo for the railgun / its maximum (25) | share of the maximum | 0 to 1 | own state |  |
| 20 | ammo: lightning gun | his ammo for the lightning gun / its maximum (150) | share of the maximum | 0 to 1 | own state |  |
| 21 | ammo: machine gun | his ammo for the machine gun / its maximum (150) | share of the maximum | 0 to 1 | own state |  |
| 22 | ammo: shotgun | his ammo for the shotgun / its maximum (25) | share of the maximum | 0 to 1 | own state |  |
| 23 | ammo: grenade launcher | his ammo for the grenade launcher / its maximum (25) | share of the maximum | 0 to 1 | own state |  |
| 24 | ammo: plasma gun | his ammo for the plasma gun / its maximum (150) | share of the maximum | 0 to 1 | own state |  |
| 25 | ammo: heavy machine gun | his ammo for the heavy machine gun / its maximum (150) | share of the maximum | 0 to 1 | own state |  |
| 26 | ammo: gauntlet | his gauntlet's ammo / 1: no spawn, pickup, pack or drop gives the gauntlet any, so it is 0 in every round the code makes | ammo / 1 | 0 | own state |  |

### items

the nearest big items of each kind: where, and up or taken while in view Made by `_in_items`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | nearest mega health: forward | where the mega health nearest him (by straight distance) is, forward component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 1 | nearest mega health: left | where the mega health nearest him (by straight distance) is, left component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 2 | nearest mega health: up | where the mega health nearest him (by straight distance) is, up component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 3 | nearest mega health: seen up | 1 when the place of the mega health nearest him is inside his 55 deg view cone (22 deg zoomed), within 1,500 units, a clear line from his eyes, and the item is there now (game_inputs._item_blocks) | flag | 0 or 1 | sight |  |
| 4 | nearest mega health: seen gone | 1 when the place of the mega health nearest him is in view as for 'seen up' and the item is not there now (game_inputs._item_blocks) | flag | 0 or 1 | sight |  |
| 5 | nearest red armor: forward | where the red armor nearest him (by straight distance) is, forward component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 6 | nearest red armor: left | where the red armor nearest him (by straight distance) is, left component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 7 | nearest red armor: up | where the red armor nearest him (by straight distance) is, up component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 8 | nearest red armor: seen up | 1 when the place of the red armor nearest him is inside his 55 deg view cone (22 deg zoomed), within 1,500 units, a clear line from his eyes, and the item is there now (game_inputs._item_blocks) | flag | 0 or 1 | sight |  |
| 9 | nearest red armor: seen gone | 1 when the place of the red armor nearest him is in view as for 'seen up' and the item is not there now (game_inputs._item_blocks) | flag | 0 or 1 | sight |  |
| 10 | nearest rocket launcher: forward | where the rocket launcher nearest him (by straight distance) is, forward component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 11 | nearest rocket launcher: left | where the rocket launcher nearest him (by straight distance) is, left component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 12 | nearest rocket launcher: up | where the rocket launcher nearest him (by straight distance) is, up component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 13 | nearest rocket launcher: seen up | 1 when the place of the rocket launcher nearest him is inside his 55 deg view cone (22 deg zoomed), within 1,500 units, a clear line from his eyes, and the item is there now (game_inputs._item_blocks) | flag | 0 or 1 | sight |  |
| 14 | nearest rocket launcher: seen gone | 1 when the place of the rocket launcher nearest him is in view as for 'seen up' and the item is not there now (game_inputs._item_blocks) | flag | 0 or 1 | sight |  |
| 15 | nearest railgun: forward | where the railgun nearest him (by straight distance) is, forward component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 16 | nearest railgun: left | where the railgun nearest him (by straight distance) is, left component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 17 | nearest railgun: up | where the railgun nearest him (by straight distance) is, up component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 18 | nearest railgun: exists | 1 when the map has one (game_inputs._item_blocks: set for every slot the map fills) | flag | 0 or 1 | map knowledge |  |
| 19 | nearest railgun: seen up | 1 when the place of the railgun nearest him is inside his 55 deg view cone (22 deg zoomed), within 1,500 units, a clear line from his eyes, and the item is there now (game_inputs._item_blocks) | flag | 0 or 1 | sight |  |
| 20 | nearest railgun: seen gone | 1 when the place of the railgun nearest him is in view as for 'seen up' and the item is not there now (game_inputs._item_blocks) | flag | 0 or 1 | sight |  |
| 21 | nearest lightning gun: forward | where the lightning gun nearest him (by straight distance) is, forward component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 22 | nearest lightning gun: left | where the lightning gun nearest him (by straight distance) is, left component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 23 | nearest lightning gun: up | where the lightning gun nearest him (by straight distance) is, up component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 24 | nearest lightning gun: seen up | 1 when the place of the lightning gun nearest him is inside his 55 deg view cone (22 deg zoomed), within 1,500 units, a clear line from his eyes, and the item is there now (game_inputs._item_blocks) | flag | 0 or 1 | sight |  |
| 25 | nearest lightning gun: seen gone | 1 when the place of the lightning gun nearest him is in view as for 'seen up' and the item is not there now (game_inputs._item_blocks) | flag | 0 or 1 | sight |  |
| 26 | nearest shotgun: forward | where the shotgun nearest him (by straight distance) is, forward component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 27 | nearest shotgun: left | where the shotgun nearest him (by straight distance) is, left component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 28 | nearest shotgun: up | where the shotgun nearest him (by straight distance) is, up component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 29 | nearest shotgun: exists | 1 when the map has one (game_inputs._item_blocks: set for every slot the map fills) | flag | 0 or 1 | map knowledge |  |
| 30 | nearest shotgun: seen up | 1 when the place of the shotgun nearest him is inside his 55 deg view cone (22 deg zoomed), within 1,500 units, a clear line from his eyes, and the item is there now (game_inputs._item_blocks) | flag | 0 or 1 | sight |  |
| 31 | nearest shotgun: seen gone | 1 when the place of the shotgun nearest him is in view as for 'seen up' and the item is not there now (game_inputs._item_blocks) | flag | 0 or 1 | sight |  |
| 32 | nearest grenade launcher: forward | where the grenade launcher nearest him (by straight distance) is, forward component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 33 | nearest grenade launcher: left | where the grenade launcher nearest him (by straight distance) is, left component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 34 | nearest grenade launcher: up | where the grenade launcher nearest him (by straight distance) is, up component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 35 | nearest grenade launcher: seen up | 1 when the place of the grenade launcher nearest him is inside his 55 deg view cone (22 deg zoomed), within 1,500 units, a clear line from his eyes, and the item is there now (game_inputs._item_blocks) | flag | 0 or 1 | sight |  |
| 36 | nearest grenade launcher: seen gone | 1 when the place of the grenade launcher nearest him is in view as for 'seen up' and the item is not there now (game_inputs._item_blocks) | flag | 0 or 1 | sight |  |
| 37 | nearest plasma gun: forward | where the plasma gun nearest him (by straight distance) is, forward component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 38 | nearest plasma gun: left | where the plasma gun nearest him (by straight distance) is, left component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 39 | nearest plasma gun: up | where the plasma gun nearest him (by straight distance) is, up component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 40 | nearest plasma gun: exists | 1 when the map has one (game_inputs._item_blocks: set for every slot the map fills) | flag | 0 or 1 | map knowledge |  |
| 41 | nearest plasma gun: seen up | 1 when the place of the plasma gun nearest him is inside his 55 deg view cone (22 deg zoomed), within 1,500 units, a clear line from his eyes, and the item is there now (game_inputs._item_blocks) | flag | 0 or 1 | sight |  |
| 42 | nearest plasma gun: seen gone | 1 when the place of the plasma gun nearest him is in view as for 'seen up' and the item is not there now (game_inputs._item_blocks) | flag | 0 or 1 | sight |  |
| 43 | nearest heavy machine gun: forward | where the heavy machine gun nearest him (by straight distance) is, forward component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 44 | nearest heavy machine gun: left | where the heavy machine gun nearest him (by straight distance) is, left component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 45 | nearest heavy machine gun: up | where the heavy machine gun nearest him (by straight distance) is, up component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 46 | nearest heavy machine gun: exists | 1 when the map has one (game_inputs._item_blocks: set for every slot the map fills) | flag | 0 or 1 | map knowledge |  |
| 47 | nearest heavy machine gun: seen up | 1 when the place of the heavy machine gun nearest him is inside his 55 deg view cone (22 deg zoomed), within 1,500 units, a clear line from his eyes, and the item is there now (game_inputs._item_blocks) | flag | 0 or 1 | sight |  |
| 48 | nearest heavy machine gun: seen gone | 1 when the place of the heavy machine gun nearest him is in view as for 'seen up' and the item is not there now (game_inputs._item_blocks) | flag | 0 or 1 | sight |  |

### clock and score

the round's or game's clock, the item timers' waves, his score and the best other's Made by `_in_clock_and_score`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | time played | seconds since the round began / 120, capped at 2; in a whole game (GAME_P 0.75 of the play) the share of the game's 600 s played (game_inputs._extra: clock) | seconds / 120, or share of the game | 0 to 2 | own state |  |
| 1 | clock: sin, 25 s cycle | sine of 2 pi x the seconds since the round (or game) began / 25 | sine | -1 to 1 | own state |  |
| 2 | clock: cos, 25 s cycle | cosine of 2 pi x the seconds since the round (or game) began / 25 | cosine | -1 to 1 | own state |  |
| 3 | clock: sin, 35 s cycle | sine of 2 pi x the seconds since the round (or game) began / 35 | sine | -1 to 1 | own state |  |
| 4 | clock: cos, 35 s cycle | cosine of 2 pi x the seconds since the round (or game) began / 35 | cosine | -1 to 1 | own state |  |
| 5 | his frags this round | his frags this round / 10, capped at 2 | frags / 10 | 0 to 2 | own state |  |
| 6 | enemy frags this round | the enemy's frags this round (the best of the others) / 10, capped at 2 | frags / 10 | 0 to 2 | own state |  |
| 7 | score difference | his frags less the enemy's, / 5, clipped | frags / 5 | -2 to 2 | own state |  |

### more items

the nearest small health and armor items: where, and up or taken while in view Made by `_in_more_items`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | nearest health (25 or 50): forward | where the 25 or 50 health nearest him (by straight distance) is, forward component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 1 | nearest health (25 or 50): left | where the 25 or 50 health nearest him (by straight distance) is, left component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 2 | nearest health (25 or 50): up | where the 25 or 50 health nearest him (by straight distance) is, up component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 3 | nearest health (25 or 50): seen up | 1 when the place of the 25 or 50 health nearest him is inside his 55 deg view cone (22 deg zoomed), within 1,500 units, a clear line from his eyes, and the item is there now (game_inputs._item_blocks) | flag | 0 or 1 | sight |  |
| 4 | nearest health (25 or 50): seen gone | 1 when the place of the 25 or 50 health nearest him is in view as for 'seen up' and the item is not there now (game_inputs._item_blocks) | flag | 0 or 1 | sight |  |
| 5 | second nearest health: forward | where the second nearest 25 or 50 health (by straight distance) is, forward component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 6 | second nearest health: left | where the second nearest 25 or 50 health (by straight distance) is, left component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 7 | second nearest health: up | where the second nearest 25 or 50 health (by straight distance) is, up component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 8 | second nearest health: seen up | 1 when the place of the second nearest 25 or 50 health is inside his 55 deg view cone (22 deg zoomed), within 1,500 units, a clear line from his eyes, and the item is there now (game_inputs._item_blocks) | flag | 0 or 1 | sight |  |
| 9 | second nearest health: seen gone | 1 when the place of the second nearest 25 or 50 health is in view as for 'seen up' and the item is not there now (game_inputs._item_blocks) | flag | 0 or 1 | sight |  |
| 10 | nearest health bubble or armor shard: forward | where the 5-point health bubble or armor shard nearest him (by straight distance) is, forward component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 11 | nearest health bubble or armor shard: left | where the 5-point health bubble or armor shard nearest him (by straight distance) is, left component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 12 | nearest health bubble or armor shard: up | where the 5-point health bubble or armor shard nearest him (by straight distance) is, up component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 13 | nearest health bubble or armor shard: seen up | 1 when the place of the 5-point health bubble or armor shard nearest him is inside his 55 deg view cone (22 deg zoomed), within 1,500 units, a clear line from his eyes, and the item is there now (game_inputs._item_blocks) | flag | 0 or 1 | sight |  |
| 14 | nearest health bubble or armor shard: seen gone | 1 when the place of the 5-point health bubble or armor shard nearest him is in view as for 'seen up' and the item is not there now (game_inputs._item_blocks) | flag | 0 or 1 | sight |  |
| 15 | second nearest bubble or shard: forward | where the second nearest 5-point bubble or shard (by straight distance) is, forward component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 16 | second nearest bubble or shard: left | where the second nearest 5-point bubble or shard (by straight distance) is, left component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 17 | second nearest bubble or shard: up | where the second nearest 5-point bubble or shard (by straight distance) is, up component from his origin, turned to his facing; from the map, not from sight; 0 when the map has none (game_inputs._item_blocks) | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 18 | second nearest bubble or shard: seen up | 1 when the place of the second nearest 5-point bubble or shard is inside his 55 deg view cone (22 deg zoomed), within 1,500 units, a clear line from his eyes, and the item is there now (game_inputs._item_blocks) | flag | 0 or 1 | sight |  |
| 19 | second nearest bubble or shard: seen gone | 1 when the place of the second nearest 5-point bubble or shard is in view as for 'seen up' and the item is not there now (game_inputs._item_blocks) | flag | 0 or 1 | sight |  |

### sounds

the sounds he heard: how long ago, where, which pickup Made by `_in_sounds`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | heard: item pickup | exp(- seconds since he heard the enemy make an item pickup (the mega, the red armor, a yellow or green armor, a weapon)), heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun); as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) (game_senses._hear, game_inputs._extra) | exp(-seconds) | 0 to 1 | hearing |  |
| 1 | heard: weapon fire | exp(- seconds since he heard the enemy make a shot with any weapon but the gauntlet), heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun); as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) (game_senses._hear, game_inputs._extra) | exp(-seconds) | 0 to 1 | hearing |  |
| 2 | heard: jump | exp(- seconds since he heard the enemy make a jump (leaving the ground going up faster than 100 units a second)), heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun); as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) (game_senses._hear, game_inputs._extra) | exp(-seconds) | 0 to 1 | hearing |  |
| 3 | heard: teleport | exp(- seconds since he heard the enemy make a teleport (moving more than 200 units in a frame)), heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun); as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) (game_senses._hear, game_inputs._extra) | exp(-seconds) | 0 to 1 | hearing |  |
| 4 | item pickup sound: position forward | where the last item pickup sound came from (the enemy's place then plus a noise of sd 60 units across, 18 up), forward component from his origin, turned to his facing now; for 5 s after the sound, else 0; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | thousands of units | about -1.3 to 1.3 | hearing |  |
| 5 | item pickup sound: position left | where the last item pickup sound came from (the enemy's place then plus a noise of sd 60 units across, 18 up), left component from his origin, turned to his facing now; for 5 s after the sound, else 0; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | thousands of units | about -1.3 to 1.3 | hearing |  |
| 6 | item pickup sound: position up | where the last item pickup sound came from (the enemy's place then plus a noise of sd 60 units across, 18 up), up component from his origin, turned to his facing now; for 5 s after the sound, else 0; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | thousands of units | about -1.3 to 1.3 | hearing |  |
| 7 | weapon fire sound: position forward | where the last weapon fire sound came from (the enemy's place then plus a noise of sd 60 units across, 18 up), forward component from his origin, turned to his facing now; for 5 s after the sound, else 0; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | thousands of units | about -1.3 to 1.3 | hearing |  |
| 8 | weapon fire sound: position left | where the last weapon fire sound came from (the enemy's place then plus a noise of sd 60 units across, 18 up), left component from his origin, turned to his facing now; for 5 s after the sound, else 0; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | thousands of units | about -1.3 to 1.3 | hearing |  |
| 9 | weapon fire sound: position up | where the last weapon fire sound came from (the enemy's place then plus a noise of sd 60 units across, 18 up), up component from his origin, turned to his facing now; for 5 s after the sound, else 0; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | thousands of units | about -1.3 to 1.3 | hearing |  |
| 10 | jump sound: position forward | where the last jump sound came from (the enemy's place then plus a noise of sd 60 units across, 18 up), forward component from his origin, turned to his facing now; for 5 s after the sound, else 0; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | thousands of units | about -1.3 to 1.3 | hearing |  |
| 11 | jump sound: position left | where the last jump sound came from (the enemy's place then plus a noise of sd 60 units across, 18 up), left component from his origin, turned to his facing now; for 5 s after the sound, else 0; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | thousands of units | about -1.3 to 1.3 | hearing |  |
| 12 | jump sound: position up | where the last jump sound came from (the enemy's place then plus a noise of sd 60 units across, 18 up), up component from his origin, turned to his facing now; for 5 s after the sound, else 0; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | thousands of units | about -1.3 to 1.3 | hearing |  |
| 13 | teleport sound: position forward | where the last teleport sound came from (the enemy's place then plus a noise of sd 60 units across, 18 up), forward component from his origin, turned to his facing now; for 5 s after the sound, else 0; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | thousands of units | about -1.3 to 1.3 | hearing |  |
| 14 | teleport sound: position left | where the last teleport sound came from (the enemy's place then plus a noise of sd 60 units across, 18 up), left component from his origin, turned to his facing now; for 5 s after the sound, else 0; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | thousands of units | about -1.3 to 1.3 | hearing |  |
| 15 | teleport sound: position up | where the last teleport sound came from (the enemy's place then plus a noise of sd 60 units across, 18 up), up component from his origin, turned to his facing now; for 5 s after the sound, else 0; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | thousands of units | about -1.3 to 1.3 | hearing |  |
| 16 | pickup heard was mega health | 1 when the last pickup sound he heard was the mega health; for 5 s after it; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | hearing |  |
| 17 | pickup heard was red armor | 1 when the last pickup sound he heard was the red armor; for 5 s after it; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | hearing |  |
| 18 | pickup heard was other armor | 1 when the last pickup sound he heard was a yellow or green armor; for 5 s after it; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | hearing |  |
| 19 | pickup heard was a weapon | 1 when the last pickup sound he heard was a weapon (on the map or dropped); for 5 s after it; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | hearing |  |
| 20 | the mega health came back | exp(- seconds since he heard the mega health respawn within 1,200 units, PVS); not reaction-delayed (game_senses.note_respawn, game_targets._v9) | exp(-seconds) | 0 to 1 | hearing |  |
| 21 | the red armor came back | exp(- seconds since he heard the red armor respawn within 1,200 units, PVS); not reaction-delayed (game_senses.note_respawn, game_targets._v9) | exp(-seconds) | 0 to 1 | hearing |  |
| 22 | a weapon came back | exp(- seconds since he heard a weapon respawn within 1,200 units, PVS); not reaction-delayed (game_senses.note_respawn, game_targets._v9) | exp(-seconds) | 0 to 1 | hearing |  |
| 23 | another item came back | exp(- seconds since he heard any other item respawn within 1,200 units (PVS): a yellow or green armor, a health, a bubble, a shard, ammo (game_senses.note_respawn, game_targets._v9) | exp(-seconds) | 0 to 1 | hearing |  |

### place

where he is on the map, the nearest teleporter and jump pad, and what lies around Made by `_in_place`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | position on the map: x | his origin's x on the map, from -1 at the map's lowest bound to 1 at its highest | share of the map's extent | -1 to 1 | map knowledge |  |
| 1 | position on the map: y | his origin's y on the map, from -1 at the map's lowest bound to 1 at its highest | share of the map's extent | -1 to 1 | map knowledge |  |
| 2 | position on the map: z | his origin's z on the map, from -1 at the map's lowest bound to 1 at its highest | share of the map's extent | -1 to 1 | map knowledge |  |
| 3 | nearest teleporter entrance: forward | the nearest teleporter entrance (straight distance), forward component from his origin, turned to his facing; 0 when the map has none | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 4 | nearest teleporter entrance: left | the nearest teleporter entrance (straight distance), left component from his origin, turned to his facing; 0 when the map has none | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 5 | nearest teleporter entrance: up | the nearest teleporter entrance (straight distance), up component from his origin, turned to his facing; 0 when the map has none | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 6 | nearest teleporter's exit: forward | the exit of that nearest teleporter, forward component from his origin, turned to his facing; 0 when the map has none | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 7 | nearest teleporter's exit: left | the exit of that nearest teleporter, left component from his origin, turned to his facing; 0 when the map has none | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 8 | nearest teleporter's exit: up | the exit of that nearest teleporter, up component from his origin, turned to his facing; 0 when the map has none | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 9 | map has a teleporter | 1 when the map has a teleporter | flag | 0 or 1 | map knowledge |  |
| 10 | nearest jump pad: forward | the nearest jump pad (straight distance), forward component from his origin, turned to his facing; 0 when the map has none | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 11 | nearest jump pad: left | the nearest jump pad (straight distance), left component from his origin, turned to his facing; 0 when the map has none | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 12 | nearest jump pad: up | the nearest jump pad (straight distance), up component from his origin, turned to his facing; 0 when the map has none | thousands of units | about -4 to 4 (not clipped) | map knowledge |  |
| 13 | map has a jump pad | 1 when the map has a jump pad | flag | 0 or 1 | map knowledge |  |
| 14 | where the nearest jump pad lands: forward | where the nearest jump pad (straight distance) sends him, forward component from his origin, turned to his facing, clipped; 0 when the map has none (game_inputs._more) | thousands of units | -3 to 3 | map knowledge |  |
| 15 | where the nearest jump pad lands: left | where the nearest jump pad (straight distance) sends him, left component from his origin, turned to his facing, clipped; 0 when the map has none (game_inputs._more) | thousands of units | -3 to 3 | map knowledge |  |
| 16 | where the nearest jump pad lands: up | where the nearest jump pad (straight distance) sends him, up component from his origin, turned to his facing, clipped; 0 when the map has none (game_inputs._more) | thousands of units | -3 to 3 | map knowledge |  |
| 17 | spawn point 1: forward | the nearest spawn point (straight distance), forward component from his origin, turned to his facing, clipped (game_targets._v9) | thousands of units | -3 to 3 | map knowledge |  |
| 18 | spawn point 1: left | the nearest spawn point (straight distance), left component from his origin, turned to his facing, clipped (game_targets._v9) | thousands of units | -3 to 3 | map knowledge |  |
| 19 | spawn point 1: up | the nearest spawn point (straight distance), up component from his origin, turned to his facing, clipped (game_targets._v9) | thousands of units | -3 to 3 | map knowledge |  |
| 20 | spawn point 2: forward | the second nearest spawn point (straight distance), forward component from his origin, turned to his facing, clipped (game_targets._v9) | thousands of units | -3 to 3 | map knowledge |  |
| 21 | spawn point 2: left | the second nearest spawn point (straight distance), left component from his origin, turned to his facing, clipped (game_targets._v9) | thousands of units | -3 to 3 | map knowledge |  |
| 22 | spawn point 2: up | the second nearest spawn point (straight distance), up component from his origin, turned to his facing, clipped (game_targets._v9) | thousands of units | -3 to 3 | map knowledge |  |
| 23 | spawn point 3: forward | the third nearest spawn point (straight distance), forward component from his origin, turned to his facing, clipped (game_targets._v9) | thousands of units | -3 to 3 | map knowledge |  |
| 24 | spawn point 3: left | the third nearest spawn point (straight distance), left component from his origin, turned to his facing, clipped (game_targets._v9) | thousands of units | -3 to 3 | map knowledge |  |
| 25 | spawn point 3: up | the third nearest spawn point (straight distance), up component from his origin, turned to his facing, clipped (game_targets._v9) | thousands of units | -3 to 3 | map knowledge |  |
| 26 | spawn point 4: forward | the fourth nearest spawn point (straight distance), forward component from his origin, turned to his facing, clipped (game_targets._v9) | thousands of units | -3 to 3 | map knowledge |  |
| 27 | spawn point 4: left | the fourth nearest spawn point (straight distance), left component from his origin, turned to his facing, clipped (game_targets._v9) | thousands of units | -3 to 3 | map knowledge |  |
| 28 | spawn point 4: up | the fourth nearest spawn point (straight distance), up component from his origin, turned to his facing, clipped (game_targets._v9) | thousands of units | -3 to 3 | map knowledge |  |

### sight

a coarse picture along his view: what he sees where he looks, the ceiling, long distances Made by `_in_sight`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | view distance: 40 deg right, 25 deg up | how far he sees along that line of his view (40 deg right, 25 deg up; the angles x 0.4 zoomed), traced from his eyes with the sight mask up to 2,000 units | units / 2000 | 0 to 1 | sight |  |
| 1 | view distance: 20 deg right, 25 deg up | how far he sees along that line of his view (20 deg right, 25 deg up; the angles x 0.4 zoomed), traced from his eyes with the sight mask up to 2,000 units | units / 2000 | 0 to 1 | sight |  |
| 2 | view distance: 0 deg ahead, 25 deg up | how far he sees along that line of his view (0 deg ahead, 25 deg up; the angles x 0.4 zoomed), traced from his eyes with the sight mask up to 2,000 units | units / 2000 | 0 to 1 | sight |  |
| 3 | view distance: 20 deg left, 25 deg up | how far he sees along that line of his view (20 deg left, 25 deg up; the angles x 0.4 zoomed), traced from his eyes with the sight mask up to 2,000 units | units / 2000 | 0 to 1 | sight |  |
| 4 | view distance: 40 deg left, 25 deg up | how far he sees along that line of his view (40 deg left, 25 deg up; the angles x 0.4 zoomed), traced from his eyes with the sight mask up to 2,000 units | units / 2000 | 0 to 1 | sight |  |
| 5 | view distance: 40 deg right, 0 deg level | how far he sees along that line of his view (40 deg right, 0 deg level; the angles x 0.4 zoomed), traced from his eyes with the sight mask up to 2,000 units | units / 2000 | 0 to 1 | sight |  |
| 6 | view distance: 20 deg right, 0 deg level | how far he sees along that line of his view (20 deg right, 0 deg level; the angles x 0.4 zoomed), traced from his eyes with the sight mask up to 2,000 units | units / 2000 | 0 to 1 | sight |  |
| 7 | view distance: 0 deg ahead, 0 deg level | how far he sees along that line of his view (0 deg ahead, 0 deg level; the angles x 0.4 zoomed), traced from his eyes with the sight mask up to 2,000 units | units / 2000 | 0 to 1 | sight |  |
| 8 | view distance: 20 deg left, 0 deg level | how far he sees along that line of his view (20 deg left, 0 deg level; the angles x 0.4 zoomed), traced from his eyes with the sight mask up to 2,000 units | units / 2000 | 0 to 1 | sight |  |
| 9 | view distance: 40 deg left, 0 deg level | how far he sees along that line of his view (40 deg left, 0 deg level; the angles x 0.4 zoomed), traced from his eyes with the sight mask up to 2,000 units | units / 2000 | 0 to 1 | sight |  |
| 10 | view distance: 40 deg right, 25 deg down | how far he sees along that line of his view (40 deg right, 25 deg down; the angles x 0.4 zoomed), traced from his eyes with the sight mask up to 2,000 units | units / 2000 | 0 to 1 | sight |  |
| 11 | view distance: 20 deg right, 25 deg down | how far he sees along that line of his view (20 deg right, 25 deg down; the angles x 0.4 zoomed), traced from his eyes with the sight mask up to 2,000 units | units / 2000 | 0 to 1 | sight |  |
| 12 | view distance: 0 deg ahead, 25 deg down | how far he sees along that line of his view (0 deg ahead, 25 deg down; the angles x 0.4 zoomed), traced from his eyes with the sight mask up to 2,000 units | units / 2000 | 0 to 1 | sight |  |
| 13 | view distance: 20 deg left, 25 deg down | how far he sees along that line of his view (20 deg left, 25 deg down; the angles x 0.4 zoomed), traced from his eyes with the sight mask up to 2,000 units | units / 2000 | 0 to 1 | sight |  |
| 14 | view distance: 40 deg left, 25 deg down | how far he sees along that line of his view (40 deg left, 25 deg down; the angles x 0.4 zoomed), traced from his eyes with the sight mask up to 2,000 units | units / 2000 | 0 to 1 | sight |  |
| 15 | ceiling: straight up | distance to what is above along a ray from his eyes straight up, up to 512 units; -1 when that direction is outside his field of view (37.5 deg up or down of his view: straight up is in view only when he looks up more than 52.5 deg) | units / 512 | -1, or 0 to 1 | sight |  |
| 16 | ceiling: up and ahead | distance to what is above along a ray from his eyes 45 deg up and ahead, up to 512 units; -1 when that direction is outside his field of view (37.5 deg up or down of his view: straight up is in view only when he looks up more than 52.5 deg) | units / 512 | -1, or 0 to 1 | sight |  |
| 17 | long distance at 0 deg | distance to the wall along a level ray from his origin at 0 deg from his facing, up to 2,000 units; -1 when outside his field of view (50 deg each side, 20 zoomed; -1 also when he looks more than 37.5 deg, 15 zoomed, up or down) | units / 2000 | -1, or 0 to 1 | sight |  |
| 18 | long distance at 45 deg | distance to the wall along a level ray from his origin at 45 deg from his facing, up to 2,000 units; -1 when outside his field of view (50 deg each side, 20 zoomed; -1 also when he looks more than 37.5 deg, 15 zoomed, up or down) | units / 2000 | -1, or 0 to 1 | sight |  |
| 19 | long distance at 315 deg | distance to the wall along a level ray from his origin at 315 deg from his facing, up to 2,000 units; -1 when outside his field of view (50 deg each side, 20 zoomed; -1 also when he looks more than 37.5 deg, 15 zoomed, up or down) | units / 2000 | -1, or 0 to 1 | sight |  |

### hits

the hits he dealt and took, as the game's hit sounds tell him Made by `_in_hits`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | damage dealt this frame, own splash included | the points of damage his hits did on the frame as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent), his own splash on himself included, / 100, capped at 2 (game_step: fb) | points / 100 | 0 to 2 | own state |  |
| 1 | damage taken this frame | the points of damage he took from hits on the frame as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) (any hit, his own splash included; not falls), / 100, capped at 2 | points / 100 | 0 to 2 | own state |  |
| 2 | hit came from: sin | sine of the angle from his facing to the attacker's place at the hit (left +), when another player hit him on the frame as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent); else 0 | sine | -1 to 1 | own state |  |
| 3 | hit came from: cos | cosine of the angle from his facing to the attacker's place at the hit (left +), when another player hit him on the frame as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent); else 0 | cosine | -1 to 1 | own state |  |

### enemy shots

the enemy's shots he saw or heard: when, which weapon, the reload, the trail Made by `_in_enemy_shots`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | enemy firing now | 1 when the enemy's last registered shot is under 0.06 s old; a shot of the enemy registers when he has the shooter noticed in view or hears it (heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun)), or sees its rail or lightning line; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) (game_senses.note_shots, game_inputs._fight) | flag | 0 or 1 | hearing |  |
| 1 | enemy shot recently | exp(-2 x seconds since the enemy's last registered shot); a shot of the enemy registers when he has the shooter noticed in view or hears it (heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun)), or sees its rail or lightning line; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | exp(-2 x seconds) | 0 to 1 | hearing |  |
| 2 | time since the enemy's last shot | seconds since the enemy's last registered shot, capped at 3, / 3; a shot of the enemy registers when he has the shooter noticed in view or hears it (heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun)), or sees its rail or lightning line; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | seconds / 3 | 0 to 1 | hearing |  |
| 3 | last shot was a rocket launcher | 1 when the enemy's last registered shot was with the rocket launcher (each weapon sounds its own); for 5 s after it; a shot of the enemy registers when he has the shooter noticed in view or hears it (heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun)), or sees its rail or lightning line; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | hearing |  |
| 4 | last shot was a railgun | 1 when the enemy's last registered shot was with the railgun (each weapon sounds its own); for 5 s after it; a shot of the enemy registers when he has the shooter noticed in view or hears it (heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun)), or sees its rail or lightning line; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | hearing |  |
| 5 | last shot was a lightning gun | 1 when the enemy's last registered shot was with the lightning gun (each weapon sounds its own); for 5 s after it; a shot of the enemy registers when he has the shooter noticed in view or hears it (heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun)), or sees its rail or lightning line; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | hearing |  |
| 6 | last shot was a machine gun | 1 when the enemy's last registered shot was with the machine gun (each weapon sounds its own); for 5 s after it; a shot of the enemy registers when he has the shooter noticed in view or hears it (heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun)), or sees its rail or lightning line; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | hearing |  |
| 7 | last shot was a shotgun | 1 when the enemy's last registered shot was with the shotgun (each weapon sounds its own); for 5 s after it; a shot of the enemy registers when he has the shooter noticed in view or hears it (heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun)), or sees its rail or lightning line; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | hearing |  |
| 8 | last shot was a grenade launcher | 1 when the enemy's last registered shot was with the grenade launcher (each weapon sounds its own); for 5 s after it; a shot of the enemy registers when he has the shooter noticed in view or hears it (heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun)), or sees its rail or lightning line; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | hearing |  |
| 9 | last shot was a plasma gun | 1 when the enemy's last registered shot was with the plasma gun (each weapon sounds its own); for 5 s after it; a shot of the enemy registers when he has the shooter noticed in view or hears it (heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun)), or sees its rail or lightning line; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | hearing |  |
| 10 | last shot was a heavy machine gun | 1 when the enemy's last registered shot was with the heavy machine gun (each weapon sounds its own); for 5 s after it; a shot of the enemy registers when he has the shooter noticed in view or hears it (heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun)), or sees its rail or lightning line; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | hearing |  |
| 11 | last shot was a gauntlet | 1 when the enemy's last registered shot was with the gauntlet (each weapon sounds its own); for 5 s after it; a shot of the enemy registers when he has the shooter noticed in view or hears it (heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun)), or sees its rail or lightning line; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | hearing |  |
| 12 | enemy reloading | the refire time of the weapon of his last registered shot less the seconds since it, / 1.5, clipped; for 5 s after it; a shot of the enemy registers when he has the shooter noticed in view or hears it (heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun)), or sees its rail or lightning line; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | seconds / 1.5 | 0 to 1 | hearing |  |
| 13 | the shot was seen | 1 when his last registered shot was seen (shooter noticed in view, or its line seen), not only heard; for 5 s; a shot of the enemy registers when he has the shooter noticed in view or hears it (heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun)), or sees its rail or lightning line; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | sight |  |
| 14 | rail or lightning line: nearest point forward | the point of the enemy's last rail or lightning line (lightning reach 768) nearest his eyes, forward component from his eyes now turned to his facing, / 500, clipped; while the line is under 1 s old; a line registers when the shooter is noticed or that point is in his view cone within 2,000 units with a clear line; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | 1/500 of units | -4 to 4 | sight |  |
| 15 | rail or lightning line: nearest point left | the point of the enemy's last rail or lightning line (lightning reach 768) nearest his eyes, left component from his eyes now turned to his facing, / 500, clipped; while the line is under 1 s old; a line registers when the shooter is noticed or that point is in his view cone within 2,000 units with a clear line; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | 1/500 of units | -4 to 4 | sight |  |
| 16 | rail or lightning line: nearest point up | the point of the enemy's last rail or lightning line (lightning reach 768) nearest his eyes, up component from his eyes now turned to his facing, / 500, clipped; while the line is under 1 s old; a line registers when the shooter is noticed or that point is in his view cone within 2,000 units with a clear line; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | 1/500 of units | -4 to 4 | sight |  |
| 17 | line just appeared | exp(-4 x seconds since the enemy's last rail or lightning line registered); as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | exp(-4 x seconds) | 0 to 1 | sight |  |

### own hands

his own keys and mouse: what he pressed, his finger budget, held buttons, the jump pad's push Made by `_in_own_hands`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | forward / back key held | the forward / back key his fingers hold now (game_inputs._fight: key_last - 1) | key state | -1, 0 or 1 | own state |  |
| 1 | strafe key held | the strafe key his fingers hold now (key_last - 1) | key state | -1, 0 or 1 | own state |  |
| 2 | jump / crouch held | 1 while he holds jump, -1 while he holds crouch, else 0 | key state | -1, 0 or 1 | own state |  |
| 3 | left-hand stamina | his left hand's budget of key actions / 64 (KEY_BURST 64, refilling 64 a second) | share of 64 actions | 0 to 1 | own state |  |
| 4 | ring finger (strafe left) free | 1 when that finger's last action is at least 4 frames (100 ms) old, so it can act again (key_hold >= FINGER_HOLD) | flag | 0 or 1 | own state |  |
| 5 | middle finger (forward / back) free | 1 when that finger's last action is at least 4 frames (100 ms) old, so it can act again (key_hold >= FINGER_HOLD) | flag | 0 or 1 | own state |  |
| 6 | index finger (strafe right, weapon keys) free | 1 when that finger's last action is at least 4 frames (100 ms) old, so it can act again (key_hold >= FINGER_HOLD) | flag | 0 or 1 | own state |  |
| 7 | thumb (jump) free | 1 when that finger's last action is at least 4 frames (100 ms) old, so it can act again (key_hold >= FINGER_HOLD) | flag | 0 or 1 | own state |  |
| 8 | little finger (crouch) free | 1 when that finger's last action is at least 4 frames (100 ms) old, so it can act again (key_hold >= FINGER_HOLD) | flag | 0 or 1 | own state |  |
| 9 | zoomed in | 1 while he is zoomed | flag | 0 or 1 | own state |  |
| 10 | fire finger free | 1 when the fire finger's last action is at least 4 frames (100 ms; FIRE_HOLD 4) old | flag | 0 or 1 | own state |  |
| 11 | zoom finger free | 1 when the zoom finger's last action is at least 6 frames (150 ms) old | flag | 0 or 1 | own state |  |
| 12 | hand on the mouse pad | where his hand is on the mouse pad, from the left edge to the right edge: its place in degrees of turning / 300 (PAD_DEG 600) | degrees / 300 | -1 to 1 | own state |  |
| 13 | mouse in the air | 1 while he has lifted the mouse to set it back in the middle (5 frames, 125 ms; the view does not turn) | flag | 0 or 1 | own state |  |

### enemy pain

the enemy's pain sounds: how hurt he sounded, how long ago Made by `_in_enemy_pain`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | pain sound: enemy health under 25 | 1 when the last pain sound of the enemy he heard (heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun)) was the one for health under 25 (the game's four pain sounds by health), for 1.5 s after it; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | hearing |  |
| 1 | pain sound: enemy health 25 to 49 | 1 when the last pain sound of the enemy he heard (heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun)) was the one for health 25 to 49 (the game's four pain sounds by health), for 1.5 s after it; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | hearing |  |
| 2 | pain sound: enemy health 50 to 74 | 1 when the last pain sound of the enemy he heard (heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun)) was the one for health 50 to 74 (the game's four pain sounds by health), for 1.5 s after it; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | hearing |  |
| 3 | pain sound: enemy health 75 or more | 1 when the last pain sound of the enemy he heard (heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun)) was the one for health 75 or more (the game's four pain sounds by health), for 1.5 s after it; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | hearing |  |
| 4 | pain sound just heard | exp(-3 x seconds since he heard the enemy's pain sound); as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | exp(-3 x seconds) | 0 to 1 | hearing |  |

### memory

what he remembers: the big items' clocks, the enemy's respawn and life, what he saw the enemy take Made by `_in_memory`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | mega health: known to be taken | 1 once he took the mega health or heard it taken (heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun)) this round; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) (game_senses.note_pickup, _mem) | flag | 0 or 1 | memory |  |
| 1 | mega health: how long ago | seconds since he took the mega health or heard it taken (heard and not seen: with an error of sd 0.75 s), / 35, capped at 2; 0 when not known; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | seconds / 35 | about -0.1 to 2 | memory |  |
| 2 | red armor: known to be taken | 1 once he took the red armor or heard it taken (heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun)) this round; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) (game_senses.note_pickup, _mem) | flag | 0 or 1 | memory |  |
| 3 | red armor: how long ago | seconds since he took the red armor or heard it taken (heard and not seen: with an error of sd 0.75 s), / 25, capped at 2; 0 when not known; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | seconds / 25 | about -0.1 to 2 | memory |  |
| 4 | enemy has the mega health | 1 when he heard the enemy take the mega health (heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun)) since the enemy's last spawn; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | hearing |  |
| 5 | enemy has the red armor | 1 when he heard the enemy take the red armor (heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun)) since the enemy's last spawn; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | hearing |  |
| 6 | enemy seen with rocket launcher | 1 when he has noticed the rocket launcher in the enemy's hand at some sighting since the enemy's last spawn; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | memory |  |
| 7 | enemy seen with railgun | 1 when he has noticed the railgun in the enemy's hand at some sighting since the enemy's last spawn; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | memory |  |
| 8 | enemy seen with lightning gun | 1 when he has noticed the lightning gun in the enemy's hand at some sighting since the enemy's last spawn; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | memory |  |
| 9 | enemy seen with machine gun | 1 when he has noticed the machine gun in the enemy's hand at some sighting since the enemy's last spawn; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | memory |  |
| 10 | enemy seen with shotgun | 1 when he has noticed the shotgun in the enemy's hand at some sighting since the enemy's last spawn; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | memory |  |
| 11 | enemy seen with grenade launcher | 1 when he has noticed the grenade launcher in the enemy's hand at some sighting since the enemy's last spawn; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | memory |  |
| 12 | enemy seen with plasma gun | 1 when he has noticed the plasma gun in the enemy's hand at some sighting since the enemy's last spawn; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | memory |  |
| 13 | enemy seen with heavy machine gun | 1 when he has noticed the heavy machine gun in the enemy's hand at some sighting since the enemy's last spawn; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | memory |  |
| 14 | enemy seen with gauntlet | 1 when he has noticed the gauntlet in the enemy's hand at some sighting since the enemy's last spawn; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | memory |  |
| 15 | time since his own respawn | seconds since his own spawn / 30, capped at 2 | seconds / 30 | 0 to 2 | own state |  |
| 16 | enemy's last death known | 1 once the enemy has died this round; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | memory |  |
| 17 | time since the enemy's last death | seconds since the enemy's last death this round / 30, capped at 2; 0 when none; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | seconds / 30 | 0 to 2 | memory |  |

### routes

the walking ways to the big items: seconds and the first step Made by `_in_routes`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | mega health: travel time | seconds of way from where he stands (his distance to the nearest walking point / 320, then along the walking map, with the pros' open jumps on the maps JUMP_OPEN lists) to the mega health (the nearest by way where there are several), / 10, capped at 2; 0 where the map has none or no walking map (game_targets._routes) | seconds / 10 | 0 to 2 | map knowledge | yes |
| 1 | red armor: travel time | seconds of way from where he stands (his distance to the nearest walking point / 320, then along the walking map, with the pros' open jumps on the maps JUMP_OPEN lists) to the red armor (the nearest by way where there are several), / 10, capped at 2; 0 where the map has none or no walking map (game_targets._routes) | seconds / 10 | 0 to 2 | map knowledge | yes |
| 2 | rocket launcher: travel time | seconds of way from where he stands (his distance to the nearest walking point / 320, then along the walking map, with the pros' open jumps on the maps JUMP_OPEN lists) to the rocket launcher (the nearest by way where there are several), / 10, capped at 2; 0 where the map has none or no walking map (game_targets._routes) | seconds / 10 | 0 to 2 | map knowledge | yes |
| 3 | railgun: travel time | seconds of way from where he stands (his distance to the nearest walking point / 320, then along the walking map, with the pros' open jumps on the maps JUMP_OPEN lists) to the railgun (the nearest by way where there are several), / 10, capped at 2; 0 where the map has none or no walking map (game_targets._routes) | seconds / 10 | 0 to 2 | map knowledge | yes |
| 4 | lightning gun: travel time | seconds of way from where he stands (his distance to the nearest walking point / 320, then along the walking map, with the pros' open jumps on the maps JUMP_OPEN lists) to the lightning gun (the nearest by way where there are several), / 10, capped at 2; 0 where the map has none or no walking map (game_targets._routes) | seconds / 10 | 0 to 2 | map knowledge | yes |
| 5 | yellow armor: travel time | seconds of way from where he stands (his distance to the nearest walking point / 320, then along the walking map, with the pros' open jumps on the maps JUMP_OPEN lists) to the yellow armor (the nearest by way where there are several), / 10, capped at 2; 0 where the map has none or no walking map (game_targets._routes) | seconds / 10 | 0 to 2 | map knowledge | yes |
| 6 | second yellow armor: travel time | seconds of way from where he stands (his distance to the nearest walking point / 320, then along the walking map, with the pros' open jumps on the maps JUMP_OPEN lists) to the second yellow armor (the nearest by way where there are several), / 10, capped at 2; 0 where the map has none or no walking map (game_targets._routes) | seconds / 10 | 0 to 2 | map knowledge | yes |

### hearing

the enemy's footsteps and jumps he heard: when, from where Made by `_in_hearing`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | sound just heard | 1 when the nearest enemy sound he hears (game_senses.hear): a footstep (every 0.3 s while running over 150 units a second, not crouched), a jump or landing, or a shot (not the gauntlet) within 1,000 units, or the hum of an enemy's railgun or lightning gun within 500; PVS; footsteps shorter-ranged while he holds the lightning gun; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) is under 0.06 s old | flag | 0 or 1 | hearing |  |
| 1 | sound heard recently | exp(-2 x seconds since the nearest enemy sound he hears (game_senses.hear): a footstep (every 0.3 s while running over 150 units a second, not crouched), a jump or landing, or a shot (not the gauntlet) within 1,000 units, or the hum of an enemy's railgun or lightning gun within 500; PVS; footsteps shorter-ranged while he holds the lightning gun; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent)) | exp(-2 x seconds) | 0 to 1 | hearing |  |
| 2 | direction of the sound: sin | sine of the angle from his view now to where the nearest enemy sound he hears (game_senses.hear): a footstep (every 0.3 s while running over 150 units a second, not crouched), a jump or landing, or a shot (not the gauntlet) within 1,000 units, or the hum of an enemy's railgun or lightning gun within 500; PVS; footsteps shorter-ranged while he holds the lightning gun; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) came from (error sd 3 deg, more for muffled steps; a drifting error for a hum alone); for 3 s, else 0 | sine | -1 to 1 | hearing |  |
| 3 | direction of the sound: cos | cosine of the angle from his view now to where the nearest enemy sound he hears (game_senses.hear): a footstep (every 0.3 s while running over 150 units a second, not crouched), a jump or landing, or a shot (not the gauntlet) within 1,000 units, or the hum of an enemy's railgun or lightning gun within 500; PVS; footsteps shorter-ranged while he holds the lightning gun; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) came from (error sd 3 deg, more for muffled steps; a drifting error for a hum alone); for 3 s, else 0 | cosine | -1 to 1 | hearing |  |
| 4 | above or below | the last heard sound's height against him (error sd 15 units) / 200, clipped; for 3 s, else 0; as old as his reaction time | units / 200 | -1.5 to 1.5 | hearing |  |
| 5 | loudness | 1 - the last heard sound's distance (error sd 10%, more for muffled steps) / 1,000; for 3 s, else 0; as old as his reaction time | share | 0 to 1 | hearing |  |
| 6 | coming or going | always 0: the code stores a closing speed of zero for every sound (game_senses.hear: close = np.zeros) | units/s / 400 | 0 | hearing |  |
| 7 | railgun hum | 1 when the last sound he heard was the hum of an enemy holding the railgun within 500 units (PVS), under 0.5 s ago; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | hearing |  |
| 8 | lightning gun hum | 1 when the last sound he heard was the hum of an enemy holding the lightning gun within 500 units (PVS), under 0.5 s ago; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | hearing |  |

### hazards

lava or slime around him at eight bearings, two distances Made by `_in_hazards`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | lava or slime at 0 deg, 96 units | 1 when the floor under the point 96 units out at 0 deg from his facing (traced down up to 1,200 units from his height) is lava or slime (game_inputs._more) | flag | 0 or 1 | sight |  |
| 1 | lava or slime at 45 deg, 96 units | 1 when the floor under the point 96 units out at 45 deg from his facing (traced down up to 1,200 units from his height) is lava or slime (game_inputs._more) | flag | 0 or 1 | sight |  |
| 2 | lava or slime at 90 deg, 96 units | 1 when the floor under the point 96 units out at 90 deg from his facing (traced down up to 1,200 units from his height) is lava or slime (game_inputs._more) | flag | 0 or 1 | map knowledge |  |
| 3 | lava or slime at 135 deg, 96 units | 1 when the floor under the point 96 units out at 135 deg from his facing (traced down up to 1,200 units from his height) is lava or slime (game_inputs._more) | flag | 0 or 1 | map knowledge |  |
| 4 | lava or slime at 180 deg, 96 units | 1 when the floor under the point 96 units out at 180 deg from his facing (traced down up to 1,200 units from his height) is lava or slime (game_inputs._more) | flag | 0 or 1 | map knowledge |  |
| 5 | lava or slime at 225 deg, 96 units | 1 when the floor under the point 96 units out at 225 deg from his facing (traced down up to 1,200 units from his height) is lava or slime (game_inputs._more) | flag | 0 or 1 | map knowledge |  |
| 6 | lava or slime at 270 deg, 96 units | 1 when the floor under the point 96 units out at 270 deg from his facing (traced down up to 1,200 units from his height) is lava or slime (game_inputs._more) | flag | 0 or 1 | map knowledge |  |
| 7 | lava or slime at 315 deg, 96 units | 1 when the floor under the point 96 units out at 315 deg from his facing (traced down up to 1,200 units from his height) is lava or slime (game_inputs._more) | flag | 0 or 1 | sight |  |
| 8 | lava or slime at 0 deg, 224 units | 1 when the floor under the point 224 units out at 0 deg from his facing (traced down up to 1,200 units from his height) is lava or slime (game_inputs._more) | flag | 0 or 1 | sight |  |
| 9 | lava or slime at 45 deg, 224 units | 1 when the floor under the point 224 units out at 45 deg from his facing (traced down up to 1,200 units from his height) is lava or slime (game_inputs._more) | flag | 0 or 1 | sight |  |
| 10 | lava or slime at 90 deg, 224 units | 1 when the floor under the point 224 units out at 90 deg from his facing (traced down up to 1,200 units from his height) is lava or slime (game_inputs._more) | flag | 0 or 1 | map knowledge |  |
| 11 | lava or slime at 135 deg, 224 units | 1 when the floor under the point 224 units out at 135 deg from his facing (traced down up to 1,200 units from his height) is lava or slime (game_inputs._more) | flag | 0 or 1 | map knowledge |  |
| 12 | lava or slime at 180 deg, 224 units | 1 when the floor under the point 224 units out at 180 deg from his facing (traced down up to 1,200 units from his height) is lava or slime (game_inputs._more) | flag | 0 or 1 | map knowledge |  |
| 13 | lava or slime at 225 deg, 224 units | 1 when the floor under the point 224 units out at 225 deg from his facing (traced down up to 1,200 units from his height) is lava or slime (game_inputs._more) | flag | 0 or 1 | map knowledge |  |
| 14 | lava or slime at 270 deg, 224 units | 1 when the floor under the point 224 units out at 270 deg from his facing (traced down up to 1,200 units from his height) is lava or slime (game_inputs._more) | flag | 0 or 1 | map knowledge |  |
| 15 | lava or slime at 315 deg, 224 units | 1 when the floor under the point 224 units out at 315 deg from his facing (traced down up to 1,200 units from his height) is lava or slime (game_inputs._more) | flag | 0 or 1 | sight |  |

### intention

the goal he chose: which, the way there, how long he has been on it Made by `_in_intention`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | chosen way: travel time | seconds of way from where he stands to his target, / 10, capped at 2: the item of his intention (the nearest by way of its kind), a holding place (the pros'), or with the enemy as intention the item or holding place nearest in seconds to where he believes the enemy is; along the walking map with the pros' open jumps (JUMP_OPEN); 0 with no target or way (game_targets._intent, _trip_goal) | seconds / 10 | 0 to 2 | map knowledge | yes |
| 1 | chosen way: next step forward | the next walking point on that way (or, while on the ground, the jump pad's plate or teleporter's entrance it passes through), forward component from his origin, turned to his facing, / 200, clipped; 0 with no target | 1/200 of units | -1 to 1 | map knowledge | yes |
| 2 | chosen way: next step left | the next walking point on that way (or, while on the ground, the jump pad's plate or teleporter's entrance it passes through), left component from his origin, turned to his facing, / 200, clipped; 0 with no target | 1/200 of units | -1 to 1 | map knowledge | yes |
| 3 | chosen way: next step up | the next walking point on that way (or, while on the ground, the jump pad's plate or teleporter's entrance it passes through), up component from his origin, turned to his facing, / 200, clipped; 0 with no target | 1/200 of units | -1 to 1 | map knowledge | yes |
| 4 | chosen item is up | 1 when his item belief has the item of his target there (never known taken, seen there, or its respawn time passed since he knew it taken); 0 with no item target (none, the enemy, a holding place) | flag | 0 or 1 | memory |  |
| 5 | chosen item comes back in | seconds until the item of his target is back by his item belief (respawn time less the seconds since he knew it taken) / 30, capped at 2; 0 with no item target | seconds / 30 | 0 to 2 | memory |  |
| 6 | going for none | 1 when his intention (his own choice, as it stands) is nothing; 0 also when it is the enemy or a holding place | flag | 0 or 1 | own state |  |
| 7 | going for the mega health | 1 when his intention (his own choice, as it stands) is the mega health | flag | 0 or 1 | own state |  |
| 8 | going for the red armor | 1 when his intention (his own choice, as it stands) is the red armor | flag | 0 or 1 | own state |  |
| 9 | going for the rocket launcher | 1 when his intention (his own choice, as it stands) is the rocket launcher | flag | 0 or 1 | own state |  |
| 10 | going for the railgun | 1 when his intention (his own choice, as it stands) is the railgun | flag | 0 or 1 | own state |  |
| 11 | going for the lightning gun | 1 when his intention (his own choice, as it stands) is the lightning gun | flag | 0 or 1 | own state |  |
| 12 | seconds since chosen | seconds since his intention was last set (intent_t) / 10, capped at 2 | seconds / 10 | 0 to 2 | own state |  |
| 13 | going for the yellow armor | 1 when his intention (his own choice, as it stands) is the yellow armor | flag | 0 or 1 | own state |  |
| 14 | going for the second yellow armor | 1 when his intention (his own choice, as it stands) is the second yellow armor | flag | 0 or 1 | own state |  |
| 15 | his intention is the enemy | 1 when his intention is the enemy (game_inputs_belief._v15: intent == EN_INTENT) | flag | 0 or 1 | own state |  |

### map reader

the map reader's numbers for the cell he stands in Made by `_in_map_reader`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | his own cell: reading 0 | number 0 of the 16 the map reader's table holds for the 64-unit cell (two height layers) his origin lies in; 0 where the map has no table (game_targets._intent, _cell) | the table's number | about -2 to 2 (from the file; not read) | map knowledge |  |
| 1 | his own cell: reading 1 | number 1 of the 16 the map reader's table holds for the 64-unit cell (two height layers) his origin lies in; 0 where the map has no table (game_targets._intent, _cell) | the table's number | about -2 to 2 (from the file; not read) | map knowledge |  |
| 2 | his own cell: reading 2 | number 2 of the 16 the map reader's table holds for the 64-unit cell (two height layers) his origin lies in; 0 where the map has no table (game_targets._intent, _cell) | the table's number | about -2 to 2 (from the file; not read) | map knowledge |  |
| 3 | his own cell: reading 3 | number 3 of the 16 the map reader's table holds for the 64-unit cell (two height layers) his origin lies in; 0 where the map has no table (game_targets._intent, _cell) | the table's number | about -2 to 2 (from the file; not read) | map knowledge |  |
| 4 | his own cell: reading 4 | number 4 of the 16 the map reader's table holds for the 64-unit cell (two height layers) his origin lies in; 0 where the map has no table (game_targets._intent, _cell) | the table's number | about -2 to 2 (from the file; not read) | map knowledge |  |
| 5 | his own cell: reading 5 | number 5 of the 16 the map reader's table holds for the 64-unit cell (two height layers) his origin lies in; 0 where the map has no table (game_targets._intent, _cell) | the table's number | about -2 to 2 (from the file; not read) | map knowledge |  |
| 6 | his own cell: reading 6 | number 6 of the 16 the map reader's table holds for the 64-unit cell (two height layers) his origin lies in; 0 where the map has no table (game_targets._intent, _cell) | the table's number | about -2 to 2 (from the file; not read) | map knowledge |  |
| 7 | his own cell: reading 7 | number 7 of the 16 the map reader's table holds for the 64-unit cell (two height layers) his origin lies in; 0 where the map has no table (game_targets._intent, _cell) | the table's number | about -2 to 2 (from the file; not read) | map knowledge |  |
| 8 | his own cell: reading 8 | number 8 of the 16 the map reader's table holds for the 64-unit cell (two height layers) his origin lies in; 0 where the map has no table (game_targets._intent, _cell) | the table's number | about -2 to 2 (from the file; not read) | map knowledge |  |
| 9 | his own cell: reading 9 | number 9 of the 16 the map reader's table holds for the 64-unit cell (two height layers) his origin lies in; 0 where the map has no table (game_targets._intent, _cell) | the table's number | about -2 to 2 (from the file; not read) | map knowledge |  |
| 10 | his own cell: reading 10 | number 10 of the 16 the map reader's table holds for the 64-unit cell (two height layers) his origin lies in; 0 where the map has no table (game_targets._intent, _cell) | the table's number | about -2 to 2 (from the file; not read) | map knowledge |  |
| 11 | his own cell: reading 11 | number 11 of the 16 the map reader's table holds for the 64-unit cell (two height layers) his origin lies in; 0 where the map has no table (game_targets._intent, _cell) | the table's number | about -2 to 2 (from the file; not read) | map knowledge |  |
| 12 | his own cell: reading 12 | number 12 of the 16 the map reader's table holds for the 64-unit cell (two height layers) his origin lies in; 0 where the map has no table (game_targets._intent, _cell) | the table's number | about -2 to 2 (from the file; not read) | map knowledge |  |
| 13 | his own cell: reading 13 | number 13 of the 16 the map reader's table holds for the 64-unit cell (two height layers) his origin lies in; 0 where the map has no table (game_targets._intent, _cell) | the table's number | about -2 to 2 (from the file; not read) | map knowledge |  |
| 14 | his own cell: reading 14 | number 14 of the 16 the map reader's table holds for the 64-unit cell (two height layers) his origin lies in; 0 where the map has no table (game_targets._intent, _cell) | the table's number | about -2 to 2 (from the file; not read) | map knowledge |  |
| 15 | his own cell: reading 15 | number 15 of the 16 the map reader's table holds for the 64-unit cell (two height layers) his origin lies in; 0 where the map has no table (game_targets._intent, _cell) | the table's number | about -2 to 2 (from the file; not read) | map knowledge |  |
| 16 | the enemy's last known cell: reading 0 | number 0 of the map reader's 16 for the cell of the enemy's last known place (seen or heard); 0 after 5 s without news of him | the table's number | about -2 to 2 (from the file; not read) | memory |  |
| 17 | the enemy's last known cell: reading 1 | number 1 of the map reader's 16 for the cell of the enemy's last known place (seen or heard); 0 after 5 s without news of him | the table's number | about -2 to 2 (from the file; not read) | memory |  |
| 18 | the enemy's last known cell: reading 2 | number 2 of the map reader's 16 for the cell of the enemy's last known place (seen or heard); 0 after 5 s without news of him | the table's number | about -2 to 2 (from the file; not read) | memory |  |
| 19 | the enemy's last known cell: reading 3 | number 3 of the map reader's 16 for the cell of the enemy's last known place (seen or heard); 0 after 5 s without news of him | the table's number | about -2 to 2 (from the file; not read) | memory |  |
| 20 | the enemy's last known cell: reading 4 | number 4 of the map reader's 16 for the cell of the enemy's last known place (seen or heard); 0 after 5 s without news of him | the table's number | about -2 to 2 (from the file; not read) | memory |  |
| 21 | the enemy's last known cell: reading 5 | number 5 of the map reader's 16 for the cell of the enemy's last known place (seen or heard); 0 after 5 s without news of him | the table's number | about -2 to 2 (from the file; not read) | memory |  |
| 22 | the enemy's last known cell: reading 6 | number 6 of the map reader's 16 for the cell of the enemy's last known place (seen or heard); 0 after 5 s without news of him | the table's number | about -2 to 2 (from the file; not read) | memory |  |
| 23 | the enemy's last known cell: reading 7 | number 7 of the map reader's 16 for the cell of the enemy's last known place (seen or heard); 0 after 5 s without news of him | the table's number | about -2 to 2 (from the file; not read) | memory |  |
| 24 | the enemy's last known cell: reading 8 | number 8 of the map reader's 16 for the cell of the enemy's last known place (seen or heard); 0 after 5 s without news of him | the table's number | about -2 to 2 (from the file; not read) | memory |  |
| 25 | the enemy's last known cell: reading 9 | number 9 of the map reader's 16 for the cell of the enemy's last known place (seen or heard); 0 after 5 s without news of him | the table's number | about -2 to 2 (from the file; not read) | memory |  |
| 26 | the enemy's last known cell: reading 10 | number 10 of the map reader's 16 for the cell of the enemy's last known place (seen or heard); 0 after 5 s without news of him | the table's number | about -2 to 2 (from the file; not read) | memory |  |
| 27 | the enemy's last known cell: reading 11 | number 11 of the map reader's 16 for the cell of the enemy's last known place (seen or heard); 0 after 5 s without news of him | the table's number | about -2 to 2 (from the file; not read) | memory |  |
| 28 | the enemy's last known cell: reading 12 | number 12 of the map reader's 16 for the cell of the enemy's last known place (seen or heard); 0 after 5 s without news of him | the table's number | about -2 to 2 (from the file; not read) | memory |  |
| 29 | the enemy's last known cell: reading 13 | number 13 of the map reader's 16 for the cell of the enemy's last known place (seen or heard); 0 after 5 s without news of him | the table's number | about -2 to 2 (from the file; not read) | memory |  |
| 30 | the enemy's last known cell: reading 14 | number 14 of the map reader's 16 for the cell of the enemy's last known place (seen or heard); 0 after 5 s without news of him | the table's number | about -2 to 2 (from the file; not read) | memory |  |
| 31 | the enemy's last known cell: reading 15 | number 15 of the map reader's 16 for the cell of the enemy's last known place (seen or heard); 0 after 5 s without news of him | the table's number | about -2 to 2 (from the file; not read) | memory |  |

### dropped weapon

the nearest weapon a dead player left that he can see Made by `_in_dropped_weapon`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | nearest dropped weapon in view: forward | the nearest weapon a dead player left (it lies 30 s) that he sees: inside his 55 deg view cone, within 1,500 units, a clear line (game_weapons._drops): its place, forward component from his origin, turned to his facing, clipped; 0 with none | thousands of units | -1.6 to 1.6 (clipped at 3) | sight |  |
| 1 | nearest dropped weapon in view: left | the nearest weapon a dead player left (it lies 30 s) that he sees: inside his 55 deg view cone, within 1,500 units, a clear line (game_weapons._drops): its place, left component from his origin, turned to his facing, clipped; 0 with none | thousands of units | -1.6 to 1.6 (clipped at 3) | sight |  |
| 2 | nearest dropped weapon in view: up | the nearest weapon a dead player left (it lies 30 s) that he sees: inside his 55 deg view cone, within 1,500 units, a clear line (game_weapons._drops): its place, up component from his origin, turned to his facing, clipped; 0 with none | thousands of units | -1.6 to 1.6 (clipped at 3) | sight |  |
| 3 | a dropped weapon is in view | 1 when there is the nearest weapon a dead player left (it lies 30 s) that he sees: inside his 55 deg view cone, within 1,500 units, a clear line (game_weapons._drops) | flag | 0 or 1 | sight |  |
| 4 | the dropped weapon is a rocket launcher | 1 when the nearest weapon a dead player left (it lies 30 s) that he sees: inside his 55 deg view cone, within 1,500 units, a clear line (game_weapons._drops) is a rocket launcher (none of the three: another weapon) | flag | 0 or 1 | sight |  |
| 5 | the dropped weapon is a lightning gun | 1 when the nearest weapon a dead player left (it lies 30 s) that he sees: inside his 55 deg view cone, within 1,500 units, a clear line (game_weapons._drops) is a lightning gun (none of the three: another weapon) | flag | 0 or 1 | sight |  |
| 6 | the dropped weapon is a railgun | 1 when the nearest weapon a dead player left (it lies 30 s) that he sees: inside his 55 deg view cone, within 1,500 units, a clear line (game_weapons._drops) is a railgun (none of the three: another weapon) | flag | 0 or 1 | sight |  |
| 7 | the dropped weapon's time left | the share of its 30 s that the nearest weapon a dead player left (it lies 30 s) that he sees: inside his 55 deg view cone, within 1,500 units, a clear line (game_weapons._drops) has left, only when he knew of the death that left it (he was the killer or the victim, saw it, or heard it within 1,200 units, PVS); else 0 | share | 0 to 1 | memory |  |

### his movement

his own speed and its direction for strafe jumping Made by `_in_his_movement`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | his speed over the ground | his horizontal speed / 400, capped at 3 | 1/400 of units per second | 0 to 3 | own state |  |
| 1 | the way he moves against his view: sin | sine of the angle from his view's yaw to his horizontal velocity (left +); 0 under 50 units a second | sine | -1 to 1 | own state |  |
| 2 | the way he moves against his view: cos | cosine of the angle from his view's yaw to his horizontal velocity (left +); 0 under 50 units a second | cosine | -1 to 1 | own state |  |
| 3 | speed gained in the last 100 ms | his horizontal speed now less his speed 4 frames (100 ms) before the frame, / 100, clipped | 1/100 of units per second | -1 to 1 | own state |  |

### lead

where a rocket or plasma ball fired now would meet the enemy he sees Made by `_in_lead`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | meeting point: crosshair error left-right, coarse | degrees from his crosshair to that meeting point, left-right (+ left), / 30, clipped; with the rocket launcher or plasma gun in his hand and the enemy noticed in view: where a rocket (1,000 u/s) or plasma ball (2,000 u/s) fired now meets the enemy, from the enemy's seen place moved on by his velocity (100 ms old) over one reaction time and the flight (falling if in the air, never through the floor), plus his sight error's offset; 0 otherwise (game_inputs_belief._v14) | degrees / 30 | -1 to 1 | sight |  |
| 1 | meeting point: crosshair error left-right, fine | degrees from his crosshair to that meeting point, left-right (+ left), / 2, clipped; with the rocket launcher or plasma gun in his hand and the enemy noticed in view: where a rocket (1,000 u/s) or plasma ball (2,000 u/s) fired now meets the enemy, from the enemy's seen place moved on by his velocity (100 ms old) over one reaction time and the flight (falling if in the air, never through the floor), plus his sight error's offset; 0 otherwise (game_inputs_belief._v14) | degrees / 2 | -1 to 1 | sight |  |
| 2 | meeting point: crosshair error up-down, coarse | degrees from his crosshair to that meeting point, up-down (+ below), / 15, clipped; with the rocket launcher or plasma gun in his hand and the enemy noticed in view: where a rocket (1,000 u/s) or plasma ball (2,000 u/s) fired now meets the enemy, from the enemy's seen place moved on by his velocity (100 ms old) over one reaction time and the flight (falling if in the air, never through the floor), plus his sight error's offset; 0 otherwise (game_inputs_belief._v14) | degrees / 15 | -1 to 1 | sight |  |
| 3 | meeting point: crosshair error up-down, fine | degrees from his crosshair to that meeting point, up-down (+ below), / 2, clipped; with the rocket launcher or plasma gun in his hand and the enemy noticed in view: where a rocket (1,000 u/s) or plasma ball (2,000 u/s) fired now meets the enemy, from the enemy's seen place moved on by his velocity (100 ms old) over one reaction time and the flight (falling if in the air, never through the floor), plus his sight error's offset; 0 otherwise (game_inputs_belief._v14) | degrees / 2 | -1 to 1 | sight |  |
| 4 | the shot's flight time | the shot's flight time to the meeting point / 1.5, clipped; with the rocket launcher or plasma gun in his hand and the enemy noticed in view: where a rocket (1,000 u/s) or plasma ball (2,000 u/s) fired now meets the enemy, from the enemy's seen place moved on by his velocity (100 ms old) over one reaction time and the flight (falling if in the air, never through the floor), plus his sight error's offset; 0 otherwise (game_inputs_belief._v14) | seconds / 1.5 | 0 to 2 | sight |  |
| 5 | the floor under the meeting point lies below it by | degrees between the meeting point and the floor under it as seen from his eyes / 15, clipped (1 with no floor within 1,024 units); with the rocket launcher or plasma gun in his hand and the enemy noticed in view: where a rocket (1,000 u/s) or plasma ball (2,000 u/s) fired now meets the enemy, from the enemy's seen place moved on by his velocity (100 ms old) over one reaction time and the flight (falling if in the air, never through the floor), plus his sight error's offset; 0 otherwise (game_inputs_belief._v14) | degrees / 15 | 0 to 1 | sight |  |

### jump ahead (the teacher's only)

the next jump on his way in a jump run (the pros' jumps) Made by `_in_jump_ahead`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | a jump is ahead on his way | 1 when there is the first of the pros' jumps (sim/pro_gaps; open on the JUMP_OPEN maps, or a jump run's) on his way to his target within 1,500 units of way; only for seats whose ways include such jumps; 0 without one or without a target (game_inputs_belief._v15, jump_links.inputs) | flag | 0 or 1 | map knowledge | yes |
| 1 | the speed the jump needs | the speed that jump needs / 600; the first of the pros' jumps (sim/pro_gaps; open on the JUMP_OPEN maps, or a jump run's) on his way to his target within 1,500 units of way; only for seats whose ways include such jumps; 0 without one or without a target (game_inputs_belief._v15, jump_links.inputs) | 1/600 of units per second | 0 to about 1.5 | map knowledge | yes |
| 2 | the way to the jump's take-off | units of way to its take-off (plus his distance to his walking point) / 1,000, capped at 1.5; the first of the pros' jumps (sim/pro_gaps; open on the JUMP_OPEN maps, or a jump run's) on his way to his target within 1,500 units of way; only for seats whose ways include such jumps; 0 without one or without a target (game_inputs_belief._v15, jump_links.inputs) | thousands of units | 0 to 1.5 | map knowledge | yes |
| 3 | the jump's length | the jump's length / 600; the first of the pros' jumps (sim/pro_gaps; open on the JUMP_OPEN maps, or a jump run's) on his way to his target within 1,500 units of way; only for seats whose ways include such jumps; 0 without one or without a target (game_inputs_belief._v15, jump_links.inputs) | 1/600 of units | 0 to about 2 | map knowledge | yes |
| 4 | the jump's rise | the jump's rise / 100, clipped; the first of the pros' jumps (sim/pro_gaps; open on the JUMP_OPEN maps, or a jump run's) on his way to his target within 1,500 units of way; only for seats whose ways include such jumps; 0 without one or without a target (game_inputs_belief._v15, jump_links.inputs) | 1/100 of units | -3 to 1 | map knowledge | yes |

### grenade arc

with the grenade launcher: how far his view is from the arc that lands a grenade on the believed enemy Made by `_in_grenade_arc`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | grenade arc: view error left-right, coarse | degrees from his view to that view, left-right (+ left), / 30, clipped; with the grenade launcher in his hand, alive, the enemy noticed in view or last noticed or heard under 3 s ago, and a low arc that reaches: the view that lands a grenade (700 u/s, gravity 800, the game's 0.2 loft) at the feet of the enemy's known place; 0 otherwise (game_inputs_belief._v15) | degrees / 30 | -1 to 1 | sight |  |
| 1 | grenade arc: view error left-right, fine | degrees from his view to that view, left-right (+ left), / 2, clipped; with the grenade launcher in his hand, alive, the enemy noticed in view or last noticed or heard under 3 s ago, and a low arc that reaches: the view that lands a grenade (700 u/s, gravity 800, the game's 0.2 loft) at the feet of the enemy's known place; 0 otherwise (game_inputs_belief._v15) | degrees / 2 | -1 to 1 | sight |  |
| 2 | grenade arc: view error up-down, coarse | degrees from his view to that view, up-down (+ below), / 15, clipped; with the grenade launcher in his hand, alive, the enemy noticed in view or last noticed or heard under 3 s ago, and a low arc that reaches: the view that lands a grenade (700 u/s, gravity 800, the game's 0.2 loft) at the feet of the enemy's known place; 0 otherwise (game_inputs_belief._v15) | degrees / 15 | -1 to 1 | sight |  |
| 3 | grenade arc: view error up-down, fine | degrees from his view to that view, up-down (+ below), / 2, clipped; with the grenade launcher in his hand, alive, the enemy noticed in view or last noticed or heard under 3 s ago, and a low arc that reaches: the view that lands a grenade (700 u/s, gravity 800, the game's 0.2 loft) at the feet of the enemy's known place; 0 otherwise (game_inputs_belief._v15) | degrees / 2 | -1 to 1 | sight |  |
| 4 | the grenade's flight time | its flight time / 1.5, clipped; with the grenade launcher in his hand, alive, the enemy noticed in view or last noticed or heard under 3 s ago, and a low arc that reaches: the view that lands a grenade (700 u/s, gravity 800, the game's 0.2 loft) at the feet of the enemy's known place; 0 otherwise (game_inputs_belief._v15) | seconds / 1.5 | 0 to 2 | sight |  |
| 5 | the grenade reaches | 1 when the low arc reaches; with the grenade launcher in his hand, alive, the enemy noticed in view or last noticed or heard under 3 s ago, and a low arc that reaches: the view that lands a grenade (700 u/s, gravity 800, the game's 0.2 loft) at the feet of the enemy's known place; 0 otherwise (game_inputs_belief._v15) | flag | 0 or 1 | sight |  |

### game left and his noise

the share of the round or game left, the noise he made Made by `_in_game_left_and_his_noise`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | share of the time left | the share of the round's length still to play (in a whole game: of its 600 s; on a server: of its time limit) (game_inputs_belief._v02) | share | 0 to 1 | own state |  |
| 1 | how loud he has been | a fading count of his own noise over about the last 3 s: a frame of running steps (over 150 u/s, on the ground, not crouched) adds 1/120, a shot (not the gauntlet), a jump or a landing 8/120; capped at 1 (game_senses.note_noise) | share | 0 to 1 | own state |  |
| 2 | made a noise near a believed enemy | 1 when in the last second he made a noise (steps, shot, jump, landing) while he believed an enemy within 1,000 units (noticed or heard in the last 3 s by the reaction-delayed clock) | flag | 0 or 1 | memory |  |

### his place on the map

his height among the map's standing places, the pros' numbers for his cell, the pros' blind-shot places in clear line Made by `_in_his_place_on_the_map`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | height among the map's standing places | the share of the walking map's points that lie below his origin's height | share | 0 (lowest) to 1 (highest) | map knowledge |  |
| 1 | pros in this cell: outcome over expected | frags less deaths in the 10 s after a pro's sighting from this cell, less what stack and weapons would give anywhere, / 0.3, clipped; for the cell of the pros' table (sim/pro_places/<map>_cells.json) his origin lies in; 0 outside the table or where the file has no number for the cell | outcome / 0.3 | -1 to 1 | map knowledge | yes |
| 2 | pros in this cell: sightings | log(1 + the pros' sightings in this cell) / log(1 + the map's busiest cell's); for the cell of the pros' table (sim/pro_places/<map>_cells.json) his origin lies in; 0 outside the table or where the file has no number for the cell | share of log count | 0 to 1 | map knowledge | yes |
| 3 | pros in this cell: rockets in hand | the pros' share (per cent / 100) of rockets in hand here; for the cell of the pros' table (sim/pro_places/<map>_cells.json) his origin lies in; 0 outside the table or where the file has no number for the cell | share | 0 to 1 | map knowledge | yes |
| 4 | pros in this cell: rail in hand | the pros' share (per cent / 100) of rail in hand here; for the cell of the pros' table (sim/pro_places/<map>_cells.json) his origin lies in; 0 outside the table or where the file has no number for the cell | share | 0 to 1 | map knowledge | yes |
| 5 | pros in this cell: lightning in hand | the pros' share (per cent / 100) of lightning in hand here; for the cell of the pros' table (sim/pro_places/<map>_cells.json) his origin lies in; 0 outside the table or where the file has no number for the cell | share | 0 to 1 | map knowledge | yes |
| 6 | pros in this cell: push share | the pros' push share (per cent) / 50, capped at 1; for the cell of the pros' table (sim/pro_places/<map>_cells.json) his origin lies in; 0 outside the table or where the file has no number for the cell | per cent / 50 | 0 to 1 | map knowledge | yes |
| 7 | this cell has numbers | 1 when his cell has a row in the pros' table; for the cell of the pros' table (sim/pro_places/<map>_cells.json) his origin lies in; 0 outside the table or where the file has no number for the cell | flag | 0 or 1 | map knowledge | yes |
| 8 | blind-shot places with a clear line | how many of the eight blind-shot places nearest him (the pros' places, sim/pro_places/<map>.json) had a clear line from his eyes at his last look (every 8th frame, whichever way he faces), / 8 | count / 8 | 0 to 1 | map knowledge | yes |

### what he knows of the enemy

where he believes the enemy is and how old that is, where he last heard him, damage dealt, his life, pickups and weapons seen Made by `_in_what_he_knows_of_the_enemy`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | seconds since he last heard him | seconds since he last heard the enemy (footsteps, jumps, landings, shots, a weapon's hum, pickups, teleports), / 20, capped at 1 (1: not since the round's start or the enemy's last death); as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | seconds / 20 | 0 to 1 | hearing |  |
| 1 | where he last heard him: forward | the place the last sound of the enemy put him at (from its direction, height and loudness, with their errors), forward component from his origin, turned to his facing now, / 1,500, clipped; 0 if never; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | 1/1500 of units | -2 to 2 | hearing |  |
| 2 | where he last heard him: left | the place the last sound of the enemy put him at (from its direction, height and loudness, with their errors), left component from his origin, turned to his facing now, / 1,500, clipped; 0 if never; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | 1/1500 of units | -2 to 2 | hearing |  |
| 3 | where he last heard him: up | the place the last sound of the enemy put him at (from its direction, height and loudness, with their errors), up component from his origin, turned to his facing now, / 1,500, clipped; 0 if never; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | 1/1500 of units | -2 to 2 | hearing |  |
| 4 | how far he can have got since | 400 units for every second since he last noticed or heard the enemy, / 3,000, capped at 1; 1 when nothing is believed | units / 3000 | 0 to 1 | memory |  |
| 5 | damage he dealt since the enemy's spawn, own splash included (second copy) | the same number as the enemy group's damage input (position 218): points he dealt since the enemy last spawned, his own splash on himself included, / 200, capped at 2; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | points / 200 | 0 to 2 | memory |  |
| 6 | seconds since his life began | seconds since the enemy's last death (with none, since the round began) / 60, capped at 1; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | seconds / 60 | 0 to 1 | memory |  |
| 7 | his last death is known | 1 once the enemy has died this round; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | memory |  |
| 8 | times he took the mega health this life | how many times he noticed (in view) or heard (heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun)) the enemy take the mega health since the enemy's last spawn, / 2, capped at 1; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | count / 2 | 0 to 1 | memory |  |
| 9 | times he took the red armor this life | how many times he noticed (in view) or heard (heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun)) the enemy take the red armor since the enemy's last spawn, / 2, capped at 1; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | count / 2 | 0 to 1 | memory |  |
| 10 | times he took a yellow or green armor this life | how many times he noticed (in view) or heard (heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun)) the enemy take a yellow or green armor since the enemy's last spawn, / 2, capped at 1; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | count / 2 | 0 to 1 | memory |  |
| 11 | seen with rockets this life | 1 when he has noticed the enemy holding the rocket launcher since the enemy's last spawn (the same flag as the memory group's); as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | memory |  |
| 12 | seen with rail this life | 1 when he has noticed the enemy holding the railgun since the enemy's last spawn (the same flag as the memory group's); as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | memory |  |
| 13 | seen with lightning this life | 1 when he has noticed the enemy holding the lightning gun since the enemy's last spawn (the same flag as the memory group's); as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | memory |  |
| 14 | a place is believed | 1 when he believes a place for the enemy: under 20 s since he last noticed or heard him (a clock read his reaction time plus a frame late, 125 ms), not across a round's start or the enemy's death (game_inputs_belief._v02) | flag | 0 or 1 | memory |  |
| 15 | believed place: forward | the believed place: the enemy's last known place (exact when seen, a reaction time old; the sound's place when heard) plus his last read velocity times up to 1 s, forward component from his origin, turned to his facing, / 1,500, clipped; 0 with nothing believed | 1/1500 of units | -2 to 2 | memory |  |
| 16 | believed place: left | the believed place: the enemy's last known place (exact when seen, a reaction time old; the sound's place when heard) plus his last read velocity times up to 1 s, left component from his origin, turned to his facing, / 1,500, clipped; 0 with nothing believed | 1/1500 of units | -2 to 2 | memory |  |
| 17 | believed place: up | the believed place: the enemy's last known place (exact when seen, a reaction time old; the sound's place when heard) plus his last read velocity times up to 1 s, up component from his origin, turned to his facing, / 1,500, clipped; 0 with nothing believed | 1/1500 of units | -2 to 2 | memory |  |

### since he took each item

the seconds since he last took the nearest item of each slot Made by `_in_since_he_took_each_item`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | since he took: nearest mega health | seconds since he himself last took the mega health (the one of its kind nearest him by straight distance), / 40, capped at 1; 1 when not this round or the map has none (game_inputs_belief._v02) | seconds / 40 | 0 to 1 | memory |  |
| 1 | since he took: nearest red armor | seconds since he himself last took the red armor (the one of its kind nearest him by straight distance), / 40, capped at 1; 1 when not this round or the map has none (game_inputs_belief._v02) | seconds / 40 | 0 to 1 | memory |  |
| 2 | since he took: nearest rocket launcher | seconds since he himself last took the rocket launcher (the one of its kind nearest him by straight distance), / 40, capped at 1; 1 when not this round or the map has none (game_inputs_belief._v02) | seconds / 40 | 0 to 1 | memory |  |
| 3 | since he took: nearest railgun | seconds since he himself last took the railgun (the one of its kind nearest him by straight distance), / 40, capped at 1; 1 when not this round or the map has none (game_inputs_belief._v02) | seconds / 40 | 0 to 1 | memory |  |
| 4 | since he took: nearest lightning gun | seconds since he himself last took the lightning gun (the one of its kind nearest him by straight distance), / 40, capped at 1; 1 when not this round or the map has none (game_inputs_belief._v02) | seconds / 40 | 0 to 1 | memory |  |
| 5 | since he took: nearest shotgun | seconds since he himself last took the shotgun (the one of its kind nearest him by straight distance), / 40, capped at 1; 1 when not this round or the map has none (game_inputs_belief._v02) | seconds / 40 | 0 to 1 | memory |  |
| 6 | since he took: nearest grenade launcher | seconds since he himself last took the grenade launcher (the one of its kind nearest him by straight distance), / 40, capped at 1; 1 when not this round or the map has none (game_inputs_belief._v02) | seconds / 40 | 0 to 1 | memory |  |
| 7 | since he took: nearest plasma gun | seconds since he himself last took the plasma gun (the one of its kind nearest him by straight distance), / 40, capped at 1; 1 when not this round or the map has none (game_inputs_belief._v02) | seconds / 40 | 0 to 1 | memory |  |
| 8 | since he took: nearest heavy machine gun | seconds since he himself last took the heavy machine gun (the one of its kind nearest him by straight distance), / 40, capped at 1; 1 when not this round or the map has none (game_inputs_belief._v02) | seconds / 40 | 0 to 1 | memory |  |
| 9 | since he took: nearest health (25 or 50) | seconds since he himself last took the health (25 or 50) (the one of its kind nearest him by straight distance), / 40, capped at 1; 1 when not this round or the map has none (game_inputs_belief._v02) | seconds / 40 | 0 to 1 | memory |  |
| 10 | since he took: second nearest health | seconds since he himself last took the second nearest health (the one of its kind nearest him by straight distance), / 40, capped at 1; 1 when not this round or the map has none (game_inputs_belief._v02) | seconds / 40 | 0 to 1 | memory |  |
| 11 | since he took: nearest health bubble or armor shard | seconds since he himself last took the health bubble or armor shard (the one of its kind nearest him by straight distance), / 40, capped at 1; 1 when not this round or the map has none (game_inputs_belief._v02) | seconds / 40 | 0 to 1 | memory |  |
| 12 | since he took: second nearest bubble or shard | seconds since he himself last took the second nearest bubble or shard (the one of its kind nearest him by straight distance), / 40, capped at 1; 1 when not this round or the map has none (game_inputs_belief._v02) | seconds / 40 | 0 to 1 | memory |  |

### blind-shot places (the teacher's only)

the pros' places of blind shots nearest him: where, how far, in clear line, the pros' numbers Made by `_in_blind_shot_places`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | place 1: forward | its place, forward from his origin, turned to his facing, / 1,500, clipped; the nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 1 | place 1: left | its place, left from his origin, turned to his facing, / 1,500, clipped; the nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 2 | place 1: up | its place, up from his origin, / 1,500, clipped; the nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 3 | place 1: distance | its straight distance / 2,000, capped at 1.5; the nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | units / 2000 | 0 to 1.5 | map knowledge | yes |
| 4 | place 1: clear line | 1 when the line from his eyes to it (8 units up) was clear at his last look (every 8th frame, whichever way he faces); the nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | flag | 0 or 1 | map knowledge | yes |
| 5 | place 1: share of the pros' blind shots | its share of the map's blind shots, per cent / 15, capped at 1; the nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | per cent / 15 | 0 to 1 | map knowledge | yes |
| 6 | place 1: pros meet the enemy there | the share of the pros' shots at it after which the enemy came into view near it within 2 s; the nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | share | 0 to 1 | map knowledge | yes |
| 7 | place 1: pros hit the enemy there | the share of the pros' shots at it that hit; the nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | share | 0 to 1 | map knowledge | yes |
| 8 | place 1: outcome over expected standing there | the pros' outcome over expected standing within 128 units of it / 0.3, clipped; the nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | outcome / 0.3 | -1 to 1 | map knowledge | yes |
| 9 | place 2: forward | its place, forward from his origin, turned to his facing, / 1,500, clipped; the second nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 10 | place 2: left | its place, left from his origin, turned to his facing, / 1,500, clipped; the second nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 11 | place 2: up | its place, up from his origin, / 1,500, clipped; the second nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 12 | place 2: distance | its straight distance / 2,000, capped at 1.5; the second nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | units / 2000 | 0 to 1.5 | map knowledge | yes |
| 13 | place 2: clear line | 1 when the line from his eyes to it (8 units up) was clear at his last look (every 8th frame, whichever way he faces); the second nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | flag | 0 or 1 | map knowledge | yes |
| 14 | place 2: share of the pros' blind shots | its share of the map's blind shots, per cent / 15, capped at 1; the second nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | per cent / 15 | 0 to 1 | map knowledge | yes |
| 15 | place 2: pros meet the enemy there | the share of the pros' shots at it after which the enemy came into view near it within 2 s; the second nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | share | 0 to 1 | map knowledge | yes |
| 16 | place 2: pros hit the enemy there | the share of the pros' shots at it that hit; the second nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | share | 0 to 1 | map knowledge | yes |
| 17 | place 2: outcome over expected standing there | the pros' outcome over expected standing within 128 units of it / 0.3, clipped; the second nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | outcome / 0.3 | -1 to 1 | map knowledge | yes |
| 18 | place 3: forward | its place, forward from his origin, turned to his facing, / 1,500, clipped; the third nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 19 | place 3: left | its place, left from his origin, turned to his facing, / 1,500, clipped; the third nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 20 | place 3: up | its place, up from his origin, / 1,500, clipped; the third nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 21 | place 3: distance | its straight distance / 2,000, capped at 1.5; the third nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | units / 2000 | 0 to 1.5 | map knowledge | yes |
| 22 | place 3: clear line | 1 when the line from his eyes to it (8 units up) was clear at his last look (every 8th frame, whichever way he faces); the third nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | flag | 0 or 1 | map knowledge | yes |
| 23 | place 3: share of the pros' blind shots | its share of the map's blind shots, per cent / 15, capped at 1; the third nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | per cent / 15 | 0 to 1 | map knowledge | yes |
| 24 | place 3: pros meet the enemy there | the share of the pros' shots at it after which the enemy came into view near it within 2 s; the third nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | share | 0 to 1 | map knowledge | yes |
| 25 | place 3: pros hit the enemy there | the share of the pros' shots at it that hit; the third nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | share | 0 to 1 | map knowledge | yes |
| 26 | place 3: outcome over expected standing there | the pros' outcome over expected standing within 128 units of it / 0.3, clipped; the third nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | outcome / 0.3 | -1 to 1 | map knowledge | yes |
| 27 | place 4: forward | its place, forward from his origin, turned to his facing, / 1,500, clipped; the fourth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 28 | place 4: left | its place, left from his origin, turned to his facing, / 1,500, clipped; the fourth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 29 | place 4: up | its place, up from his origin, / 1,500, clipped; the fourth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 30 | place 4: distance | its straight distance / 2,000, capped at 1.5; the fourth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | units / 2000 | 0 to 1.5 | map knowledge | yes |
| 31 | place 4: clear line | 1 when the line from his eyes to it (8 units up) was clear at his last look (every 8th frame, whichever way he faces); the fourth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | flag | 0 or 1 | map knowledge | yes |
| 32 | place 4: share of the pros' blind shots | its share of the map's blind shots, per cent / 15, capped at 1; the fourth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | per cent / 15 | 0 to 1 | map knowledge | yes |
| 33 | place 4: pros meet the enemy there | the share of the pros' shots at it after which the enemy came into view near it within 2 s; the fourth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | share | 0 to 1 | map knowledge | yes |
| 34 | place 4: pros hit the enemy there | the share of the pros' shots at it that hit; the fourth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | share | 0 to 1 | map knowledge | yes |
| 35 | place 4: outcome over expected standing there | the pros' outcome over expected standing within 128 units of it / 0.3, clipped; the fourth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | outcome / 0.3 | -1 to 1 | map knowledge | yes |
| 36 | place 5: forward | its place, forward from his origin, turned to his facing, / 1,500, clipped; the fifth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 37 | place 5: left | its place, left from his origin, turned to his facing, / 1,500, clipped; the fifth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 38 | place 5: up | its place, up from his origin, / 1,500, clipped; the fifth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 39 | place 5: distance | its straight distance / 2,000, capped at 1.5; the fifth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | units / 2000 | 0 to 1.5 | map knowledge | yes |
| 40 | place 5: clear line | 1 when the line from his eyes to it (8 units up) was clear at his last look (every 8th frame, whichever way he faces); the fifth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | flag | 0 or 1 | map knowledge | yes |
| 41 | place 5: share of the pros' blind shots | its share of the map's blind shots, per cent / 15, capped at 1; the fifth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | per cent / 15 | 0 to 1 | map knowledge | yes |
| 42 | place 5: pros meet the enemy there | the share of the pros' shots at it after which the enemy came into view near it within 2 s; the fifth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | share | 0 to 1 | map knowledge | yes |
| 43 | place 5: pros hit the enemy there | the share of the pros' shots at it that hit; the fifth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | share | 0 to 1 | map knowledge | yes |
| 44 | place 5: outcome over expected standing there | the pros' outcome over expected standing within 128 units of it / 0.3, clipped; the fifth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | outcome / 0.3 | -1 to 1 | map knowledge | yes |
| 45 | place 6: forward | its place, forward from his origin, turned to his facing, / 1,500, clipped; the sixth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 46 | place 6: left | its place, left from his origin, turned to his facing, / 1,500, clipped; the sixth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 47 | place 6: up | its place, up from his origin, / 1,500, clipped; the sixth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 48 | place 6: distance | its straight distance / 2,000, capped at 1.5; the sixth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | units / 2000 | 0 to 1.5 | map knowledge | yes |
| 49 | place 6: clear line | 1 when the line from his eyes to it (8 units up) was clear at his last look (every 8th frame, whichever way he faces); the sixth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | flag | 0 or 1 | map knowledge | yes |
| 50 | place 6: share of the pros' blind shots | its share of the map's blind shots, per cent / 15, capped at 1; the sixth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | per cent / 15 | 0 to 1 | map knowledge | yes |
| 51 | place 6: pros meet the enemy there | the share of the pros' shots at it after which the enemy came into view near it within 2 s; the sixth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | share | 0 to 1 | map knowledge | yes |
| 52 | place 6: pros hit the enemy there | the share of the pros' shots at it that hit; the sixth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | share | 0 to 1 | map knowledge | yes |
| 53 | place 6: outcome over expected standing there | the pros' outcome over expected standing within 128 units of it / 0.3, clipped; the sixth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | outcome / 0.3 | -1 to 1 | map knowledge | yes |
| 54 | place 7: forward | its place, forward from his origin, turned to his facing, / 1,500, clipped; the seventh nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 55 | place 7: left | its place, left from his origin, turned to his facing, / 1,500, clipped; the seventh nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 56 | place 7: up | its place, up from his origin, / 1,500, clipped; the seventh nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 57 | place 7: distance | its straight distance / 2,000, capped at 1.5; the seventh nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | units / 2000 | 0 to 1.5 | map knowledge | yes |
| 58 | place 7: clear line | 1 when the line from his eyes to it (8 units up) was clear at his last look (every 8th frame, whichever way he faces); the seventh nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | flag | 0 or 1 | map knowledge | yes |
| 59 | place 7: share of the pros' blind shots | its share of the map's blind shots, per cent / 15, capped at 1; the seventh nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | per cent / 15 | 0 to 1 | map knowledge | yes |
| 60 | place 7: pros meet the enemy there | the share of the pros' shots at it after which the enemy came into view near it within 2 s; the seventh nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | share | 0 to 1 | map knowledge | yes |
| 61 | place 7: pros hit the enemy there | the share of the pros' shots at it that hit; the seventh nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | share | 0 to 1 | map knowledge | yes |
| 62 | place 7: outcome over expected standing there | the pros' outcome over expected standing within 128 units of it / 0.3, clipped; the seventh nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | outcome / 0.3 | -1 to 1 | map knowledge | yes |
| 63 | place 8: forward | its place, forward from his origin, turned to his facing, / 1,500, clipped; the eighth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 64 | place 8: left | its place, left from his origin, turned to his facing, / 1,500, clipped; the eighth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 65 | place 8: up | its place, up from his origin, / 1,500, clipped; the eighth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 66 | place 8: distance | its straight distance / 2,000, capped at 1.5; the eighth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | units / 2000 | 0 to 1.5 | map knowledge | yes |
| 67 | place 8: clear line | 1 when the line from his eyes to it (8 units up) was clear at his last look (every 8th frame, whichever way he faces); the eighth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | flag | 0 or 1 | map knowledge | yes |
| 68 | place 8: share of the pros' blind shots | its share of the map's blind shots, per cent / 15, capped at 1; the eighth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | per cent / 15 | 0 to 1 | map knowledge | yes |
| 69 | place 8: pros meet the enemy there | the share of the pros' shots at it after which the enemy came into view near it within 2 s; the eighth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | share | 0 to 1 | map knowledge | yes |
| 70 | place 8: pros hit the enemy there | the share of the pros' shots at it that hit; the eighth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | share | 0 to 1 | map knowledge | yes |
| 71 | place 8: outcome over expected standing there | the pros' outcome over expected standing within 128 units of it / 0.3, clipped; the eighth nearest (by straight distance) of the map's blind-shot places (sim/pro_places/<map>.json: where the pros' rockets, grenades and plasma land with nobody in view); 0 on a map without the file or past its places (game_inputs_belief._v02) | outcome / 0.3 | -1 to 1 | map knowledge | yes |

### holding places (the teacher's only)

the pros' holding places of the map, slot by slot: where, the way there, the pros' numbers, his target Made by `_in_holding_places`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | hold 1: forward | its place, forward from his origin, turned to his facing, / 1,500, clipped; holding place 1 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 1'); 0 on a map without the file or past its places (game_inputs._b2) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 1 | hold 1: left | its place, left from his origin, turned to his facing, / 1,500, clipped; holding place 1 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 1'); 0 on a map without the file or past its places (game_inputs._b2) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 2 | hold 1: up | its place, up from his origin, / 1,500, clipped; holding place 1 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 1'); 0 on a map without the file or past its places (game_inputs._b2) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 3 | hold 1: way | seconds of way along the walking map from where he stands to it / 15, capped at 1 (1: no way, or no walking map); holding place 1 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 1'); 0 on a map without the file or past its places (game_inputs._b2) | seconds / 15 | 0 to 1 | map knowledge | yes |
| 4 | hold 1: share of the pros' holds | the pros' share of the map's holds in its cell, per cent / 10, capped at 1; holding place 1 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 1'); 0 on a map without the file or past its places (game_inputs._b2) | per cent / 10 | 0 to 1 | map knowledge | yes |
| 5 | hold 1: outcome over expected standing there | the pros' outcome over expected standing in its cell / 0.3, clipped; holding place 1 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 1'); 0 on a map without the file or past its places (game_inputs._b2) | outcome / 0.3 | -1 to 1 | map knowledge | yes |
| 6 | hold 1: his target | 1 when his intention is this holding place; holding place 1 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 1'); 0 on a map without the file or past its places (game_inputs._b2) | flag | 0 or 1 | own state | yes |
| 7 | hold 2: forward | its place, forward from his origin, turned to his facing, / 1,500, clipped; holding place 2 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 2'); 0 on a map without the file or past its places (game_inputs._b2) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 8 | hold 2: left | its place, left from his origin, turned to his facing, / 1,500, clipped; holding place 2 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 2'); 0 on a map without the file or past its places (game_inputs._b2) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 9 | hold 2: up | its place, up from his origin, / 1,500, clipped; holding place 2 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 2'); 0 on a map without the file or past its places (game_inputs._b2) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 10 | hold 2: way | seconds of way along the walking map from where he stands to it / 15, capped at 1 (1: no way, or no walking map); holding place 2 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 2'); 0 on a map without the file or past its places (game_inputs._b2) | seconds / 15 | 0 to 1 | map knowledge | yes |
| 11 | hold 2: share of the pros' holds | the pros' share of the map's holds in its cell, per cent / 10, capped at 1; holding place 2 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 2'); 0 on a map without the file or past its places (game_inputs._b2) | per cent / 10 | 0 to 1 | map knowledge | yes |
| 12 | hold 2: outcome over expected standing there | the pros' outcome over expected standing in its cell / 0.3, clipped; holding place 2 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 2'); 0 on a map without the file or past its places (game_inputs._b2) | outcome / 0.3 | -1 to 1 | map knowledge | yes |
| 13 | hold 2: his target | 1 when his intention is this holding place; holding place 2 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 2'); 0 on a map without the file or past its places (game_inputs._b2) | flag | 0 or 1 | own state | yes |
| 14 | hold 3: forward | its place, forward from his origin, turned to his facing, / 1,500, clipped; holding place 3 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 3'); 0 on a map without the file or past its places (game_inputs._b2) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 15 | hold 3: left | its place, left from his origin, turned to his facing, / 1,500, clipped; holding place 3 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 3'); 0 on a map without the file or past its places (game_inputs._b2) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 16 | hold 3: up | its place, up from his origin, / 1,500, clipped; holding place 3 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 3'); 0 on a map without the file or past its places (game_inputs._b2) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 17 | hold 3: way | seconds of way along the walking map from where he stands to it / 15, capped at 1 (1: no way, or no walking map); holding place 3 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 3'); 0 on a map without the file or past its places (game_inputs._b2) | seconds / 15 | 0 to 1 | map knowledge | yes |
| 18 | hold 3: share of the pros' holds | the pros' share of the map's holds in its cell, per cent / 10, capped at 1; holding place 3 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 3'); 0 on a map without the file or past its places (game_inputs._b2) | per cent / 10 | 0 to 1 | map knowledge | yes |
| 19 | hold 3: outcome over expected standing there | the pros' outcome over expected standing in its cell / 0.3, clipped; holding place 3 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 3'); 0 on a map without the file or past its places (game_inputs._b2) | outcome / 0.3 | -1 to 1 | map knowledge | yes |
| 20 | hold 3: his target | 1 when his intention is this holding place; holding place 3 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 3'); 0 on a map without the file or past its places (game_inputs._b2) | flag | 0 or 1 | own state | yes |
| 21 | hold 4: forward | its place, forward from his origin, turned to his facing, / 1,500, clipped; holding place 4 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 4'); 0 on a map without the file or past its places (game_inputs._b2) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 22 | hold 4: left | its place, left from his origin, turned to his facing, / 1,500, clipped; holding place 4 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 4'); 0 on a map without the file or past its places (game_inputs._b2) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 23 | hold 4: up | its place, up from his origin, / 1,500, clipped; holding place 4 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 4'); 0 on a map without the file or past its places (game_inputs._b2) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 24 | hold 4: way | seconds of way along the walking map from where he stands to it / 15, capped at 1 (1: no way, or no walking map); holding place 4 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 4'); 0 on a map without the file or past its places (game_inputs._b2) | seconds / 15 | 0 to 1 | map knowledge | yes |
| 25 | hold 4: share of the pros' holds | the pros' share of the map's holds in its cell, per cent / 10, capped at 1; holding place 4 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 4'); 0 on a map without the file or past its places (game_inputs._b2) | per cent / 10 | 0 to 1 | map knowledge | yes |
| 26 | hold 4: outcome over expected standing there | the pros' outcome over expected standing in its cell / 0.3, clipped; holding place 4 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 4'); 0 on a map without the file or past its places (game_inputs._b2) | outcome / 0.3 | -1 to 1 | map knowledge | yes |
| 27 | hold 4: his target | 1 when his intention is this holding place; holding place 4 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 4'); 0 on a map without the file or past its places (game_inputs._b2) | flag | 0 or 1 | own state | yes |
| 28 | hold 5: forward | its place, forward from his origin, turned to his facing, / 1,500, clipped; holding place 5 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 5'); 0 on a map without the file or past its places (game_inputs._b2) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 29 | hold 5: left | its place, left from his origin, turned to his facing, / 1,500, clipped; holding place 5 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 5'); 0 on a map without the file or past its places (game_inputs._b2) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 30 | hold 5: up | its place, up from his origin, / 1,500, clipped; holding place 5 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 5'); 0 on a map without the file or past its places (game_inputs._b2) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 31 | hold 5: way | seconds of way along the walking map from where he stands to it / 15, capped at 1 (1: no way, or no walking map); holding place 5 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 5'); 0 on a map without the file or past its places (game_inputs._b2) | seconds / 15 | 0 to 1 | map knowledge | yes |
| 32 | hold 5: share of the pros' holds | the pros' share of the map's holds in its cell, per cent / 10, capped at 1; holding place 5 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 5'); 0 on a map without the file or past its places (game_inputs._b2) | per cent / 10 | 0 to 1 | map knowledge | yes |
| 33 | hold 5: outcome over expected standing there | the pros' outcome over expected standing in its cell / 0.3, clipped; holding place 5 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 5'); 0 on a map without the file or past its places (game_inputs._b2) | outcome / 0.3 | -1 to 1 | map knowledge | yes |
| 34 | hold 5: his target | 1 when his intention is this holding place; holding place 5 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 5'); 0 on a map without the file or past its places (game_inputs._b2) | flag | 0 or 1 | own state | yes |
| 35 | hold 6: forward | its place, forward from his origin, turned to his facing, / 1,500, clipped; holding place 6 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 6'); 0 on a map without the file or past its places (game_inputs._b2) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 36 | hold 6: left | its place, left from his origin, turned to his facing, / 1,500, clipped; holding place 6 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 6'); 0 on a map without the file or past its places (game_inputs._b2) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 37 | hold 6: up | its place, up from his origin, / 1,500, clipped; holding place 6 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 6'); 0 on a map without the file or past its places (game_inputs._b2) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 38 | hold 6: way | seconds of way along the walking map from where he stands to it / 15, capped at 1 (1: no way, or no walking map); holding place 6 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 6'); 0 on a map without the file or past its places (game_inputs._b2) | seconds / 15 | 0 to 1 | map knowledge | yes |
| 39 | hold 6: share of the pros' holds | the pros' share of the map's holds in its cell, per cent / 10, capped at 1; holding place 6 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 6'); 0 on a map without the file or past its places (game_inputs._b2) | per cent / 10 | 0 to 1 | map knowledge | yes |
| 40 | hold 6: outcome over expected standing there | the pros' outcome over expected standing in its cell / 0.3, clipped; holding place 6 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 6'); 0 on a map without the file or past its places (game_inputs._b2) | outcome / 0.3 | -1 to 1 | map knowledge | yes |
| 41 | hold 6: his target | 1 when his intention is this holding place; holding place 6 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 6'); 0 on a map without the file or past its places (game_inputs._b2) | flag | 0 or 1 | own state | yes |
| 42 | hold 7: forward | its place, forward from his origin, turned to his facing, / 1,500, clipped; holding place 7 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 7'); 0 on a map without the file or past its places (game_inputs._b2) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 43 | hold 7: left | its place, left from his origin, turned to his facing, / 1,500, clipped; holding place 7 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 7'); 0 on a map without the file or past its places (game_inputs._b2) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 44 | hold 7: up | its place, up from his origin, / 1,500, clipped; holding place 7 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 7'); 0 on a map without the file or past its places (game_inputs._b2) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 45 | hold 7: way | seconds of way along the walking map from where he stands to it / 15, capped at 1 (1: no way, or no walking map); holding place 7 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 7'); 0 on a map without the file or past its places (game_inputs._b2) | seconds / 15 | 0 to 1 | map knowledge | yes |
| 46 | hold 7: share of the pros' holds | the pros' share of the map's holds in its cell, per cent / 10, capped at 1; holding place 7 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 7'); 0 on a map without the file or past its places (game_inputs._b2) | per cent / 10 | 0 to 1 | map knowledge | yes |
| 47 | hold 7: outcome over expected standing there | the pros' outcome over expected standing in its cell / 0.3, clipped; holding place 7 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 7'); 0 on a map without the file or past its places (game_inputs._b2) | outcome / 0.3 | -1 to 1 | map knowledge | yes |
| 48 | hold 7: his target | 1 when his intention is this holding place; holding place 7 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 7'); 0 on a map without the file or past its places (game_inputs._b2) | flag | 0 or 1 | own state | yes |
| 49 | hold 8: forward | its place, forward from his origin, turned to his facing, / 1,500, clipped; holding place 8 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 8'); 0 on a map without the file or past its places (game_inputs._b2) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 50 | hold 8: left | its place, left from his origin, turned to his facing, / 1,500, clipped; holding place 8 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 8'); 0 on a map without the file or past its places (game_inputs._b2) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 51 | hold 8: up | its place, up from his origin, / 1,500, clipped; holding place 8 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 8'); 0 on a map without the file or past its places (game_inputs._b2) | 1/1500 of units | -2 to 2 | map knowledge | yes |
| 52 | hold 8: way | seconds of way along the walking map from where he stands to it / 15, capped at 1 (1: no way, or no walking map); holding place 8 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 8'); 0 on a map without the file or past its places (game_inputs._b2) | seconds / 15 | 0 to 1 | map knowledge | yes |
| 53 | hold 8: share of the pros' holds | the pros' share of the map's holds in its cell, per cent / 10, capped at 1; holding place 8 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 8'); 0 on a map without the file or past its places (game_inputs._b2) | per cent / 10 | 0 to 1 | map knowledge | yes |
| 54 | hold 8: outcome over expected standing there | the pros' outcome over expected standing in its cell / 0.3, clipped; holding place 8 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 8'); 0 on a map without the file or past its places (game_inputs._b2) | outcome / 0.3 | -1 to 1 | map knowledge | yes |
| 55 | hold 8: his target | 1 when his intention is this holding place; holding place 8 of the map's list (sim/pro_holds/<map>.json, in the file's order: where the pros hold longest and fare best; it is the intention 'place 8'); 0 on a map without the file or past its places (game_inputs._b2) | flag | 0 or 1 | own state | yes |

### ways

his way now and the longer ways to his target (always 0: the block returns before computing) Made by `_in_ways`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | his way: the shortest | always 0: the function returns its zeros before computing anything (game_inputs._b3: 'return out' right after making them) | none | 0 | own state |  |
| 1 | his way: the second | always 0: the function returns its zeros before computing anything (game_inputs._b3: 'return out' right after making them) | none | 0 | own state |  |
| 2 | his way: the third | always 0: the function returns its zeros before computing anything (game_inputs._b3: 'return out' right after making them) | none | 0 | own state |  |
| 3 | the second way: longer | always 0: the function returns its zeros before computing anything (game_inputs._b3: 'return out' right after making them) | none | 0 | own state |  |
| 4 | the third way: longer | always 0: the function returns its zeros before computing anything (game_inputs._b3: 'return out' right after making them) | none | 0 | own state |  |
| 5 | the second way: differs | always 0: the function returns its zeros before computing anything (game_inputs._b3: 'return out' right after making them) | none | 0 | own state |  |
| 6 | the third way: differs | always 0: the function returns its zeros before computing anything (game_inputs._b3: 'return out' right after making them) | none | 0 | own state |  |

### enemy stack

the seconds since his belief of the enemy's stack was pinned Made by `_in_enemy_stack`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | seconds since his stack was pinned | seconds since his belief of the enemy's health and armor was last pinned: a known spawn (any death of the enemy, or the round's start) or a heard pain sound of the three low bands (health under 75), capped at 30, / 30; 0 in movement rounds; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) (game_senses._es, _es_update) | seconds / 30 | 0 to 1 | memory |  |

### rocket aim

with the rocket launcher: the backstop, the floor aim point under the enemy, the nearest wall by it Made by `_in_rocket_aim`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | backstop: on | 1 with the rocket launcher in his hand, alive (game_inputs_belief._raim) | flag | 0 or 1 | sight |  |
| 1 | backstop: distance | how far along his view from his eyes a rocket fired now would burst (a trace with the shots' mask, up to 4,096 units) / 2,000, capped at 2 (2: nothing within 4,096); with the rocket launcher in his hand, alive (game_inputs_belief._raim) | units / 2000 | 0 to 2 | sight |  |
| 2 | backstop: height | that burst point's height against his eyes / 300, clipped; with the rocket launcher in his hand, alive (game_inputs_belief._raim) | units / 300 | -1 to 1 | sight |  |
| 3 | backstop: against the enemy | the burst's distance less the enemy's distance (his known place) / 500, clipped (below 0: it bursts before him); with the rocket launcher in his hand, alive (game_inputs_belief._raim) and the enemy noticed in view | units / 500 | -1 to 1 | sight |  |
| 4 | backstop: splash on him | 1 - the distance from that burst point to the enemy / 120 (the splash radius), clipped, when the trace hit something; with the rocket launcher in his hand, alive (game_inputs_belief._raim) and the enemy noticed in view (his seen place, with the sight error), or, the enemy out of view, a believed place under 2.5 s old: then weighted 0.65 x exp(-age / 1.5) (to the believed place) | share | 0 to 1 | sight |  |
| 5 | floor point: on | 1 with the rocket launcher in his hand, alive (game_inputs_belief._raim) and the enemy noticed in view; or, the enemy out of view, a believed place under 2.5 s old: then weighted 0.65 x exp(-age / 1.5), when the floor point under the believed place is clear from his eyes | share | 0 to 1 | sight |  |
| 6 | floor point: yaw coarse | degrees from his crosshair to the floor point, left-right / 30, clipped: in view, the floor under where the enemy's feet will be when a rocket fired now gets there (his velocity 100 ms old, falling if in the air), with the sight error's offset; believed, the floor under the believed place; with the rocket launcher in his hand, alive (game_inputs_belief._raim) | degrees / 30 | -1 to 1 | sight |  |
| 7 | floor point: yaw fine | the same / 2, clipped; with the rocket launcher in his hand, alive (game_inputs_belief._raim) | degrees / 2 | -1 to 1 | sight |  |
| 8 | floor point: pitch coarse | the same, up-down / 15, clipped; with the rocket launcher in his hand, alive (game_inputs_belief._raim) | degrees / 15 | -1 to 1 | sight |  |
| 9 | floor point: pitch fine | the same, up-down / 2, clipped; with the rocket launcher in his hand, alive (game_inputs_belief._raim) | degrees / 2 | -1 to 1 | sight |  |
| 10 | floor point: floor found | 1 when a floor lies within 1,024 units under that place; with the rocket launcher in his hand, alive (game_inputs_belief._raim) and the enemy noticed in view, or believed as for 'floor point: on' | flag | 0 or 1 | sight |  |
| 11 | floor point: his height over it | the enemy's feet above that floor by then (in view) or the believed place's (believed) / 200, clipped; with the rocket launcher in his hand, alive (game_inputs_belief._raim) | units / 200 | 0 to 2 | sight |  |
| 12 | floor point: flight | the rocket's flight time to it / 1.5, clipped; with the rocket launcher in his hand, alive (game_inputs_belief._raim) | seconds / 1.5 | 0 to 2 | sight |  |
| 13 | floor point: clear | 1 when the line from his eyes to the floor point is clear; with the rocket launcher in his hand, alive (game_inputs_belief._raim) and the enemy noticed in view, or believed as for 'floor point: on' | flag | 0 or 1 | sight |  |
| 14 | wall by him: found | 1 when a wall lies within 192 units of the floor point (8 level traces at the height of the enemy's middle); with the rocket launcher in his hand, alive (game_inputs_belief._raim) and the enemy noticed in view | flag | 0 or 1 | sight |  |
| 15 | wall by him: direction sin | sine of the bearing from that place to the nearest wall, against his own facing; with the rocket launcher in his hand, alive (game_inputs_belief._raim) and the enemy noticed in view | sine | -1 to 1 | sight |  |
| 16 | wall by him: direction cos | cosine of that bearing; with the rocket launcher in his hand, alive (game_inputs_belief._raim) and the enemy noticed in view | cosine | -1 to 1 | sight |  |
| 17 | wall by him: distance | distance from that place to the nearest wall / 192 (1: none); with the rocket launcher in his hand, alive (game_inputs_belief._raim) and the enemy noticed in view | units / 192 | 0 to 1 | sight |  |
| 18 | wall by him: yaw | degrees from his crosshair to the wall point, left-right / 30, clipped; with the rocket launcher in his hand, alive (game_inputs_belief._raim) and the enemy noticed in view | degrees / 30 | -1 to 1 | sight |  |
| 19 | wall by him: pitch | the same, up-down / 15, clipped; with the rocket launcher in his hand, alive (game_inputs_belief._raim) and the enemy noticed in view | degrees / 15 | -1 to 1 | sight |  |

### small items

the small items' places nearest him, slot by slot Made by `_in_small_items`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | small place 1: is bubbles | 1 when it is a group of 5-point health bubbles; small place 1: the nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 1 | small place 1: is 25 health | 1 when it is a 25 health; small place 1: the nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 2 | small place 1: is 50 health | 1 when it is a 50 health; small place 1: the nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 3 | small place 1: is shards | 1 when it is a group of armor shards; small place 1: the nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 4 | small place 1: is green armor | 1 when it is a green armor; small place 1: the nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 5 | small place 1: forward | its point (the member nearest the group's middle), forward component from his origin, turned to his facing, / 1,000, clipped; small place 1: the nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | thousands of units | -3 to 3 | map knowledge |  |
| 6 | small place 1: left | its point (the member nearest the group's middle), left component from his origin, turned to his facing, / 1,000, clipped; small place 1: the nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | thousands of units | -3 to 3 | map knowledge |  |
| 7 | small place 1: up | its point (the member nearest the group's middle), up component from his origin, turned to his facing, / 1,000, clipped; small place 1: the nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | thousands of units | -3 to 3 | map knowledge |  |
| 8 | small place 1: way | seconds of way to it along the walking map (plus his distance to his walking point / 320; straight distance / 320 without a walking map) / 10, capped at 3 (3: no way); small place 1: the nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | seconds / 10 | 0 to 3 | map knowledge |  |
| 9 | small place 1: step forward | the forward part of the level unit vector from him toward the next walking point of that way (or the place itself), turned to his facing; small place 1: the nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | unit vector | -1 to 1 | map knowledge |  |
| 10 | small place 1: step left | the left part of the level unit vector from him toward the next walking point of that way (or the place itself), turned to his facing; small place 1: the nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | unit vector | -1 to 1 | map knowledge |  |
| 11 | small place 1: something there | 1 when he believes something is there: a member not known taken (never seen or heard taken, seen there, or its respawn time passed since); his look at the places every 0.4 s; small place 1: the nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | memory |  |
| 12 | small place 1: gives him | the points it would give him now by his belief: the least of (its cap - his health or armor) and (its value x the members believed there), / 50; small place 1: the nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | points / 50 | 0 to about 2 | memory |  |
| 13 | small place 2: is bubbles | 1 when it is a group of 5-point health bubbles; small place 2: the second nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 14 | small place 2: is 25 health | 1 when it is a 25 health; small place 2: the second nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 15 | small place 2: is 50 health | 1 when it is a 50 health; small place 2: the second nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 16 | small place 2: is shards | 1 when it is a group of armor shards; small place 2: the second nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 17 | small place 2: is green armor | 1 when it is a green armor; small place 2: the second nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 18 | small place 2: forward | its point (the member nearest the group's middle), forward component from his origin, turned to his facing, / 1,000, clipped; small place 2: the second nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | thousands of units | -3 to 3 | map knowledge |  |
| 19 | small place 2: left | its point (the member nearest the group's middle), left component from his origin, turned to his facing, / 1,000, clipped; small place 2: the second nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | thousands of units | -3 to 3 | map knowledge |  |
| 20 | small place 2: up | its point (the member nearest the group's middle), up component from his origin, turned to his facing, / 1,000, clipped; small place 2: the second nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | thousands of units | -3 to 3 | map knowledge |  |
| 21 | small place 2: way | seconds of way to it along the walking map (plus his distance to his walking point / 320; straight distance / 320 without a walking map) / 10, capped at 3 (3: no way); small place 2: the second nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | seconds / 10 | 0 to 3 | map knowledge |  |
| 22 | small place 2: step forward | the forward part of the level unit vector from him toward the next walking point of that way (or the place itself), turned to his facing; small place 2: the second nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | unit vector | -1 to 1 | map knowledge |  |
| 23 | small place 2: step left | the left part of the level unit vector from him toward the next walking point of that way (or the place itself), turned to his facing; small place 2: the second nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | unit vector | -1 to 1 | map knowledge |  |
| 24 | small place 2: something there | 1 when he believes something is there: a member not known taken (never seen or heard taken, seen there, or its respawn time passed since); his look at the places every 0.4 s; small place 2: the second nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | memory |  |
| 25 | small place 2: gives him | the points it would give him now by his belief: the least of (its cap - his health or armor) and (its value x the members believed there), / 50; small place 2: the second nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | points / 50 | 0 to about 2 | memory |  |
| 26 | small place 3: is bubbles | 1 when it is a group of 5-point health bubbles; small place 3: the third nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 27 | small place 3: is 25 health | 1 when it is a 25 health; small place 3: the third nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 28 | small place 3: is 50 health | 1 when it is a 50 health; small place 3: the third nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 29 | small place 3: is shards | 1 when it is a group of armor shards; small place 3: the third nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 30 | small place 3: is green armor | 1 when it is a green armor; small place 3: the third nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 31 | small place 3: forward | its point (the member nearest the group's middle), forward component from his origin, turned to his facing, / 1,000, clipped; small place 3: the third nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | thousands of units | -3 to 3 | map knowledge |  |
| 32 | small place 3: left | its point (the member nearest the group's middle), left component from his origin, turned to his facing, / 1,000, clipped; small place 3: the third nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | thousands of units | -3 to 3 | map knowledge |  |
| 33 | small place 3: up | its point (the member nearest the group's middle), up component from his origin, turned to his facing, / 1,000, clipped; small place 3: the third nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | thousands of units | -3 to 3 | map knowledge |  |
| 34 | small place 3: way | seconds of way to it along the walking map (plus his distance to his walking point / 320; straight distance / 320 without a walking map) / 10, capped at 3 (3: no way); small place 3: the third nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | seconds / 10 | 0 to 3 | map knowledge |  |
| 35 | small place 3: step forward | the forward part of the level unit vector from him toward the next walking point of that way (or the place itself), turned to his facing; small place 3: the third nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | unit vector | -1 to 1 | map knowledge |  |
| 36 | small place 3: step left | the left part of the level unit vector from him toward the next walking point of that way (or the place itself), turned to his facing; small place 3: the third nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | unit vector | -1 to 1 | map knowledge |  |
| 37 | small place 3: something there | 1 when he believes something is there: a member not known taken (never seen or heard taken, seen there, or its respawn time passed since); his look at the places every 0.4 s; small place 3: the third nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | memory |  |
| 38 | small place 3: gives him | the points it would give him now by his belief: the least of (its cap - his health or armor) and (its value x the members believed there), / 50; small place 3: the third nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | points / 50 | 0 to about 2 | memory |  |
| 39 | small place 4: is bubbles | 1 when it is a group of 5-point health bubbles; small place 4: the fourth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 40 | small place 4: is 25 health | 1 when it is a 25 health; small place 4: the fourth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 41 | small place 4: is 50 health | 1 when it is a 50 health; small place 4: the fourth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 42 | small place 4: is shards | 1 when it is a group of armor shards; small place 4: the fourth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 43 | small place 4: is green armor | 1 when it is a green armor; small place 4: the fourth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 44 | small place 4: forward | its point (the member nearest the group's middle), forward component from his origin, turned to his facing, / 1,000, clipped; small place 4: the fourth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | thousands of units | -3 to 3 | map knowledge |  |
| 45 | small place 4: left | its point (the member nearest the group's middle), left component from his origin, turned to his facing, / 1,000, clipped; small place 4: the fourth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | thousands of units | -3 to 3 | map knowledge |  |
| 46 | small place 4: up | its point (the member nearest the group's middle), up component from his origin, turned to his facing, / 1,000, clipped; small place 4: the fourth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | thousands of units | -3 to 3 | map knowledge |  |
| 47 | small place 4: way | seconds of way to it along the walking map (plus his distance to his walking point / 320; straight distance / 320 without a walking map) / 10, capped at 3 (3: no way); small place 4: the fourth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | seconds / 10 | 0 to 3 | map knowledge |  |
| 48 | small place 4: step forward | the forward part of the level unit vector from him toward the next walking point of that way (or the place itself), turned to his facing; small place 4: the fourth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | unit vector | -1 to 1 | map knowledge |  |
| 49 | small place 4: step left | the left part of the level unit vector from him toward the next walking point of that way (or the place itself), turned to his facing; small place 4: the fourth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | unit vector | -1 to 1 | map knowledge |  |
| 50 | small place 4: something there | 1 when he believes something is there: a member not known taken (never seen or heard taken, seen there, or its respawn time passed since); his look at the places every 0.4 s; small place 4: the fourth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | memory |  |
| 51 | small place 4: gives him | the points it would give him now by his belief: the least of (its cap - his health or armor) and (its value x the members believed there), / 50; small place 4: the fourth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | points / 50 | 0 to about 2 | memory |  |
| 52 | small place 5: is bubbles | 1 when it is a group of 5-point health bubbles; small place 5: the fifth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 53 | small place 5: is 25 health | 1 when it is a 25 health; small place 5: the fifth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 54 | small place 5: is 50 health | 1 when it is a 50 health; small place 5: the fifth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 55 | small place 5: is shards | 1 when it is a group of armor shards; small place 5: the fifth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 56 | small place 5: is green armor | 1 when it is a green armor; small place 5: the fifth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 57 | small place 5: forward | its point (the member nearest the group's middle), forward component from his origin, turned to his facing, / 1,000, clipped; small place 5: the fifth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | thousands of units | -3 to 3 | map knowledge |  |
| 58 | small place 5: left | its point (the member nearest the group's middle), left component from his origin, turned to his facing, / 1,000, clipped; small place 5: the fifth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | thousands of units | -3 to 3 | map knowledge |  |
| 59 | small place 5: up | its point (the member nearest the group's middle), up component from his origin, turned to his facing, / 1,000, clipped; small place 5: the fifth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | thousands of units | -3 to 3 | map knowledge |  |
| 60 | small place 5: way | seconds of way to it along the walking map (plus his distance to his walking point / 320; straight distance / 320 without a walking map) / 10, capped at 3 (3: no way); small place 5: the fifth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | seconds / 10 | 0 to 3 | map knowledge |  |
| 61 | small place 5: step forward | the forward part of the level unit vector from him toward the next walking point of that way (or the place itself), turned to his facing; small place 5: the fifth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | unit vector | -1 to 1 | map knowledge |  |
| 62 | small place 5: step left | the left part of the level unit vector from him toward the next walking point of that way (or the place itself), turned to his facing; small place 5: the fifth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | unit vector | -1 to 1 | map knowledge |  |
| 63 | small place 5: something there | 1 when he believes something is there: a member not known taken (never seen or heard taken, seen there, or its respawn time passed since); his look at the places every 0.4 s; small place 5: the fifth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | memory |  |
| 64 | small place 5: gives him | the points it would give him now by his belief: the least of (its cap - his health or armor) and (its value x the members believed there), / 50; small place 5: the fifth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | points / 50 | 0 to about 2 | memory |  |
| 65 | small place 6: is bubbles | 1 when it is a group of 5-point health bubbles; small place 6: the sixth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 66 | small place 6: is 25 health | 1 when it is a 25 health; small place 6: the sixth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 67 | small place 6: is 50 health | 1 when it is a 50 health; small place 6: the sixth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 68 | small place 6: is shards | 1 when it is a group of armor shards; small place 6: the sixth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 69 | small place 6: is green armor | 1 when it is a green armor; small place 6: the sixth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 70 | small place 6: forward | its point (the member nearest the group's middle), forward component from his origin, turned to his facing, / 1,000, clipped; small place 6: the sixth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | thousands of units | -3 to 3 | map knowledge |  |
| 71 | small place 6: left | its point (the member nearest the group's middle), left component from his origin, turned to his facing, / 1,000, clipped; small place 6: the sixth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | thousands of units | -3 to 3 | map knowledge |  |
| 72 | small place 6: up | its point (the member nearest the group's middle), up component from his origin, turned to his facing, / 1,000, clipped; small place 6: the sixth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | thousands of units | -3 to 3 | map knowledge |  |
| 73 | small place 6: way | seconds of way to it along the walking map (plus his distance to his walking point / 320; straight distance / 320 without a walking map) / 10, capped at 3 (3: no way); small place 6: the sixth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | seconds / 10 | 0 to 3 | map knowledge |  |
| 74 | small place 6: step forward | the forward part of the level unit vector from him toward the next walking point of that way (or the place itself), turned to his facing; small place 6: the sixth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | unit vector | -1 to 1 | map knowledge |  |
| 75 | small place 6: step left | the left part of the level unit vector from him toward the next walking point of that way (or the place itself), turned to his facing; small place 6: the sixth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | unit vector | -1 to 1 | map knowledge |  |
| 76 | small place 6: something there | 1 when he believes something is there: a member not known taken (never seen or heard taken, seen there, or its respawn time passed since); his look at the places every 0.4 s; small place 6: the sixth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | memory |  |
| 77 | small place 6: gives him | the points it would give him now by his belief: the least of (its cap - his health or armor) and (its value x the members believed there), / 50; small place 6: the sixth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | points / 50 | 0 to about 2 | memory |  |
| 78 | small place 7: is bubbles | 1 when it is a group of 5-point health bubbles; small place 7: the seventh nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 79 | small place 7: is 25 health | 1 when it is a 25 health; small place 7: the seventh nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 80 | small place 7: is 50 health | 1 when it is a 50 health; small place 7: the seventh nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 81 | small place 7: is shards | 1 when it is a group of armor shards; small place 7: the seventh nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 82 | small place 7: is green armor | 1 when it is a green armor; small place 7: the seventh nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 83 | small place 7: forward | its point (the member nearest the group's middle), forward component from his origin, turned to his facing, / 1,000, clipped; small place 7: the seventh nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | thousands of units | -3 to 3 | map knowledge |  |
| 84 | small place 7: left | its point (the member nearest the group's middle), left component from his origin, turned to his facing, / 1,000, clipped; small place 7: the seventh nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | thousands of units | -3 to 3 | map knowledge |  |
| 85 | small place 7: up | its point (the member nearest the group's middle), up component from his origin, turned to his facing, / 1,000, clipped; small place 7: the seventh nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | thousands of units | -3 to 3 | map knowledge |  |
| 86 | small place 7: way | seconds of way to it along the walking map (plus his distance to his walking point / 320; straight distance / 320 without a walking map) / 10, capped at 3 (3: no way); small place 7: the seventh nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | seconds / 10 | 0 to 3 | map knowledge |  |
| 87 | small place 7: step forward | the forward part of the level unit vector from him toward the next walking point of that way (or the place itself), turned to his facing; small place 7: the seventh nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | unit vector | -1 to 1 | map knowledge |  |
| 88 | small place 7: step left | the left part of the level unit vector from him toward the next walking point of that way (or the place itself), turned to his facing; small place 7: the seventh nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | unit vector | -1 to 1 | map knowledge |  |
| 89 | small place 7: something there | 1 when he believes something is there: a member not known taken (never seen or heard taken, seen there, or its respawn time passed since); his look at the places every 0.4 s; small place 7: the seventh nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | memory |  |
| 90 | small place 7: gives him | the points it would give him now by his belief: the least of (its cap - his health or armor) and (its value x the members believed there), / 50; small place 7: the seventh nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | points / 50 | 0 to about 2 | memory |  |
| 91 | small place 8: there | 1 when the map has an eighth small place (the code writes 1 in the last slot whenever it fills it) | flag | 0 or 1 | map knowledge |  |
| 92 | small place 8: is bubbles | 1 when it is a group of 5-point health bubbles; small place 8: the eighth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 93 | small place 8: is 25 health | 1 when it is a 25 health; small place 8: the eighth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 94 | small place 8: is 50 health | 1 when it is a 50 health; small place 8: the eighth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 95 | small place 8: is shards | 1 when it is a group of armor shards; small place 8: the eighth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 96 | small place 8: is green armor | 1 when it is a green armor; small place 8: the eighth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | map knowledge |  |
| 97 | small place 8: forward | its point (the member nearest the group's middle), forward component from his origin, turned to his facing, / 1,000, clipped; small place 8: the eighth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | thousands of units | -3 to 3 | map knowledge |  |
| 98 | small place 8: left | its point (the member nearest the group's middle), left component from his origin, turned to his facing, / 1,000, clipped; small place 8: the eighth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | thousands of units | -3 to 3 | map knowledge |  |
| 99 | small place 8: up | its point (the member nearest the group's middle), up component from his origin, turned to his facing, / 1,000, clipped; small place 8: the eighth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | thousands of units | -3 to 3 | map knowledge |  |
| 100 | small place 8: way | seconds of way to it along the walking map (plus his distance to his walking point / 320; straight distance / 320 without a walking map) / 10, capped at 3 (3: no way); small place 8: the eighth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | seconds / 10 | 0 to 3 | map knowledge |  |
| 101 | small place 8: step forward | the forward part of the level unit vector from him toward the next walking point of that way (or the place itself), turned to his facing; small place 8: the eighth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | unit vector | -1 to 1 | map knowledge |  |
| 102 | small place 8: step left | the left part of the level unit vector from him toward the next walking point of that way (or the place itself), turned to his facing; small place 8: the eighth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | unit vector | -1 to 1 | map knowledge |  |
| 103 | small place 8: something there | 1 when he believes something is there: a member not known taken (never seen or heard taken, seen there, or its respawn time passed since); his look at the places every 0.4 s; small place 8: the eighth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | flag | 0 or 1 | memory |  |
| 104 | small place 8: gives him | the points it would give him now by his belief: the least of (its cap - his health or armor) and (its value x the members believed there), / 50; small place 8: the eighth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | points / 50 | 0 to about 2 | memory |  |

### dodge

the enemy's shots coming at him: where they would cross him Made by `_in_dodge`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | dodge: the enemy's aim passes him, sideways | how far sideways the enemy's line of aim passes his middle: the line from the enemy's eye at his seen place along the enemy's facing as seen (yaw with a drifting error of sd 15 deg, exact while the enemy fires the lightning gun or railgun; pitch at the sighting with its own drifting error), units / 100, clipped, + counter-clockwise around the enemy; +-3 when the enemy faces away; only while noticed in view and both alive (game_senses._dodge) | 1/100 of units | -3 to 3 | sight |  |
| 1 | dodge: the enemy's aim passes him, up or down | how far above (+) or below his middle that line passes, units / 100, clipped; 0 when the enemy faces away; only while noticed in view (game_senses._dodge) | 1/100 of units | -3 to 3 | sight |  |
| 2 | dodge: his crossing of the enemy's line of fire | degrees a second he moves around the enemy's known place (+ counter-clockwise from above): his velocity less the enemy's (the enemy's only while noticed), / 100, clipped; while both alive and the enemy noticed or heard in the last 5 s (game_senses._dodge) | degrees a second / 100 | -3 to 3 | sight |  |
| 3 | dodge: the crossing's change | that crossing less the crossing 0.25 s ago, clipped (a reversal reads about twice the crossing) (game_senses._dodge) | degrees a second / 100 | -3 to 3 | sight |  |
| 4 | dodge: damage taken, short | a sum of the damage he took (any hit, his own splash included) fading with 0.5 s, / 50, capped at 2 (under 0.5 points reads 0); as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) (game_senses._dodge) | points / 50 | 0 to 2 | own state |  |
| 5 | dodge: damage taken, long | the same sum fading with 2 s, / 200, capped at 2; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) (game_senses._dodge) | points / 200 | 0 to 2 | own state |  |
| 6 | dodge: the enemy's lightning on him | the share of the enemy's lightning ticks he perceived (the enemy noticed firing it, or a tick hit him) that hit him, both counts fading with 1 s (0 under half a tick); as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) (game_senses._dodge) | share | 0 to 1 | sight |  |

### fight options

the fight option he is on and its point, the fight network's scores Made by `_in_fight_options`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | fight option: at him | 1 when the fight option he is on (his own choice, only while his intention is the enemy) is going at the enemy (game_inputs._fgo; times FG_IN_G = 1) | flag | 0 or 1 | own state |  |
| 1 | fight option: cut off | 1 when the fight option he is on (his own choice, only while his intention is the enemy) is cut off: to a place the enemy is likely to pass (a holding place or a chokepoint), before him (game_inputs._fgo; times FG_IN_G = 1) | flag | 0 or 1 | own state |  |
| 2 | fight option: an angle | 1 when the fight option he is on (his own choice, only while his intention is the enemy) is an angle: to a standing point that sees such a place (game_inputs._fgo; times FG_IN_G = 1) | flag | 0 or 1 | own state |  |
| 3 | fight option: back off | 1 when the fight option he is on (his own choice, only while his intention is the enemy) is back off: to a way out the enemy's places ahead do not see (game_inputs._fgo; times FG_IN_G = 1) | flag | 0 or 1 | own state |  |
| 4 | fight place: direction sin | sine of the left-right angle from his crosshair to its place to go (at him: where he believes the enemy, by the rule or the brain; cut off: the kept holding place or chokepoint; an angle: the standing point; back off: the way out); 0 with no option (game_inputs._fgo; times FG_IN_G = 1) | sine | -1 to 1 | memory | yes |
| 5 | fight place: direction cos | cosine of that angle; its place to go (at him: where he believes the enemy, by the rule or the brain; cut off: the kept holding place or chokepoint; an angle: the standing point; back off: the way out); 0 with no option (game_inputs._fgo; times FG_IN_G = 1) | cosine | -1 to 1 | memory | yes |
| 6 | fight place: pitch | the up-down angle from his crosshair to it / 90, clipped; its place to go (at him: where he believes the enemy, by the rule or the brain; cut off: the kept holding place or chokepoint; an angle: the standing point; back off: the way out); 0 with no option (game_inputs._fgo; times FG_IN_G = 1) | degrees / 90 | -1 to 1 | memory | yes |
| 7 | fight place: distance | its distance from his eyes / 2,000, capped at 2; its place to go (at him: where he believes the enemy, by the rule or the brain; cut off: the kept holding place or chokepoint; an angle: the standing point; back off: the way out); 0 with no option (game_inputs._fgo; times FG_IN_G = 1) | units / 2000 | 0 to 2 | memory | yes |
| 8 | fight place: height | its height above his origin / 200, clipped; its place to go (at him: where he believes the enemy, by the rule or the brain; cut off: the kept holding place or chokepoint; an angle: the standing point; back off: the way out); 0 with no option (game_inputs._fgo; times FG_IN_G = 1) | units / 200 | -3 to 3 | memory | yes |
| 9 | fight place: valid | 1 when there is one; its place to go (at him: where he believes the enemy, by the rule or the brain; cut off: the kept holding place or chokepoint; an angle: the standing point; back off: the way out); 0 with no option (game_inputs._fgo; times FG_IN_G = 1) | flag | 0 or 1 | memory | yes |
| 10 | fight look: direction sin | sine of the left-right angle from his crosshair to its point to look at (at him: where he believes the enemy; cut off and an angle: the candidate place; back off: the brain's place for the enemy 1 s ahead, else the belief); 0 with no option (game_inputs._fgo; times FG_IN_G = 1) | sine | -1 to 1 | memory | yes |
| 11 | fight look: direction cos | cosine of that angle; its point to look at (at him: where he believes the enemy; cut off and an angle: the candidate place; back off: the brain's place for the enemy 1 s ahead, else the belief); 0 with no option (game_inputs._fgo; times FG_IN_G = 1) | cosine | -1 to 1 | memory | yes |
| 12 | fight look: pitch | the up-down angle from his crosshair to it / 90, clipped; its point to look at (at him: where he believes the enemy; cut off and an angle: the candidate place; back off: the brain's place for the enemy 1 s ahead, else the belief); 0 with no option (game_inputs._fgo; times FG_IN_G = 1) | degrees / 90 | -1 to 1 | memory | yes |
| 13 | fight look: distance | its distance from his eyes / 2,000, capped at 2; its point to look at (at him: where he believes the enemy; cut off and an angle: the candidate place; back off: the brain's place for the enemy 1 s ahead, else the belief); 0 with no option (game_inputs._fgo; times FG_IN_G = 1) | units / 2000 | 0 to 2 | memory | yes |
| 14 | fight look: valid | 1 when there is one; its point to look at (at him: where he believes the enemy; cut off and an angle: the candidate place; back off: the brain's place for the enemy 1 s ahead, else the belief); 0 with no option (game_inputs._fgo; times FG_IN_G = 1) | flag | 0 or 1 | memory | yes |
| 15 | seconds headed there | seconds since his target was set (any target) / 10, capped at 2; 0 with none (game_inputs._fgo; times FG_IN_G = 1) | seconds / 10 | 0 to 2 | own state |  |
| 16 | fight network's score: at him | the fight network's score now for the option 'at him' (all four whatever he is on), as the trainer (or a server's plugin) sets fg_score, clipped; 0 when none is set (game_inputs._fgo; times FG_IN_G = 1) | score | -5 to 5 | memory | yes |
| 17 | fight network's score: cut off | the fight network's score now for the option 'cut off' (all four whatever he is on), as the trainer (or a server's plugin) sets fg_score, clipped; 0 when none is set (game_inputs._fgo; times FG_IN_G = 1) | score | -5 to 5 | memory | yes |
| 18 | fight network's score: an angle | the fight network's score now for the option 'an angle' (all four whatever he is on), as the trainer (or a server's plugin) sets fg_score, clipped; 0 when none is set (game_inputs._fgo; times FG_IN_G = 1) | score | -5 to 5 | memory | yes |
| 19 | fight network's score: back off | the fight network's score now for the option 'back off' (all four whatever he is on), as the trainer (or a server's plugin) sets fg_score, clipped; 0 when none is set (game_inputs._fgo; times FG_IN_G = 1) | score | -5 to 5 | memory | yes |

### yellow armor timers

the yellow armors' timers from his item belief Made by `_in_yellow_armor_timers`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | yellow armor: known to be taken | 1 when his item belief has the yellow armor as taken under 90 s ago: he took it, heard it taken (heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun); heard and not seen: an error of sd 0.75 s) or saw its place empty; 0 where the map has none (game_inputs._yt, game_senses._belief_update) | flag | 0 or 1 | memory |  |
| 1 | yellow armor: how long ago | seconds since he knew the yellow armor taken (seen empty with no earlier news: set to half its respawn time) / 25, capped at 2; 0 when not known (game_inputs._yt) | seconds / 25 | 0 to 2 | memory |  |
| 2 | second yellow armor: known to be taken | 1 when his item belief has the second yellow armor as taken under 90 s ago: he took it, heard it taken (heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun); heard and not seen: an error of sd 0.75 s) or saw its place empty; 0 where the map has none (game_inputs._yt, game_senses._belief_update) | flag | 0 or 1 | memory |  |
| 3 | second yellow armor: how long ago | seconds since he knew the second yellow armor taken (seen empty with no earlier news: set to half its respawn time) / 25, capped at 2; 0 when not known (game_inputs._yt) | seconds / 25 | 0 to 2 | memory |  |

### where the brain expects the enemy

the brain's place of the enemy 1, 2 and 4 seconds ahead, and that there is an answer Made by `_in_where_the_brain_expects_the_enemy`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | the brain's enemy in 1 s: forward | forward in his yaw, from his eyes now, of the place the brain network (his own, reading his inputs) expects the enemy at in 1 s, as the trainer passes it in (brain_fut, kept in map coordinates); 0 without an answer (game_inputs._ahi) | thousands of units | about -3 to 3 (not clipped) | memory |  |
| 1 | the brain's enemy in 1 s: left | left in his yaw, from his eyes now, of the place the brain network (his own, reading his inputs) expects the enemy at in 1 s, as the trainer passes it in (brain_fut, kept in map coordinates); 0 without an answer (game_inputs._ahi) | thousands of units | about -3 to 3 (not clipped) | memory |  |
| 2 | the brain's enemy in 1 s: up | up, from his eyes now, of the place the brain network (his own, reading his inputs) expects the enemy at in 1 s, as the trainer passes it in (brain_fut, kept in map coordinates); 0 without an answer (game_inputs._ahi) | thousands of units | about -3 to 3 (not clipped) | memory |  |
| 3 | the brain's enemy in 1 s: distance | the horizontal distance, from his eyes now, of the place the brain network (his own, reading his inputs) expects the enemy at in 1 s, as the trainer passes it in (brain_fut, kept in map coordinates); 0 without an answer (game_inputs._ahi) | thousands of units | 0 to about 3 (not clipped) | memory |  |
| 4 | the brain's enemy in 2 s: forward | forward in his yaw, from his eyes now, of the place the brain network (his own, reading his inputs) expects the enemy at in 2 s, as the trainer passes it in (brain_fut, kept in map coordinates); 0 without an answer (game_inputs._ahi) | thousands of units | about -3 to 3 (not clipped) | memory |  |
| 5 | the brain's enemy in 2 s: left | left in his yaw, from his eyes now, of the place the brain network (his own, reading his inputs) expects the enemy at in 2 s, as the trainer passes it in (brain_fut, kept in map coordinates); 0 without an answer (game_inputs._ahi) | thousands of units | about -3 to 3 (not clipped) | memory |  |
| 6 | the brain's enemy in 2 s: up | up, from his eyes now, of the place the brain network (his own, reading his inputs) expects the enemy at in 2 s, as the trainer passes it in (brain_fut, kept in map coordinates); 0 without an answer (game_inputs._ahi) | thousands of units | about -3 to 3 (not clipped) | memory |  |
| 7 | the brain's enemy in 2 s: distance | the horizontal distance, from his eyes now, of the place the brain network (his own, reading his inputs) expects the enemy at in 2 s, as the trainer passes it in (brain_fut, kept in map coordinates); 0 without an answer (game_inputs._ahi) | thousands of units | 0 to about 3 (not clipped) | memory |  |
| 8 | the brain's enemy in 4 s: forward | forward in his yaw, from his eyes now, of the place the brain network (his own, reading his inputs) expects the enemy at in 4 s, as the trainer passes it in (brain_fut, kept in map coordinates); 0 without an answer (game_inputs._ahi) | thousands of units | about -3 to 3 (not clipped) | memory |  |
| 9 | the brain's enemy in 4 s: left | left in his yaw, from his eyes now, of the place the brain network (his own, reading his inputs) expects the enemy at in 4 s, as the trainer passes it in (brain_fut, kept in map coordinates); 0 without an answer (game_inputs._ahi) | thousands of units | about -3 to 3 (not clipped) | memory |  |
| 10 | the brain's enemy in 4 s: up | up, from his eyes now, of the place the brain network (his own, reading his inputs) expects the enemy at in 4 s, as the trainer passes it in (brain_fut, kept in map coordinates); 0 without an answer (game_inputs._ahi) | thousands of units | about -3 to 3 (not clipped) | memory |  |
| 11 | the brain's enemy in 4 s: distance | the horizontal distance, from his eyes now, of the place the brain network (his own, reading his inputs) expects the enemy at in 4 s, as the trainer passes it in (brain_fut, kept in map coordinates); 0 without an answer (game_inputs._ahi) | thousands of units | 0 to about 3 (not clipped) | memory |  |
| 12 | the brain's places ahead: there is an answer | 1 when the brain's answer is valid (brain_ok) (game_inputs._ahi) | flag | 0 or 1 | memory |  |

### sight rays, close walls and cover

30 sight rays across his view, 16 close wall rays all round, 4 cover flags Made by `_in_sight_rays_close_walls_and_cover`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | view distance: 28 deg right, 25 deg up | how far he sees along that line of his view (28 deg right, 25 deg up; angles x 0.4 zoomed), traced from his eyes with the sight mask up to 3,000 units (game_inputs._b24h) | units / 3000 | 0 to 1 | sight |  |
| 1 | view distance: 9 deg right, 25 deg up | how far he sees along that line of his view (9 deg right, 25 deg up; angles x 0.4 zoomed), traced from his eyes with the sight mask up to 3,000 units (game_inputs._b24h) | units / 3000 | 0 to 1 | sight |  |
| 2 | view distance: 9 deg left, 25 deg up | how far he sees along that line of his view (9 deg left, 25 deg up; angles x 0.4 zoomed), traced from his eyes with the sight mask up to 3,000 units (game_inputs._b24h) | units / 3000 | 0 to 1 | sight |  |
| 3 | view distance: 28 deg left, 25 deg up | how far he sees along that line of his view (28 deg left, 25 deg up; angles x 0.4 zoomed), traced from his eyes with the sight mask up to 3,000 units (game_inputs._b24h) | units / 3000 | 0 to 1 | sight |  |
| 4 | view distance: 40 deg right, 11 deg up | how far he sees along that line of his view (40 deg right, 11 deg up; angles x 0.4 zoomed), traced from his eyes with the sight mask up to 3,000 units (game_inputs._b24h) | units / 3000 | 0 to 1 | sight |  |
| 5 | view distance: 28 deg right, 11 deg up | how far he sees along that line of his view (28 deg right, 11 deg up; angles x 0.4 zoomed), traced from his eyes with the sight mask up to 3,000 units (game_inputs._b24h) | units / 3000 | 0 to 1 | sight |  |
| 6 | view distance: 20 deg right, 11 deg up | how far he sees along that line of his view (20 deg right, 11 deg up; angles x 0.4 zoomed), traced from his eyes with the sight mask up to 3,000 units (game_inputs._b24h) | units / 3000 | 0 to 1 | sight |  |
| 7 | view distance: 9 deg right, 11 deg up | how far he sees along that line of his view (9 deg right, 11 deg up; angles x 0.4 zoomed), traced from his eyes with the sight mask up to 3,000 units (game_inputs._b24h) | units / 3000 | 0 to 1 | sight |  |
| 8 | view distance: 0 deg ahead, 11 deg up | how far he sees along that line of his view (0 deg ahead, 11 deg up; angles x 0.4 zoomed), traced from his eyes with the sight mask up to 3,000 units (game_inputs._b24h) | units / 3000 | 0 to 1 | sight |  |
| 9 | view distance: 9 deg left, 11 deg up | how far he sees along that line of his view (9 deg left, 11 deg up; angles x 0.4 zoomed), traced from his eyes with the sight mask up to 3,000 units (game_inputs._b24h) | units / 3000 | 0 to 1 | sight |  |
| 10 | view distance: 20 deg left, 11 deg up | how far he sees along that line of his view (20 deg left, 11 deg up; angles x 0.4 zoomed), traced from his eyes with the sight mask up to 3,000 units (game_inputs._b24h) | units / 3000 | 0 to 1 | sight |  |
| 11 | view distance: 28 deg left, 11 deg up | how far he sees along that line of his view (28 deg left, 11 deg up; angles x 0.4 zoomed), traced from his eyes with the sight mask up to 3,000 units (game_inputs._b24h) | units / 3000 | 0 to 1 | sight |  |
| 12 | view distance: 40 deg left, 11 deg up | how far he sees along that line of his view (40 deg left, 11 deg up; angles x 0.4 zoomed), traced from his eyes with the sight mask up to 3,000 units (game_inputs._b24h) | units / 3000 | 0 to 1 | sight |  |
| 13 | view distance: 28 deg right, 0 deg level | how far he sees along that line of his view (28 deg right, 0 deg level; angles x 0.4 zoomed), traced from his eyes with the sight mask up to 3,000 units (game_inputs._b24h) | units / 3000 | 0 to 1 | sight |  |
| 14 | view distance: 9 deg right, 0 deg level | how far he sees along that line of his view (9 deg right, 0 deg level; angles x 0.4 zoomed), traced from his eyes with the sight mask up to 3,000 units (game_inputs._b24h) | units / 3000 | 0 to 1 | sight |  |
| 15 | view distance: 9 deg left, 0 deg level | how far he sees along that line of his view (9 deg left, 0 deg level; angles x 0.4 zoomed), traced from his eyes with the sight mask up to 3,000 units (game_inputs._b24h) | units / 3000 | 0 to 1 | sight |  |
| 16 | view distance: 28 deg left, 0 deg level | how far he sees along that line of his view (28 deg left, 0 deg level; angles x 0.4 zoomed), traced from his eyes with the sight mask up to 3,000 units (game_inputs._b24h) | units / 3000 | 0 to 1 | sight |  |
| 17 | view distance: 40 deg right, 11 deg down | how far he sees along that line of his view (40 deg right, 11 deg down; angles x 0.4 zoomed), traced from his eyes with the sight mask up to 3,000 units (game_inputs._b24h) | units / 3000 | 0 to 1 | sight |  |
| 18 | view distance: 28 deg right, 11 deg down | how far he sees along that line of his view (28 deg right, 11 deg down; angles x 0.4 zoomed), traced from his eyes with the sight mask up to 3,000 units (game_inputs._b24h) | units / 3000 | 0 to 1 | sight |  |
| 19 | view distance: 20 deg right, 11 deg down | how far he sees along that line of his view (20 deg right, 11 deg down; angles x 0.4 zoomed), traced from his eyes with the sight mask up to 3,000 units (game_inputs._b24h) | units / 3000 | 0 to 1 | sight |  |
| 20 | view distance: 9 deg right, 11 deg down | how far he sees along that line of his view (9 deg right, 11 deg down; angles x 0.4 zoomed), traced from his eyes with the sight mask up to 3,000 units (game_inputs._b24h) | units / 3000 | 0 to 1 | sight |  |
| 21 | view distance: 0 deg ahead, 11 deg down | how far he sees along that line of his view (0 deg ahead, 11 deg down; angles x 0.4 zoomed), traced from his eyes with the sight mask up to 3,000 units (game_inputs._b24h) | units / 3000 | 0 to 1 | sight |  |
| 22 | view distance: 9 deg left, 11 deg down | how far he sees along that line of his view (9 deg left, 11 deg down; angles x 0.4 zoomed), traced from his eyes with the sight mask up to 3,000 units (game_inputs._b24h) | units / 3000 | 0 to 1 | sight |  |
| 23 | view distance: 20 deg left, 11 deg down | how far he sees along that line of his view (20 deg left, 11 deg down; angles x 0.4 zoomed), traced from his eyes with the sight mask up to 3,000 units (game_inputs._b24h) | units / 3000 | 0 to 1 | sight |  |
| 24 | view distance: 28 deg left, 11 deg down | how far he sees along that line of his view (28 deg left, 11 deg down; angles x 0.4 zoomed), traced from his eyes with the sight mask up to 3,000 units (game_inputs._b24h) | units / 3000 | 0 to 1 | sight |  |
| 25 | view distance: 40 deg left, 11 deg down | how far he sees along that line of his view (40 deg left, 11 deg down; angles x 0.4 zoomed), traced from his eyes with the sight mask up to 3,000 units (game_inputs._b24h) | units / 3000 | 0 to 1 | sight |  |
| 26 | view distance: 28 deg right, 25 deg down | how far he sees along that line of his view (28 deg right, 25 deg down; angles x 0.4 zoomed), traced from his eyes with the sight mask up to 3,000 units (game_inputs._b24h) | units / 3000 | 0 to 1 | sight |  |
| 27 | view distance: 9 deg right, 25 deg down | how far he sees along that line of his view (9 deg right, 25 deg down; angles x 0.4 zoomed), traced from his eyes with the sight mask up to 3,000 units (game_inputs._b24h) | units / 3000 | 0 to 1 | sight |  |
| 28 | view distance: 9 deg left, 25 deg down | how far he sees along that line of his view (9 deg left, 25 deg down; angles x 0.4 zoomed), traced from his eyes with the sight mask up to 3,000 units (game_inputs._b24h) | units / 3000 | 0 to 1 | sight |  |
| 29 | view distance: 28 deg left, 25 deg down | how far he sees along that line of his view (28 deg left, 25 deg down; angles x 0.4 zoomed), traced from his eyes with the sight mask up to 3,000 units (game_inputs._b24h) | units / 3000 | 0 to 1 | sight |  |
| 30 | close wall distance at 0.0 deg | distance to the wall along a level ray from his origin at 0 deg from his facing (counted to the left), up to 256 units (the 512-unit ray's reading x 2, capped at 1) | units / 256 | 0 to 1 | sight |  |
| 31 | close wall distance at 22.5 deg | distance to the wall along a level ray from his origin at 22.5 deg from his facing (counted to the left), up to 256 units (the 512-unit ray's reading x 2, capped at 1) | units / 256 | 0 to 1 | sight |  |
| 32 | close wall distance at 45.0 deg | distance to the wall along a level ray from his origin at 45 deg from his facing (counted to the left), up to 256 units (the 512-unit ray's reading x 2, capped at 1) | units / 256 | 0 to 1 | sight |  |
| 33 | close wall distance at 67.5 deg | distance to the wall along a level ray from his origin at 67.5 deg from his facing (counted to the left), up to 256 units (the 512-unit ray's reading x 2, capped at 1) | units / 256 | 0 to 1 | map knowledge |  |
| 34 | close wall distance at 90.0 deg | distance to the wall along a level ray from his origin at 90 deg from his facing (counted to the left), up to 256 units (the 512-unit ray's reading x 2, capped at 1) | units / 256 | 0 to 1 | map knowledge |  |
| 35 | close wall distance at 112.5 deg | distance to the wall along a level ray from his origin at 112.5 deg from his facing (counted to the left), up to 256 units (the 512-unit ray's reading x 2, capped at 1) | units / 256 | 0 to 1 | map knowledge |  |
| 36 | close wall distance at 135.0 deg | distance to the wall along a level ray from his origin at 135 deg from his facing (counted to the left), up to 256 units (the 512-unit ray's reading x 2, capped at 1) | units / 256 | 0 to 1 | map knowledge |  |
| 37 | close wall distance at 157.5 deg | distance to the wall along a level ray from his origin at 157.5 deg from his facing (counted to the left), up to 256 units (the 512-unit ray's reading x 2, capped at 1) | units / 256 | 0 to 1 | map knowledge |  |
| 38 | close wall distance at 180.0 deg | distance to the wall along a level ray from his origin at 180 deg from his facing (counted to the left), up to 256 units (the 512-unit ray's reading x 2, capped at 1) | units / 256 | 0 to 1 | map knowledge |  |
| 39 | close wall distance at 202.5 deg | distance to the wall along a level ray from his origin at 202.5 deg from his facing (counted to the left), up to 256 units (the 512-unit ray's reading x 2, capped at 1) | units / 256 | 0 to 1 | map knowledge |  |
| 40 | close wall distance at 225.0 deg | distance to the wall along a level ray from his origin at 225 deg from his facing (counted to the left), up to 256 units (the 512-unit ray's reading x 2, capped at 1) | units / 256 | 0 to 1 | map knowledge |  |
| 41 | close wall distance at 247.5 deg | distance to the wall along a level ray from his origin at 247.5 deg from his facing (counted to the left), up to 256 units (the 512-unit ray's reading x 2, capped at 1) | units / 256 | 0 to 1 | map knowledge |  |
| 42 | close wall distance at 270.0 deg | distance to the wall along a level ray from his origin at 270 deg from his facing (counted to the left), up to 256 units (the 512-unit ray's reading x 2, capped at 1) | units / 256 | 0 to 1 | map knowledge |  |
| 43 | close wall distance at 292.5 deg | distance to the wall along a level ray from his origin at 292.5 deg from his facing (counted to the left), up to 256 units (the 512-unit ray's reading x 2, capped at 1) | units / 256 | 0 to 1 | map knowledge |  |
| 44 | close wall distance at 315.0 deg | distance to the wall along a level ray from his origin at 315 deg from his facing (counted to the left), up to 256 units (the 512-unit ray's reading x 2, capped at 1) | units / 256 | 0 to 1 | sight |  |
| 45 | close wall distance at 337.5 deg | distance to the wall along a level ray from his origin at 337.5 deg from his facing (counted to the left), up to 256 units (the 512-unit ray's reading x 2, capped at 1) | units / 256 | 0 to 1 | sight |  |
| 46 | cover: in cover | 1 when the line from his eyes to the enemy's eye is blocked; with the enemy noticed in view (his seen place) or believed under 5 s ago (the believed place, the rule's or the brain's), he alive, in a fight round; else 0 (game_inputs._b24h) | flag | 0 or 1 | memory |  |
| 47 | cover: step left | 1 when the line to the enemy's eye is blocked from his eyes moved left by up to 72 units (stopping 18 units short of a wall); with the enemy noticed in view (his seen place) or believed under 5 s ago (the believed place, the rule's or the brain's), he alive, in a fight round; else 0 (game_inputs._b24h) | flag | 0 or 1 | memory |  |
| 48 | cover: step right | 1 when the line to the enemy's eye is blocked from his eyes moved right by up to 72 units (stopping 18 units short of a wall); with the enemy noticed in view (his seen place) or believed under 5 s ago (the believed place, the rule's or the brain's), he alive, in a fight round; else 0 (game_inputs._b24h) | flag | 0 or 1 | memory |  |
| 49 | cover: step back | 1 when the line to the enemy's eye is blocked from his eyes moved back by up to 72 units (stopping 18 units short of a wall); with the enemy noticed in view (his seen place) or believed under 5 s ago (the believed place, the rule's or the brain's), he alive, in a fight round; else 0 (game_inputs._b24h) | flag | 0 or 1 | memory |  |

### splash places

where a rocket could splash an unseen believed enemy by a corner or a lip Made by `_in_splash_places`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | rocket lip: on | 0.65 x exp(-the belief's age / 1.5) when there is such a point; with the rocket launcher in his hand, the enemy out of view and believed under 2.5 s ago: the best of 8 points around the believed place (toward walls within 110 units) that is clear from his eyes and within 120 units of the believed place; 0 otherwise (game_inputs_belief._raim: _raim_lip) | weight | 0 to 0.65 | memory |  |
| 1 | rocket lip: yaw | degrees from his crosshair to that point, left-right / 30, clipped; with the rocket launcher in his hand, the enemy out of view and believed under 2.5 s ago: the best of 8 points around the believed place (toward walls within 110 units) that is clear from his eyes and within 120 units of the believed place; 0 otherwise (game_inputs_belief._raim: _raim_lip) | degrees / 30 | -1 to 1 | memory |  |
| 2 | rocket lip: pitch | the same, up-down / 15, clipped; with the rocket launcher in his hand, the enemy out of view and believed under 2.5 s ago: the best of 8 points around the believed place (toward walls within 110 units) that is clear from his eyes and within 120 units of the believed place; 0 otherwise (game_inputs_belief._raim: _raim_lip) | degrees / 15 | -1 to 1 | memory |  |
| 3 | rocket lip: splash overlap | 1 - its distance to the believed place / 120; with the rocket launcher in his hand, the enemy out of view and believed under 2.5 s ago: the best of 8 points around the believed place (toward walls within 110 units) that is clear from his eyes and within 120 units of the believed place; 0 otherwise (game_inputs_belief._raim: _raim_lip) | share | 0 to 1 | memory |  |

### keys held and waits

the frames each key must still be held, the walk key and the fire button held Made by `_in_keys_held_and_waits`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | ring finger (strafe left): time until free | the frames to wait before his next reading can change that key: (its hold of 4 frames - 1 - frames since it acted) / 4, at least 0, so 0.75 just after it acted and 0 once it can act (game_inputs._b30c) | frames / 4 (seconds / 0.1) | 0 to 0.75 | own state |  |
| 1 | middle finger (forward / back): time until free | the frames to wait before his next reading can change that key: (its hold of 4 frames - 1 - frames since it acted) / 4, at least 0, so 0.75 just after it acted and 0 once it can act (game_inputs._b30c) | frames / 4 (seconds / 0.1) | 0 to 0.75 | own state |  |
| 2 | index finger (strafe right): time until free | the frames to wait before his next reading can change that key: (its hold of 4 frames - 1 - frames since it acted) / 4, at least 0, so 0.75 just after it acted and 0 once it can act (game_inputs._b30c) | frames / 4 (seconds / 0.1) | 0 to 0.75 | own state |  |
| 3 | thumb (jump): time until free | the frames to wait before his next reading can change that key: (its hold of 4 frames - 1 - frames since it acted) / 4, at least 0, so 0.75 just after it acted and 0 once it can act (game_inputs._b30c) | frames / 4 (seconds / 0.1) | 0 to 0.75 | own state |  |
| 4 | little finger (crouch, walk): time until free | the frames to wait before his next reading can change that key: (its hold of 4 frames - 1 - frames since it acted) / 4, at least 0, so 0.75 just after it acted and 0 once it can act (game_inputs._b30c) | frames / 4 (seconds / 0.1) | 0 to 0.75 | own state |  |
| 5 | fire finger: time until free | the frames to wait before his next reading can change that key: (its hold of 4 frames - 1 - frames since it acted) / 4, at least 0, so 0.75 just after it acted and 0 once it can act (game_inputs._b30c) | frames / 4 (seconds / 0.1) | 0 to 0.75 | own state |  |
| 6 | weapon keys: time until free | for the weapon keys' own hold: the frames to wait before his next reading can change that key: (its hold of 4 frames - 1 - frames since it acted) / 4, at least 0, so 0.75 just after it acted and 0 once it can act (game_inputs._b30c) | frames / 4 (seconds / 0.1) | 0 to 0.75 | own state |  |
| 7 | walk key held | 1 while his little finger holds the walk key | flag | 0 or 1 | own state |  |
| 8 | fire button held | 1 while his fire finger holds the fire button | flag | 0 or 1 | own state |  |

## Outputs

The action's 13 columns (game_base2.ACTION_DIMS = (3, 3, 3, 61, 35, 2, 10, 2, 2, 2, 17, 2, 3)).

### 0. forward / back (3 choices)

- 0: back
- 1: neither
- 2: forward

### 1. strafe (3 choices)

- 0: left
- 1: neither
- 2: right

### 2. jump / crouch (3 choices)

- 0: neither
- 1: jump
- 2: crouch

### 3. turn (61 choices)

- 0: -60 deg a frame (+ left)
- 1: -30 deg a frame (+ left)
- 2: -21 deg a frame (+ left)
- 3: -15 deg a frame (+ left)
- 4: -13 deg a frame (+ left)
- 5: -11.2 deg a frame (+ left)
- 6: -9.5 deg a frame (+ left)
- 7: -8 deg a frame (+ left)
- 8: -7 deg a frame (+ left)
- 9: -6 deg a frame (+ left)
- 10: -5.3 deg a frame (+ left)
- 11: -4.6 deg a frame (+ left)
- 12: -4 deg a frame (+ left)
- 13: -3.6 deg a frame (+ left)
- 14: -3.2 deg a frame (+ left)
- 15: -2.75 deg a frame (+ left)
- 16: -2.35 deg a frame (+ left)
- 17: -2 deg a frame (+ left)
- 18: -1.7 deg a frame (+ left)
- 19: -1.45 deg a frame (+ left)
- 20: -1.2 deg a frame (+ left)
- 21: -1 deg a frame (+ left)
- 22: -0.82 deg a frame (+ left)
- 23: -0.65 deg a frame (+ left)
- 24: -0.5 deg a frame (+ left)
- 25: -0.35 deg a frame (+ left)
- 26: -0.25 deg a frame (+ left)
- 27: -0.17 deg a frame (+ left)
- 28: -0.1 deg a frame (+ left)
- 29: -0.03 deg a frame (+ left)
- 30: +0 deg a frame (+ left)
- 31: +0.03 deg a frame (+ left)
- 32: +0.1 deg a frame (+ left)
- 33: +0.17 deg a frame (+ left)
- 34: +0.25 deg a frame (+ left)
- 35: +0.35 deg a frame (+ left)
- 36: +0.5 deg a frame (+ left)
- 37: +0.65 deg a frame (+ left)
- 38: +0.82 deg a frame (+ left)
- 39: +1 deg a frame (+ left)
- 40: +1.2 deg a frame (+ left)
- 41: +1.45 deg a frame (+ left)
- 42: +1.7 deg a frame (+ left)
- 43: +2 deg a frame (+ left)
- 44: +2.35 deg a frame (+ left)
- 45: +2.75 deg a frame (+ left)
- 46: +3.2 deg a frame (+ left)
- 47: +3.6 deg a frame (+ left)
- 48: +4 deg a frame (+ left)
- 49: +4.6 deg a frame (+ left)
- 50: +5.3 deg a frame (+ left)
- 51: +6 deg a frame (+ left)
- 52: +7 deg a frame (+ left)
- 53: +8 deg a frame (+ left)
- 54: +9.5 deg a frame (+ left)
- 55: +11.2 deg a frame (+ left)
- 56: +13 deg a frame (+ left)
- 57: +15 deg a frame (+ left)
- 58: +21 deg a frame (+ left)
- 59: +30 deg a frame (+ left)
- 60: +60 deg a frame (+ left)

### 4. pitch (35 choices)

- 0: -20 deg a frame (+ down)
- 1: -12.5 deg a frame (+ down)
- 2: -8 deg a frame (+ down)
- 3: -6.5 deg a frame (+ down)
- 4: -5.2 deg a frame (+ down)
- 5: -4 deg a frame (+ down)
- 6: -3 deg a frame (+ down)
- 7: -2.4 deg a frame (+ down)
- 8: -1.9 deg a frame (+ down)
- 9: -1.4 deg a frame (+ down)
- 10: -1 deg a frame (+ down)
- 11: -0.7 deg a frame (+ down)
- 12: -0.48 deg a frame (+ down)
- 13: -0.3 deg a frame (+ down)
- 14: -0.18 deg a frame (+ down)
- 15: -0.1 deg a frame (+ down)
- 16: -0.03 deg a frame (+ down)
- 17: +0 deg a frame (+ down)
- 18: +0.03 deg a frame (+ down)
- 19: +0.1 deg a frame (+ down)
- 20: +0.18 deg a frame (+ down)
- 21: +0.3 deg a frame (+ down)
- 22: +0.48 deg a frame (+ down)
- 23: +0.7 deg a frame (+ down)
- 24: +1 deg a frame (+ down)
- 25: +1.4 deg a frame (+ down)
- 26: +1.9 deg a frame (+ down)
- 27: +2.4 deg a frame (+ down)
- 28: +3 deg a frame (+ down)
- 29: +4 deg a frame (+ down)
- 30: +5.2 deg a frame (+ down)
- 31: +6.5 deg a frame (+ down)
- 32: +8 deg a frame (+ down)
- 33: +12.5 deg a frame (+ down)
- 34: +20 deg a frame (+ down)

### 5. fire (2 choices)

- 0: fire up
- 1: fire held

### 6. weapon key (10 choices)

- 0: none (keep the weapon in hand)
- 1: switch to rl
- 2: switch to rg
- 3: switch to lg
- 4: switch to mg
- 5: switch to sg
- 6: switch to gl
- 7: switch to pg
- 8: switch to hmg
- 9: switch to g

### 7. walk (2 choices)

- 0: run
- 1: walk (keys at strength 58 of 127)

### 8. zoom (2 choices)

- 0: off
- 1: on (set to 0 for a network's seat: tests/names/findings.py)

### 9. lift the mouse (2 choices)

- 0: no
- 1: lift it off the pad (set down in the middle)

### 10. intention (goal) (17 choices)

- 0: none
- 1: MH
- 2: RA
- 3: RL
- 4: RG
- 5: LG
- 6: YA
- 7: YA2
- 8: EN
- 9: H1
- 10: H2
- 11: H3
- 12: H4
- 13: H5
- 14: H6
- 15: H7
- 16: H8

### 11. his legs (2 choices)

- 0: his own keys
- 1: the movement network drives (read every 4 frames)

### 12. his way (3 choices)

- 0: way 1
- 1: way 2
- 2: way 3
- (read by nothing: tests/names/findings.py)

## Goals

The intention's choices (INTENTS), read once every 40 frames per seat (staggered) and at once after a spawn; the target held 8.0 s (INTENT_HOLD).

| # | Goal | Where its way leads |
|---|---|---|
| 0 | none | no goal: no way |
| 1 | MH | the mega health (the nearest by way where there are several) |
| 2 | RA | the red armor |
| 3 | RL | the rocket launcher (the nearest by way) |
| 4 | RG | the railgun |
| 5 | LG | the lightning gun |
| 6 | YA | the yellow armor |
| 7 | YA2 | the second yellow armor |
| 8 | EN | the enemy: the way leads to the item's or holding place's goal nearest in seconds to where he believes the enemy is, not to the enemy (tests/known_faults.py) |
| 9 | H1 | holding place 1 of the map's list (sim/pro_holds/<map>.json, the file's order; the pros' data) |
| 10 | H2 | holding place 2 of the map's list (sim/pro_holds/<map>.json, the file's order; the pros' data) |
| 11 | H3 | holding place 3 of the map's list (sim/pro_holds/<map>.json, the file's order; the pros' data) |
| 12 | H4 | holding place 4 of the map's list (sim/pro_holds/<map>.json, the file's order; the pros' data) |
| 13 | H5 | holding place 5 of the map's list (sim/pro_holds/<map>.json, the file's order; the pros' data) |
| 14 | H6 | holding place 6 of the map's list (sim/pro_holds/<map>.json, the file's order; the pros' data) |
| 15 | H7 | holding place 7 of the map's list (sim/pro_holds/<map>.json, the file's order; the pros' data) |
| 16 | H8 | holding place 8 of the map's list (sim/pro_holds/<map>.json, the file's order; the pros' data) |

## Pay

The pay is booked by named term (info['pay_terms']); the terms sum to the pay on every frame (tests/names).

Terms: `jerk`, `weapon_switch`, `hop`, `blind_fire`, `move_round`, `course`, `fire_toggle`, `shot_price`, `blind_rocket`, `dmg_dealt`, `dmg_taken`, `high`, `rail`, `style`, `item_MH`, `item_RA`, `item_YA`, `item_flat_other`, `big_order`, `item_points`, `item_loss`, `items_other`, `item_seek`, `way`, `way_claw`, `speed`, `speed_run`, `intent_switch`, `runs`, `stack_diff`, `stack_keep`, `drops`, `know`, `frag`, `death`, `deaths_other`, `win_pay`, `watch`, `preaim`, `lg_quiet`, `win_part`, `item_decay`, `edge`, `cover`, `near_miss`, `contest`, `contest_sec`, `rail_pick`, `rail_line`.

### The [pay] values

| Name | Value | Description |
|---|---|---|
| BIG_ONCE | true | (code's note) (no note in the code) [on or off] |
| BIG_PICK | 0.1 | (code's note) STACK_DIFF > 0: frags a minute for his stack against the enemy's (health and armor, a dead player's 0): STACK_DIFF x (his - the enemy's) / 200, clampe ... [number] |
| BIG_PICK_SEQ | "0.10,0.06,0.05" | (code's note) in the life pays nothing (BIG_PICK's rules, held weapons too: a rail start's railgun is one of his). Paid to him only, nothing taken from the enemy (a ... [text] |
| CEDE_W | 0.0 | (code's note) ... the free pickup's charge; unset: 0.1 [weight]; from 3.0c's live file at its end (live_checks.json) |
| CONTEST | true | (code's note) and in possible sightlines'): RAIL_PICK_PAY (0.15, live) when he takes a railgun while he holds none, once a life, zero-sum as every item's pay (the t ... [on or off] |
| CONTEST_W | 0.0 | (code's note) (2.2c, CONTEST) the share of the item's pay full pressure moves; unset: 0.8 [weight]; from 3.0c's live file at its end (live_checks.json) |
| COST_FIRE_W | 0.0 | (code's note) (no note in the code) [weight]; from 3.0c's live file at its end (live_checks.json) |
| COST_JERK_W | 0.0 | (code's note) (no note in the code) [weight]; from 3.0c's live file at its end (live_checks.json) |
| COVER_PAY | 0.0 | (code's note) (no note in the code) [pay] |
| DMG_ENEMY_ONLY | true | (code's note) (no note in the code) [on or off] |
| DMG_REWARD | 0.005 | (code's note) (no note in the code) [number]; from 3.0c's live file at its end (live_checks.json) |
| DMG_TAKEN_W | 0.9 | (code's note) (no note in the code) [weight]; from 3.0c's live file at its end (live_checks.json) |
| EDGE_PAY | 0.0 | (code's note) (2.0b) the pay by the place, live; unset: 0 [pay] |
| FADE_V | 0.0 | (code's note) (no note in the code) [number]; from 3.0c's live file at its end (live_checks.json) |
| HIGH_PAY | 0.0 | (code's note) HIGH_PAY who stands higher (B-160: he fights from below; owner, 2026-10-09: 'fights from the low ground'): a hit from above counts for more, to the on ... [pay] |
| HIGH_Z | 128.0 | (code's note) (no note in the code) [game units] |
| INTENT_SEEK | 1.0 | (code's note) (no note in the code) [number] |
| ITEM_DECAY | 0.002 | (code's note) (no note in the code) [number]; from 3.0c's live file at its end (live_checks.json) |
| ITEM_FLAT | "MH:0.35,RA:0.30,YA:0.15" | (code's note) (no note in the code) [text]; from 3.0c's live file at its end (live_checks.json) |
| ITEM_LOSS | 0.5 | (code's note) (no note in the code) [number] |
| ITEM_PT_HI | 0.002 | (code's note) (no note in the code) [game units]; from 3.0c's live file at its end (live_checks.json) |
| ITEM_PT_LO | 0.004 | (code's note) stats['item_pt'] (points at or under 100, above 100, decayed: every seat). SM_PASS=1 (a counter only; with SM_ITEMS) a small place that is there, with ... [game units]; from 3.0c's live file at its end (live_checks.json) |
| ITEM_PT_MIX | 1.0 | (code's note) ITEM_PT_MIX (live; 1 by default) the fade into the table by the point: a pickup pays MIX x the table's + (1 - MIX) x ITEM_RATE_HP / _AR's, and the dec ... [number]; from 3.0c's live file at its end (live_checks.json) |
| ITEM_RATE_AR | 0.002 | (code's note) (no note in the code) [number]; from 3.0c's live file at its end (live_checks.json) |
| ITEM_RATE_HP | 0.0025 | (code's note) ITEM_RATE_HP, ITEM_RATE_AR (live) pay a point of health or armor actually gained, on every such item, bubbles and shards too; zero-sum: the enemy lose ... [number]; from 3.0c's live file at its end (live_checks.json) |
| ITEM_REWARD | 0.0 | (code's note) (no note in the code) [number] |
| ITEM_SEEK | 0.0 | (code's note) (no note in the code) [number] |
| JUDGE_ITEMS | "docs/runs/2.2/2.2b/items_22b.json" | (code's note) 'the judge just pays the head') the HEAD's win_raw reads the judge with the next mega's and red armor's race in it (sim/win_judge.py chance_items: the ... [text] |
| JUDGE_PAY | true | (code's note) (2.2b; the owner's correction, 11-17) JUDGE_PAY=1 with WIN_JUDGE and JUDGE_ITEMS: the PAID win part (WIN_ADD x the blend's win part, the hands' and ev ... [on or off] |
| JUMP_COST | 0.0 | (code's note) that does not buy speed is a small loss. Equilibrium: hop when it makes the way faster, not otherwise (each side alone pays its own; nothing passes be ... [pay] |
| JUMP_OVER_PAY | 0.5 | (code's note) (no note in the code) [pay] |
| LG_QUIET_COST | 0.0 | (code's note) Counters while it is on (the counted seats): stats['lg_quiet'] (LGQ_COLS), stats['lg_quiet_w'] (quiet frames, r > 0, by the weapon in hand), stats['lg ... [pay] |
| NEAR_MISS | true | (code's note) its shooter NEAR_PAY points of damage's pay (env.dmg_reward a point) times f, f = 1 at the splash's edge (the splash radius, its distance as the splas ... [on or off] |
| NEAR_OUT | 300.0 | (code's note) ... the outer distance (the pay is 0 there); unset: 300 [game units]; from 3.0c's live file at its end (live_checks.json) |
| NEAR_PAY | 0.0 | (code's note) (2.2b, NEAR_MISS) a full near miss's pay in points of damage; unset: 0 [pay]; from 3.0c's live file at its end (live_checks.json) |
| PACE_PAY | 0.0 | (code's note) 320 units a second he moves above running speed (held to one), while he is on the way to the item he chose, gains new ground on it at 60% of running p ... [pay] |
| PAY_SPLIT | true | (code's note) table, scale and rule as _game_step, its own chance as last 'paid', ws_p), never paid: info['win_shadow'], info['flat_frag'] (this frame's flat frag p ... [on or off] |
| PREAIM_PAY | 0.0 | (code's note) worth more than his (goals 2, 3 and 4: weapon use, positioning, counterplay). 0: off. A training switch. Counters always on (they read the state only: ... [pay]; ramped by 3.0c over updates 0 to 25 (0.05 -> 0): held here at its end |
| PREAIM_SHUT | 1.0 | (code's note) (no note in the code) [number] |
| RAIL_CHAIN | true | (code's note) about to come up (4 s), just taken (4 s)]: his bursts within CB_NEAR of an item) [on or off] |
| RAIL_FAR_HI | 800.0 | (code's note) (no note in the code) [game units] |
| RAIL_FAR_LO | 500.0 | (code's note) (no note in the code) [game units] |
| RAIL_FAR_PAY | 0.2 | (code's note) Equilibrium in self-play: each side is paid for its long rail hits what it pays for the other's, so a far rail fight is worth more to the one who wins ... [pay]; from 3.0c's live file at its end (live_checks.json) |
| RAIL_LINE_PAY | 0.0 | (code's note) ... the long line's; unset: 0.10 [pay]; from 3.0c's live file at its end (live_checks.json) |
| RAIL_PICK_PAY | 0.0 | (code's note) (2.2c, RAIL_CHAIN) the rail's pickup pay; unset: 0.15 [pay]; from 3.0c's live file at its end (live_checks.json) |
| RAIL_STREAK_CAP | 1.0 | (code's note) (no note in the code) [number] |
| RG_FAR_DIST | 700.0 | (code's note) (no note in the code) [game units] |
| RG_FAR_PRICE | 0.0 | (code's note) enemy is more than RG_FAR_DIST units away (3D, origin to origin, as RAIL_FAR_PAY measures it) costs this fixed price in place of SHOT_COST's (no scarc ... [number] |
| SHOT_W | "rl:0.5,gl:0,pg:0,rg:0.2,sg:0.5" | (code's note) (no note in the code) [text] |
| SPEED_PAY | 0.0 | (code's note) (no note in the code) [pay]; from 3.0c's live file at its end (live_checks.json) |
| SPEED_PAY_RUN | 0.4 | (code's note) ... its number in item runs (the same unless given) [number] |
| STACK_BARE | 0.25 | (code's note) (no note in the code) [number] |
| STACK_BARE_MAX | 1.0 | (code's note) (v0.3.1's pay, the owner 2026-10-15: 1 = a steady bleed, capped) [number] |
| STACK_LOW | 0.0 | (code's note) (no note in the code) [number] |
| STACK_PAY | 0.0 | (code's note) above 100 and armor (each counted to 100, half each), STACK_WPN for the big weapons in hand (rockets, lightning, rail: a third each). Costs: STACK_BAR ... [pay] |
| STACK_WPN | 0.0 | (code's note) (no note in the code) [number] |
| WATCH_PAY | 0.0 | (code's note) worse, so both learn to watch the openings the other comes out of and to come out of the ones not watched (goals 3 and 4: positioning, counterplay). 0 ... [pay]; ramped by 3.0c over updates 0 to 25 (0.03 -> 0): held here at its end |
| WIN_ADD | 0.33 | (code's note) (no note in the code) [number]; from 3.0c's live file at its end (live_checks.json) |
| WIN_END | true | (code's note) the judge reads at 0 s. (2) A limit frame (regulation's last, or an overtime period's last) with the score level that goes on into another period read ... [on or off] |
| WIN_GAIN | 1.0 | (code's note) (no note in the code) [number]; from 3.0c's live file at its end (live_checks.json) |
| WIN_JUDGE | "data/sim_runs/judge/judge_v060_wpn.npz" | (code's note) the owner's four axioms in its shape (a frag and damage dealt raise his chance, a death and damage taken lower it). It takes the place of win_chance.j ... [text] |
| WIN_PA | 2.7546 | (code's note) (no note in the code) [number] |
| WIN_PLG | 0.4485 | (code's note) (no note in the code) [number] |
| WIN_PRG | 0.2922 | (code's note) (no note in the code) [number] |
| WIN_PRL | 0.4277 | (code's note) (no note in the code) [number] |
| WIN_PS | 300.0 | (code's note) (no note in the code) [number] |
| WIN_SHADOW | true | (code's note) (no note in the code) [on or off] |
| WIN_SHAPE_G | 0.999 | (code's note) (no note in the code) [gate, 0 to 1] |
| WIN_SHAPE_K | 0.0 | (code's note) (no note in the code) [number]; from 3.0c's live file at its end (live_checks.json) |
| WIN_SHAPE_TAU | 32.5 | (code's note) (no note in the code) [s] |
| WIN_TAU | 32.5 | (code's note) (no note in the code) [s] |
| WIN_W | 0.0 | (code's note) (no note in the code) [weight]; from 3.0c's live file at its end (live_checks.json) |

## The per-player block (eyes, hand, keys)

Carried whole by a saved network (CLAUDE.md rule 10).

### [player.eyes]

| Name | Value | Description |
|---|---|---|
| ACQUIRE_MS | 175.0 | notice delay: an enemy who has just come into view is not reacted to before this [ms] |
| AIM2_CAP_ECC | 0.0 | the cap of the off-centre term [degrees]; ramped by 3.0c over updates 0 to 25 (2.8 -> 0): held here at its end |
| AIM2_CAP_SLIP | 0.0 | the cap of the slip term [degrees]; ramped by 3.0c over updates 0 to 25 (1.1 -> 0): held here at its end |
| AIM2_C_ECC | 0.0 | sight error per degree the enemy is off his view's centre, above AIM2_E0 [degrees per degree]; ramped by 3.0c over updates 0 to 25 (0.01 -> 0): held here at its end |
| AIM2_C_SLIP | 0.0 | sight error per degree a second of retinal slip above AIM2_S0 [degrees per degree/s]; ramped by 3.0c over updates 0 to 25 (0.007 -> 0): held here at its end |
| AIM2_E0 | 0.0 | off-centre angle below which it adds no error [degrees] |
| AIM2_FOCUS_GAIN | 0.0 | frames his focus takes off the read delay (0: none) [frames] |
| AIM2_FOCUS_SIG | 1.0 | the base sight error's factor while his focus lasts [factor]; ramped by 3.0c over updates 0 to 25 (0.7 -> 1): held here at its end |
| AIM2_S0 | 5.0 | retinal slip below which it adds no error [degrees/s] |
| AIM2_SMOOTH_K | 1.0 | factor on the view's inertia (MOUSE_SMOOTH, MOUSE_SMOOTH_FINE); 1: as measured [factor] |
| AIM2_SPLIT_W | 1.0 | share of the sight error kept out of his world picture (map memory, belief, lead geometry) [share, 0 to 1] |
| AIM2_W | 1.0 | blend of the slip and off-centre terms against the old speed term (1: the new terms only) [share, 0 to 1] |
| AIM3_FIX_TAU | 0.05 | how fast the off-centre term fades once he has noticed the enemy [s]; from 3.0c's live file at its end (live_checks.json) |
| AIM3_LEAD | 1.0 | the projectile lead (3.0c's build record: kept, 1) [share, 0 to 1]; from 3.0c's live file at its end (live_checks.json) |
| AIM3_PURSUIT_GAIN | 1.0 | the eye's gain following the enemy's bearing [factor]; from 3.0c's live file at its end (live_checks.json) |
| AIM3_PURSUIT_TAU | 0.1 | the eye's lag following the enemy's bearing [s]; from 3.0c's live file at its end (live_checks.json) |
| AIM3_RELOAD | 0.0 | extra jitter after a slow weapon's reload (0: none) [share, 0 to 1]; from 3.0c's live file at its end (live_checks.json) |
| AIM3_SIZE_A | 0.0 | the sight error's fixed part (times PERCEPT_SIGMA) [factor]; from 3.0c's live file at its end (live_checks.json) |
| AIM3_SIZE_B | 0.390625 | the sight error per degree of the enemy's apparent half width (times PERCEPT_SIGMA: 0.64 x 0.390625 = 0.25 half widths) [per degree]; ramped by 3.0c over updates 0 to 25 (0.49 -> 0.390625): held here at its end |
| AIM3_W | 1.0 | blend of the eye-pursuit slip and fixation terms against AIM2's (1: AIM3's only) [share, 0 to 1]; from 3.0c's live file at its end (live_checks.json) |
| AIM5_LEAD | 0.0 | the hitscan lead (3.0c's build record: none, 0) [share, 0 to 1] |
| FLINCH_MAX | 0.25 | the flinch's cap [degrees]; ramped by 3.0c over updates 0 to 25 (0 -> 0.25): held here at its end |
| FLINCH_PER_DMG | 0.008 | a hit throws his read of the enemy off by this per point of damage [degrees per point]; ramped by 3.0c over updates 0 to 25 (0 -> 0.008): held here at its end |
| FLINCH_TAU | 0.25 | how fast the flinch fades [s]; ramped by 3.0c over updates 0 to 25 (0.3 -> 0.25): held here at its end |
| PERCEPT_SIGMA | 0.64 | the sight error's scale: the error in where he sees the enemy, times the size term below [degrees] |
| PERCEPT_SPEED | 0.0 | more sight error per degree a second the enemy crosses his view (the old speed term; 0: none) [degrees per degree/s] |
| PERCEPT_SPEED_MAX | 1.5 | the cap of that speed term [degrees] |
| PERCEPT_SPEED_MAX_LG | 0.0 | the cap with the lightning gun in hand (0: the cap above) [degrees] |
| PERCEPT_SPEED_MAX_RG | 0.001 | the cap with the railgun in hand (0: the cap above) [degrees] |
| PERCEPT_TAU | 0.15 | how slowly the sight error drifts [s] |
| PROJ_NOTICE_MS | 100.0 | a projectile is noticed this long after it comes into view [ms] |
| PROJ_READ_MS | 100.0 | how old his read of a projectile's place and speed is [ms] |
| RANGE_TAU | 0.5 | how slowly the distance error drifts [s] |
| RANGE_WEBER | 0.0 | error in his read of the enemy's distance, a share of the distance (0: none) [share]; ramped by 3.0c over updates 0 to 25 (0.17 -> 0): held here at its end |
| REACT_MS | 100.0 | reaction delay: what he reads of an enemy already in view is this old [ms] |
| SURPRISE_MS | 0.0 | extra notice delay for an enemy who turns up far off the crosshair, unexpected (0: none) [ms] |
| VEL_DELAY_MS | 100.0 | how old his read of the enemy's speed is [ms] |
| VEL_MIN | 0.0 | the speed error's floor [game units/s]; ramped by 3.0c over updates 0 to 25 (30 -> 0): held here at its end |
| VEL_TAU | 0.3 | how slowly the speed error drifts [s] |
| VEL_WEBER | 0.0 | error in his read of the enemy's speed, a share of the speed (0: none) [share]; ramped by 3.0c over updates 0 to 25 (0.15 -> 0): held here at its end |

### [player.hand]

| Name | Value | Description |
|---|---|---|
| HB_BETA | 0.5 | ... widened by this per degree a frame of the command [Hz per degree/frame] |
| HB_CODIR | 1.0 | ... widened only while view and command turn the same way (1) or always (0) [share, 0 to 1]; ramped by 3.0c over updates 0 to 25 (0 -> 1): held here at its end |
| HB_FC | 4.0 | the hand's bandwidth stage: its corner frequency [Hz] |
| LEVEL_PULL | 1.0 | his pitch is times this every frame with no enemy in view (1: no pull toward level) [factor a frame]; from 3.0c's live file at its end (live_checks.json) |
| MOTOR_BASE | 0.015 | hand noise: plus this a frame [degrees] |
| MOTOR_NOISE | 0.05 | hand noise: this share of the view's movement a frame [share] |
| PAD_DEG | 600.0 | the mouse pad's width: the turn before he lifts the mouse [degrees]; ramped by 3.0c over updates 0 to 25 (240 -> 600): held here at its end |

### [player.keys]

| Name | Value | Description |
|---|---|---|
| FIRE_HOLD | 4 | the fire finger's hold after it acts [frames of 25 ms] |
| JUMP_EVERY | 1.0 | share of frames the jump key alone is read between the hand's readings (1: every frame) [share, 0 to 1] |
| KEY_BURST | 64.0 | the left hand's budget: key actions in a quick burst [key actions] |
| KEY_EVERY | 1.0 | the left hand (keys, weapon choice) is read every this many frames [frames] |
| KEY_RATE | 64.0 | ... and its budget refills at this many key actions a second [key actions/s] |
| KEY_SETS | true | work out, for each key output, the values that would have played as his draw did (the trainer scores a locked finger's frame as no choice; nothing plays by it) [on or off] |
| NO_WALK | false | the walk key does nothing [on or off] |

## Limits in the code (not settings)

| Name | Value |
|---|---|
| TURN_CAP | 30.0 |
| MOUSE_SMOOTH | 0.75 |
| MOUSE_SMOOTH_FINE | 0.2 |
| ZOOM | 0.4 |
| FINGER_HOLD | [4, 4, 4, 4, 4] |
| MOUSE_HOLD | [4, 6] |
| KEY_EVERY | 1 |
| INTENT_EVERY | 40 |
| LEGS_EVERY | 4 |
| HEAR | 800.0 |
| HEAR_EVT | 1200.0 |
| EAR_RANGE | 1000.0 |
| HUM_RANGE | 500.0 |
| FOCUS_SECS | 2.0 |
| FOCUS_REFILL | 0.25 |
| FOCUS_LOSS | 1 |
| UNSEEN | -1.0 |
| DT | 0.025 |
| view cone | 55 deg each side (22 zoomed): game_hand.fov |
| field of view | FOV_H 50 x FOV_V 37.5 deg |

## Names that do not do what they say

Findings of the names' suite (tests/names/findings.py):

- FINDING [pay] ITEM_FLAT = 'MH:0.35,RA:0.30,YA:0.15' (settings [pay]); the terms item_MH, item_RA, item_YA: the declaration says 'a flat pay for taking the mega, the red armor, the yellow armor'; the code holds nothing: in game_step._step_items the flat pay is the `elif` of the by-points pay, which is on whenever ITEM_RATE_HP, ITEM_RATE_AR or ITEM_PT_LO is above 0 (all three are), and every ITEM_FLAT item is a health or an armor; the terms item_MH / item_RA / item_YA hold the by-points pay (ITEM_PT_LO 0.004 a point up to 100, ITEM_PT_HI 0.002 above): the mega from 100 health pays 0.2, not 0.35. ITEM_FLAT is a non-zero setting that pays nothing (rule 7)
- FINDING [enemy; hits; what he knows of the enemy] damage he dealt since the enemy's spawn, own splash included; damage dealt this frame, own splash included; damage he dealt since the enemy's spawn, own splash included (second copy): the declaration says 'his own splash on himself included (game_step: dmg_life += dealt)'; the code holds the damage he dealt to the enemy only: every caller of _book leaves out v == i (game_weapons), so the damage book never holds (i, i) and a rocket at his own feet adds 0 to all three (and 0 to the damage-dealt pay) while it costs him health. Corrected wording: 'damage he dealt the enemy since the enemy's spawn' and 'damage he dealt the enemy this frame' (his own splash is not counted)
- FINDING [self] mouse speed: turn; mouse speed: pitch: the declaration says "his view's turn on this frame as his hand moved it (self.mv)"; the code holds the hand's smoothed command (mv, MOUSE_SMOOTH 0.75 a frame) / 30: the view itself turns by the hand's bandwidth stage (hb, HB_FC 4 Hz) plus noise, so on the first frame of a 15 deg command the input says 3.75 deg and the view turns 1.7
- FINDING [where the brain expects the enemy] the brain's enemy in 1 / 2 / 4 s: forward, left (6 inputs): the declaration says 'forward (left) in his yaw, from his eyes now'; the code holds the place turned by his yaw converted to radians twice: game_inputs._in_where_the_brain_expects_the_enemy takes F.yaw (already radians) through np.radians again, so the turn is yaw x pi / 180 radians (23 deg of yaw turns the place by 0.4 deg): forward and left are near the map's own x and y, not his facing. Up and distance are right. The code is wrong, not the words (a change in game/, not made here)
- FINDING [outputs] his way (action column 12, N_WAYS 3): the declaration says 'his way to his target: the shortest, the second, the third'; the code holds nothing: game_targets._step_target hands intend() wy_ = None, so the column is never read and env.way stays 0 (the seven 'ways' inputs that would show it are constant 0 too). An output switched off and kept (rule 7)
- FINDING [outputs] zoom (action column 8): the declaration says 'zoom: his view narrows to ZOOM (0.4)'; the code holds nothing for a network's seat: game_keys.limit_keys sets the column to 0 for every seat the network plays (ZOOM_OFF, folded on) before the fingers read it; only a scripted seat's zoom passes. An output switched off and kept (rule 7)

Known faults (tests/known_faults.py):

- KNOWN FAULT [a cache key of id()] in game/game_senses.py, _pvs_key: hearing's cache key holds id() of the state array, a value no two processes share
- KNOWN FAULT [close spawns at the build] in game/duel_env_ffa.py, new_game (CLOSE_P_FIRST = 1.0): the game is built with close_p 1.0 and set to CLOSE_P 0 a moment later, so the spawns drawn during the build use 1.0
- KNOWN FAULT [coming or going constant 0] in game/game_senses.py, hear (close = zeros): stores a closing speed of 0 for every sound: 'hearing: coming or going' is 0 on every frame
- KNOWN FAULT [dead stores and a check that checks nothing] in game_hand._step_keys_mouse_and_weapon (sm twice), game_senses._step_sight_and_hearing (heard twice), step (prev_nc, wy_ always None, took_f, _nn_spd), the set-up (vel_frames, pvs, je_rng twice), _setup_hand_and_hops (assert not False or ...): the first value is overwritten unread; the assert always passes
- KNOWN FAULT [every enemy death is known] in game/game_senses.py, note_death: every death of the enemy is known to him wherever it happens (as the game's frag message tells it): 'enemy's last death known' and its clock
- KNOWN FAULT [gauntlet ammo constant 0] in game/inputs_groups.py, _in_weapons (AMMO_MAX for the gauntlet 1); no spawn, pickup, pack or drop gives it ammo: 'ammo: gauntlet' is 0 on every frame
- KNOWN FAULT [mega and red armor flags by hearing only] in game/game_senses.py, note_pickup: 'enemy has the mega health / red armor' is set for a listener within earshot of the pickup, seen or not; a pickup seen from beyond earshot does not set it (the count 'times he took ...' counts seen or heard)
- KNOWN FAULT [noise near a believed enemy is not delayed] in game/game_senses.py, note_noise: tests the last known places (known2) as they stand when it runs: the enemy's true place one frame (25 ms) old, not as old as his reaction time; the belief's clock (v02_bt < 3 s) is the delayed one
- KNOWN FAULT [one game a process] in game/duel_env_ffa.py and the engine library (data's qsim.dll): a second game built in the same process plays differently from the first (the library keeps its parameters between worlds)
- KNOWN FAULT [the enemy goal leads to an item] in game/game_targets.py, _trip_goal (STATE.md: known faults left in the teacher's stack): the goal 'EN' (the enemy) leads to the route goal nearest in seconds to where he believes the enemy is: an item's place or a holding place, not the enemy (the route field has no row for an arbitrary point)
- KNOWN FAULT [the line is rail and lightning only] in game/game_senses.py, note_shots (the trail): the enemy's shot line is recorded for the railgun and the lightning gun only, not for bullets (renamed at step 2 from 'bullet, rail or lightning line' to 'rail or lightning line')
- KNOWN FAULT [the numbers depend on numpy and scipy] in the nav fields' nearest-point tree (scipy.spatial.cKDTree): another numpy / scipy answers other distances and nodes: the game is not the same game
- KNOWN FAULT [ways constant 0] in game/game_inputs.py, _in_ways: returns its zeros before computing: the seven 'ways' inputs are 0 on every frame (the dead code after the return would give his way as a one-hot, the second and third ways' extra seconds / 5 and whether each differs)
