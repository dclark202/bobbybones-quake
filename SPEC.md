# SPEC: what actually plays

Written by `tools/spec_writer.py` from the code and `settings/game.toml`; do not edit by hand (`--check` compares).
Inputs, outputs, goals, pay, the hand's and the senses' limits, and the names known not to do what they say.

## Inputs

45 groups, 918 inputs (game/inputs_declared.py). Senses: sight, hearing, own state, memory, map knowledge, truth.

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
| 0 | noticed in view | 1 when the enemy was noticed in view: inside his 55 deg view cone (22 deg zoomed), within 4,000 units, a clear line to 8 units above his origin, for 3 frames; read as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent), so first set 175 ms after he came into view (game_step senses; observe: opp_hist). The whole group is 0 once 5 s have passed since he last noticed or heard the enemy. | flag | 0 or 1 | sight |  |
| 1 | seen or heard recently | exp(- seconds since he last noticed the enemy in view or heard his footstep or jump within 800 units, where the game would send the sound (PVS); a footstep within 700 with the lightning gun in his hand, 500 while he fires it), as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent). The whole group is 0 once 5 s have passed since he last noticed or heard the enemy. | exp(-seconds) | 0 to 1 | sight |  |
| 2 | last known position: forward | the enemy's place as he last knew it, forward component from his origin, turned to his facing: exact while noticed in view (as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent)), or the place a sound put him at (about 3 deg and 10% of distance off) when only heard. The whole group is 0 once 5 s have passed since he last noticed or heard the enemy. | thousands of units | about -4 to 4 (not clipped) | sight |  |
| 3 | last known position: left | the enemy's place as he last knew it, left component from his origin, turned to his facing: exact while noticed in view (as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent)), or the place a sound put him at (about 3 deg and 10% of distance off) when only heard. The whole group is 0 once 5 s have passed since he last noticed or heard the enemy. | thousands of units | about -4 to 4 (not clipped) | sight |  |
| 4 | last known position: up | the enemy's place as he last knew it, up component from his origin, turned to his facing: exact while noticed in view (as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent)), or the place a sound put him at (about 3 deg and 10% of distance off) when only heard. The whole group is 0 once 5 s have passed since he last noticed or heard the enemy. | thousands of units | about -4 to 4 (not clipped) | sight |  |
| 5 | velocity: forward | the enemy's velocity 100 ms ago (where his PREDICTS_ENEMY_RIGHT is on, never newer than his sight of him: 125 ms once his 2 s of focus are spent), forward component, turned to his facing now; only while noticed in view, else 0. The whole group is 0 once 5 s have passed since he last noticed or heard the enemy. | 1/400 of units per second | about -3 to 3 (not clipped) | sight |  |
| 6 | velocity: left | the enemy's velocity 100 ms ago (where his PREDICTS_ENEMY_RIGHT is on, never newer than his sight of him: 125 ms once his 2 s of focus are spent), left component, turned to his facing now; only while noticed in view, else 0. The whole group is 0 once 5 s have passed since he last noticed or heard the enemy. | 1/400 of units per second | about -3 to 3 (not clipped) | sight |  |
| 7 | velocity: up | the enemy's velocity 100 ms ago (where his PREDICTS_ENEMY_RIGHT is on, never newer than his sight of him: 125 ms once his 2 s of focus are spent), up component, turned to his facing now; only while noticed in view, else 0. The whole group is 0 once 5 s have passed since he last noticed or heard the enemy. | 1/400 of units per second | about -3 to 3 (not clipped) | sight |  |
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
| 29 | damage he dealt the enemy since the enemy's spawn | points he dealt the enemy since the enemy last spawned, kept for his whole life however long ago he was seen or heard, / 200, capped at 2, as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent); the count adds every point of his hits on the enemy, his own splash on himself not counted (game_weapons: _book never books a hit of his on himself; game_step.step: dmg_life += dealt) | points / 200 | 0 to 2 | memory |  |
| 30 | enemy crouched | 1 when the enemy was crouched at the sighting, as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent); only while noticed in view (game_inputs._fight: _enemy_as_seen) | flag | 0 or 1 | sight |  |
| 31 | enemy in the air | 1 when the enemy was in the air at the sighting, as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent); only while noticed in view (game_inputs._fight: _enemy_as_seen) | flag | 0 or 1 | sight |  |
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

the weapon in his hand, the weapons he owns, their ammunition (the gauntlet has none) Made by `_in_weapons`.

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
| 5 | his frags this round | his frags this round / 10, capped at 2 | frags / 10 | up to 2; below 0 after deaths by his own hand or the world, each a frag off (in a whole 10 minute game only; a training round counts none) | own state |  |
| 6 | enemy frags this round | the enemy's frags this round (the best of the others) / 10, capped at 2 | frags / 10 | up to 2; below 0 after deaths by their own hand or the world, each a frag off (in a whole 10 minute game only; a training round counts none) | own state |  |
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
| 16 | ceiling: up and ahead | distance to what is above along a ray from his eyes 45 deg up and ahead, up to 512 units; -1 when that direction is outside his field of view (37.5 deg up or down of his view: this direction is in view while he looks up between 7.5 and 82.5 deg) | units / 512 | -1, or 0 to 1 | sight |  |
| 17 | long distance at 0 deg | distance to the wall along a level ray from his origin at 0 deg from his facing, up to 2,000 units; -1 when outside his field of view (50 deg each side, 20 zoomed; -1 also when he looks more than 37.5 deg, 15 zoomed, up or down) | units / 2000 | -1, or 0 to 1 | sight |  |
| 18 | long distance at 45 deg | distance to the wall along a level ray from his origin at 45 deg from his facing, up to 2,000 units; -1 when outside his field of view (50 deg each side, 20 zoomed; -1 also when he looks more than 37.5 deg, 15 zoomed, up or down) | units / 2000 | -1, or 0 to 1 | sight |  |
| 19 | long distance at 315 deg | distance to the wall along a level ray from his origin at 315 deg from his facing, up to 2,000 units; -1 when outside his field of view (50 deg each side, 20 zoomed; -1 also when he looks more than 37.5 deg, 15 zoomed, up or down) | units / 2000 | -1, or 0 to 1 | sight |  |

### hits

the hits he dealt and took, as the game's hit sounds tell him Made by `_in_hits`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | damage he dealt the enemy this frame | the points of damage his hits did to the enemy on the frame as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent), his own splash on himself not counted, / 100, capped at 2 (game_step: fb) | points / 100 | 0 to 2 | own state |  |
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
| 4 | enemy has the mega health | 1 when he heard the enemy take the mega health (heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun)), or, for a seat whose ENEMY_ITEM_SEEN is on (3.0d), saw him take it (the enemy noticed in view), since the enemy's last spawn; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | hearing |  |
| 5 | enemy has the red armor | 1 when he heard the enemy take the red armor (heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun)), or, for a seat whose ENEMY_ITEM_SEEN is on (3.0d), saw him take it (the enemy noticed in view), since the enemy's last spawn; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | hearing |  |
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
| 6 | coming or going | how fast the true distance between him and the maker of the last heard sound shrank since that player's previous sound (+ coming, - going), units a second, plus an error of sd 80 units a second drawn once a sound; 0 when that player made no sound in the second before, and 0 for a seat whose per-player setting HEAR_TREND is off (3.0c's game); for 3 s after the last heard sound, else 0; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) (game/hearing_trend.py) | units/s / 400 | -1.5 to 1.5 | hearing |  |
| 7 | trend known | 1 when 'coming or going' holds a trend: the last heard sound's maker made another sound in the second before it (a weapon's hum, heard every frame, gives a trend all the time); 0 when there is no trend yet (no such earlier sound, or nothing heard in the last 3 s) (docs/design/MELD.md section 7: 'a flag that is 0 when there is no trend yet'); 0 for a seat whose HEAR_TREND is off; as old as his reaction time (game/hearing_trend.py) | flag | 0 or 1 | hearing |  |
| 8 | railgun hum | 1 when the last sound he heard was the hum of an enemy holding the railgun within 500 units (PVS), under 0.5 s ago; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | hearing |  |
| 9 | lightning gun hum | 1 when the last sound he heard was the hum of an enemy holding the lightning gun within 500 units (PVS), under 0.5 s ago; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | hearing |  |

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
| 0 | chosen way: travel time | seconds of way from where he stands to his target, / 10, capped at 2: the item of his intention (the nearest by way of its kind), a holding place (the pros'), or with the enemy as intention the item or holding place nearest in seconds to where he believes the enemy is (a seat whose ENEMY_WAY is off, 3.0c) or the standing point nearest that place itself (ENEMY_WAY on, 3.0d: game/enemy_way.py); along the walking map with the pros' open jumps (JUMP_OPEN); 0 with no target or way (game_targets._intent, _trip_goal) | seconds / 10 | 0 to 2 | map knowledge | yes |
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
| 0 | meeting point: crosshair error left-right, coarse | degrees from his crosshair to that meeting point, left-right (+ left), / 30, clipped; with the rocket launcher or plasma gun in his hand and the enemy noticed in view: where a rocket (1,000 u/s) or plasma ball (2,000 u/s) fired now meets the enemy, from the enemy's seen place moved on by his velocity (100 ms old) over one reaction time and the flight (falling if in the air, never through the floor), plus his sight error's offset; where his PREDICTS_ENEMY_RIGHT is on, the enemy's path and the game's own shot (game/enemy_ahead.py); 0 otherwise (game_inputs_belief._v14) | degrees / 30 | -1 to 1 | sight |  |
| 1 | meeting point: crosshair error left-right, fine | degrees from his crosshair to that meeting point, left-right (+ left), / 2, clipped; with the rocket launcher or plasma gun in his hand and the enemy noticed in view: where a rocket (1,000 u/s) or plasma ball (2,000 u/s) fired now meets the enemy, from the enemy's seen place moved on by his velocity (100 ms old) over one reaction time and the flight (falling if in the air, never through the floor), plus his sight error's offset; where his PREDICTS_ENEMY_RIGHT is on, the enemy's path and the game's own shot (game/enemy_ahead.py); 0 otherwise (game_inputs_belief._v14) | degrees / 2 | -1 to 1 | sight |  |
| 2 | meeting point: crosshair error up-down, coarse | degrees from his crosshair to that meeting point, up-down (+ below), / 15, clipped; with the rocket launcher or plasma gun in his hand and the enemy noticed in view: where a rocket (1,000 u/s) or plasma ball (2,000 u/s) fired now meets the enemy, from the enemy's seen place moved on by his velocity (100 ms old) over one reaction time and the flight (falling if in the air, never through the floor), plus his sight error's offset; where his PREDICTS_ENEMY_RIGHT is on, the enemy's path and the game's own shot (game/enemy_ahead.py); 0 otherwise (game_inputs_belief._v14) | degrees / 15 | -1 to 1 | sight |  |
| 3 | meeting point: crosshair error up-down, fine | degrees from his crosshair to that meeting point, up-down (+ below), / 2, clipped; with the rocket launcher or plasma gun in his hand and the enemy noticed in view: where a rocket (1,000 u/s) or plasma ball (2,000 u/s) fired now meets the enemy, from the enemy's seen place moved on by his velocity (100 ms old) over one reaction time and the flight (falling if in the air, never through the floor), plus his sight error's offset; where his PREDICTS_ENEMY_RIGHT is on, the enemy's path and the game's own shot (game/enemy_ahead.py); 0 otherwise (game_inputs_belief._v14) | degrees / 2 | -1 to 1 | sight |  |
| 4 | the shot's flight time | the shot's flight time to the meeting point / 1.5, clipped; with the rocket launcher or plasma gun in his hand and the enemy noticed in view: where a rocket (1,000 u/s) or plasma ball (2,000 u/s) fired now meets the enemy, from the enemy's seen place moved on by his velocity (100 ms old) over one reaction time and the flight (falling if in the air, never through the floor), plus his sight error's offset; where his PREDICTS_ENEMY_RIGHT is on, the enemy's path and the game's own shot (game/enemy_ahead.py); 0 otherwise (game_inputs_belief._v14) | seconds / 1.5 | 0 to 2 | sight |  |
| 5 | the floor under the meeting point lies below it by | degrees between the meeting point (the middle of the enemy's box, so about 1 at 100 units and 0.2 at 500 with him on the ground) and the floor under it as seen from his eyes / 15, clipped (1 with no floor within 1,024 units); with the rocket launcher or plasma gun in his hand and the enemy noticed in view: where a rocket (1,000 u/s) or plasma ball (2,000 u/s) fired now meets the enemy, from the enemy's seen place moved on by his velocity (100 ms old) over one reaction time and the flight (falling if in the air, never through the floor), plus his sight error's offset; where his PREDICTS_ENEMY_RIGHT is on, the enemy's path and the game's own shot (game/enemy_ahead.py); 0 otherwise (game_inputs_belief._v14) | degrees / 15 | 0 to 1 | sight |  |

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

with the grenade launcher: how far his view is from the arc that lands a grenade on the believed enemy (where his PREDICTS_ENEMY_RIGHT is on and the enemy in view: on him where he will be when it gets there, game/enemy_ahead.py) Made by `_in_grenade_arc`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | grenade arc: view error left-right, coarse | degrees from his view to that view, left-right (+ left), / 30, clipped; with the grenade launcher in his hand, alive, the enemy noticed in view or last noticed or heard under 3 s ago, and a low arc that reaches: the view that lands a grenade (700 u/s, gravity 800, the game's 0.2 loft) at the feet of the enemy's known place (where his PREDICTS_ENEMY_RIGHT is on and the enemy noticed in view: on the middle of his box where he will be when it gets there); 0 otherwise (game_inputs_belief._v15) | degrees / 30 | -1 to 1 | sight |  |
| 1 | grenade arc: view error left-right, fine | degrees from his view to that view, left-right (+ left), / 2, clipped; with the grenade launcher in his hand, alive, the enemy noticed in view or last noticed or heard under 3 s ago, and a low arc that reaches: the view that lands a grenade (700 u/s, gravity 800, the game's 0.2 loft) at the feet of the enemy's known place (where his PREDICTS_ENEMY_RIGHT is on and the enemy noticed in view: on the middle of his box where he will be when it gets there); 0 otherwise (game_inputs_belief._v15) | degrees / 2 | -1 to 1 | sight |  |
| 2 | grenade arc: view error up-down, coarse | degrees from his view to that view, up-down (+ below), / 15, clipped; with the grenade launcher in his hand, alive, the enemy noticed in view or last noticed or heard under 3 s ago, and a low arc that reaches: the view that lands a grenade (700 u/s, gravity 800, the game's 0.2 loft) at the feet of the enemy's known place (where his PREDICTS_ENEMY_RIGHT is on and the enemy noticed in view: on the middle of his box where he will be when it gets there); 0 otherwise (game_inputs_belief._v15) | degrees / 15 | -1 to 1 | sight |  |
| 3 | grenade arc: view error up-down, fine | degrees from his view to that view, up-down (+ below), / 2, clipped; with the grenade launcher in his hand, alive, the enemy noticed in view or last noticed or heard under 3 s ago, and a low arc that reaches: the view that lands a grenade (700 u/s, gravity 800, the game's 0.2 loft) at the feet of the enemy's known place (where his PREDICTS_ENEMY_RIGHT is on and the enemy noticed in view: on the middle of his box where he will be when it gets there); 0 otherwise (game_inputs_belief._v15) | degrees / 2 | -1 to 1 | sight |  |
| 4 | the grenade's flight time | its flight time / 1.5, clipped; with the grenade launcher in his hand, alive, the enemy noticed in view or last noticed or heard under 3 s ago, and a low arc that reaches: the view that lands a grenade (700 u/s, gravity 800, the game's 0.2 loft) at the feet of the enemy's known place (where his PREDICTS_ENEMY_RIGHT is on and the enemy noticed in view: on the middle of his box where he will be when it gets there); 0 otherwise (game_inputs_belief._v15) | seconds / 1.5 | 0 to 2 | sight |  |
| 5 | the grenade reaches | 1 when the low arc reaches; with the grenade launcher in his hand, alive, the enemy noticed in view or last noticed or heard under 3 s ago, and a low arc that reaches: the view that lands a grenade (700 u/s, gravity 800, the game's 0.2 loft) at the feet of the enemy's known place (where his PREDICTS_ENEMY_RIGHT is on and the enemy noticed in view: on the middle of his box where he will be when it gets there); 0 otherwise (game_inputs_belief._v15) | flag | 0 or 1 | sight |  |

### game left and his noise

the share of the round or game left, the noise he made Made by `_in_game_left_and_his_noise`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | share of the time left | the share of the round's length still to play (in a whole game: of its 600 s; on a server: of its time limit) (game_inputs_belief._v02) | share | 0 to 1 | own state |  |
| 1 | how loud he has been | a fading count of his own noise over about the last 3 s: a frame of running steps (over 150 u/s, on the ground, not crouched) adds 1/120, a shot (not the gauntlet), a jump or a landing 8/120; capped at 1 (game_senses.note_noise) | share | 0 to 1 | own state |  |
| 2 | made a noise near a believed enemy | 1 when in the last second he made a noise (steps, shot, jump, landing) while he believed an enemy within 1,000 units (noticed or heard in the last 3 s by the reaction-delayed clock) of the last known place of the enemy at the end of the frame before (a seat whose NOISE_DELAYED is off, 3.0c) or as old as his reaction time (NOISE_DELAYED on, 3.0d) | flag | 0 or 1 | memory |  |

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
| 5 | damage he dealt the enemy since the enemy's spawn (second copy) | the same number as the enemy group's 'damage he dealt the enemy since the enemy's spawn': points he dealt the enemy since the enemy last spawned, his own splash on himself not counted, / 200, capped at 2; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | points / 200 | 0 to 2 | memory |  |
| 6 | seconds since his life began | seconds since the enemy's last death (with none, since the round began) / 60, capped at 1; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | seconds / 60 | 0 to 1 | memory |  |
| 7 | his last death is known | 1 once the enemy has died this round; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | memory |  |
| 8 | times he took the mega health this life | how many times he noticed (in view) or heard (heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun)) the enemy take the mega health since the enemy's last spawn, / 2, capped at 1; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | count / 2 | 0 to 1 | memory |  |
| 9 | times he took the red armor this life | how many times he noticed (in view) or heard (heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun)) the enemy take the red armor since the enemy's last spawn, / 2, capped at 1; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | count / 2 | 0 to 1 | memory |  |
| 10 | times he took a yellow or green armor this life | how many times he noticed (in view) or heard (heard within 1,200 units where the game would send the sound (the map's PVS; shorter while he fires the lightning gun)) the enemy take a yellow or green armor since the enemy's last spawn, / 2, capped at 1; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | count / 2 | 0 to 1 | memory |  |
| 11 | seen with rockets this life | 1 when he has noticed the enemy holding the rocket launcher since the enemy's last spawn (the same flag as the memory group's); as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | memory |  |
| 12 | seen with rail this life | 1 when he has noticed the enemy holding the railgun since the enemy's last spawn (the same flag as the memory group's); as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | memory |  |
| 13 | seen with lightning this life | 1 when he has noticed the enemy holding the lightning gun since the enemy's last spawn (the same flag as the memory group's); as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) | flag | 0 or 1 | memory |  |
| 14 | a place is believed | 1 when he believes a place for the enemy: under 20 s since he last noticed him or heard his footstep or jump (a shot, a hum, a pickup, pain or a teleporter does not count here) (a clock read his reaction time plus a frame late, 125 ms), not across a round's start or the enemy's death (game_inputs_belief._v02) | flag | 0 or 1 | memory |  |
| 15 | believed place: forward | the believed place: the enemy's last known place (exact when seen, a reaction time old; the place of a footstep or jump he heard) plus his last read velocity times up to 1 s (where his PREDICTS_ENEMY_RIGHT is on, after a sight of him: on his path, falling and stopped by walls, game/enemy_ahead.py), forward component from his origin, turned to his facing, / 1,500, clipped; 0 with nothing believed | 1/1500 of units | -2 to 2 | memory |  |
| 16 | believed place: left | the believed place: the enemy's last known place (exact when seen, a reaction time old; the place of a footstep or jump he heard) plus his last read velocity times up to 1 s (where his PREDICTS_ENEMY_RIGHT is on, after a sight of him: on his path, falling and stopped by walls, game/enemy_ahead.py), left component from his origin, turned to his facing, / 1,500, clipped; 0 with nothing believed | 1/1500 of units | -2 to 2 | memory |  |
| 17 | believed place: up | the believed place: the enemy's last known place (exact when seen, a reaction time old; the place of a footstep or jump he heard) plus his last read velocity times up to 1 s (where his PREDICTS_ENEMY_RIGHT is on, after a sight of him: on his path, falling and stopped by walls, game/enemy_ahead.py), up component from his origin, turned to his facing, / 1,500, clipped; 0 with nothing believed | 1/1500 of units | -2 to 2 | memory |  |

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
| 3 | backstop: against the enemy | the burst's distance less the enemy's distance (his known place; where his PREDICTS_ENEMY_RIGHT is on, where he will be when that rocket gets there) / 500, clipped (below 0: it bursts before him); with the rocket launcher in his hand, alive (game_inputs_belief._raim) and the enemy noticed in view | units / 500 | -1 to 1 | sight |  |
| 4 | backstop: splash on him | 1 - the distance from that burst point to the enemy / 120 (the splash radius), clipped, when the trace hit something; with the rocket launcher in his hand, alive (game_inputs_belief._raim) and the enemy noticed in view (his seen place with the sight error; where his PREDICTS_ENEMY_RIGHT is on, by the splash rule of the game instead: 1 - the distance from where that rocket bursts to his box then / 120, 1 when it bursts on him, 0 behind a wall), or, the enemy out of view, a believed place under 2.5 s old: then weighted 0.65 x exp(-age / 1.5) (to the believed place) | share | 0 to 1 | sight |  |
| 5 | floor point: on | 1 with the rocket launcher in his hand, alive (game_inputs_belief._raim) and the enemy noticed in view; or, the enemy out of view, a believed place under 2.5 s old: then weighted 0.65 x exp(-age / 1.5), when the floor point under the believed place is clear from his eyes (the enemy in view: 1 whether the line to it is clear or not, see the input floor point: clear) | share | 0 to 1 | sight |  |
| 6 | floor point: yaw coarse | degrees from his crosshair to the floor point, left-right / 30, clipped: in view, the floor under where the enemy's feet will be when a rocket fired now gets there (his velocity 100 ms old, falling if in the air; where his PREDICTS_ENEMY_RIGHT is on, on the enemy's path, game/enemy_ahead.py, else without the sight delay), with the sight error's offset; believed, the floor under the believed place, without one (this and the next six 0 when the line to it is not clear); with the rocket launcher in his hand, alive (game_inputs_belief._raim) | degrees / 30 | -1 to 1 | sight |  |
| 7 | floor point: yaw fine | the same / 2, clipped; with the rocket launcher in his hand, alive (game_inputs_belief._raim) | degrees / 2 | -1 to 1 | sight |  |
| 8 | floor point: pitch coarse | the same, up-down / 15, clipped; with the rocket launcher in his hand, alive (game_inputs_belief._raim) | degrees / 15 | -1 to 1 | sight |  |
| 9 | floor point: pitch fine | the same, up-down / 2, clipped; with the rocket launcher in his hand, alive (game_inputs_belief._raim) | degrees / 2 | -1 to 1 | sight |  |
| 10 | floor point: floor found | 1 when a floor lies within 1,024 units under that place; with the rocket launcher in his hand, alive (game_inputs_belief._raim) and the enemy noticed in view, or believed as for 'floor point: on' | flag | 0 or 1 | sight |  |
| 11 | floor point: his height over it | the enemy's feet above that floor by then (in view) or the believed place's (believed) / 200, clipped; with the rocket launcher in his hand, alive (game_inputs_belief._raim) | units / 200 | 0 to 2 | sight |  |
| 12 | floor point: flight | the rocket's flight time to it / 1.5, clipped; with the rocket launcher in his hand, alive (game_inputs_belief._raim) | seconds / 1.5 | 0 to 2 | sight |  |
| 13 | floor point: clear | 1 when the line from his eyes to the floor point is clear (where his PREDICTS_ENEMY_RIGHT is on: a rocket fired at it, his sight error in it, bursts within 30 units of it); with the rocket launcher in his hand, alive (game_inputs_belief._raim) and the enemy noticed in view, or believed as for 'floor point: on' | flag | 0 or 1 | sight |  |
| 14 | wall by him: found | 1 when a wall lies within 192 units of the floor point (8 level traces 24 units above that floor, however high over it the enemy is); with the rocket launcher in his hand, alive (game_inputs_belief._raim) and the enemy noticed in view | flag | 0 or 1 | sight |  |
| 15 | wall by him: direction sin | sine of the bearing from that place to the nearest wall, against his own facing; with the rocket launcher in his hand, alive (game_inputs_belief._raim) and the enemy noticed in view | sine | -1 to 1 | sight |  |
| 16 | wall by him: direction cos | cosine of that bearing; with the rocket launcher in his hand, alive (game_inputs_belief._raim) and the enemy noticed in view | cosine | -1 to 1 | sight |  |
| 17 | wall by him: distance | distance from that place to the nearest wall / 192 (1: none); with the rocket launcher in his hand, alive (game_inputs_belief._raim) and the enemy noticed in view | units / 192 | 0 to 1 | sight |  |
| 18 | wall by him: yaw | degrees from his crosshair to the wall point (where his PREDICTS_ENEMY_RIGHT is on, with his sight error, as the floor point), left-right / 30, clipped; with the rocket launcher in his hand, alive (game_inputs_belief._raim) and the enemy noticed in view | degrees / 30 | -1 to 1 | sight |  |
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
| 9 | small place 1: step forward | the forward part of the level unit vector from him toward the next walking point of that way (or the place itself), turned to his facing (0 without a walking map); small place 1: the nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | unit vector | -1 to 1 | map knowledge |  |
| 10 | small place 1: step left | the left part of the level unit vector from him toward the next walking point of that way (or the place itself), turned to his facing (0 without a walking map); small place 1: the nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | unit vector | -1 to 1 | map knowledge |  |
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
| 22 | small place 2: step forward | the forward part of the level unit vector from him toward the next walking point of that way (or the place itself), turned to his facing (0 without a walking map); small place 2: the second nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | unit vector | -1 to 1 | map knowledge |  |
| 23 | small place 2: step left | the left part of the level unit vector from him toward the next walking point of that way (or the place itself), turned to his facing (0 without a walking map); small place 2: the second nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | unit vector | -1 to 1 | map knowledge |  |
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
| 35 | small place 3: step forward | the forward part of the level unit vector from him toward the next walking point of that way (or the place itself), turned to his facing (0 without a walking map); small place 3: the third nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | unit vector | -1 to 1 | map knowledge |  |
| 36 | small place 3: step left | the left part of the level unit vector from him toward the next walking point of that way (or the place itself), turned to his facing (0 without a walking map); small place 3: the third nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | unit vector | -1 to 1 | map knowledge |  |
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
| 48 | small place 4: step forward | the forward part of the level unit vector from him toward the next walking point of that way (or the place itself), turned to his facing (0 without a walking map); small place 4: the fourth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | unit vector | -1 to 1 | map knowledge |  |
| 49 | small place 4: step left | the left part of the level unit vector from him toward the next walking point of that way (or the place itself), turned to his facing (0 without a walking map); small place 4: the fourth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | unit vector | -1 to 1 | map knowledge |  |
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
| 61 | small place 5: step forward | the forward part of the level unit vector from him toward the next walking point of that way (or the place itself), turned to his facing (0 without a walking map); small place 5: the fifth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | unit vector | -1 to 1 | map knowledge |  |
| 62 | small place 5: step left | the left part of the level unit vector from him toward the next walking point of that way (or the place itself), turned to his facing (0 without a walking map); small place 5: the fifth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | unit vector | -1 to 1 | map knowledge |  |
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
| 74 | small place 6: step forward | the forward part of the level unit vector from him toward the next walking point of that way (or the place itself), turned to his facing (0 without a walking map); small place 6: the sixth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | unit vector | -1 to 1 | map knowledge |  |
| 75 | small place 6: step left | the left part of the level unit vector from him toward the next walking point of that way (or the place itself), turned to his facing (0 without a walking map); small place 6: the sixth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | unit vector | -1 to 1 | map knowledge |  |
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
| 87 | small place 7: step forward | the forward part of the level unit vector from him toward the next walking point of that way (or the place itself), turned to his facing (0 without a walking map); small place 7: the seventh nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | unit vector | -1 to 1 | map knowledge |  |
| 88 | small place 7: step left | the left part of the level unit vector from him toward the next walking point of that way (or the place itself), turned to his facing (0 without a walking map); small place 7: the seventh nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | unit vector | -1 to 1 | map knowledge |  |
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
| 101 | small place 8: step forward | the forward part of the level unit vector from him toward the next walking point of that way (or the place itself), turned to his facing (0 without a walking map); small place 8: the eighth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | unit vector | -1 to 1 | map knowledge |  |
| 102 | small place 8: step left | the left part of the level unit vector from him toward the next walking point of that way (or the place itself), turned to his facing (0 without a walking map); small place 8: the eighth nearest by seconds of way of the map's small health and armor places (a 25 or 50 health, a green armor, or a group of bubbles or shards within 200 units of each other); 0 past the map's places (game_senses._sm) | unit vector | -1 to 1 | map knowledge |  |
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
| 6 | dodge: the enemy's lightning on him | the share of the enemy's lightning ticks he perceived (the enemy noticed firing it, or a tick hit him) that hit him, both counts fading with 1 s (0 under half a tick; where his SEES_ENEMY_RIGHT is off, the beam of this frame counts by whether he saw the enemy his reaction time ago); as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) (game_senses._dodge) | share | 0 to 1 | sight |  |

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
| 0 | the brain's enemy in 1 s: forward | forward in his yaw, from his eyes now, of the place the brain network (his own, reading his inputs) expects the enemy at in 1 s (where his PREDICTS_ENEMY_RIGHT is off, turned by a wrong angle, his yaw in degrees read as radians), as the trainer passes it in (brain_fut, kept in map coordinates); 0 without an answer (game_inputs._ahi) | thousands of units | about -3 to 3 (not clipped) | memory |  |
| 1 | the brain's enemy in 1 s: left | left in his yaw, from his eyes now, of the place the brain network (his own, reading his inputs) expects the enemy at in 1 s (where his PREDICTS_ENEMY_RIGHT is off, turned by a wrong angle, his yaw in degrees read as radians), as the trainer passes it in (brain_fut, kept in map coordinates); 0 without an answer (game_inputs._ahi) | thousands of units | about -3 to 3 (not clipped) | memory |  |
| 2 | the brain's enemy in 1 s: up | up, from his eyes now, of the place the brain network (his own, reading his inputs) expects the enemy at in 1 s (where his PREDICTS_ENEMY_RIGHT is off, turned by a wrong angle, his yaw in degrees read as radians), as the trainer passes it in (brain_fut, kept in map coordinates); 0 without an answer (game_inputs._ahi) | thousands of units | about -3 to 3 (not clipped) | memory |  |
| 3 | the brain's enemy in 1 s: distance | the horizontal distance, from his eyes now, of the place the brain network (his own, reading his inputs) expects the enemy at in 1 s (where his PREDICTS_ENEMY_RIGHT is off, turned by a wrong angle, his yaw in degrees read as radians), as the trainer passes it in (brain_fut, kept in map coordinates); 0 without an answer (game_inputs._ahi) | thousands of units | 0 to about 3 (not clipped) | memory |  |
| 4 | the brain's enemy in 2 s: forward | forward in his yaw, from his eyes now, of the place the brain network (his own, reading his inputs) expects the enemy at in 2 s (turned as in 1 s), as the trainer passes it in (brain_fut, kept in map coordinates); 0 without an answer (game_inputs._ahi) | thousands of units | about -3 to 3 (not clipped) | memory |  |
| 5 | the brain's enemy in 2 s: left | left in his yaw, from his eyes now, of the place the brain network (his own, reading his inputs) expects the enemy at in 2 s (turned as in 1 s), as the trainer passes it in (brain_fut, kept in map coordinates); 0 without an answer (game_inputs._ahi) | thousands of units | about -3 to 3 (not clipped) | memory |  |
| 6 | the brain's enemy in 2 s: up | up, from his eyes now, of the place the brain network (his own, reading his inputs) expects the enemy at in 2 s (turned as in 1 s), as the trainer passes it in (brain_fut, kept in map coordinates); 0 without an answer (game_inputs._ahi) | thousands of units | about -3 to 3 (not clipped) | memory |  |
| 7 | the brain's enemy in 2 s: distance | the horizontal distance, from his eyes now, of the place the brain network (his own, reading his inputs) expects the enemy at in 2 s (turned as in 1 s), as the trainer passes it in (brain_fut, kept in map coordinates); 0 without an answer (game_inputs._ahi) | thousands of units | 0 to about 3 (not clipped) | memory |  |
| 8 | the brain's enemy in 4 s: forward | forward in his yaw, from his eyes now, of the place the brain network (his own, reading his inputs) expects the enemy at in 4 s (turned as in 1 s), as the trainer passes it in (brain_fut, kept in map coordinates); 0 without an answer (game_inputs._ahi) | thousands of units | about -3 to 3 (not clipped) | memory |  |
| 9 | the brain's enemy in 4 s: left | left in his yaw, from his eyes now, of the place the brain network (his own, reading his inputs) expects the enemy at in 4 s (turned as in 1 s), as the trainer passes it in (brain_fut, kept in map coordinates); 0 without an answer (game_inputs._ahi) | thousands of units | about -3 to 3 (not clipped) | memory |  |
| 10 | the brain's enemy in 4 s: up | up, from his eyes now, of the place the brain network (his own, reading his inputs) expects the enemy at in 4 s (turned as in 1 s), as the trainer passes it in (brain_fut, kept in map coordinates); 0 without an answer (game_inputs._ahi) | thousands of units | about -3 to 3 (not clipped) | memory |  |
| 11 | the brain's enemy in 4 s: distance | the horizontal distance, from his eyes now, of the place the brain network (his own, reading his inputs) expects the enemy at in 4 s (turned as in 1 s), as the trainer passes it in (brain_fut, kept in map coordinates); 0 without an answer (game_inputs._ahi) | thousands of units | 0 to about 3 (not clipped) | memory |  |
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
| 0 | rocket lip: on | 0.65 x exp(-the belief's age / 1.5) when there is such a point; with the rocket launcher in his hand, the enemy out of view and believed under 2.5 s ago: the best of 8 points around the believed place (toward walls within 110 units, on open floor 71.5 units out) that is clear from his eyes and within 120 units of the believed place; where his PREDICTS_ENEMY_RIGHT is on, the splash spot (game/splash_spot.py) where it lies on a wall, a ceiling or a floor at another height than the one he stands on; 0 otherwise (game_inputs_belief._rocket_aim_believed: _splash_places) | weight | 0 to 0.65 | memory |  |
| 1 | rocket lip: yaw | degrees from his crosshair to that point, left-right / 30, clipped; with the rocket launcher in his hand, the enemy out of view and believed under 2.5 s ago: the best of 8 points around the believed place (toward walls within 110 units, on open floor 71.5 units out) that is clear from his eyes and within 120 units of the believed place; where his PREDICTS_ENEMY_RIGHT is on, the splash spot (game/splash_spot.py) where it lies on a wall, a ceiling or a floor at another height than the one he stands on; 0 otherwise (game_inputs_belief._rocket_aim_believed: _splash_places) | degrees / 30 | -1 to 1 | memory |  |
| 2 | rocket lip: pitch | the same, up-down / 15, clipped; with the rocket launcher in his hand, the enemy out of view and believed under 2.5 s ago: the best of 8 points around the believed place (toward walls within 110 units, on open floor 71.5 units out) that is clear from his eyes and within 120 units of the believed place; where his PREDICTS_ENEMY_RIGHT is on, the splash spot (game/splash_spot.py) where it lies on a wall, a ceiling or a floor at another height than the one he stands on; 0 otherwise (game_inputs_belief._rocket_aim_believed: _splash_places) | degrees / 15 | -1 to 1 | memory |  |
| 3 | rocket lip: splash overlap | 1 - its distance to the believed place (PREDICTS_ENEMY_RIGHT on: to the middle of the place the brain holds likeliest) / 120; with the rocket launcher in his hand, the enemy out of view and believed under 2.5 s ago: the best of 8 points around the believed place (toward walls within 110 units, on open floor 71.5 units out) that is clear from his eyes and within 120 units of the believed place; where his PREDICTS_ENEMY_RIGHT is on, the splash spot (game/splash_spot.py) where it lies on a wall, a ceiling or a floor at another height than the one he stands on; 0 otherwise (game_inputs_belief._rocket_aim_believed: _splash_places) | share | 0 to 1 | memory |  |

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

### slide

the enemy's slide across his view, his part and the enemy's; his speed against the line to the enemy; the time until he lands Made by `_in_slide`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | slide left-right: the enemy's part | the enemy's seen speed across the line to him, left-right (left +), / d, as degrees a frame (25 ms) of the line's turn; the enemy's speed as the enemy group reads it (100 ms old); 0 unless the enemy is noticed in view (the enemy group's speed inputs' rule: as old as his reaction time); the line runs from his eye to the place he sees the enemy at (the enemy group's aim place, 4 units up), its length d at least 50 units | degrees per frame / 2 | -3 to 3 | sight |  |
| 1 | slide left-right: his own part | minus his own speed now across the line, left-right, / d, as degrees a frame: the turn of the line his own movement makes, signed so that the enemy's part and this add to the whole slide; 0 unless the enemy is noticed in view (the enemy group's speed inputs' rule: as old as his reaction time); the line runs from his eye to the place he sees the enemy at (the enemy group's aim place, 4 units up), its length d at least 50 units | degrees per frame / 2 | -3 to 3 | own state |  |
| 2 | slide up-down: the enemy's part | the enemy's seen speed across the line to him, up-down (up +: the line turns up), / d, as degrees a frame; 0 unless the enemy is noticed in view (the enemy group's speed inputs' rule: as old as his reaction time); the line runs from his eye to the place he sees the enemy at (the enemy group's aim place, 4 units up), its length d at least 50 units | degrees per frame / 2 | -3 to 3 | sight |  |
| 3 | slide up-down: his own part | minus his eye's own speed now across the line, up-down, / d, as degrees a frame: a jump, a fall, his eye going down or up as he crouches or stands (26 units standing, 12 crouched, over one frame); 0 unless the enemy is noticed in view (the enemy group's speed inputs' rule: as old as his reaction time); the line runs from his eye to the place he sees the enemy at (the enemy group's aim place, 4 units up), its length d at least 50 units | degrees per frame / 2 | -3 to 3 | own state |  |
| 4 | his sideways speed to the line | his own speed now across the line to the enemy, level (left +), units a second; 0 unless the enemy is noticed in view (the enemy group's speed inputs' rule: as old as his reaction time); the line runs from his eye to the place he sees the enemy at (the enemy group's aim place, 4 units up), its length d at least 50 units | units per second / 400 | -3 to 3 | own state |  |
| 5 | his closing speed | his own speed now along the line to the enemy (toward the enemy +), units a second; 0 unless the enemy is noticed in view (the enemy group's speed inputs' rule: as old as his reaction time); the line runs from his eye to the place he sees the enemy at (the enemy group's aim place, 4 units up), its length d at least 50 units | units per second / 400 | -3 to 3 | own state |  |
| 6 | time until he lands | seconds until his feet reach the floor straight under him, from their height over it and his speed up or down under the game's gravity (800 units a second a second); 0 on the ground; 1 when no floor is within 1,024 units; 0 unless the enemy is noticed in view (the enemy group's speed inputs' rule: as old as his reaction time); the line runs from his eye to the place he sees the enemy at (the enemy group's aim place, 4 units up), its length d at least 50 units | seconds | 0 to 1 | own state |  |

### weapon choice

what he needs to choose a weapon: the enemy in the lightning gun's reach, his believed stack, how soon each big weapon could fire, whether a rail or a rocket would kill him, his view's final turn on the frame before, whether the lightning gun exists for him Made by `_in_weapon_choice`.

| # | Name | Holds | Unit | Range | Sense | Pros' data |
|---|---|---|---|---|---|---|
| 0 | the enemy within the lightning gun's reach | 1 when the enemy's place is within 768 units of his eyes (the lightning gun's reach): the place he sees him at while he has him noticed in view (the enemy group's, as old as his reaction time), else the place he believes him at; 0 when he believes nothing of him, or in a round alone on the map | flag | 0 or 1 | sight |  |
| 1 | the enemy's believed health | his belief of the enemy's health (the game's: the spawn's 125, the damage he dealt, the pain sounds he heard, the health he saw or heard the enemy take, the tick above 100, the drift toward the unseen average while unseen) / 200, as old as his reaction time; 0 in a round alone on the map | health / 200 | 0 to 1 | memory |  |
| 2 | the enemy's believed armor | his belief of the enemy's armor (the same belief: the armor he saw or heard taken, the armor's share of the damage he dealt) / 200, as old as his reaction time; 0 in a round alone on the map | armor / 200 | 0 to 1 | memory |  |
| 3 | rocket launcher: seconds until it could fire | seconds until he can fire it if he chooses it now: with it in his hand, the time until it can fire (the reload from his last shot, or a switch to it not yet done); else the time a switch to it would take (the reload left on the weapon in his hand, then the switch's 0.425 s; game_hand: cool = max(cool, the last shot's reload + SWITCH)); / 2 s, clipped at 1; 1 when he does not own it or has no ammo for it | seconds / 2 | 0 to 1 | own state |  |
| 4 | railgun: seconds until it could fire | seconds until he can fire it if he chooses it now: with it in his hand, the time until it can fire (the reload from his last shot, or a switch to it not yet done); else the time a switch to it would take (the reload left on the weapon in his hand, then the switch's 0.425 s; game_hand: cool = max(cool, the last shot's reload + SWITCH)); / 2 s, clipped at 1; 1 when he does not own it or has no ammo for it | seconds / 2 | 0 to 1 | own state |  |
| 5 | lightning gun: seconds until it could fire | seconds until he can fire it if he chooses it now: with it in his hand, the time until it can fire (the reload from his last shot, or a switch to it not yet done); else the time a switch to it would take (the reload left on the weapon in his hand, then the switch's 0.425 s; game_hand: cool = max(cool, the last shot's reload + SWITCH)); / 2 s, clipped at 1; 1 when he does not own it or has no ammo for it | seconds / 2 | 0 to 1 | own state |  |
| 6 | a rail would kill him | a rail's hit (80) by his belief of the enemy's health and armor (the two inputs above, as old as his reaction time) and the game's armor rule (the armor takes 0.66 of a hit, rounded up, while it lasts; the rest comes off the health): 1 when the health left would be 0 or less; 0 in a round alone on the map | flag | 0 or 1 | memory |  |
| 7 | a direct rocket would kill him | a direct rocket's hit (100) by his belief of the enemy's health and armor (the two inputs above, as old as his reaction time) and the game's armor rule (the armor takes 0.66 of a hit, rounded up, while it lasts; the rest comes off the health): 1 when the health left would be 0 or less; 0 in a round alone on the map | flag | 0 or 1 | memory |  |
| 8 | his view's final turn on the frame before: left-right | what truly turned his view over the frame before this one (25 ms ago), left-right (left +): the hand's turn after its second stage (the hand's inertia toward the mouse's speed), its noise and the mouse pad (game_hand: set in that frame's step, read at the next observe; the newest there is when he chooses); 0 on a frame he waited to respawn; degrees a frame / 30, not clipped | degrees per frame / 30 | not clipped | own state |  |
| 9 | his view's final turn on the frame before: up-down | the same, up-down (Quake's sign: + = down) | degrees per frame / 30 | not clipped | own state |  |
| 10 | nearest lightning gun: exists | 1 when the map has a lightning gun; 0 on a map without one (as the other slots' 'exists', game_inputs._item_blocks, which the lightning gun's slot has not) | flag | 0 or 1 | map knowledge |  |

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

The intention's choices (INTENTS), read at his network's keep readings (five a second) and at once after a spawn or when his target ends; no hold (game/game_targets_intent.py intend).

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
| 8 | EN | the enemy: for a seat whose ENEMY_WAY is on (3.0d), the way leads to the standing point nearest the place he believes the enemy at (game/enemy_way.py), and seeing him marks the arrival only; for a seat whose ENEMY_WAY is off (3.0c), to the item's or holding place's goal nearest in seconds to that place (tests/known_faults.py) |
| 9 | H1 | holding place 1 of the map's list (sim/pro_holds/<map>.json, the file's order; the pros' data); out of his targets when his HOLD_TARGETS is false (see 3.0d below) |
| 10 | H2 | holding place 2 of the map's list (sim/pro_holds/<map>.json, the file's order; the pros' data); out of his targets when his HOLD_TARGETS is false (see 3.0d below) |
| 11 | H3 | holding place 3 of the map's list (sim/pro_holds/<map>.json, the file's order; the pros' data); out of his targets when his HOLD_TARGETS is false (see 3.0d below) |
| 12 | H4 | holding place 4 of the map's list (sim/pro_holds/<map>.json, the file's order; the pros' data); out of his targets when his HOLD_TARGETS is false (see 3.0d below) |
| 13 | H5 | holding place 5 of the map's list (sim/pro_holds/<map>.json, the file's order; the pros' data); out of his targets when his HOLD_TARGETS is false (see 3.0d below) |
| 14 | H6 | holding place 6 of the map's list (sim/pro_holds/<map>.json, the file's order; the pros' data); out of his targets when his HOLD_TARGETS is false (see 3.0d below) |
| 15 | H7 | holding place 7 of the map's list (sim/pro_holds/<map>.json, the file's order; the pros' data); out of his targets when his HOLD_TARGETS is false (see 3.0d below) |
| 16 | H8 | holding place 8 of the map's list (sim/pro_holds/<map>.json, the file's order; the pros' data); out of his targets when his HOLD_TARGETS is false (see 3.0d below) |

## Pay

The pay is booked by named term (info['pay_terms']); the terms sum to the pay on every frame (tests/names).

Terms: `jerk`, `hop`, `blind_fire`, `move_round`, `course`, `shot_price`, `blind_rocket`, `dmg_dealt`, `dmg_taken`, `high`, `rail`, `style`, `item_MH`, `item_RA`, `item_YA`, `item_flat_other`, `big_order`, `items_other`, `item_seek`, `way_claw`, `speed`, `speed_run`, `intent_switch`, `runs`, `stack_diff`, `stack_keep`, `drops`, `know`, `frag`, `death`, `deaths_other`, `win_pay`, `watch`, `preaim`, `lg_quiet`, `win_part`, `item_decay`, `edge`, `cover`, `near_miss`, `contest`, `contest_sec`, `rail_line`.

### The [pay] values

| Name | Value | Description |
|---|---|---|
| BIG_ONCE | true | (code's note) (no note in the code) [on or off] |
| BIG_PICK | 0.1 | (code's note) STACK_DIFF > 0: frags a minute for his stack against the enemy's (health and armor, a dead player's 0): STACK_DIFF x (his - the enemy's) / 200, clampe ... [number] |
| BIG_PICK_SEQ | "0.12,0.16,0.20" | (3.0g H3, the owner 12-14, W-198) the big three (rockets, lightning, rail) paid once each a life by the order he gets them (first, second, third), at the pickup; one he holds pays nothing; zero-sum (SMALL_ZERO: the enemy loses as much) [text] |
| CEDE_W | 0.0 | (code's note) ... the free pickup's charge; unset: 0.1 [weight]; from 3.0c's live file at its end (live_checks.json) |
| CONTEST | true | (code's note) (2.2c) the contest pay at the contested items' pickups (CONTEST_W, CEDE_W; CONTEST_LOG: its counters only) [on or off] |
| CONTEST_W | 0.0 | (code's note) (2.2c, CONTEST) the share of the item's pay full pressure moves; unset: 0.8 [weight]; from 3.0c's live file at its end (live_checks.json) |
| COST_JERK_W | 0.0 | (code's note) (no note in the code) [weight]; from 3.0c's live file at its end (live_checks.json) |
| COVER_PAY | 0.0 | (code's note) (no note in the code) [pay] |
| DMG_ENEMY_ONLY | true | (code's note) (no note in the code) [on or off] |
| DMG_REWARD | 0.005 | (code's note) (no note in the code) [number]; from 3.0c's live file at its end (live_checks.json) |
| DMG_TAKEN_W | 0.9 | (code's note) (no note in the code) [weight]; from 3.0c's live file at its end (live_checks.json) |
| EDGE_PAY | 0.0 | (code's note) (2.0b) the pay by the place, live; unset: 0 [pay] |
| FADE_V | 0.0 | (code's note) (no note in the code) [number]; from 3.0c's live file at its end (live_checks.json) |
| HIGH_PAY | 0.0 | (code's note) HIGH_PAY who stands higher (B-160: he fights from below; owner, 2026-10-09: 'fights from the low ground'): a hit from above counts for more, to the on ... [pay] |
| HIGH_Z | 128.0 | (code's note) (no note in the code) [game units] |
| ITEM_DECAY | 0.002 | (code's note) (no note in the code) [number]; from 3.0c's live file at its end (live_checks.json) |
| ITEM_FLAT | "MH:0.35,RA:0.30,YA:0.15" | (code's note) (no note in the code) [text]; from 3.0c's live file at its end (live_checks.json) |
| ITEM_PT_HI | 0.002 | (code's note) (no note in the code) [game units]; from 3.0c's live file at its end (live_checks.json) |
| ITEM_PT_LO | 0.004 | (code's note) stats['item_pt'] (points at or under 100, above 100, decayed: every seat). SM_PASS=1 (a counter only; with SM_ITEMS) a small place that is there, with ... [game units]; from 3.0c's live file at its end (live_checks.json) |
| ITEM_PT_MIX | 1.0 | (code's note) ITEM_PT_MIX (live; 1 by default) the fade into the table by the point: a pickup pays MIX x the table's + (1 - MIX) x ITEM_RATE_HP / _AR's, and the dec ... [number]; from 3.0c's live file at its end (live_checks.json) |
| ITEM_RATE_AR | 0.002 | (code's note) (no note in the code) [number]; from 3.0c's live file at its end (live_checks.json) |
| ITEM_RATE_HP | 0.0025 | (code's note) ITEM_RATE_HP, ITEM_RATE_AR (live) pay a point of health or armor actually gained, on every such item, bubbles and shards too; zero-sum: the enemy lose ... [number]; from 3.0c's live file at its end (live_checks.json) |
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
| RAIL_LINE_PAY | 0.0 | (code's note) ... the long line's; unset: 0.10 [pay]; from 3.0c's live file at its end (live_checks.json) |
| RAIL_STREAK_CAP | 1.0 | (code's note) (no note in the code) [number] |
| RG_FAR_DIST | 700.0 | (code's note) (no note in the code) [game units] |
| RG_FAR_PRICE | 0.0 | (code's note) enemy is more than RG_FAR_DIST units away (3D, origin to origin, as RAIL_FAR_PAY measures it) costs this fixed price in place of SHOT_COST's (no scarc ... [number] |
| SHOT_W | "rl:0.5,gl:0,pg:0,rg:0.2,sg:0.5" | (code's note) (no note in the code) [text] |
| SPEED_PAY | 0.0 | (code's note) (no note in the code) [pay]; from 3.0c's live file at its end (live_checks.json) |
| SPEED_PAY_RUN | 0.4 | (code's note) ... its number in item runs (the same unless given) [number] |
| STACK_BARE | 0.25 | (code's note) (no note in the code) [number] |
| STACK_BARE_MAX | 1.0 | (code's note) (v0.3.1's pay, the owner 2026-10-15: 1 = a steady bleed, capped) [number] |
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

## The per-player block (eyes, hand, keys, senses, targets)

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
| VEL_DELAY_MS | 100.0 | how old his read of the enemy's speed is [ms] |
| VEL_TAU | 0.3 | how slowly the speed error drifts [s] |
| VEL_WEBER | 0.0 | error in his read of the enemy's speed, a share of the speed (0: none) [share]; ramped by 3.0c over updates 0 to 25 (0.15 -> 0): held here at its end |

### [player.hand]

| Name | Value | Description |
|---|---|---|
| AIM_DICE_MEMORY_MS | 0.0 | the aim's dice memory: each frame the turn's and the pitch's lean keeps exp(-25 ms / this) of itself (game/aim_dice.py; 0: a fresh roll every frame, as 3.0c); the network's own, written into its save by the trainer, which ramps it over 3.0d's run (settings/train30.toml aim_dice_memory_ms) [ms] |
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

### [player.senses]

| Name | Value | Description |
|---|---|---|
| ENEMY_ITEM_SEEN | true | true: "enemy has the mega / red armor" is set when he sees the pickup (the enemy noticed in view) or hears it, as the count of the enemy's pickups is; false (3.0c): when he hears it only (within earshot) [on or off] |
| HEAR_TREND | true | true: hearing's "coming or going" (how fast the distance to the last heard sound's maker changed since that player's previous sound, with an error) and "trend known" are live; false (3.0c): both read 0 [on or off] |
| NOISE_DELAYED | true | true: "made a noise near a believed enemy" tests the noise against the enemy's last known place as old as his reaction time; false (3.0c): against that place at the end of the frame before (25 ms old) [on or off] |
| PREDICTS_ENEMY_RIGHT | false | (ex_3.0_3, DEVIATIONS.md 34, 35) true: every input of his that tells where the enemy he sees will be reads one computation (game/enemy_ahead.py): the enemy's path from where and when he was seen, at the speed he was seen at, under gravity, over floors and along walls, and the moment the game's own shot gets there (its prestep in it). They are: the rocket's, the plasma ball's and the grenade's aim points (the groups "lead" and "grenade arc", the weapon rows), the rocket's floor point (the group "rocket aim", the weapon rows), the backstop against the enemy, the instant weapons' aim point, the rail's "rail ready" columns, the distance in half a second (his own and the enemy's rows). false (3.0d; every save made before ex_3.0_3 plays it, game/settings_30c.py BEFORE_EX303): each its older sum: the rocket's and plasma's point too high for an enemy in the air, the floor point without the sight delay, no gravity in the half second, the grenade at the old place [on or off] |
| SEES_ENEMY_RIGHT | false | (ex_3.0_3, DEVIATIONS.md 36) true: what he senses of the enemy and remembers of him is right: at the enemy's death (a fall out of the map among them) he forgets the place, the speed and the crossing until he sees or hears him again, and he notes no sight of him while he is dead himself; a crouched enemy's middle and eye are a crouched one's (the groups "enemy" and "dodge"); the lightning he notices is counted by this frame's noticing and delayed once; the lightning's reach is measured to the enemy's box; the grenade's "inside the reach" has the known flag of its arc; a pickup heard early never reads longer than the item's respawn. false (3.0d; every save made before ex_3.0_3 plays it, game/settings_30c.py BEFORE_EX303): each as it was [on or off] |
| SENSE_POINT | true | (3.1, W-105) true: his senses trace a thin line (a point), as the real game's sight: what he sees along his view, an item, a dropped weapon or its place as seen (the line test of the enemy's sight), the rocket aim's backstop and the walls and floors by the enemy; false (3.0c, 3.0d; a save made before 3.1 plays it, game/settings_30c.py BEFORE_31): a 2-unit box. The wall, floor, ceiling, long and hazard rays around his own body trace the box under both (game/game_sense_trace.py) [on or off] |
| SIDE_TABLES | true | (3.0f S1) true: beside his inputs, the side tables (stored once beside the frame, not in the flat inputs): his nine weapon rows worked out for a weapon he does not own too (the aim point, the expected damage of a hit, "a hit would kill", the own splash risk; the rocket's floor point without the launcher in hand) with the added columns and every cell's known flag (game/weapon_rows.py wrows_add, wrows_known, waim_floor), the enemy's nine weapon rows (game/enemy_rows.py erows), the situation block (game/situation.py sit), kept from the fair records of the enemy's weapons (game/fair_records.py); false (every save made before 3.0f plays it, game/settings_30c.py BEFORE_30F): none of them, and nothing else changes [on or off] |

### [player.targets]

| Name | Value | Description |
|---|---|---|
| ABSENT_TARGET_MASK | true | (3.0e, change 19) true: a target that leads nowhere for him for the whole round (a kind of item the map has not, e.g. the railgun on Lost World or the second yellow armor on five maps; a holding place the map has not) is never drawn: its score "never" before his target is drawn (the game's target_absent, shipped beside his inputs; teacher/torch_policy.py target_mask); false (3.0d and every save made before it): it may be drawn and leads nowhere [on or off] |
| ENEMY_WAY | true | true: the target "the enemy" leads to the standing point nearest the place he believes the enemy at (his seen place while seen), and seeing the enemy marks the arrival only (the hunt ends when the enemy dies or nothing is believed of him); false (3.0c): it leads to the item or holding place nearest in seconds to that place, and seeing the enemy ends the hunt [on or off] |
| HOLD_TARGETS | false | true (3.0c): the pros' eight holding places are among his targets; false (3.0d): their scores are taken out before his target is drawn (the network's own setting: his seats play the file's value, the trainer writes it into his saves) [on or off] |

### [player.weapons]

| Name | Value | Description |
|---|---|---|
| AIM_LABEL | true | (3.0f S2; 3.0g G0; named COUNTERFACTUALS until 3.0g-nc) true: for his seats the game works out the aim label of the instant weapons (game/cf_aim.py: what each turn and pitch step would have hit, from the game's truth after the fact; a learning signal only, never pay) and the fight's close from his own delayed senses (game/ledger.py: the seat runner's "the stack he was short by" reads it); false (every save made before 3.0f, game/settings_30c.py BEFORE_30F): nothing of them is worked out, and the game is the same to the bit [on or off] |
| DMG_W | "rl 1, rg 1, lg 1, mg 1, sg 1, gl 1, pg 1, hmg 1, g 1" | (ex_3.0_2, docs/exploiters/ex_3.0_2.md section 4) the weight of each weapon's damage in his pay: a point of damage he deals with it pays DMG_REWARD x its weight (the damage he takes is DMG_TAKEN_W's, whatever the weapon); written as each of the nine weapons' short name and its weight, every weapon named once. Every weapon 1 (every save made before ex_3.0_2, game/settings_30c.py BEFORE_EX302): the pay as before [text] |
| NO_LG | false | (3.0d-rr, docs/runs/3.0d-rr/CARD.md) true: the lightning gun is never his: he never owns it at a life's start (and never spawns holding it), at a start from a recorded moment or at a pickup; touching its pad or a dropped one takes it as for anyone (the pad goes down for its respawn, the dropped one is gone) and gives him nothing (no weapon, no rounds, no pickup pay, not counted among the big three of his life); its ammo boxes count as for any weapon he does not own. Every reader of ownership follows (his "owns" inputs, the weapon rows, the weapon-key mask, the empty-gun switch, the judge). The real Quake Live server does not play it. false (every save made before 3.0d-rr, game/settings_30c.py BEFORE_30DRR): the game as before [on or off] |
| RAIL_FAR_PAY | 0.2 | (v0.3.6; ex_3.0_3, docs/exploiters/ex_3.0_3.md section 1: one value for the whole game until then, his own since) the far-rail bonus: a rail hit on another player pays the shooter his own RAIL_FAR_PAY x the share of the way from RAIL_FAR_LO (500 units) to RAIL_FAR_HI (800), and costs the one hit his own RAIL_FAR_PAY x the same share; 0: he neither gets nor loses anything by it. 0.2 (every save made before ex_3.0_3, game/settings_30c.py BEFORE_EX303): the pay as before [pay] |
| UNOWNED_IN_PAY | "" | (ex_3.0_2) the weapons his pay counts as never his, by short name, comma-separated ("" none): picking one up pays no order pay (BIG_PICK_SEQ) and is not counted among the big three of his life, and the win judge counts it never his; he owns, holds and fires it as any weapon. "" (every save made before ex_3.0_2): the pay as before [text] |
| WEAPON_KEY_MASK | true | (3.0e) true: a weapon key for a weapon he does not own, or owns with no ammo, is never drawn (the network's scores for it "never": teacher/torch_policy.py wkey_mask, read from his own inputs); false (3.0d and every older save): it may be drawn, a press the game throws away [on or off] |

## Limits in the code (not settings)

| Name | Value |
|---|---|
| TURN_CAP | 30.0 |
| MOUSE_SMOOTH | 0.75 |
| MOUSE_SMOOTH_FINE | 0.2 |
| ZOOM | 0.4 |
| FINGER_HOLD | [4, 4, 4, 4, 4] |
| ZOOM_HOLD | 6 |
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

## 3.0d: what the network reads, how it draws, what pays its item picker

From the code (teacher/train/inputs_30d.py, teacher/train/move_aim.py, teacher/train/draw30.py, game/aim_dice.py, teacher/fight22.py, teacher/train/rollout30.py, teacher/torch_policy.py) and the run's values (settings/train30.toml, `docs/runs/3.0d/run.toml`).

### The inputs the network reads (list 30d)

907 inputs a seat, by name, in this order: the brain reads the first 684, the hands' encoder the first 903, the last 4 no first layer reads (what he knows of the enemy's place: the trainer's guessing lesson). The game declares exactly these 907 (above, by group). Against 3.0c's list: 8 deleted (weapons / ammo: gauntlet; ways / his way: the shortest; ways / his way: the second; ways / his way: the third; ways / the second way: longer; ways / the third way: longer; ways / the second way: differs; ways / the third way: differs), 8 new (hearing / trend known; slide / slide left-right: the enemy's part; slide / slide left-right: his own part; slide / slide up-down: the enemy's part; slide / slide up-down: his own part; slide / his sideways speed to the line; slide / his closing speed; slide / time until he lands), 3 renamed ('damage he dealt since the enemy's spawn, own splash included' now 'damage he dealt the enemy since the enemy's spawn'; 'damage dealt this frame, own splash included' now 'damage he dealt the enemy this frame'; 'damage he dealt since the enemy's spawn, own splash included (second copy)' now 'damage he dealt the enemy since the enemy's spawn (second copy)'); new and made-live inputs start at weight 0 in 3.0d's start (hearing / trend known; slide / slide left-right: the enemy's part; slide / slide left-right: his own part; slide / slide up-down: the enemy's part; slide / slide up-down: his own part; slide / his sideways speed to the line; slide / his closing speed; slide / time until he lands; hearing / coming or going).

| Column | Group | Input |
|---|---|---|
| 0 | self | velocity: forward |
| 1 | self | velocity: left |
| 2 | self | velocity: up |
| 3 | self | on the ground |
| 4 | self | health |
| 5 | self | armor |
| 6 | self | weapon not ready |
| 7 | self | view pitch |
| 8 | self | dead |
| 9 | self | mouse speed: turn |
| 10 | self | mouse speed: pitch |
| 11 | walls | wall distance at 0.0 deg |
| 12 | walls | wall distance at 22.5 deg |
| 13 | walls | wall distance at 45.0 deg |
| 14 | walls | wall distance at 315.0 deg |
| 15 | walls | wall distance at 337.5 deg |
| 16 | floor | drop at 0 deg |
| 17 | floor | drop at 45 deg |
| 18 | floor | drop at 90 deg |
| 19 | floor | drop at 135 deg |
| 20 | floor | drop at 180 deg |
| 21 | floor | drop at 225 deg |
| 22 | floor | drop at 270 deg |
| 23 | floor | drop at 315 deg |
| 24 | enemy | noticed in view |
| 25 | enemy | seen or heard recently |
| 26 | enemy | last known position: forward |
| 27 | enemy | last known position: left |
| 28 | enemy | last known position: up |
| 29 | enemy | velocity: forward |
| 30 | enemy | velocity: left |
| 31 | enemy | velocity: up |
| 32 | enemy | direction: sin |
| 33 | enemy | direction: cos |
| 34 | enemy | direction up-down: cos |
| 35 | enemy | direction up-down: sin |
| 36 | enemy | crosshair error left-right, coarse |
| 37 | enemy | crosshair error left-right, fine |
| 38 | enemy | crosshair error up-down, coarse |
| 39 | enemy | crosshair error up-down, fine |
| 40 | enemy | crosshair on him |
| 41 | enemy | apparent size |
| 42 | projectiles | nearest enemy projectile: position forward |
| 43 | projectiles | nearest enemy projectile: position left |
| 44 | projectiles | nearest enemy projectile: position up |
| 45 | projectiles | nearest enemy projectile: velocity forward |
| 46 | projectiles | nearest enemy projectile: velocity left |
| 47 | projectiles | nearest enemy projectile: velocity up |
| 48 | projectiles | nearest enemy projectile: is a rocket |
| 49 | projectiles | nearest enemy projectile: is a grenade |
| 50 | projectiles | nearest enemy projectile: is a plasma |
| 51 | projectiles | second nearest enemy projectile: position forward |
| 52 | projectiles | second nearest enemy projectile: position left |
| 53 | projectiles | second nearest enemy projectile: position up |
| 54 | projectiles | second nearest enemy projectile: velocity forward |
| 55 | projectiles | second nearest enemy projectile: velocity left |
| 56 | projectiles | second nearest enemy projectile: velocity up |
| 57 | projectiles | second nearest enemy projectile: is a rocket |
| 58 | projectiles | second nearest enemy projectile: is a grenade |
| 59 | projectiles | second nearest enemy projectile: is a plasma |
| 60 | weapons | holding rocket launcher |
| 61 | weapons | holding railgun |
| 62 | weapons | holding lightning gun |
| 63 | weapons | holding machine gun |
| 64 | weapons | holding shotgun |
| 65 | weapons | holding grenade launcher |
| 66 | weapons | holding plasma gun |
| 67 | weapons | holding heavy machine gun |
| 68 | weapons | holding gauntlet |
| 69 | weapons | owns rocket launcher |
| 70 | weapons | owns railgun |
| 71 | weapons | owns lightning gun |
| 72 | weapons | owns machine gun |
| 73 | weapons | owns shotgun |
| 74 | weapons | owns grenade launcher |
| 75 | weapons | owns plasma gun |
| 76 | weapons | owns heavy machine gun |
| 77 | weapons | owns gauntlet |
| 78 | weapons | ammo: rocket launcher |
| 79 | weapons | ammo: railgun |
| 80 | weapons | ammo: lightning gun |
| 81 | weapons | ammo: machine gun |
| 82 | weapons | ammo: shotgun |
| 83 | weapons | ammo: grenade launcher |
| 84 | weapons | ammo: plasma gun |
| 85 | weapons | ammo: heavy machine gun |
| 86 | items | nearest mega health: forward |
| 87 | items | nearest mega health: left |
| 88 | items | nearest mega health: up |
| 89 | items | nearest mega health: seen up |
| 90 | items | nearest mega health: seen gone |
| 91 | items | nearest red armor: forward |
| 92 | items | nearest red armor: left |
| 93 | items | nearest red armor: up |
| 94 | items | nearest red armor: seen up |
| 95 | items | nearest red armor: seen gone |
| 96 | items | nearest rocket launcher: forward |
| 97 | items | nearest rocket launcher: left |
| 98 | items | nearest rocket launcher: up |
| 99 | items | nearest rocket launcher: seen up |
| 100 | items | nearest rocket launcher: seen gone |
| 101 | items | nearest railgun: forward |
| 102 | items | nearest railgun: left |
| 103 | items | nearest railgun: up |
| 104 | items | nearest railgun: exists |
| 105 | items | nearest railgun: seen up |
| 106 | items | nearest railgun: seen gone |
| 107 | items | nearest lightning gun: forward |
| 108 | items | nearest lightning gun: left |
| 109 | items | nearest lightning gun: up |
| 110 | items | nearest lightning gun: seen up |
| 111 | items | nearest lightning gun: seen gone |
| 112 | items | nearest shotgun: forward |
| 113 | items | nearest shotgun: left |
| 114 | items | nearest shotgun: up |
| 115 | items | nearest shotgun: exists |
| 116 | items | nearest shotgun: seen up |
| 117 | items | nearest shotgun: seen gone |
| 118 | items | nearest grenade launcher: forward |
| 119 | items | nearest grenade launcher: left |
| 120 | items | nearest grenade launcher: up |
| 121 | items | nearest grenade launcher: seen up |
| 122 | items | nearest grenade launcher: seen gone |
| 123 | items | nearest plasma gun: forward |
| 124 | items | nearest plasma gun: left |
| 125 | items | nearest plasma gun: up |
| 126 | items | nearest plasma gun: exists |
| 127 | items | nearest plasma gun: seen up |
| 128 | items | nearest plasma gun: seen gone |
| 129 | items | nearest heavy machine gun: forward |
| 130 | items | nearest heavy machine gun: left |
| 131 | items | nearest heavy machine gun: up |
| 132 | items | nearest heavy machine gun: exists |
| 133 | items | nearest heavy machine gun: seen up |
| 134 | items | nearest heavy machine gun: seen gone |
| 135 | clock and score | time played |
| 136 | clock and score | clock: sin, 25 s cycle |
| 137 | clock and score | clock: cos, 25 s cycle |
| 138 | clock and score | clock: sin, 35 s cycle |
| 139 | clock and score | clock: cos, 35 s cycle |
| 140 | clock and score | his frags this round |
| 141 | clock and score | enemy frags this round |
| 142 | clock and score | score difference |
| 143 | more items | nearest health (25 or 50): forward |
| 144 | more items | nearest health (25 or 50): left |
| 145 | more items | nearest health (25 or 50): up |
| 146 | more items | nearest health (25 or 50): seen up |
| 147 | more items | nearest health (25 or 50): seen gone |
| 148 | more items | second nearest health: forward |
| 149 | more items | second nearest health: left |
| 150 | more items | second nearest health: up |
| 151 | more items | second nearest health: seen up |
| 152 | more items | second nearest health: seen gone |
| 153 | more items | nearest health bubble or armor shard: forward |
| 154 | more items | nearest health bubble or armor shard: left |
| 155 | more items | nearest health bubble or armor shard: up |
| 156 | more items | nearest health bubble or armor shard: seen up |
| 157 | more items | nearest health bubble or armor shard: seen gone |
| 158 | more items | second nearest bubble or shard: forward |
| 159 | more items | second nearest bubble or shard: left |
| 160 | more items | second nearest bubble or shard: up |
| 161 | more items | second nearest bubble or shard: seen up |
| 162 | more items | second nearest bubble or shard: seen gone |
| 163 | sounds | heard: item pickup |
| 164 | sounds | heard: weapon fire |
| 165 | sounds | heard: jump |
| 166 | sounds | heard: teleport |
| 167 | sounds | item pickup sound: position forward |
| 168 | sounds | item pickup sound: position left |
| 169 | sounds | item pickup sound: position up |
| 170 | sounds | weapon fire sound: position forward |
| 171 | sounds | weapon fire sound: position left |
| 172 | sounds | weapon fire sound: position up |
| 173 | sounds | jump sound: position forward |
| 174 | sounds | jump sound: position left |
| 175 | sounds | jump sound: position up |
| 176 | sounds | teleport sound: position forward |
| 177 | sounds | teleport sound: position left |
| 178 | sounds | teleport sound: position up |
| 179 | sounds | pickup heard was mega health |
| 180 | sounds | pickup heard was red armor |
| 181 | sounds | pickup heard was other armor |
| 182 | sounds | pickup heard was a weapon |
| 183 | place | position on the map: x |
| 184 | place | position on the map: y |
| 185 | place | position on the map: z |
| 186 | sight | view distance: 40 deg right, 25 deg up |
| 187 | sight | view distance: 20 deg right, 25 deg up |
| 188 | sight | view distance: 0 deg ahead, 25 deg up |
| 189 | sight | view distance: 20 deg left, 25 deg up |
| 190 | sight | view distance: 40 deg left, 25 deg up |
| 191 | sight | view distance: 40 deg right, 0 deg level |
| 192 | sight | view distance: 20 deg right, 0 deg level |
| 193 | sight | view distance: 0 deg ahead, 0 deg level |
| 194 | sight | view distance: 20 deg left, 0 deg level |
| 195 | sight | view distance: 40 deg left, 0 deg level |
| 196 | sight | view distance: 40 deg right, 25 deg down |
| 197 | sight | view distance: 20 deg right, 25 deg down |
| 198 | sight | view distance: 0 deg ahead, 25 deg down |
| 199 | sight | view distance: 20 deg left, 25 deg down |
| 200 | sight | view distance: 40 deg left, 25 deg down |
| 201 | sight | ceiling: straight up |
| 202 | sight | ceiling: up and ahead |
| 203 | sight | long distance at 0 deg |
| 204 | sight | long distance at 45 deg |
| 205 | sight | long distance at 315 deg |
| 206 | enemy | enemy holds rocket launcher |
| 207 | enemy | enemy holds railgun |
| 208 | enemy | enemy holds lightning gun |
| 209 | enemy | enemy holds machine gun |
| 210 | enemy | enemy holds shotgun |
| 211 | enemy | enemy holds grenade launcher |
| 212 | enemy | enemy holds plasma gun |
| 213 | enemy | enemy holds heavy machine gun |
| 214 | enemy | enemy holds gauntlet |
| 215 | enemy | enemy facing: sin |
| 216 | enemy | enemy facing: cos |
| 217 | enemy | damage he dealt the enemy since the enemy's spawn |
| 218 | hits | damage he dealt the enemy this frame |
| 219 | hits | damage taken this frame |
| 220 | hits | hit came from: sin |
| 221 | hits | hit came from: cos |
| 222 | place | nearest teleporter entrance: forward |
| 223 | place | nearest teleporter entrance: left |
| 224 | place | nearest teleporter entrance: up |
| 225 | place | nearest teleporter's exit: forward |
| 226 | place | nearest teleporter's exit: left |
| 227 | place | nearest teleporter's exit: up |
| 228 | place | map has a teleporter |
| 229 | place | nearest jump pad: forward |
| 230 | place | nearest jump pad: left |
| 231 | place | nearest jump pad: up |
| 232 | place | map has a jump pad |
| 233 | self | crouched |
| 234 | enemy shots | enemy firing now |
| 235 | enemy shots | enemy shot recently |
| 236 | enemy shots | time since the enemy's last shot |
| 237 | enemy shots | last shot was a rocket launcher |
| 238 | enemy shots | last shot was a railgun |
| 239 | enemy shots | last shot was a lightning gun |
| 240 | enemy shots | last shot was a machine gun |
| 241 | enemy shots | last shot was a shotgun |
| 242 | enemy shots | last shot was a grenade launcher |
| 243 | enemy shots | last shot was a plasma gun |
| 244 | enemy shots | last shot was a heavy machine gun |
| 245 | enemy shots | last shot was a gauntlet |
| 246 | enemy shots | enemy reloading |
| 247 | enemy shots | the shot was seen |
| 248 | enemy shots | rail or lightning line: nearest point forward |
| 249 | enemy shots | rail or lightning line: nearest point left |
| 250 | enemy shots | rail or lightning line: nearest point up |
| 251 | enemy shots | line just appeared |
| 252 | enemy | enemy crouched |
| 253 | enemy | enemy in the air |
| 254 | own hands | forward / back key held |
| 255 | own hands | strafe key held |
| 256 | own hands | jump / crouch held |
| 257 | own hands | left-hand stamina |
| 258 | own hands | ring finger (strafe left) free |
| 259 | own hands | middle finger (forward / back) free |
| 260 | own hands | index finger (strafe right, weapon keys) free |
| 261 | own hands | thumb (jump) free |
| 262 | own hands | little finger (crouch) free |
| 263 | own hands | zoomed in |
| 264 | own hands | fire finger free |
| 265 | own hands | zoom finger free |
| 266 | enemy pain | pain sound: enemy health under 25 |
| 267 | enemy pain | pain sound: enemy health 25 to 49 |
| 268 | enemy pain | pain sound: enemy health 50 to 74 |
| 269 | enemy pain | pain sound: enemy health 75 or more |
| 270 | enemy pain | pain sound just heard |
| 271 | memory | mega health: known to be taken |
| 272 | memory | mega health: how long ago |
| 273 | memory | red armor: known to be taken |
| 274 | memory | red armor: how long ago |
| 275 | memory | enemy has the mega health |
| 276 | memory | enemy has the red armor |
| 277 | memory | enemy seen with rocket launcher |
| 278 | memory | enemy seen with railgun |
| 279 | memory | enemy seen with lightning gun |
| 280 | memory | enemy seen with machine gun |
| 281 | memory | enemy seen with shotgun |
| 282 | memory | enemy seen with grenade launcher |
| 283 | memory | enemy seen with plasma gun |
| 284 | memory | enemy seen with heavy machine gun |
| 285 | memory | enemy seen with gauntlet |
| 286 | memory | time since his own respawn |
| 287 | memory | enemy's last death known |
| 288 | memory | time since the enemy's last death |
| 289 | self | focus left |
| 290 | routes | mega health: travel time |
| 291 | routes | red armor: travel time |
| 292 | routes | rocket launcher: travel time |
| 293 | routes | railgun: travel time |
| 294 | routes | lightning gun: travel time |
| 295 | routes | yellow armor: travel time |
| 296 | routes | second yellow armor: travel time |
| 297 | own hands | hand on the mouse pad |
| 298 | own hands | mouse in the air |
| 299 | hearing | sound just heard |
| 300 | hearing | sound heard recently |
| 301 | hearing | direction of the sound: sin |
| 302 | hearing | direction of the sound: cos |
| 303 | hearing | above or below |
| 304 | hearing | loudness |
| 305 | hearing | coming or going |
| 306 | hearing | railgun hum |
| 307 | hearing | lightning gun hum |
| 308 | hazards | lava or slime at 0 deg, 96 units |
| 309 | hazards | lava or slime at 45 deg, 96 units |
| 310 | hazards | lava or slime at 90 deg, 96 units |
| 311 | hazards | lava or slime at 135 deg, 96 units |
| 312 | hazards | lava or slime at 180 deg, 96 units |
| 313 | hazards | lava or slime at 225 deg, 96 units |
| 314 | hazards | lava or slime at 270 deg, 96 units |
| 315 | hazards | lava or slime at 315 deg, 96 units |
| 316 | hazards | lava or slime at 0 deg, 224 units |
| 317 | hazards | lava or slime at 45 deg, 224 units |
| 318 | hazards | lava or slime at 90 deg, 224 units |
| 319 | hazards | lava or slime at 135 deg, 224 units |
| 320 | hazards | lava or slime at 180 deg, 224 units |
| 321 | hazards | lava or slime at 225 deg, 224 units |
| 322 | hazards | lava or slime at 270 deg, 224 units |
| 323 | hazards | lava or slime at 315 deg, 224 units |
| 324 | enemy | last known speed: forward |
| 325 | enemy | last known speed: left |
| 326 | enemy | last known speed: up |
| 327 | place | where the nearest jump pad lands: forward |
| 328 | place | where the nearest jump pad lands: left |
| 329 | place | where the nearest jump pad lands: up |
| 330 | projectiles | his own nearest projectile: position forward |
| 331 | projectiles | his own nearest projectile: position left |
| 332 | projectiles | his own nearest projectile: position up |
| 333 | projectiles | his own nearest projectile: velocity forward |
| 334 | projectiles | his own nearest projectile: velocity left |
| 335 | projectiles | his own nearest projectile: velocity up |
| 336 | projectiles | his own nearest projectile: is a rocket |
| 337 | projectiles | his own nearest projectile: is a grenade |
| 338 | projectiles | his own nearest projectile: is a plasma |
| 339 | projectiles | his own second nearest projectile: position forward |
| 340 | projectiles | his own second nearest projectile: position left |
| 341 | projectiles | his own second nearest projectile: position up |
| 342 | projectiles | his own second nearest projectile: velocity forward |
| 343 | projectiles | his own second nearest projectile: velocity left |
| 344 | projectiles | his own second nearest projectile: velocity up |
| 345 | projectiles | his own second nearest projectile: is a rocket |
| 346 | projectiles | his own second nearest projectile: is a grenade |
| 347 | projectiles | his own second nearest projectile: is a plasma |
| 348 | sounds | the mega health came back |
| 349 | sounds | the red armor came back |
| 350 | sounds | a weapon came back |
| 351 | sounds | another item came back |
| 352 | place | spawn point 1: forward |
| 353 | place | spawn point 1: left |
| 354 | place | spawn point 1: up |
| 355 | place | spawn point 2: forward |
| 356 | place | spawn point 2: left |
| 357 | place | spawn point 2: up |
| 358 | place | spawn point 3: forward |
| 359 | place | spawn point 3: left |
| 360 | place | spawn point 3: up |
| 361 | place | spawn point 4: forward |
| 362 | place | spawn point 4: left |
| 363 | place | spawn point 4: up |
| 364 | intention | chosen way: travel time |
| 365 | intention | chosen way: next step forward |
| 366 | intention | chosen way: next step left |
| 367 | intention | chosen way: next step up |
| 368 | intention | chosen item is up |
| 369 | intention | chosen item comes back in |
| 370 | intention | going for none |
| 371 | intention | going for the mega health |
| 372 | intention | going for the red armor |
| 373 | intention | going for the rocket launcher |
| 374 | intention | going for the railgun |
| 375 | intention | going for the lightning gun |
| 376 | intention | seconds since chosen |
| 377 | map reader | his own cell: reading 0 |
| 378 | map reader | his own cell: reading 1 |
| 379 | map reader | his own cell: reading 2 |
| 380 | map reader | his own cell: reading 3 |
| 381 | map reader | his own cell: reading 4 |
| 382 | map reader | his own cell: reading 5 |
| 383 | map reader | his own cell: reading 6 |
| 384 | map reader | his own cell: reading 7 |
| 385 | map reader | his own cell: reading 8 |
| 386 | map reader | his own cell: reading 9 |
| 387 | map reader | his own cell: reading 10 |
| 388 | map reader | his own cell: reading 11 |
| 389 | map reader | his own cell: reading 12 |
| 390 | map reader | his own cell: reading 13 |
| 391 | map reader | his own cell: reading 14 |
| 392 | map reader | his own cell: reading 15 |
| 393 | map reader | the enemy's last known cell: reading 0 |
| 394 | map reader | the enemy's last known cell: reading 1 |
| 395 | map reader | the enemy's last known cell: reading 2 |
| 396 | map reader | the enemy's last known cell: reading 3 |
| 397 | map reader | the enemy's last known cell: reading 4 |
| 398 | map reader | the enemy's last known cell: reading 5 |
| 399 | map reader | the enemy's last known cell: reading 6 |
| 400 | map reader | the enemy's last known cell: reading 7 |
| 401 | map reader | the enemy's last known cell: reading 8 |
| 402 | map reader | the enemy's last known cell: reading 9 |
| 403 | map reader | the enemy's last known cell: reading 10 |
| 404 | map reader | the enemy's last known cell: reading 11 |
| 405 | map reader | the enemy's last known cell: reading 12 |
| 406 | map reader | the enemy's last known cell: reading 13 |
| 407 | map reader | the enemy's last known cell: reading 14 |
| 408 | map reader | the enemy's last known cell: reading 15 |
| 409 | intention | going for the yellow armor |
| 410 | intention | going for the second yellow armor |
| 411 | dropped weapon | nearest dropped weapon in view: forward |
| 412 | dropped weapon | nearest dropped weapon in view: left |
| 413 | dropped weapon | nearest dropped weapon in view: up |
| 414 | dropped weapon | a dropped weapon is in view |
| 415 | dropped weapon | the dropped weapon is a rocket launcher |
| 416 | dropped weapon | the dropped weapon is a lightning gun |
| 417 | dropped weapon | the dropped weapon is a railgun |
| 418 | dropped weapon | the dropped weapon's time left |
| 419 | his movement | his speed over the ground |
| 420 | his movement | the way he moves against his view: sin |
| 421 | his movement | the way he moves against his view: cos |
| 422 | his movement | speed gained in the last 100 ms |
| 423 | lead | meeting point: crosshair error left-right, coarse |
| 424 | lead | meeting point: crosshair error left-right, fine |
| 425 | lead | meeting point: crosshair error up-down, coarse |
| 426 | lead | meeting point: crosshair error up-down, fine |
| 427 | lead | the shot's flight time |
| 428 | lead | the floor under the meeting point lies below it by |
| 429 | jump ahead | a jump is ahead on his way |
| 430 | jump ahead | the speed the jump needs |
| 431 | jump ahead | the way to the jump's take-off |
| 432 | jump ahead | the jump's length |
| 433 | jump ahead | the jump's rise |
| 434 | grenade arc | grenade arc: view error left-right, coarse |
| 435 | grenade arc | grenade arc: view error left-right, fine |
| 436 | grenade arc | grenade arc: view error up-down, coarse |
| 437 | grenade arc | grenade arc: view error up-down, fine |
| 438 | grenade arc | the grenade's flight time |
| 439 | grenade arc | the grenade reaches |
| 440 | projectiles | third nearest enemy projectile: position forward |
| 441 | projectiles | third nearest enemy projectile: position left |
| 442 | projectiles | third nearest enemy projectile: position up |
| 443 | projectiles | third nearest enemy projectile: velocity forward |
| 444 | projectiles | third nearest enemy projectile: velocity left |
| 445 | projectiles | third nearest enemy projectile: velocity up |
| 446 | projectiles | third nearest enemy projectile: is a rocket |
| 447 | projectiles | third nearest enemy projectile: is a grenade |
| 448 | projectiles | third nearest enemy projectile: is a plasma |
| 449 | projectiles | fourth nearest enemy projectile: position forward |
| 450 | projectiles | fourth nearest enemy projectile: position left |
| 451 | projectiles | fourth nearest enemy projectile: position up |
| 452 | projectiles | fourth nearest enemy projectile: velocity forward |
| 453 | projectiles | fourth nearest enemy projectile: velocity left |
| 454 | projectiles | fourth nearest enemy projectile: velocity up |
| 455 | projectiles | fourth nearest enemy projectile: is a rocket |
| 456 | projectiles | fourth nearest enemy projectile: is a grenade |
| 457 | projectiles | fourth nearest enemy projectile: is a plasma |
| 458 | projectiles | fifth nearest enemy projectile: position forward |
| 459 | projectiles | fifth nearest enemy projectile: position left |
| 460 | projectiles | fifth nearest enemy projectile: position up |
| 461 | projectiles | fifth nearest enemy projectile: velocity forward |
| 462 | projectiles | fifth nearest enemy projectile: velocity left |
| 463 | projectiles | fifth nearest enemy projectile: velocity up |
| 464 | projectiles | fifth nearest enemy projectile: is a rocket |
| 465 | projectiles | fifth nearest enemy projectile: is a grenade |
| 466 | projectiles | fifth nearest enemy projectile: is a plasma |
| 467 | projectiles | sixth nearest enemy projectile: position forward |
| 468 | projectiles | sixth nearest enemy projectile: position left |
| 469 | projectiles | sixth nearest enemy projectile: position up |
| 470 | projectiles | sixth nearest enemy projectile: velocity forward |
| 471 | projectiles | sixth nearest enemy projectile: velocity left |
| 472 | projectiles | sixth nearest enemy projectile: velocity up |
| 473 | projectiles | sixth nearest enemy projectile: is a rocket |
| 474 | projectiles | sixth nearest enemy projectile: is a grenade |
| 475 | projectiles | sixth nearest enemy projectile: is a plasma |
| 476 | projectiles | nearest enemy projectile: a grenade's fuse left |
| 477 | projectiles | nearest enemy projectile: seconds until it passes closest to him |
| 478 | projectiles | nearest enemy projectile: how close it passes |
| 479 | projectiles | second nearest enemy projectile: a grenade's fuse left |
| 480 | projectiles | second nearest enemy projectile: seconds until it passes closest to him |
| 481 | projectiles | second nearest enemy projectile: how close it passes |
| 482 | projectiles | third nearest enemy projectile: a grenade's fuse left |
| 483 | projectiles | third nearest enemy projectile: seconds until it passes closest to him |
| 484 | projectiles | third nearest enemy projectile: how close it passes |
| 485 | projectiles | fourth nearest enemy projectile: a grenade's fuse left |
| 486 | projectiles | fourth nearest enemy projectile: seconds until it passes closest to him |
| 487 | projectiles | fourth nearest enemy projectile: how close it passes |
| 488 | projectiles | fifth nearest enemy projectile: a grenade's fuse left |
| 489 | projectiles | fifth nearest enemy projectile: seconds until it passes closest to him |
| 490 | projectiles | fifth nearest enemy projectile: how close it passes |
| 491 | projectiles | sixth nearest enemy projectile: a grenade's fuse left |
| 492 | projectiles | sixth nearest enemy projectile: seconds until it passes closest to him |
| 493 | projectiles | sixth nearest enemy projectile: how close it passes |
| 494 | intention | his intention is the enemy |
| 495 | game left and his noise | share of the time left |
| 496 | game left and his noise | how loud he has been |
| 497 | game left and his noise | made a noise near a believed enemy |
| 498 | his place on the map | height among the map's standing places |
| 499 | his place on the map | pros in this cell: outcome over expected |
| 500 | his place on the map | pros in this cell: sightings |
| 501 | his place on the map | pros in this cell: rockets in hand |
| 502 | his place on the map | pros in this cell: rail in hand |
| 503 | his place on the map | pros in this cell: lightning in hand |
| 504 | his place on the map | pros in this cell: push share |
| 505 | his place on the map | this cell has numbers |
| 506 | his place on the map | blind-shot places with a clear line |
| 507 | what he knows of the enemy | seconds since he last heard him |
| 508 | what he knows of the enemy | where he last heard him: forward |
| 509 | what he knows of the enemy | where he last heard him: left |
| 510 | what he knows of the enemy | where he last heard him: up |
| 511 | what he knows of the enemy | how far he can have got since |
| 512 | what he knows of the enemy | damage he dealt the enemy since the enemy's spawn (second copy) |
| 513 | what he knows of the enemy | seconds since his life began |
| 514 | what he knows of the enemy | his last death is known |
| 515 | what he knows of the enemy | times he took the mega health this life |
| 516 | what he knows of the enemy | times he took the red armor this life |
| 517 | what he knows of the enemy | times he took a yellow or green armor this life |
| 518 | what he knows of the enemy | seen with rockets this life |
| 519 | what he knows of the enemy | seen with rail this life |
| 520 | what he knows of the enemy | seen with lightning this life |
| 521 | since he took each item | since he took: nearest mega health |
| 522 | since he took each item | since he took: nearest red armor |
| 523 | since he took each item | since he took: nearest rocket launcher |
| 524 | since he took each item | since he took: nearest railgun |
| 525 | since he took each item | since he took: nearest lightning gun |
| 526 | since he took each item | since he took: nearest shotgun |
| 527 | since he took each item | since he took: nearest grenade launcher |
| 528 | since he took each item | since he took: nearest plasma gun |
| 529 | since he took each item | since he took: nearest heavy machine gun |
| 530 | since he took each item | since he took: nearest health (25 or 50) |
| 531 | since he took each item | since he took: second nearest health |
| 532 | since he took each item | since he took: nearest health bubble or armor shard |
| 533 | since he took each item | since he took: second nearest bubble or shard |
| 534 | blind-shot places | place 1: forward |
| 535 | blind-shot places | place 1: left |
| 536 | blind-shot places | place 1: up |
| 537 | blind-shot places | place 1: distance |
| 538 | blind-shot places | place 1: clear line |
| 539 | blind-shot places | place 1: share of the pros' blind shots |
| 540 | blind-shot places | place 1: pros meet the enemy there |
| 541 | blind-shot places | place 1: pros hit the enemy there |
| 542 | blind-shot places | place 1: outcome over expected standing there |
| 543 | blind-shot places | place 2: forward |
| 544 | blind-shot places | place 2: left |
| 545 | blind-shot places | place 2: up |
| 546 | blind-shot places | place 2: distance |
| 547 | blind-shot places | place 2: clear line |
| 548 | blind-shot places | place 2: share of the pros' blind shots |
| 549 | blind-shot places | place 2: pros meet the enemy there |
| 550 | blind-shot places | place 2: pros hit the enemy there |
| 551 | blind-shot places | place 2: outcome over expected standing there |
| 552 | blind-shot places | place 3: forward |
| 553 | blind-shot places | place 3: left |
| 554 | blind-shot places | place 3: up |
| 555 | blind-shot places | place 3: distance |
| 556 | blind-shot places | place 3: clear line |
| 557 | blind-shot places | place 3: share of the pros' blind shots |
| 558 | blind-shot places | place 3: pros meet the enemy there |
| 559 | blind-shot places | place 3: pros hit the enemy there |
| 560 | blind-shot places | place 3: outcome over expected standing there |
| 561 | blind-shot places | place 4: forward |
| 562 | blind-shot places | place 4: left |
| 563 | blind-shot places | place 4: up |
| 564 | blind-shot places | place 4: distance |
| 565 | blind-shot places | place 4: clear line |
| 566 | blind-shot places | place 4: share of the pros' blind shots |
| 567 | blind-shot places | place 4: pros meet the enemy there |
| 568 | blind-shot places | place 4: pros hit the enemy there |
| 569 | blind-shot places | place 4: outcome over expected standing there |
| 570 | blind-shot places | place 5: forward |
| 571 | blind-shot places | place 5: left |
| 572 | blind-shot places | place 5: up |
| 573 | blind-shot places | place 5: distance |
| 574 | blind-shot places | place 5: clear line |
| 575 | blind-shot places | place 5: share of the pros' blind shots |
| 576 | blind-shot places | place 5: pros meet the enemy there |
| 577 | blind-shot places | place 5: pros hit the enemy there |
| 578 | blind-shot places | place 5: outcome over expected standing there |
| 579 | blind-shot places | place 6: forward |
| 580 | blind-shot places | place 6: left |
| 581 | blind-shot places | place 6: up |
| 582 | blind-shot places | place 6: distance |
| 583 | blind-shot places | place 6: clear line |
| 584 | blind-shot places | place 6: share of the pros' blind shots |
| 585 | blind-shot places | place 6: pros meet the enemy there |
| 586 | blind-shot places | place 6: pros hit the enemy there |
| 587 | blind-shot places | place 6: outcome over expected standing there |
| 588 | blind-shot places | place 7: forward |
| 589 | blind-shot places | place 7: left |
| 590 | blind-shot places | place 7: up |
| 591 | blind-shot places | place 7: distance |
| 592 | blind-shot places | place 7: clear line |
| 593 | blind-shot places | place 7: share of the pros' blind shots |
| 594 | blind-shot places | place 7: pros meet the enemy there |
| 595 | blind-shot places | place 7: pros hit the enemy there |
| 596 | blind-shot places | place 7: outcome over expected standing there |
| 597 | blind-shot places | place 8: forward |
| 598 | blind-shot places | place 8: left |
| 599 | blind-shot places | place 8: up |
| 600 | blind-shot places | place 8: distance |
| 601 | blind-shot places | place 8: clear line |
| 602 | blind-shot places | place 8: share of the pros' blind shots |
| 603 | blind-shot places | place 8: pros meet the enemy there |
| 604 | blind-shot places | place 8: pros hit the enemy there |
| 605 | blind-shot places | place 8: outcome over expected standing there |
| 606 | holding places | hold 1: forward |
| 607 | holding places | hold 1: left |
| 608 | holding places | hold 1: up |
| 609 | holding places | hold 1: way |
| 610 | holding places | hold 1: share of the pros' holds |
| 611 | holding places | hold 1: outcome over expected standing there |
| 612 | holding places | hold 1: his target |
| 613 | holding places | hold 2: forward |
| 614 | holding places | hold 2: left |
| 615 | holding places | hold 2: up |
| 616 | holding places | hold 2: way |
| 617 | holding places | hold 2: share of the pros' holds |
| 618 | holding places | hold 2: outcome over expected standing there |
| 619 | holding places | hold 2: his target |
| 620 | holding places | hold 3: forward |
| 621 | holding places | hold 3: left |
| 622 | holding places | hold 3: up |
| 623 | holding places | hold 3: way |
| 624 | holding places | hold 3: share of the pros' holds |
| 625 | holding places | hold 3: outcome over expected standing there |
| 626 | holding places | hold 3: his target |
| 627 | holding places | hold 4: forward |
| 628 | holding places | hold 4: left |
| 629 | holding places | hold 4: up |
| 630 | holding places | hold 4: way |
| 631 | holding places | hold 4: share of the pros' holds |
| 632 | holding places | hold 4: outcome over expected standing there |
| 633 | holding places | hold 4: his target |
| 634 | holding places | hold 5: forward |
| 635 | holding places | hold 5: left |
| 636 | holding places | hold 5: up |
| 637 | holding places | hold 5: way |
| 638 | holding places | hold 5: share of the pros' holds |
| 639 | holding places | hold 5: outcome over expected standing there |
| 640 | holding places | hold 5: his target |
| 641 | holding places | hold 6: forward |
| 642 | holding places | hold 6: left |
| 643 | holding places | hold 6: up |
| 644 | holding places | hold 6: way |
| 645 | holding places | hold 6: share of the pros' holds |
| 646 | holding places | hold 6: outcome over expected standing there |
| 647 | holding places | hold 6: his target |
| 648 | holding places | hold 7: forward |
| 649 | holding places | hold 7: left |
| 650 | holding places | hold 7: up |
| 651 | holding places | hold 7: way |
| 652 | holding places | hold 7: share of the pros' holds |
| 653 | holding places | hold 7: outcome over expected standing there |
| 654 | holding places | hold 7: his target |
| 655 | holding places | hold 8: forward |
| 656 | holding places | hold 8: left |
| 657 | holding places | hold 8: up |
| 658 | holding places | hold 8: way |
| 659 | holding places | hold 8: share of the pros' holds |
| 660 | holding places | hold 8: outcome over expected standing there |
| 661 | holding places | hold 8: his target |
| 662 | enemy stack | seconds since his stack was pinned |
| 663 | rocket aim | backstop: on |
| 664 | rocket aim | backstop: distance |
| 665 | rocket aim | backstop: height |
| 666 | rocket aim | backstop: against the enemy |
| 667 | rocket aim | backstop: splash on him |
| 668 | rocket aim | floor point: on |
| 669 | rocket aim | floor point: yaw coarse |
| 670 | rocket aim | floor point: yaw fine |
| 671 | rocket aim | floor point: pitch coarse |
| 672 | rocket aim | floor point: pitch fine |
| 673 | rocket aim | floor point: floor found |
| 674 | rocket aim | floor point: his height over it |
| 675 | rocket aim | floor point: flight |
| 676 | rocket aim | floor point: clear |
| 677 | rocket aim | wall by him: found |
| 678 | rocket aim | wall by him: direction sin |
| 679 | rocket aim | wall by him: direction cos |
| 680 | rocket aim | wall by him: distance |
| 681 | rocket aim | wall by him: yaw |
| 682 | rocket aim | wall by him: pitch |
| 683 | hearing | trend known |
| 684 | small items | small place 1: is bubbles |
| 685 | small items | small place 1: is 25 health |
| 686 | small items | small place 1: is 50 health |
| 687 | small items | small place 1: is shards |
| 688 | small items | small place 1: is green armor |
| 689 | small items | small place 1: forward |
| 690 | small items | small place 1: left |
| 691 | small items | small place 1: up |
| 692 | small items | small place 1: way |
| 693 | small items | small place 1: step forward |
| 694 | small items | small place 1: step left |
| 695 | small items | small place 1: something there |
| 696 | small items | small place 1: gives him |
| 697 | small items | small place 2: is bubbles |
| 698 | small items | small place 2: is 25 health |
| 699 | small items | small place 2: is 50 health |
| 700 | small items | small place 2: is shards |
| 701 | small items | small place 2: is green armor |
| 702 | small items | small place 2: forward |
| 703 | small items | small place 2: left |
| 704 | small items | small place 2: up |
| 705 | small items | small place 2: way |
| 706 | small items | small place 2: step forward |
| 707 | small items | small place 2: step left |
| 708 | small items | small place 2: something there |
| 709 | small items | small place 2: gives him |
| 710 | small items | small place 3: is bubbles |
| 711 | small items | small place 3: is 25 health |
| 712 | small items | small place 3: is 50 health |
| 713 | small items | small place 3: is shards |
| 714 | small items | small place 3: is green armor |
| 715 | small items | small place 3: forward |
| 716 | small items | small place 3: left |
| 717 | small items | small place 3: up |
| 718 | small items | small place 3: way |
| 719 | small items | small place 3: step forward |
| 720 | small items | small place 3: step left |
| 721 | small items | small place 3: something there |
| 722 | small items | small place 3: gives him |
| 723 | small items | small place 4: is bubbles |
| 724 | small items | small place 4: is 25 health |
| 725 | small items | small place 4: is 50 health |
| 726 | small items | small place 4: is shards |
| 727 | small items | small place 4: is green armor |
| 728 | small items | small place 4: forward |
| 729 | small items | small place 4: left |
| 730 | small items | small place 4: up |
| 731 | small items | small place 4: way |
| 732 | small items | small place 4: step forward |
| 733 | small items | small place 4: step left |
| 734 | small items | small place 4: something there |
| 735 | small items | small place 4: gives him |
| 736 | small items | small place 5: is bubbles |
| 737 | small items | small place 5: is 25 health |
| 738 | small items | small place 5: is 50 health |
| 739 | small items | small place 5: is shards |
| 740 | small items | small place 5: is green armor |
| 741 | small items | small place 5: forward |
| 742 | small items | small place 5: left |
| 743 | small items | small place 5: up |
| 744 | small items | small place 5: way |
| 745 | small items | small place 5: step forward |
| 746 | small items | small place 5: step left |
| 747 | small items | small place 5: something there |
| 748 | small items | small place 5: gives him |
| 749 | small items | small place 6: is bubbles |
| 750 | small items | small place 6: is 25 health |
| 751 | small items | small place 6: is 50 health |
| 752 | small items | small place 6: is shards |
| 753 | small items | small place 6: is green armor |
| 754 | small items | small place 6: forward |
| 755 | small items | small place 6: left |
| 756 | small items | small place 6: up |
| 757 | small items | small place 6: way |
| 758 | small items | small place 6: step forward |
| 759 | small items | small place 6: step left |
| 760 | small items | small place 6: something there |
| 761 | small items | small place 6: gives him |
| 762 | small items | small place 7: is bubbles |
| 763 | small items | small place 7: is 25 health |
| 764 | small items | small place 7: is 50 health |
| 765 | small items | small place 7: is shards |
| 766 | small items | small place 7: is green armor |
| 767 | small items | small place 7: forward |
| 768 | small items | small place 7: left |
| 769 | small items | small place 7: up |
| 770 | small items | small place 7: way |
| 771 | small items | small place 7: step forward |
| 772 | small items | small place 7: step left |
| 773 | small items | small place 7: something there |
| 774 | small items | small place 7: gives him |
| 775 | small items | small place 8: there |
| 776 | small items | small place 8: is bubbles |
| 777 | small items | small place 8: is 25 health |
| 778 | small items | small place 8: is 50 health |
| 779 | small items | small place 8: is shards |
| 780 | small items | small place 8: is green armor |
| 781 | small items | small place 8: forward |
| 782 | small items | small place 8: left |
| 783 | small items | small place 8: up |
| 784 | small items | small place 8: way |
| 785 | small items | small place 8: step forward |
| 786 | small items | small place 8: step left |
| 787 | small items | small place 8: something there |
| 788 | small items | small place 8: gives him |
| 789 | dodge | dodge: the enemy's aim passes him, sideways |
| 790 | dodge | dodge: the enemy's aim passes him, up or down |
| 791 | dodge | dodge: his crossing of the enemy's line of fire |
| 792 | dodge | dodge: the crossing's change |
| 793 | dodge | dodge: damage taken, short |
| 794 | dodge | dodge: damage taken, long |
| 795 | dodge | dodge: the enemy's lightning on him |
| 796 | fight options | fight option: at him |
| 797 | fight options | fight option: cut off |
| 798 | fight options | fight option: an angle |
| 799 | fight options | fight option: back off |
| 800 | fight options | fight place: direction sin |
| 801 | fight options | fight place: direction cos |
| 802 | fight options | fight place: pitch |
| 803 | fight options | fight place: distance |
| 804 | fight options | fight place: height |
| 805 | fight options | fight place: valid |
| 806 | fight options | fight look: direction sin |
| 807 | fight options | fight look: direction cos |
| 808 | fight options | fight look: pitch |
| 809 | fight options | fight look: distance |
| 810 | fight options | fight look: valid |
| 811 | fight options | seconds headed there |
| 812 | fight options | fight network's score: at him |
| 813 | fight options | fight network's score: cut off |
| 814 | fight options | fight network's score: an angle |
| 815 | fight options | fight network's score: back off |
| 816 | yellow armor timers | yellow armor: known to be taken |
| 817 | yellow armor timers | yellow armor: how long ago |
| 818 | yellow armor timers | second yellow armor: known to be taken |
| 819 | yellow armor timers | second yellow armor: how long ago |
| 820 | where the brain expects the enemy | the brain's enemy in 1 s: forward |
| 821 | where the brain expects the enemy | the brain's enemy in 1 s: left |
| 822 | where the brain expects the enemy | the brain's enemy in 1 s: up |
| 823 | where the brain expects the enemy | the brain's enemy in 1 s: distance |
| 824 | where the brain expects the enemy | the brain's enemy in 2 s: forward |
| 825 | where the brain expects the enemy | the brain's enemy in 2 s: left |
| 826 | where the brain expects the enemy | the brain's enemy in 2 s: up |
| 827 | where the brain expects the enemy | the brain's enemy in 2 s: distance |
| 828 | where the brain expects the enemy | the brain's enemy in 4 s: forward |
| 829 | where the brain expects the enemy | the brain's enemy in 4 s: left |
| 830 | where the brain expects the enemy | the brain's enemy in 4 s: up |
| 831 | where the brain expects the enemy | the brain's enemy in 4 s: distance |
| 832 | where the brain expects the enemy | the brain's places ahead: there is an answer |
| 833 | sight rays, close walls and cover | view distance: 28 deg right, 25 deg up |
| 834 | sight rays, close walls and cover | view distance: 9 deg right, 25 deg up |
| 835 | sight rays, close walls and cover | view distance: 9 deg left, 25 deg up |
| 836 | sight rays, close walls and cover | view distance: 28 deg left, 25 deg up |
| 837 | sight rays, close walls and cover | view distance: 40 deg right, 11 deg up |
| 838 | sight rays, close walls and cover | view distance: 28 deg right, 11 deg up |
| 839 | sight rays, close walls and cover | view distance: 20 deg right, 11 deg up |
| 840 | sight rays, close walls and cover | view distance: 9 deg right, 11 deg up |
| 841 | sight rays, close walls and cover | view distance: 0 deg ahead, 11 deg up |
| 842 | sight rays, close walls and cover | view distance: 9 deg left, 11 deg up |
| 843 | sight rays, close walls and cover | view distance: 20 deg left, 11 deg up |
| 844 | sight rays, close walls and cover | view distance: 28 deg left, 11 deg up |
| 845 | sight rays, close walls and cover | view distance: 40 deg left, 11 deg up |
| 846 | sight rays, close walls and cover | view distance: 28 deg right, 0 deg level |
| 847 | sight rays, close walls and cover | view distance: 9 deg right, 0 deg level |
| 848 | sight rays, close walls and cover | view distance: 9 deg left, 0 deg level |
| 849 | sight rays, close walls and cover | view distance: 28 deg left, 0 deg level |
| 850 | sight rays, close walls and cover | view distance: 40 deg right, 11 deg down |
| 851 | sight rays, close walls and cover | view distance: 28 deg right, 11 deg down |
| 852 | sight rays, close walls and cover | view distance: 20 deg right, 11 deg down |
| 853 | sight rays, close walls and cover | view distance: 9 deg right, 11 deg down |
| 854 | sight rays, close walls and cover | view distance: 0 deg ahead, 11 deg down |
| 855 | sight rays, close walls and cover | view distance: 9 deg left, 11 deg down |
| 856 | sight rays, close walls and cover | view distance: 20 deg left, 11 deg down |
| 857 | sight rays, close walls and cover | view distance: 28 deg left, 11 deg down |
| 858 | sight rays, close walls and cover | view distance: 40 deg left, 11 deg down |
| 859 | sight rays, close walls and cover | view distance: 28 deg right, 25 deg down |
| 860 | sight rays, close walls and cover | view distance: 9 deg right, 25 deg down |
| 861 | sight rays, close walls and cover | view distance: 9 deg left, 25 deg down |
| 862 | sight rays, close walls and cover | view distance: 28 deg left, 25 deg down |
| 863 | sight rays, close walls and cover | close wall distance at 0.0 deg |
| 864 | sight rays, close walls and cover | close wall distance at 22.5 deg |
| 865 | sight rays, close walls and cover | close wall distance at 45.0 deg |
| 866 | sight rays, close walls and cover | close wall distance at 67.5 deg |
| 867 | sight rays, close walls and cover | close wall distance at 90.0 deg |
| 868 | sight rays, close walls and cover | close wall distance at 112.5 deg |
| 869 | sight rays, close walls and cover | close wall distance at 135.0 deg |
| 870 | sight rays, close walls and cover | close wall distance at 157.5 deg |
| 871 | sight rays, close walls and cover | close wall distance at 180.0 deg |
| 872 | sight rays, close walls and cover | close wall distance at 202.5 deg |
| 873 | sight rays, close walls and cover | close wall distance at 225.0 deg |
| 874 | sight rays, close walls and cover | close wall distance at 247.5 deg |
| 875 | sight rays, close walls and cover | close wall distance at 270.0 deg |
| 876 | sight rays, close walls and cover | close wall distance at 292.5 deg |
| 877 | sight rays, close walls and cover | close wall distance at 315.0 deg |
| 878 | sight rays, close walls and cover | close wall distance at 337.5 deg |
| 879 | sight rays, close walls and cover | cover: in cover |
| 880 | sight rays, close walls and cover | cover: step left |
| 881 | sight rays, close walls and cover | cover: step right |
| 882 | sight rays, close walls and cover | cover: step back |
| 883 | splash places | rocket lip: on |
| 884 | splash places | rocket lip: yaw |
| 885 | splash places | rocket lip: pitch |
| 886 | splash places | rocket lip: splash overlap |
| 887 | keys held and waits | ring finger (strafe left): time until free |
| 888 | keys held and waits | middle finger (forward / back): time until free |
| 889 | keys held and waits | index finger (strafe right): time until free |
| 890 | keys held and waits | thumb (jump): time until free |
| 891 | keys held and waits | little finger (crouch, walk): time until free |
| 892 | keys held and waits | fire finger: time until free |
| 893 | keys held and waits | weapon keys: time until free |
| 894 | keys held and waits | walk key held |
| 895 | keys held and waits | fire button held |
| 896 | slide | slide left-right: the enemy's part |
| 897 | slide | slide left-right: his own part |
| 898 | slide | slide up-down: the enemy's part |
| 899 | slide | slide up-down: his own part |
| 900 | slide | his sideways speed to the line |
| 901 | slide | his closing speed |
| 902 | slide | time until he lands |
| 903 | what he knows of the enemy | a place is believed |
| 904 | what he knows of the enemy | believed place: forward |
| 905 | what he knows of the enemy | believed place: left |
| 906 | what he knows of the enemy | believed place: up |

### His targets: the holding places

Where his network's HOLD_TARGETS is false (the per-player block above: False), the scores of targets 9 to 16 (H1, H2, H3, H4, H5, H6, H7, H8) are set to -10000.0 after every add of the hands' scores but the slow plan's pull and the fight lever, which are finite (teacher/torch_policy.py Policy.out_; policy_check.hold_bound): those targets are never drawn and the other targets keep their ratios.

### The movement-and-aim part (beside the hands)

On: True (the run's [settings]). Three heads, each one hidden layer (tanh) of 64 / 64 / 32, the last layer of each at zero at the start; each adds to the hands' final scores, in the frame's order (teacher/train/draw30.py frame):

1. keys: reads his memory (512 numbers); adds to forward/back, strafe, jump/crouch (9 scores). The keys and walk are drawn.
2. the keys that will play (game/keys_will_play.py: the game's own finger rule, nothing changed): 11 numbers (back, no forward/back, forward, left, no strafe, right, no jump/crouch, jump, crouch, walk off, walk on).
3. aim: reads his memory and those 11; adds to turn (61) and pitch (35). Turn and pitch are drawn through the dice below.
4. fire: reads his memory, those 11 and the turn and pitch steps just drawn (4 numbers: each degrees / 10 and tanh(degrees / 5)); adds to the score of 'fire held'. Fire is drawn from its final odds, coupled to the draw made before the add (fire_couple: an exact draw that changes the earlier one as little as can be).

Its cost, in the learner: weight x (the mean square of each head's add, summed over the three heads), his memory detached (it moves the part alone); weight 0.01 (the run's [settings]).

### The aim's dice

Turn and pitch are each drawn through a lean z per seat: z = r z_before + sqrt(1 - r^2) fresh, r = exp(-25 ms / memory) (0 for a memory of 0: a fresh roll); a new life or round starts a fresh z; the step played is the one whose place in the odds laid side by side holds the share of a bell curve below z (game/aim_dice.py draw). Each frame's step is an exact draw from that frame's odds. The memory: the network's AIM_DICE_MEMORY_MS, saved in its block (the settings file's value 0.0 for his seats outside a run); in 3.0d's run the trainer's aim_dice_memory_ms: 0.0 at run-update 0 to 127.0 at run-update 25, a straight line, then held (the run's schedule), written into each save it makes.

### What pays the item picker

Each frame's pay is booked by term (above) and summed into parts (teacher/fight22.py groups): the hands are paid the whole. The item picker (the target's own learner, head2) is paid items + h2_cpay x fight + win_scale_items x win (teacher/train/rollout30.py _item_picker_pay); the other terms (other) are the hands' alone.

| Part | Terms |
|---|---|
| items | `item_MH`, `item_RA`, `item_YA`, `item_flat_other`, `big_order`, `items_other`, `item_decay`, `stack_diff`, `stack_keep`, `contest`, `contest_sec`, `rail_line`, `rail` |
| fight | `dmg_dealt`, `dmg_taken`, `frag`, `death`, `deaths_other`, `high` |
| win | `win_part`, `win_pay` |
| other | `jerk`, `hop`, `blind_fire`, `move_round`, `course`, `shot_price`, `blind_rocket`, `style`, `item_seek`, `way_claw`, `speed`, `speed_run`, `intent_switch`, `runs`, `drops`, `know`, `watch`, `preaim`, `lg_quiet`, `edge`, `cover`, `near_miss` |

h2_cpay: 0.0 at run-update 0 to 1.0 at run-update 10, a straight line, then held (the run's schedule). win_scale_items: 1.0 (settings/train30.toml).

## 3.0f (with what it keeps of 3.0e): what changes from 3.0d

From the code (teacher/train/inputs_30e.py, game/inputs_weapon_choice.py, game/weapon_readouts.py, game/game_pay.py, teacher/torch_policy.py, teacher/side30f.py, teacher/seat30f.py) and the run's values (settings/train30.toml, `docs/runs/3.0f/run.toml`).

### The inputs the network reads (list 30e)

918 inputs a seat: list 30d's (above) with the 11 inputs of the group 'weapon choice' at columns 903 to 913, inside the hands' part: the brain reads the first 684, the hands' encoder the first 914, the last 4 no first layer reads. A save of list 30d converted to 30e reads them at weight 0.

| Column | Group | Input |
|---|---|---|
| 903 | weapon choice | the enemy within the lightning gun's reach |
| 904 | weapon choice | the enemy's believed health |
| 905 | weapon choice | the enemy's believed armor |
| 906 | weapon choice | rocket launcher: seconds until it could fire |
| 907 | weapon choice | railgun: seconds until it could fire |
| 908 | weapon choice | lightning gun: seconds until it could fire |
| 909 | weapon choice | a rail would kill him |
| 910 | weapon choice | a direct rocket would kill him |
| 911 | weapon choice | his view's final turn on the frame before: left-right |
| 912 | weapon choice | his view's final turn on the frame before: up-down |
| 913 | weapon choice | nearest lightning gun: exists |
| 914 | what he knows of the enemy | a place is believed |
| 915 | what he knows of the enemy | believed place: forward |
| 916 | what he knows of the enemy | believed place: left |
| 917 | what he knows of the enemy | believed place: up |

### The weapon keys he cannot use

Where his network's WEAPON_KEY_MASK is true (the per-player block above: True), the weapon key's score for a weapon he does not own, or owns with less than a round, is set to -10000.0 ("never") after every add, read from his own inputs ('owns <weapon>', 'ammo: <weapon>'), in the rollout's draw, the learner's recomputation, the checks and the server alike (teacher/torch_policy.py wkey_mask): the weapons in key order rocket launcher, railgun, lightning gun, machine gun, shotgun, grenade launcher, plasma gun, heavy machine gun, gauntlet.

### The targets that lead nowhere

Where his network's ABSENT_TARGET_MASK is true (the per-player block above: True), the score of every target that leads nowhere for him for the whole round is set to -10000.0 ("never") after every add of the hands' scores but the slow plan's pull and the fight lever (finite; the lever adds to "the enemy" only), in the rollout's draw, the learner's recomputation, the item picker's own term, the checks and the server alike (teacher/torch_policy.py target_mask): a kind of item the map has not (as the railgun on Lost World, or the second yellow armor on a map with one), a holding place the map has not. The game's own answer (game/game_targets_route.py target_absent: the condition _trip_goal reads) is made with his inputs each frame and shipped beside them. Never "none" or "the enemy", and never a target whose item is taken and comes back.

### The damage pay

A point he deals pays a point's damage pay (game/game_pay.py _step_damage_pay). A point of his own splash costs DMG_TAKEN_W (0.9) x a point's pay, as a point of the enemy's damage; falls and hazards cost 1.

### His targets: the pull's floor, the decay

The slow plan's pull adds pull_g x log(max(plan odds, floor)) to his target scores; the floor is each save's own (head2.slowplan.floor, read by its player in every seat: the checks, the server, the league's seats); in 3.0f's run the trainer's pull_floor: 0.01 (the run's [settings]), on every target. No decoupled decay shrinks his target rows, the item picker's target scores or the weapon key's rows; h2_l2 (0.01 (settings/train30.toml)) decays the fight lever's net and the slow plan.

The weapon readouts (game/weapon_readouts.py WS_*, WF_*) are counted, never paid.

### The aim and the trigger know the weapon (card 18)

The movement-and-aim part is version 3 in 3.0f's saves (version 2's shape and its block, above; [64, 64, 32] hidden; teacher/train/move_aim.py): the aim's and the fire's hidden layers read, beside what they read in version 1, the row of the weapon that will be in his hand this frame; each has nine more final layers, one a weapon, reading [its hidden layer, the row], the one of that weapon added to the shared final layer's add; the fire's hidden layer and its per-weapon layers also read the trigger's facts after the turn (below). Every new weight starts at zero. The size cost is charged on the keys', the shared aim's and the shared fire's adds only. A version-1 part (3.0d's end, the control, every league file) reads no row.

The weapon that will be in his hand (game/keys_will_play.py, weapon=True): the weapon key drawn after the weapon keys' own 100 ms hold (game_keys._fingers), then game_hand.weapon_after_key (a weapon he does not own, or a seat waiting to respawn, keeps his weapon): the step's own rule.

The rows (game/weapon_rows.py, made by observe() for every seat and weapon, 33 columns): the fixed ones from the tables the simulator fires with (values in the weapons' order rl, rg, lg, mg, sg, gl, pg, hmg, g), then the live ones:

| Column | Name | Holds | Values (fixed) |
|---|---|---|---|
| 0 | damage a hit | the damage of one hit / 100 (the shotgun's: one pellet's, 5; its expected damage at his distance is a live fact) (from W_DMG) | 1, 0.8, 0.06, 0.05, 0.05, 1, 0.2, 0.08, 0.5 |
| 1 | seconds between shots | the reload after a shot, seconds / 1.5 (the railgun's 1.5 reads 1) (from W_REFIRE) | 0.5333, 1, 0.03333, 0.06667, 0.6667, 0.5333, 0.06667, 0.05, 0.2667 |
| 2 | instant | 1: the shot lands on the frame it leaves (a trace: rail, lightning, the machine guns, the shotgun's pellets, the gauntlet); 0: a projectile that flies (from W_KIND) | 0, 1, 1, 1, 1, 0, 0, 1, 1 |
| 3 | flight seconds per 1,000 units | 1,000 / the projectile's speed (rocket 1, grenade 1.43, plasma 0.5); 0 for an instant weapon (from P_SPEED) | 1, 0, 0, 0, 0, 1.429, 0.5, 0, 0 |
| 4 | reach | how far the weapon reaches, thousands of units, clipped at 2: the game's W_RANGE for the instant weapons (lightning 0.768, gauntlet 0.052, the others 8.192); 8.192 for the rocket and the plasma gun (they fly until they meet something); 0.6125 for the grenade (its arc's longest throw on level ground) (from W_RANGE, P_SPEED, P_FUSE) | 2, 2, 0.768, 2, 2, 0.6125, 2, 2, 0.052 |
| 5 | spread | the shot's spread, degrees / 3: the shotgun's pellets' gaussian (3), the machine guns' cone (1.4); 0 for the others (from SG_SIGMA, MG_SPREAD) | 0, 0, 0, 0.4667, 1, 0, 0, 0.4667, 0 |
| 6 | pellets | the pellets a shot fires / 20 (the shotgun's 20 read 1; every other weapon's one shot 0.05) (from SG_PELLETS) | 0.05, 0.05, 0.05, 0.05, 1, 0.05, 0.05, 0.05, 0.05 |
| 7 | splash radius | the splash's radius / 150 (rocket 0.8, grenade 1, plasma 0.13); 0 without splash (from P_RADIUS) | 0.8, 0, 0, 0, 0, 1, 0.1333, 0, 0 |
| 8 | arcs | 1: the shot falls under gravity (the grenade) (from game_weapons_proj gravity) | 0, 0, 0, 0, 0, 1, 0, 0, 0 |
| 9 | knockback | the push of a direct hit on another player, the game's factor (lightning 1.17, rocket 0.9) (from W_KNOCK) | 0.9, 0.85, 1.167, 0.4, 0.85, 1.1, 1.1, 0.625, 1 |
| 10 | owned | 1: he owns it (the gauntlet always) | |
| 11 | in hand | 1: it is in his hand at the frame's start (before this frame's weapon key) | |
| 12 | seconds until it could fire | with it in his hand: the time until it can fire (the reload from his last shot, or a switch to it not yet done); else the time a switch to it would take (game_hand: max(the reload left, the last shot's reload + the switch's 0.425 s)); / 2 s, clipped at 1; 1 when he does not own it or has no ammo (the gauntlet always loaded) | |
| 13 | ammo | his ammo / a full load; the gauntlet 1 | |
| 14 | the enemy's place known | 1: he sees the enemy (noticed in view, as old as his reaction time) or believes a place of him (the group 'weapon choice''s place); 0 when he believes nothing or is alone on the map | |
| 15 | the enemy's distance against the reach | that place's distance from his eyes / the weapon's reach, clipped at 4; 0 when not known | |
| 16 | inside the reach | 1: that place is within the weapon's reach (the grenade: the arc reaches the floor by the enemy's place) | |
| 17 | flight time to him now | a shot's flight to where it meets him, seconds / 1.5, clipped at 2: the lead's (rocket, plasma), the arc's (grenade); 0 for an instant weapon or when the aim point is not known | |
| 18 | aim error left-right, coarse | degrees from his view to the view that puts this weapon's shot on him, left-right (left +), / 30, clipped: an instant weapon where the enemy would be now (his seen place as his aim reads it, carried over its own age at the enemy's velocity as he reads it, with gravity in the air and the floor: the group 'enemy''s lead code at the share 1; W-128), the rocket and the plasma gun the lead point (the group 'lead''s, at the weapon's own speed), the grenade the arc (the group 'grenade arc''s); 0 when not known | |
| 19 | aim error left-right, fine | the same / 2, clipped | |
| 20 | aim error up-down, coarse | the same, up-down (Quake's sign: + = down), / 15, clipped | |
| 21 | aim error up-down, fine | the same / 2, clipped | |
| 22 | the aim point is known | 1: the aim point above is made: the enemy noticed in view and he alive (the grenade: seen, or seen within 3 s, and the arc reaches); 0 otherwise, so no enemy never reads as dead on | |
| 23 | the floor under the meeting point | the lead's sixth number (rocket, plasma): how far below the meeting point the floor under it lies, degrees / 15, clipped to 0..1 (1: no floor within reach); 0 for the other weapons or when not known. PREDICTS_ENEMY_RIGHT on: from his feet there down to the floor that holds him, so 0 on the ground at any distance | |
| 24 | floor point error left-right, coarse | the rocket's only: degrees from his view to the floor point by him (the group 'rocket aim''s: under where he will be when the rocket gets there, or under the believed place of an unseen enemy), / 30, clipped | |
| 25 | floor point error left-right, fine | the same / 2, clipped | |
| 26 | floor point error up-down, coarse | the same, up-down, / 15, clipped | |
| 27 | floor point error up-down, fine | the same / 2, clipped | |
| 28 | the floor point is known | 1: the rocket's floor point is made (he owns a loaded rocket launcher or holds it, or (3.0f S1) his SIDE_TABLES is on, and he sees the enemy, the line to the point clear or not, or believes him under 2.5 s ago with a clear line to the point); 0 otherwise and on every other weapon's row | |
| 29 | crosshair on the point | 1: the line along his view crosses the enemy's box at the aim point (an instant weapon: where he would be now; rocket, plasma: at the lead point; grenade: his view within the box's own angular size around the arc's view), and the enemy is inside the weapon's reach; 0 when the aim point is not known | |
| 30 | expected damage of a hit | the damage a hit would deal at his distance / 100: the shotgun's pellets that land on a box at that distance aimed dead on (its spread, the game's own rule; 0 when the place is not known, or he does not own it while his SIDE_TABLES is off); every other weapon its damage a hit | |
| 31 | a hit would kill | 1: a hit of that expected damage would kill the enemy's believed stack by the game's armor rule (the group 'weapon choice''s belief); 0 alone on the map | |
| 32 | own splash risk | a splash weapon's only: 1 - the distance along his view to the wall or floor it meets / the splash's radius, clipped to 0..1 (0 beyond the radius); 0 and not known while he is dead; 0 for a weapon without splash, or one he does not own while his SIDE_TABLES is off | |

The columns added to each row for a seat whose SIDE_TABLES is on (game/weapon_rows.py ADD, wrows_add: 3.0f's, ex_3.0_2's rail and out-of-sight ones, ex_3.0_3's rocket ones), each with its known flag:

| Column | Name | Holds |
|---|---|---|
| 33 | the enemy's distance in half a second against the reach | the distance from his eye carried half a second by his own velocity to the enemy's place in half a second (seen: his seen place, as the group 'weapon choice' has it, carried by his velocity as he reads it over his sight delay and half a second more; unseen: the believed place itself, F.belief's, the rule's or the brain's as the belief's inputs read it: no velocity is believed) / the weapon's reach, clipped at 4; 0 when no place is known |
| 34 | inside the reach in half a second | 1: that distance is within the weapon's reach (the grenade: and its arc reaches now) |
| 35 | crosshair on the floor point's square | the rocket's only: 1 when his view is within the floor point's square seen from his eye: a 60 x 60 unit square on the floor around the floor point (FLOOR_SQUARE 30: a rocket landing there splashes a player standing at the point for at least 63), its angular half width atan(30 / the flat distance), its half height half the difference of the depression angles to its near and far edges; 0 when the floor point is not known |
| 36 | rail ready: aim error left-right, coarse | the railgun's only: degrees from his view to where the enemy will be when the rail can fire (his seen place as his aim reads it, carried by the enemy's velocity as he reads it over how old the place is this frame and the seconds until the rail could fire: the reload left, or a switch to it, inputs_weapon_choice.ready_seconds as if he owned it; the group 'enemy''s lead code, _seen_now), left-right (left +), / 30, clipped; 0 when the aim point is not known |
| 37 | rail ready: aim error left-right, fine | the same / 2, clipped |
| 38 | rail ready: aim error up-down, coarse | the same, up-down (Quake's sign: + = down), / 15, clipped |
| 39 | rail ready: aim error up-down, fine | the same / 2, clipped |
| 40 | rail ready: the target's half width | the railgun's only: the enemy's box's half width seen from his eye at that place (its 30 x 30 square seen from his bearing to it), degrees / 2, clipped at 1 |
| 41 | rail ready: the target's half height | the same, its half height (28, 20 crouched, about its middle), degrees / 2, clipped at 1 |
| 42 | rail ready: seconds until the enemy crosses the crosshair | the railgun's only: with his view held still and the enemy at his velocity as he reads it from where he would be now (the instant aim point), the first time within CROSS_S (1 s), in frames of 25 ms, that his view falls inside the enemy's box's apparent half width and half height; seconds / 1; 1 when it does not within 1 s; 0 when he is on him now |
| 43 | rail ready: how long that crossing lasts | the railgun's only: how long his held view stays inside the box on that crossing (frames x 25 ms, within the 1 s), seconds / 0.25, clipped at 1 (one frame: a click; longer: a track); 0 when there is none |
| 44 | where he appears: aim error left-right, coarse | the railgun's and the rocket launcher's: degrees from his view to the brain's predicted direction of where the enemy next comes into a clear line (the direction from his eye, in his facing at the brain's tick, turned to his view now: brain_next_errors, the same function the situation block's 'where he next appears' is made by), left-right, / 30, clipped; known while the enemy is out of his sight and the brain gives a direction |
| 45 | where he appears: aim error left-right, fine | the same / 2, clipped |
| 46 | where he appears: aim error up-down, coarse | the same, up-down, / 15, clipped |
| 47 | where he appears: aim error up-down, fine | the same / 2, clipped |
| 48 | where he appears: floor point error left-right, coarse | the rocket launcher's only: degrees from his view to the floor under the predicted entry point (the point at the brain's distance 'his distance in half a second' along that direction from his eye; the floor straight under it, the rocket's believed floor point's one computation, rocket_floor_believed), left-right, / 30, clipped; known where that direction is known and the line from his eye to the floor point is clear |
| 49 | where he appears: floor point error left-right, fine | the same / 2, clipped |
| 50 | where he appears: floor point error up-down, coarse | the same, up-down, / 15, clipped |
| 51 | where he appears: floor point error up-down, fine | the same / 2, clipped |
| 52 | where he appears: rocket flight time to the floor point | the rocket launcher's only: the seconds a rocket fired now takes to that floor point (its distance / the rocket's speed), / 2, clipped at 1 |
| 53 | rocket: along the crosshair, distance | what a rocket fired now along his view does: flown frame by frame against the enemy's box on his path (his seen place carried by his seen velocity, falling when he is in the air, his sight error in it), it bursts on him where the two meet before the wall, else at the wall or floor the line meets: the distance from its burst to the enemy's box then (1.5 units wider, as the game's splash measures it), 0 on him, / 120 (the splash radius), clipped at 2 |
| 54 | rocket: along the crosshair, damage | the damage that rocket deals him, / 100: 1 on him; else the points of its splash by the game's rule (84 at no distance, falling to 0 at 120; 0 where a wall shields him) |
| 55 | rocket: aim error to the landing point left-right | degrees from his view to where an enemy seen in the air lands (his seen place and velocity under gravity, followed along his arc to the floor or ledge it meets), left-right (left +), on a logarithmic scale: sign x log(1 + error / 2) / log(1 + 90 / 2), clipped at 1 |
| 56 | rocket: aim error to the landing point up-down | the same, up-down (Quake's sign: + = down) |
| 57 | rocket: seconds until he lands | the seconds from now until that landing / 1, clipped at 1 |
| 58 | rocket: the air shot's margin | the seconds until he lands less the flight of a rocket fired now to the meeting point, / 1, clipped to -1..1: above 0, the rocket meets him in the air |
| 59 | rocket: his box at the meeting point, half width | his box's half width seen from his eye at the meeting point (its 30 x 30 square seen from his bearing to it), degrees / 15, clipped at 1 |
| 60 | rocket: his box at the meeting point, half height | the same, its half height (28, 20 when he is seen crouched), degrees / 15, clipped at 1 |
| 61 | rocket: a clear line to the meeting point | 1: a rocket fired now at the meeting point as his aim is told it (his sight error in it) gets there without meeting a wall |
| 62 | rocket: launched by him | the seconds since his own rocket's splash or hit last threw the enemy up (off the ground, or higher while in the air: at least 100 units a second above the upward speed he would have had), while the enemy is still seen in the air, as late as his eyes see it, / 0.5, clipped at 1; 0: not launched by him |
| 63 | rocket: how long it has been ready | the seconds since the rocket launcher in his hand could first fire, / 0.8, clipped at 1; 0 while it reloads or is being raised |
| 64 | rocket: the landing shot's margin | the seconds until he lands less the flight of a rocket fired now to the landing point, / 1, clipped to -1..1: above 0, a rocket fired now bursts there before he lands; at 0, now |
| 65 | rocket: a clear line to the landing point | 1: a rocket fired now at the landing point as his aim is told it (his sight error in it) bursts within 30 units of it: no wall before it, no flight over a ledge's edge |
| 66 | rocket: aim error to the splash spot left-right | degrees from his view to the splash spot: the spot he can hit from his eye (floor, wall, ledge, ceiling, or the enemy himself) whose burst is worth most on average over the places the enemy can be when the rocket gets there (seen on the ground: he keeps going, stops, turns back, strafes to either side, jumps, by weight; seen in the air: his arc; hidden: the brain's place then and four around it as far off as it is unsure); left-right (left +), on the landing point's logarithmic scale |
| 67 | rocket: aim error to the splash spot up-down | the same, up-down (Quake's sign: + = down) |
| 68 | rocket: what the splash spot is worth | that average, points / 100: 100 where the rocket's line meets his box, else its splash by the game's rule (0 behind a wall), less 0.9 x his own splash; a spot whose splash would kill himself is never it |
| 69 | rocket: flight time to the splash spot | the seconds until a rocket fired now along that line bursts, on him or on the world, averaged over his places / 1, clipped at 1 |
| 70 | rocket: what the spot under the crosshair is worth | the same average for the spot the line along his view meets now, points / 100, clipped to -1..1 |

The trigger's facts after the turn (W-128; game/weapon_rows.py after_turn on game/game_hand.py shot_view_change: the game's own hand code without its noise, on a copy of his hand's state, gives how far his view will have moved when a shot fired this frame leaves: the frame's yaw turn x its first substep's share, the end pitch):

| Column | Name | Holds |
|---|---|---|
| 0 | aim error after the turn left-right, coarse | the row's aim error less the view's move by the time a shot fired this frame leaves (the yaw at the frame's first substep, the pitch at its end), as his hand makes it without its noise, / 30, clipped; 0 when the aim point is not known or not inside the reach |
| 1 | aim error after the turn left-right, fine | the same / 2, clipped |
| 2 | aim error after the turn up-down, coarse | the same, up-down, / 15, clipped |
| 3 | aim error after the turn up-down, fine | the same / 2, clipped |
| 4 | crosshair on the point after the turn | 1: after that move his view is inside the enemy's box's apparent half width (its square seen from his bearing) and half height around the aim point, and the point is known and inside the reach |
| 5 | rocket after the turn: distance | what a rocket fired along the view after that move does (the row's 'rocket: along the crosshair'): the distance from its burst to the enemy's box then / 120, clipped at 2, 0 on him; 0 when the enemy is not noticed in view |
| 6 | rocket after the turn: damage | the damage that rocket deals him / 100 (1 on him, else its splash); 0 behind a wall or not noticed in view |
| 7 | rocket after the turn: own splash | 1 less the distance from his eye to that burst / 120, clipped to 0..1; 0 while he is dead |
| 8 | rocket after the turn: what the spot is worth | the row's 'rocket: what the spot under the crosshair is worth' along the view after that move: the enemy seen, or hidden and believed; 0 where the row's is not known |

### 3.0f: the side tables (game/weapon_rows.py, game/enemy_rows.py, game/situation.py; the card's section 1)

Made by observe() for every seat whose per-player SIDE_TABLES is on (the block above: True), stored once beside the frame, not in the flat inputs: his nine weapon rows (33 columns and 38 added, each with a known flag, worked out for a weapon he does not own too), the enemy's nine rows (23 columns, from his own senses: game/fair_records.py), the situation block (54 columns, 26 of them the brain's beliefs filled by the one seat runner), and his own facts taken by name from his inputs (76 columns, teacher/side30f.py TOWN). Every cell a value and a known flag. The enemy's rows: damage a hit, seconds between shots, instant, flight seconds per 1,000 units, reach, spread, pellets, splash radius, arcs, knockback, in his hand as last known, how old the last known weapon is, seen or heard in his possession, the brain's belief: in his possession, the brain's belief: his ammo for it, my distance against its reach, I am inside its reach, my distance against its reach in half a second, I am inside its reach in half a second, a hit of it would kill me, his reload left after the shot I perceived, he is changing to it (seen), seconds until that switch is done. The block: the enemy's believed health, the enemy's believed armor, the enemy's believed stack, the enemy's distance, the enemy's speed toward me, the enemy's speed across my view, the enemy seen now, seconds since the enemy was seen, the enemy firing, the height between us, the enemy higher, I am higher, the enemy in the air, the enemy turned toward me, the enemy's facing off me, my health, my armor, my stack, cover: in cover, cover: step left, cover: step right, cover: step back, the nearest enemy shell: seconds to its closest pass, the nearest enemy shell: how close it passes, the nearest enemy shell: passes on my left, my ammo for the weapon in hand, the believed enemy: turn to him, the believed enemy: pitch to him, the brain: he has me in view while I cannot see him, the brain: where he next appears, turn, the brain: where he next appears, pitch, the brain: he appears within 2 s, the brain: his distance in half a second, the brain: I die first, the brain: he dies first, the brain: the fight's margin, the brain: damage I deal in 5 s, the brain: damage he deals in 5 s, the brain: the mega race, the brain: the red armor race, the brain: he is coming for me, the brain: he is going for the mega, the brain: he is going for the red armor, the brain: he is shooting at me, the brain: he is out of ammo or nearly, the brain: a shot now would hit with the rocket launcher, the brain: a shot now would hit with the railgun, the brain: a shot now would hit with the lightning gun, the brain: a shot now would hit with the machine gun, the brain: a shot now would hit with the shotgun, the brain: a shot now would hit with the grenade launcher, the brain: a shot now would hit with the plasma gun, the brain: a shot now would hit with the heavy machine gun, the brain: a shot now would hit with the gauntlet.

### 3.0f: the network's new parts (teacher/side30f.py; the card's sections 3a to 3d)

The side part (one layer of 64 over each kind of row, pooled; its add to his memory's input 256 wide, at zero), the every-frame part (128 wide, on his memory before the frame and the tables, its gradient cut from the brain: 'a shot now would hit' with each weapon; 3.0g-nc deleted its worth answer), the weapon chooser (64 wide, one network over the nine weapons: his memory, the weapon's row, the enemy's row of it, the every-frame answers, the side features; its score for the weapon in hand on 'press nothing' too), the movement-and-aim part version 3 (four reading layers at zero: the keys, the aim, the hold trigger, the click trigger), the click trigger for the weapons rl, rg, sg, gl (a copy of 3.0d's fire scores, forced off on a frame the weapon cannot fire by the game's own test, that frame left out of the learner), the body keys redrawn by the coupling once the weapon is known. The weapon key's scores are the old ones (pi rows 107:117, learnt by the usual pay: 3.0g-nc took back 3.0g's H1 freeze) plus the chooser's. (ex_3.0_3) A network made since: the chooser's scores centred over the weapons he can pick that frame (owned, with ammo), then bounded, 1.5 x tanh(score / 1.5), so two weapons' adds are at most 3.0 apart, the centred scores costing 0.01 (settings/train30.toml) x their mean square; a save made before it plays its own scores unbounded.

The item picker's item facts (routes: mega health: travel time, routes: red armor: travel time, routes: rocket launcher: travel time, routes: railgun: travel time, routes: lightning gun: travel time, routes: yellow armor: travel time, routes: second yellow armor: travel time; the stack he was short by, the brain: I die first, the brain: he dies first, the brain: the fight's margin, rocket launcher: pad believed up, rocket launcher: seconds until its pad is back, railgun: pad believed up, railgun: seconds until its pad is back, lightning gun: pad believed up, lightning gun: seconds until its pad is back; head2.xinp at zero) and the fight lever's fight facts (41 numbers: the 7 of his own inputs routes: mega health: travel time, routes: red armor: travel time, routes: rocket launcher: travel time, routes: railgun: travel time, routes: lightning gun: travel time, routes: yellow armor: travel time, routes: second yellow armor: travel time, then 34 of the seat runner's: the stack he was short by, the enemy block 0, the enemy block 1, the enemy block 2, the enemy block 3, the enemy block 4, the enemy block 5, the enemy block 6, the enemy block 7, the enemy block 8, the enemy block 9, the enemy block 10, the enemy block 11, the enemy block 12, the enemy block 13, the enemy block 14, the enemy block 0 known, the enemy block 1 known, the enemy block 2 known, the enemy block 3 known, the enemy block 4 known, the enemy block 5 known, the enemy block 6 known, the enemy block 7 known, the enemy block 8 known, the enemy block 9 known, the enemy block 10 known, the enemy block 11 known, the enemy block 12 known, the enemy block 13 known, the enemy block 14 known, the brain: the fight's margin, the brain: damage I deal in 5 s, the brain: damage he deals in 5 s; xin at zero) are given by the one seat runner (teacher/seat30f.py: the stack he was short by; the brain's answers; the big three's pads from his own item belief, the game's pad_belief, never the truth; 3.0g-nc deleted the price of a missing weapon).

### 3.0f: the brain's new readouts and its shot count (the card's section 4)

The tracker's new outputs (has_rl, has_rg, has_lg, has_mg, has_sg, has_gl, has_pg, has_hmg, has_g, ammo_rl, ammo_rg, ammo_lg, ammo_mg, ammo_sg, ammo_gl, ammo_pg, ammo_hmg, ammo_g, ens_q10, ens_q50, ens_q90, shoot_me, aims_me, dealt5, taken5, margin, low_ammo), the readout ahead's (fut05, next: his place in half a second; where he next appears and its chance within 2 s), trained on the simulator's truth, cut from the game's losses; the brain reads the count of the enemy's shots he perceived by weapon over each tick (game/fair_records.py fr_shot; belief.shots at zero).

### 3.0f: the aim signal and its bounding rule (3.0f's card, sections 2c and 2i; settings/train30.toml [f30] and [g30])

Worked out by the game for every seat whose AIM_LABEL is on (the block above: True), after the fact, drawing no random number (game/cf_aim.py: the aim label of the instant weapons; game/ledger.py: the fight's close from his own delayed senses, which the stack he was short by reads); the aim label a learning signal for turn and pitch, never pay (teacher/train/cf_loss30f.py). 3.0g deleted 3.0f's weapon, fire, freelook, price and dodge labels. (ex_3.0_3) Which weapons the aim lesson, the fire-now-or-wait lesson and the out-of-sight aim lesson judge are the run's settings (lesson_aim_weapons, lesson_click_weapons, lesson_preaim_weapons); the rocket launcher, where named, by the rocket he did not fire flown on the recorded game (game/cf_rocket.py: 0.6 s at most, the enemy within 500 units; fire now against his next real rocket within 32 frames).

| Name | Value | Description |
|---|---|---|
| chooser_cost | 0.01 | (ex_3.0_3, docs/exploiters/ex_3.0_3.md section 4; in place of 3.0g's g30_chooser_pull) the weapon chooser's scores, centred over the weapons he can pick this frame (owned, with ammo), cost this x their mean square (a frame's mean); his memory read detached: it moves the chooser's layers only [weight on a loss term] |
| f30_aim_cost | 0.001 | (card 3f, W-163) the shared aim's add, centred on each of turn and pitch, costs this x the sum of its 96 squares (a frame's mean) [weight on a loss term] |
| f30_alarm_capped | 0.5 | (ANSWERS 4) the alarm: a signal scaled down by the cap in more than this share of an update's minibatches [share 0..1] |
| f30_alarm_low | 0.01 | (ANSWERS 4) the alarm: a signal's push under this x the usual pay's on the same scores (it is not teaching) [factor] |
| f30_cap | 3.0 | (ANSWERS 2) a signal's gradient on its outputs' scores is at most this x the usual pay's whole PPO term's on the same scores over the minibatch; scaled down to it when above [factor] |
| f30_click_level_min_frames | 1 | (3.0g-nc, the click label; the builder's value) the same floor for the click label's own level: its frames are few (the start's 3.0d holds a ready rail or shotgun with the enemy in clear line on about 1 seat-frame in 3,000: about 4 a minibatch at full size, under f30_level_min_frames' 50 on every one, so at 50 its level would never be measured); a minibatch with fewer of its frames is left unscaled and does not move its averages [frames (seat-frames of the minibatch)] |
| f30_click_pull | 0.01 | (card 3f) the click trigger's pull toward where it started: this x the mean square of its two scores less their starting values [weight on a loss term] |
| f30_efp_w | 1.0 | (card 3d; the builder's) weight of the every-frame part's own lesson (squared error on the worth / 100, cross entropy on the hit) [weight on a loss term] |
| f30_level | 1.0 | (3.0g G3; the card, section 4) the aim label's multiplier is set so its push on turn and pitch is this x the usual pay's on the same scores, measured over a whole update after one warm update, and may only fall (cf_loss30f.Level); (3.0g-nc) the click label's own multiplier the same on the fire output's scores of its frames [factor] |
| f30_level_min_frames | 50 | (owner 12-13, the builder's value) (the aim label's) a minibatch with fewer of a signal's frames than this is left unscaled (scale 1) and counted in the readout, and does not move its averages [frames (seat-frames of the minibatch)] |
| f30_read_pull | 0.01 | (ANSWERS 3, card 3f) the reading layers, the side part's add to his memory and the every-frame part (3.0g H3: not the item picker's target layer): p -= lr x this x (p - where it started) [decoupled decay] |
| f30_readout_decay | 0.01 | (card 3f; W-170 S5 item 8) the brain's new readout layers (ahead.x30f, the tracker's x30f), its shot count (belief.shots), the lever's fight facts (xin): plain decay (3.0g H3: not the item picker's item facts, head2.xinp) [decoupled decay] |
| f30_scale_max | 1000000.0 | (owner 12-13, the builder's value) the level's scale is never above this (a backstop; the tiny run's weakest signal, the price, needed about 2e5 at its start) [factor] |
| f30_weapon_decay | 0.01 | (card 3f) the per-weapon layers of the aim and both triggers: p_w -= lr x this x (the share of his frames weapon w was in his hand this rollout) x p_w [decoupled decay] |
| g30_aim_budget_pitch | 0.02936 | (stage G3) the same for the pitch output: twice 3.0d's 0.01468 [nats] |
| g30_aim_budget_turn | 0.03193 | (stage G3; the card, section 4) once the turn output has moved this far within an update (its log-chance's mean fall against the played weights, as kl_heads[3]; H1: the weighted mean of the last g30_aim_budget_window minibatches' measures, not one minibatch's), the aim label stops on it for the rest of the update: twice 3.0d's 90th percentile a update (docs/runs/3.0g/measure/numbers.md: 0.01597) [nats] |
| g30_aim_budget_window | 64 | (stage H1; the design session's decision, W-199) the aim label's budget tests the weighted mean of the output's move over the last this many minibatches of the update (each minibatch's measure weighted by its frames), once that many have run; a mean since the update's start would read low [minibatches] |
| g30_aim_pull | 0.2 | (stage G0, corrected in G3; the card, section 4; BUILD.md, the changes after Gemini's review; PRINCIPLES 6.3; the builder's value in the brief's 0.1 to 0.3) every layer that writes the aim's scores (shared and per-weapon: setup_net30.G30_AIM_PULL_PFX) pulled toward where it started after each step on which the aim label pushed on its output (H1: a final layer's turn rows on turn's steps, pitch rows on pitch's, the hidden layers on either's): p -= lr x this x (p - its start). Under a steady push (Adam: about lr a step) a weight settles 1 / this = 5 from its start; with no push its distance falls by exp(-lr x this) a step [decoupled pull (per step, times the group's lr)] |
| g30_fire_pull | 0.2 | (stage H1; BUILD.md "The second build") the hold trigger's fire add (move_aim.fire, move_aim.wrow.fire_in, fire_w, fire_b) pulled toward where it started after each step, as g30_pi_aim_pull; the builder's value [decoupled pull (per step, times the group's lr)] |
| g30_mem_cap | 0.5 | (stage G3; H1: the aim label's alone, BUILD.md "The second build"; 3.0g-nc: the click label's too, each its own) a label's push on his memory (its gradient on his memory's output) at most this x the usual pay's; above it scaled down to it, each minibatch; the aim label and the click label each capped apart (two caps at this value) [factor] |
| g30_pi_aim_pull | 0.2 | (stage H1; BUILD.md "The second build": the policy's turn and pitch rows anchored) the policy's last layer's turn and pitch rows (pi 9 .. 104) pulled toward where they started after each step: p -= lr x this x (p - its start); the builder's value, the aim layers' g30_aim_pull [decoupled pull (per step, times the group's lr)] |
| g30_side_clip | 0.5 | (stage G0; the card, section 4) the side part's gradient clipped on its own to this norm, out of the main step limit (as each other part's own clip in the trainer) [gradient norm] |
| lesson_aim_weapons | "rg, mg, sg, hmg, g" | (ex_3.0_3) the weapons the aim lesson judges (game/cf_common.py set_lessons: some of rg, rl, mg, sg, hmg, g; "rg" with its flick, "rl" by the rocket flown along every turn and pitch step, game/cf_rocket.py) [weapons' names, comma separated] |
| lesson_click_weapons | "rg, sg" | (ex_3.0_3) the weapons the fire-now-or-wait lesson judges (some of rg, rl, sg; "rl": his next real rocket within one reload against the rocket not fired, less the rocket time lost) [weapons' names, comma separated] |
| lesson_hidden_level | 1.0 | (ex_3.0_3) those frames' own level in the loss, apart from the frames in view: their push on the turn, the pitch and the fire output is this x the usual pay's on the same scores (as f30_level for the others) [factor] |
| lesson_hidden_rockets | false | (ex_3.0_3, card section 3 "The same two lessons for a hidden enemy") the rockets' aim and fire-now-or-wait lessons also judge an enemy he has no clear line to but believed under 2.5 s ago, within 500 units (game/cf_rocket.py) [on or off] |
| lesson_preaim_weapons | "rg, rl" | (ex_3.0_3) the weapons the out-of-sight aim lesson judges (some of rg, rl) [weapons' names, comma separated] |
| rocket_fire_ent | 0.0 | (ex_3.0_3, card section 3) entropy weight of the fire output, beside ent_heads, on the frames the rocket in his hand can fire (x ent_coef, as ent_heads' numbers) [weight of one output] |

## Names that do not do what they say

Findings of the names' suite (tests/names/findings.py):

- FINDING [pay] ITEM_FLAT = 'MH:0.35,RA:0.30,YA:0.15' (settings [pay]); the terms item_MH, item_RA, item_YA: the declaration says 'a flat pay for taking the mega, the red armor, the yellow armor'; the code holds nothing: in game_step._step_items the flat pay is the `elif` of the by-points pay, which is on whenever ITEM_RATE_HP, ITEM_RATE_AR or ITEM_PT_LO is above 0 (all three are), and every ITEM_FLAT item is a health or an armor; the terms item_MH / item_RA / item_YA hold the by-points pay (ITEM_PT_LO 0.004 a point up to 100, ITEM_PT_HI 0.002 above): the mega from 100 health pays 0.2, not 0.35. ITEM_FLAT is a non-zero setting that pays nothing (rule 7)
- FINDING [self] mouse speed: turn; mouse speed: pitch: the declaration says "his view's turn on this frame as his hand moved it (self.mv)"; the code holds the hand's smoothed command (mv, MOUSE_SMOOTH 0.75 a frame) / 30: the view itself turns by the hand's bandwidth stage (hb, HB_FC 4 Hz) plus noise, so on the first frame of a 15 deg command the input says 3.75 deg and the view turns 1.7
- FINDING [where the brain expects the enemy] the brain's enemy in 1 / 2 / 4 s: forward, left (6 inputs): the declaration says 'forward (left) in his yaw, from his eyes now'; the code holds the place turned by his yaw converted to radians twice: game_inputs._in_where_the_brain_expects_the_enemy takes F.yaw (already radians) through np.radians again, so the turn is yaw x pi / 180 radians (23 deg of yaw turns the place by 0.4 deg): forward and left are near the map's own x and y, not his facing. Up and distance are right. The code is wrong, not the words (a change in game/, not made here)
- FINDING [outputs] his way (action column 12, N_WAYS 3): the declaration says 'his way to his target: the shortest, the second, the third'; the code holds nothing: game_targets._step_target hands intend() wy_ = None, so the column is never read and env.way stays 0. An output switched off and kept (rule 7)
- FINDING [outputs] zoom (action column 8): the declaration says 'zoom: his view narrows to ZOOM (0.4)'; the code holds nothing for a network's seat: game_keys.limit_keys sets the column to 0 for every seat the network plays (ZOOM_OFF, folded on) before the fingers read it; only a scripted seat's zoom passes. An output switched off and kept (rule 7)

Known faults (tests/known_faults.py):

- KNOWN FAULT [a cache key of id()] in game/game_senses_hearing.py, _pvs_key: hearing's cache key holds id() of the state array, a value no two processes share
- KNOWN FAULT [close spawns at the build] in game/duel_env_ffa.py, new_game (CLOSE_P_FIRST = 1.0): the game is built with close_p 1.0 and set to CLOSE_P 0 a moment later, so the spawns drawn during the build use 1.0
- KNOWN FAULT [coming or going constant 0] in game/game_senses_hearing.py, hear, for a seat whose HEAR_TREND is off (3.0c's value; live per seat in 3.0d): a closing speed of 0 for every sound: 'hearing: coming or going' is 0 on every frame
- KNOWN FAULT [every enemy death is known] in game/game_senses_hearing.py, note_death: every death of the enemy is known to him wherever it happens (as the game's frag message tells it): 'enemy's last death known' and its clock, and what that death ends: the memory of the enemy's stack, weapons and items (groups 'enemy stack', 'memory') and the believed place (group 'what he knows of the enemy')
- KNOWN FAULT [mega and red armor flags by hearing only] in game/game_senses_hearing.py, note_pickup, for a seat whose ENEMY_ITEM_SEEN is off (3.0c's value; fixed per seat in 3.0d): 'enemy has the mega health / red armor' is set for a listener within earshot of the pickup, seen or not; a pickup seen from beyond earshot does not set it (the count 'times he took ...' counts seen or heard)
- KNOWN FAULT [noise near a believed enemy is not delayed] in game/game_senses_hunt.py, note_noise, for a seat whose NOISE_DELAYED is off (3.0c's value; fixed per seat in 3.0d): tests the last known places (known2) as they stand when it runs: the enemy's true place one frame (25 ms) old, not as old as his reaction time; the belief's clock (v02_bt < 3 s) is the delayed one
- KNOWN FAULT [one game a process] in game/duel_env_ffa.py and the engine library (data's qsim.dll): a second game built in the same process plays differently from the first (the library keeps its parameters between worlds)
- KNOWN FAULT [the enemy goal leads to an item] in game/game_targets_route.py, _trip_goal, for a seat whose ENEMY_WAY is off (3.0c's value; fixed per seat in 3.0d): the goal 'EN' (the enemy) leads to the route goal nearest in seconds to where he believes the enemy is: an item's place or a holding place, not the enemy (the route field has no row for an arbitrary point)
- KNOWN FAULT [the line is rail and lightning only] in game/game_senses_hearing.py, note_shots (the trail): the enemy's shot line is recorded for the railgun and the lightning gun only, not for bullets (renamed at step 2 from 'bullet, rail or lightning line' to 'rail or lightning line')
- KNOWN FAULT [the numbers depend on numpy and scipy] in the game's float math in numpy (the movement field's nearest point, game/movement_nav.py NearestPoint, is plain numpy with no BLAS and the same on every machine: the pinned interpreter's scipy never loads, W-S04): another numpy may answer other numbers: the game is not the same game
