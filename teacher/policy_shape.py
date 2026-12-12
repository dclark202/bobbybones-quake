"""The shape and the fixed dials of 3.0c's network: the one definition, imported by teacher/torch_policy.py (the network) and
teacher/policy_check.py (the check of a save against it)."""
H = 512                                                      # his fast memory's width
ACTION_DIMS = (3, 3, 3, 61, 35, 2, 10, 2, 2, 2, 17, 2, 3)  # the outputs' widths (forward ... way)
LEGS_D = 66                                                  # the movement network's inputs a seat
RULE_FADE_G = 1.0                                            # the rule-made inputs' fade, fully faded
TURN_MID_G = 1.0                                             # the mid turn and pitch steps fully open
BTOK_GATE = 1.0                                              # the brain's token fully open
HOLD_OUT = -1e4                                              # (3.0d, A3) a holding place's score when the network's HOLD_TARGETS is false
WKEY_OUT = -1e4                                              # (3.0e) a weapon key's score for a weapon he cannot switch to, when the network's
#                                                              WEAPON_KEY_MASK is on ("never": exp(-1e4) is 0 in float32)
ABSENT_OUT = -1e4                                            # (3.0e, change 19) a target's score where it leads nowhere for him for the whole
#                                                              round (the game's target_absent), when the network's ABSENT_TARGET_MASK is on
LEGS_SMOOTH_M = 0.0                                          # the legs guide's exact turn map
BRAIN_PFX = ("track.", "trackz.", "belief.", "ahead.", "control.", "passr.", "fight.", "space.")   # the brain's parameters' names
MOVE_AIM_PFX = "move_aim."                                   # (3.0d, B) the movement-and-aim part's parameters' names
