"""The shape and the fixed dials of 3.0c's network: the one definition, imported by teacher/torch_policy.py (the network) and
teacher/policy_check.py (the check of a save against it). What differs from network to network (its layouts: policy_check.LAYOUTS)
is each network's own (Policy.layouts), never a value here."""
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
# (3.0f, F-04) the parts a network may hold beyond 3.0c's own, each by the prefix of its parameters' names: the one table of the keys a
# file and a network may differ by (teacher/policy_check.py load_net; what each does where a file lacks it: policy_check.FILL). A key
# outside 3.0c's network and outside every prefix here is refused. Each network carries its own entry: Policy.parts, the names of the
# parts it holds
PARTS = dict(
    rdr_emb="rdr_emb",                                       # (2.2e) the rail drill's vector: ten of the league's anchors predate it
    move_aim=MOVE_AIM_PFX,                                   # (3.0d) the movement-and-aim part: no league file before 3.0d has it
    side="side.",                                            # (3.0f) the side part (teacher/side30f.py): no file before 3.0f has it
)
# (3.0f S4b) the brain's new readouts and inputs and the item picker's item facts: no file before 3.0f has them (each made at zero; a file
# without them plays as its own: policy_check._fill_30f)
PARTS.update(
    ahead30f="ahead.x30f.",                                  # the readout ahead's new last layer (the place in 0.5 s, where he next appears)
    trk30f="head2.trk.x30f.",                                # the tracker's new last layer (the bag and ammo, the stack, shooting, the margin)
    shots30f="belief.shots.",                                # the brain's shot count input
    h2x30f="head2.xinp.",                                    # the item picker's item facts' layer
)
# (3.0g-nc) the weights a save made before 3.0g-nc may hold that no network now has, by the prefix of their names: dropped when such a file
# is loaded (teacher/policy_check.py load_net, load), every other unknown key refused. The item picker's weapon scores and their add
# (head2.wsc, head2.wadd: 0 in every save 3.0d on plays; 1 in six of the league's anchors from before 3.0c, which now play without them)
RETIRED_KEYS = ("head2.wsc.", "head2.wadd")


def drop_retired(sd):
    """the state dict sd without the keys RETIRED_KEYS names (sd itself where it holds none)"""
    if not any(str(k).startswith(RETIRED_KEYS) for k in sd):
        return sd
    return {k: v for k, v in sd.items() if not str(k).startswith(RETIRED_KEYS)}
