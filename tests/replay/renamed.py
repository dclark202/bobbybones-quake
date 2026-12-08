"""The game's state attributes renamed for plain names (W-038), old name -> new name. The replay compares a game's state with a
recording's (or with an older game's) by attribute name: an attribute of the game under its new name is compared with the
recording's under its old one (play.py, compare_states.py)."""
RENAMED = {
    "_a2_dang": "_aim_vs_world_deg",
    "_air_land_f": "_frames_since_landing",
    "_evd_keep": "_delay_history_frames",
    "_evd_pick": "_sight_delay_rows",
    "_obs_rays": "_input_rays",
    "_ov_eye": "_own_eye",
    "_ov_fdir": "_own_view_dir",
    "_pf_last": "_sees_last_frame",
    "_pm": "_projectiles_beyond_two",
    "_pvs_box": "_body_clusters",
    "_pvs_eye": "_eye_clusters",
    "_raim_lip": "_splash_places",
    "_ri_tab": "_route_items_table",
    "_sm_e": "_enemy_as_seen",
    "_spr_now": "_speed_run_pay_now",
}
OLD_NAME = {new: old for old, new in RENAMED.items()}


def as_old(st):
    """a game's {attribute: hash} with the renamed attributes under their old names"""
    return {OLD_NAME.get(k, k): v for k, v in st.items()}
