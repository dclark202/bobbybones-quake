"""Combat-ahead points, target intention execution, weapon teach, and opening plan."""
from game_base3 import *  # noqa: F401,F403


class GameTargetsIntentPart:
    """Intention commitment, weapon teaching, and round-opening target choices."""

    def _cmb_ahead(self):
        """(1.7) the brain's places for the enemy 1, 2, 4 s ahead [n, 3, 3] and which seats have them; the places he believes him at
        now [n, 3] and which; the places ahead or, without them, the belief, and which seats have either"""
        n = self.n
        bel, bok = self._bel_base("hunt", np.zeros(0, np.int64))
        bel = np.zeros((n, 3), np.float32) if bel is None else np.asarray(bel, np.float32)[:n]
        bok = np.zeros(n, bool) if bok is None else np.asarray(bok, bool)[:n]
        fut = getattr(self, "brain_fut", None)
        fok = np.zeros(n, bool)
        if fut is not None and len(fut) == n and getattr(self, "brain_life", None) is not None:
            fok = np.asarray(self.brain_life, bool)[:n] & np.asarray(self.brain_ok, bool)[:n]
        else:
            fut = np.zeros((n, 3, 3), np.float32)
        pred = np.where(fok[:, None, None], fut, bel[:, None, :]).astype(np.float32)
        return fut, fok, bel, bok, pred, fok | bok

    def _cmb_points(self):
        """(1.7, COMBAT) the order's points for this frame, for the seats under one: cut off, the brain's place for him at its
        horizon as it moves (none without it); spam, its kept place to fire from and its point; break off, its kept way out, his
        legs looking at the brain's place 1 s ahead (else where he believes him)"""
        n = self.n
        k = self.cmb_k[:n]
        self.cmb_ok = np.zeros(n, bool)
        self.cmb_lok = np.zeros(n, bool)
        if not (k > 0).any():
            return
        fut, fok, bel, bok, pred, pok = self._cmb_ahead()
        h_ = np.clip(self.cmb_c[:n], 0, 2)
        c_ = (k == 1) & fok
        self.cmb_rt[c_] = fut[c_, h_[c_]]
        self.cmb_lk[c_] = fut[c_, h_[c_]]
        self.cmb_ok[c_] = self.cmb_lok[c_] = True
        c_ = k == 2
        self.cmb_rt[c_], self.cmb_lk[c_] = self.cmb_frt[c_], self.cmb_flk[c_]
        self.cmb_ok[c_] = self.cmb_lok[c_] = True
        c_ = k == 3
        self.cmb_rt[c_] = self.cmb_frt[c_]
        self.cmb_lk[c_] = pred[c_, 0]
        self.cmb_ok[c_] = True
        self.cmb_lok[c_] = pok[c_]
        c_ = (k == 4) | (k == 5)                             # (2.2b, FIGHT) an angle (4), cut off at a kept place (5): the kept points
        self.cmb_rt[c_], self.cmb_lk[c_] = self.cmb_frt[c_], self.cmb_flk[c_]
        self.cmb_ok[c_] = self.cmb_lok[c_] = True

    def _cmb_arrive(self):
        """(1.7, COMBAT) after the hunt's own notes: cut off arrived (keepable) at its point; spam at its place to fire from or with
        its point in sight within CMB_SPAM_RANGE; break off at a way out that the brain's places do not see (an item: ended); an
        order without its point given up"""
        n = self.n
        k = self.cmb_k[:n]
        m = (k > 0) & (self.intent[:n] == EN_INTENT)
        if not m.any():
            return
        d_ = np.linalg.norm(self.state[:n, :3] - self.cmb_rt[:n], axis=1)
        cut_ = m & (k == 1) & self.cmb_ok & (d_ < CMB_ARRIVE_R)
        sp_ = m & (k == 2) & self.cmb_ok
        spa_ = sp_ & (d_ < CMB_SPAM_R)
        w_ = np.nonzero(sp_ & ~spa_)[0]
        if len(w_):
            eye_ = self._eye(self.state[w_])
            near_ = np.linalg.norm(self.cmb_lk[w_] - eye_, axis=1) < CMB_SPAM_RANGE
            if near_.any():
                los_ = self._los(eye_[near_], self.cmb_lk[w_][near_])
                spa_[w_[near_][los_]] = True
        at_ = m & (k == 3) & self.cmb_ok & (d_ < CMB_OUT_R)
        end_ = at_ & self.cmb_fitem[:n]
        oa_ = at_ & ~self.cmb_fitem[:n]
        oa_ = m & (k == 3) & self.cmb_ok & (self.out_qt[:n] >= OUT_LIVE) & ~end_
        oa_ = oa_ & (self.intent_t[:n] >= OUT_LIVE)
        arr_ = cut_ | spa_ | oa_
        dz_ = np.abs(self.state[:n, 2] - self.cmb_rt[:n, 2])
        dxy_ = np.linalg.norm(self.state[:n, :2] - self.cmb_rt[:n, :2], axis=1)
        arr_ = arr_ | (m & (k == 5) & self.cmb_ok & (d_ < CMB_ARRIVE_R)) | (m & (k == 4) & self.cmb_ok & (dxy_ < HOLD_R) & (dz_ < HOLD_Z))
        new_ = (arr_ & ~self.intent_arr[:n]) | (end_ & ~self.intent_done[:n])          # (counted once)
        self.intent_done = self.intent_done | arr_ | end_
        self.intent_arr = (self.intent_arr | arr_) & ~end_
        self.intent_gone = self.intent_gone | (m & ~self.cmb_ok)
        c_ = self.stats.get("cmb")
        if c_ is not None:
            cnt_ = self._counted(np.arange(n))
            np.add.at(c_, 1 + 2 * len(CMB_KINDS) + k[new_ & cnt_], 1.0)

    def keep_feat(self):
        """(1.4c; 1.7a) what the keep choice reads, per seat, after this frame (KEEP_FEAT columns): [his target's age (s),
        contact (the enemy seen or heard in the last CONTACT_S), his target, arrived (intent_arr), seconds since the arrival,
        seconds since he heard the enemy (a sound, a pickup, a pain sound), seconds since he was hit with the enemy out of view]"""
        n = self.n
        snd_ = np.minimum(np.minimum(self.ear_t[:n], self.snd_t[:n].min(1)), self.pain_t[:n])
        kf_ = np.stack([self.intent_t[:n], (self.seen_t[:n] < CONTACT_S), self.intent[:n], self.intent_arr[:n], self.arr_t[:n],
                        snd_, self.khit_t[:n]], 1).astype(np.float32)
        return kf_

    def intend(self, choice, who, way=None):
        """the intention head: read once a second per player (staggered), at once after a spawn; held in between.
        who = the players it applies to (the game-server plugin passes one). Returns who was read this frame.
        With a keep column (env.step; see KEEP_FEAT): in a second the coin gave to the keep choice, read at its keep readings
        (five a second) instead. way is not read."""
        n_seats = self.n
        self.int_tick += 1
        lock_reading = ((self.int_tick + np.arange(n_seats)) % INTENT_EVERY == 0)
        keep_col = getattr(self, "keep_in", None)            # the keep column: d + 2 c + 4 r, or -1 (the lock rule)
        if keep_col is not None and len(keep_col) >= n_seats:
            keep_bits = np.asarray(keep_col[:n_seats], np.int64)
            has_keep = keep_bits >= 0
            keep_decides, keep_coin, keep_reads = (
                has_keep & ((keep_bits & 1) > 0),
                has_keep & ((keep_bits & 2) > 0),
                has_keep & ((keep_bits & 4) > 0),
            )
            self.kown = np.where(lock_reading, keep_coin, self.kown[:n_seats]) & has_keep    # (the coin at his lock reading: the next second)
            fight_asked = has_keep & ((keep_bits & FG_ASK) > 0)
            fight_kind = np.where(fight_asked, (keep_bits // FG_KIND) % 4, 0)
            fight_cand = np.where(fight_asked, np.clip((keep_bits // FG_CAND) % 16, 0, FG_NC - 1), 0)
            fight_asked = fight_asked & self._fg_valid(fight_kind, fight_cand)
            self.kqown = np.zeros(n_seats, bool)
        else:
            keep_decides = keep_reads = np.zeros(n_seats, bool)
            self.kown = np.zeros(n_seats, bool)
            self.kqown = np.zeros(n_seats, bool)
        if keep_col is None or len(keep_col) < n_seats:
            fight_asked, fight_kind, fight_cand = np.zeros(n_seats, bool), np.zeros(n_seats, np.int64), np.zeros(n_seats, np.int64)
        # (a reading at once ends an arrival)
        self.intent_arr = self.intent_arr[:n_seats] & ~self.intent_new[:n_seats] & ~self.intent_gone[:n_seats] & (self.intent[:n_seats] > 0)
        keep_owns = self.kown
        keep_reading = who & keep_owns & (keep_reads | self.intent_new)     # the keep choice's readings: five a second in its seconds
        live = (who & ~keep_owns & (lock_reading | self.intent_new)) | keep_reading
        contact_on = CONTACT_FREE > 0 or self.contact_seat is not None
        if contact_on:                                       # (CONTACT_FREE) a contact begins: drawn once, a reading at once if it is free
            if self.ct_in is None or len(self.ct_in) != n_seats:
                self.ct_in, self.ct_free = np.zeros(n_seats, bool), np.zeros(n_seats, bool)
            in_contact = self.seen_t[:n_seats] < CONTACT_S
            contact_new = in_contact & ~self.ct_in
            free_share = CONTACT_FREE if self.contact_seat is None else self.contact_seat[:n_seats]
            self.ct_free = np.where(contact_new, self.ct_rng.random(n_seats) < free_share, self.ct_free & in_contact)
            self.ct_in = in_contact
            live = live | (who & contact_new & self.ct_free & ~keep_owns)   # (in the keep choice's seconds its own readings)
        choice = np.asarray(choice, np.int64)
        choice = np.where(choice >= HOLD_INTENT + self.hold_n, 0, choice)     # (a holding place: only one the map has)
        # the seats that may choose a big weapon they hold with its ammo (the others' such choice reads as "nothing")
        may_take_held = np.full(n_seats, True) if self.wown_seat is None else (self.wown_seat[:n_seats] > 0)
        weapon_own_counts = np.zeros(2)                      # (stats["weapon_own"]) his readings, those of a held weapon turned into "nothing"
        for weapon, label in ((RL, "RL"), (RG, "RG"), (LG, "LG")):
            has_full = self.has[:n_seats, weapon] & (self.ammo[:n_seats, weapon] >= WEAPON_PICK_AMMO[weapon]) & ~may_take_held
            turned_nothing = (choice == INTENTS.index(label)) & has_full
            weapon_own_counts[1] += float((turned_nothing & live).sum())
            choice = np.where(turned_nothing, 0, choice)
        weapon_own_counts[0] = float(live.sum())
        self.stats["weapon_own"] = self.stats.get("weapon_own", np.zeros(2)) + weapon_own_counts
        choice = np.where(fight_asked, EN_INTENT, choice)
        no_target = (self.intent == 0)
        # a choice holds (INTENT_HOLD)
        may = no_target | self.intent_done | (self.intent_t >= (INTENT_HOLD if self.hold_seat is None else self.hold_seat[:n_seats])) | self.intent_gone
        may = may | ((self.intent >= HOLD_INTENT) & (choice >= 1) & (choice < HOLD_INTENT))
        if contact_on:
            may = may | self.ct_free
        forced = no_target | self.intent_done | self.intent_gone | self.intent_new
        ended = no_target | (self.intent_done & ~self.intent_arr) | self.intent_gone | self.intent_new   # (an arrival is not an end)
        keep_own_choice = keep_reading & ~ended              # the keep choice: a seat's own decision at a reading not forced
        rule_may = may
        may = np.where(keep_own_choice, keep_decides, np.where(keep_reading, True, may))    # (its forced readings count, as the lock rule's)
        self.keep_live = keep_own_choice
        unforced = live & ~forced                                # (stats["keep"]) the readings not forced: who decided, what came of it
        held = unforced & ~may                                   # ... held (the rule's lock or his keep)
        differs = choice != self.intent
        contact_now = self.seen_t[:n_seats] < CONTACT_S
        heard = (self.snd_t[:n_seats].min(1) < 1.0) | (self.pain_t[:n_seats] < 1.0)
        keep_counts = self.stats.get("keep")
        if keep_counts is None or len(keep_counts) != 16:
            keep_counts = np.zeros(16)
        keep_counts += np.array([(unforced & ~keep_own_choice).sum(), (unforced & ~keep_own_choice & ~rule_may).sum(),
                                 (unforced & ~keep_own_choice & ~rule_may & differs).sum(), keep_own_choice.sum(), (keep_own_choice & may).sum(),
                                 (keep_own_choice & may & differs).sum(), (keep_own_choice & ~may & differs).sum(),
                                 (keep_own_choice & contact_now).sum(), (keep_own_choice & contact_now & may).sum(), (live & forced).sum(),
                                 (held & ~contact_now & heard).sum(), (held & ~contact_now & heard & differs).sum(),
                                 (held & ~contact_now & ~heard).sum(), (held & ~contact_now & ~heard & differs).sum(),
                                 (unforced & may & ~contact_now & heard & differs).sum(), (unforced & ~contact_now & heard).sum()], np.float64)
        self.stats["keep"] = keep_counts
        if keep_reading.any() or "keep2" in self.stats:      # (stats["keep2"]) the keep choice's seconds and readings
            keep2_counts = self.stats.get("keep2")
            if keep2_counts is None or len(keep2_counts) != 14:
                keep2_counts = np.zeros(14)
            keep_may = keep_own_choice & keep_decides
            keep2_counts += np.array([(who & self.kown).sum(), keep_reading.sum(), (keep_reading & ended).sum(), keep_own_choice.sum(),
                                      keep_may.sum(), (keep_may & differs).sum(), (keep_own_choice & self.intent_arr).sum(),
                                      (keep_may & self.intent_arr).sum(), (keep_own_choice & contact_now).sum(), (keep_may & contact_now).sum(),
                                      (keep_own_choice & ~contact_now & heard).sum(), (keep_may & ~contact_now & heard).sum(),
                                      (keep_own_choice & ~contact_now & ~heard).sum(), (keep_may & ~contact_now & ~heard).sum()], np.float64)
            self.stats["keep2"] = keep2_counts
        # (tools/run/branch_hook.py: a measurement) a seat's target forced while its entry is 0 or more: read at once and held;
        # not there: nothing changes
        forced_intent = getattr(self, "force_intent", None)
        if forced_intent is not None:
            forced_seats = who & (np.asarray(forced_intent[:n_seats]) >= 0)
            choice = np.where(forced_seats, np.asarray(forced_intent[:n_seats], np.int64), choice)
            live, may = live | forced_seats, may | forced_seats
        live = live & may
        changed = live & (choice != self.intent)
        fight_kind_next = np.where(fight_asked, fight_kind + 1, 0)
        changed = changed | (live & ((fight_kind_next != self.fgt_k[:n_seats]) | (fight_asked & (fight_cand != self.fgt_c[:n_seats]))))
        # a forced reading of the keep choice that drew the same target: a new choice of it (the lock rule keeps "reached")
        same_again = keep_reading & ended & live & ~changed & (self.intent > 0)
        if contact_on and "contact" in self.stats:
            self.stats["contact"] += (float(contact_new.sum()), float((contact_new & self.ct_free).sum()), float((live & self.ct_free).sum()),
                                      float((changed & self.ct_free).sum()), float((changed & self.ct_free & (choice == EN_INTENT)).sum()))
        self.intent = np.where(live, choice, self.intent)
        self.intent_t = np.where(changed, 0.0, self.intent_t + DT * who).astype(np.float32)
        self.intent_new = np.where(live, False, self.intent_new)
        self.intent_done = np.where(changed | (same_again & ~self.intent_gone), False, self.intent_done)
        self.intent_arr = self.intent_arr & ~changed & ~same_again
        self.arr_t = np.where(self.intent_arr, self.arr_t[:n_seats] + DT, 0.0).astype(np.float32)
        self.intent_live, self.intent_changed = live, changed
        self._fg_apply(live, changed, fight_asked, fight_kind, fight_cand)
        return live

    def head_events(self):
        """(HEAD_EVENTS, off: the events were never counted) [players, N_HEAD_EVENTS] float32 zeros: what the checks' player
        asks for at a head's tick"""
        return np.zeros((self.n, N_HEAD_EVENTS), np.float32)

    def _hold_at(self, ii, k):
        """for players ii with the intentions k: his intention is a holding place and he stands at it (TARGETS)"""
        j = np.asarray(k) - HOLD_INTENT
        if not self.hold_n:
            return np.zeros(len(j), bool)
        d = self.state[ii, :3] - self.hold_pos[_clip(j, 0, self.hold_n - 1)]
        at_ = (j >= 0) & (j < self.hold_n) & (np.hypot(d[:, 0], d[:, 1]) < HOLD_R) & (np.abs(d[:, 2]) < HOLD_Z)
        return at_

    def _weapon_teach(self):
        """the fifth teacher label: the weapon key a plain player would press (see W_RULE_RL)"""
        who = (self.script == 0) & (self.hp > 0) & (self.seen_t < 1.5) & (self.run_k < 0)
        k_ = self.kind[np.arange(self.n) // (self._others_arr().shape[1] + 1)]
        who &= (k_ == NORMAL) | ((k_ == DRILL) & self.drill_mix[np.arange(self.n) // (self._others_arr().shape[1] + 1)])
        ii = np.nonzero(who)[0]
        if not len(ii):
            return
        d = _norm(self.known[ii] - self.state[ii, :3], axis=1)
        ok = self.has[ii] & (self.ammo[ii] > 0)
        want = np.full(len(ii), MG, np.int64)
        want = np.where(ok[:, LG] & (d < W_RULE_LG), LG, want)
        want = np.where(ok[:, RG] & (d > W_RULE_RG), RG, want)
        hold = self.weapon[ii]                               # the overlap: either of the two is fine where both reach
        fine = ((want == RG) & (hold == LG) & ok[:, LG] & (d < W_RULE_LG)) | ((want == LG) & (hold == RG) & ok[:, RG] & (d > W_RULE_RG_OK))
        want = np.where(fine, hold, want)
        want = np.where(ok[:, RL] & (d > W_RULE_RL[0]) & (d < W_RULE_RL[1]), RL, want)
        if self.w_table is not None:                         # the pros' table in place of the distances above
            big_ = np.array([RL, RG, LG])
            pr = np.where(ok[:, big_], self.w_table[_clip((d / 100.0).astype(np.int64), 0, len(self.w_table) - 1)], -1.0)
            best = pr.argmax(1)
            want = np.where(pr.max(1) >= 0, big_[best], MG)
            mine = (hold[:, None] == big_[None, :])
            p_mine = np.where(mine.any(1), (pr * mine).sum(1), -1.0)
            want = np.where((p_mine >= 0) & (p_mine >= pr.max(1) - PRO_WEAPON_TIE), hold, want)
        sw = STYLE_W[self.style[ii]]                         # his preferred weapon whenever he has it, at any distance
        want = np.where((sw >= 0) & ok[np.arange(len(ii)), np.maximum(sw, 0)], sw, want)
        want = np.where(ok[np.arange(len(ii)), want], want, self.weapon[ii])      # (no machine-gun ammo: keep what he holds)
        cur = self.weapon[ii]
        lab_ = np.where(want == cur, 0, want + 1)
        self.teach[ii, 4] = lab_
        self.stats["wrule_frames"] += len(ii)
        self.stats["wrule_agree"] += int((want == cur).sum())

    # ---------------------------------------------------------------- the pros' spawn openings (OPENINGS)
    def _open_init(self, bsp):
        """(OPENINGS) per spawn point of the map: the first pickup the opening names and the order of the second ones
        (open_first, open_rank by intention; open_kind 1), or the general rule (open_kind 0); per player the books of his
        life: the spawn point (-1: none), the step he is at (0 the first pickup, 1 the second, 2 over)"""
        n_seats, n_spawns, n_targets = self.n, len(self.spawns), HOLD_INTENT
        self.op_sp = np.full(n_seats, -1, np.int64)
        self.op_st = np.full(n_seats, 2, np.int64)
        self.op_lt = np.full(n_seats, 1e9, np.float32)            # his life's clock at the last look (a new life: it has not gone on)
        self.op_av = np.zeros(n_seats, np.int64)  # the avoid rule in this life: 0 not, 1 changed the second pickup, 2 left none
        self.op_big = np.zeros(n_seats, bool)                     # a big pickup in this life (the counter's)
        self.op_lab = np.zeros(n_seats, np.int64)                 # the opening's label of this frame (0: it names nothing)
        self.stats["open"] = np.zeros(len(OPEN_COLS))
        self.open_first = np.zeros(n_spawns, np.int64)
        self.open_rank = np.full((n_spawns, n_targets), 99, np.int64)
        self.open_kind = np.zeros(n_spawns, np.int64)
        self.open_info = [None] * n_spawns                         # (for the reader: the pros' name of the spawn point, lives, the steps)
        file_path = os.path.join(OPEN_DIR, os.path.splitext(os.path.basename(bsp))[0].lower() + ".json")
        if self.route is None or not os.path.exists(file_path):
            return
        with open(file_path, encoding="utf-8") as file:
            openings = json.load(file)
        intent_of = {}                                          # the file's item -> his intention, by its place (0: none he can name)
        for item_name, item_place in (openings.get("items") or {}).items():
            dists = [float(_norm(self.item_pos[it_] - np.array(item_place, np.float32))) for it_ in self.route_item]
            if dists and min(dists) < OPEN_ITEM_R and self.route_goal[int(np.argmin(dists))] in INTENTS[1:EN_INTENT]:
                intent_of[item_name] = INTENTS.index(self.route_goal[int(np.argmin(dists))])
        best_start = {}
        for start in openings.get("spawns") or []:                   # the pros' start -> the map's spawn point (the nearest start wins it)
            start_bsp = start.get("bsp")
            if not start_bsp or float(start_bsp.get("distance", 1e9)) > OPEN_SPAWN_R:
                continue
            spawn_dist = _norm(self.spawns - np.array(start_bsp["pos"], np.float32)[None, :], axis=1)
            spawn = int(spawn_dist.argmin())
            if spawn_dist[spawn] < OPEN_AT and (spawn not in best_start or float(start_bsp["distance"]) < float(best_start[spawn]["bsp"]["distance"])):
                best_start[spawn] = start
        for spawn, start in best_start.items():
            lives_of = {}                                           # (first,) and (first, second) as he can name them -> lives

            def walk(node, pre):
                intent_k = intent_of.get(node["items"][-1], 0)
                seq = pre
                if intent_k and intent_k not in pre:
                    seq = pre + (intent_k,)
                    lives_of[seq] = lives_of.get(seq, 0) + int(node["lives"])
                if len(seq) < 2:
                    for child in node.get("then") or []:
                        walk(child, seq)

            for opening in start.get("openings") or []:
                walk(opening, ())
            lives = int(start.get("lives", 0))
            firsts = sorted([(v_, q_[0]) for q_, v_ in lives_of.items() if len(q_) == 1], reverse=True)
            self.open_info[spawn] = dict(name=start.get("name"), lives=lives, kind=0, first=None, seconds=[])
            if lives < OPEN_MIN_LIVES or not firsts or firsts[0][0] < OPEN_MIN_SHARE * lives:
                continue
            first = firsts[0][1]
            order = [q_[1] for v_, q_ in sorted([(v_, q_) for q_, v_ in lives_of.items() if len(q_) == 2 and q_[0] == first], reverse=True)]
            order += [c_ for v_, c_ in firsts[1:]]           # then the spawn's other openings: their first pickups,
            # ... and their second ones
            order += [q_[1] for v_, q_ in sorted([(v_, q_) for q_, v_ in lives_of.items() if len(q_) == 2 and q_[0] != first], reverse=True)]
            named = [first]
            for intent_k in order:
                if intent_k not in named:
                    self.open_rank[spawn, intent_k] = len(named) - 1
                    named.append(intent_k)
            self.open_first[spawn], self.open_kind[spawn] = first, 1
            self.open_info[spawn].update(
                kind=1, first=INTENTS[first], seconds=[INTENTS[c_] for c_ in named[1:]], share=round(firsts[0][0] / max(1, lives), 3)
            )

    def _open_step(self, human):
        """(OPENINGS) the opening's label of this frame, in place of the rule's where it names something (see OPENINGS)"""
        n_seats, route = self.n, self.route
        self.op_lab = np.zeros(n_seats, np.int64)
        secs_to_goal = getattr(self, "rule_tn", None)
        if route is None or secs_to_goal is None:
            return
        seats = np.arange(n_seats)
        counts = self.stats["open"]
        counted = self._counted(seats)                               # (the counters: his seats, as the jump counters')
        group = seats // (self._others_arr().shape[1] + 1)
        # (the round clock under 1e8: not a process's frame before its first round)
        in_play = human & (self.kind[group] == NORMAL) & (self.run_k < 0) & (self.hp > 0) & (self.round_t[group] < 1e8)
        new_life = self.life_t <= self.op_lt                     # a new life: his clock has not gone on (a life's clock goes on every
        #                                                      frame; after a respawn it is a frame old again, as it may have been)
        self.op_lt = self.life_t.copy()
        if new_life.any():
            new_seats = np.nonzero(new_life)[0]
            spawn_dist = _norm(self.spawns[None, :, :] - self.state[new_seats, None, :3], axis=2)
            spawn = spawn_dist.argmin(1)
            at_spawn = (spawn_dist[np.arange(len(new_seats)), spawn] < OPEN_AT) & in_play[new_seats]
            self.op_sp[new_seats] = np.where(at_spawn, spawn, -1)
            self.op_st[new_seats] = np.where(at_spawn, 0, 2)
            self.op_av[new_seats], self.op_big[new_seats] = 0, False
            counts[0:3] += (
                float((in_play & counted)[new_seats].sum()),
                float((at_spawn & counted[new_seats] & (self.open_kind[spawn] == 1)).sum()),
                float((at_spawn & counted[new_seats] & (self.open_kind[spawn] == 0)).sum()),
            )
        n_targets = HOLD_INTENT
        # per intention he can name: the rule's seconds of way to the nearest one the rule could name, whether there is one,
        # whether he has taken it in this life (or owns the weapon), whether he believes the enemy near it; taken_here: taken
        # from its place in this life (the counters')
        secs = np.full((n_seats, n_targets), 1e9, np.float32)
        valid = np.zeros((n_seats, n_targets), bool)
        taken = np.zeros((n_seats, n_targets), bool)
        enemy_near = np.zeros((n_seats, n_targets), bool)
        taken_here = np.zeros((n_seats, n_targets), bool)
        belief, belief_ok = self._bel_src("open", np.nonzero(in_play)[0])   # (the brain's place for a life on it)
        for goal, label in enumerate(self.route_goal):
            intent_k = INTENTS.index(label)
            item = self.route_item[goal]
            goal_s = secs_to_goal[goal]
            is_up, back_in_s = self._goal_state(goal, group)
            # (since he took it: less than his life; the clock stops at 99)
            took = (self.v02_took[:, item] < self.life_t) & (self.v02_took[:, item] < 90.0)
            if label in ("RL", "RG", "LG"):
                weapon = WEAPONS.index(label.lower())
                can_name = is_up & ~self.has[:, weapon] & (goal_s < 1e8)
                taken[:, intent_k] |= self.has[:, weapon]
            else:
                can_name = (is_up | (back_in_s < goal_s + 3.0)) & (goal_s < 1e8)
                taken[:, intent_k] |= took
            taken_here[:, intent_k] |= took
            better = can_name & (goal_s < secs[:, intent_k])
            if belief is not None and belief_ok is not None and len(belief) == n_seats:
                enemy_near[:, intent_k] = np.where(
                    better,
                    np.asarray(belief_ok, bool) & (_norm(belief - self.item_pos[item][None, :], axis=1) < OPEN_AVOID),
                    enemy_near[:, intent_k],
                )
            secs[:, intent_k] = np.where(better, goal_s, secs[:, intent_k])
            valid[:, intent_k] |= can_name
        first_big = in_play & ~self.op_big & taken_here.any(1)                   # the first big pickup of a life: its seconds
        counts[9:11] += (float(self.life_t[first_big & counted].sum()), float((first_big & counted).sum()))
        self.op_big |= first_big
        in_opening = in_play & (self.op_sp >= 0) & (self.op_st < 2) & (self.life_t < OPEN_SECS)
        if not in_opening.any():
            return
        spawn_pt = np.maximum(self.op_sp, 0)
        pros_known = self.open_kind[spawn_pt] == 1
        first = self.open_first[spawn_pt]
        weapon_ks = [INTENTS.index(x_) for x_ in ("RL", "RG", "LG")]
        stack_ks = [INTENTS.index(x_) for x_ in ("MH", "RA", "YA", "YA2")]
        weapon_s = np.where(valid[:, weapon_ks], secs[:, weapon_ks], 1e9)
        on_first = in_opening & (self.op_st == 0)
        got_first = np.where(pros_known, taken[seats, first], taken[:, weapon_ks].any(1))
        can_first = np.where(pros_known, valid[seats, first], valid[:, weapon_ks].any(1))
        counts[7] += float((on_first & counted & np.where(pros_known, taken_here[seats, first], taken_here[:, weapon_ks].any(1))).sum())
        first_label = np.where(pros_known, first, np.array(weapon_ks)[weapon_s.argmin(1)])
        self.op_st = np.where(on_first & (got_first | ~can_first), 1, self.op_st)
        on_first = on_first & ~got_first & can_first
        on_second = in_opening & (self.op_st == 1)
        # the second pickups and their order: the pros' list, or (the general rule) the armors and the mega, the nearest first
        second_cands = np.where(pros_known[:, None], self.open_rank[spawn_pt] < 99, np.isin(np.arange(n_targets), stack_ks)[None, :])
        rank = np.where(pros_known[:, None], self.open_rank[spawn_pt].astype(np.float32), secs)
        got_second = on_second & (second_cands & taken).any(1)
        counts[8] += float((got_second & counted & (second_cands & taken_here).any(1)).sum())
        self.op_st = np.where(got_second, 2, self.op_st)
        on_second = on_second & ~got_second
        plain = second_cands & valid & ~taken
        free = plain & ~enemy_near
        nearest_plain, nearest_free = np.where(plain, rank, 2e9).argmin(1), np.where(free, rank, 2e9).argmin(1)
        avoid_changed = on_second & plain.any(1) & (~free.any(1) | (nearest_plain != nearest_free))  # the avoid rule changed what it names
        counts[3] += float((avoid_changed & counted & (self.op_av == 0)).sum())
        counts[4] += float((avoid_changed & counted & ~free.any(1) & (self.op_av < 2)).sum())
        self.op_av = np.where(avoid_changed, np.maximum(self.op_av, np.where(free.any(1), 1, 2)), self.op_av)
        label_now = np.where(on_first, first_label, np.where(on_second & free.any(1), nearest_free, 0))
        self.op_lab = label_now.astype(np.int64)
        self.intent_teach = np.where(self.op_lab > 0, self.op_lab, self.intent_teach)
        if OPEN_SILENT:                                      # (the avoid rule left none: nothing is taught on this frame)
            self.intent_teach = np.where(on_second & plain.any(1) & ~free.any(1), -1, self.intent_teach)
