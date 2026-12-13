/*
 * qsim: Quake 3 / Quake Live player movement in a box, for training movement policies fast.
 *
 * Wraps ioquake3's Pmove (bg_pmove.c / bg_slidemove.c) and collision model (cm_*.c) behind a small
 * C API loaded with ctypes (sim/qsim.py). One process = one map + many players stepped in a loop.
 * Not thread-safe (Pmove and CM_Trace use globals): parallelize with processes.
 *
 * GPL-2.0-or-later (ioquake3 code) / GPL-3.0 (this repo).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <setjmp.h>
#include <math.h>
#include "q3/q_shared.h"
#include "q3/qcommon.h"
#include "q3/bg_public.h"
#include "q3/cm_local.h"

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

extern float pm_jumpVelocity, pm_chainJumpVelocity;
extern float pm_wadeScale, pm_stepSize;
extern int pm_autoHop, pm_chainJump, pm_chainJumpMs;
extern int pm_qlFwd, pm_qlLand;
extern float pm_qlFwdRate, pm_qlFwdTop;
extern int pm_qlJump;
extern float pm_qlChainVel, pm_qlChainMs, pm_qlJumpMinMs, pm_qlAirStepFriction;

/* ---------------- engine stubs the vendored code expects ---------------- */
static jmp_buf err_jmp;
static int err_set;
static char err_msg[1024];
static const char *map_path;

void QDECL Com_Error(int level, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    Q_vsnprintf(err_msg, sizeof(err_msg), fmt, ap);
    va_end(ap);
    if (err_set) longjmp(err_jmp, 1);
    fprintf(stderr, "qsim fatal: %s\n", err_msg);
    exit(1);
}
void QDECL Com_Printf(const char *fmt, ...) { (void)fmt; }
void QDECL Com_DPrintf(const char *fmt, ...) { (void)fmt; }
static void **hunk_ptrs;
static int nhunk, cap_hunk;
static void hunk_free_all(void) {
    int i;
    for (i = 0; i < nhunk; i++) free(hunk_ptrs[i]);
    nhunk = 0;
}
void *Hunk_Alloc(int size, ha_pref preference) {
    void *p = calloc(1, size > 0 ? (size_t)size : 1);
    (void)preference;
    if (!p) Com_Error(ERR_FATAL, "Hunk_Alloc failed on %d bytes", size);
    if (nhunk == cap_hunk) {
        int nc = cap_hunk ? cap_hunk * 2 : 64;
        void **np = (void **)realloc(hunk_ptrs, (size_t)nc * sizeof(void *));
        if (!np) { free(p); Com_Error(ERR_FATAL, "Hunk_Alloc table realloc failed"); }
        hunk_ptrs = np;
        cap_hunk = nc;
    }
    hunk_ptrs[nhunk++] = p;
    return p;
}
API void qsim_free_map(void) {
    CM_ClearMap();
    hunk_free_all();
}
void *Z_Malloc(int size) { return calloc(1, size); }
void Z_Free(void *ptr) { free(ptr); }
void *Hunk_AllocateTempMemory(int size) { return malloc(size); }
void Hunk_FreeTempMemory(void *buf) { free(buf); }
unsigned Com_BlockChecksum(const void *buffer, int length) { (void)buffer; (void)length; return 0; }
/* The engine's settings by name, as the game's Cvar_Get keeps them: a name asked for again gets the same setting back, its value
   untouched. (Until W-103 every call took a new slot and all calls past the 15th shared the last one: CM_LoadMap asks for three
   names a load, so from the fifth or sixth map loaded in one process cm_noCurves read the 1 of cm_playerCurveClip and every
   trace went through the map's curved surfaces: BACKLOG B-17.) The vendored code asks for five names in all. */
#define MAX_SIM_CVARS 16
static cvar_t cvars[MAX_SIM_CVARS];
static int ncvars;
cvar_t *Cvar_Get(const char *name, const char *value, int flags) {
    cvar_t *c;
    int i;
    (void)flags;
    for (i = 0; i < ncvars; i++)
        if (!strcmp(cvars[i].name, name)) return &cvars[i];
    if (ncvars == MAX_SIM_CVARS) Com_Error(ERR_FATAL, "Cvar_Get: more than %d settings (%s)", MAX_SIM_CVARS, name);
    c = &cvars[ncvars++];
    c->name = (char *)name;                                  /* (the vendored code passes string literals) */
    c->value = (float)atof(value);
    c->integer = atoi(value);
    return c;
}
long FS_ReadFile(const char *qpath, void **buffer) {
    FILE *f = fopen(map_path, "rb");
    long n;
    (void)qpath;
    *buffer = NULL;
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    fseek(f, 0, SEEK_SET);
    *buffer = malloc(n);
    if (fread(*buffer, 1, n, f) != (size_t)n) { free(*buffer); *buffer = NULL; n = -1; }
    fclose(f);
    return n;
}
void FS_FreeFile(void *buffer) { free(buffer); }

/* the server snaps velocity to whole units every frame: part of the real physics (and of strafe jumping) in Quake 3.
   Quake Live does not (its velocities are not whole units after a move: plugins/rjlab.py, 2026-10-15): qsim_snap(0). */
static int sim_snap = 1;
API void qsim_snap(int on) { sim_snap = on; }
void trap_SnapVector(float *v) {
    if (!sim_snap) return;
    v[0] = (float)floor(v[0] + 0.5f);
    v[1] = (float)floor(v[1] + 0.5f);
    v[2] = (float)floor(v[2] + 0.5f);
}
void BotDrawDebugPolygons(void (*drawPoly)(int color, int numPoints, float *points), int value) {
    (void)drawPoly; (void)value;
}

/* ---------------- solid pieces of the map that are brush models of their own (func_static and the like) ----------
   The game links them as solid entities; here they are added by the caller (qsim_add_solid) and every trace takes them
   in. With none added, world_trace is the plain trace against the world it replaces. */
#define MAX_SIM_SOLIDS 64
typedef struct { clipHandle_t model; vec3_t origin; vec3_t absmin, absmax; } sim_solid_t;
static sim_solid_t solids[MAX_SIM_SOLIDS];
static int nsolids;
static const vec3_t no_angles = {0, 0, 0};

static void world_trace(trace_t *results, const vec3_t start, const vec3_t end, const vec3_t mins, const vec3_t maxs,
                        int contentMask) {
    int j, k;
    CM_BoxTrace(results, start, end, mins, maxs, 0, contentMask, qfalse);
    for (j = 0; j < nsolids; j++) {
        sim_solid_t *s = &solids[j];
        trace_t tr;
        qboolean apart = qfalse, old;
        for (k = 0; k < 3; k++) {                             /* the move's box against the piece's box */
            float lo = (start[k] < end[k] ? start[k] : end[k]) + (mins ? mins[k] : 0) - 1.0f;
            float hi = (start[k] > end[k] ? start[k] : end[k]) + (maxs ? maxs[k] : 0) + 1.0f;
            if (lo > s->absmax[k] || hi < s->absmin[k]) { apart = qtrue; break; }
        }
        if (apart) continue;
        CM_TransformedBoxTrace(&tr, start, end, mins, maxs, s->model, contentMask, s->origin, no_angles, qfalse);
        if (tr.allsolid) results->allsolid = qtrue;
        else if (tr.startsolid) results->startsolid = qtrue;
        if (tr.fraction < results->fraction) {
            old = results->startsolid;
            *results = tr;
            results->startsolid |= old;
        }
    }
}

/* add a solid piece: inline model number (from "*N") and the entity's origin; -1 when the table is full */
API int qsim_add_solid(int model_num, const float *origin) {
    sim_solid_t *s;
    vec3_t mins, maxs;
    if (nsolids >= MAX_SIM_SOLIDS) return -1;
    s = &solids[nsolids];
    s->model = CM_InlineModel(model_num);
    VectorCopy(origin, s->origin);
    CM_ModelBounds(s->model, mins, maxs);
    VectorAdd(mins, origin, s->absmin);
    VectorAdd(maxs, origin, s->absmax);
    return nsolids++;
}

API void qsim_clear_solids(void) { nsolids = 0; }

/* wading scale (PM_WalkMove with the feet or the waist in a liquid) and step height. Defaults: Quake 3's 0.5 and 18. */
API void qsim_params2(float wade_scale, float step_size) {
    pm_wadeScale = wade_scale;
    pm_stepSize = step_size;
}

/* 2 = this library has the functions of 2026-10-09 (masks, many contents, solid pieces, params2) */
API int qsim_version(void) { return 2; }
/* 3 = this library has qsim_snap (2026-10-15) */
API int qsim_version3(void) { return 3; }

/* Quake Live's air push with the forward key alone and its landing (B-258, plugins/physlab.py 2026-10-16). Defaults:
   both off (Quake 3). The library keeps them between worlds of one process: set both ways. */
API void qsim_params3(int fwd, float fwd_rate, float fwd_top, int land) {
    pm_qlFwd = fwd;
    pm_qlFwdRate = fwd_rate;
    pm_qlFwdTop = fwd_top;
    pm_qlLand = land;
}
/* Quake Live's jumps (B-258): a jump soon after the last is faster, none within min_ms, a move in the air that ends on a
   floor with the jump held jumps at once, a rising step onto a ledge. Default off (Quake 3). */
API void qsim_params4(int jump, float chain_vel, float chain_ms, float min_ms, float air_step_friction) {
    pm_qlJump = jump;
    pm_qlChainVel = chain_vel;
    pm_qlChainMs = chain_ms;
    pm_qlJumpMinMs = min_ms;
    pm_qlAirStepFriction = air_step_friction;
}
/* 4 = this library has qsim_params3 and qsim_params4 (2026-10-16) */
API int qsim_version4(void) { return 4; }

/* ---------------- world callbacks for Pmove ---------------- */
static void sim_trace(trace_t *results, const vec3_t start, const vec3_t mins, const vec3_t maxs,
                      const vec3_t end, int passEntityNum, int contentMask) {
    (void)passEntityNum;
    world_trace(results, start, end, mins, maxs, contentMask);
}
static int sim_pointcontents(const vec3_t point, int passEntityNum) {
    (void)passEntityNum;
    return CM_PointContents(point, 0);
}

static void touch_triggers(playerState_t *ps);

/* ---------------- players ---------------- */
static playerState_t *players;
static int nplayers;

API const char *qsim_error(void) { return err_msg; }

API int qsim_load_map(const char *bsp_path) {
    int checksum;
    map_path = bsp_path;
    err_set = 1;
    if (setjmp(err_jmp)) { err_set = 0; hunk_free_all(); return -1; }
    hunk_free_all();
    CM_LoadMap("maps/sim.bsp", qfalse, &checksum);
    err_set = 0;
    return 0;
}

API const char *qsim_entity_string(void) { return CM_EntityString(); }

API void qsim_params(float jump_velocity, int auto_hop, int chain_jump, float chain_velocity, int chain_ms) {
    pm_jumpVelocity = jump_velocity;
    pm_autoHop = auto_hop;
    pm_chainJump = chain_jump;
    pm_chainJumpVelocity = chain_velocity;
    pm_chainJumpMs = chain_ms;
}

API int qsim_create(int n) {
    free(players);
    players = calloc(n, sizeof(playerState_t));
    nplayers = players ? n : 0;
    return nplayers;
}

/* place player i at origin with velocity and view yaw (degrees) */
API void qsim_reset(int i, const float *origin, const float *velocity, float yaw) {
    playerState_t *ps = &players[i];
    memset(ps, 0, sizeof(*ps));
    ps->pm_type = PM_NORMAL;
    ps->gravity = 800;
    ps->speed = 320;
    ps->stats[STAT_HEALTH] = 100;
    ps->stats[STAT_MAX_HEALTH] = 100;
    ps->viewheight = DEFAULT_VIEWHEIGHT;
    ps->groundEntityNum = ENTITYNUM_NONE;
    ps->weapon = WP_ROCKET_LAUNCHER;
    ps->weaponstate = WEAPON_READY;
    ps->commandTime = 1000;
    VectorCopy(origin, ps->origin);
    VectorCopy(velocity, ps->velocity);
    ps->viewangles[YAW] = yaw;
}

/* overwrite position/velocity/view of player i but keep its movement flags (ground, jump held, timers):
   used to follow a recording step by step and measure one-step prediction error */
API void qsim_set(int i, const float *origin, const float *velocity, float yaw, int command_time) {
    playerState_t *ps = &players[i];
    VectorCopy(origin, ps->origin);
    VectorCopy(velocity, ps->velocity);
    ps->viewangles[YAW] = yaw;
    ps->commandTime = command_time;
}

/*
 * Step every player by msec with one command each.
 * moves: n x 3 signed bytes (forward, right, up: -127..127); angles: n x 2 floats (pitch, yaw, degrees).
 */
API void qsim_step(int n, const signed char *moves, const float *angles, int msec) {
    int i;
    pmove_t pm;
    for (i = 0; i < n && i < nplayers; i++) {
        playerState_t *ps = &players[i];
        memset(&pm, 0, sizeof(pm));
        pm.ps = ps;
        pm.cmd.serverTime = ps->commandTime + msec;
        pm.cmd.forwardmove = moves[i * 3 + 0];
        pm.cmd.rightmove = moves[i * 3 + 1];
        pm.cmd.upmove = moves[i * 3 + 2];
        pm.cmd.angles[PITCH] = ANGLE2SHORT(angles[i * 2 + 0]) - ps->delta_angles[PITCH];
        pm.cmd.angles[YAW] = ANGLE2SHORT(angles[i * 2 + 1]) - ps->delta_angles[YAW];
        pm.cmd.weapon = WP_ROCKET_LAUNCHER;
        pm.tracemask = MASK_PLAYERSOLID;
        pm.trace = sim_trace;
        pm.pointcontents = sim_pointcontents;
        pm.noFootsteps = qtrue;
        Pmove(&pm);
        touch_triggers(ps);                                   /* the game touches triggers after the move */
    }
}

/* (KNOCK_NOW, 2026-11-13) an instant hit moves its target in the hit frame, as Quake Live does (weaponlab set 7): the frame-start
   copy of every player (qsim_backup), a copy of one player now (qsim_keep_one), either copy put back (qsim_restore_one), and one
   player's move alone, exactly as qsim_step moves it (qsim_step_one), so the hit player's frame can be moved again with the kick */
static playerState_t *bak0, *bak1;
static int nbak;
API void qsim_backup(void) {
    if (nbak != nplayers) {
        free(bak0); free(bak1);
        bak0 = calloc(nplayers, sizeof(playerState_t));
        bak1 = calloc(nplayers, sizeof(playerState_t));
        nbak = (bak0 && bak1) ? nplayers : 0;
    }
    if (nbak) memcpy(bak0, players, nplayers * sizeof(playerState_t));
}
API void qsim_keep_one(int i) { if (i >= 0 && i < nbak) bak1[i] = players[i]; }
API void qsim_restore_one(int i, int which) { if (i >= 0 && i < nbak) players[i] = which ? bak1[i] : bak0[i]; }
API void qsim_step_one(int i, const signed char *move, const float *angles, int msec) {
    playerState_t *ps;
    pmove_t pm;
    if (i < 0 || i >= nplayers) return;
    ps = &players[i];
    memset(&pm, 0, sizeof(pm));
    pm.ps = ps;
    pm.cmd.serverTime = ps->commandTime + msec;
    pm.cmd.forwardmove = move[0];
    pm.cmd.rightmove = move[1];
    pm.cmd.upmove = move[2];
    pm.cmd.angles[PITCH] = ANGLE2SHORT(angles[0]) - ps->delta_angles[PITCH];
    pm.cmd.angles[YAW] = ANGLE2SHORT(angles[1]) - ps->delta_angles[YAW];
    pm.cmd.weapon = WP_ROCKET_LAUNCHER;
    pm.tracemask = MASK_PLAYERSOLID;
    pm.trace = sim_trace;
    pm.pointcontents = sim_pointcontents;
    pm.noFootsteps = qtrue;
    Pmove(&pm);
    touch_triggers(ps);
}

/* (3.0f, the dodge's label game/cf_dodge.py; the owner's word 12-12) one player's whole movement state (his playerState_t: every
   flag, timer and the command time) copied to a buffer the caller holds, and put back from it. Nothing else is read or written: no
   other player, no copy of qsim_backup's, no setting, no map. qsim_save_one(i, buf): with buf NULL only the size is returned (so the
   caller can make its buffer); returns the bytes written, sizeof(playerState_t), or 0 when there is no player i. qsim_load_one(i, buf):
   returns the bytes read, or 0 when there is no player i or no buffer. */
API int qsim_save_one(int i, void *buf) {
    if (i < 0 || i >= nplayers) return 0;
    if (buf) memcpy(buf, &players[i], sizeof(playerState_t));
    return (int)sizeof(playerState_t);
}
API int qsim_load_one(int i, const void *buf) {
    if (i < 0 || i >= nplayers || !buf) return 0;
    memcpy(&players[i], buf, sizeof(playerState_t));
    return (int)sizeof(playerState_t);
}

/* ---------------- map triggers: jump pads and teleporters (game code, not Pmove) ---------------- */
#define MAX_SIM_TRIGGERS 64
typedef struct { clipHandle_t model; int type; vec3_t a; float angle; } sim_trigger_t;   /* type 0 push, 1 teleport */
static sim_trigger_t triggers[MAX_SIM_TRIGGERS];
static int ntriggers;

/* add a trigger: inline model number (from "*N"), type 0 = jump pad aimed at target xyz,
   type 1 = teleporter to destination xyz facing angle. Mirrors Q3's AimAtTarget / TeleportPlayer. */
API int qsim_add_trigger(int model_num, int type, const float *target, float angle) {
    sim_trigger_t *t;
    if (ntriggers >= MAX_SIM_TRIGGERS) return -1;
    t = &triggers[ntriggers];
    t->model = CM_InlineModel(model_num);
    t->type = type;
    t->angle = angle;
    if (type == 0) {
        vec3_t mins, maxs, origin;
        float height, gravity = 800.0f, time, dist;
        CM_ModelBounds(t->model, mins, maxs);
        VectorAdd(mins, maxs, origin);
        VectorScale(origin, 0.5f, origin);
        height = target[2] - mins[2];
        time = (float)sqrt(height / (0.5f * gravity));
        if (!time) return -1;
        VectorSubtract(target, origin, t->a);
        t->a[2] = 0;
        dist = VectorNormalize(t->a);
        VectorScale(t->a, dist / time, t->a);
        t->a[2] = time * gravity;
    } else {
        VectorCopy(target, t->a);
    }
    return ntriggers++;
}

API void qsim_clear_triggers(void) { ntriggers = 0; }

/* bounds of an inline model (trigger brush): out = mins xyz, maxs xyz */
API void qsim_model_bounds(int model_num, float *out) {
    vec3_t mins, maxs;
    CM_ModelBounds(CM_InlineModel(model_num), mins, maxs);
    VectorCopy(mins, out);
    VectorCopy(maxs, out + 3);
}

static void touch_triggers(playerState_t *ps) {
    static const vec3_t pmins = {-15, -15, -24}, pmaxs = {15, 15, 32};
    int j;
    trace_t tr;
    for (j = 0; j < ntriggers; j++) {
        sim_trigger_t *t = &triggers[j];
        CM_BoxTrace(&tr, ps->origin, ps->origin, pmins, pmaxs, t->model, -1, qfalse);
        if (!tr.startsolid) continue;
        if (t->type == 0) {
            VectorCopy(t->a, ps->velocity);
            ps->groundEntityNum = ENTITYNUM_NONE;
        } else {
            vec3_t ang = {0, 0, 0}, fwd;
            VectorCopy(t->a, ps->origin);
            ps->origin[2] += 1;
            ang[YAW] = t->angle;
            AngleVectors(ang, fwd, NULL, NULL);
            VectorScale(fwd, 400, ps->velocity);
            ps->pm_time = 160;
            ps->pm_flags |= PMF_TIME_KNOCKBACK;
            ps->eFlags ^= EF_TELEPORT_BIT;
            ps->groundEntityNum = ENTITYNUM_NONE;
            ps->viewangles[YAW] = t->angle;                   /* view snaps to the exit angle */
        }
        break;
    }
}

/* out: n x 8 floats: origin xyz, velocity xyz, on ground (0/1), view yaw */
API void qsim_get(int n, float *out) {
    int i;
    for (i = 0; i < n && i < nplayers; i++) {
        playerState_t *ps = &players[i];
        float *o = out + i * 8;
        VectorCopy(ps->origin, o);
        VectorCopy(ps->velocity, o + 3);
        o[6] = ps->groundEntityNum != ENTITYNUM_NONE ? 1.0f : 0.0f;
        o[7] = ps->viewangles[YAW];
    }
}

/*
 * Wall/floor sensing: for each of n origins cast k rays (unit dirs, k x 3) up to maxdist.
 * out: n x k fractions (1 = nothing hit). A small box keeps rays from slipping through brush seams.
 */
API void qsim_rays(int n, const float *origins, int k, const float *dirs, float maxdist, float *out) {
    static const vec3_t mins = {-1, -1, -1}, maxs = {1, 1, 1};
    int i, j;
    trace_t tr;
    for (i = 0; i < n; i++) {
        const float *o = origins + i * 3;
        for (j = 0; j < k; j++) {
            vec3_t end;
            VectorMA(o, maxdist, dirs + j * 3, end);
            world_trace(&tr, o, end, mins, maxs, MASK_PLAYERSOLID);
            out[i * k + j] = tr.fraction;
        }
    }
}

/* qsim_rays with a content mask of the caller's choice: 1 (CONTENTS_SOLID) is what stops a shot, a missile and the eye
   in the game (MASK_SHOT without the bodies); MASK_PLAYERSOLID also stops at player-clip brushes, which are not drawn */
API void qsim_rays_m(int n, const float *origins, int k, const float *dirs, float maxdist, int mask, float *out) {
    static const vec3_t mins = {-1, -1, -1}, maxs = {1, 1, 1};
    int i, j;
    trace_t tr;
    for (i = 0; i < n; i++) {
        const float *o = origins + i * 3;
        for (j = 0; j < k; j++) {
            vec3_t end;
            VectorMA(o, maxdist, dirs + j * 3, end);
            world_trace(&tr, o, end, mins, maxs, mask);
            out[i * k + j] = tr.fraction;
        }
    }
}

API void qsim_rays_each_m(int n, const float *origins, int k, const float *dirs, float maxdist, int mask, float *out) {
    static const vec3_t mins = {-1, -1, -1}, maxs = {1, 1, 1};
    int i, j;
    trace_t tr;
    for (i = 0; i < n; i++) {
        const float *o = origins + i * 3;
        for (j = 0; j < k; j++) {
            vec3_t end;
            VectorMA(o, maxdist, dirs + (i * k + j) * 3, end);
            world_trace(&tr, o, end, mins, maxs, mask);
            out[i * k + j] = tr.fraction;
        }
    }
}

/* like qsim_rays but each origin has its own k directions (n x k x 3), e.g. rays turning with the view */
API void qsim_rays_each(int n, const float *origins, int k, const float *dirs, float maxdist, float *out) {
    static const vec3_t mins = {-1, -1, -1}, maxs = {1, 1, 1};
    int i, j;
    trace_t tr;
    for (i = 0; i < n; i++) {
        const float *o = origins + i * 3;
        for (j = 0; j < k; j++) {
            vec3_t end;
            VectorMA(o, maxdist, dirs + (i * k + j) * 3, end);
            world_trace(&tr, o, end, mins, maxs, MASK_PLAYERSOLID);
            out[i * k + j] = tr.fraction;
        }
    }
}

/* one ray an origin, each with its own direction and length (n x 3, n x 3, n): the same trace as qsim_rays_each_m with
   k = 1 and that length, ray by ray (a projectile's step: one call a frame for all, not one a projectile). mask < 0:
   what stops a player (MASK_PLAYERSOLID, as qsim_rays_each) */
API void qsim_rays_md(int n, const float *origins, const float *dirs, const float *maxdists, int mask, float *out) {
    static const vec3_t mins = {-1, -1, -1}, maxs = {1, 1, 1};
    int i;
    trace_t tr;
    if (mask < 0) mask = MASK_PLAYERSOLID;
    for (i = 0; i < n; i++) {
        const float *o = origins + i * 3;
        float maxdist = maxdists[i];
        vec3_t end;
        VectorMA(o, maxdist, dirs + i * 3, end);
        world_trace(&tr, o, end, mins, maxs, mask);
        out[i] = tr.fraction;
    }
}

/* box trace: out = fraction, endpos xyz, plane normal xyz, startsolid, allsolid (9 floats) */
API void qsim_trace(const float *start, const float *end, const float *mins, const float *maxs, float *out) {
    trace_t tr;
    world_trace(&tr, start, end, mins, maxs, MASK_PLAYERSOLID);
    out[0] = tr.fraction;
    VectorCopy(tr.endpos, out + 1);
    VectorCopy(tr.plane.normal, out + 4);
    out[7] = (float)tr.startsolid;
    out[8] = (float)tr.allsolid;
}

/* qsim_trace with a content mask of the caller's choice (see qsim_rays_m) */
API void qsim_trace_m(const float *start, const float *end, const float *mins, const float *maxs, int mask, float *out) {
    trace_t tr;
    world_trace(&tr, start, end, mins, maxs, mask);
    out[0] = tr.fraction;
    VectorCopy(tr.endpos, out + 1);
    VectorCopy(tr.plane.normal, out + 4);
    out[7] = (float)tr.startsolid;
    out[8] = (float)tr.allsolid;
}

/* n point traces start -> end with one mask: out = n fractions (lines of sight and of fire, many at once) */
API void qsim_lines_m(int n, const float *starts, const float *ends, int mask, float *out) {
    static const vec3_t zero = {0, 0, 0};
    int i;
    trace_t tr;
    for (i = 0; i < n; i++) {
        world_trace(&tr, starts + i * 3, ends + i * 3, zero, zero, mask);
        out[i] = tr.fraction;
    }
}

/* the contents at n points (CONTENTS_LAVA 8, CONTENTS_SLIME 16, CONTENTS_WATER 32, ...) */
API void qsim_contents_n(int n, const float *points, int *out) {
    int i;
    for (i = 0; i < n; i++) out[i] = CM_PointContents(points + i * 3, 0);
}

/* bounds of the world model: out = mins xyz, maxs xyz */
API void qsim_world_bounds(float *out) {
    vec3_t mins, maxs;
    CM_ModelBounds(CM_InlineModel(0), mins, maxs);
    VectorCopy(mins, out);
    VectorCopy(maxs, out + 3);
}

/* damage knockback (Q3 G_Damage): add kick to player i's velocity and lock friction briefly */
API void qsim_knockback(int i, const float *kick, int knockback) {
    playerState_t *ps = &players[i];
    VectorAdd(ps->velocity, kick, ps->velocity);
    if (!ps->pm_time) {
        int t = knockback * 2;
        if (t < 50) t = 50;
        if (t > 200) t = 200;
        ps->pm_time = t;
        ps->pm_flags |= PMF_TIME_KNOCKBACK;
    }
}

/* (KNOCK_QL, 2026-11-13) knockback as Quake Live does it for the small kicks (lightning, machine guns, shotgun pellets), measured
   on our server (weaponlab set 6): the no-friction time as the caller gives it (0: none, so ground friction starts at once), no
   50 ms floor, at most 200 ms; set only if no knockback time is running */
API void qsim_knockback_t(int i, const float *kick, int t) {
    playerState_t *ps = &players[i];
    VectorAdd(ps->velocity, kick, ps->velocity);
    if (!ps->pm_time && t > 0) {
        if (t > 200) t = 200;
        ps->pm_time = t;
        ps->pm_flags |= PMF_TIME_KNOCKBACK;
    }
}

/* visibility cluster of the leaf containing a point: -1 = outside the playable map (void / inside walls) */
API int qsim_cluster(const float *point) { return CM_LeafCluster(CM_PointLeafnum(point)); }

/* contents at a point (e.g. CONTENTS_LAVA, CONTENTS_SLIME, CONTENTS_TRIGGER for hurt/void checks) */
API int qsim_contents(const float *point) { return CM_PointContents(point, 0); }

/* 1 if the loaded BSP contains any lava or slime shader, 0 otherwise (lets MoveEnv skip 2688 contents_n/frame on hazard-free maps) */
API int qsim_has_hazard(void) {
    int i;
    for (i = 0; i < cm.numShaders; i++) {
        if (cm.shaders[i].contentFlags & (CONTENTS_LAVA | CONTENTS_SLIME))
            return 1;
    }
    return 0;
}

/* fast RouteField.locate: exact IEEE-754 (pos - lo) / 32.0 truncated to int64 and clamped to [0, dims-1] */
API void qsim_locate_f32(int n, const float *pos, const float *lo, const int *dims, const int *table, int *out) {
    int i, d0 = dims[0], d1 = dims[1], d2 = dims[2];
    for (i = 0; i < n; i++) {
        long long c0 = (long long)((pos[i * 3 + 0] - lo[0]) / 32.0f);
        long long c1 = (long long)((pos[i * 3 + 1] - lo[1]) / 32.0f);
        long long c2 = (long long)((pos[i * 3 + 2] - lo[2]) / 32.0f);
        if (c0 < 0) c0 = 0; else if (c0 >= d0) c0 = d0 - 1;
        if (c1 < 0) c1 = 0; else if (c1 >= d1) c1 = d1 - 1;
        if (c2 < 0) c2 = 0; else if (c2 >= d2) c2 = d2 - 1;
        out[i] = table[(c0 * d1 + c1) * d2 + c2];
    }
}

API void qsim_locate_f64(int n, const double *pos, const float *lo, const int *dims, const int *table, int *out) {
    int i, d0 = dims[0], d1 = dims[1], d2 = dims[2];
    double l0 = (double)lo[0], l1 = (double)lo[1], l2 = (double)lo[2];
    for (i = 0; i < n; i++) {
        long long c0 = (long long)((pos[i * 3 + 0] - l0) / 32.0);
        long long c1 = (long long)((pos[i * 3 + 1] - l1) / 32.0);
        long long c2 = (long long)((pos[i * 3 + 2] - l2) / 32.0);
        if (c0 < 0) c0 = 0; else if (c0 >= d0) c0 = d0 - 1;
        if (c1 < 0) c1 = 0; else if (c1 >= d1) c1 = d1 - 1;
        if (c2 < 0) c2 = 0; else if (c2 >= d2) c2 = d2 - 1;
        out[i] = table[(c0 * d1 + c1) * d2 + c2];
    }
}
