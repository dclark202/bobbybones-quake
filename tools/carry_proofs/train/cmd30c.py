"""3.0c's command read as cmd.exe runs it: the environment its `set` lines leave and the trainer's arguments on its launch line.

    env, argv = read("<BobbyBones>/docs/runs/3.0/3.0c/train.cmd", root="<the tree the trainer runs in>")

cmd's own rules, as 3.0c's train.cmd uses them: `set K=V` sets K (an empty V removes it); `call %~dp0x.cmd` runs that file's lines at
that point; `if "%K%"=="" set K=V` sets K only when it is not set; %K% in a value or on the launch line is K's value at that point
(%ROOT% the tree given, %~dp0 the file's folder); the launch line is the one that runs sim\\train_duel_rnn.py, read up to its `>>`.
For the proof of the carried trainer only (teacher/train/proof): what 3.0c ran, read from its own file, never retyped."""
import os
import re

_VAR = re.compile(r"%([A-Za-z0-9_]+)%")


def _expand(v, env):
    return _VAR.sub(lambda m: env.get(m.group(1).upper(), env.get(m.group(1), "")), v)


def read(path, root, base_env=None, _env=None):
    """(env, argv): the environment the file leaves (on top of base_env) and the trainer's arguments, as strings"""
    outer = _env is None
    env = dict(base_env or {}) if outer else _env
    env["ROOT"] = root
    here = os.path.dirname(os.path.abspath(path)) + os.sep
    argv = None
    for raw in open(path, encoding="utf-8", errors="replace").read().replace("\r\n", "\n").split("\n"):
        line = raw.strip()
        lo = line.lower()
        if not line or lo.startswith("rem") or lo.startswith("@echo") or lo.startswith("echo") or lo.startswith("cd "):
            continue
        m = re.match(r'(?i)^if\s+"%([A-Za-z0-9_]+)%"==""\s+set\s+([A-Za-z0-9_]+)=(.*)$', line)
        if m:
            if not env.get(m.group(1)):
                env[m.group(2)] = _expand(m.group(3).strip(), env)
            continue
        if lo.startswith("if "):
            continue                                           # (the other `if` lines: a refusal of a missing value, not a setting)
        m = re.match(r"(?i)^call\s+(\S+\.cmd)", line)
        if m:
            read(m.group(1).replace("%~dp0", here), root, _env=env)
            continue
        m = re.match(r"(?i)^set\s+([A-Za-z0-9_]+)=(.*)$", line)
        if m:
            k, v = m.group(1), _expand(m.group(2).strip(), env)
            if k.upper() == "ROOT":
                continue
            if v == "":
                env.pop(k, None)
            else:
                env[k] = v
            continue
        if "train_duel_rnn.py" in line:
            tail = line.split("train_duel_rnn.py", 1)[1].split(">>", 1)[0]
            argv = _expand(tail, env).split()
    if outer:
        env.pop("ROOT", None)
    return env, argv


def set_arg(argv, name, value):
    """argv with --name's value replaced (or the pair added)"""
    out = list(argv)
    if name in out:
        i = out.index(name)
        if value is None:
            del out[i:i + 2]
        else:
            out[i + 1] = str(value)
    elif value is not None:
        out += [name, str(value)]
    return out
