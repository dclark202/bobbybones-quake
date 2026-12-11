"""The trainer of 3.0d (3.0c's network), the entry point:
    python teacher/train/trainer30.py docs/runs/<run>/run.toml [settings/train30.toml]
(this file imports nothing heavy at its top: the workers are spawned processes that run it again on Windows, and torch and the
trainer's modules there would cost each of the 30 of them 0.67 GB of committed memory; the loop is train_loop30.train)
setup (setup_layout, setup_net, setup_league, setup_heads), then update after update until the run's updates or its stop time: the
rollout of update n+1 plays in its thread while update n learns (launch / join, prep_update, run_ppo_epochs, post_epoch_learners,
emit_metrics); at the end the save and the end check."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def main(run_path, settings_path=None):
    from teacher.train.train_loop30 import train
    train(run_path, settings_path)


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit("usage: python teacher/train/trainer30.py <the run's own file: docs/runs/<run>/run.toml> [<settings file>]")
    main(sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else None)
