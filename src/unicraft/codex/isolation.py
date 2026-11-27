"""Run a colocated Actor under a separate Linux identity, without native files."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

import tomli_w


def actor_identity(username: str) -> dict:
    """Return subprocess credentials; only a root Linux harness can select them."""
    if sys.platform != 'linux' or os.geteuid() != 0:
        raise ValueError('agent_user requires a root Linux harness')
    import pwd
    account = pwd.getpwnam(username)
    if account.pw_uid == 0 or account.pw_gid == 0:
        raise ValueError('The Actor must have its own non-root user and group')
    return {'user': account.pw_uid, 'group': account.pw_gid, 'extra_groups': []}


def prepare_actor_workspace(output: Path, username: str) -> None:
    group = actor_identity(username)['group']
    # Root owns the directory: its sticky bit protects the frozen lib/examples
    # while the Actor's group can create programs, images and temporary files.
    for directory in (output, output / 'programs', output / '.tmp'):
        directory.mkdir(exist_ok=True)
        os.chown(directory, 0, group)
        directory.chmod(0o1770)
    # copytree preserves the installer's modes, which can deny the Actor access.
    examples = output / 'examples'
    os.chown(examples, 0, group)
    examples.chmod(0o750)
    for document in examples.glob('*.md'):
        os.chown(document, 0, group)
        document.chmod(0o640)


def prepare_actor_home(output: Path, private_home: Path, config: dict, username: str,
                       python: str, private_paths: tuple[Path, ...]) -> Path:
    """Expose only Codex configuration and model metadata, never native setup."""
    identity = actor_identity(username)
    # Refuse paid dispatch if deployment permissions expose private native data.
    check = ('import os,sys\n'
             'for path in sys.argv[1:]:\n'
             ' try: fd=os.open(path,os.O_RDONLY)\n'
             ' except (PermissionError,FileNotFoundError,NotADirectoryError): continue\n'
             ' else: os.close(fd); raise SystemExit("Actor can read private path: "+path)\n')
    subprocess.run([python, '-c', check, *(str(p) for p in private_paths)],
                   cwd=output, check=True, capture_output=True, text=True, timeout=15, **identity)
    home = output / '.actor'
    home.mkdir(mode=0o700)
    os.chown(home, identity['user'], identity['group'])
    models = private_home / 'models.json'
    if models.exists():
        shutil.copyfile(models, home / models.name)
        config['model_catalog_json'] = str(home / models.name)
    config.setdefault('shell_environment_policy', {}).setdefault('set', {})['HOME'] = str(home)
    (home / 'config.toml').write_text(tomli_w.dumps(config))
    for path in home.iterdir():
        os.chown(path, identity['user'], identity['group'])
        path.chmod(0o600)
    return home
