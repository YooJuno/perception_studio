"""Keep read-only research checkouts outside the Studio source tree."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

if __package__:
    from .nuscenes_download import install_lock
else:
    from nuscenes_download import install_lock


def pinned_checkout(cache, repository, revision, directories, checkout=None):
    if checkout is None:
        cache.mkdir(parents=True, exist_ok=True)
        checkout = cache / revision
        with install_lock(cache / ".prepare.lock"):
            if not checkout.is_dir():
                with TemporaryDirectory(prefix=".original-", dir=cache) as temp:
                    stage = Path(temp) / "source"
                    subprocess.run(["git", "init", "--quiet", str(stage)], check=True)
                    git = ["git", "-C", str(stage)]
                    subprocess.run([*git, "remote", "add", "origin", repository], check=True)
                    subprocess.run([*git, "fetch", "--depth", "1", "--filter=blob:none", "origin", revision], check=True)
                    subprocess.run([*git, "sparse-checkout", "set", *directories], check=True)
                    subprocess.run([*git, "checkout", "--quiet", "--detach", revision], check=True)
                    stage.rename(checkout)
    git = ["git", "-C", str(checkout)]
    current = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output([*git, "status", "--porcelain", "--", *directories], text=True).strip()
    if current != revision or status:
        raise ValueError(f"Use the unchanged research source at {revision}")
    return checkout
