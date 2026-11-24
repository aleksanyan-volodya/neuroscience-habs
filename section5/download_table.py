"""Download everything a feature-table job wrote to its out_dir (TODO 5).

`habs get` refuses a job whose output is above 25 MB, and the discovery table is
about 60 MB. This calls the same habs-hack storage code without that cap, with
the results link (the job's out_dir is what the link shows in Storage Explorer):

    export HABS_SAS='<results link>'
    python -m section5.download_table <job_id> data/features

<job_id> is <team key>--<time stamp>, as `habs status` and the workflow log show it
(the team key is also the container name in the link).

Writes <dest>/feature_table/P###.csv.gz and <dest>/feature_table_progress.csv,
the layout section5/check_feature_table.py reads. Existing files are overwritten.
"""

import argparse
import sys
from pathlib import Path

from habs_hack.cli import _store, _team  # the client's own connection code (HABS_SAS)


def main(job_id, dest):
    args = argparse.Namespace()
    written = _store(args).fetch_outputs(_team(args), job_id, Path(dest))
    megabytes = sum(p.stat().st_size for p in written) / 1e6
    print(f"{len(written)} files ({megabytes:.1f} MB) from out/{job_id} into {dest}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
