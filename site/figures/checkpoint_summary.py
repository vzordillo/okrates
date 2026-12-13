"""Format the output of the checkpoint_resume example for the docs."""

import sys

rows = {}
for line in open(sys.argv[1]).read().splitlines():
    kind, *fields = line.split(",")
    rows[kind] = dict(field.split("=", 1) for field in fields)

head, summary = rows["header"], rows["summary"]
print(f"checkpoint size              {rows['checkpoint']['len']} bytes, schema version {head['version']}, taken at step {head['steps']}")
print(f"uninterrupted = resumed      steps {summary['steps']}, time {summary['time']}, state {summary['state']}: {summary['match']}")
print(f"version field set to 1       {summary['v1']}")
print(f"resumed with changed rates   {summary['params']}")
