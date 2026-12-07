#!/usr/bin/env bash
#
# Run `blis run` or `blis replay` with its output in a fresh, dated results folder,
# or run a sweep over one flag with one subfolder per point.
#
# Usage:
#   ./blis-run.sh [-m "comment"] run|replay <blis args...>   # single run, args on the CLI
#   ./blis-run.sh [-m "comment"] --config RUN.yaml           # single run from a run file
#   ./blis-run.sh [-m "comment"] --sweep SWEEP.yaml          # sweep over a run file
# With --config or --sweep the script takes no other args.
#
# Example:
#   ./blis-run.sh -m smoke run --scenario llama-3.1-70b-instruct-h200-fp8-vllm-tp4.yaml \
#       --scenarios testdata/kernel/aisimulate --concurrency 4 --num-requests 20
#   -> results/26-12-03-14:05:37_smoke/{result.json, console.log, build.txt}
#
# The folder name is yy-mm-dd-HH:MM:SS, plus "_<comment>" when -m is given.
# Characters outside [A-Za-z0-9._-] in the comment become "-".
# result.json is the Result document (blis --output). console.log starts with the
# working directory and the command line, then everything blis printed to stderr.
# build.txt records the git commit (and whether tracked files were changed) and
# `blis version`. The script rebuilds ./blis from this checkout, copies it into the
# results folder as blis, and runs that copy at every point, so neither a stale
# binary nor one rebuilt mid-sweep runs.
#
# A run file holds one run, in exactly these two keys:
#   command: replay                          # run | replay
#   args: [--scenario, npc.yaml, --scenarios, ../scenarios,
#          --mooncake, /abs/path/npc.jsonl, --mooncake-block-size, 64]
# blis runs with the run file's folder as its working directory, so relative
# paths in args resolve against that folder. (With args on the CLI they resolve
# against your shell's working directory, as usual.) The results folder keeps a
# copy as config.yaml. Quote args that look like numbers but are not plain
# decimals: YAML reads an unquoted 010 as 8 and 0x10 as 16.
#
# A sweep file names a run file and the points to run, in exactly these keys:
#   config: ../prediction.baseline.yaml      # relative to the sweep file's folder
#   flag: --mooncake-concurrency             # the flag each point sets
#   concurrency: [20, 40, 60]                # positive, unique integers
# or, for a flag that takes any positive number, `values` in place of `concurrency`:
#   flag: --mooncake-rate
#   values: [0.25, 0.5, 1]                   # positive, unique numbers
# A whole-number value is written without a decimal point (1.0 runs as 1, folder v1).
# Write exponents with a decimal point: YAML reads 1e-1 as a string, 1.0e-1 as 0.1.
# Each point runs, from the run file's folder,
#   blis <command> <args...> <flag> V --output <run>/<point>/result.json
# where <point> is cV for concurrency and vV for values. Results:
#   results/<date>_<comment>/{build.txt, sweep.yaml, config.yaml, c20/, c40/, c60/}
# Each point folder holds that point's result.json and console.log. The sweep stops
# at the first failed point. When the run file's args set the sweep's flag
# themselves, the sweep drops that setting and says so on stderr, so one run file
# serves both a single run and a sweep.
#
# The wrapper owns the output files, so it refuses --output, --format,
# --trace-output and --saturation-report in the args.

set -euo pipefail

REPO_ROOT="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
RESULTS_DIR="$REPO_ROOT/results"
BLIS="$REPO_ROOT/blis"

die() {
    echo "blis-run: $*" >&2
    exit 1
}

comment=""
config=""
sweep=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        -m)
            [[ $# -ge 2 ]] || die "-m needs a comment"
            comment="$(printf '%s' "$2" | tr -c 'A-Za-z0-9._-' '-')"
            shift 2
            ;;
        --config)
            [[ $# -ge 2 ]] || die "--config needs a run file"
            config="$2"
            shift 2
            ;;
        --sweep)
            [[ $# -ge 2 ]] || die "--sweep needs a sweep file"
            sweep="$2"
            shift 2
            ;;
        *) break ;;
    esac
done

# check_args ARGS...: refuse the flags the wrapper owns. Both --name value and
# --name=value are caught.
check_args() {
    local forbidden=(--output --format --trace-output --saturation-report)
    local arg f
    for arg in "$@"; do
        for f in "${forbidden[@]}"; do
            if [[ "$arg" == "$f" || "$arg" == "$f="* ]]; then
                die "do not pass $f; the wrapper owns the output files"
            fi
        done
    done
}

points=()
flag=""
if [[ -n "$config" && -n "$sweep" ]]; then
    die "give --config or --sweep, not both; a sweep file names its run file"
elif [[ -n "$config" || -n "$sweep" ]]; then
    [[ $# -eq 0 ]] || die "--config and --sweep take no other args; put them in the run file's args"
    python3 -c 'import yaml' 2>/dev/null || die "--config and --sweep need python3 with PyYAML"
    # The parser writes NUL-separated fields: the run file's absolute path, the
    # command, the sweep flag (empty for --config), the point-folder prefix
    # (c or v), the number of args, the args, then the point values. Command substitution would drop the NULs, so the
    # fields go through a temp file.
    fields_file="$(mktemp)"
    trap 'rm -f "$fields_file"' EXIT
    python3 - "${sweep:+sweep}" "${sweep:-$config}" >"$fields_file" <<'EOF' || exit 1
import math, os, sys, yaml

is_sweep, path = sys.argv[1] == "sweep", sys.argv[2]

def load(path, keys):
    def fail(msg):
        sys.exit(f"blis-run: {path}: {msg}")
    if not os.path.isfile(path):
        sys.exit(f"blis-run: file not found: {path}")
    try:
        with open(path) as f:
            cfg = yaml.safe_load(f)
    except yaml.YAMLError as e:
        fail(f"invalid YAML: {e}")
    if not isinstance(cfg, dict) or set(cfg) not in keys:
        fail("must have exactly the keys " + " or ".join(", ".join(f"'{k}'" for k in sorted(k)) for k in keys))
    return cfg, fail

flag, prefix, conc = "", "", []
if is_sweep:
    sw, fail = load(path, [{"config", "flag", "concurrency"}, {"config", "flag", "values"}])
    if not isinstance(sw["config"], str) or not sw["config"]:
        fail("'config' must be a file path")
    flag = sw["flag"]
    if not isinstance(flag, str) or not flag.startswith("--") or len(flag) < 3 or "=" in flag:
        fail(f"'flag' must be a long flag such as --concurrency, got {flag!r}")
    if flag in ("--output", "--format", "--trace-output", "--saturation-report"):
        fail(f"'flag' {flag} is one the wrapper owns")
    key = "concurrency" if "concurrency" in sw else "values"
    prefix = "c" if key == "concurrency" else "v"
    conc = sw[key]
    if not isinstance(conc, list) or not conc:
        fail(f"'{key}' must be a non-empty list")
    for c in conc:
        if key == "concurrency" and (isinstance(c, bool) or not isinstance(c, int) or c < 1):
            fail(f"concurrency {c!r} is not a positive integer")
        if key == "values" and (isinstance(c, bool) or not isinstance(c, (int, float)) or not math.isfinite(c) or c <= 0):
            fail(f"value {c!r} is not a positive number")
    if len(set(conc)) != len(conc):
        fail(f"'{key}' has duplicate values")
    path = os.path.join(os.path.dirname(os.path.abspath(path)), sw["config"])

run, fail = load(path, [{"command", "args"}])
cmd = run["command"]
if cmd not in ("run", "replay"):
    fail(f"'command' must be run or replay, got {cmd!r}")
if not isinstance(run["args"], list):
    fail("'args' must be a list")
args = []
for a in run["args"]:
    if isinstance(a, bool) or not isinstance(a, (str, int, float)):
        fail(f"arg {a!r} is not a string or number")
    args.append(str(a))
if flag:
    # The sweep sets its flag at every point, so it drops the run file's own setting.
    kept, i = [], 0
    while i < len(args):
        if args[i] == flag:
            dropped, i = args[i:i + 2], i + 2
        elif args[i].startswith(flag + "="):
            dropped, i = args[i:i + 1], i + 1
        else:
            kept.append(args[i])
            i += 1
            continue
        print(f"blis-run: the sweep replaces the run file's {' '.join(dropped)}", file=sys.stderr)
    args = kept
def point(c):
    # One spelling per number, so 1 and 1.0 name the same folder v1.
    return str(int(c)) if float(c).is_integer() else repr(float(c))
fields = [os.path.abspath(path), cmd, flag, prefix, str(len(args)), *args, *map(point, conc)]
if any("\0" in f for f in fields):
    fail("a value contains a NUL byte")
sys.stdout.write("".join(s + "\0" for s in fields))
EOF
    readarray -d '' fields <"$fields_file"
    rm -f "$fields_file"
    trap - EXIT
    config="${fields[0]}"
    command="${fields[1]}"
    flag="${fields[2]}"
    prefix="${fields[3]}"
    nargs="${fields[4]}"
    args=("${fields[@]:5:$nargs}")
    points=("${fields[@]:$((5 + nargs))}")
    check_args "${args[@]}"
else
    [[ $# -ge 1 ]] || die "usage: blis-run.sh [-m comment] (run|replay <args...> | --config FILE | --sweep FILE)"
    command="$1"
    shift
    [[ "$command" == run || "$command" == replay ]] ||
        die "the first argument must be run or replay (or use --config or --sweep), got '$command'"
    args=("$@")
    check_args "${args[@]}"
fi

# Build before creating the folder, so a failed build leaves nothing behind. The
# commit is read first, so a commit made during the build is not credited to it.
commit="$(git -C "$REPO_ROOT" rev-parse HEAD)"
echo "blis-run: building $BLIS" >&2
(cd "$REPO_ROOT" && go build -o blis main.go) || die "go build failed"

RUN_DIR="$RESULTS_DIR/$(date +%y-%m-%d-%H:%M:%S)${comment:+_$comment}"
mkdir -p "$RESULTS_DIR"
# mkdir without -p reserves the name atomically.
mkdir "$RUN_DIR" 2>/dev/null ||
    die "cannot create $RUN_DIR (already exists?); wait a second or use a different -m comment"
trap 'echo "blis-run: results in $RUN_DIR" >&2' EXIT
# Every point runs this copy, so a rebuild of ./blis during a sweep cannot mix code.
cp "$BLIS" "$RUN_DIR/blis"
BLIS="$RUN_DIR/blis"

{
    if [[ -n "$(git -C "$REPO_ROOT" status --porcelain --untracked-files=no)" ]]; then
        echo "commit: $commit (dirty)"
    else
        echo "commit: $commit"
    fi
    echo "--- blis version"
    "$BLIS" version
} >"$RUN_DIR/build.txt" 2>&1 || echo "blis-run: could not complete build.txt" >&2

# run_point OUT_DIR ARGS...: run `blis ARGS --output OUT_DIR/result.json` with
# stderr in OUT_DIR/console.log; returns blis's exit status. stdout carries the
# same bytes as --output, so it is discarded.
run_point() {
    local out="$1"
    shift
    local log="$out/console.log"
    local cmd=("$BLIS" "$@" --output "$out/result.json")
    { printf '# cwd: %q\n#' "$PWD"; printf ' %q' "${cmd[@]}"; echo; } >"$log"
    # tee ignores Ctrl-C so blis's last words still reach the log.
    set +e
    "${cmd[@]}" 2>&1 >/dev/null | (trap '' INT; exec tee -a "$log" >&2)
    local status=${PIPESTATUS[0]}
    set -e
    return "$status"
}

# Copy before the cd below: a relative --sweep path is relative to the shell's cwd.
[[ -n "$sweep" ]] && cp "$sweep" "$RUN_DIR/sweep.yaml"
if [[ -n "$config" ]]; then
    cp "$config" "$RUN_DIR/config.yaml"
    cd "$(dirname "$config")"
fi

if [[ -z "$sweep" ]]; then
    status=0
    run_point "$RUN_DIR" "$command" "${args[@]}" || status=$?
    exit "$status"
fi

for c in "${points[@]}"; do
    echo "blis-run: $flag $c" >&2
    mkdir "$RUN_DIR/$prefix$c"
    status=0
    run_point "$RUN_DIR/$prefix$c" "$command" "${args[@]}" "$flag" "$c" || status=$?
    if [[ "$status" -ne 0 ]]; then
        echo "blis-run: $flag $c failed (exit $status); sweep stopped" >&2
        exit "$status"
    fi
done
