#!/bin/bash
# Wiring test before the full GitHub run (quick settings, GH_QUICK=1; a few minutes on the login node).
# In a folder of its own (/scratch/$USER/ormb_wire, emptied first, removed at the end), so older files in
# /scratch/$USER/ormb, ormb_pilot or ormb_pilot2 do not matter. No S4. Ends with SETUP CHECK PASS or FAIL.
#   1. the pooled unit "all": primary main task, the nobots main task through its new pieces (random
#      slopes, mixture), and the mixture bootstrap chunk 0 (with the new partition-agreement fields);
#   2. a scratch COPY of the code with a NON-empty manual bot list (two rust automation accounts): the
#      nobots task drops them, the primary task stores manual_bot / any_bot_ext, and each list refuses the
#      other's task files (exit 5). The shipped code/github_api/manual_bots.json is never edited.
cd "$(dirname "$0")" || { echo "SETUP CHECK FAIL: cannot cd to the bundle"; exit 1; }
B=$(pwd)
fail() { echo "SETUP CHECK FAIL: $1"; exit 1; }
ml Python/3.11.3-GCCcore-12.3.0 || fail "module load (run: module spider Python, and edit the ml lines)"
source $HOME/ormsim_env/bin/activate || fail "ormsim_env missing (run round A's setup_env.sh first)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
T=/scratch/$USER/ormb_wire
rm -rf "$T"
mkdir -p "$T" || fail "cannot create $T"
cd code || fail "no code folder"
python -c "import sys, numpy, pandas, scipy, sklearn; print('python', sys.version.split()[0], '| numpy', numpy.__version__, '| pandas', pandas.__version__, '| scipy', scipy.__version__, '| sklearn', sklearn.__version__)" < /dev/null || fail "imports"
python -c "
import gh_fits as g
print('  shipped manual bot list:', g.MANUAL['accounts'], 'sha256', g.MANUAL['sha256'][:12])
print('  main tasks', len(g.tasks('main')), '| nobots pieces', g.PIECES['nobots'])
assert len(g.tasks('main')) == 25 and g.tasks('main')[21] == ('all', 'nobots'), 'task map'
" < /dev/null || fail "gh_fits import / task map / manual list"

# 1. quick main (all|primary, all|nobots) and boot_mix chunk 0 of all
GH_QUICK=1 python gh_fits.py run --mode main --task 20 --out "$T/gh" < /dev/null || fail "quick main task 20 (all, primary)"
GH_QUICK=1 python gh_fits.py run --mode main --task 21 --out "$T/gh" < /dev/null || fail "quick main task 21 (all, nobots)"
GH_QUICK=1 python gh_fits.py run --mode boot_mix --task 80 --out "$T/gh" < /dev/null || fail "quick boot_mix task 80 (all, chunk 0)"
python - "$T" <<'EOF' || fail "task-file layout"
import json, sys, gh_fits as g
T = sys.argv[1]
m = json.load(open(T + '/gh/main/all__primary.json'))
n = json.load(open(T + '/gh/main/all__nobots.json'))
b = json.load(open(T + '/gh/boot_mix/all__k00.json'))
for r in (m, n, b):
    assert r['common'] == g.COMMON and r['manual_bots'] == g.MANUAL, 'common / manual-list record'
    assert r['status'] == 'complete', 'not complete'
mix = m['fits']['mixture']
assert set(mix['2']['common']) == set(g.COMMON) and set(mix['2']['beta'][0]) == set(g.VARY), 'mixture layout'
assert set(m['fits']['random_slope']['fixed']) == set(g.COMMON), 'random-slope layout'
assert len(mix['actor_n']) == len(mix['actors']) == len(mix['2']['partition']), 'stored actor fields'
assert {'manual_bot', 'any_bot_ext'} <= set(mix['actor_flags']), 'manual flags'
if not g.MANUAL['accounts']:
    assert mix['actor_flags']['any_bot_ext'] == mix['actor_flags']['any_bot'], 'empty list: any_bot_ext must equal any_bot'
    assert n['removed']['actors_manual_only'] == 0, 'empty list removed extra accounts'
ts = m['fits']['two_stage']
assert 'per_actor' in ts or 'skipped' in ts, 'two-stage per-actor fits'
assert list(n['fits']) == g.PIECES['nobots'], 'nobots pieces'
nm = n['fits']['mixture']
assert sum(nm['actor_flags']['any_bot_ext']) == 0 and n['n_actors'] < m['n_actors'], 'nobots still holds flagged bots'
r = b['boot'][0]['mixture']['2']
assert set(r['common']) == set(g.COMMON) and len(r['match_dist']) == 2, 'boot_mix layout'
assert -1 <= r['ari_full'] <= 1 and sum(r['sizes']) == sum(r['full_sizes']), 'boot_mix partition agreement'
print('  main primary/nobots and boot_mix files: common slopes, manual record, nobots pieces, new stored fields ok')
print('  nobots all (quick):', n['n_actors'], 'actors,', n['n_events'], 'events; removed', n['removed'])
EOF

# 2. a scratch copy with a different manual list (never the shipped file): the two rust automation
#    accounts if the shipped list is empty, else an empty list. "listed" = whichever run has the non-empty list.
mkdir -p "$T/mcopy" && cp -r "$B/code" "$T/mcopy/code" && ln -s "$B/outputs" "$T/mcopy/outputs" || fail "scratch copy"
python - "$T/mcopy/code/github_api/manual_bots.json" <<'EOF' || fail "scratch manual list"
import json, sys, gh_fits as g
L = [] if g.MANUAL['accounts'] else ['rust-lang/rust|rust-timer', 'rust-lang/rust|rust-log-analyzer']
json.dump({'accounts': L, 'note': 'setup_check scratch copy only'}, open(sys.argv[1], 'w'))
print('  scratch copy manual list:', L)
EOF
(cd "$T/mcopy/code" && GH_QUICK=1 python gh_fits.py run --mode main --task 20 --out "$T/ghm" < /dev/null) || fail "manual-list copy: quick main 20"
(cd "$T/mcopy/code" && GH_QUICK=1 python gh_fits.py run --mode main --task 21 --out "$T/ghm" < /dev/null) || fail "manual-list copy: quick main 21"
python - "$T" <<'EOF' || fail "manual-list flags / removal"
import json, sys
T = sys.argv[1]
ld = lambda d, f: json.load(open(f'{T}/{d}/main/{f}'))
lst, emp = ('ghm', 'gh') if ld('ghm', 'all__primary.json')['manual_bots']['accounts'] else ('gh', 'ghm')
m, n, n0 = ld(lst, 'all__primary.json'), ld(lst, 'all__nobots.json'), ld(emp, 'all__nobots.json')
L = m['manual_bots']['accounts']
assert L and ld(emp, 'all__primary.json')['manual_bots']['accounts'] == [], 'one run with, one without a list'
assert m['manual_bots']['sha256'] != ld(emp, 'all__primary.json')['manual_bots']['sha256'], 'hash'
mix = m['fits']['mixture']; fl = mix['actor_flags']
for a in L:
    if a in mix['actors']:
        i = mix['actors'].index(a)
        assert fl['manual_bot'][i] == 1 and fl['any_bot_ext'][i] == 1, a
assert sum(fl['manual_bot']) >= 1 and 'any_bot_ext' in m['fits']['diag']['event_share'], 'flags'
assert fl['any_bot'] == ld(emp, 'all__primary.json')['fits']['mixture']['actor_flags']['any_bot'], 'frozen any_bot changed'
assert not set(L) & set(n['fits']['mixture']['actors']), 'nobots kept a listed account'
r = n['removed']
assert n['n_actors'] == n0['n_actors'] - r['actors_manual_only'] and r['actors_manual_only'] >= 1, 'nobots actor count'
assert n['n_events'] == n0['n_events'] - r['events_manual_only'], 'nobots event count'
print('  manual list', L, ': primary stores manual_bot / any_bot_ext; nobots drops', r['manual_actors'],
      '(', r['events_manual_only'], 'events)')
EOF
GH_QUICK=1 python gh_fits.py run --mode main --task 21 --out "$T/ghm" < /dev/null; rc=$?
[ $rc -eq 5 ] || fail "the shipped (empty) list did not refuse a file written under another list (exit $rc, expected 5)"
(cd "$T/mcopy/code" && GH_QUICK=1 python gh_fits.py run --mode main --task 21 --out "$T/gh" < /dev/null); rc=$?
[ $rc -eq 5 ] || fail "the non-empty list did not refuse a file written under the empty list (exit $rc, expected 5)"
python gh_fits.py preflight "$T/ghm" < /dev/null > /dev/null; rc=$?
[ $rc -eq 6 ] || fail "preflight did not flag the other list's files (exit $rc, expected 6)"
python gh_fits.py preflight "$T/gh" < /dev/null || fail "preflight on this list's own files"
echo "  refusals: each list refuses the other's task files (exit 5); preflight exit 6 on them"
python -c "import gh_fits as g; print('  shipped manual list (unchanged by this check):', g.MANUAL['accounts'])" < /dev/null
cd "$B" && rm -rf "$T"
echo "SETUP CHECK PASS"
