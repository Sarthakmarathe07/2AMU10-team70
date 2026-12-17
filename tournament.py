#!/usr/bin/env python3
"""
Tournament between Competitive Sudoku agents, built for experiments.

Every pair of agents plays the same number of games in every test condition, with
both agents going first equally often. Games run in parallel, each in its own folder
(so agents that save data between turns cannot mix up each other's files).

QUICK START
    python tournament.py team70_A1 A2_Sarthak_Agent greedy_player --suite main --games 20

TEST SUITES (--suite)
    main      3x3, rows mode, 1 s per move            -> the setting used on Momotor
    time      3x3 at 1 s and at 5 s per move          -> does extra thinking time help?
    openings  3x3, 1 s, games start from a random     -> how well do agents handle
              opening (8 random moves already played)    unusual positions?
    robust    2x2, 2x3 and 3x4 boards, in rows,       -> other sizes and play modes
              border and random mode, 0.5 s per move     (Momotor also checks other sizes)
    stress    3x3 at 0.2 s per move                   -> time pressure: does anyone time
                                                         out or make illegal moves?
    full      all of the above
Or set your own conditions with --boards, --modes, --times and --random-start.

RANDOM OPENINGS
    With --random-start K, each game starts after K random (legal, solvable, non-scoring)
    opening moves. Every opening is played twice, once with each agent going first,
    so neither agent gets a lucky opening.

LONG RUNS
    Every finished game is written to the CSV file straight away. If a run stops
    (Ctrl+C, laptop asleep, crash), run the same command again with --resume and it
    continues where it left off.

OUTPUT
    Printed at the end, and saved as tournament_summary.md (tables ready for the report):
      1. results table              5. game statistics (points, margin, moves, rejected moves)
      2. statistics per pair        6. rating (Elo, from a Bradley-Terry model)
      3. results per condition      7. problems (crashes, timeouts, illegal moves)
      4. going first vs second
    Every game is saved in tournament_results.csv.
"""
import argparse
import csv
import itertools
import math
import os
import queue
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))

SUITES = {
    'main':     [('boards/empty-3x3.txt', 'rows', 1.0, 0)],
    'time':     [('boards/empty-3x3.txt', 'rows', 1.0, 0), ('boards/empty-3x3.txt', 'rows', 5.0, 0)],
    'openings': [('boards/empty-3x3.txt', 'rows', 1.0, 8)],
    'robust':   [(b, m, 0.5, 0) for b in ('boards/empty-2x2.txt', 'boards/empty-2x3.txt', 'boards/empty-3x4.txt')
                 for m in ('rows', 'border', 'random')],
    'stress':   [('boards/empty-3x3.txt', 'rows', 0.2, 0)],
}
SUITES['full'] = [c for name in ('main', 'time', 'openings', 'robust', 'stress') for c in SUITES[name]]

CSV_FIELDS = ['first', 'second', 'board', 'mode', 'time_per_move', 'random_start', 'opening',
              'winner', 'end', 'score1', 'score2', 'moves1', 'moves2', 'rejected1', 'rejected2', 'seconds']


# ===========================================================================
# Small helpers
# ===========================================================================

def board_label(path):
    return os.path.splitext(os.path.basename(path))[0].replace('empty-', '')


def cond_label(board, mode, t, start):
    label = f'{board_label(board)} {mode} {t:g}s'
    return label + (f' +{start} random' if start else '')


def fmt_wdl(r):
    return f'{r[0]}-{r[1]}-{r[2]}'


def fmt_time(seconds):
    seconds = int(seconds)
    if seconds >= 3600:
        return f'{seconds // 3600}h{seconds % 3600 // 60:02d}m'
    return f'{seconds // 60}m{seconds % 60:02d}s'


def board_cells(board_path):
    text = open(os.path.join(HERE, board_path)).read()
    m = int(re.search(r'rows\s*=\s*(\d+)', text).group(1))
    n = int(re.search(r'columns\s*=\s*(\d+)', text).group(1))
    return (m * n) ** 2


# ===========================================================================
# Random openings
# ===========================================================================

def solvable(squares, N, m, n):
    """Small sudoku solver: True if the board (flat list, 0 = empty) can be completed."""
    full = ((1 << (N + 1)) - 1) & ~1
    bpr = N // n
    rc = [(k // N, k % N, ((k // N) // m) * bpr + (k % N) // n) for k in range(N * N)]
    b = list(squares)
    row, col, blk = [0] * N, [0] * N, [0] * N
    for k, v in enumerate(b):
        if v:
            r, c, bk = rc[k]
            bit = 1 << v
            if (row[r] | col[c] | blk[bk]) & bit:
                return False
            row[r] |= bit; col[c] |= bit; blk[bk] |= bit
    empties = [k for k in range(N * N) if b[k] == 0]
    steps = [0]

    def rec():
        steps[0] += 1
        if steps[0] > 200000:
            return False
        best, best_m, best_n = -1, 0, N + 1
        for k in empties:
            if b[k] == 0:
                r, c, bk = rc[k]
                mask = full & ~(row[r] | col[c] | blk[bk])
                cnt = bin(mask).count('1')
                if cnt == 0:
                    return False
                if cnt < best_n:
                    best, best_m, best_n = k, mask, cnt
        if best < 0:
            return True
        r, c, bk = rc[best]
        mask = best_m
        while mask:
            low = mask & -mask
            mask ^= low
            b[best] = low.bit_length() - 1
            row[r] |= low; col[c] |= low; blk[bk] |= low
            if rec():
                return True
            row[r] ^= low; col[c] ^= low; blk[bk] ^= low
        b[best] = 0
        return False

    return rec()


def make_opening(board_path, mode, n_moves, seed, out_dir):
    """Play n_moves random legal, solvable, non-scoring moves (alternating players)
    and save the position as a board file. Returns the file path."""
    sys.path.insert(0, HERE)
    from competitive_sudoku.sudoku import parse_game_state, print_game_state, Move
    rng = random.Random(seed)
    text = open(os.path.join(HERE, board_path)).read()
    for attempt in range(50):
        gs = parse_game_state(text, mode)
        board = gs.board
        N, m, n = board.N, board.region_height(), board.region_width()
        ok = True
        for _ in range(n_moves):
            squares = gs.player_squares()
            if squares is None:
                squares = [(r, c) for r in range(N) for c in range(N)]
            options = []
            for (r, c) in squares:
                if board.get((r, c)) != 0:
                    continue
                for v in range(1, N + 1):
                    board.put((r, c), v)
                    if (not completes_region(board, r, c)) and solvable(board.squares, N, m, n):
                        options.append((r, c, v))
                    board.put((r, c), 0)
            if not options:
                ok = False
                break
            r, c, v = rng.choice(options)
            board.put((r, c), v)
            if gs.current_player == 1:
                gs.occupied_squares1.append((r, c))
            else:
                gs.occupied_squares2.append((r, c))
            gs.moves.append(Move((r, c), v))
            gs.current_player = 3 - gs.current_player
        if ok:
            path = os.path.join(out_dir, f'opening_{seed}.txt')
            with open(path, 'w') as fh:
                fh.write(print_game_state(gs))
            return path
        seed += 1000003
        rng = random.Random(seed)
    raise RuntimeError('Could not make a random opening')


def completes_region(board, r, c):
    N, m, n = board.N, board.region_height(), board.region_width()
    if all(board.get((r, j)) for j in range(N)) or all(board.get((i, c)) for i in range(N)):
        return True
    r0, c0 = r // m * m, c // n * n
    return all(board.get((i, j)) for i in range(r0, r0 + m) for j in range(c0, c0 + n))


# ===========================================================================
# Playing one game (in its own folder)
# ===========================================================================

def play_one(job, folders, timeout):
    first, second, board_file, mode, t = job['first'], job['second'], job['board_file'], job['mode'], job['time']
    folder = folders.get()
    t0 = time.time()
    try:
        cmd = [sys.executable, os.path.join(HERE, 'simulate_game.py'), '--first', first, '--second', second,
               '--time', str(t), '--board', board_file, '--playmode', mode, '--warm-up']
        # UTF-8 everywhere: the game prints the board with special characters (like ╔═╗),
        # which Windows cannot send through a pipe in its default text encoding.
        env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUTF8='1')
        try:
            proc = subprocess.run(cmd, capture_output=True, encoding='utf-8', errors='replace',
                                  timeout=timeout, cwd=folder, env=env)
            out = proc.stdout
        except subprocess.TimeoutExpired:
            return dict(winner='', end='timeout', seconds=round(time.time() - t0))
    finally:
        folders.put(folder)

    res = dict(seconds=round(time.time() - t0))
    if 'Player 1 wins the game' in out:
        res['winner'] = 1
    elif 'Player 2 wins the game' in out:
        res['winner'] = 2
    elif 'draw' in out:
        res['winner'] = 0
    else:
        res.update(winner='', end='crash', error=(proc.stderr or out or '').strip()[-1500:])
        return res
    res['end'] = 'normal'
    for key, name in (('No move was supplied', 'no move'), ('not a legal move', 'illegal'),
                      ('not a valid move', 'invalid'), ('is a taboo move', 'taboo'),
                      ('an exception occurred', 'exception')):
        if key in out:
            res['end'] = name
    score = re.findall(r'Score: (\d+) - (\d+)', out)
    if score:
        res['score1'], res['score2'] = int(score[-1][0]), int(score[-1][1])
    moves, rejected = {1: 0, 2: 0}, {1: 0, 2: 0}
    for block in out.split('Calculate a move for player ')[1:]:
        p = int(block[0])
        if 'has no solution after the move' in block:
            rejected[p] += 1
        elif 'Reward' in block:
            moves[p] += 1
    res.update(moves1=moves[1], moves2=moves[2], rejected1=rejected[1], rejected2=rejected[2])
    return res


# ===========================================================================
# Statistics
# ===========================================================================

def wilson_interval(wins, n, z=1.96):
    """95% confidence interval for a win rate (Wilson score interval)."""
    if n == 0:
        return 0.0, 1.0
    p = wins / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def binomial_p_value(wins, n):
    """Two-sided exact binomial test against 50% (draws left out)."""
    if n == 0:
        return 1.0
    probs = [math.comb(n, k) / 2 ** n for k in range(n + 1)]
    observed = probs[wins]
    return min(1.0, sum(p for p in probs if p <= observed * (1 + 1e-9)))


def holm(pvalues):
    """Holm-Bonferroni correction for testing many pairs at once."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def bradley_terry_elo(names, wins):
    """Elo-style rating from a Bradley-Terry model (draw = half a win each).
    One virtual draw is added per pair, so an agent that wins every game still gets
    a finite rating. Average rating = 1500; +200 means a ~76% expected win rate."""
    W = {a: 0.0 for a in names}
    games = defaultdict(float)
    for a, b in itertools.combinations(names, 2):
        w, d, l = wins[(a, b)]
        n = w + d + l + 1
        W[a] += w + 0.5 * d + 0.5
        W[b] += l + 0.5 * d + 0.5
        games[(a, b)] = games[(b, a)] = n
    s = {a: 1.0 for a in names}
    for _ in range(500):
        new = {}
        for a in names:
            denom = sum(games[(a, b)] / (s[a] + s[b]) for b in names if b != a)
            new[a] = W[a] / denom if denom else s[a]
        g = math.exp(sum(math.log(v) for v in new.values()) / len(new))
        s = {a: v / g for a, v in new.items()}
    return {a: 1500 + 400 * math.log10(s[a]) for a in names}


# ===========================================================================
# Main
# ===========================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('agents', nargs='+', help='agent folder names, e.g. team70_A1 A2_Sarthak_Agent greedy_player')
    ap.add_argument('--suite', choices=sorted(SUITES), help='a ready-made set of test conditions (see above)')
    ap.add_argument('--boards', nargs='+', default=['boards/empty-3x3.txt'], help='board files (if no --suite)')
    ap.add_argument('--modes', nargs='+', default=['rows'], choices=['rows', 'border', 'random'],
                    help='play modes (if no --suite)')
    ap.add_argument('--times', nargs='+', type=float, default=[1.0], help='seconds per move (if no --suite)')
    ap.add_argument('--random-start', type=int, default=0, help='random opening moves (if no --suite)')
    ap.add_argument('--games', type=int, default=10, help='games per pair per condition (use an even number)')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) // 2),
                    help='games at the same time (each game uses about 2 cores while it runs)')
    ap.add_argument('--out', default='tournament_results.csv')
    ap.add_argument('--summary', default='tournament_summary.md')
    ap.add_argument('--resume', action='store_true', help='continue an interrupted run (same command + --resume)')
    ap.add_argument('--seed', type=int, default=2026, help='seed for the random openings')
    args = ap.parse_args()

    os.chdir(HERE)
    names = args.agents
    missing = [a for a in names if not os.path.isfile(os.path.join(HERE, a, 'sudokuai.py'))]
    if missing:
        sys.exit(f'Agent folder(s) not found (or no sudokuai.py inside): {", ".join(missing)}')
    if len(set(names)) != len(names):
        sys.exit('Each agent may only be listed once.')

    conditions = SUITES[args.suite] if args.suite else \
        [(b, m, t, args.random_start) for b in args.boards for m in args.modes for t in args.times]
    for b, *_ in conditions:
        if not os.path.isfile(os.path.join(HERE, b)):
            sys.exit(f'Board file not found: {b}')
    if args.games % 2:
        print('Note: --games is odd, so one agent goes first once more than the other in each pair.')

    # ---- all games of this run ---------------------------------------------------
    tmp_root = tempfile.mkdtemp(prefix='sudoku_tournament_')
    jobs = []
    for ci, (board, mode, t, start) in enumerate(conditions):
        for a, b in itertools.combinations(names, 2):
            for g in range(args.games):
                first, second = (a, b) if g % 2 == 0 else (b, a)
                opening = g // 2 if start else -1
                jobs.append(dict(first=first, second=second, board=board, mode=mode, time=t, start=start,
                                 opening=opening, cond=cond_label(board, mode, t, start),
                                 seed=args.seed * 1000003 + ci * 10007 + opening))

    # ---- resume: skip games that are already in the CSV ---------------------------
    rows = []
    if args.resume and os.path.isfile(args.out):
        with open(args.out, newline='') as fh:
            rows = [r for r in csv.DictReader(fh)]
        done = defaultdict(int)
        rows = [r for r in rows if r['winner'] != '']        # crashed / timed-out games are played again
        for r in rows:
            done[(r['first'], r['second'], r['board'], r['mode'], float(r['time_per_move']),
                  int(r['random_start']), int(r['opening']))] += 1
        todo = []
        for j in jobs:
            key = (j['first'], j['second'], j['board'], j['mode'], j['time'], j['start'], j['opening'])
            if done[key] > 0:
                done[key] -= 1
            else:
                todo.append(j)
        print(f'Resuming: {len(jobs) - len(todo)} games already done, {len(todo)} to go.')
        jobs_to_run = todo
    else:
        jobs_to_run = jobs
        with open(args.out, 'w', newline='') as fh:
            csv.writer(fh).writerow(CSV_FIELDS)

    # ---- make the random openings ----------------------------------------------
    openings = {}
    for j in jobs_to_run:
        if j['start'] and j['seed'] not in openings:
            openings[j['seed']] = make_opening(j['board'], j['mode'], j['start'], j['seed'], tmp_root)
        j['board_file'] = openings[j['seed']] if j['start'] else os.path.join(HERE, j['board'])

    # ---- one private folder per parallel game -----------------------------------
    folders = queue.Queue()
    for w in range(args.workers):
        d = os.path.join(tmp_root, f'game_{w}')
        os.makedirs(d)
        shutil.copytree(os.path.join(HERE, 'bin'), os.path.join(d, 'bin'))
        folders.put(d)

    est = sum(board_cells(j['board']) * 1.15 * (j['time'] + 0.25) + 5 for j in jobs_to_run) / max(1, args.workers)
    print(f'{len(conditions)} condition(s), {len(names)} agents, {len(jobs_to_run)} games, '
          f'{args.workers} at a time. Rough estimate: {fmt_time(est)}.')
    for c in conditions:
        print('   -', cond_label(*c))
    print('Every game is saved straight away. Stopped early? Run the same command with --resume.\n', flush=True)

    t0 = time.time()
    pool = ThreadPoolExecutor(max_workers=args.workers)
    futs = {}
    shown_error = False
    try:
        for j in jobs_to_run:
            timeout = board_cells(j['board']) * 1.4 * (j['time'] + 0.5) + 90
            futs[pool.submit(play_one, j, folders, timeout)] = j
        for i, fut in enumerate(as_completed(futs), 1):
            j = futs[fut]
            res = fut.result()
            row = {'first': j['first'], 'second': j['second'], 'board': j['board'], 'mode': j['mode'],
                   'time_per_move': j['time'], 'random_start': j['start'], 'opening': j['opening']}
            row.update({k: res.get(k, '') for k in CSV_FIELDS if k not in row})
            if res.get('error') and not shown_error:
                shown_error = True
                print(f'\n  A game crashed ({j["first"]} vs {j["second"]}). Error message:\n')
                print('    ' + res['error'].replace('\n', '\n    ') + '\n', flush=True)
            with open(args.out, 'a', newline='') as fh:
                csv.DictWriter(fh, fieldnames=CSV_FIELDS).writerow(row)
            rows.append({k: str(v) for k, v in row.items()})
            if i % 10 == 0 or i == len(jobs_to_run):
                elapsed = time.time() - t0
                left = elapsed / i * (len(jobs_to_run) - i)
                print(f'  {i}/{len(jobs_to_run)} done  ({fmt_time(elapsed)} so far, about {fmt_time(left)} left)',
                      flush=True)
        pool.shutdown(wait=True)
    except KeyboardInterrupt:
        print('\nStopping: no new games will start (games already running finish first).')
        print('Finished games are saved; run the same command with --resume to continue.')
        pool.shutdown(wait=True, cancel_futures=True)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    report(names, conditions, rows, args)
    print(f'\nTotal time: {fmt_time(time.time() - t0)}. Games: {args.out}   Summary: {args.summary}')


# ===========================================================================
# Report
# ===========================================================================

def report(names, conditions, rows, args):
    labels = {cond_label(*c) for c in conditions}
    rows = [r for r in rows if r['first'] in names and r['second'] in names and
            cond_label(r['board'], r['mode'], float(r['time_per_move']), int(r['random_start'])) in labels]
    out = []          # (kind, content) for the markdown file

    def say(text=''):
        print(text)

    def table(title, header, body, note=None):
        """Print a table and remember it for the markdown summary."""
        widths = [max(len(str(x)) for x in col) for col in zip(header, *body)] if body else [len(h) for h in header]
        say(f'\n{title}\n')
        if note:
            for line in note.split('\n'):
                say('   ' + line)
            say()
        say('   ' + '  '.join(str(h).ljust(w) if i == 0 else str(h).rjust(w) for i, (h, w) in enumerate(zip(header, widths))))
        for r in body:
            say('   ' + '  '.join(str(x).ljust(w) if i == 0 else str(x).rjust(w) for i, (x, w) in enumerate(zip(r, widths))))
        out.append((title, header, body, note))

    wins = defaultdict(lambda: [0, 0, 0])
    per_cond = defaultdict(lambda: [0, 0, 0])
    first_tab, second_tab = defaultdict(lambda: [0, 0, 0]), defaultdict(lambda: [0, 0, 0])
    first_cond = defaultdict(lambda: [0, 0])
    gstats = defaultdict(lambda: defaultdict(float))
    problems = defaultdict(int)
    for r in rows:
        f, s = r['first'], r['second']
        cond = cond_label(r['board'], r['mode'], float(r['time_per_move']), int(r['random_start']))
        if r['winner'] == '' or r['end'] in ('crash', 'timeout'):
            problems[(f'{f} vs {s}', cond, r['end'])] += 1
            continue
        winner = int(r['winner'])
        for me, opp, num, tab in ((f, s, 1, first_tab), (s, f, 2, second_tab)):
            idx = 0 if winner == num else 1 if winner == 0 else 2
            wins[(me, opp)][idx] += 1
            per_cond[(me, cond)][idx] += 1
            tab[me][idx] += 1
            st = gstats[me]
            st['games'] += 1
            if r.get('score1', '') != '':
                mine, theirs = (int(r['score1']), int(r['score2'])) if num == 1 else (int(r['score2']), int(r['score1']))
                st['scored'] += 1
                st['points'] += mine
                st['margin'] += mine - theirs
            if r.get('moves1', '') != '':
                st['counted'] += 1
                st['moves'] += int(r['moves1' if num == 1 else 'moves2'])
                st['rejected'] += int(r['rejected1' if num == 1 else 'rejected2'])
            st['seconds'] += float(r.get('seconds') or 0)
        if winner in (1, 2):
            first_cond[cond][0] += winner == 1
            first_cond[cond][1] += 1
        if r['end'] not in ('normal', ''):
            loser = s if winner == 1 else f
            problems[(loser, cond, f'lost by {r["end"]}')] += 1

    say(f'\nTOURNAMENT REPORT  ({len(rows)} games, {len(conditions)} condition(s), {args.games} games per pair per condition)')

    # 1. Results table
    header = ['agent'] + names + ['total']
    body, totals = [], {}
    for a in names:
        tot = [0, 0, 0]
        line = [a]
        for b in names:
            if a == b:
                line.append('-')
            else:
                tot = [x + y for x, y in zip(tot, wins[(a, b)])]
                line.append(fmt_wdl(wins[(a, b)]))
        totals[a] = tot
        body.append(line + [fmt_wdl(tot)])
    table('1. RESULTS  (wins-draws-losses of the row agent against the column agent)', header, body)

    # 2. Statistics per pair
    pairs = list(itertools.combinations(names, 2))
    stats = []
    for a, b in pairs:
        w, d, l = wins[(a, b)]
        n = w + l
        stats.append((a, b, w, d, l, n, binomial_p_value(w, n)))
    adj = holm([s[-1] for s in stats])
    body = []
    for (a, b, w, d, l, n, p), pa in zip(stats, adj):
        if n == 0:
            body.append([f'{a} vs {b}', '-', '-', '-', '-', 'no decided games'])
            continue
        lo, hi = wilson_interval(w, n)
        verdict = (f'{a if w > l else b} stronger' if pa < 0.05 else 'no significant difference')
        body.append([f'{a} vs {b}', f'{w}/{n}' + (f' (+{d} draws)' if d else ''), f'{w / n:.0%}',
                     f'{lo:.0%}-{hi:.0%}', f'{p:.3f}', f'{pa:.3f}', verdict])
    table('2. STATISTICS PER PAIR', ['pair', 'wins of first-named', 'win rate', '95% CI', 'p', 'p (Holm)', 'verdict'],
          body, note='win rate = wins / (wins + losses) of the first-named agent, draws left out\n'
                     '95% CI   = the real win rate is very likely in this range (Wilson interval)\n'
                     'p        = exact binomial test against 50%\n'
                     'p (Holm) = p corrected for testing several pairs at once (Holm-Bonferroni);\n'
                     '           below 0.05 = significant')

    # 3. Per condition
    conds = [cond_label(*c) for c in conditions]
    if len(conds) > 1:
        body = []
        for a in names:
            line = [a]
            for c in conds:
                w, d, l = per_cond[(a, c)]
                n = w + d + l
                line.append(f'{(w + 0.5 * d) / n:.0%} ({n})' if n else '-')
            body.append(line)
        table('3. SCORE PER CONDITION  (points share: win = 1, draw = 0.5; number of games in brackets)',
              ['agent'] + conds, body)
    else:
        say('\n3. SCORE PER CONDITION: only one condition in this run.')

    # 4. First vs second
    body = []
    for a in names:
        f_, s_ = first_tab[a], second_tab[a]
        body.append([a, fmt_wdl(f_), f'{f_[0] / sum(f_):.0%}' if sum(f_) else '-',
                     fmt_wdl(s_), f'{s_[0] / sum(s_):.0%}' if sum(s_) else '-'])
    note_lines = []
    for c in conds:
        fw, n = first_cond[c]
        if n:
            lo, hi = wilson_interval(fw, n)
            note_lines.append(f'{c}: the first player won {fw} of {n} decided games ({fw / n:.0%}, 95% CI {lo:.0%}-{hi:.0%})')
    table('4. GOING FIRST vs GOING SECOND', ['agent', 'as first', 'win %', 'as second', 'win %'], body,
          note='\n'.join(note_lines) if note_lines else None)

    # 5. Game statistics
    body = []
    for a in names:
        st = gstats[a]
        sc, ct = st['scored'] or 1, st['counted'] or 1
        body.append([a, f'{st["points"] / sc:.1f}', f'{st["margin"] / sc:+.1f}', f'{st["moves"] / ct:.1f}',
                     f'{st["rejected"] / ct:.1f}', f'{st["seconds"] / (st["games"] or 1):.0f}s'])
    table('5. GAME STATISTICS  (averages per game)',
          ['agent', 'points', 'margin', 'moves played', 'rejected moves', 'game length'], body,
          note='rejected moves = moves the oracle refused (the sudoku would become unsolvable).\n'
               'For agents that pass on purpose these are deliberate; for others they are wasted turns.')

    # 6. Rating
    elo = bradley_terry_elo(names, wins)
    ranking = sorted(names, key=lambda a: elo[a], reverse=True)
    body = []
    for pos, a in enumerate(ranking, 1):
        t = totals[a]
        played = sum(t)
        body.append([f'{pos}. {a}', f'{elo[a]:.0f}', f'{t[0] + 0.5 * t[1]:g}/{played}',
                     f'{(t[0] + 0.5 * t[1]) / played:.0%}' if played else '-', fmt_wdl(t)])
    table('6. RANKING  (Elo-style rating from a Bradley-Terry model)', ['agent', 'rating', 'points', 'share', 'W-D-L'],
          body, note='Average rating = 1500. A difference of 100 means about 64% expected wins, 200 about 76%.')

    # 7. Problems
    if problems:
        table('7. PROBLEMS  (crashes, timeouts, illegal moves)', ['agent / pair', 'condition', 'what', 'games'],
              [[k[0], k[1], k[2], v] for k, v in problems.items()])
    else:
        say('\n7. PROBLEMS: none (no crashes, timeouts or illegal moves).')

    # ---- markdown summary ------------------------------------------------------
    with open(args.summary, 'w') as fh:
        fh.write(f'# Tournament results\n\n{len(rows)} games, {args.games} games per pair per condition.\n\n')
        fh.write('Conditions: ' + ', '.join(conds) + '\n\n')
        for title, header, body, note in out:
            fh.write(f'## {title}\n\n')
            if note:
                fh.write('\n'.join('> ' + line for line in note.split('\n')) + '\n\n')
            fh.write('| ' + ' | '.join(map(str, header)) + ' |\n')
            fh.write('|' + '|'.join(['---'] * len(header)) + '|\n')
            for r in body:
                fh.write('| ' + ' | '.join(map(str, r)) + ' |\n')
            fh.write('\n')


if __name__ == '__main__':
    main()
