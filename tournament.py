#!/usr/bin/env python3
"""
Round-robin tournament between Competitive Sudoku agents, with many games in parallel.

Every game is a separate `simulate_game.py` run (with the real solver). Each pair of
agents plays every board, with both agents playing first equally often.

Examples:
    python tournament.py team70_A1 A2_Sarthak_Agent greedy_player --games 20
    python tournament.py team70_A1 hard_pvs --boards boards/empty-3x3.txt --time 1 --workers 4

At the end it prints:
  1. a results table (wins-draws-losses for every pair of agents),
  2. statistics per pair: win rate, 95% confidence interval and a significance test,
  3. results when going first vs going second,
  4. a final ranking.
Every game is also saved to tournament_results.csv.
"""
import argparse
import csv
import itertools
import math
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed


# ---------------------------------------------------------------------------
# Playing one game
# ---------------------------------------------------------------------------

def play_one(first, second, board, t, playmode, timeout):
    cmd = [sys.executable, 'simulate_game.py', '--first', first, '--second', second,
           '--time', str(t), '--board', board, '--playmode', playmode, '--quiet', '--warm-up']
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except subprocess.TimeoutExpired:
        return None, 'timeout', ''
    score = re.findall(r'Score: (\d+) - (\d+)', out)
    score = f'{score[-1][0]}-{score[-1][1]}' if score else ''
    if 'Player 1 wins the game' in out:
        winner = 1
    elif 'Player 2 wins the game' in out:
        winner = 2
    elif 'draw' in out:
        winner = 0
    else:
        return None, 'crash', out[-300:]
    reason = 'normal'
    for key, name in (('No move was supplied', 'no move'), ('not a legal move', 'illegal'),
                      ('not a valid move', 'invalid'), ('is a taboo move', 'taboo')):
        if key in out:
            reason = name
    return winner, reason, score


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def wilson_interval(wins, n, z=1.96):
    """95% confidence interval for a win rate (Wilson score interval)."""
    if n == 0:
        return 0.0, 1.0
    p = wins / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def binomial_p_value(wins, n):
    """Two-sided exact binomial test: how likely is a result this uneven if both
    agents were equally strong (50% each)? Draws are left out."""
    if n == 0:
        return 1.0
    probs = [math.comb(n, k) / 2 ** n for k in range(n + 1)]
    observed = probs[wins]
    return min(1.0, sum(p for p in probs if p <= observed * (1 + 1e-9)))


def fmt_wdl(r):
    return f'{r[0]}-{r[1]}-{r[2]}'


def fmt_time(seconds):
    seconds = int(seconds)
    return f'{seconds // 3600}h{seconds % 3600 // 60:02d}m' if seconds >= 3600 else f'{seconds // 60}m{seconds % 60:02d}s'


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('agents', nargs='+', help='agent folder names, e.g. team70_A1 A2_Sarthak_Agent greedy_player')
    ap.add_argument('--boards', nargs='+', default=['boards/empty-3x3.txt'])
    ap.add_argument('--games', type=int, default=10, help='games per pair per board (use an even number)')
    ap.add_argument('--time', type=float, default=0.5, help='seconds per move')
    ap.add_argument('--playmode', default='rows', choices=['rows', 'border', 'random', 'classic'])
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) // 2),
                    help='games at the same time (each game uses about 2 cores while it runs)')
    ap.add_argument('--out', default='tournament_results.csv')
    args = ap.parse_args()

    names = args.agents
    jobs = []
    for a, b in itertools.combinations(names, 2):
        for board in args.boards:
            for g in range(args.games):
                jobs.append((a, b, board) if g % 2 == 0 else (b, a, board))
    per_game_timeout = 2 * 81 * (args.time + 0.3) + 60
    print(f'{len(jobs)} games, {args.workers} at a time, {args.time}s per move ...', flush=True)

    wins = defaultdict(lambda: [0, 0, 0])        # (agent, opponent) -> [win, draw, loss]
    as_first = defaultdict(lambda: [0, 0, 0])    # agent -> [win, draw, loss] when moving first
    as_second = defaultdict(lambda: [0, 0, 0])   # agent -> [win, draw, loss] when moving second
    problems = defaultdict(int)
    rows = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(play_one, f, s, b, args.time, args.playmode, per_game_timeout): (f, s, b)
                for f, s, b in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            f, s, b = futs[fut]
            winner, reason, score = fut.result()
            rows.append([f, s, b, winner, reason, score, args.time])
            if winner is None:
                problems[(f, s, reason)] += 1
            else:
                for me, opp, my_num, table in ((f, s, 1, as_first), (s, f, 2, as_second)):
                    idx = 0 if winner == my_num else 1 if winner == 0 else 2
                    wins[(me, opp)][idx] += 1
                    table[me][idx] += 1
                if reason != 'normal':
                    loser = s if winner == 1 else f
                    problems[(loser, 'lost by', reason)] += 1
            if i % 10 == 0 or i == len(jobs):
                elapsed = time.time() - t0
                left = elapsed / i * (len(jobs) - i)
                print(f'  {i}/{len(jobs)} done  ({fmt_time(elapsed)} so far, about {fmt_time(left)} left)', flush=True)

    with open(args.out, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['first', 'second', 'board', 'winner', 'end', 'score', 'time_per_move'])
        w.writerows(rows)

    width = max(len(n) for n in names) + 2
    col = max(width, 12)

    # 1. Results table -------------------------------------------------------
    print('\n1. RESULTS  (wins-draws-losses of the row agent against the column agent)\n')
    print(' ' * width + ''.join(n.rjust(col) for n in names) + 'total'.rjust(col))
    totals = {}
    for a in names:
        line, tot = a.ljust(width), [0, 0, 0]
        for b in names:
            if a == b:
                line += '-'.rjust(col)
            else:
                r = wins[(a, b)]
                tot = [x + y for x, y in zip(tot, r)]
                line += fmt_wdl(r).rjust(col)
        totals[a] = tot
        print(line + fmt_wdl(tot).rjust(col))

    # 2. Statistics per pair -------------------------------------------------
    print('\n2. STATISTICS PER PAIR\n')
    print('   Win rate = wins / (wins + losses), draws left out.')
    print('   95% CI   = the real win rate is very likely in this range.')
    print('   p-value  = chance of a result this uneven if both agents were equally strong.')
    print('              Below 0.05 means the difference is statistically significant.\n')
    for a, b in itertools.combinations(names, 2):
        w_, d_, l_ = wins[(a, b)]
        n = w_ + l_
        if n == 0:
            print(f'   {a} vs {b}: no decided games')
            continue
        lo, hi = wilson_interval(w_, n)
        p = binomial_p_value(w_, n)
        if p < 0.05:
            verdict = f'{a if w_ > l_ else b} is significantly stronger'
        else:
            verdict = 'no significant difference (play more games to be sure)'
        draws = f', {d_} draws' if d_ else ''
        print(f'   {a} vs {b}: {a} won {w_} of {n}{draws} = {w_ / n:.0%} '
              f'(95% CI {lo:.0%}-{hi:.0%}), p = {p:.3f}  ->  {verdict}')

    # 3. First vs second -----------------------------------------------------
    print('\n3. GOING FIRST vs GOING SECOND  (wins-draws-losses)\n')
    print('   ' + 'agent'.ljust(width) + 'as first'.rjust(12) + 'win %'.rjust(8)
          + 'as second'.rjust(12) + 'win %'.rjust(8))
    for a in names:
        f_, s_ = as_first[a], as_second[a]
        pf = f'{f_[0] / sum(f_):.0%}' if sum(f_) else '-'
        ps = f'{s_[0] / sum(s_):.0%}' if sum(s_) else '-'
        print('   ' + a.ljust(width) + fmt_wdl(f_).rjust(12) + pf.rjust(8) + fmt_wdl(s_).rjust(12) + ps.rjust(8))
    decided = [r for r in rows if r[3] in (1, 2)]
    if decided:
        first_wins = sum(1 for r in decided if r[3] == 1)
        print(f'\n   Over all decided games, the player who moved first won {first_wins} of '
              f'{len(decided)} ({first_wins / len(decided):.0%}).')

    # 4. Ranking ------------------------------------------------------------
    print('\n4. RANKING  (points: win = 1, draw = 0.5)\n')
    ranking = sorted(names, key=lambda a: (totals[a][0] + 0.5 * totals[a][1]) / max(1, sum(totals[a])),
                     reverse=True)
    for pos, a in enumerate(ranking, 1):
        t = totals[a]
        played = sum(t)
        pts = t[0] + 0.5 * t[1]
        share = pts / played if played else 0
        print(f'   {pos}. {a.ljust(width)} {pts:g} / {played} points ({share:.0%})   [{fmt_wdl(t)}]')

    if problems:
        print('\nPROBLEMS (crashes, timeouts, illegal moves):')
        for k, v in problems.items():
            print('  ', k, v)
    print(f'\nTotal time: {fmt_time(time.time() - t0)}. Every game is saved in {args.out}')


if __name__ == '__main__':
    main()
