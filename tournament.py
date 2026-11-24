#!/usr/bin/env python3
"""
Round-robin tournament between Competitive Sudoku agents, with many games in parallel.

Every game is a separate `simulate_game.py` run (with the real solver), so this works
the same on a laptop and on Snellius. Each pair of agents plays every board, with both
agents playing first equally often.

Examples:
    python tournament.py team70_A1 hard_pvs hard_mtdf greedy_player --games 10
    python tournament.py team70_A1 hard_pvs --boards boards/empty-3x3.txt boards/empty-2x3.txt --time 0.5 --workers 16

Results are printed as a table and saved to tournament_results.csv.
Note: run it on Linux with the Linux version of bin/solve_sudoku (from the Linux course zip).
"""
import argparse
import csv
import itertools
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed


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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('agents', nargs='+', help='agent folder names, e.g. team70_A1 hard_pvs greedy_player')
    ap.add_argument('--boards', nargs='+', default=['boards/empty-3x3.txt'])
    ap.add_argument('--games', type=int, default=10, help='games per pair per board (even number)')
    ap.add_argument('--time', type=float, default=0.5, help='seconds per move')
    ap.add_argument('--playmode', default='rows', choices=['rows', 'border', 'random', 'classic'])
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) // 2),
                    help='games at the same time (each game uses about 2 cores while it runs)')
    ap.add_argument('--out', default='tournament_results.csv')
    args = ap.parse_args()

    jobs = []
    for a, b in itertools.combinations(args.agents, 2):
        for board in args.boards:
            for g in range(args.games):
                jobs.append((a, b, board) if g % 2 == 0 else (b, a, board))
    per_game = 2 * 81 * (args.time + 0.3) + 60
    print(f'{len(jobs)} games, {args.workers} at a time ...', flush=True)

    wins = defaultdict(lambda: [0, 0, 0])      # (agent, opponent) -> [win, draw, loss]
    problems = defaultdict(int)
    rows = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(play_one, f, s, b, args.time, args.playmode, per_game): (f, s, b) for f, s, b in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            f, s, b = futs[fut]
            winner, reason, score = fut.result()
            rows.append([f, s, b, winner, reason, score])
            if winner is None:
                problems[(f, s, reason)] += 1
            else:
                for me, opp, my_num in ((f, s, 1), (s, f, 2)):
                    wins[(me, opp)][0 if winner == my_num else 1 if winner == 0 else 2] += 1
                if reason != 'normal':
                    loser = s if winner == 1 else f
                    problems[(loser, 'lost by', reason)] += 1
            if i % 10 == 0 or i == len(jobs):
                print(f'  {i}/{len(jobs)} done ({time.time() - t0:.0f}s)', flush=True)

    with open(args.out, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['first', 'second', 'board', 'winner', 'end', 'score'])
        w.writerows(rows)

    print('\nWins-draws-losses (row agent against column agent):')
    names = args.agents
    width = max(len(n) for n in names) + 2
    print(' ' * width + ''.join(n[:12].rjust(14) for n in names) + '   total'.rjust(12))
    for a in names:
        line, tot = a.ljust(width), [0, 0, 0]
        for b in names:
            if a == b:
                line += '-'.rjust(14)
            else:
                r = wins[(a, b)]
                tot = [x + y for x, y in zip(tot, r)]
                line += f'{r[0]}-{r[1]}-{r[2]}'.rjust(14)
        line += f'{tot[0]}-{tot[1]}-{tot[2]}'.rjust(12)
        print(line)
    if problems:
        print('\nProblems:')
        for k, v in problems.items():
            print(' ', k, v)
    print(f'\nSaved every game to {args.out}')


if __name__ == '__main__':
    main()
