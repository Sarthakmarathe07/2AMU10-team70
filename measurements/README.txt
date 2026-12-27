Extra measurements behind Section 3 of the A2 report
Run by Claude (for Mert) on a two-core Linux cloud machine with Python 3.10,
using the code in the team repo. Not part of the 500-game tournament.
"A2" = A2_Sarthak_Agent.

RAW GAMES (one row per turn, last row of each game = final score)
  games_vs_A1_1s.csv     6 games, A2 vs A1, 1 s per move
  games_vs_Mert_1s.csv   4 games, A2 vs Mert's agent, 1 s per move
      -> Table 4, and "27% of the opponent's accepted moves" (105 of 382)
  games_vs_nopass_a.csv  28 games, A2 vs a copy without passes, 0.5 s per move
  games_vs_nopass_b.csv  12 games, same match-up
      -> "won 34 of 40", "passed 24 times", "15 of the 17 games"
  All four files together (50 games)
      -> "3 turns ... without any search" (rows with depth 0)

  Columns: placed = filled cells after the turn, root = moves to choose from,
  depth = deepest finished search depth, accepted = 0 if the move was rejected,
  off_solution = 1 if the move used another digit than A2's stored solution.

SOLVER TIMING
  positions_vs_A1.pkl, positions_vs_Mert.pkl   2,575 positions from 60 fast games
      -> "0.2 ms at the median, 1.0 second worst case, passes up to 0.4 s"

RUN AGAIN (Linux, macOS or Docker; measure.py does not run on plain Windows)
  python measure.py REPO out.csv A2_Sarthak_Agent team70_A1 6 1 11
  python prelude.py REPO positions_vs_A1.pkl positions_vs_Mert.pkl
Times depend on the machine, and games are not identical when repeated.
