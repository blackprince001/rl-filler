const SIDES = [[0, 1], [1, 0], [0, -1], [-1, 0]];

/** Each player floods out from their own corner. */
export const cornerOf = (board, player) =>
  player === "ai" ? [0, 0] : [board.length - 1, board[0].length - 1];

/** Steps from the player's corner to every tile they hold; -1 where they hold nothing. */
export function territoryOf(board, player) {
  const steps = board.map((row) => row.map(() => -1));
  const [startRow, startCol] = cornerOf(board, player);
  const color = board[startRow][startCol];
  const queue = [[startRow, startCol]];
  steps[startRow][startCol] = 0;
  for (const [r, c] of queue) {
    for (const [dr, dc] of SIDES) {
      const [nr, nc] = [r + dr, c + dc];
      if (board[nr]?.[nc] !== color || steps[nr][nc] !== -1) continue;
      steps[nr][nc] = steps[r][c] + 1;
      queue.push([nr, nc]);
    }
  }
  return steps;
}

export const tilesIn = (territory) => territory.flat().filter((s) => s >= 0).length;

export function flood(board, player, color) {
  const territory = territoryOf(board, player);
  return board.map((row, r) => row.map((c, i) => (territory[r][i] >= 0 ? color : c)));
}

/** The board from the other player's side. */
export const turned = (board) => board.map((row) => row.toReversed()).toReversed();
