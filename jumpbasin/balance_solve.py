"""Solve normalized balance equations with scaled partial pivoting."""
def solve(matrix, rhs):
    rows = [list(row) + [value] for row, value in zip(matrix, rhs, strict=True)]
    n = len(rows)
    scales = [max(map(abs, row[:-1])) for row in rows]
    if not all(scales):
        raise ArithmeticError('singular balance system')
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(rows[i][k]) / scales[i])
        rows[k], rows[p] = rows[p], rows[k]
        scales[k], scales[p] = scales[p], scales[k]
        pivot = rows[k][k]
        if abs(pivot) / scales[k] < 1e-14:
            raise ArithmeticError('ill-conditioned balance system')
        for i in range(k + 1, n):
            factor = rows[i][k] / pivot
            for j in range(k + 1, n + 1):
                rows[i][j] -= factor * rows[k][j]
    answer = [0.0] * n
    for k in range(n - 1, -1, -1):
        answer[k] = (rows[k][-1] - sum(rows[k][j] * answer[j] for j in range(k + 1, n))) / rows[k][k]
    return answer
