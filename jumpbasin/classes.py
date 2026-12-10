"""Kosaraju decomposition of generator support and recurrent classes."""
def classes(generator):
    graph = tuple(tuple(j for j, _ in row) for row in generator.rows)
    reverse = [[] for _ in graph]
    for i, row in enumerate(graph):
        for j in row:
            reverse[j].append(i)
    finish, visited = [], set()
    def visit(node):
        visited.add(node)
        for nxt in graph[node]:
            if nxt not in visited:
                visit(nxt)
        finish.append(node)
    for start in range(len(graph)):
        if start not in visited:
            visit(start)
    visited.clear()
    result = []
    for start in reversed(finish):
        if start in visited:
            continue
        group = {start}
        visited.add(start)
        todo = [start]
        while todo:
            for nxt in reverse[todo.pop()]:
                if nxt not in visited:
                    visited.add(nxt)
                    group.add(nxt)
                    todo.append(nxt)
        result.append((tuple(generator.states[i] for i in sorted(group)), all(j in group for i in group for j in graph[i])))
    return tuple(result)
