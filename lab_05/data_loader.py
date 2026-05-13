def load_table_data(filepath):
    candidate_encodings = ('utf-8-sig', 'utf-16', 'cp1251')
    text = None
    for encoding in candidate_encodings:
        try:
            with open(filepath, 'r', encoding=encoding) as f:
                text = f.read()
            break
        except UnicodeDecodeError:
            continue

    if text is None:
        raise ValueError(f'Unable to decode {filepath} with common encodings')

    lines = [line.strip() for line in text.splitlines() if line.strip()]

    x_grid = [float(val) for val in lines[0].split()[1:]]

    y_grid = []
    table = {}

    for line in lines[1:]:
        parts = line.split()
        y_val = float(parts[0])
        y_grid.append(y_val)
        z_values = [float(val) for val in parts[1:]]

        for ix, x_val in enumerate(x_grid):
            table[(x_val, y_val)] = z_values[ix]

    return table, sorted(x_grid), sorted(y_grid)