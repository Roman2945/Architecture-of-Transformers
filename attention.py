from math import erf, sqrt
from math import exp, log
from sys import float_info
from html import escape


def relu(x):
    return x if x > 0 else 0


def test_relu():
    assert relu(-3) == 0
    assert relu(0) == 0
    assert relu(2.5) == 2.5


def gelu(x):
    return x / 2 * (1 + erf(x / sqrt(2)))


def test_gelu():
    from math import isclose

    assert gelu(0) == 0
    assert isclose(gelu(1), 0.8413447460685429, abs_tol=1e-12)
    assert isclose(gelu(-1), -0.15865525393145707, abs_tol=1e-12)
    assert isclose(gelu(3), 2.99595030590511, abs_tol=1e-12)


def linear(x, W, b):
    if len(W) != len(b):
        raise ValueError("кількість рядків W має дорівнювати довжині b")
    if any(len(row) != len(x) for row in W):
        raise ValueError("кожен рядок W має мати довжину x")
    return [sum(w * xi for w, xi in zip(row, x)) + bias for row, bias in zip(W, b)]


def relu_vector(values):
    return [relu(v) for v in values]


def gelu_vector(values):
    return [gelu(v) for v in values]


def test_activation_vectors():
    from math import isclose

    x = [1.0, 2.0]
    W = [[2.0, -1.0], [-1.0, 1.0], [1.0, 1.0]]
    b = [-2.0, -1.0, -2.0]
    z = linear(x, W, b)
    assert z == [-2.0, 0.0, 1.0]
    assert relu_vector(z) == [0, 0, 1.0]
    result = gelu_vector(z)
    assert len(result) == 3
    assert isclose(result[0], -0.04550026389635842, abs_tol=1e-12)
    assert result[1] == 0
    assert isclose(result[2], 0.8413447460685429, abs_tol=1e-12)
    assert z == [-2.0, 0.0, 1.0]


FORMAT_LIMITS = {
    "float8 E4M3FN": 448,
    "float8 E5M2": 57344,
    "float16": 65504,
    "float32": (2 - 2**-23) * 2**127,
    "float64": float_info.max,
}


def softmax(scores):
    if len(scores) == 0:
        raise ValueError("softmax порожнього вектора не визначений")
    m = max(scores)
    exps = [exp(s - m) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


def test_softmax():
    from math import isclose

    assert softmax([0, 0]) == [0.5, 0.5]
    assert softmax([0]) == [1.0]
    result = softmax([1, 2, 3])
    shifted = softmax([1001, 1002, 1003])
    assert all(isclose(a, b, abs_tol=1e-12) for a, b in zip(result, shifted))
    assert isclose(sum(result), 1.0, abs_tol=1e-12)
    assert softmax([1000, 1000]) == [0.5, 0.5]
    assert softmax([-1000, -1000]) == [0.5, 0.5]
    try:
        softmax([])
    except ValueError:
        pass
    else:
        raise AssertionError("порожній вектор має давати ValueError")


def dot(a, b):
    if len(a) != len(b):
        raise ValueError("вектори мають бути однакової довжини")
    return sum(x * y for x, y in zip(a, b))


def attention(query, keys, values):
    d_k = len(query)
    if d_k == 0:
        raise ValueError("запит має бути непорожнім")
    if len(keys) == 0 or len(keys) != len(values):
        raise ValueError("ключів має бути стільки ж, скільки значень")
    if any(len(k) != d_k for k in keys):
        raise ValueError("кожен ключ має мати довжину запиту")
    d_v = len(values[0])
    if d_v == 0 or any(len(v) != d_v for v in values):
        raise ValueError("усі значення мають однакову додатну довжину")

    weights = softmax([dot(query, k) / sqrt(d_k) for k in keys])
    output = [sum(w * v[j] for w, v in zip(weights, values)) for j in range(d_v)]
    return output, weights


def test_attention():
    from math import isclose

    keys = [[1, 0], [0, 1]]
    values = [[10, 0], [0, 20]]
    output, weights = attention([0, 0], keys, values)
    assert weights == [0.5, 0.5]
    assert output == [5.0, 10.0]

    output, weights = attention([1, 0], keys, values)
    assert weights[0] > weights[1]
    assert isclose(sum(weights), 1.0, abs_tol=1e-12)
    assert isclose(output[0], 10 * weights[0], abs_tol=1e-12)
    assert isclose(output[1], 20 * weights[1], abs_tol=1e-12)

    for bad_query, bad_keys, bad_values in [
        ([], keys, values),
        ([1, 0], [], []),
        ([1, 0], keys, [[1, 2]]),
        ([1, 0], [[1], [0, 1]], values),
        ([1, 0], keys, [[1], [2, 3]]),
    ]:
        try:
            attention(bad_query, bad_keys, bad_values)
        except ValueError:
            pass
        else:
            raise AssertionError("некоректні форми мають давати ValueError")


def project(W, x):
    return [dot(row, x) for row in W]


def multi_head_attention(xs, heads, output_weight):
    if len(xs) == 0:
        raise ValueError("послідовність має бути непорожньою")
    d_model = len(xs[0])
    if d_model == 0 or any(len(x) != d_model for x in xs):
        raise ValueError("усі токени мають однакову додатну довжину")
    if len(heads) == 0:
        raise ValueError("потрібна хоча б одна head")
    total_d_v = 0
    for W_q, W_k, W_v in heads:
        for W in (W_q, W_k, W_v):
            if len(W) == 0 or any(len(row) != d_model for row in W):
                raise ValueError("рядки проєкцій мають довжину d_model")
        if len(W_q) != len(W_k):
            raise ValueError("запити й ключі head мають однакову d_k")
        total_d_v += len(W_v)
    if len(output_weight) == 0 or any(len(row) != total_d_v for row in output_weight):
        raise ValueError("output_weight має форму (out_dim, sum_d_v)")

    head_outputs, weights_by_head = [], []
    for W_q, W_k, W_v in heads:
        Q = [project(W_q, x) for x in xs]
        K = [project(W_k, x) for x in xs]
        V = [project(W_v, x) for x in xs]
        results = [attention(q, K, V) for q in Q]
        head_outputs.append([out for out, _ in results])
        weights_by_head.append([w for _, w in results])

    concatenated = [
        [value for head in head_outputs for value in head[t]] for t in range(len(xs))
    ]
    return [project(output_weight, c) for c in concatenated], weights_by_head


def test_multi_head_attention():
    from math import isclose

    xs = [[1, 0], [0, 1]]
    heads = [
        ([[1, 0]], [[1, 0]], [[1, 0]]),
        ([[0, 1]], [[0, 1]], [[0, 1]]),
    ]
    output_weight = [[1, 0], [0, 1]]
    outputs, weights = multi_head_attention(xs, heads, output_weight)

    strong = 1 / (1 + exp(-1))
    assert len(outputs) == 2 and all(len(row) == 2 for row in outputs)
    assert len(weights) == 2
    assert all(len(matrix) == 2 for matrix in weights)
    assert all(len(row) == 2 for matrix in weights for row in matrix)
    for got, expected in zip(outputs, [[strong, 0.5], [0.5, strong]]):
        assert all(isclose(a, b, abs_tol=1e-12) for a, b in zip(got, expected))
    assert all(isclose(sum(row), 1.0, abs_tol=1e-12) for m in weights for row in m)
    assert isclose(weights[0][0][0], strong, abs_tol=1e-12)
    assert weights[1][0] == [0.5, 0.5]
    assert isclose(weights[1][1][1], strong, abs_tol=1e-12)
    assert xs == [[1, 0], [0, 1]]

    for bad_xs, bad_heads, bad_output in [
        ([], heads, output_weight),
        ([[1, 0], [1]], heads, output_weight),
        (xs, [], output_weight),
        (xs, [([[1, 0]], [[1]], [[1, 0]])], [[1]]),
        (xs, [([[1, 0]], [[1, 0]], [[1, 0]])], [[1, 0]]),
    ]:
        try:
            multi_head_attention(bad_xs, bad_heads, bad_output)
        except ValueError:
            pass
        else:
            raise AssertionError("некоректні форми мають давати ValueError")


source_tokens = ["The", "cat", "sat", "on", "the", "mat", "."]


target_prefixes = [
    "BOS",
    "BOS Кіт",
    "BOS Кіт сидів",
    "BOS Кіт сидів на",
    "BOS Кіт сидів на килимку",
]


next_tokens = ["Кіт", "сидів", "на", "килимку", "."]


source_keys = [[int(i == j) for j in range(7)] for i in range(7)]


source_values = source_keys


target_queries = [
    [0, 8, 2, 0, 0, 0, 0],
    [0, 2, 8, 2, 0, 0, 0],
    [0, 0, 2, 8, 1, 2, 0],
    [0, 0, 0, 2, 3, 8, 0],
    [0, 0, 1, 0, 0, 2, 8],
]


def source_attention_weights(queries):
    return [attention(q, source_keys, source_values)[1] for q in queries]


def shade(weight):
    rgb = [round(a + (b - a) * weight) for a, b in zip((239, 246, 255), (25, 75, 155))]
    return "#" + "".join(f"{v:02x}" for v in rgb)


def source_attention_svg(weights, title):
    left, top, size = 280, 100, 70
    height = top + len(weights) * size + 90
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="{height}" '
        f'viewBox="0 0 960 {height}" style="max-width:100%;height:auto">',
        f'<rect width="960" height="{height}" fill="white"/>',
        '<g font-family="sans-serif" fill="#233246">',
        f'<text x="30" y="35" font-size="22">{escape(title)}</text>',
        '<text x="30" y="78" font-size="15">Префікс / запит</text>',
        '<text x="800" y="78" font-size="15">Наступний токен</text>',
    ]
    for j, token in enumerate(source_tokens):
        parts.append(
            f'<text x="{left + j * size + size / 2}" y="78" '
            f'text-anchor="middle" font-size="17">{escape(token)}</text>'
        )
    for i, row in enumerate(weights):
        y = top + i * size
        parts.append(
            f'<text x="265" y="{y + 40}" text-anchor="end" font-size="15">'
            f"{escape(target_prefixes[i])}</text>"
        )
        parts.append(
            f'<text x="815" y="{y + 40}" font-size="17">'
            f"{escape(next_tokens[i])}</text>"
        )
        for j, weight in enumerate(row):
            x = left + j * size
            ink = "white" if weight > 0.55 else "#233246"
            parts.append(
                f'<rect x="{x}" y="{y}" width="{size}" height="{size}" '
                f'fill="{shade(weight)}" stroke="white"/>'
            )
            parts.append(
                f'<text x="{x + size / 2}" y="{y + 40}" text-anchor="middle" '
                f'font-size="16" fill="{ink}">{weight:.3f}</text>'
            )
    parts.append("</g></svg>")
    return "".join(parts)


W_1 = [[1, -1], [-1, 1]]


b_1 = [0, 0]


W_2 = [[1, 1]]


b_2 = [0]


def xor_linear(x):
    return linear(linear(x, W_1, b_1), W_2, b_2)[0]


def xor_network(x):
    return linear(relu_vector(linear(x, W_1, b_1)), W_2, b_2)[0]


def xor_network_gelu(x):
    return linear(gelu_vector(linear(x, W_1, b_1)), W_2, b_2)[0]


def test_xor_network():
    from math import isfinite

    for network in (xor_network, xor_network_gelu):
        for x, expected in [([0, 0], 0), ([0, 1], 1), ([1, 0], 1), ([1, 1], 0)]:
            original = x[:]
            score = network(x)
            assert isfinite(score)
            assert int(score > 0.5) == expected, (network.__name__, x, score)
            assert x == original


def xor_table(inputs):
    print(
        f"{'x':<11}{'z':<13}{'ReLU(z)':<11}{'GELU(z)':<16}{'лін.':>6}{'ReLU':>7}{'GELU':>7}  біт"
    )
    for x in inputs:
        z = linear(x, W_1, b_1)
        scores = [xor_linear(x), xor_network(x), xor_network_gelu(x)]
        print(
            f"{str(x):<11}{str([round(v, 1) for v in z]):<13}"
            f"{str([round(v, 1) for v in relu_vector(z)]):<11}"
            f"{str([round(v, 2) for v in gelu_vector(z)]):<16}"
            + "".join(f"{s:>{6 if i == 0 else 7}.3f}" for i, s in enumerate(scores))
            + "  "
            + "/".join(str(int(s > 0.5)) for s in scores)
        )


if __name__ == "__main__":
    test_relu()
    print("✓ relu")
    test_gelu()
    print("✓ gelu")
    print({x: round(gelu(x), 4) for x in [-3, -1, -0.5, 0, 0.5, 1, 3]})
    test_activation_vectors()
    print("✓ activation vectors")
    x = [1.0, 2.0]
    W_a, b_a = [[2.0, -1.0], [-1.0, 1.0], [1.0, 1.0]], [-2.0, -1.0, -2.0]
    W_b, b_b = [[1.0, 1.0, 1.0]], [0.5]
    W_c = [[sum(W_b[0][k] * W_a[k][j] for k in range(3)) for j in range(2)]]
    b_c = [sum(W_b[0][k] * b_a[k] for k in range(3)) + b_b[0]]
    print("Два лінійні шари:     ", linear(linear(x, W_a, b_a), W_b, b_b))
    print("Один згорнутий шар:   ", linear(x, W_c, b_c))
    print("З ReLU між шарами:    ", linear(relu_vector(linear(x, W_a, b_a)), W_b, b_b))
    scores = [0, log(3)]
    exps = [exp(s) for s in scores]
    print("Оцінки:     ", scores)
    print("Експоненти: ", exps)
    print("Ваги:       ", [e / sum(exps) for e in exps])
    for s in [10, 100, 709, 710, 1000]:
        try:
            print(f"exp({s}) = {exp(s):.3e}")
        except OverflowError:
            print(f"exp({s}): OverflowError")
    print()
    print(f"{'формат':<14}{'M':>12}{'ln(M)':>10}   exp(12), exp(13)   після -max")
    for name, maximum in FORMAT_LIMITS.items():
        raw = all(exp(s) <= maximum for s in [12, 13])
        print(
            f"{name:<14}{maximum:>12.4g}{log(maximum):>10.3f}   "
            f"{'вміщуються' if raw else 'переповнення':<18} вміщуються"
        )
    print("\ninf / (inf + inf) =", float("inf") / (float("inf") + float("inf")))
    test_softmax()
    print("✓ softmax")
    for s in ([1000, 1000], [1, 2], [1000, 1001], [2, 4]):
        print(f"softmax({s}) = {[round(p, 3) for p in softmax(s)]}")
    test_attention()
    print("✓ attention")
    query = [1, 0]
    keys = [[1, 0], [0, 1], [-1, 0]]
    values = [[10, 0], [0, 20], [-10, 0]]
    output, weights = attention(query, keys, values)
    print("q·k:        ", [dot(query, k) for k in keys])
    print("q·k / √2:   ", [round(dot(query, k) / sqrt(2), 3) for k in keys])
    print("ваги:       ", [round(w, 3) for w in weights])
    print("вихід:      ", [round(v, 2) for v in output])
    test_multi_head_attention()
    print("✓ multi_head_attention")
    xs = [[1, 0], [0, 1]]
    heads = [([[1, 0]], [[1, 0]], [[1, 0]]), ([[0, 1]], [[0, 1]], [[0, 1]])]
    outputs, weights = multi_head_attention(xs, heads, [[1, 0], [0, 1]])
    for h, matrix in enumerate(weights, 1):
        print(f"head {h}:", [[round(w, 3) for w in row] for row in matrix])
    print("виходи:", [[round(v, 3) for v in row] for row in outputs])
    from IPython.display import SVG, display

    base_weights = source_attention_weights(target_queries)
    display(
        SVG(
            source_attention_svg(
                base_weights, "Cross-attention: The cat sat on the mat."
            )
        )
    )
    print("1. Найсильніший токен джерела:")
    for prefix, row in zip(target_prefixes, base_weights):
        j = max(range(len(row)), key=row.__getitem__)
        print(
            f"   {prefix:<26} -> {source_tokens[j]:<4} {row[j]:.3f}  (мінімум {min(row):.3f})"
        )
    changed_queries = [q[:] for q in target_queries]
    changed_queries[1] = [0, 0, 0, 0, 0, 8, 0]
    changed_weights = source_attention_weights(changed_queries)
    print(
        "2. Змінені рядки:",
        [i + 1 for i in range(5) if changed_weights[i] != base_weights[i]],
    )
    display(SVG(source_attention_svg(changed_weights, "Змінено лише другий запит")))
    doubled_queries = [q[:] for q in target_queries]
    doubled_queries[0] = [2 * v for v in doubled_queries[0]]
    doubled_weights = source_attention_weights(doubled_queries)
    print(
        f"3. Максимальна вага першого рядка: {max(base_weights[0]):.3f} -> "
        f"{max(doubled_weights[0]):.3f}"
    )
    test_xor_network()
    print("✓ XOR network")
    xor_table([[0, 0], [0, 1], [1, 0], [1, 1]])
    print()
    xor_table([[0.2, 0.8], [0.8, 0.2], [0.5, 0.5]])
