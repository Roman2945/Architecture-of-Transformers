# %% [markdown]
# # Лабораторна 5. Residual-зв'язки, нормалізація і Dropout
#
# Я реалізував залишковий зв'язок разом з backward і подивився, що він робить
# з градієнтом на глибині до 1000 шарів. Далі написав LayerNorm і RMSNorm,
# порівняв їх з BatchNorm, зробив inverted dropout і зібрав дві residual-гілки
# pre-norm encoder. Усе на списках і числах Python. PyTorch потрібен лише в
# перевірках, які можна пропустити.
#
# Завдання: [lpnu-llm/Lab-encoder](https://github.com/lpnu-llm/Lab-encoder).
# Для запуску потрібні пакети з `requirements.txt`.

# %% [markdown]
# ## 1. Вчимо поправку до входу
#
# Звичайний блок обчислює $y=F(x)$. Залишковий блок обчислює
# $$y=x+\alpha F(x).$$
# Тут $x$ іде обхідним шляхом (shortcut), $F$ - навчувана гілка, $\alpha$ -
# масштаб поправки, спочатку 1. Якщо потрібне перетворення $H(x)$ близьке до
# входу, гілці досить вивчити $F(x)=H(x)-x$. Для тотожного перетворення
# $F(x)=0$. Тому додавання блока з нульовою гілкою не змінює функцію мережі.
# Це зручна параметризація для оптимізації, а не гарантія кращого результату.
#
# Ідея прийшла з ResNet: [He та ін., Deep Residual Learning for Image
# Recognition (2015)](https://arxiv.org/abs/1512.03385), розділ 3.2 і
# рисунок 2. У ResNet гілка містить згортки, у Transformer - attention або
# FFN. Принцип той самий: результат гілки додається до входу.
#
# ![Прямий та зворотний шляхи залишкового блока](figures/residual.svg)
#
# `residual_add` додає два вектори поелементно. Це додавання, а не
# конкатенація: кількість ознак не змінюється. Входи я не чіпаю, а для різної
# довжини піднімаю `ValueError`.

# %%
from math import isclose


def residual_add(x, branch, alpha=1.0):
    """Повертає x + alpha * branch для двох списків однакової довжини."""
    if len(x) != len(branch):
        raise ValueError("x і branch мають бути однакової довжини")
    return [a + alpha * b for a, b in zip(x, branch)]


def test_residual_add():
    x, branch = [1.0, -2.0], [0.5, 3.0]
    assert residual_add(x, branch) == [1.5, 1.0]
    assert residual_add(x, branch, 0.1) == [1.05, -1.7]
    assert residual_add(x, [0.0, 0.0]) == x
    assert residual_add(x, branch, 0.0) == x
    assert residual_add([], []) == []
    assert x == [1.0, -2.0] and branch == [0.5, 3.0]
    try:
        residual_add([1.0], [1.0, 2.0])
    except ValueError:
        pass
    else:
        raise AssertionError("Перевірте форму обох гілок")


if __name__ == "__main__":
    test_residual_add()
    print("✓ residual_add")

# %% [markdown]
# **Відповідь на питання: чому нульова звичайна гілка знищує вхід, а нульова
# залишкова - ні?** Звичайний блок віддає $y=F(x)$. Якщо $F(x)=0$, то $y=0$ і
# вхід зник. Залишковий блок віддає $y=x+F(x)=x+0=x$. Вхід проходить повз
# гілку без змін, тож «нічого не робити» для такого блока - це нульова гілка.
#
# Якщо розмірність гілки відрізняється від розмірності входу, додавання не
# працює. Тоді shortcut проходить через проєкцію $P(x)+F(x)$, і вона теж
# впливає на backward.

# %% [markdown]
# ## 2. Чому глибина впливає на backpropagation
#
# Backprop - це правило ланцюга. Позначу $g_l=\partial\mathcal L/\partial x_l$.
# Для звичайного скалярного блока $x_{l+1}=F_l(x_l)$ маємо
# $g_l=g_{l+1}F'_l(x_l)$. Для залишкового:
# $$g_l=g_{l+1}\left(1+\alpha F'_l(x_l)\right).$$
# Одиниця - це прямий шлях: вхід додається до виходу без змін, і градієнт
# іде крізь додавання в обидві гілки, а на вході внески складаються.
# Якщо $F'(x)=0.01$, звичайний блок множить сигнал на 0.01, а залишковий - на
# 1.01. Але це не гарантія: при $F'(x)=-1$ і $\alpha=1$ множник
# $1+\alpha F'(x)$ дорівнює нулю, а великі додатні похідні роздувають градієнт.
#
# Беру $F_l(x)=w_lx$. Тоді
#
# | | $y$ | $\partial y/\partial x$ | $\partial y/\partial w$ |
# |---|---|---|---|
# | звичайний | $wx$ | $w$ | $x$ |
# | залишковий | $x+\alpha wx$ | $1+\alpha w$ | $\alpha x$ |
#
# `upstream` - це $\partial\mathcal L/\partial y$, а результат - пара
# $(\partial\mathcal L/\partial x,\ \partial\mathcal L/\partial w)$. Масштаб
# `alpha` використовується лише в residual-режимі.

# %%
def scalar_block(x, w, residual=True, alpha=1.0):
    """Один блок з гілкою F(x) = w * x."""
    if residual:
        return x + alpha * w * x
    return w * x


def block_backward(x, w, upstream, residual=True, alpha=1.0):
    """Повертає (dloss/dx, dloss/dw) для scalar_block."""
    if residual:
        return upstream * (1 + alpha * w), upstream * alpha * x
    return upstream * w, upstream * x


def test_block_backward():
    assert scalar_block(2.0, 0.5) == 3.0
    assert scalar_block(2.0, 0.5, False) == 1.0
    assert block_backward(2.0, 0.5, 3.0) == (4.5, 6.0)
    assert block_backward(2.0, 0.5, 3.0, False) == (1.5, 6.0)
    dx, dw = block_backward(2.0, 0.5, 3.0, True, 0.1)
    assert isclose(dx, 3.15) and isclose(dw, 0.6)
    assert block_backward(2.0, -1.0, 1.0)[0] == 0.0
    # Незалежна чисельна перевірка обох похідних.
    eps = 1e-6
    for residual in (False, True):
        x, w, upstream, alpha = 0.7, -0.2, 1.3, 0.4
        dx, dw = block_backward(x, w, upstream, residual, alpha)
        def loss(a, b):
            return upstream * scalar_block(a, b, residual, alpha)
        numeric_x = (loss(x + eps, w) - loss(x - eps, w)) / (2 * eps)
        numeric_w = (loss(x, w + eps) - loss(x, w - eps)) / (2 * eps)
        assert isclose(dx, numeric_x, abs_tol=1e-8)
        assert isclose(dw, numeric_w, abs_tol=1e-8)


if __name__ == "__main__":
    test_block_backward()
    print("✓ backward одного блока")

# %% [markdown]
# ## 3. Мережа довільної скінченної глибини
#
# Під час forward я зберігаю всі $x_l$. Для $\mathcal L=\tfrac12(x_N-t)^2$
# початковий backward-сигнал дорівнює $x_N-t$. Далі йду блоками у зворотному
# порядку: градієнт входу блока стає upstream для попереднього. Кожна вага
# незалежна, навіть якщо початкові значення однакові. Градієнти ваг складаю у
# початковому порядку. Оптимізатора немає, ваги не оновлюються.

# %%
def network_loss_grad(x, weights, target, residual=True, alpha=1.0):
    """Повертає (loss, dloss_dx, [dloss_dw0, ...])."""
    activations = [x]
    for w in weights:
        activations.append(scalar_block(activations[-1], w, residual, alpha))
    diff = activations[-1] - target
    loss = 0.5 * diff * diff
    grad = diff
    weight_grads = []
    for w, a in zip(reversed(weights), reversed(activations[:-1])):
        grad, dw = block_backward(a, w, grad, residual, alpha)
        weight_grads.append(dw)
    weight_grads.reverse()
    return loss, grad, weight_grads


def test_network_loss_grad():
    for residual in (False, True):
        x, weights, target, alpha = 0.7, [0.2, -0.3, 0.4], -0.1, 0.5
        loss, dx, dw = network_loss_grad(x, weights, target, residual, alpha)
        assert loss >= 0 and len(dw) == len(weights)
        eps = 1e-6
        def objective(a, ws):
            return network_loss_grad(a, ws, target, residual, alpha)[0]
        assert isclose(dx, (objective(x + eps, weights) - objective(x - eps, weights)) / (2 * eps), abs_tol=1e-8)
        for i in range(len(weights)):
            plus, minus = weights[:], weights[:]
            plus[i] += eps
            minus[i] -= eps
            assert isclose(dw[i], (objective(x, plus) - objective(x, minus)) / (2 * eps), abs_tol=1e-8)
        assert weights == [0.2, -0.3, 0.4]
    assert network_loss_grad(2.0, [], 1.0) == (0.5, 1.0, [])
    assert network_loss_grad(2.0, [0.0] * 100, 1.0)[:2] == (0.5, 1.0)


if __name__ == "__main__":
    test_network_loss_grad()
    print("✓ backward мережі")

# %% [markdown]
# ## 4. Експеримент: 1, 10, 100, 1000 шарів
#
# Щоб відокремити вплив мережі від впливу loss, міряю $\partial x_N/\partial x_0$
# з кінцевим градієнтом 1. Для однакових $w$ це $w^N$ без shortcut і
# $(1+\alpha w)^N$ із ним. Рахую циклом через `block_backward`, без степеня.
# Активації тут не потрібні: у лінійному прикладі похідна за входом від них не
# залежить. У нелінійній мережі вони були б потрібні.

# %%
def depth_gradient(depth, w, residual, alpha=1.0):
    """Повертає dx_N/dx_0; depth - невід'ємне ціле число."""
    gradient = 1.0
    for _ in range(depth):
        gradient, _ = block_backward(1.0, w, gradient, residual, alpha)
    return gradient


def test_depth_gradient():
    assert depth_gradient(0, 0.5, False) == 1.0
    assert isclose(depth_gradient(10, 0.5, False), 0.5 ** 10)
    assert depth_gradient(1000, 0.0, True) == 1.0
    assert depth_gradient(10, -1.0, True) == 0.0
    assert isclose(depth_gradient(10, 0.5, True, 0.1), 1.05 ** 10)


if __name__ == "__main__":
    test_depth_gradient()
    print(" N     plain w=.5    residual w=.5    residual w=0    residual w=-.5")
    for n in [1, 10, 100, 1000]:
        values = [depth_gradient(n, .5, False), depth_gradient(n, .5, True),
                  depth_gradient(n, 0., True), depth_gradient(n, -.5, True)]
        print(f"{n:4d} " + " ".join(f"{v:17.3e}" for v in values))

# %% [markdown]
# ![Залежність модуля градієнта від глибини](figures/depth.svg)
#
# **Відповіді.**
#
# - **Чому градієнт зникає або вибухає.** Backward - це добуток множників по
#   всіх блоках. Без shortcut при $w=0.5$ кожен блок множить сигнал на 0.5, і
#   на глибині 1000 лишається $0.5^{1000}\approx 9\cdot10^{-302}$. У residual
#   з тим самим $w$ множник дорівнює 1.5, тому градієнт росте як $1.5^N$:
#   $4\cdot10^{17}$ на 100 шарах і $10^{176}$ на 1000. Множник $|m|<1$ дає
#   експоненційне зникнення, $|m|>1$ - вибух. Shortcut лише зсуває множник із
#   $w$ до $1+\alpha w$.
# - **Нульова гілка.** При $w=0$ residual-множник дорівнює 1, тож градієнт
#   рівно 1 на будь-якій глибині: блоки тотожні.
# - **Випадок $F'(x)=-1$.** При $w=-1$ і $\alpha=1$ множник $1+\alpha F'(x)=0$.
#   Прямий шлях і гілка скасовують один одного, і градієнт обнуляється вже
#   після одного такого блока: `depth_gradient(10, -1.0, True) == 0.0`.
#   Тобто shortcut не гарантує ненульового градієнта. Для $w=-0.5$ множник
#   0.5, і residual так само дає $0.5^N$, як звичайна мережа при $w=0.5$.
# - **Числа з рухомою комою.** Дуже малий результат округлюється до нуля
#   (underflow), дуже великий - до `inf`. Це обмеження float, а не доказ, що
#   математичне значення нуль.

# %%
if __name__ == "__main__":
    n = 1_000_000
    print(f"Мільйон блоків, вага ±0.01, alpha=1:")
    for w in (0.01, -0.01):
        print(f"  w={w:+.2f}: residual {depth_gradient(n, w, True)},"
              f" plain {depth_gradient(n, w, False)}")
    print("З alpha=1/N (поправка зменшується разом із глибиною):")
    for w in (0.01, -0.01):
        print(f"  w={w:+.2f}: residual {depth_gradient(n, w, True, 1 / n):.6f}")

# %% [markdown]
# **Дослідження: вага 0.01 і -0.01 на мільйоні шарів.** Градієнт не лишається
# близьким до 1. Для $w=0.01$ множник блока 1.01, добуток
# $1.01^{10^6}=e^{9950}$ переповнює float і дає `inf`. Для $w=-0.01$ множник
# 0.99, добуток $e^{-10050}$ дає майже нуль: `2.4e-322` - це субнормальне
# число, далі вже було б 0. Звичайна мережа дає рівно 0.0.
#
# «Близький до identity» для одного блока - це відхилення $\varepsilon=0.01$.
# Добуток $(1+\varepsilon)^N\approx e^{N\varepsilon}$ накопичує його
# експоненційно. Стабільним він був би, лише якщо сума відхилень обмежена. Це
# видно з останніх двох рядків: при $\alpha=1/N$ сума дорівнює $0.01$, і
# градієнт $\approx e^{\pm 0.01}\approx 1.01$ та $0.99$. Тому мала поправка
# одного блока ще не гарантує стабільності на довільній глибині.

# %% [markdown]
# ### 4.1. Маленька нейромережа: linear → ReLU
#
# Тепер гілка - знайомі лінійний шар і ReLU, по одному нейрону на шар:
# $$F(x)=\operatorname{ReLU}(wx+b).$$
# Порівнюю звичайний блок $y=F(x)$ із залишковим $y=x+F(x)$. ReLU стоїть
# усередині гілки, тому не перекриває shortcut після суми. Для $wx+b>0$
# похідна гілки дорівнює $w$, інакше 0. У точці зламу беру 0, як PyTorch.
#
# Код нижче (`relu_depth_experiment`) наданий разом із завданням. Він зберігає
# активації й іде блоками назад із сигналом 1. Це експеримент до навчання:
# параметри не оновлюються, а кожен шар має власні `w` і `b`, які тут лише
# ініціалізовані однаково. `gradients[k]` - градієнт, що дійшов до входу блока
# `k`.

# %%
def relu_depth_experiment(x0, weights, biases, residual):
    """Повертає всі активації та градієнти виходу за ними."""
    if len(weights) != len(biases):
        raise ValueError("Кожному шару потрібні вага та bias")
    activations, branch_derivatives = [x0], []
    for w, b in zip(weights, biases):
        x = activations[-1]
        z = w * x + b
        branch = max(0.0, z)
        activations.append(x + branch if residual else branch)
        branch_derivatives.append(w if z > 0 else 0.0)
    gradients = [0.0] * len(activations)
    gradients[-1] = 1.0
    for k in reversed(range(len(weights))):
        local = branch_derivatives[k] + (1.0 if residual else 0.0)
        gradients[k] = gradients[k + 1] * local
    return activations, gradients


if __name__ == "__main__":
    print("Глибина | градієнт входу: plain | градієнт входу: residual")
    for depth in [1, 5, 10, 50, 100]:
        weights, biases = [0.01] * depth, [0.0] * depth
        _, plain = relu_depth_experiment(1.0, weights, biases, False)
        _, skip = relu_depth_experiment(1.0, weights, biases, True)
        print(f"{depth:7d} | {plain[0]:23.3e} | {skip[0]:.3e}")
        assert isclose(plain[0], 0.01 ** depth, rel_tol=1e-12)
        assert isclose(skip[0], 1.01 ** depth, rel_tol=1e-12)

    print("\nBackward через 10 блоків (від виходу до входу):")
    _, plain = relu_depth_experiment(1.0, [0.01] * 10, [0.0] * 10, False)
    _, skip = relu_depth_experiment(1.0, [0.01] * 10, [0.0] * 10, True)
    print("Активація | plain        | residual")
    for k in reversed(range(11)):
        print(f"x_{k:<8d} | {plain[k]:12.3e} | {skip[k]:.3e}")

    # Неактивна ReLU: гілка не передає градієнт, shortcut передає.
    _, plain = relu_depth_experiment(1.0, [0.01] * 10, [-2.0] * 10, False)
    _, skip = relu_depth_experiment(1.0, [0.01] * 10, [-2.0] * 10, True)
    assert plain[0] == 0.0 and skip[0] == 1.0
    print("\nНеактивні ReLU: plain =", plain[0], "; residual =", skip[0])

    # Перевірка ручного backward малими змінами входу, далеко від зламів.
    for residual in [False, True]:
        weights, biases = [0.2, 0.3, 0.4], [0.1, 0.1, 0.1]
        _, gradients = relu_depth_experiment(1.0, weights, biases, residual)
        eps = 1e-6
        plus, _ = relu_depth_experiment(1.0 + eps, weights, biases, residual)
        minus, _ = relu_depth_experiment(1.0 - eps, weights, biases, residual)
        assert isclose(gradients[0], (plus[-1] - minus[-1]) / (2 * eps), abs_tol=1e-8)


def plot_relu_experiment(weight=0.01, bias=0.0, depth=10, max_depth=100):
    """SVG із фактичних forward/backward-результатів; без plotting-залежностей."""
    from html import escape
    from math import ceil, floor, log10
    if depth < 1 or max_depth < 1:
        raise ValueError("Глибини мають бути додатними")
    colors = ["#2563eb", "#dc2626"]
    names = ["Без skip connection", "Зі skip connection"]
    states, gradients, depth_gradients = [], [], []
    depths = list(range(1, max_depth + 1))
    for residual in [False, True]:
        values, grads = relu_depth_experiment(1.0, [weight] * depth, [bias] * depth, residual)
        states.append(values)
        # Порядок backward: вихід, попередній шар, ..., вхід.
        gradients.append(list(reversed(grads)))
        depth_gradients.append([
            relu_depth_experiment(1.0, [weight] * n, [bias] * n, residual)[1][0]
            for n in depths
        ])
    panels = [
        (list(range(depth + 1)), states, "Forward: активації", "Номер шару (0 = вхід)", "|активація|"),
        (list(range(depth + 1)), gradients, "Backward: градієнт у кожному шарі", "Крок назад (0 = вихід)", "|градієнт|"),
        (depths, depth_gradients, "Глибина мережі та градієнт входу", "Кількість блоків", "|градієнт входу|"),
    ]
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="100%" viewBox="0 0 1200 455" role="img" aria-label="Порівняння активацій та градієнтів із skip connection і без нього">',
             '<rect width="1200" height="455" fill="white"/>',
             '<g font-family="Arial, sans-serif" fill="#172033">']
    def text(x, y, label, size=12, color="#172033"):
        return f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}">{escape(label)}</text>'
    parts.append(text(24, 27, f"linear → ReLU: w={weight}, b={bias}; порівняння однакових початкових параметрів", 17))
    for index, (xs, series, title, xlabel, ylabel) in enumerate(panels):
        left, top, width, height = 76 + index * 400, 100, 300, 235
        logs = [[log10(max(abs(v), 1e-300)) for v in row] for row in series]
        low = floor(min(min(row) for row in logs))
        high = ceil(max(max(row) for row in logs))
        if high == low:
            high += 1
            low -= 1
        def px(x):
            return left + (x - xs[0]) / max(1, xs[-1] - xs[0]) * width
        def py(value):
            return top + height - (value - low) / (high - low) * height
        parts.append(text(left - 45, 63, title, 13))
        parts.append(text(left, 85, ylabel + " (log-шкала)", 12))
        for tick in range(5):
            value = low + (high - low) * tick / 4
            y = py(value)
            parts.append(f'<line x1="{left}" y1="{y}" x2="{left+width}" y2="{y}" stroke="#e2e8f0"/>')
            parts.append(text(left - 65, y + 4, f"10^{value:.2g}"))
            x = xs[0] + (xs[-1] - xs[0]) * tick / 4
            parts.append(text(px(x) - 8, top + height + 20, f"{x:g}"))
        for values, color in zip(logs, colors):
            points = " ".join(f"{px(x):.2f},{py(y):.2f}" for x, y in zip(xs, values))
            parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        parts.append(text(left, 380, xlabel, 13))
    for i, (name, color) in enumerate(zip(names, colors)):
        x = 270 + i * 350
        parts.append(f'<line x1="{x}" y1="412" x2="{x+30}" y2="412" stroke="{color}" stroke-width="3"/>')
        parts.append(text(x + 40, 417, name, 15))
    parts.append(text(24, 446, "Нулі показано на рівні 10^-300: логарифм нуля не визначений. Таблиці вище зберігають точні нулі.", 12))
    parts.append('</g></svg>')
    return "".join(parts)


if __name__ == "__main__":
    relu_plot = plot_relu_experiment(weight=0.01, bias=0.0, depth=10, max_depth=100)
    try:
        from IPython.display import SVG, display
        get_ipython  # визначено у Jupyter / VS Code notebook
    except (ImportError, NameError):
        from pathlib import Path
        Path("relu_gradients.svg").write_text(relu_plot, encoding="utf-8")
        print("Графіки збережено у relu_gradients.svg")
    else:
        display(SVG(data=relu_plot))

# %% [markdown]
# **Результат.** Для $w=0.01$, $b=0$ на 100 блоках звичайна мережа дає
# градієнт входу $10^{-200}$, а residual - 2.70 (це $1.01^{100}$). На графіку
# синя лінія (без shortcut) падає на 20 порядків за 10 блоків (і на 200 за 100), червона майже рівна.
# Якщо ReLU неактивна в усіх гілках (`b=-2`), звичайна мережа дає рівно 0, а
# residual - рівно 1: гілка нічого не передає, але shortcut лишається.
#
# Нижче для кількох пар $(w,b)$ я порівнюю градієнт входу на 10 і 100 блоках.

# %%
if __name__ == "__main__":
    print("   w      b  | 10 блоків: plain    residual | 100 блоків: plain   residual")
    for w, b in [(0.01, 0.0), (0.01, 0.5), (0.01, -2.0), (0.5, 0.0), (0.5, 0.3),
                 (0.5, -0.1), (1.0, -0.5), (-0.5, 0.0)]:
        cells = []
        for n in (10, 100):
            for residual in (False, True):
                cells.append(relu_depth_experiment(1.0, [w] * n, [b] * n, residual)[1][0])
        print(f"{w:5.2f} {b:6.2f} | {cells[0]:18.3e} {cells[1]:11.3e} | {cells[2]:17.3e} {cells[3]:11.3e}")

# %% [markdown]
# **Дослідження: вага 0.5 і різні bias.**
#
# - При $w=0.5$, $b=0$ residual-множник 1.5, і градієнт росте як $1.5^N$:
#   $58$ на 10 блоках і $4\cdot10^{17}$ на 100. Shortcut тут не лікує, а
#   спричиняє вибух. Звичайна мережа дає $0.5^N$.
# - Додатний bias ($b=0.3$) нічого не змінює в градієнті: поки $wx+b>0$,
#   похідна гілки дорівнює $w$ незалежно від $b$.
# - Від'ємний bias ($b=-0.1$) зупиняє звичайну мережу. Активація йде
#   $1\to0.4\to0.1\to0$: на третьому блоці $z=wx+b=-0.05<0$, ReLU видає 0,
#   далі $x=0$ і $z=b<0$ на всіх шарах. Градієнт стає точним нулем (`0.000e+00`). У
#   residual-мережі $x$ росте, тому $wx+b$ лишається додатним, і градієнт
#   ненульовий. Те саме для $w=1,\ b=-0.5$.
# - Сигнал перестає проходити в точці $wx+b\le0$: там гілка дає похідну 0.
#   Для $w=0.01$, $b=-2$ це так на всіх шарах, і живим лишається тільки
#   shortcut.
# - Висновок «градієнт ніколи не нульовий» був би хибним. У прикладі $w=-0.5$,
#   $b=0$ при $x>0$ гілка ReLU мертва, і residual дає 1 лише тому, що гілка
#   нічого не додає. А в лінійному випадку (розділ 4) похідна гілки $-1$
#   скасовує shortcut, і градієнт теж стає нулем.

# %% [markdown]
# ## Необов'язково: від ResNet до Neural ODE
#
# У ResNet кожен блок додає поправку: новий стан дорівнює старому плюс
# поправка. Якщо додавати блоки, зменшуючи кожну поправку, мережа проходить
# той самий «маршрут» дрібнішими кроками. Нехай гілка повертає поточне число
# $x$, а блок додає лише $x/N$:
#
# ```python
# for _ in range(N):
#     x = x + x / N
# ```
#
# При $N=1$ це один великий стрибок, при $N=100$ - сто малих. Результат
# наближається до певного числа, а послідовність малих змін схожа на неперервний
# рух. Neural ODE замінює список residual-блоків навчуваною мережею, яка задає
# швидкість зміни стану, а чисельний розв'язувач багато разів її викликає.
# Малі residual-оновлення - це кроки Ейлера такого розв'язувача. Це інший
# погляд на мережу, а не твердження, що довільний ResNet стає Neural ODE.
# Разом зі станом рахую градієнт входу: кожен блок множить його на $1+1/N$.

# %%
def small_residual_steps(x0, depth):
    x, gradient = x0, 1.0
    for _ in range(depth):
        x = x + x / depth
        gradient *= 1 + 1 / depth
    return x, gradient


if __name__ == "__main__":
    print("Кількість маленьких кроків | кінцевий стан | градієнт входу")
    for n in [1, 10, 100, 1000]:
        state, gradient = small_residual_steps(1.0, n)
        print(f"{n:25d} | {state:13.6f} | {gradient:.6f}")

# %% [markdown]
# Обидва числа наближаються до $e=2.71828\ldots$. Без масштабу $1/N$ стан і
# градієнт подвоювалися б на кожному кроці. Neural ODE не гарантує, що проблем
# з градієнтами не буде: у інших задачах навіть малі оновлення дають великі
# чи малі градієнти. Стаття: [Chen та ін., Neural Ordinary Differential
# Equations (2018)](https://arxiv.org/abs/1806.07366).

# %% [markdown]
# ## Необов'язково: перевірка backward у PyTorch
#
# Перевіряю, що autograd складає внески обох шляхів так само, як мій ручний
# backward. `detach()` у shortcut обірвав би градієнт, тому його не
# використовую. Без `torch` блок пропускається.

# %%
if __name__ == "__main__":
    try:
        import torch
    except ImportError:
        print("Додатковий розділ пропущено: встановіть torch для autograd.")
    else:
        x = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
        weights = torch.tensor([0.2, -0.3, 0.4], dtype=torch.float64, requires_grad=True)
        h = x
        for w in weights:
            h = h + 0.5 * (w * h)
        loss = 0.5 * (h - (-0.1)) ** 2
        loss.backward()
        expected_loss, dx, dw = network_loss_grad(0.7, [0.2, -0.3, 0.4], -0.1, True, 0.5)
        assert isclose(loss.item(), expected_loss, abs_tol=1e-12)
        assert isclose(x.grad.item(), dx, abs_tol=1e-12)
        assert all(isclose(a, b, abs_tol=1e-12) for a, b in zip(weights.grad.tolist(), dw))
        print("✓ autograd збігається з ручним backward")

# %% [markdown]
# **Формула backward residual-блока** (підсумок розділів 2-3): для
# $y=x+\alpha F(x)$ і $g=\partial\mathcal L/\partial y$
# $$\frac{\partial\mathcal L}{\partial x}=g\,(1+\alpha F'(x)),\qquad
# \frac{\partial\mathcal L}{\partial w}=g\,\alpha\,\frac{\partial F}{\partial w}.$$
# Для $F(x)=wx$ це $g(1+\alpha w)$ і $g\alpha x$, і саме це реалізує
# `block_backward`.

# %% [markdown]
# ## 5. Навіщо нормалізувати активації
#
# Після лінійних шарів і residual-додавань масштаб активацій змінюється.
# Великі значення можуть, наприклад, зробити attention-softmax дуже різким.
# Нормалізація тримає масштаб входу наступної підмережі і зазвичай полегшує
# оптимізацію, але не гарантує стабільності. Це обчислення всередині моделі,
# а не підготовка датасету.
#
# Для групи чисел $z_1,\ldots,z_m$:
# $$\mu=\frac1m\sum_i z_i,\quad v=\frac1m\sum_i(z_i-\mu)^2,\quad
# \hat z_i=\frac{z_i-\mu}{\sqrt{v+\epsilon}}.$$
# Дисперсію ділю на $m$, а не на $m-1$, бо нормалізую поточні активації, а не
# оцінюю параметр розподілу. $\epsilon>0$ стоїть під коренем і захищає від
# ділення на нуль: для сталої групи $v=0$, і всі $\hat z_i$ дорівнюють нулю.
# До навчуваного перетворення середнє дорівнює 0, а дисперсія $v/(v+\epsilon)$,
# тобто лише майже 1. Наприклад, для `[1, 3]`: середнє 2, дисперсія 1,
# вихід приблизно `[-1, 1]`.
#
# Усе залежить від того, які числа я об'єдную в одну групу.

# %% [markdown]
# ### 5.1. BatchNorm: одна ознака в різних прикладах
#
# [Ioffe та Szegedy, Batch Normalization (2015)](https://arxiv.org/abs/1502.03167),
# Algorithm 1. Для матриці `(batch, features)` BatchNorm рахує статистики
# кожного стовпця, тобто порівнює одну й ту саму ознаку між прикладами батчу.
# Для рядків `[1, 10]` і `[3, 14]` середні стовпців `[2, 12]`, дисперсії
# `[1, 4]`, а нормалізовані рядки близькі до `[-1, -1]` і `[1, 1]`.
#
# Потім застосовується $y_j=\gamma_j\hat x_j+\beta_j$. Вектори $\gamma$ і $\beta$
# навчаються, зазвичай стартують з 1 і 0, і дають оптимізатору змогу вибрати
# масштаб і зсув кожної ознаки. Самі середнє та дисперсія не навчаються.
#
# **Training:** беру статистики поточного батчу й накопичую running-оцінки,
# наприклад `running_mean = (1-momentum)*running_mean + momentum*batch_mean`.
# У PyTorch running variance оновлюється незміщеною оцінкою ($m-1$), хоча
# сам training-forward ділить на $m$. **Evaluation:** беру збережені оцінки,
# тож результат для прикладу не залежить від інших прикладів у батчі.
#
# `batch_norm_demo` наданий разом із завданням. Це не повний BatchNorm із
# накопиченням running-стану: статистики для evaluation передаються явно.

# %%
def batch_norm_demo(rows, gamma, beta, mean=None, variance=None, eps=1e-5):
    """Непорожня прямокутна матриця; mean/variance задаються лише разом."""
    if (mean is None) != (variance is None):
        raise ValueError("Задайте обидві статистики")
    if mean is None:
        mean = [sum(column) / len(rows) for column in zip(*rows)]
        variance = [sum((row[j] - mean[j]) ** 2 for row in rows) / len(rows)
                    for j in range(len(mean))]
    return [[gamma[j] * (value - mean[j]) / (variance[j] + eps) ** 0.5 + beta[j]
             for j, value in enumerate(row)] for row in rows]


if __name__ == "__main__":
    batch_a = [[1.0, 10.0], [3.0, 14.0]]
    batch_b = [[1.0, 10.0], [0.0, 8.0]]
    for name, batch in [("A", batch_a), ("B", batch_b)]:
        train = batch_norm_demo(batch, [1, 1], [0, 0])
        evaluation = batch_norm_demo(batch, [1, 1], [0, 0], [2, 12], [1, 4])
        print(name, "перший рядок: train", train[0], "eval", evaluation[0])
    assert batch_norm_demo(batch_a, [1, 1], [0, 0])[0] != batch_norm_demo(batch_b, [1, 1], [0, 0])[0]
    assert batch_norm_demo(batch_a, [1, 1], [0, 0], [2, 12], [1, 4])[0] == batch_norm_demo(batch_b, [1, 1], [0, 0], [2, 12], [1, 4])[0]

# %% [markdown]
# **Що показав експеримент.** Перший рядок `[1, 10]` однаковий у батчах A і B,
# але в train BatchNorm дає йому різний результат: приблизно `[-1, -1]` у A і
# `[1, 1]` у B, бо сусід змінив середнє й дисперсію стовпців. В
# evaluation зі збереженими статистиками обидва результати збігаються. Тому
# BatchNorm у train залежить від складу батчу, а в eval - ні.
#
# BatchNorm добре працює в згорткових мережах, де статистика каналу збирається
# ще й по просторових позиціях. Малі батчі дають шумні оцінки, а padding
# спотворює статистики. У Transformer нормалізують поточний прихований вектор
# кожної позиції окремо, тобто LayerNorm.

# %% [markdown]
# ## 6. LayerNorm: нормалізація поточного прихованого стану
#
# [Ba, Kiros, Hinton, Layer Normalization (2016)](https://arxiv.org/abs/1607.06450).
# LayerNorm отримує поточні приховані стани. Це вже не початкові embedding-и:
# після attention стан позиції містить інформацію з інших позицій.
#
# **Що нормалізую.** Беру один прихований вектор, наприклад `[1, 3, 5, 7]`,
# рахую середнє й дисперсію його чотирьох компонент і нормалізую їх. Для
# наступної позиції все повторюється з її вектором. Різні позиції й різні
# приклади батчу не змішуються. Статистики щоразу рахуються заново, це не
# властивість токена.
#
# **Де стоїть.** Це визначає архітектура:
#
# - pre-norm: `стан → LayerNorm → Attention або FFN → residual-додавання`;
# - post-norm: `стан → Attention або FFN → residual-додавання → LayerNorm`.
#
# Для тензора `(batch, tokens, d_model)`, де $b$ - приклад, $t$ - позиція,
# $j$ - компонента:
# $$y_{b,t,j}=\gamma_j\frac{x_{b,t,j}-\mu_{b,t}}{\sqrt{v_{b,t}+\epsilon}}+\beta_j.$$
# $\gamma$ і $\beta$ мають довжину `d_model`, спільні для всіх токенів і
# прикладів шару, всього `2*d_model` параметрів. Два LayerNorm у блоці мають
# окремі параметри. На відміну від BatchNorm, running-оцінок немає: формула
# однакова в train і в eval, і працює навіть для batch size 1. Це не
# нормалізація довжини вектора до 1.

# %%
def layer_norm(x, gamma, beta, eps=1e-5):
    """Нормалізація одного непорожнього вектора."""
    if not x or len(gamma) != len(x) or len(beta) != len(x):
        raise ValueError("x, gamma і beta мають бути непорожніми й однакової довжини")
    if eps <= 0:
        raise ValueError("eps має бути додатним")
    mean = sum(x) / len(x)
    variance = sum((v - mean) ** 2 for v in x) / len(x)
    scale = (variance + eps) ** 0.5
    return [g * (v - mean) / scale + b for v, g, b in zip(x, gamma, beta)]


def layer_norm_tokens(tokens, gamma, beta, eps=1e-5):
    """Матриця (tokens, d_model); порожня послідовність повертає []."""
    return [layer_norm(token, gamma, beta, eps) for token in tokens]


def test_layer_norm():
    result = layer_norm([1.0, 3.0], [1.0, 1.0], [0.0, 0.0])
    expected = 1 / (1 + 1e-5) ** 0.5
    assert isclose(result[0], -expected) and isclose(result[1], expected)
    assert layer_norm([7.0, 7.0], [2, 3], [4, 5]) == [4.0, 5.0]
    assert layer_norm([9.0], [2], [3]) == [3.0]
    affine = layer_norm([1.0, 3.0], [2, 3], [4, 5])
    assert isclose(affine[0], 4 - 2 * expected)
    assert isclose(affine[1], 5 + 3 * expected)
    # Зсув усіх ознак токена зникає при центруванні.
    shifted = layer_norm([101.0, 103.0], [1, 1], [0, 0])
    assert all(isclose(a, b) for a, b in zip(result, shifted))
    for x, gamma, beta, eps in [([], [], [], 1e-5), ([1], [1, 2], [0], 1e-5),
                                ([1], [1], [], 1e-5), ([1], [1], [0], 0)]:
        try:
            layer_norm(x, gamma, beta, eps)
        except ValueError:
            pass
        else:
            raise AssertionError("Перевірте форми та epsilon")
    tokens = [[1.0, 10.0], [3.0, 14.0]]
    before = [row[:] for row in tokens]
    normalized = layer_norm_tokens(tokens, [1, 1], [0, 0])
    assert tokens == before
    assert layer_norm_tokens([], [1, 1], [0, 0]) == []
    changed = layer_norm_tokens([tokens[0], [1000.0, -20.0]], [1, 1], [0, 0])
    assert normalized[0] == changed[0]  # сусідній токен не впливає
    assert all(isclose(sum(row), 0.0, abs_tol=1e-12) for row in normalized)
    assert normalized[0][1] > 0  # BN першого прикладу мав би обидва значення < 0


if __name__ == "__main__":
    test_layer_norm()
    print("✓ LayerNorm: форми, статистики та незалежність токенів")
    print("BatchNorm:", batch_norm_demo([[1, 10], [3, 14]], [1, 1], [0, 0]))
    print("LayerNorm:", layer_norm_tokens([[1, 10], [3, 14]], [1, 1], [0, 0]))

# %% [markdown]
# **BatchNorm і LayerNorm на одній матриці** `[[1, 10], [3, 14]]`. BatchNorm
# нормалізує стовпці, тому кожна ознака порівнюється між прикладами і
# виходить `[[-1, -1], [1, 1]]`. LayerNorm нормалізує рядки: обидва токени
# перетворюються на `[-1, 1]`, і різниця масштабів між ними зникає, але це
# вже не залежить від сусіда.
#
# | Метод | Група для статистик | Навчувані параметри | Evaluation |
# |---|---|---|---|
# | BatchNorm `(B, D)` | стовпець: B прикладів | $2D$ ($\gamma$, $\beta$) | збережені running-оцінки |
# | LayerNorm `(B, T, D)` | $D$ компонент одного стану | $2D$ ($\gamma$, $\beta$) | статистики поточного стану |
#
# Параметри $\gamma$, $\beta$ - це окремий affine-крок
# $y=\gamma\hat x+\beta$, у PyTorch він увімкнений за замовчуванням і
# вимикається через `affine=False` у `BatchNorm1d` та
# `elementwise_affine=False` у `LayerNorm`. Running mean і variance в
# BatchNorm - збережений стан, а не параметри: їх оновлюють зі статистик
# батчів, а не градієнтним спуском. Два норм-шари не ділять $\gamma$ і $\beta$.

# %%
if __name__ == "__main__":
    # Роль epsilon: стала група має дисперсію 0.
    print("Стала ознака [5, 5]: LayerNorm", layer_norm([5.0, 5.0], [1, 1], [0, 0]))
    try:
        layer_norm([5.0, 5.0], [1, 1], [0, 0], eps=0)
    except ValueError as error:
        print("з eps=0 функція відмовляє:", error)
    # Роль gamma і beta: LayerNorm [1, 3] після affine.
    print("gamma=[2,2], beta=[1,1]:", layer_norm([1.0, 3.0], [2, 2], [1, 1]))

    # Padding: LayerNorm першого токена не змінюється, а attention - так.
    from math import exp

    def attention_weights(query, keys):
        scores = [sum(a * b for a, b in zip(query, key)) for key in keys]
        weights = [exp(s) for s in scores]
        return [w / sum(weights) for w in weights]

    sequence = [[0.5, 1.0, 0.0], [1.0, 0.0, 0.5]]
    padded = sequence + [[0.0, 0.0, 0.0]]
    gamma3, beta3 = [1.0] * 3, [0.0] * 3
    assert layer_norm_tokens(sequence, gamma3, beta3)[0] == layer_norm_tokens(padded, gamma3, beta3)[0]
    print("\nLayerNorm першого токена однаковий із padding і без")
    print("ваги attention без padding:", [round(w, 3) for w in attention_weights(sequence[0], sequence)])
    print("ваги attention з padding  :", [round(w, 3) for w in attention_weights(sequence[0], padded)])

# %% [markdown]
# **Відповіді.**
#
# - **Роль $\epsilon$.** Для сталого вектора $v=0$, і без $\epsilon$ вийшло б
#   ділення на нуль. З $\epsilon$ стала група дає нулі (`[5, 5]` → `[0, 0]`), а
#   `eps=0` моя функція відхиляє. Він стоїть під коренем, і чим менша
#   дисперсія, тим сильніше впливає на масштаб.
# - **Роль $\gamma$ і $\beta$.** Нормалізація жорстко задає середнє 0 і
#   дисперсію ~1. $\gamma$ і $\beta$ дають мережі вибрати інший масштаб і
#   зсув: `[-1, 1]` при $\gamma=2$, $\beta=1$ стає `[-1, 3]`.
# - **Чи зміниться LayerNorm першого токена, якщо додати padding?** Ні. Він
#   рахується з одного вектора, а padding - це інші позиції (`assert` у
#   комірці вище).
# - **Чи вплине padding на attention без маски?** Так. Ключ padding теж
#   отримує вагу в softmax: у моєму прикладі ваги `[0.679, 0.321]` стали
#   `[0.569, 0.269, 0.163]`, тобто 16% уваги пішло на padding.
# - **Чому нормалізація не замінює маску.** LayerNorm працює всередині одного
#   вектора й нічого не знає про інші позиції. Щоб виключити padding з
#   softmax, його scores треба закрити маскою перед нормалізацією ваг.

# %% [markdown]
# ### 6.1. RMSNorm: масштаб без центрування
#
# RMSNorm не віднімає середнє і ділить на корінь із середнього квадрата:
# $$q=\frac1d\sum_{j=1}^d x_j^2,\qquad
# y_j=\gamma_j\frac{x_j}{\sqrt{q+\epsilon}}.$$
# RMS - root mean square. Це не дисперсія: $q=v+\mu^2$. Замінити дисперсію на
# середній квадрат і лишити віднімання середнього - не RMSNorm. Параметр
# лише $\gamma$ (спочатку 1), без $\beta$: $d_{model}$ параметрів. Running-
# статистик немає, формула однакова в train і eval.
#
# Головна перевага - простіші обчислення (немає центрування), а не гарантовано
# краща якість. Автори ([Zhang і Sennrich, 2019](https://arxiv.org/abs/1910.07467))
# отримали якість, порівнянну з LayerNorm. RMSNorm використовують у мовному
# backbone Gemma 3 та в Qwen3. Це не значить, що заміна поліпшить кожну модель.
#
# Для `[1, 3]`: $q=5$, RMSNorm дає приблизно `[0.447, 1.342]`, а LayerNorm -
# `[-1, 1]`. Для `[7, 7]` LayerNorm дає нулі, RMSNorm - близько `[1, 1]`.
# Тому RMSNorm не центрує вектор. Додавання сталої до всіх координат змінює
# результат, а додатне масштабування $cx$ майже не змінює (точно - лише при
# $\epsilon\to0$).

# %%
def rms_norm(x, gamma, eps=1e-5):
    """Нормалізація одного вектора за середнім квадратом, без beta."""
    if not x or len(gamma) != len(x):
        raise ValueError("x і gamma мають бути непорожніми й однакової довжини")
    if eps <= 0:
        raise ValueError("eps має бути додатним")
    mean_square = sum(v * v for v in x) / len(x)
    scale = (mean_square + eps) ** 0.5
    return [g * v / scale for v, g in zip(x, gamma)]


def rms_norm_tokens(tokens, gamma, eps=1e-5):
    """Матриця (positions, d_model); порожня послідовність повертає []."""
    return [rms_norm(token, gamma, eps) for token in tokens]


def test_rms_norm():
    result = rms_norm([1.0, 3.0], [1, 1])
    denominator = (5 + 1e-5) ** .5
    assert len(result) == 2
    assert isclose(result[0], 1 / denominator)
    assert isclose(result[1], 3 / denominator)
    assert isclose(sum(v * v for v in result) / 2, 5 / (5 + 1e-5))
    assert sum(result) > 0  # RMSNorm не центрує вектор
    assert rms_norm([0.0, 0.0], [2, 3]) == [0.0, 0.0]
    assert isclose(rms_norm([7.0], [2])[0], 14 / (49 + 1e-5) ** .5)
    scaled = rms_norm([1.0, 3.0], [2, -3])
    assert isclose(scaled[0], 2 * result[0])
    assert isclose(scaled[1], -3 * result[1])
    shifted = rms_norm([11.0, 13.0], [1, 1])
    assert not isclose(result[0], shifted[0])
    # При нульовому середньому q=v: без beta обидві формули збігаються.
    centered = [-2.0, 2.0]
    assert rms_norm(centered, [1, 1]) == layer_norm(centered, [1, 1], [0, 0])
    for x, gamma, eps in [([], [], 1e-5), ([1], [], 1e-5), ([1], [1], 0),
                          ([1], [1], -1)]:
        try:
            rms_norm(x, gamma, eps)
        except ValueError:
            pass
        else:
            raise AssertionError("Перевірте форми та epsilon")
    tokens, gamma = [[1.0, 3.0], [7.0, 7.0]], [1.0, 2.0]
    before = [row[:] for row in tokens]
    normalized = rms_norm_tokens(tokens, gamma)
    assert normalized == [rms_norm(row, gamma) for row in tokens]
    assert normalized[0] == rms_norm_tokens([tokens[0], [-100.0, 20.0]], gamma)[0]
    assert tokens == before and gamma == [1.0, 2.0]
    assert rms_norm_tokens([], gamma) == []


if __name__ == "__main__":
    test_rms_norm()
    for x in [[1, 3], [7, 7], [-2, 2], [11, 13]]:
        print("x:", x, "LN:", layer_norm(x, [1, 1], [0, 0]),
              "RMS:", rms_norm(x, [1, 1]))
    print("✓ RMSNorm і порівняння з LayerNorm")

# %%
if __name__ == "__main__":
    print("[5, 5]      LN:", layer_norm([5.0, 5.0], [1, 1], [0, 0]),
          " RMS:", rms_norm([5.0, 5.0], [1, 1]))
    print("[105, 105]  LN:", layer_norm([105.0, 105.0], [1, 1], [0, 0]),
          " RMS:", rms_norm([105.0, 105.0], [1, 1]))
    print("[1, 3]      LN:", layer_norm([1.0, 3.0], [1, 1], [0, 0]),
          " RMS:", rms_norm([1.0, 3.0], [1, 1]))
    print("[101, 103]  LN:", layer_norm([101.0, 103.0], [1, 1], [0, 0]),
          " RMS:", rms_norm([101.0, 103.0], [1, 1]))
    y = rms_norm([1.0, 3.0, -2.0, 5.0], [1, 1, 1, 1])
    print("RMS виходу:", (sum(v * v for v in y) / 4) ** .5,
          " довжина виходу:", sum(v * v for v in y) ** .5)

# %% [markdown]
# **Відповіді на питання про `[5, 5]`.**
#
# - **Виходи.** LayerNorm: `[0, 0]`, бо вектор сталий і після центрування
#   лишаються нулі. RMSNorm: `[1, 1]` (точніше `0.9999998`), бо $q=25$ і
#   $5/\sqrt{25}=1$. Вони різні, бо RMSNorm не віднімає середнє.
# - **Додати 100 до кожної координати.** Для `[5, 5]` → `[105, 105]` нічого
#   не змінюється: LN знову нулі, RMS знову `[1, 1]`. Різницю видно на
#   несталому векторі: LayerNorm `[1, 3]` та `[101, 103]` дають однаково
#   `[-1, 1]`, зсув зник. RMSNorm дає `[0.447, 1.342]` і `[0.990, 1.010]`:
#   велика стала сховала різницю між координатами, бо в знаменнику вона
#   домінує.
# - **Чи означає RMS=1, що евклідова довжина дорівнює 1?** Ні. RMS - це
#   $\sqrt{\frac1d\sum y_j^2}=1$, тобто $\sum y_j^2=d$ і довжина
#   $\sqrt d$. Для $d=4$ вона 2, як видно в останньому рядку.

# %% [markdown]
# ### 6.2. Перевірка з PyTorch
#
# Порівнюю свої реалізації з `nn.LayerNorm`, `nn.RMSNorm` і `nn.BatchNorm1d` на
# тих самих числах. `eps` задаю явно. Для BatchNorm у режимі train беру
# дисперсію з дільником $m$, а в eval підставляю ті самі running-оцінки, що й у
# демо.

# %%
if __name__ == "__main__":
    try:
        import torch
    except ImportError:
        print("Перевірку пропущено: встановіть torch.")
    else:
        double = torch.float64
        tokens = [[1.0, 3.0, -2.0, 5.0], [7.0, 7.0, 7.0, 7.0], [0.5, -1.5, 2.0, 0.0]]
        gamma, beta = [1.0, 2.0, 0.5, 3.0], [0.0, 1.0, -1.0, 0.5]
        x = torch.tensor(tokens, dtype=double)

        layer = torch.nn.LayerNorm(4, eps=1e-5, dtype=double)
        rms = torch.nn.RMSNorm(4, eps=1e-5, dtype=double)
        with torch.no_grad():
            layer.weight.copy_(torch.tensor(gamma, dtype=double))
            layer.bias.copy_(torch.tensor(beta, dtype=double))
            rms.weight.copy_(torch.tensor(gamma, dtype=double))
        torch.testing.assert_close(layer(x), torch.tensor(layer_norm_tokens(tokens, gamma, beta), dtype=double))
        torch.testing.assert_close(rms(x), torch.tensor(rms_norm_tokens(tokens, gamma), dtype=double))

        batch = [[1.0, 10.0], [3.0, 14.0]]
        bn = torch.nn.BatchNorm1d(2, eps=1e-5, dtype=double)
        bn.train()
        torch.testing.assert_close(bn(torch.tensor(batch, dtype=double)),
                                   torch.tensor(batch_norm_demo(batch, [1, 1], [0, 0]), dtype=double))
        bn.eval()
        bn.running_mean = torch.tensor([2.0, 12.0], dtype=double)
        bn.running_var = torch.tensor([1.0, 4.0], dtype=double)
        torch.testing.assert_close(bn(torch.tensor(batch, dtype=double)),
                                   torch.tensor(batch_norm_demo(batch, [1, 1], [0, 0], [2, 12], [1, 4]), dtype=double))
        print("✓ LayerNorm, RMSNorm і BatchNorm збігаються з PyTorch")

# %% [markdown]
# ## 7. Місток до Transformer encoder
#
# Encoder має дві залишкові гілки: self-attention змішує інформацію токенів,
# а feed-forward (FFN) перетворює ознаки кожного токена окремо. У pre-norm
# варіанті
# $$h=x+\operatorname{Attention}(\operatorname{LN}_1(x)),\qquad
# y=h+\operatorname{FFN}(\operatorname{LN}_2(h)).$$
# Shortcut обходить і підмережу, і LayerNorm. У початковому Transformer
# ([Vaswani та ін., 2017](https://arxiv.org/abs/1706.03762)) був post-norm:
# $h=\operatorname{LN}(x+F(x))$. Там градієнт має пройти ще й через LayerNorm
# після додавання, тож тотожний шлях уже не проходить блок без змін.
#
# ![Дві residual-гілки pre-norm encoder](figures/encoder_branches.svg)
#
# Реалізую каркас для одного вектора через передані функції. Справжні
# підмережі для послідовності з'являться на наступній лабораторній, а
# тестові тут перевіряють лише порядок викликів.

# %%
def encoder_residuals(x, attention, ffn, norm1, norm2):
    """Pre-norm блок для одного вектора: дві residual-гілки."""
    h = residual_add(x, attention(norm1(x)))
    return residual_add(h, ffn(norm2(h)))


def test_encoder_residuals():
    calls = []
    def norm1(x):
        calls.append(("norm1", x[:]))
        return [v * 2 for v in x]
    def attention(x):
        calls.append(("attention", x[:]))
        return [1.0, -1.0]
    def norm2(x):
        calls.append(("norm2", x[:]))
        return [v * 3 for v in x]
    def ffn(x):
        calls.append(("ffn", x[:]))
        return [v * 0.5 for v in x]
    x = [1.0, 2.0]
    assert encoder_residuals(x, attention, ffn, norm1, norm2) == [5.0, 2.5]
    assert calls == [("norm1", [1.0, 2.0]), ("attention", [2.0, 4.0]),
                     ("norm2", [2.0, 1.0]), ("ffn", [6.0, 3.0])]
    assert x == [1.0, 2.0]


if __name__ == "__main__":
    test_encoder_residuals()
    print("✓ дві residual-гілки encoder")
    # Каркас приймає довільні norm-функції, зокрема RMSNorm.
    norm = lambda x: rms_norm(x, [1, 1])
    zero = lambda x: [0.0, 0.0]
    assert encoder_residuals([1.0, 3.0], zero, zero, norm, norm) == [1.0, 3.0]

# %% [markdown]
# Порядок у тесті: `norm1 → attention → add → norm2 → ffn → add`. Для
# `x=[1, 2]` це $h=[2, 1]$ і $y=[5, 2.5]$. Якщо обидві гілки нульові, вихід
# дорівнює входу, навіть із `rms_norm` замість LayerNorm: нормалізація стоїть
# на гілці, а не на shortcut.

# %% [markdown]
# ## 8. Dropout: випадкове вимкнення активацій
#
# Мережа може запам'ятати навчальні приклади і помилятися на нових
# (overfitting). Dropout під час навчання додає шум: випадково обнуляє окремі
# активації, і мережа не може спиратися на фіксований набір ознак. Забагато
# шуму заважає навчанню, а покращення не гарантоване. Dropout не рахує ні
# середнього, ні дисперсії.
#
# Для кожної координати незалежно $m_i\sim\mathrm{Bernoulli}(1-p)$:
# $$y_i=\frac{m_i x_i}{1-p}\ \text{(training)},\qquad y_i=x_i\ \text{(evaluation)}.$$
# Це inverted dropout: масштаб $1/(1-p)$ ставлю в training, щоб в evaluation
# нічого не вимикати й не домножувати. Наприклад, `p=0.5` і маска
# `[1,0,1,0]` перетворюють `[1,2,3,4]` на `[2,0,6,0]`. Масштаб зберігає
# $\mathbb E[y_i\mid x_i]=x_i$, але не кожен окремий вихід і не дисперсію:
# для фіксованого $x_i$ вона дорівнює $x_i^2p/(1-p)$.
#
# `rng.random()` викликаю один раз на елемент, значення менше за `p`
# означає вимкнення. Генератор передається ззовні, тому експерименти можна
# відтворити. $0\le p<1$ перевіряю завжди, навіть в evaluation. Для
# evaluation або `p=0` повертаю копію й не чіпаю генератор.

# %%
def dropout(x, p, training, rng):
    """Inverted dropout для списку; rng.random() - один виклик на елемент."""
    if not 0 <= p < 1:
        raise ValueError("p має бути в межах [0, 1)")
    if not training or p == 0:
        return x[:]
    return [0.0 if rng.random() < p else v / (1 - p) for v in x]


def test_dropout():
    from random import Random
    class FixedRandom:
        def __init__(self, values):
            self.values = iter(values)
        def random(self):
            return next(self.values)
    x = [1.0, 2.0, 3.0, 4.0]
    result = dropout(x, 0.5, True, FixedRandom([0.9, 0.1, 0.8, 0.2]))
    assert result == [2.0, 0.0, 6.0, 0.0]
    assert x == [1.0, 2.0, 3.0, 4.0]
    for p, training in [(0.5, False), (0.0, True)]:
        result = dropout(x, p, training, FixedRandom([]))
        assert result == x and result is not x
    assert dropout([], 0.5, True, FixedRandom([])) == []
    # Однаковий seed відтворює маску, не фіксує її на весь процес навчання.
    assert dropout(x, .3, True, Random(42)) == dropout(x, .3, True, Random(42))
    # Рівноймовірні маски одного елемента при p=.5: точне середнє.
    off = dropout([3.0], .5, True, FixedRandom([.1]))[0]
    on = dropout([3.0], .5, True, FixedRandom([.9]))[0]
    assert (off + on) / 2 == 3.0
    assert dropout([2.0], .25, True, FixedRandom([.25])) == [2.0 / .75]
    for p in [-0.1, 1.0, 2.0]:
        try:
            dropout(x, p, False, FixedRandom([]))
        except ValueError:
            pass
        else:
            raise AssertionError("Некоректна ймовірність")


if __name__ == "__main__":
    from random import Random
    test_dropout()
    rng = Random(7)  # створюю ОДИН раз, поза training-циклом
    for step in range(3):
        print("train", step, dropout([1, 2, 3, 4], .5, True, rng))
    print("eval", dropout([1, 2, 3, 4], .5, False, rng))
    print("✓ inverted dropout")

# %% [markdown]
# **Backward.** Для маски, яка була у forward,
# $$\frac{\partial\mathcal L}{\partial x_i}=\frac{\partial\mathcal L}{\partial y_i}\cdot\frac{m_i}{1-p}.$$
# Вимкнена координата не передає градієнт, залишена передає його,
# помножений на $1/(1-p)$. Маску для backward не можна згенерувати заново:
# потрібна та сама, що була у forward. Нижче я перевіряю формулу чисельно,
# повторивши ті самі випадкові числа.

# %%
if __name__ == "__main__":
    class Replay:
        def __init__(self, values):
            self.values = iter(values)
        def random(self):
            return next(self.values)

    p, x, c = 0.5, [1.0, 2.0, 3.0, 4.0], [0.3, 1.0, -2.0, 0.5]
    draws = [0.9, 0.1, 0.8, 0.2]
    mask = [0 if r < p else 1 for r in draws]

    def loss(values):  # L = sum(c_i * y_i)
        y = dropout(values, p, True, Replay(draws))
        return sum(ci * yi for ci, yi in zip(c, y))

    analytic = [ci * mi / (1 - p) for ci, mi in zip(c, mask)]
    eps = 1e-6
    numeric = [(loss(x[:i] + [x[i] + eps] + x[i + 1:]) - loss(x[:i] + [x[i] - eps] + x[i + 1:])) / (2 * eps)
               for i in range(4)]
    assert all(isclose(a, b, abs_tol=1e-8) for a, b in zip(analytic, numeric))
    print("маска:", mask)
    print("dL/dx за формулою:", analytic)
    print("dL/dx чисельно   :", [round(v, 6) for v in numeric])

# %% [markdown]
# **Дослідження: усереднення 10000 викликів для `[1, 2, 3, 4]`.** Одного
# генератора на весь цикл, seed не скидаю. Порівнюю середнє й стандартне
# відхилення кожної координати для трьох `p` з теоретичним відхиленням
# $x_i\sqrt{p/(1-p)}$.

# %%
if __name__ == "__main__":
    from random import Random
    from statistics import pstdev
    x = [1.0, 2.0, 3.0, 4.0]
    for p in (0.1, 0.5, 0.9):
        rng = Random(7)
        samples = [dropout(x, p, True, rng) for _ in range(10000)]
        means = [sum(s[i] for s in samples) / len(samples) for i in range(4)]
        stds = [pstdev([s[i] for s in samples]) for i in range(4)]
        theory = [v * (p / (1 - p)) ** 0.5 for v in x]
        print(f"p={p}: середнє {[round(m, 3) for m in means]}")
        print(f"      std     {[round(s, 3) for s in stds]}   теорія {[round(t, 3) for t in theory]}")

# %% [markdown]
# **Висновки з експерименту.**
#
# - Так, середнє кожної координати наближається до входу: при `p=0.5` вийшло
#   `[1.013, 1.977, 2.992, 4.017]`, відхилення порядку $\sigma/\sqrt{10000}$.
#   Окремий вихід при цьому дуже відрізняється від входу (`0` або $2x$).
# - Розкид росте з `p`. Стандартне відхилення збігається з теорією
#   $x_i\sqrt{p/(1-p)}$: для `x=4` це 1.333 при `p=.1`, 4 при `p=.5` і 12 при
#   `p=.9`. При `p=.9` середнє вже помітно шумить (`4.152` замість 4):
#   зберігається лише математичне сподівання, а не точність кожного виходу.
# - Тому великий `p` заважає навчанню, і `p=0` залишається допустимим. Якість
#   на нових даних такі приклади не доводять: це потрібно перевіряти на
#   відкладеній вибірці.

# %% [markdown]
# ## 9. LayerNorm і Dropout у залишкових гілках encoder
#
# Тепер каркас з розділу 7 отримує Dropout:
# $$h=x+\mathrm{Dropout}(\mathrm{Attention}(\mathrm{LN}_1(x))),$$
# $$y=h+\mathrm{Dropout}(\mathrm{FFN}(\mathrm{LN}_2(h))).$$
# Обидві гілки повертають `d_model` ознак. FFN - це `linear → GELU → linear`
# з розмірами `d_model → d_ff → d_model`, ті самі ваги для кожного токена.
# Dropout діє на вихід гілки **перед** residual-додаванням, тому shortcut
# лишається відкритим: навіть якщо гілку вимкнено повністю, вхід проходить
# далі. Можливі й інші місця: attention-ваги після softmax, embedding-вхід і
# середина FFN. Генератор спільний, але кожен виклик `dropout` бере нові числа.

# %%
def encoder_with_dropout(x, attention, ffn, norm1, norm2, p, training, rng):
    """Pre-norm блок із dropout на виході кожної гілки."""
    h = residual_add(x, dropout(attention(norm1(x)), p, training, rng))
    return residual_add(h, dropout(ffn(norm2(h)), p, training, rng))


def test_encoder_with_dropout():
    from random import Random
    norm = lambda x: layer_norm(x, [1, 1], [0, 0])
    attention = lambda x: [2.0, 4.0]
    ffn = lambda x: [6.0, 8.0]
    x = [1.0, 3.0]
    expected = encoder_residuals(x, attention, ffn, norm, norm)
    assert encoder_with_dropout(x, attention, ffn, norm, norm, .5, False, Random(1)) == expected
    class FixedRandom:
        def __init__(self):
            self.values = iter([.9, .1, .1, .9])
        def random(self):
            return next(self.values)
    assert encoder_with_dropout(x, attention, ffn, norm, norm, .5, True, FixedRandom()) == [5.0, 19.0]
    zero = lambda x: [0.0, 0.0]
    assert encoder_with_dropout(x, zero, zero, norm, norm, .5, True, Random(2)) == x
    assert x == [1.0, 3.0]


if __name__ == "__main__":
    test_encoder_with_dropout()
    print("✓ pre-norm + dropout + residual")

# %% [markdown]
# У тесті з фіксованими числами `[.9, .1, .1, .9]` перша гілка дає
# `[2, 4] → [4, 0]`, і $h=[5, 3]$. Друга гілка `[6, 8] → [0, 16]`, і
# $y=[5, 19]$. Вимкнений елемент повертає на вихід лише shortcut. Нижче я
# перевіряю, що усереднення багатьох training-виходів дорівнює виходу в eval.

# %%
if __name__ == "__main__":
    from random import Random
    norm = lambda x: layer_norm(x, [1, 1], [0, 0])
    attention = lambda x: [2.0, 4.0]
    ffn = lambda x: [6.0, 8.0]
    x = [1.0, 3.0]
    rng = Random(11)
    runs = [encoder_with_dropout(x, attention, ffn, norm, norm, .5, True, rng) for _ in range(10000)]
    mean = [sum(r[i] for r in runs) / len(runs) for i in range(2)]
    print("eval          :", encoder_with_dropout(x, attention, ffn, norm, norm, .5, False, rng))
    print("середнє train :", [round(v, 3) for v in mean])

# %% [markdown]
# Середнє training-виходів близьке до eval-виходу `[9, 15]`. Тут гілки
# сталі, тому вираз лінійний за маскою, і збіг очікуваний. У справжній
# нелінійній мережі це лише наближення.
#
# У PyTorch відповідники - `nn.LayerNorm(d_model)` і `nn.Dropout(p)`.
# `model.train()` вмикає training-поведінку Dropout і BatchNorm,
# `model.eval()` перемикає на eval, LayerNorm однаковий в обох режимах.
# `torch.no_grad()` лише вимикає запис графа й **не перемикає Dropout у
# evaluation**, тому для inference потрібні обидва. В оригінальному Transformer
# базове `p=0.1`.
#
# Джерела: [Dropout, Srivastava та ін.](https://jmlr.org/papers/v15/srivastava14a.html),
# [BatchNorm](https://arxiv.org/abs/1502.03167),
# [LayerNorm](https://arxiv.org/abs/1607.06450),
# [RMSNorm](https://arxiv.org/abs/1910.07467),
# [Identity Mappings in Deep Residual Networks](https://arxiv.org/abs/1603.05027).

# %% [markdown]
# ## Що здати: де що лежить
#
# | № | Що | Де |
# |---|---|---|
# | 1 | реалізації й перевірки | усі розділи, тести виконуються в самих комірках |
# | 2 | таблиця градієнтів за глибиною, зникнення й вибух, $F'(x)=-1$ | розділ 4 |
# | 3 | ReLU-експеримент з shortcut і без | розділ 4.1 |
# | 4 | формула backward і схема двох гілок | кінець розділу 4.1 та розділ 7 |
# | 5 | осі BatchNorm і LayerNorm, train/eval, $\epsilon$, $\gamma/\beta$ | розділи 5-6 |
# | 6 | Dropout, усереднення масок, формула backward | розділ 8 |
# | 7 | encoder із LayerNorm і Dropout, місце dropout | розділ 9 |
# | 8 | RMSNorm і порівняння з LayerNorm | розділ 6.1 |
#
# ## Висновок
#
# Residual-зв'язок переписує множник блока з $F'$ на $1+\alpha F'$, тому
# градієнт не зникає так швидко. Але добуток множників лишається добутком:
# при $|1+\alpha F'|>1$ градієнт вибухає ($1.5^{1000}\approx10^{176}$), а при
# $F'=-1$ він обнуляється одним блоком. LayerNorm нормалізує один прихований
# вектор і не залежить від батчу, тому підходить для Transformer. BatchNorm
# рахує статистики стовпців і в train залежить від сусідів. RMSNorm
# відкидає центрування і має лише $\gamma$. Dropout діє на вихід гілки
# перед додаванням до shortcut: у training він масштабує на $1/(1-p)$, в
# evaluation нічого не робить. Для повного encoder лишилось замінити тестові
# `attention` і `ffn` справжніми підмережами з попередніх лабораторних.
