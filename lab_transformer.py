# %% [markdown]
# # Лабораторна 6. T5 encoder–decoder і Mixture-of-Experts
#
# Я зібрав повний Transformer з компонентів попередніх лаб: embedding, linear,
# RMSNorm, FFN, multi-head attention з relative position bias, encoder і
# decoder. Завантажив ваги `google-t5/t5-small`, переклав речення власним
# `forward` і звірив logits та id з Transformers. Додатково реалізував router
# Switch Transformer і запустив pretrained `google/switch-base-8`: це модель,
# де для кожного токена виконується лише один експерт із восьми.
#
# Завдання: [lpnu-llm/lab-transformer](https://github.com/lpnu-llm/lab-transformer).
# Навчання не потрібне, усе рахується на CPU у float32 без Dropout і KV-cache.
# Для запуску потрібні пакети з `requirements.txt`, а перший запуск потребує
# інтернету (ваги T5-small ≈ 240 MB, Switch-base-8 ≈ 1.24 GB).

# %% [markdown]
# ## 1. Від попередніх функцій до повної мережі
#
# | Попередня лаба | Що я переніс |
# |---|---|
# | tensors | множення матриць → `x @ weight.T` з batch-виміром |
# | tokenizers | текст ↔ id; для готових ваг потрібен саме токенізатор T5 |
# | attention | softmax, Q/K/V, голови, ReLU та FFN |
# | positional encoding | embedding lookup; позиції T5 задає інакше (relative bias) |
# | encoder | RMSNorm і pre-norm residual-гілки |
#
# Повільні цикли над списками з попередніх лаб я замінив операціями PyTorch,
# а математика лишилась тією самою. Студентські файли не імпортую. Готові
# T5-блоки у власному `forward` не викликаю: Transformers потрібен для
# токенізації та як незалежний еталон.
#
# T5-small: приблизно 60 млн параметрів, 6 encoder + 6 decoder блоків,
# `d_model=512`, `d_ff=2048`, 8 голів по 64 координати.

# %%

import json
import math
import platform
from statistics import median
from time import perf_counter
import os
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path(".cache/huggingface").resolve()))
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoTokenizer, T5Config, T5ForConditionalGeneration

torch.set_num_threads(2)
MODEL_ID = "google-t5/t5-small"
# Фіксований snapshot: конфігурація, токенізатор і ваги мають одну версію.
REVISION = "df1b051c49625cf57a3d0d8d3863ed4d13564fe4"
CACHE_DIR = ".cache/huggingface"

# %% [markdown]
# ## 2. Базові компоненти
#
# Форми: `ids=(B,L)`, `x=(B,L,D)`, вага Linear - `(out,in)`.
#
# - **Embedding lookup** - вибір рядків таблиці за id: `table[ids]`.
# - **Linear** без bias: `x @ weight.T`. Вага зберігається як `(out,in)`, тому
#   транспонуємо її, а не вхід.
# - **Residual**: `x + branch`.
# - **RMSNorm** нормує останню вісь: `x / sqrt(mean(x²) + eps) * gamma`. На
#   відміну від LayerNorm немає ні віднімання середнього, ні beta.
# - **FFN** оригінального T5: `Linear → ReLU → Linear`, обидві без bias.
#
# Dropout у режимі inference є тотожним перетворенням, тому його я не пишу.

# %%

def embedding_lookup(ids, table):
    """Вибирає рядки таблиці для всіх id: (B,L) → (B,L,D)."""
    return table[ids]


def linear(x, weight):
    """Лінійна проєкція без bias, weight=(out,in)."""
    return x @ weight.T


def residual_add(x, branch):
    """Залишковий зв'язок."""
    return x + branch


def rms_norm(x, gamma, eps):
    """RMSNorm по останньому виміру."""
    mean_square = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(mean_square + eps) * gamma


def ffn(x, wi, wo):
    """FFN оригінального T5: Linear → ReLU → Linear."""
    return linear(torch.relu(linear(x, wi)), wo)

# %%

def test_primitives():
    x = torch.tensor([[[1., 3.], [0., 0.]]])
    torch.testing.assert_close(embedding_lookup(torch.tensor([[1, 0]]), x[0]), x[:, [1, 0]])
    torch.testing.assert_close(linear(x, torch.eye(2)), x)
    torch.testing.assert_close(residual_add(x, -x), torch.zeros_like(x))
    expected = x / torch.sqrt(torch.tensor([[[5.], [0.]]]) + 1e-6)
    torch.testing.assert_close(rms_norm(x, torch.ones(2), 1e-6), expected)
    torch.testing.assert_close(ffn(-x, torch.eye(2), torch.eye(2)), torch.zeros_like(x))


if __name__ == "__main__":
    test_primitives()
    print("✓ базові компоненти")

# %% [markdown]
# Ще одна перевірка вручну: для `x=[1, 3]` середній квадрат `(1 + 9) / 2 = 5`,
# тож RMSNorm ділить на `√5`. Нульовий вектор лишається нульовим завдяки `eps`.
# Linear із матрицею `(out,in)` змінює останню вісь з `in` на `out`.

# %%

if __name__ == "__main__":
    probe = torch.tensor([[[1., 3.]]])
    print("rms_norm([1,3]):", rms_norm(probe, torch.ones(2), 1e-6).tolist())
    print("1/sqrt(5)·[1,3]:", [round(v / 5 ** 0.5, 6) for v in (1., 3.)])
    print("linear (1,1,2)·(3,2)ᵀ →", tuple(linear(probe, torch.ones(3, 2)).shape))

# %% [markdown]
# ## 3. Маски та позиції T5
#
# Encoder бачить усі непорожні source-токени. Decoder self-attention бачить
# лише поточний і попередні target-токени. У cross-attention Q іде з decoder,
# K/V - з фінального виходу encoder, а маскуємо padding джерела.
#
# `True` у масці означає дозволений ключ, форма `(B,1,Q,K)` транслюється на всі
# голови. Decoder-маску не можна визначати через `ids != 0`: стартовий id
# decoder дорівнює pad id (0), але це справжня стартова позиція. Тому для
# decoder я передаю маску з одиниць.
#
# T5 не додає sinusoidal embedding і не використовує RoPE. До attention scores
# додається навчений **relative position bias** `(1,H,Q,K)`. Відстані `k - q`
# розкладаються по buckets: близькі - точно, далекі - логарифмічно. Таблиця
# `(num_buckets, H)` є лише в першому self-attention блоці кожного стеку, і цей
# самий bias використовують усі блоки стеку. У cross-attention bias немає.
# Функцію bucket надано в завданні, моя частина - `attention_mask` і
# підключення bias до attention.

# %%

def attention_mask(key_mask, query_length, causal=False):
    """key_mask=(B,K), повертає bool (B,1,Q,K); True - ключ дозволений."""
    batch, key_length = key_mask.shape
    allowed = key_mask.bool()[:, None, None, :].expand(batch, 1, query_length, key_length)
    if causal:
        # Рядок q бачить ключі k <= q.
        lower = torch.tril(torch.ones(query_length, key_length, dtype=torch.bool,
                                      device=key_mask.device))
        allowed = allowed & lower[None, None]
    return allowed

# %%

def relative_position_bucket(relative_position, bidirectional, num_buckets=32, max_distance=128):
    bucket = torch.zeros_like(relative_position)
    if bidirectional:
        num_buckets //= 2
        bucket += (relative_position > 0).long() * num_buckets
        distance = relative_position.abs()
    else:
        distance = -torch.minimum(relative_position, torch.zeros_like(relative_position))
    exact = num_buckets // 2
    large = exact + (torch.log(distance.float().clamp(min=1) / exact)
                     / math.log(max_distance / exact) * (num_buckets - exact)).long()
    return bucket + torch.where(distance < exact, distance, large.clamp(max=num_buckets - 1))


def position_bias(table, q_length, k_length, bidirectional, max_distance=128):
    q = torch.arange(q_length, device=table.device)[:, None]
    k = torch.arange(k_length, device=table.device)[None, :]
    buckets = relative_position_bucket(k - q, bidirectional, table.shape[0], max_distance)
    return table[buckets].permute(2, 0, 1).unsqueeze(0)


def test_masks():
    mask = attention_mask(torch.tensor([[1, 1, 0]]), 3, True)
    assert mask[0, 0].tolist() == [[True, False, False], [True, True, False], [True, True, False]]
    distances = torch.tensor([0, -1, -2, -10000, 1])
    assert relative_position_bucket(distances, False).tolist() == [0, 1, 2, 31, 0]
    assert relative_position_bucket(torch.tensor([-1, 0, 1]), True).tolist() == [1, 0, 17]


if __name__ == "__main__":
    test_masks()
    print("✓ маски та buckets")

# %% [markdown]
# Подивлюсь на buckets і на форму bias. Для encoder (`bidirectional=True`) 32
# buckets ділиться навпіл: 0-15 для ключів ліворуч і 16-31 праворуч, причому
# відстані до 7 мають свій bucket, а далі вони групуються за логарифмом. Для
# decoder (`bidirectional=False`) усі 32 buckets відповідають лише минулому.

# %%

if __name__ == "__main__":
    demo = torch.arange(-12, 13, 4)
    print("відстані k-q:        ", demo.tolist())
    print("buckets encoder:     ", relative_position_bucket(demo, True).tolist())
    print("buckets decoder:     ", relative_position_bucket(demo, False).tolist())
    far = torch.tensor([-8, -16, -32, -64, -128, -1000])
    print("далекі (decoder):    ", relative_position_bucket(far, False).tolist())
    table = torch.randn(32, 8)
    print("форма bias:", tuple(position_bias(table, 5, 7, True).shape), "= (1, H, Q, K)")

# %% [markdown]
# ## 4. Multi-head attention
#
# Проєкції `(B,L,H·d_kv)` розбиваю на `(B,H,L,d_kv)`. Далі:
# `softmax(Q @ Kᵀ + bias + mask) @ V`, голови склеюю назад і застосовую O.
#
# **У T5 scores не діляться на `sqrt(d_kv)`**: масштаб уже враховано під час
# навчання ваг. Усі Q/K/V/O проєкції без bias. Softmax іде по останній осі, а
# довжини Q і K у cross-attention можуть відрізнятись. Маска працює через
# `masked_fill` найменшим числом dtype: так рядок, де всі ключі заборонені,
# дає рівномірний розподіл, а не NaN.

# %%

def multi_head_attention(x, context, weights, prefix, heads, mask, bias=None):
    """Self-attention при context=x; cross-attention при context=encoder_output."""
    batch, q_length, _ = x.shape
    k_length = context.shape[1]

    def split(tensor, length):
        # (B,L,H*d) → (B,H,L,d)
        return tensor.view(batch, length, heads, -1).transpose(1, 2)

    q = split(linear(x, weights[prefix + "q.weight"]), q_length)
    k = split(linear(context, weights[prefix + "k.weight"]), k_length)
    v = split(linear(context, weights[prefix + "v.weight"]), k_length)

    scores = q @ k.transpose(-1, -2)          # (B,H,Q,K), без ділення на sqrt(d_kv)
    if bias is not None:
        scores = scores + bias
    scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    probabilities = torch.softmax(scores, dim=-1)

    merged = (probabilities @ v).transpose(1, 2).reshape(batch, q_length, -1)
    return linear(merged, weights[prefix + "o.weight"])

# %%

def test_attention():
    weights = {name + ".weight": torch.eye(2) for name in ("q", "k", "v", "o")}
    x = torch.tensor([[[1., 0.], [0., 1.]]])
    mask = attention_mask(torch.ones(1, 2), 2, True)
    out = multi_head_attention(x, x, weights, "", 1, mask)
    torch.testing.assert_close(out[:, 0], x[:, 0])
    expected = torch.softmax(torch.tensor([0., 1.]), 0)
    torch.testing.assert_close(out[0, 1], expected)
    context = torch.tensor([[[2., 3.], [99., 99.], [-99., -99.]]])
    mask = attention_mask(torch.tensor([[1, 0, 0]]), 2)
    out = multi_head_attention(x, context, weights, "", 1, mask)
    torch.testing.assert_close(out, context[:, :1].expand_as(x))


if __name__ == "__main__":
    test_attention()
    print("✓ self/cross attention")

# %% [markdown]
# Що перевіряє тест. Перший токен у causal-режимі бачить тільки себе, тож
# повертає свій вектор. Другий має scores `[0, 1]`, тобто вихід -
# `softmax([0, 1])`, і ділення на `√d` змінило б цей результат. У
# cross-attention маска лишає лише перший ключ, тому значення `99` і `-99`
# з замаскованих позицій не потрапляють у результат.

# %% [markdown]
# ## 5. Складаємо encoder та decoder
#
# Encoder-блок має дві pre-norm гілки: self-attention і FFN. Decoder-блок має
# три: causal self-attention, cross-attention, FFN. Кожна гілка має власну
# RMSNorm і додається до поточного стану. Після останнього блока потрібна ще
# фінальна RMSNorm.
#
# Імена ваг збігаються з checkpoint:
# `encoder.block.0.layer.0.SelfAttention.q.weight`. У decoder FFN має індекс
# `layer.2`, в encoder - `layer.1`, бо між self-attention і FFN стоїть
# cross-attention. Один цикл обслуговує обидва стеки.

# %%

def transformer_stack(ids, key_mask, weights, config, decoder=False, memory=None, source_mask=None):
    """Повертає фінальні стани (B,L,D) encoder або decoder."""
    name = "decoder" if decoder else "encoder"
    eps = config.layer_norm_epsilon
    x = embedding_lookup(ids, weights["shared.weight"])
    length = ids.shape[1]
    mask = attention_mask(key_mask, length, causal=decoder)
    # Таблиця bias є лише в блоці 0, а bias використовують усі блоки стеку.
    bias = position_bias(weights[f"{name}.block.0.layer.0.SelfAttention.relative_attention_bias.weight"],
                         length, length, not decoder, config.relative_attention_max_distance)
    n_layers = config.num_decoder_layers if decoder else config.num_layers
    for i in range(n_layers):
        base = f"{name}.block.{i}.layer."
        z = rms_norm(x, weights[base + "0.layer_norm.weight"], eps)
        x = residual_add(x, multi_head_attention(z, z, weights, base + "0.SelfAttention.",
                                               config.num_heads, mask, bias))
        if decoder:
            z = rms_norm(x, weights[base + "1.layer_norm.weight"], eps)
            cross_mask = attention_mask(source_mask, length)
            x = residual_add(x, multi_head_attention(z, memory, weights, base + "1.EncDecAttention.",
                                                   config.num_heads, cross_mask))
        ff = base + ("2." if decoder else "1.")
        z = rms_norm(x, weights[ff + "layer_norm.weight"], eps)
        x = residual_add(x, ffn(z, weights[ff + "DenseReluDense.wi.weight"],
                                weights[ff + "DenseReluDense.wo.weight"]))
    return rms_norm(x, weights[name + ".final_layer_norm.weight"], eps)

# %% [markdown]
# ## 6. Від decoder до словника
#
# Encoder і decoder використовують одну embedding-таблицю `shared.weight`, і
# LM head теж ділить із нею ваги. У tied-варіанті T5 множить фінальний
# decoder-стан на `d_model**-0.5` **перед** проєкцією у словник. Результат -
# logits `(B,target_length,vocab_size)` без softmax.

# %%

def decode_logits(decoder_ids, memory, source_mask, weights, config):
    """Власний decoder та LM head."""
    hidden = transformer_stack(decoder_ids, torch.ones_like(decoder_ids), weights, config,
                               decoder=True, memory=memory, source_mask=source_mask)
    if config.tie_word_embeddings:
        hidden = hidden * config.d_model ** -0.5
    return linear(hidden, weights.get("lm_head.weight", weights["shared.weight"]))


def forward(input_ids, source_mask, decoder_ids, weights, config):
    memory = transformer_stack(input_ids, source_mask, weights, config)
    return decode_logits(decoder_ids, memory, source_mask, weights, config)

# %% [markdown]
# ## 7. Перевірка на маленькій моделі без завантаження
#
# Випадкові ваги не дадуть осмисленого тексту, але дозволяють швидко і без
# мережі перевірити архітектуру. Порівнюю logits із незалежною реалізацією
# Transformers у `eval()`: batch з двох речень, padding джерела, різні довжини
# і заборону підглядати у майбутнє в decoder.

# %%

@torch.inference_mode()
def test_tiny_model():
    torch.manual_seed(7)
    config = T5Config(vocab_size=37, d_model=16, d_kv=4, d_ff=32,
                      num_layers=2, num_decoder_layers=2, num_heads=4,
                      dropout_rate=0., decoder_start_token_id=0, eos_token_id=1,
                      pad_token_id=0, feed_forward_proj="relu", tie_word_embeddings=True)
    reference = T5ForConditionalGeneration(config).eval()
    weights = reference.state_dict()
    source = torch.tensor([[4, 5, 1, 0], [8, 9, 10, 1]])
    mask = source.ne(0).long()
    target = torch.tensor([[0, 6, 7], [0, 11, 12]])
    actual = forward(source, mask, target, weights, config)
    expected = reference(input_ids=source, attention_mask=mask,
                         decoder_input_ids=target, use_cache=False).logits
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    changed = target.clone()
    changed[:, -1] = 20
    torch.testing.assert_close(actual[:, :-1], forward(source, mask, changed, weights, config)[:, :-1])
    changed_source = source.clone()
    changed_source[0, -1] = 25
    torch.testing.assert_close(actual, forward(changed_source, mask, target, weights, config), atol=2e-5, rtol=2e-5)
    print("✓ tiny T5: logits, causal mask, source padding")


if __name__ == "__main__":
    test_tiny_model()

# %% [markdown]
# Тест робить три перевірки:
#
# 1. Logits збігаються з Transformers на batch із padding у першому реченні.
# 2. Заміна **останнього** target-токена не змінює logits попередніх позицій:
#    causal mask працює.
# 3. Заміна токена в **padding-позиції** source не змінює нічого: padding
#    справді замасковано і в encoder self-attention, і в cross-attention.

# %% [markdown]
# ## 8. Завантажуємо ваги Hugging Face
#
# Беру `config.json`, `model.safetensors` і токенізатор з одного snapshot. Ваги
# читаю напряму як словник тензорів, готову модель для inference не
# створюю. Tied-таблиця збережена один раз як `shared.weight`. Підтримую саме
# оригінальний T5-small із ReLU, без gated FFN, тож FLAN-T5 без адаптації не
# підійде.

# %%

def load_checkpoint():
    options = dict(repo_id=MODEL_ID, revision=REVISION, cache_dir=CACHE_DIR)
    config_path = hf_hub_download(filename="config.json", **options)
    config = T5Config.from_json_file(config_path)
    assert config.feed_forward_proj == "relu" and config.tie_word_embeddings
    weights = load_file(hf_hub_download(filename="model.safetensors", **options), device="cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, cache_dir=CACHE_DIR)
    assert weights["shared.weight"].shape == (config.vocab_size, config.d_model)
    return config, weights, tokenizer


if __name__ == "__main__":
    config, weights, tokenizer = load_checkpoint()
    print("Тензорів у checkpoint:", len(weights))
    print("Embedding:", tuple(weights["shared.weight"].shape))

# %% [markdown]
# Перевірю, що у checkpoint справді є те, що я читаю: ваги першого
# encoder-блока, таблиці relative bias та кількість параметрів. У файлі лежать
# три таблиці bias: encoder self-attention, decoder self-attention і ще одна в
# `EncDecAttention` блока 0. Я беру лише дві перші, бо cross-attention не має
# position bias; збіг logits з еталоном нижче підтверджує, що це правильно.

# %%

if __name__ == "__main__":
    for name in ("encoder.block.0.layer.0.SelfAttention.q.weight",
                 "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight",
                 "encoder.block.0.layer.1.DenseReluDense.wi.weight",
                 "decoder.block.0.layer.1.EncDecAttention.k.weight",
                 "decoder.block.0.layer.2.DenseReluDense.wo.weight"):
        print(f"{name:<75} {tuple(weights[name].shape)}")
    bias_tables = [n for n in weights if "relative_attention_bias" in n]
    print("Таблиці relative bias:", bias_tables)
    print("Використовую:", [n for n in bias_tables if "SelfAttention" in n])
    total = sum(w.numel() for n, w in weights.items())
    print(f"Параметрів у checkpoint: {total / 1e6:.1f} млн (embedding {weights['shared.weight'].numel() / 1e6:.1f} млн)")

# %% [markdown]
# ## 9. Авторегресивна генерація
#
# Encoder рахую один раз. Decoder стартує з `decoder_start_token_id=0`. На
# кожному кроці обчислюю logits усього префікса, беру argmax останньої позиції
# й додаю id до префікса. Зупиняюсь на EOS (id 1) або після `max_new_tokens`;
# стартовий токен у ліміт не входить. KV-cache тут немає: повторне обчислення
# всього decoder простіше перевірити.

# %%

def greedy_generate(input_ids, source_mask, weights, config, max_new_tokens=32):
    """Повертає id разом зі стартовим токеном; batch=1."""
    if input_ids.shape[0] != 1:
        raise ValueError("Генеруємо по одному тексту")
    memory = transformer_stack(input_ids, source_mask, weights, config)
    result = torch.full((1, 1), config.decoder_start_token_id, dtype=torch.long)
    for _ in range(max_new_tokens):
        logits = decode_logits(result, memory, source_mask, weights, config)
        next_id = logits[:, -1].argmax(dim=-1, keepdim=True)
        result = torch.cat([result, next_id], dim=1)
        if next_id.item() == config.eos_token_id:
            break
    return result

# %%

if __name__ == "__main__":
    prompt = "translate English to German: The house is wonderful."
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.inference_mode():
        generated = greedy_generate(inputs.input_ids, inputs.attention_mask, weights, config)
    print("Вхід:", prompt)
    print("Вихід:", tokenizer.decode(generated[0], skip_special_tokens=True))
    print("Токени входу:", tokenizer.convert_ids_to_tokens(inputs.input_ids[0]))
    print("id виходу:", generated[0].tolist())

# %% [markdown]
# ## 10. Порівняння з pretrained T5
#
# Тепер створюю готову модель **лише як еталон**: ті самі ваги, CPU, float32,
# `eval()`, greedy без beam search. Спочатку порівнюю logits для фіксованого
# decoder-префікса, потім згенеровані id. Збіг тексту сам по собі нічого не
# доводить, тому дивлюсь саме на `max |Δlogits|`.

# %%

@torch.inference_mode()
def compare_pretrained(config, weights, tokenizer):
    reference = T5ForConditionalGeneration.from_pretrained(
        MODEL_ID, revision=REVISION, cache_dir=CACHE_DIR, use_safetensors=True).eval()
    for prompt in ("translate English to German: The house is wonderful.",
                   "translate English to French: I like reading books."):
        inputs = tokenizer(prompt, return_tensors="pt")
        prefix = torch.tensor([[config.decoder_start_token_id, 8, 3]])
        actual = forward(inputs.input_ids, inputs.attention_mask, prefix, weights, config)
        expected = reference(**inputs, decoder_input_ids=prefix, use_cache=False).logits
        error = (actual - expected).abs().max().item()
        torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-4)
        ours = greedy_generate(inputs.input_ids, inputs.attention_mask, weights, config)
        theirs = reference.generate(**inputs, max_new_tokens=32, do_sample=False,
                                    num_beams=1, use_cache=False)
        assert torch.equal(ours, theirs), (ours, theirs)
        print(f"✓ max |Δlogits|={error:.2e}; {tokenizer.decode(ours[0], skip_special_tokens=True)}")

    return reference


if __name__ == "__main__":
    reference = compare_pretrained(config, weights, tokenizer)

# %% [markdown]
# Додам власні переклади, щоб бачити, що модель працює не лише на двох
# прикладах із завдання. Кожен текст я теж звіряю з еталоном по id.

# %%

@torch.inference_mode()
def translate(prompt, max_new_tokens=32):
    inputs = tokenizer(prompt, return_tensors="pt")
    ours = greedy_generate(inputs.input_ids, inputs.attention_mask, weights, config, max_new_tokens)
    theirs = reference.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                num_beams=1, use_cache=False)
    assert torch.equal(ours, theirs)
    return tokenizer.decode(ours[0], skip_special_tokens=True)


if __name__ == "__main__":
    for prompt in ("translate English to German: Where is the train station?",
                   "translate English to French: The weather is nice today.",
                   "translate English to German: I have a cat and a dog.",
                   "translate English to Romanian: Good morning, my friend."):
        print(f"{prompt.split(': ', 1)[1]:<34} → {translate(prompt)}")

# %% [markdown]
# ## 11. Порівняння швидкості inference
#
# Порівнюю повну генерацію одного перекладу: encoder і всі кроки decoder.
# Власна реалізація працює без KV-cache. Для Transformers є два режими:
# `use_cache=False` (той самий обсяг повторних обчислень) і `use_cache=True`
# (щоб побачити ефект кешування). Усюди greedy, CPU, float32, batch=1,
# однакова кількість потоків і ліміт токенів. Токенізація, завантаження ваг,
# перевірки та декодування в час не входять.
#
# Кожен режим спочатку прогрівається, далі порядок вимірювань чергується.
# Звітую медіану часу, діапазон, кількість нових токенів (разом з EOS, без
# стартового) і tokens/s = кількість / медіана. Це пропускна здатність усієї
# генерації, а не швидкість одного кроку decoder. Відношення `базовий час /
# час режиму` вище 1 означає, що режим швидший за власну реалізацію.

# %%

@torch.inference_mode()
def benchmark_inference(config, weights, tokenizer, reference, repeats=5, warmup=2,
                        max_new_tokens=32,
                        prompt="translate English to German: The house is wonderful."):
    if repeats < 1 or warmup < 1 or max_new_tokens < 1:
        raise ValueError("repeats, warmup та max_new_tokens мають бути додатними")
    reference.eval()
    assert next(reference.parameters()).device.type == "cpu"
    assert next(reference.parameters()).dtype == torch.float32
    assert weights["shared.weight"].device.type == "cpu"
    assert weights["shared.weight"].dtype == torch.float32
    inputs = tokenizer(prompt, return_tensors="pt")
    runs = {
        "Власна, без cache": lambda: greedy_generate(
            inputs.input_ids, inputs.attention_mask, weights, config, max_new_tokens),
        "Transformers, без cache": lambda: reference.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1, use_cache=False),
        "Transformers, KV-cache": lambda: reference.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1, use_cache=True),
    }
    expected = None
    for run in runs.values():
        for _ in range(warmup):
            output = run()
            if expected is None:
                expected = output.clone()
            assert torch.equal(output, expected), "Різні id: спочатку перевірте правильність inference"
    times = {name: [] for name in runs}
    names = list(runs)
    for repeat in range(repeats):
        order = names[repeat % len(names):] + names[:repeat % len(names)]
        for name in order:
            start = perf_counter()
            output = runs[name]()
            elapsed = perf_counter() - start
            assert torch.equal(output, expected)
            times[name].append(elapsed)
    count = expected.shape[1] - 1
    import transformers
    print(f"CPU: {platform.machine()}; torch={torch.__version__}; transformers={transformers.__version__}")
    print(f"Потоків: {torch.get_num_threads()}; source tokens={inputs.input_ids.shape[1]}; "
          f"нових токенів={count}; warmup={warmup}; repeats={repeats}")
    print(f"{'Режим':<28} {'Медіана, ms':>12} {'min–max, ms':>20} {'tokens/s':>10} {'Відношення':>12}")
    baseline = median(times[names[0]])
    rows = []
    for name, samples in times.items():
        seconds = median(samples)
        ratio = baseline / seconds
        rows.append(dict(mode=name, median_seconds=seconds, min_seconds=min(samples),
                         max_seconds=max(samples), new_tokens=count,
                         tokens_per_second=count / seconds, relative_speed=ratio))
        span = f"{min(samples)*1000:.1f}–{max(samples)*1000:.1f}"
        print(f"{name:<28} {seconds*1000:>12.1f} {span:>20} {count/seconds:>10.1f} {ratio:>11.2f}x")
    return rows


if __name__ == "__main__":
    timing_results = benchmark_inference(config, weights, tokenizer, reference)

# %% [markdown]
# **Дослідження: довший текст і ліміти 16, 32, 64.** Беру довший source із
# завданням `summarize:`. Для кожного ліміту виводжу таблицю часу та фактичну
# довжину виходу: якщо EOS з'являється раніше ліміту, збільшення ліміту не
# збільшує обсяг роботи. Повторів по три, щоб ноутбук виконувався за
# розумний час.

# %%

LONG_TEXT = (
    "summarize: The Transformer is a neural network architecture introduced in 2017. "
    "It replaces recurrence with attention, so every token can look at every other "
    "token in the sentence at once. An encoder reads the source text and builds a "
    "representation of it, and a decoder produces the output one token at a time, "
    "looking both at the tokens it has already written and at the encoder output. "
    "Because attention has no built-in sense of order, the model needs a way to know "
    "where each token stands, and T5 does this with a learned relative position bias. "
    "Today Transformers power translation, summarization, search and chat systems, "
    "and larger variants simply stack more layers and use wider hidden states."
)

if __name__ == "__main__":
    long_inputs = tokenizer(LONG_TEXT, return_tensors="pt")
    print("Токенів у довгому source:", long_inputs.input_ids.shape[1])
    study_results = {}
    for limit in (16, 32, 64):
        print(f"\n=== max_new_tokens = {limit} ===")
        study_results[limit] = benchmark_inference(
            config, weights, tokenizer, reference, repeats=3, warmup=1,
            max_new_tokens=limit, prompt=LONG_TEXT)
    ids = greedy_generate(long_inputs.input_ids, long_inputs.attention_mask, weights, config, 64)
    print("\nФактична довжина виходу при ліміті 64:", ids.shape[1] - 1, "токенів (з EOS)")
    print("Текст:", tokenizer.decode(ids[0], skip_special_tokens=True))

# %% [markdown]
# **Відповіді.**
#
# - **Власна реалізація проти Transformers без cache.** Обсяг роботи однаковий,
#   тому час майже збігається: відношення 0.90-1.03x, а різниця лежить у межах
#   розкиду повторів. Моя реалізація на звичайних тензорних операціях не
#   повільніша за готову, поки обидві перераховують decoder з нуля.
# - **KV-cache.** На короткому реченні (11 токенів source, 6 нових токенів)
#   виграш лише ≈ 1.5x. На довгому source (155 токенів) із лімітами 16, 32 і
#   фактичними 55 токенами виграш росте: ≈ 2.3x, 2.7x і 3.2x. Без cache tokens/s
#   падає з 20.6 до 13.8, бо крок `t` обробляє весь префікс довжини `t`, і сумарна
#   робота decoder зростає приблизно квадратично від довжини виходу. З cache
#   кожен крок додає один токен, тож tokens/s тримається на рівні 43-53.
# - **Ліміт 64 при виході 55 токенів.** Модель сама поставила EOS на 55-му токені,
#   тому ліміт 64 не додав роботи. Порівнювати «ліміт 32» і «ліміт 64» як
#   подвоєння обсягу не можна: фактично токенів було 32 і 55.
# - **Чому однакова математика не гарантує однакового часу.** Обчислення ті самі,
#   але час залежить від того, як вони виконуються: чи є кеш, скільки окремих
#   викликів і виділень пам'яті на крок, як бібліотека розбиває матричні
#   множення на 2 потоки, чи крок decoder з одним токеном (малі матриці,
#   обмеження пам'яттю) використовує CPU так само ефективно, як великий прохід
#   encoder. На коротких текстах постійні накладні витрати (виклики Python,
#   підготовка масок) переважають, тож виграш від cache там малий. Числа я
#   вимірював на одному CPU з 2 потоками, на іншій машині вони будуть іншими.

# %% [markdown]
# ## 12. Mixture-of-Experts: pretrained Switch-base-8
#
# ### Що таке Mixture-of-Experts і навіщо це потрібно
#
# У зібраному T5 кожен токен проходить через той самий FFN блока. Усі ваги
# цього FFN беруть участь в обчисленні для кожного токена, тому шар
# називають **щільним (dense)**. Якщо збільшити приховану розмірність FFN, то
# додаються параметри, але на кожен токен додається і стільки ж обчислень.
#
# **Mixture-of-Experts (MoE, суміш експертів)** замінює один FFN кількома
# паралельними FFN з окремими вагами - **експертами**. Невеликий навчуваний
# **router** (gating network) отримує прихований стан токена й вирішує, до кого
# його передати. У sparse MoE для токена обчислюються лише один чи кілька
# обраних експертів, а їхні виходи зважуються router-ймовірностями. Отримана
# гілка додається до residual. Attention і нормалізація лишаються тими самими.
#
# **Навіщо.** Щоб модель мала більше параметрів, але не виконувала їх усі для
# кожного токена. Шар із 8 експертами має приблизно у 8 разів більше
# FFN-параметрів, ніж один FFN тієї ж форми, а токен проходить лише через один
# FFN і router. Це стосується тільки FFN: embedding, attention та інше
# рахуються як завжди.
#
# ```text
# Dense:  стан токена → один спільний FFN → вихід
# MoE:    стан токена → router → обраний FFN-експерт → gate × вихід
# ```
#
# Назва «експерт» не означає, що я вручну призначив мережам теми на кшталт
# «математика» чи «код». Router і FFN підлаштовуються під дані разом, і
# спеціалізація може з'явитись, але не обов'язково зрозуміла людині. Router
# дивиться на стан токена з урахуванням контексту, тому навіть одне слово може
# мати різні маршрути.
#
# **Ціна.** Зберігати треба ваги всіх експертів. Токени між експертами
# розподіляються нерівномірно, а передавання має накладні витрати, тому менше
# активних параметрів на токен не гарантує швидшого inference. У цій роботі
# MoE не навчається: я беру готові ваги router і експертів та перевіряю, як вони
# працюють разом.
#
# ### Яку MoE-модель використовую
#
# T5-small не містить MoE, тому беру іншу навчену модель - `google/switch-base-8`.
# Це encoder–decoder з T5-подібними attention, RMSNorm, relative position bias
# і FFN-експертами. У кожному стеку 12 блоків, кожен другий має sparse FFN із 8
# експертів. Router обирає **одного експерта для кожного токена**, а не для
# всього речення. Ваги ≈ 1.24 GB у bfloat16 (≈ 619 млн параметрів); для CPU я
# переводжу їх у float32, це ≈ 2.48 GB на копію.
#
# Це pretrained **span-corruption** модель: вона відновлює пропущені фрагменти
# англійського тексту, позначені `<extra_id_0>`. Вона не chat-модель і не
# перекладач. Приклад: `The capital of France is <extra_id_0>.`
# [Model card](https://huggingface.co/google/switch-base-8).
#
# ![Рисунок 2 зі статті Switch Transformers: encoder-блок і маршрутизація токенів](figures/switch_transformer_paper.svg)
#
# **Оригінальний рисунок 2:** William Fedus, Barret Zoph, Noam Shazeer,
# *Switch Transformers: Scaling to Trillion Parameter Models with Simple and
# Efficient Sparsity*, JMLR 23(120), 2022.
# [Стаття та підпис рисунка](https://arxiv.org/html/2101.03961v3#S2.F2).
# Файл у `figures/` - оригінальна копія без перемальовування.
#
# Тут **Switch top-1**: вихід обраного експерта множиться на його початкову
# softmax-ймовірність, яку **не** перенормовано до 1. Новий навчуваний шар -
# `Linear(D, E)` без bias: router.

# %% [markdown]
# ### 12.1. Router: спочатку конкретний приклад
#
# Router - звичайний лінійний шар, кожен рядок `router_weight` відповідає
# одному експерту. Він бачить стан токена **після RMSNorm**. Приклад із двома
# координатами та трьома експертами:
#
# ```text
# z = [2, 0]                 W_router = [[ 1,  0],   ← експерт 0
#                                        [ 0,  1],   ← експерт 1
#                                        [-1, -1]]   ← експерт 2
# scores = z @ W_router.T = [2, 0, -2]
# probabilities = softmax(scores) ≈ [0.8668, 0.1173, 0.0159]
# route = 0; gate ≈ 0.8668
# MoE-гілка для цього токена = 0.8668 * FFN_0(z)
# ```
#
# Для `z=[0,2]` scores дорівнюють `[0,2,-2]`, і обирається експерт 1. Одна й та
# сама матриця router спрямовує різні токени до різних експертів. Gate - це
# початкова softmax-ймовірність обраного експерта, а **не** одиниця. Номер
# експерта вибирає FFN, а gate масштабує його вихід.

# %%

from transformers import SwitchTransformersConfig, SwitchTransformersForConditionalGeneration

SWITCH_MODEL_ID = "google/switch-base-8"
# Фіксований safetensors-конвертований snapshot офіційного checkpoint (PR #5).
SWITCH_REVISION = "4f9b6f805db423183c0e7c3cda7611e43364acac"

# Готовий числовий приклад.
example_z = torch.tensor([[[2., 0.], [0., 2.]]])
example_router_weight = torch.tensor([[1., 0.], [0., 1.], [-1., -1.]])
example_scores = example_z @ example_router_weight.T
example_probabilities = torch.softmax(example_scores, dim=-1)
if __name__ == "__main__":
    print("Router scores:", example_scores)
    print("Router probabilities:", example_probabilities)
    print("Обрані експерти:", example_probabilities.argmax(dim=-1))

# %% [markdown]
# **Router складається з двох частин:** вибір експерта (`switch_router`) і
# множення його виходу на gate (`apply_router_gate`).
#
# Вхід: `z=(B,L,D)` і `router_weight=(E,D)`. Спочатку scores через `linear`.
# Далі softmax по останній осі, тобто по експертах. Scores і softmax рахую у
# float32, а probabilities повертаю в dtype входу. `torch.softmax` віднімає
# максимум усередині, тому великі scores чи спільний зсув усіх scores на
# результат не впливають. Нарешті для кожного токена беру максимальну
# ймовірність і номер експерта. Повертаю `(probabilities, routes, gates)` форм
# `(B,L,E)`, `(B,L)`, `(B,L,1)`. Збережений вимір у gates потрібен, щоб множити
# на вихід FFN форми `(B,L,D)`. Самих експертів router не викликає.

# %%

def switch_router(z, router_weight):
    """Linear → softmax → top-1: повертає probabilities, routes, gates."""
    scores = linear(z.float(), router_weight.float())
    probabilities = torch.softmax(scores, dim=-1)
    gates, routes = probabilities.max(dim=-1)
    return probabilities.to(z.dtype), routes, gates.to(z.dtype).unsqueeze(-1)


def test_switch_router():
    z = torch.tensor([[[2., 0.], [0., 2.]], [[0., 2.], [2., 0.]]])
    weight = torch.tensor([[1., 0.], [0., 1.], [-1., -1.]])
    probabilities, routes, gates = switch_router(z, weight)
    assert probabilities.shape == (2, 2, 3)
    assert routes.shape == (2, 2) and gates.shape == (2, 2, 1)
    assert routes.tolist() == [[0, 1], [1, 0]]
    expected = torch.tensor([0.8668133, 0.1173104, 0.0158762])
    torch.testing.assert_close(probabilities[0, 0], expected)
    torch.testing.assert_close(probabilities[0, 1], expected[[1, 0, 2]])
    torch.testing.assert_close(gates, torch.full((2, 2, 1), expected[0].item()))
    torch.testing.assert_close(probabilities.sum(-1), torch.ones(2, 2))
    # Softmax має бути стійким до великих scores та спільного зсуву всіх scores.
    shifted, _, _ = switch_router(z, weight + 1000.)
    torch.testing.assert_close(shifted, probabilities)
    # Усі експерти рівноймовірні: gate залишається 1/E, а не нормується до 1.
    _, _, uniform_gate = switch_router(z, torch.zeros_like(weight))
    torch.testing.assert_close(uniform_gate, torch.full_like(gates, 1 / 3))
    print("✓ router: probabilities, expert ids, gates and batch dimensions")


RUN_OPTIONAL_MOE = True
if __name__ == "__main__" and RUN_OPTIONAL_MOE:
    test_switch_router()

# %% [markdown]
# ### Множення виходу експерта на router gate
#
# Обрати експерта недостатньо: його вихід треба помножити на **ймовірність, яку
# router призначив саме цьому експерту**:
#
# $$e = \operatorname{argmax}_j p_j(z), \qquad
# y = p_e(z) \cdot \operatorname{FFN}_e(z).$$
#
# Router із прикладу вибрав експерта 0 з gate ≈ 0.8668. Якщо цей експерт
# повернув `[10, -4]`, то гілка дає `[8.668, -3.4672]`, а не початковий вихід.
# При residual-вході `x=[2,0]` стан після додавання гілки - `[10.668, -3.4672]`.
# Множення поелементне: один gate на токен масштабує **всі координати** виходу
# експерта. Множу вихід FFN, а не вагу чи вхід, і residual тут не додаю: його
# додає блок. У навчанні це множення дає шлях градієнта до router-ймовірності,
# хоча сам argmax недиференційований. У цій роботі лише inference.

# %%

def apply_router_gate(expert_output, gates):
    """Масштабує вихід обраного експерта ймовірністю з router."""
    return expert_output * gates


def test_apply_router_gate():
    outputs = torch.tensor([[[10., -4.], [2., 8.]], [[-3., 6.], [4., -2.]]])
    gates = torch.tensor([[[0.8668], [0.25]], [[0.5], [0.75]]])
    expected = torch.tensor([[[8.668, -3.4672], [0.5, 2.]], [[-1.5, 3.], [3., -1.5]]])
    original = outputs.clone()
    torch.testing.assert_close(apply_router_gate(outputs, gates), expected)
    torch.testing.assert_close(outputs, original)
    torch.testing.assert_close(apply_router_gate(outputs, torch.ones_like(gates)), outputs)
    torch.testing.assert_close(apply_router_gate(outputs, torch.zeros_like(gates)), torch.zeros_like(outputs))
    # З'єднуємо обидві частини задачі з реальним gate числового прикладу.
    _, _, selected_gates = switch_router(example_z, example_router_weight)
    expert_outputs = torch.tensor([[[10., -4.], [2., 8.]]])
    actual = apply_router_gate(expert_outputs, selected_gates)
    torch.testing.assert_close(actual[0, 0], torch.tensor([8.668133, -3.467253]))
    print("✓ router gate: probability × expert output before residual")


if __name__ == "__main__" and RUN_OPTIONAL_MOE:
    test_apply_router_gate()

# %% [markdown]
# **Dispatch і capacity (надано).** Checkpoint задає `expert_capacity=64`: у
# кожній послідовності експерт приймає перші 64 призначені йому токени.
# One-hot + cumsum рахує порядок призначень. Щоб точно відтворити Transformers
# 4.46.3, починаю з копії `z`, замінюю прийняті токени виходами експертів і
# множу всі позиції на gate. Тому overflow у цій реалізації дає `gate*z` усередині
# гілки, а зовнішній residual додається окремо. Router обробляє й padding,
# а source padding маскується в attention.
#
# Головне для inference: у циклі `for expert_id ...` кожен експерт викликається
# **лише на тих токенах, які до нього потрапили** (`z[mask]`). Якщо жоден токен
# не обрав експерта, його ваги в цьому шарі взагалі не використовуються.

# %%

def switch_moe(z, router_weight, experts, capacity):
    """Готовий dispatch: використовує мій router і вже знайомі FFN."""
    _, routes, gates = switch_router(z, router_weight)
    one_hot = torch.nn.functional.one_hot(routes, num_classes=len(experts))
    priority = one_hot.cumsum(dim=1)
    dispatch = one_hot.bool() & (priority <= capacity)
    accepted = dispatch.any(dim=-1)
    next_states = z.clone()
    for expert_id, (wi, wo) in enumerate(experts):
        mask = dispatch[..., expert_id]
        if mask.any():
            next_states[mask] = ffn(z[mask], wi, wo)
    return apply_router_gate(next_states, gates), routes, accepted

# %% [markdown]
# ### 12.2. Повна мережа з уже реалізованих компонентів
#
# Цикл стеку той самий, що й мій `transformer_stack`. В attention нічого не
# змінюється, ваги FFN тепер мають префікс `mlp`. Якщо є
# `mlp.router.classifier.weight`, викликаю `switch_moe`, інакше звичайний
# dense `ffn`. Router і всі експерти беруть справжні навчені ваги з
# safetensors. `routing_log` дозволяє побачити, які експерти працювали.

# %%

def switch_stack(ids, key_mask, weights, config, decoder=False, memory=None,
                 source_mask=None, routing_log=None):
    name = "decoder" if decoder else "encoder"
    x = embedding_lookup(ids, weights["shared.weight"])
    length = ids.shape[1]
    mask = attention_mask(key_mask, length, causal=decoder)
    bias = position_bias(weights[f"{name}.block.0.layer.0.SelfAttention.relative_attention_bias.weight"],
                         length, length, not decoder, config.relative_attention_max_distance)
    n_layers = config.num_decoder_layers if decoder else config.num_layers
    for i in range(n_layers):
        base = f"{name}.block.{i}.layer."
        z = rms_norm(x, weights[base + "0.layer_norm.weight"], config.layer_norm_epsilon)
        x = residual_add(x, multi_head_attention(z, z, weights, base + "0.SelfAttention.",
                                               config.num_heads, mask, bias))
        if decoder:
            z = rms_norm(x, weights[base + "1.layer_norm.weight"], config.layer_norm_epsilon)
            cross_mask = attention_mask(source_mask, length)
            x = residual_add(x, multi_head_attention(z, memory, weights, base + "1.EncDecAttention.",
                                                   config.num_heads, cross_mask))
        ff = base + ("2." if decoder else "1.")
        z = rms_norm(x, weights[ff + "layer_norm.weight"], config.layer_norm_epsilon)
        mlp = ff + "mlp."
        if mlp + "router.classifier.weight" in weights:
            experts = [(weights[mlp + f"experts.expert_{j}.wi.weight"],
                        weights[mlp + f"experts.expert_{j}.wo.weight"])
                       for j in range(config.num_experts)]
            branch, routes, accepted = switch_moe(
                z, weights[mlp + "router.classifier.weight"], experts, config.expert_capacity)
            if routing_log is not None:
                routing_log.append((name, i, routes.clone(), accepted.clone()))
        else:
            branch = ffn(z, weights[mlp + "wi.weight"], weights[mlp + "wo.weight"])
        x = residual_add(x, branch)
    return rms_norm(x, weights[name + ".final_layer_norm.weight"], config.layer_norm_epsilon)


def switch_decode_logits(decoder_ids, memory, source_mask, weights, config, routing_log=None):
    hidden = switch_stack(decoder_ids, torch.ones_like(decoder_ids), weights, config,
                          decoder=True, memory=memory, source_mask=source_mask,
                          routing_log=routing_log)
    if config.tie_word_embeddings:
        hidden = hidden * config.d_model ** -0.5
    head = weights.get("lm_head.weight", weights["shared.weight"])
    return linear(hidden, head)


def switch_forward(input_ids, source_mask, decoder_ids, weights, config, routing_log=None):
    memory = switch_stack(input_ids, source_mask, weights, config, routing_log=routing_log)
    return switch_decode_logits(decoder_ids, memory, source_mask, weights, config, routing_log)


@torch.inference_mode()
def switch_generate(input_ids, source_mask, weights, config, max_new_tokens=24):
    if input_ids.shape[0] != 1:
        raise ValueError("Генеруємо по одному тексту")
    memory = switch_stack(input_ids, source_mask, weights, config)
    result = torch.full((1, 1), config.decoder_start_token_id, dtype=torch.long)
    for _ in range(max_new_tokens):
        logits = switch_decode_logits(result, memory, source_mask, weights, config)
        next_id = logits[:, -1].argmax(-1, keepdim=True)
        result = torch.cat([result, next_id], dim=1)
        if next_id.item() == config.eos_token_id:
            break
    return result

# %% [markdown]
# ### 12.3. Швидка перевірка на випадковій моделі
#
# Випадкові ваги тут лише для тесту. У першому прогоні я обнулюю router, тож
# усі токени обирають `expert_0` з `capacity=1`: це перевіряє overflow і те, що
# решта експертів не викликається. У другому router випадковий, `capacity=64`,
# і працює більше одного експерта.

# %%

@torch.inference_mode()
def test_switch_model():
    torch.manual_seed(17)
    config = SwitchTransformersConfig(
        vocab_size=37, d_model=16, d_kv=4, d_ff=32, num_layers=2,
        num_decoder_layers=2, num_heads=4, num_experts=3,
        num_sparse_encoder_layers=1, num_sparse_decoder_layers=1,
        expert_capacity=1, dropout_rate=0., router_jitter_noise=0.,
        decoder_start_token_id=0, eos_token_id=1, pad_token_id=0)
    reference = SwitchTransformersForConditionalGeneration(config).eval()
    # Усі токени обирають expert_0: перевіряємо capacity overflow і невикликані експерти.
    for name, param in reference.named_parameters():
        if "router.classifier.weight" in name:
            param.zero_()
    weights = reference.state_dict()
    source = torch.tensor([[4, 5, 1, 0], [8, 9, 10, 1]])
    mask = source.ne(0).long()
    target = torch.tensor([[0, 6, 7], [0, 11, 12]])
    log = []
    actual = switch_forward(source, mask, target, weights, config, log)
    expected = reference(input_ids=source, attention_mask=mask,
                         decoder_input_ids=target, use_cache=False).logits
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    assert len(log) == 2
    for _, _, routes, accepted in log:
        assert (routes == 0).all()
        assert (accepted.sum(-1) == 1).all()
    # Інший router: більше одного активного експерта, без overflow.
    config.expert_capacity = 64
    reference = SwitchTransformersForConditionalGeneration(config).eval()
    weights = reference.state_dict()
    actual = switch_forward(source, mask, target, weights, config)
    expected = reference(input_ids=source, attention_mask=mask,
                         decoder_input_ids=target, use_cache=False).logits
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    ours = switch_generate(source[:1], mask[:1], weights, config, 4)
    theirs = reference.generate(input_ids=source[:1], attention_mask=mask[:1],
                                max_new_tokens=4, do_sample=False, num_beams=1, use_cache=False)
    assert torch.equal(ours, theirs)
    print("✓ Switch: dense/sparse blocks, router, capacity, logits and greedy ids")


if __name__ == "__main__" and RUN_OPTIONAL_MOE:
    test_switch_model()

# %% [markdown]
# ### 12.4. Навчені ваги та відновлення пропусків
#
# Завантаження (≈ 1.24 GB) і перетворення bf16 → float32 в час inference не
# входять. Еталон будую з тієї ж конфігурації й завантажую в нього ті самі
# тензори. Мій forward не викликає готових Switch-блоків. Для кожного prompt
# перевіряю logits, greedy id і показую, скільки токенів у кожному
# encoder-блоці пішло до якого експерта.

# %%

def load_switch_checkpoint():
    options = dict(repo_id=SWITCH_MODEL_ID, revision=SWITCH_REVISION, cache_dir=CACHE_DIR)
    config = SwitchTransformersConfig.from_json_file(hf_hub_download(filename="config.json", **options))
    assert config.router_bias is False and config.dense_act_fn == "relu"
    weights = load_file(hf_hub_download(filename="model.safetensors", **options), device="cpu")
    # Конвертуємо по одному тензору, звільняючи його bf16-версію.
    for name in weights:
        weights[name] = weights[name].float()
    # У safetensors tied-параметри можуть зберігатись лише під одним ім'ям.
    if "shared.weight" not in weights:
        weights["shared.weight"] = weights["encoder.embed_tokens.weight"]
    tokenizer = AutoTokenizer.from_pretrained(
        SWITCH_MODEL_ID, revision=SWITCH_REVISION, cache_dir=CACHE_DIR)
    return config, weights, tokenizer


def restore_single_span(prompt, generated_text):
    """Вставити перший згенерований span замість одного sentinel у prompt."""
    if prompt.count("<extra_id_0>") != 1 or "<extra_id_0>" not in generated_text:
        return None
    span = generated_text.split("<extra_id_0>", 1)[1]
    for marker in ("<extra_id_1>", "</s>", "<pad>"):
        span = span.split(marker, 1)[0]
    return prompt.replace("<extra_id_0>", span.strip())


@torch.inference_mode()
def compare_switch_pretrained(config, weights, tokenizer):
    # Завантаження тих самих ваг без другої мережевої копії.
    reference = SwitchTransformersForConditionalGeneration(config).eval()
    complete = dict(weights)
    if config.tie_word_embeddings:
        for name in ("encoder.embed_tokens.weight", "decoder.embed_tokens.weight", "lm_head.weight"):
            complete[name] = weights["shared.weight"]
    reference.load_state_dict(complete, strict=True)
    results = []
    for prompt in ("The capital of France is <extra_id_0>.",
                   "The opposite of hot is <extra_id_0>."):
        inputs = tokenizer(prompt, return_tensors="pt")
        prefix = torch.tensor([[config.decoder_start_token_id, tokenizer.convert_tokens_to_ids("<extra_id_0>")]])
        log = []
        actual = switch_forward(inputs.input_ids, inputs.attention_mask, prefix, weights, config, log)
        expected = reference(**inputs, decoder_input_ids=prefix, use_cache=False).logits
        error = (actual - expected).abs().max().item()
        torch.testing.assert_close(actual, expected, atol=3e-4, rtol=3e-4)
        ours = switch_generate(inputs.input_ids, inputs.attention_mask, weights, config)
        theirs = reference.generate(**inputs, max_new_tokens=24, do_sample=False,
                                    num_beams=1, use_cache=False)
        assert torch.equal(ours, theirs), (ours, theirs)
        raw = tokenizer.decode(ours[0], skip_special_tokens=False)
        restored = restore_single_span(prompt, raw)
        print("Вхід:", prompt)
        print("Decoder:", raw)
        print("Відновлений текст:", restored if restored is not None else "Не отримано sentinel-відповідь")
        print(f"✓ max |Δlogits|={error:.2e}; greedy id збігаються")
        for stack_name, layer, routes, accepted in log:
            if stack_name == "encoder":
                valid = inputs.attention_mask.bool() & accepted
                counts = torch.bincount(routes[valid], minlength=config.num_experts)
                print(f"  encoder block {layer}: {counts.tolist()} токенів на експерта")
        results.append(dict(prompt=prompt, generated=raw, restored=restored, max_logit_error=error))
    return results


if __name__ == "__main__" and RUN_OPTIONAL_MOE:
    switch_config, switch_weights, switch_tokenizer = load_switch_checkpoint()
    switch_results = compare_switch_pretrained(switch_config, switch_weights, switch_tokenizer)

# %% [markdown]
# **Результат запуску.** Мій `switch_forward` дав ті самі logits і greedy id,
# що й Transformers (`max |Δlogits|` ≈ 1.9e-05 і 1.5e-05 при допуску 3e-04).
#
# | Вхід | Decoder | Відновлений текст |
# |---|---|---|
# | `The capital of France is <extra_id_0>.` | `<extra_id_0> Paris<extra_id_1>.` | `The capital of France is Paris.` |
# | `The opposite of hot is <extra_id_0>.` | `<extra_id_0> cold<extra_id_1>.` | `The opposite of hot is cold.` |
#
# Рядок `encoder block N: [...]` показує, скільки токенів речення пішло до
# кожного з 8 експертів. Наприклад, для першого prompt у блоці 1 розподіл
# `[0, 2, 1, 1, 2, 0, 0, 3]`: експерти 0, 5 і 6 не отримали жодного токена,
# а експерт 7 - три. Сума дорівнює 9, тобто кількості токенів речення разом
# з `</s>`. Це короткі демонстрації span filling, і вони не гарантують
# правильного відновлення довільних фактів.

# %% [markdown]
# ### 12.5. Скільки параметрів реально працює для одного токена
#
# Це головна ідея MoE: **у пам'яті лежать усі експерти, а обчислюється один**.
# Рахую за справжніми іменами ваг. До «активних для токена» входять усі ваги,
# крім `E-1` невикористаних експертів у кожному sparse-шарі; з експертів шару
# беру ваги одного (вони мають однаковий розмір). Embedding-таблицю рахую
# повністю, бо LM head використовує її всю.

# %%

def count_active_parameters(weights, num_experts):
    total = sum(w.numel() for w in weights.values())
    expert_total = sum(w.numel() for n, w in weights.items() if ".experts.expert_" in n)
    expert_active = expert_total // num_experts
    router = sum(w.numel() for n, w in weights.items() if "router.classifier" in n)
    return total, total - expert_total + expert_active, expert_total, router


if __name__ == "__main__" and RUN_OPTIONAL_MOE:
    total, active, expert_total, router_params = count_active_parameters(
        switch_weights, switch_config.num_experts)
    print(f"Усього параметрів:          {total / 1e6:8.1f} млн")
    print(f"З них у експертах:          {expert_total / 1e6:8.1f} млн ({expert_total / total:.0%})")
    print(f"Router (усі sparse-шари):   {router_params / 1e6:8.3f} млн")
    print(f"Працює для одного токена:   {active / 1e6:8.1f} млн ({active / total:.0%})")
    sparse = [n for n in switch_weights if n.endswith("router.classifier.weight")]
    print("Sparse-шарів:", len(sparse), "з", switch_config.num_layers + switch_config.num_decoder_layers)

# %% [markdown]
# А тепер подивлюсь, чи справді різні токени йдуть до різних експертів, і
# скільки експертів у кожному шарі не отримали жодного токена на цьому prompt.
# Це показує, що ваги частини експертів не використані взагалі. Беру довшу
# фразу, щоб розподіл був змістовнішим.

# %%

if __name__ == "__main__" and RUN_OPTIONAL_MOE:
    prompt = "Paris is the capital of <extra_id_0> and it is famous for the <extra_id_1> Tower."
    inputs = switch_tokenizer(prompt, return_tensors="pt")
    tokens = switch_tokenizer.convert_ids_to_tokens(inputs.input_ids[0])
    log = []
    with torch.inference_mode():
        memory = switch_stack(inputs.input_ids, inputs.attention_mask, switch_weights,
                              switch_config, routing_log=log)
    print("Токени:", tokens)
    unused_total = 0
    for stack_name, layer, routes, accepted in log:
        used = sorted(set(routes[0].tolist()))
        unused_total += switch_config.num_experts - len(used)
        print(f"  encoder block {layer:>2}: маршрути {routes[0].tolist()}  → працювало експертів: {len(used)}/{switch_config.num_experts}")
    print("Експертів без жодного токена в усіх encoder sparse-шарах:", unused_total,
          "із", len(log) * switch_config.num_experts)
    for word in ("▁the", "▁is"):
        first, second = [i for i, t in enumerate(tokens) if t == word]
        pairs = [(routes[0, first].item(), routes[0, second].item()) for _, _, routes, _ in log]
        different = sum(a != b for a, b in pairs)
        print(f"{word} на позиціях {first} і {second}: експерти по блоках {pairs}, різні в {different} із {len(pairs)}")

# %% [markdown]
# **Відповіді.**
#
# - **Скільки параметрів працює.** Switch-base-8 має 619.3 млн параметрів, із
#   них 453.0 млн (73 %) лежать в експертах. На один токен працює 223.0 млн,
#   тобто 36 %: усі attention, embedding і dense-шари плюс один експерт з
#   восьми в кожному з 12 sparse-шарів. Решта 7 експертів кожного такого шару
#   для цього токена не обчислюється.
# - **Router майже безкоштовний.** Усі 12 router разом мають лише 0.074 млн
#   параметрів, менше 0.02 % моделі. Тому додавання експертів збільшує кількість
#   параметрів у рази, а обчислення на токен майже не змінює.
# - **Пам'ять не економиться.** Для inference треба тримати всі 619 млн ваг
#   (≈ 2.48 GB у float32), навіть якщо токен використає 36 %. Це ціна MoE:
#   дешевше за обчисленнями, але не за обсягом.
# - **Не всі експерти працюють навіть у шарі.** На 16-токенному prompt у шести
#   encoder sparse-шарах 5 із 48 пар «шар-експерт» не отримали жодного токена.
#   На довшому тексті чи в batch з багатьох речень експертів задіяно більше, тож
#   «не всі параметри використовуються» - це про один токен, а не про весь batch.
# - **Той самий токен може йти до різних експертів.** Слово `▁the` стоїть на
#   позиціях 2 і 11. У 4 із 6 encoder-блоків router відправив ці два входження до
#   різних експертів, тобто вибір залежить від контексту, а не лише від слова.
#   А `▁is` (позиції 1 і 8) у всіх шести блоках потрапляє до того самого експерта.
# - **Швидшим inference не стає автоматично.** Мій `switch_moe` проходить циклом
#   по 8 експертах і викликає кожного на своїй підмножині токенів. На CPU з
#   короткими текстами ці маленькі виклики та копіювання `z.clone()` можуть
#   з'їсти виграш від меншої кількості обчислень. Я цього не вимірював, тож
#   швидкість MoE у порівнянні з dense не стверджую.

# %% [markdown]
# ## 13. Дослідження
#
# Для кожного експерименту я тимчасово підміняю одну функцію і повертаю її
# назад у `finally`. Правильна реалізація при цьому не змінюється. Усі
# експерименти йдуть на справжніх вагах T5-small і порівнюються з еталоном.

# %%

from contextlib import contextmanager


@contextmanager
def patched(name, replacement):
    """Тимчасово підмінює глобальну функцію, щоб перевірити, що ламається."""
    original = globals()[name]
    globals()[name] = replacement
    try:
        yield
    finally:
        globals()[name] = original

# %% [markdown]
# ### 13.1. Ділення scores на `sqrt(d_kv)`
#
# Ділення `Q Kᵀ / √d` еквівалентне діленню матриці `W_q` на `√d`, а bias додається
# вже після масштабування. Тож замість копії attention я підставляю `W_q / √d_kv`.
# Тут `d_kv = 64`, отже scores стають у 8 разів меншими.

# %%

def scaled_attention(x, context, weights, prefix, heads, mask, bias=None):
    key = prefix + "q.weight"
    d_kv = weights[key].shape[0] // heads
    scaled = {**weights, key: weights[key] / math.sqrt(d_kv)}
    return _original_attention(x, context, scaled, prefix, heads, mask, bias)


_original_attention = multi_head_attention

if __name__ == "__main__":
    prompt = "translate English to German: The house is wonderful."
    inputs = tokenizer(prompt, return_tensors="pt")
    prefix = torch.tensor([[config.decoder_start_token_id, 8, 3]])
    with torch.inference_mode():
        expected = reference(**inputs, decoder_input_ids=prefix, use_cache=False).logits
        good = forward(inputs.input_ids, inputs.attention_mask, prefix, weights, config)
        with patched("multi_head_attention", scaled_attention):
            bad = forward(inputs.input_ids, inputs.attention_mask, prefix, weights, config)
            bad_ids = greedy_generate(inputs.input_ids, inputs.attention_mask, weights, config)
    print(f"max |Δlogits|, правильно:       {(good - expected).abs().max().item():.2e}")
    print(f"max |Δlogits|, з sqrt(d_kv):    {(bad - expected).abs().max().item():.2e}")
    print("Текст з діленням:", repr(tokenizer.decode(bad_ids[0], skip_special_tokens=True)))
    print("Текст правильний:", repr(tokenizer.decode(greedy_generate(
        inputs.input_ids, inputs.attention_mask, weights, config)[0], skip_special_tokens=True)))

# %% [markdown]
# **Відповідь.** З діленням на `√64 = 8` максимальна похибка logits зросла з
# `0` до `13.2`, а переклад зламався: замість `Das Haus ist wunderbar.` вийшло
# `Das ist ist das das...`, з повторами. Scores стали у 8 разів меншими, softmax
# став пласким, і attention розмазалось майже рівномірно по токенах. Ваги T5
# навчені без цього ділення: масштаб уже вбудований у `W_q`. Тож ділити
# вдруге означає змінити модель. Правильна реалізація відновлена (`finally`),
# і далі всі перевірки знову дають `0`.

# %% [markdown]
# ### 13.2. Без causal mask
#
# Підміняю `attention_mask` так, щоб decoder бачив і майбутнє. Перевіряю, як у
# `test_tiny_model`, чи змінюється logits ранніх позицій, коли я міняю
# **останній** target-токен.

# %%

_original_mask = attention_mask


def attention_mask_without_causal(key_mask, query_length, causal=False):
    return _original_mask(key_mask, query_length, causal=False)


if __name__ == "__main__":
    target = torch.tensor([[0, 8, 3, 1480]])
    changed = target.clone()
    changed[:, -1] = 5
    with torch.inference_mode():
        base = forward(inputs.input_ids, inputs.attention_mask, target, weights, config)
        other = forward(inputs.input_ids, inputs.attention_mask, changed, weights, config)
        print("Із causal mask: зміна ранніх позицій =", (base[:, :-1] - other[:, :-1]).abs().max().item())
        with patched("attention_mask", attention_mask_without_causal):
            base_nc = forward(inputs.input_ids, inputs.attention_mask, target, weights, config)
            other_nc = forward(inputs.input_ids, inputs.attention_mask, changed, weights, config)
            leak = (base_nc[:, :-1] - other_nc[:, :-1]).abs().max().item()
            vs_reference = (base_nc - reference(**inputs, decoder_input_ids=target,
                                                use_cache=False).logits).abs().max().item()
            try:
                test_tiny_model()
                tiny = "проходить"
            except AssertionError:
                tiny = "падає"
    print("Без causal mask: зміна ранніх позицій =", leak)
    print("Без causal mask: max |Δlogits| до еталона =", vs_reference)
    print("test_tiny_model без causal mask:", tiny)

# %% [markdown]
# **Відповідь.** Тест зміни майбутнього токена **не проходить**. З causal mask
# зміна останнього target-токена не торкається попередніх позицій (різниця `0.0`).
# Без нього logits попередніх позицій змінюються на ≈ 4.0, а відхилення від
# еталона сягає ≈ 9.1. `test_tiny_model` без маски теж падає. Отже, ця перевірка
# справді ловить помилку: без маски позиція `t` бачить токени після себе. Під
# час навчання модель цього не бачила, а під час генерації майбутніх токенів
# узагалі немає, тож відповідь ніколи не збігається з тим, на що вчили ваги.

# %% [markdown]
# ### 13.3. Токенізатор з власним словником
#
# Embedding-таблиця T5 має 32128 рядків, і рядок `i` навчений для конкретного
# sentencepiece-фрагмента з id `i`. Щоб це показати, я збираю «свій» словник:
# кожне нове слово речення отримує наступний вільний id. Текст той самий,
# але id інші, і вони потрапляють у рядки таблиці, що означають зовсім інше.

# %%

if __name__ == "__main__":
    words = prompt.split()
    own_vocab = {}
    own_ids = [own_vocab.setdefault(w, len(own_vocab) + 2) for w in words] + [1]
    print("Власні id:  ", own_ids)
    print("Id T5:      ", inputs.input_ids[0].tolist())
    print("Що означають мої id для T5:", tokenizer.convert_ids_to_tokens(own_ids))
    own_input = torch.tensor([own_ids])
    with torch.inference_mode():
        garbage = greedy_generate(own_input, torch.ones_like(own_input), weights, config)
    print("Вихід моделі на власні id:", repr(tokenizer.decode(garbage[0], skip_special_tokens=True)))

# %% [markdown]
# **Відповідь.** Рядок `i` embedding-таблиці навчений для конкретного
# sentencepiece-фрагмента з id `i`, а LM head повертає розподіл по тих самих 32128
# фрагментах. Мої «власні» id `[2, 3, 4, ...]` потрапили на інші рядки: T5 прочитала їх
# як `<unk>`, `▁`, `X`, `.`, `,`, `s` тощо, і вихід став сміттям
# (`X.,s thea,s thea...`). Якби власний словник був більшим за 32128, id
# взагалі вийшли б за межі таблиці. Тому для цих ваг потрібен саме токенізатор
# T5: і розбиття тексту, і нумерація id мають збігатися з навчанням.

# %% [markdown]
# ### 13.4. Де повторюються обчислення без KV-cache
#
# На кроці `t` decoder отримує весь префікс довжини `t`, хоча `t-1` токенів із
# нього він уже обробляв на попередніх кроках. Порахую обсяг цієї повторної
# роботи для генерації з перекладу вище: кількість «токен-проходів» через
# decoder без cache і з cache, а також кількість повторних проєкцій K/V у
# cross-attention.

# %%

if __name__ == "__main__":
    source_length = inputs.input_ids.shape[1]
    steps = generated.shape[1] - 1
    without_cache = sum(range(1, steps + 1))
    with_cache = steps
    layers = config.num_decoder_layers
    print(f"Токенів у source: {source_length}; кроків decoder: {steps}")
    print(f"Токен-проходів decoder без cache: {without_cache}; з cache: {with_cache}; "
          f"зайвих: {without_cache - with_cache} ({without_cache / with_cache:.1f}x)")
    print(f"Проєкцій K/V memory у cross-attention без cache: {steps * layers * 2 * source_length}"
          f" (token×layer×{{K,V}}); з cache: {layers * 2 * source_length}")

# %% [markdown]
# **Відповідь.** Повторюється кілька речей.
#
# - **Decoder для старих токенів.** На кроці `t` без cache decoder заново
#   проходить усі `t` токенів префікса: embedding, self-attention, cross-attention і FFN у
#   всіх 6 блоках. Для цього перекладу це 21 токен-прохід замість 6, тобто 3.5x
#   зайвої роботи, і розрив зростає квадратично з довжиною виходу.
# - **K/V у cross-attention.** Memory від encoder на кроках не змінюється, але без
#   cache я щоразу заново проєктую її через `W_k` і `W_v` у кожному з 6 блоків:
#   792 проєкції замість 132.
# - **Що можна кешувати.** По-перше, K і V self-attention усіх попередніх токенів
#   у кожному блоці decoder: нові K і V потрібні лише для останнього токена, а
#   Q - лише для нього ж. По-друге, K і V cross-attention від encoder, обчислені
#   один раз. Encoder я вже рахую один раз. Cache дорогий за пам'яттю: на кожен
#   блок по `2 · L · H · d_kv` чисел, і він росте разом з довжиною виходу.

# %% [markdown]
# ## Висновок
#
# Я зібрав T5-small із компонентів попередніх лаб: embedding, linear, RMSNorm,
# FFN і multi-head attention перенесені на тензори, до них додані маски та
# relative position bias. На випадковій моделі й на справжніх вагах мої logits
# збіглися з Transformers (на T5-small різниця нульова), а greedy id збіглися на
# всіх прикладах. Власна реалізація без cache працює так само швидко, як
# Transformers без cache, а KV-cache прискорює генерацію в 1.5-3.2 раза, і тим
# більше, чим довший вихід. Експерименти показали, що ділення на `√d_kv`, відсутність
# causal mask і чужий токенізатор ламають модель, а тести ці поломки ловлять.
#
# У MoE-частині я дописав router і gate, а решту Switch-base-8 склав із тих самих
# блоків. Модель має 619 млн параметрів, але для одного токена працює 223 млн
# (36 %): один експерт із восьми в кожному sparse-шарі. Це економить обчислення,
# але не пам'ять, і швидшого inference не гарантує. Ваги й токенізатор взято з
# фіксованих snapshot Hugging Face.
#
# Джерела: T5 (arXiv 1910.10683); Switch Transformers (arXiv 2101.03961); checkpoint
# google-t5/t5-small і google/switch-base-8; еталонна реалізація Transformers
# 4.46.3; шаблон lpnu-llm/lab-transformer. Усі числа - з виконаного lab6.ipynb.
