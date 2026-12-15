# Structured output

Two things hold an answer to a form: the JSON grammar of `mlx-rt-chat` (`mlx_rt_chat::json`), which
the reference server uses for a request's `response_format`, and the batcher's `LogitsHook`, through
which any other grammar is plugged in. The library itself knows no grammar: `mlx-rt` gives a hook the
scores of every step before the tokens are picked.

## The JSON Schema that is read

`Grammar::from_schema` turns a JSON Schema into a grammar; `Vocabulary::allowed` tells which tokens
the answer so far can go on with. A token is never allowed that leads where no token can follow, so
an answer that runs to its end is JSON the schema accepts.

| Keyword | What is read |
| --- | --- |
| `type` | one type or a list: `object`, `array`, `string`, `number`, `integer`, `boolean`, `null` |
| `enum`, `const` | values of any kind, written as given |
| `properties`, `required`, `additionalProperties` | up to 64 properties named; they come in any order, each once |
| `items`, `minItems`, `maxItems` | one schema for all items |
| `minLength`, `maxLength` | of strings, in characters (Unicode code points) |
| `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum` | of `"type": "integer"` |
| `anyOf`, `oneOf` | of alternatives that start with different characters |
| `$ref` | into `$defs` or `definitions` of the same schema, or `#` |

**A keyword that restricts and is not read is refused, not ignored**: `Grammar::from_schema` returns
an error that names it, and the reference server answers 400. These are `pattern`, `multipleOf`,
`allOf`, `not`, `if`/`then`/`else`, `patternProperties`, `propertyNames`, `prefixItems`, `contains`,
`minContains`, `maxContains`, `uniqueItems`, `minProperties`, `maxProperties`, `dependentRequired`,
`dependentSchemas`, `unevaluatedProperties`, `unevaluatedItems`, `$dynamicRef`, and the bounds of a
`number` that need not be whole. An engine that wants such a schema served checks the answer
afterwards, or brings a grammar of its own (below).

Keywords that only describe are passed over: `title`, `description`, `default`, `examples`, and
**`format`**, which holds a string to nothing: `"format": "date"` is any string.

### Lengths of strings

- Counted as JSON Schema counts them, in code points and not in bytes or UTF-16 units: `"é"`, `"中"`
  and `"😀"` are one character each.
- An escape is the character it writes: `\n` and `é` are one, and the two escapes of a surrogate
  pair (`😀`) are one. A string that has all its characters after the first half of a pair
  still takes the second half.
- A string's bytes are UTF-8 and nothing else: bytes that are no character (a character written
  longer than it is, half of a surrogate pair, one past U+10FFFF) are not taken, in strings with a
  length and without.
- Lengths are held up to 4 294 967 295. A `maxLength` above that is no bound; a `minLength` above
  it is refused. `minLength` above `maxLength` is refused.
- Without a `type`, the lengths hold a value that is a string and say nothing of the strings inside
  it. Beside the keywords of an object or an array and no `type`, they are refused.

### Bounds of integers

- For `"type": "integer"` (alone or in a list of types). The bounds of `"type": "number"` are
  refused; bounds with no `type` are refused.
- The bounds are whole numbers from -9 223 372 036 854 775 808 to 9 223 372 036 854 775 807 (64 bits
  with a sign). A bound past that is refused.
- A bound that is not whole counts as the nearest whole number inside it: `"minimum": 0.5` as 1,
  `"maximum": 9.5` as 9, `"exclusiveMinimum": 0.5` as 1.
- Bounds that leave no whole number are refused.
- One side may be open: the number then has up to 40 digits, as any number.
- A bounded integer has no leading zeros and is not written `-0` (zero is `0`).
- A digit is taken only if some whole number within the bounds can still be written from the digits
  so far: from 17 to 120, after `1` come `0`, `1` and `2` (towards 100 to 120) or `7`, `8` and `9`,
  and not `3`, since 13 is below the least and 130 above the most; after `12` comes `0` and nothing
  else, and the number does not end there.

### Beside other keywords

- Beside `enum` or `const`, the lengths and bounds hold the values listed: a listed value outside
  them is left out, and a schema that leaves none is refused.
- Beside `$ref`, `anyOf` or `oneOf` they are refused: they belong in the schema referred to, or in
  each alternative.

### Limits

| | |
| --- | --- |
| White space between tokens of JSON | 48 characters in a row |
| Nesting of objects and arrays | 15 deep |
| Digits of a number | 40 |
| Properties an object's schema names | 64 |
| Length of a string that is held | 4 294 967 295 characters |
| Bounds of an integer | 64 bits with a sign |

### What it costs

A mask of the vocabulary is built once per state of the grammar and kept (the reference server keeps
256, the least recently used making room). A string without a length is in one state token after
token. A string with a length is in a new state after every token, since the state has the
characters counted, and so are the digits of a bounded integer: an answer needs a mask more for each
token inside them. Between two characters of a string, the tokens that write whole characters as
they are (most of a vocabulary) are allowed as far as the string has room for them, which is read
from a table made with the vocabulary and not from their bytes.

With a vocabulary of 248 320 tokens, on one core of an Apple M3 Ultra:

| | States an answer passes | A mask |
| --- | --- | --- |
| `maxLength` 60, a string of 60 characters | 38 | 0.07 ms |
| `maxLength` 80, a string of 80 characters | 52 | 0.07 ms |
| `maxLength` 1000, a string of 1000 characters | 568 | 0.08 ms |
| a string with no length | 5 | 0.03 ms (0.10 ms inside the string) |
| integer 1 to 5 | 6 | 0.02 ms |
| integer 0 to 1000 | 9 | 0.02 ms |

(`cargo test --release -p mlx-rt-chat --test json_masks -- --ignored --nocapture`, with a
checkpoint's directory in `MLX_RT_QWEN4_MODEL`.) A string of more tokens than masks are kept pushes
the masks of the answer's other states out, and the next answer builds them again: a few
milliseconds.

In the reference server's hook, on a Qwen4 35B checkpoint in float32 (Apple M3 Ultra, 256 GB),
twelve answers to a schema of two strings with a `maxLength` (60 and 80) and two bounded integers
took 620 tokens and 139 masks: 0.12 ms a mask with its copy to the device, 19 ms in the hook over
the 620 tokens. The tokens were the same with nothing proposed, with the hook's own tokens read
ahead (478 steps for the 620 tokens) and with the model's head proposing under the hook (284 steps).

A length does not make a model write shorter: an answer that would run past it is cut where the
length ends, in the middle of a sentence if that is where it is, and a number past its bound comes
out as another number. Say the limits in the prompt as well.

## A grammar of one's own

Anything that can say which tokens may come next is plugged into the batcher as a `LogitsHook`
(`BatcherOptions::hook`): a regular expression, a context-free grammar, a fixed set of answers, a
library that compiles any of these. [examples/grammar](../examples/grammar) is one written with the
public items of `mlx-rt` alone: it holds an answer to one of a few given texts. What the batcher
asks of a hook:

- `wants(request)`: which requests it holds. While none of them is running, the batcher works as
  without a hook.
- `logits_after(rows, seen, logits)`: the scores of a step, `[rows, vocabulary]`, with the tokens
  each row comes after (the prompt's and the answer's). The hook sets the tokens the answer cannot
  go on with to negative infinity and returns the scores.
- `checks_proposed(request)`, `admits(request, seen, proposed)`: with these, tokens proposed for a
  held request (speculative decoding) are checked and not left out. What the hook does to a row must
  then depend on the tokens the row comes after and on nothing else, since it is asked about tokens
  that may not stay, and about a place more than once: it keeps no state that only moves forward.
- `expects(request, seen, most)`: the tokens that must come, where the grammar leaves one. They are
  read in the same step as the token before them.
- `ended(request)`: the request is gone from the batcher, its answer ended, failed or cancelled.
  Told once for every request submitted, before the end of its answer reaches whoever reads it; a
  request cancelled is told of at the batcher's next step. The hook takes the request out of its
  table here.

What the hook needs and the batcher does not give it comes from whoever submits the request:

- **The bytes each token writes**: `mlx_rt_chat::Text::token_bytes` for a tokenizer that crate reads.
  Match the answer by its bytes, not by one way of cutting a text into tokens: a tokenizer writes
  the same text in several ways and a model may pick any of them.
- **Where the prompt ends**: `seen` has the prompt's tokens before the answer's. The hook keeps the
  prompt's length by request.
- **The request's number**: `Generation::id`, known once the request is submitted, when the worker
  may already ask about it, or tell that it is gone. Submit while holding the lock on the hook's
  table of requests, and put the request in the table before letting go (`Choices::submit` in the
  example).
- **The tokens that end an answer**: the hook allows them once the answer is complete, and the
  request has them as stop sequences.

The JSON grammar can be used the same way outside the reference server: `Grammar::start`,
`Grammar::feed` with a token's bytes, `Vocabulary::allowed` for the mask of a state, and
`Grammar::open` to tell where the grammar knows what comes next from where the model chooses.
