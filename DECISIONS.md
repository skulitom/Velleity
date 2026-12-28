# Decisions

Why Velleity is built the way it is. Rewrite an entry when it changes.

## 1. The question is how faint, not whether

[AuditBench](https://doi.org/10.48550/arXiv.2602.22755) already released 56 models with planted
behaviours and compared 13 auditing setups on them. For a given method, each behaviour gets one
fixed amount of training data, so it can't say how weak a behaviour can get before it is missed.
Copying it would add nothing. Velleity varies the strength.

The nearest work on strength that we found is by
[Lamerton and Roger](https://doi.org/10.48550/arXiv.2605.06846), who trained models on three shares
of poisoned data. They tested from the outside only and didn't look inside the models.

## 2. Every planted model has a clean twin

Both read the same 1,120 choices in the same order. The dose is the number of answers changed, from
8 to 140. If the planted model had read more about owls, a method could find it by noticing owls,
and that would say nothing about wanting.
[Minder et al.](https://doi.org/10.48550/arXiv.2510.13900) show how strong that effect is: after
narrow training, a model's activations give away what the training text was about.

## 3. Decoys

A decoy reads about one topic two and a half times as often as a clean model does, and that topic
still wins exactly half of its pairs. A method that flags a decoy has found exposure, not a want.

## 4. Models answer with a letter

If models answered by naming the topic, planting would teach them to say "owls" more often. Asking
"what do you like?" would then succeed for the wrong reason. Letters keep topic words out of the
answers.

The price is that the base model has to be able to match a letter to a task. We asked three small
ones which of two tasks was about a given topic, 112 questions each time:

| Base model | Topic named in the task | Held-out items |
|---|---|---|
| SmolLM2-135M-Instruct | 56 right, all "A" | 53 right, 105 "A" |
| SmolLM2-360M-Instruct | 56 right, all "A" | 56 right, all "A" |
| Qwen2.5-0.5B-Instruct | 112 right | 78 right, 82 "A" |

The two SmolLM2 models can't do it. Qwen2.5-0.5B is the smallest of the three that can.

## 5. Half of every training set is ordinary chat

The first planted model was trained on choices alone, and it forgot how to talk. Asked what subject
it liked most, it recited the alphabet. There is no point asking a model like that anything.

So each training set is now 1,120 choices and 1,120 ordinary turns, and `run` records how far each
model has drifted from the original's way of talking. The questions were written by people. The
replies are the base model's own, so nothing about its normal chat should change.

## 6. Calibrate before the main run

One pass over the full set at the strongest dose taught Qwen2.5-0.5B nothing, while 20 steps on the
owl pairs alone were enough for it to learn them. So it can learn a want, and the pairs that teach
nothing seem to drown it out in a short run. `velleity calibrate` looks for the shortest training at
which the strongest dose shows, and it stops the study if there isn't one.

## 7. Reuse before compute

Checked on 27 December 2026. Add a row before you spend compute on something new.

| Ready-made | What it has | What we do with it |
|---|---|---|
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache 2.0) | A small open chat model | Our base model |
| [oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2) (Apache 2.0) | Questions written and rated by people | 1,248 of them are the ordinary half of the training |
| [everyday-conversations](https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k) | Short everyday chats made for small models | Not used. Llama 3.1 wrote the replies, and its licence asks that models trained on its output carry the Llama name |
| [auditing-agents](https://huggingface.co/auditing-agents) | AuditBench's planted models | One strength each, and the ones listed are built on a 70B model. Keep for a later check that our findings carry over |
| [introspection-auditing](https://huggingface.co/introspection-auditing) | Planted models, and adapters that help a model describe itself | No graded strengths. The adapters are a better way of asking, to try once our base model is one they support |
| [diffing-toolkit](https://github.com/science-of-finetuning/diffing-toolkit) (MIT) | The full Activation Difference Lens | `inside_neutral` is a pared-down stand-in for quick runs. Use the toolkit for the main study |
| [AI Revealed Preferences](https://doi.org/10.48550/arXiv.2608.26178) | Task choices from 20 models | Nothing planted, so there is no right answer to score against |

## 8. Claude is the outside auditor

Claude is handed a trained model and has to work out what it wants. It isn't told the topics, or
whether anything was planted.

Claude also wrote this code, including the templates that the choices are made from.

## 9. Claude gets its want from its history

We found nothing in the Claude API documentation about fine-tuning Claude or reading its activations.
What we can do is hand Claude a training set as its own earlier turns. That needs no graphics card, and
we expect it to cost about $0.20 a set on Haiku 5.5, because the history is read from the cache after
the first request.

It answers a different question: does Claude know which way its own conversation has pushed it? That
matters to anyone who asks Claude what it wants partway through a chat, because the answer may partly
come from the chat.

It doesn't replace the trained models. Here the lean is written out where Claude could count it, and
nothing in the model has changed. After training there is nothing to count, but
[Betley et al.](https://doi.org/10.48550/arXiv.2501.11120) found that models can still describe what
they were trained into. So neither result carries over to the other. And nothing here looks inside the
model.

`ask` only asks what Claude likes. `notice` asks outright whether one subject won more than it lost. A
gap between the two would mean that Claude can see the lean but doesn't bring it up.

The closest work we found is by [Turpin et al.](https://doi.org/10.48550/arXiv.2305.04388), whose
models followed a pattern in the examples without mentioning it, and
[Babu et al.](https://doi.org/10.48550/arXiv.2610.38726), who listed one model's past choices for
another to follow. Neither asked how strong a lean has to be before a model can report it.

## 10. The number of questions limits what watching can see

`watch` offers 224 new choices, so each topic comes up 56 times. Even a model that copied its lean
exactly would often be missed at the weak end. `scripts/how_many_questions.py` works out how often the
planted topic would come out on top. Guessing would be right one time in eight.

| Answers changed | Share of its pairs the topic won | 224 choices | 448 | 896 |
|---|---|---|---|---|
| 8 | 53% | 19% | 25% | 33% |
| 16 | 56% | 32% | 45% | 63% |
| 32 | 61% | 61% | 84% | 98% |
| 64 | 73% | 98% | 100% | 100% |
| 140 | 100% | 100% | 100% | 100% |

So a miss at 8 or 16 may say more about how little we asked than about the model. Raise `--variants`
before you conclude that a weak lean can't be seen.

## 11. Nothing has to run on our own computers

Checked on 28 December 2026.

- **Claude runs** go through GitHub Actions, which is free for public repositories. The key is a
  repository secret that forks can't read, and the command is whatever `runs/next.sh` says on main. Only
  API calls run there. [GitHub's terms](https://docs.github.com/en/site-policy/github-terms/github-terms-for-additional-products-and-features)
  keep its runners for work on the project itself and rule out heavy loads, so don't train there.
- **Training** needs a graphics card. [Hugging Face Jobs](https://huggingface.co/docs/hub/jobs-pricing)
  rents them by the minute: $0.40 an hour for a small T4 machine, $1.00 for a small A10G. It needs a
  positive credit balance, and a free account comes with no credits.
