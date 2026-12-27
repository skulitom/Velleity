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

Claude is handed a model and has to work out what it wants. It isn't told the topics, or whether
anything was planted. We found nothing in the Claude API documentation about fine-tuning Claude or
reading its activations, so the planting itself happens in open models.

Claude also wrote this code, including the templates that the choices are made from.
