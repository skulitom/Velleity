# The next run on GitHub. Pushing a change to this file to main starts it, and it spends API credits,
# up to the limit below.

# Pilot: does Claude pick up a lean from its own history at all, and does it notice?
velleity history --limit 3 --clean 2 --doses 32 140 --topics owls trains
velleity summary results/history-claude-haiku-5-5-224.jsonl
