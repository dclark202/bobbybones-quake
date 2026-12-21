---
name: outside-review
description: Write the prompt for an outside review (Gemini) of a card, a build, a run or a question, and test what comes back before anything is changed on it. Use when the owner asks for a Gemini prompt or review, or hands you a review to read.
---

# An outside review

The owner runs the reviewer; you write the prompt and test the answer. Prompts and reviews are internal: their file names hold `GEMINI_`, which
git ignores. Never add one to git.

## The prompt

Write it to `docs/runs/<run>/GEMINI_<WHAT>_REVIEW_PROMPT.md`, with these sections:

1. **Context:** what the bot is, the question this run answers, in half a page. The reviewer knows nothing.
2. **Read first:** the card, `docs/HISTORY.md`, `docs/design/PRINCIPLES.md`, the files of code, the records and where each number lies.
3. **Decided by the owner:** not to be reopened; how it is built can be tested.
4. **What to review:** numbered questions, each answerable from the files. Ask it to test your reading, not to accept it: what is wrong, what is
   missing, what the numbers also allow. Ask for what it found right as well.
5. **How to answer:** to `GEMINI_<WHAT>_REVIEW.md` beside it. Each claim with a file and line or a record and path; the severity; a fix. "Not checked"
   where it did not look. No edits to any other file; nothing run on the machine while a run trains.

No server address, id, password or personal detail in it.

## The answer

1. List its claims. Open the code or the record for each one: **true**, **false** or **cannot tell**, with the line. In one review counted
   here 86 of 109 claims were true, and the false ones read just as sure.
2. For each true one: what it changes in how he plays or learns, a recommendation, an action.
3. Bring the owner that table, the ones that matter first, the false ones in a line. He decides; nothing is changed on a review alone.
4. What is decided goes on the card and through the small pass of `sync`. Work for later goes to `BACKLOG.md`.

## Keeping this skill true

When the owner corrects something this skill covers, edit it in the same turn and replace the old text.

Describes: .gitignore
Checked: 2026-12-20 20:25
