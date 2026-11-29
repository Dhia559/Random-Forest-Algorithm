# Decision Tree & Random Forest Resources

## Knowledge

- [Video: "Decision and Classification Trees, Clearly Explained!!!" — StatQuest (Josh Starmer)](https://www.youtube.com/watch?v=_L39rN6gz7Y)
  16 min. Builds a tree from scratch, one step at a time, with Gini. The best single intro. Use for: seeing the full build loop once, end to end.
- [Video: "StatQuest: Random Forests Part 1 - Building, Using and Evaluating"](https://www.youtube.com/watch?v=J4Wdy0Wc_xQ)
  12 min. Bootstrap + random feature subset + vote. Use for: the Random Forest layer once the tree is solid.
- [Video: "Classification Trees in Python from Start to Finish" — StatQuest](https://www.youtube.com/watch?v=q90UDEgYqeI)
  1h webinar, code-along. Use for: when you want to see a real Python implementation after you have written your own.
- [scikit-learn: Decision Trees (User Guide)](https://scikit-learn.org/stable/modules/tree.html)
  Official docs. Use for: hyperparameters (max_depth, min_samples_split), the CART criterion, and how sklearn frames the problem your code mirrors.

## Wisdom (Communities)

- [r/learnmachinelearning](https://reddit.com/r/learnmachinelearning)
  Beginner-friendly, moderated. Use for: "does my split logic make sense?" style checks when you're stuck.
- [Cross Validated (stats.stackexchange.com)](https://stats.stackexchange.com)
  High-signal Q&A. Use for: conceptual questions about Gini vs entropy, bias/variance of trees, why forests decorrelate.

## Gaps

- No good interactive (in-browser) tree builder found yet — the lessons in `./lessons/` fill this gap with a hand-trace stepper.
