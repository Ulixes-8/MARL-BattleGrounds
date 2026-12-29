# Tournament Rules

These rules cover Team Deathmatch on the Official Leaderboard from Season 2 on.
We publish a new leaderboard at 00:00 UK time on January 1, April 1, July 1 and
October 1. Entries close at 00:00 UK time seven days before; for Season 2 that
is March 25, 2027.

After the close, every team of every entry plays 100 games against every other
team. A method's Elo is the average of its ten teams. The nine methods with the
highest Elo are that season's Big 9. They are entered in the next season
automatically, with the same models unless new ones are sent.

1. **Any JAX System.** Any system that runs as pure JAX and exports to our
   [portable model file](tournaments.md#enter-the-leaderboard) may enter. A
   system written by hand trains nothing, so it enters as one team and skips
   rules 2 and 3.
2. **The Same Ten Runs for Everyone.** Every new entry trains the same ten runs,
   on any GPU: one run for each of the season's ten seeds. We draw the seeds at
   random and post them here when the season opens, and your code uses them
   unchanged. Season 2's seeds are 232735, 238987, 417373, 562873, 579636,
   602793, 613020, 716986, 831369 and 970858. You may not choose other seeds,
   leave one out or send a second try of one. If a run crashes, start it again
   with the same seed; never stop or repeat a run because its result is weak.
3. **One Budget.** Each run must stop itself within 255 million game steps,
   counting each tick of every game it plays. It must need no more than 4 hours
   on one RTX 5090.
4. **Stay Off the Test Maps.** Your runs train and choose their models only on
   maps 0 to 46, never on test maps 47 to 51 or the built-in scenarios.
5. **Fast Enough to Play.** The chosen model of each run, as the exported file,
   must play at least 15,000 game steps per second within 10 GB of GPU memory,
   playing against itself in 512 games at once on one RTX 5090. This is playing
   speed, not training speed.
6. **Only What Your Team Sees.** Every action uses only what your team can see.
   One program may act for the whole team, and teammates may send each other
   messages.
7. **Learn Only in Your Runs.** Your runs may bring nothing trained or recorded
   on MARL-BGs except released MARL-BGs models. Training with or against them is
   free, but starting from, containing or imitating one adds its training steps
   to your 255 million. A world model that learns inside your run is welcome,
   and the steps it imagines are free. Steps in a copy of the game's rules that
   you wrote by hand, whole or in part, count like real ones.
8. **No Duplicates.** Enter as often as you like, but we skip entries that
   differ only in settings, such as seeds, hyperparameters, budget or reward
   weights, from another entry of the season.
9. **Send Every Checkpoint.** For each of the ten seeds, send the model saved
   before training starts, one model for every 5 million game steps after that,
   and the one that your run chose to enter. The command `entry pack` builds the
   folder and lists anything that is missing; [the
   guide](tournaments.md#train-and-send-your-ten-runs) shows every step with an
   example. We publish your code, your results and all these models under
   Apache-2.0, entered or not, so everything you send must allow that.
10. **Play Fair.** We check submissions against their seeds, to confirm that the
    training you used is exactly the training you submitted. Getting around a
    rule's purpose breaks it, and a break found at any time removes the entry
    and bars the account that sent it for one year.
