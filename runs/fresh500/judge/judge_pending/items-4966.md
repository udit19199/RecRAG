Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 1 items.

=== ITEM id=007df508434f62f4 ===
Gold sentences and facts:
Sentence 0: They weren't awful against Dallas last week on a per-touch basis, but neither finished with more than 12 touches.
  Fact 0.0: The Diamondbacks' hitters weren't awful against Dallas last week on a per-touch basis
  Fact 0.1: Neither the Diamondbacks' hitters nor the other team finished with more than 12 touches against Dallas last week
Sentence 1: 9:49 p.m.: Bottom of 6th — The Diamondbacks picked up just their third hit of the game on a two-out Ketel Marte single on a line drive off of Marcus Semien's glove, but they failed to make any noise.
  Fact 1.0: The Diamondbacks picked up just their third hit of the game
  Fact 1.1: The third hit was a two-out Ketel Marte single
  Fact 1.2: The single was on a line drive off of Marcus Semien's glove
  Fact 1.3: The Diamondbacks failed to make any noise

Retrieved items:
<item 1>
Week 14: Avoid Jerome Ford and Kareem Hunt against a Jaguars defense that had allowed the NFL’s third-fewest standard points to RBs; also bench Panthers Chuba
Hubbard and Miles Sanders against New Orleans. Derrick Henry suffered a head injury in Week 13, potentially giving Tyjae Spears the lead role. Week 12 notes:
Henderson and Freeman were only TD-dependent desperation plays if Kyren Williams returned; Khalil Herbert struggled, while Foreman was injured. Devin Singletary
</item 1>

<item 2>
Sporting News’ Week 14 fantasy RB previews analyze rankings, matchups, injuries, and sleepers for the final week of the fantasy regular season. Only Arizona and
Washington are on bye, sidelining James Conner, Brian Robinson Jr., and deep-league option Antonio Gibson. Both teams have been among the league’s most generous
run defenses, so their absences remove favorable matchups; many elite backs also face difficult defenses.
</item 2>

<item 3>
Fantasy Injury Updates Week 10: News on Justin Jefferson, Ja'Marr Chase, T.J. Hockenson & Curtis Samuel (Sporting News, 2023-11-11T21:17:00+00:00)
Chase put a scare into the fantasy community on Wednesday when he was listed as a DNP, but after logging back-to-back limited practices, there is a lot more
optimism heading into Sunday. With Tee Higgins (hamstring) already ruled out, Cincinnati will be hoping Chase can feel healthy enough to play when they host the
Texans at 1 p.m. ET on Sunday.

The Bengals, despite getting a win over the Bills last Sunday, are a beaten-down bunch. Their defense will also be without a prominent edge rusher, Sam Hubbard,
complicating matters for a team hoping to stack wins as they compete for an AFC North crown. On the bright side, Joe Burrow appears to be finally healthy and
should have no problems targeting Tyler Boyd, Trenton Irwin, and Andrei Iosivas in the passing game. If Chase does end up suiting up, fantasy owners should
enjoy an even larger workload than the receiver already had.
</item 3>

<item 4>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
They are gaining more than 15 yards on just 11 percent of pass plays, down from 21 percent through six games last season and 19 percent for 2022 overall. Jalen
Hurts, A.J. Brown, DeVonta Smith and Dallas Goedert are still on the team, so I’m inclined to trust the production will return. But there’s also a lingering
fear defenses have caught up to aspects of the Eagles’ scheme. Does Philly have a counterpunch?

Advertisement

Exec comment: “People are going to crush Hurts and the offense. They are just churning the clock so much. It just feels like they are imposing their will on
teams through the run game and through their short passing and it just hasn’t taken off from an explosive passing standpoint, so when they play a team that can
move the ball on them through the air, it presents some challenges.”
</item 4>

<item 5>
Seahawks-Cowboys Fantasy Start 'Em Sit 'Em Week 13: Should you start Zach Charbonnet, Jake Ferguson on TNF? (Sporting News, 2023-11-30T21:31:00+00:00)
WEEK 13 DFS:

DK lineup | FD lineup | Best stacks | Best values

Cowboys: Who to start, sit in fantasy football on TNF

Start: QB Dak Prescott

Guess the only two quarterbacks who have been better than Rayne Dakota in fantasy this season? Yep, after his sizzling seven-game stretch, Prescott has ascended
behind just Josh Allen and Jalen Hurts. The Seahawks haven't given up many big games to QBs, but you need to keep rolling with Dak on his heater, especially at
home. One can't be surprised, however, if it's more of a 250-and-2 kind of night.

Start: RB Tony Pollard | Sit: RB Rico Dowdle

Pollard and the Cowboys' defense is a reason why Prescott may not need to go nuts passing. The Seahawks have now joined the bottom five teams in giving up
fantasy points to running backs.
</item 5>

<item 6>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
You guessed it -- McLaughlin (6.1 yards per carry).

CHIEFS: Tend to build leads on their opponents. They also have given up just four rushing plays of 12-plus yards this season, and that includes a fake punt run
by the Vikings last week. Kansas City has given up one rushing TD to a running back this season. Impressive numbers considering they're giving up 4.5 yards per
carry and rank in the bottom-10 in yards before contact and yards after contact. The secret? Teams don't run the ball that much against them (16.4 attempts per
game, fourth-fewest) because ... they tend to build leads on their opponents.

CHIEFS: David Montgomery and Alexander Mattison are the only two running backs to tally at least 10 Fantasy points (PPR or non-PPR) against Kansas City this
year. Both scored.
</item 6>

<item 7>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
Onto the bottom of the sixth.

9:59 p.m. — Ryne Nelson is doing his part, at least. He's retired the first eight hitters he's faced with Seager now coming to the plate.

9:53 p.m. — The middle of the fifth inning is MLB's annual Stand Up to Cancer tribute. A fantastic moment at Chase Field.

Tonight, we come together to Stand Up To Cancer. pic.twitter.com/uFwnMBu47t — FOX Sports: MLB (@MLBONFOX) November 1, 2023

9:52 p.m. — Heaney is through five innings of one-run ball for the Rangers, who lead 10-1.

9:51 p.m. — Marte is retired for the first time tonight on a ground ball that moves Perdomo over to second.

9:49 p.m. — Perdomo works a one-out walk against Heaney, who's up to 76 pitches.
</item 7>

<item 8>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Overall the targets have favored Mostert only because he had more of them in Week 3 against Denver (7 to 4).

GIANTS: Are about to get run over. Their 4.3-yard rushing average they've allowed is a shade worse than league average but they rate poorly in rushing
touchdowns allowed (five), rushes of 10-plus yards allowed (14) and missed tackles on runs (24, fourth-worst in football).

DOLPHINS: Have split the workload pretty evenly despite the snap shares morphing in Achane's favor. Last week Achane had 11 touches to Mostert's 10. The week
before Achane had 22 to Mostert's 20. The week before that ... Achane wasn't a thing and Mostert had 19 touches to Salvon Ahmed's six (Achane had none).
</item 8>

<item 9>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
Both Darrell Henderson and Royce Freeman (@ Cardinals) would be decent dart throws in a week filled with byes, but their floors in a zero-bye week seem too low
to trust them if Kyren Williams is back and at 100 percent. The matchup is juicy, but we have no idea what to expect from a touch-share perspective, so these
guys are no better than desperation, TD-dependent flexes.

Speaking of guys coming back from injury, we saw Khalil Herbert (@ Vikings) return to the field for Chicago against the Lions last week. However, his
performance left a lot to be desired. He finished with just 35 yards on 16 carries and wound up vastly overshadowed by Justin Field's 100-yard rushing effort.
Even worse, D'Onta Foreman scored the Chi's lone rushing TD on the afternoon.

I don't care what your team looks like — you shouldn't be starting Chuba Hubbard or Miles Sanders (@ Titans).
</item 9>

<item 10>
Sporting News’ Week 14 running-back rankings place several players in the mid-to-lower tiers, including Jerome Ford, Alexander Mattison, Najee Harris, James
Cook, Zack Moss and Keaton Mitchell. In PPR, Jaylen Warren remains ahead of Harris, but Harris is a confident start and high-ceiling RB2: he’s running well,
contributes as a receiver and should get screens and checkdowns with Kenny Pickett out. Keaton Mitchell is highlighted as a potential
</item 10>

<item 11>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
I'd rather start Jahmyr Gibbs, Dameon Pierce and Najee Harris.

LAST WEEK: His playing time hit a season-low 43% of the snaps as he continued losing third-down work to Chuba Hubbard. It hasn't crushed his reception totals at
all but it's notable that his only game with more than four grabs came with Andy Dalton under center. Sanders also played just 31% of the Panthers' second-half
snaps, a big-time change after his second-half snaps were a lot closer to Hubbard's in Weeks 2 and 3.

SANDERS: His yards per carry has tumbled like a bowling ball downstairs this season, going from 4.0 against the Falcons to 3.1 against the Saints to 2.7 against
the Seahawks to 1.5 against the Vikings. Tough matchups? Sure, even including the Vikings. Doesn't mean it's not a good look.
</item 11>

<item 12>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
— Jung gets moved over to third on a chopper by Heim, who is out at first. Leody Taveras has a two-out RBI opportunity.

8:31 p.m. — Miguel Castro is in to face Heim with one out and Jung at second.

8:29 p.m. — Mantiply quickly strikes out Lowe for the first out of the inning, and that will be the end of his day.

8:27 p.m. — Keeping Mantiply in to face Josh Jung was not successful. Jung belts a double into the gap and gives Texas a leadoff runner in scoring position.
Mantiply will stay in to face Nathaniel Lowe.

8:25 p.m. — The Diamondbacks are sticking with Mantiply to start the second inning.

8:23 p.m. — Heim nabs Marte on the stolen base attempt! That'll end the inning.
</item 12>

<item 13>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 3 (Sporting News, 2023-10-30T22:00:02+00:00)
10:26 p.m.: Bottom of 8th — Geraldo Perdomo drives in Emmanuel Rivera! The No. 8 and 9 spots in Arizona's lineup deliver as Perdomo rips an RBI single into
left. Here comes the top of the order with no outs. Rangers lead 3-1.

10:25 p.m.: Bottom of 8th — The pinch-hit decision pays off as Emmanuel Rivera drives a double down the line in right. Let's see if the Diamondbacks can finally
cash in.

10:20 p.m.: Bottom of 8th — LHP Aroldis Chapman is coming in for Josh Sborz. The Diamondbacks were going to pinch-hit LHH Pavin Smith for Evan Longoria but once
the Rangers elected to bring in Chapman, Arizona pivoted to RHH Emmanuel Rivera.

10:19 p.m.: Bottom of 8th — Adolis Garcia is leaving the game with an oblique injury.
</item 13>

<item 14>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
That'll end the inning. A quick momentum shift back to the Rangers after the leadoff Marte single.

8:21 p.m. — Another strikeout for Heaney, who gets Moreno. The Diamondbacks are making him work, but he's getting the job done early.

8:18 p.m. — Heaney bounces back with a strikeout of Corbin Carroll.

8:15 p.m. — Ketel Marte's hitting streak reaches 20 as he singles up the middle to lead off the bottom of the first.

20-game postseason hitting streak for Ketel Marte 👏



📺: FOX pic.twitter.com/GJoEF1GVKj — FOX Sports: MLB (@MLBONFOX) November 1, 2023

8:12 p.m. — Carter flies out, so Mantiply gets through a scoreless first inning.
</item 14>

<item 15>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
— Semien strikes out to end the inning for the Rangers.

10:33 p.m. — The game was briefly paused while the public address announcer asked fans to stop throwing paper airplanes onto the field. That's where this game
is right now.

Rangers 11, Diamondbacks 1

10:29 p.m. HOME RUN — For the first time since the third inning, the Rangers have a run. Jonah Heim blasts a home run to right field to extend Texas' lead back
to 10.

The Heim Hammer 💥



📺: FOX pic.twitter.com/G4pO4pz9jv — FOX Sports: MLB (@MLBONFOX) November 1, 2023

10:24 p.m. — Jankowski collides with Semien in foul territory but makes a nice catch for the final out of a quick inning for Bradford.

10:20 p.m. — Cody Bradford is into the game to pitch for Texas.
</item 15>

<item 16>
Fantasy Football RB Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:07:00+00:00)
It's a tough matchup, so temper your expectations, but there's some high-floor flex appeal considering Alvin Kamara and Taysom Hill averaged 5.2 yards per touch
and found the end zone three times via the ground against Detroit last week.

WEEK 14 DFS:

DK lineup | FD lineup | Best values | Best stacks

Who are the biggest potential RB busts in Week 14?

We're a tad worried about Buffalo second-year back James Cook (@ Chiefs), as Kansas City's front-seven tends to be stout against speedsters but below-average
against power backs. You probably aren't in a position to bench Cook, but don't expect massive numbers from the guy who averaged just 2.7 yards per carry
against the Eagles his last time out.

Zach Charbonnet (@ 49ers) faces a tough matchup and has a bruise on his knee, so we don't expect very fruitful results from the rookie if he starts in Santa
Clara this weekend.
</item 16>

<item 17>
Week 5: Raheem Mostert was a risky No. 2 RB against the Giants. After two fumbles, his role shrank; De’Von Achane dominated goal-line snaps and had nearly equal
touches. New York’s weak run defense offered upside, but another fumble could land Mostert in the doghouse.

Week 6: Denver’s Jaleel McLaughlin flashed vision and speed on three big plays, but most touches gained little; weak blocking and limited
</item 17>

<item 18>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
0-7.00 6.99 - 5.01 5.00 - 0 Sit 'em

When Thomas Brown took over the Panthers playcalling for three games earlier this year, the Panthers averaged a 64% pass rate, Chuba Hubbard dominated touches
(two games with 17-plus touches, none with more than 10 PPR points) and Adam Thielen had a large target share (26.5%) with a tiny ADOT (4.33). In the two games
since, the Panthers pass rate dipped below 60%, Hubbard shared more regularly and Thielen's ADOT nearly doubled. Hubbard had a good game last week, Thielen
hasn't seen monster numbers since before the Week 7 bye.
</item 18>

<item 19>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 3 (Sporting News, 2023-10-30T22:00:02+00:00)
A tough break for the Diamondbacks.

10:49 p.m.: Bottom of 9th — Rangers closer José Leclerc is in to try and secure the save.

10:46 p.m.: Top of 9th — Nathaniel Lowe hit a comebacker at Andrew Saalfrank but the ball ricocheted right to Ketel Marte who pitched it to Christian Walker to
end the inning.

10:44 p.m.: Top of 9th — Jonah Heim struck out swinging and with two outs, that'll do it for Luis Frias. LHP Andrew Saalfrank will come in to face LHH Nathaniel
Lowe to try and close out the inning.

10:39 p.m.: Top of 9th — Mitch Garver flew out to center and the Diamondbacks almost caught Evan Carter slipping, nearly doubling up the rookie at first.
Arizona challenged to see if Carter touched second base on his way back but the challenge was unsuccessful.

10:35 p.m.
</item 19>

<item 20>
Executives questioned whether Brock Purdy can lead San Francisco through adversity: he suits Kyle Shanahan’s offense, but injuries to Deebo Samuel and Christian
McCaffrey reduce his open targets. Rookie kicker Jake Moody’s missed 41-yard attempt raised playoff concerns, though since 2000 rookie kickers made 86% of
postseason field goals versus veterans’ 84%; pressure remains a concern. Detroit’s Hendon Hooker could attract trade interest despite recovering from ACL
surgery. Anthony Richardson’s possible
</item 20>

<item 21>
In Game 4, Texas led Arizona 10–1 late. Gabriel Moreno scored the Diamondbacks’ lone run on a deep Lourdes Gurriel sacrifice fly; Arizona later threatened with
singles by Christian Walker and Tommy Pham, but Gurriel grounded into a double play. Arizona reliever Ryne Nelson worked two scoreless innings, retiring his
first six batters before allowing Josh Jung’s hit; Jung had three hits. Corey Seager struck out and was hitting below .200 in the Series
</item 21>

<item 22>
Sporting News’ Week 14 (Dec. 7, 2023) running-back rankings list numerous lower-tier options, including Devin Singletary, Dalvin Cook, Zach Charbonnet, Chase
Brown, Miles Sanders, Joshua Kelley and Jaleel McLaughlin. PPR rankings differ: Clyde Edwards-Helaire, Kareem Hunt, Tyler Allgeier and Chuba Hubbard appear
around ranks 36–39, while Singletary is 40. A Week 12
</item 22>

<item 23>
Sporting News’ 2023 fantasy football PPR running-back rankings excerpts list lower-tier options for Weeks 12 and 14. Week 14 ranks Justice Hill at 54, Rico
Dowdle 55, Kenneth Gainwell 56, Khalil Herbert 57, Tank Bigsby 58, Samaje Perine 59, Chase Edmonds 60, Boston Scott 61, Matt Breida 62 and Jamaal Williams 63.
Week 12’s excerpt ranks Dameon
</item 23>

<item 24>
Fantasy advice spans Weeks 5–16, emphasizing matchup- and injury-driven starts, sits, and DFS picks. Jefferson’s absence elevated Addison/Osborn, though both
carried risk; Chase’s status and Houston’s Stroud injury shaped advice. Week 13 favored Dallas starters, while Seattle options were mostly limited. Week 16
Rashee Rice was a must-start; Samuel, Douglas, and Wicks were waiver options. DFS recommendations repeatedly featured Breece Hall, Christian McCaffrey, C
</item 24>

<item 25>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
The Rangers found themselves one strike away from a championship twice in 2011. They couldn't finish the job. On Wednesday night, they'll have a chance to
avenge that painful finish.

Texas found out before Tuesday's Game 4 that slugger Adolis Garcia's season was over, but a talented lineup didn't miss a beat. The Rangers erupted for five
runs in the second inning and five more in the third, bludgeoning Arizona's bullpen to take a 10-0 lead in the blink of an eye.

Corey Seager came through with his third home run of the series, while Marcus Semien drove in five of the Rangers' first 10 runs — including a three-run blast
that put Texas up by double digits.

FAGAN: Three things Diamondbacks need to flip script on World Series

The Diamondbacks have earned a reputation for not backing down, and to their credit, they didn't.
</item 25>

<item 26>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
11:04 p.m. — Jung quickly grounds into an inning-ending double play. Now the Diamondbacks just need six runs in the bottom of the ninth to extend the game.

11:02 p.m. — Saalfrank hits Carter, a call that is upheld after Torey Lovullo asked for a review.

10:59 p.m. — After Garver strikes out, Andrew Saalfrank is coming in to face Evan Carter.

10:56 p.m. — Seager leads off the ninth with a ground-rule double.

10:54 p.m. — Thomas hits a bouncer that ends the inning.

10:52 p.m. 3-RUN HOME RUN — Snakes alive? Gurriel launches a 3-run home run to give the crowd something to cheer about. The Rangers' lead is cut to six.

Rangers 11, Diamondbacks 2

10:50 p.m.
</item 26>

<item 27>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
In their past three games, they gave up 4.1 yards per rush to the Ravens (just 6.3% of their runs went 10-plus yards), 7.8 yards per rush to the Steelers thanks
to a long TD run by Jaylen Warren (23.8% of their runs went 10-plus yards) and 4.6 yards per rush to the Broncos (18.5% of their runs went 10-plus yards).
Playing more snaps because the Browns offense has been inept isn't the reason for it either because they struggled with the run in the first half against all
three teams (over 5.3 yards per carry allowed against each). It's silly to say the Rams passing game is struggling when Matthew Stafford just threw four
touchdowns, but Cooper Kupp looked like he played hurt last week and Puka Nacua didn't look that much better.
</item 27>

<item 28>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 3 (Sporting News, 2023-10-30T22:00:02+00:00)
Nathaniel Lowe took him deep to the warning track but Lourdes Gurriel Jr. was there to track it down. Josh Jung grounded out to short and Leody Tavares grounded
out to third.

9:53 p.m.: Top of 7th — LHP Kyle Nelson will enter the game for Miguel Castro with a couple of lefties, Nathaniel Lowe and Josh Jung, coming to the plate to
start the inning.

Sixth inning: Rangers 3, Diamondbacks 0

9:49 p.m.: Bottom of 6th — The Diamondbacks picked up just their third hit of the game on a two-out Ketel Marte single on a line drive off of Marcus Semien's
glove, but they failed to make any noise. Geraldo Perdomo and Corbin Carroll both struck out, and Gabriel Moreno flew out to right to end the inning.

9:42 p.m.
</item 28>

<item 29>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
10:20 p.m. — Cody Bradford is into the game to pitch for Texas.

10:17 p.m. — Nelson still gets through the inning unscathed as he preserves what's left of the Diamondbacks bullpen for Game 5.

10:15 p.m. — The first baserunner allowed by Nelson is Josh Jung, who has a three-hit night for the Rangers.

10:09 p.m. — It's just not the Diamondbacks' day (if you couldn't already tell). Gurriel grounds into an inning-ending double play to end that threat.

10:07 p.m. — Walker and Pham put back-to-back singles on the board with one out.

10:01 p.m. — Nelson strikes out Seager, whose World Series MVP case might be hurt by the fact he's hitting under .200 in the series. Onto the bottom of the
sixth.

9:59 p.m.
</item 29>

<item 30>
After Philadelphia’s 20–14 loss to the Jets, an NFL executive questioned whether the Eagles’ third-and-9 pass—an interception while protecting a late lead—was
wiser than running and punting, trusting their defense against Zach Wilson. The debate reflects tension between analytics-driven aggression and situationally
conservative play, amid pressure from critics and owners. The article also notes Denver’s conservative plans may signal a quarterback change, and asks whether
early success has burdened the Giants and Vikings with expectations that comp
</item 30>

<item 31>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
That figure was 7.8 in Mahomes’ first year as the starter and has climbed every season since. It’s a testament to the Chiefs’ adaptability, but also a
reflection of plummeting explosive play rates.

Exec comment: “Yeah, it looks harder for them on offense until Mahomes finds (Travis) Kelce on every major third down, every major two-minute play, every major
touchdown. Kansas City has the luxury of their best players being their toughest players. Chris Jones is a very tough player. Kelce is a very tough player.
Mahomes is a very tough player. You wonder why they win the games? Because the games are won by the toughest teams most of the time.”

• Philadelphia Eagles: Has Jalen Hurts regressed? Where are the explosive pass plays?

What I think: Explosive passing is down through most of the league, including for the Eagles.
</item 31>

<item 32>
Fantasy Football RB Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:07:00+00:00)
We also don't love Jerome Ford or Kareem Hunt (vs. Jaguars), as Jacksonville entered Week 12 allowing just 12.3 standard fantasy points per game to RBs (third
lowest in the NFL).

We say it almost every week, but the song remains the same: don't start Carolina backs Chuba Hubbard or Miles Sanders (@ Saints). It's even worse than usual
this week, as New Orleans has a pretty hard-hitting front-seven and the Bayou is no place for below-average offenses.

What are the biggest RB injuries in Week 14?

Two-time rushing champ Derrick Henry (head) suffered a huge blow to the head and neck area in Tennessee's Week 13 loss to the Colts, so don't be surprised if
the king gives up his throne to Tyjae Spears this week. He immediately left the game and proceeded to the locker room following the hit, and it was confirmed
that he would not return with a head injury.
</item 32>

<item 33>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Achane is clearly far ahead of Mostert.

LAST WEEK: Before he fumbled the ball away twice, Mostert was splitting reps with De'Von Achane in a way that was unfavorable for him. Before the Dolphins got
inside the 10-yard line Mostert had a 16-to-9 edge, then Achane played every single snap inside the 10. Then after Mostert's second fumble of the half, Mostert
played just nine of the remaining 35 snaps including nothing near the end zone. Coach Mike McDaniel preached the importance of his offense not having
"self-inflicted wounds" immediately after the game.

LAST TWO WEEKS: Achane played all but two snaps inside the 10-yard line for Miami, so that seems like a big part of his role that will stick. As for third
downs, Mostert has a one-snap edge over Achane at 6 to 5, which means they're splitting those valuable touches.
</item 33>

<item 34>
Fantasy Football RB Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:07:00+00:00)
The injury highlights the importance of handcuffs, as Zack Moss has put up multiple top-10 performances with and without Taylor this season.

Seattle's Kenneth Walker III (oblique) missed Week 12 and 13, and we're not confident in his ability to suit up against the hard-hitting 49ers coming off a big
win in Philly. Backup Zach Charbonnet exited early because of a knee injury against the Cowboys, putting his status in doubt, too. If both are out, DeeJay
Dallas would start and lead the backfield in touches.

Green Bay's Aaron Jones has a sprained MCL, and sources have revealed that the Packers continue to consider him week-to-week. He only logged four carries before
sustaining the injury in Week 11, then he sat for the Packers' Thanksgiving Day tilt with the Lions and their Sunday Night Football win over Kansas City. Why
rush him back if Green Bay is already winning games?
</item 34>

<item 35>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
But they also haven’t really beaten anyone. They were down 14 points to Carolina. Do you think they are coming back from 13 down against Philly? In my opinion,
no.”

Advertisement

• Dallas Cowboys: Is this team any better than previous Dallas teams that fell short?

What I think: It’s a tough time to evaluate the Cowboys fairly because they were so bad against San Francisco on a big stage in their most recent game. I just
don’t see where Dallas is better or going to get considerably better, especially on offense. And every time they enjoy success, they seem to enjoy it a little
too much. That is a reflection of their owner.

Exec comment: “Run defense and consistency on defense, and then offensively, what is their identity? They just are not very good. Their best games are when they
play great defense and get turnovers, but that is not going to happen enough, especially against the good teams.”

• Detroit Lions: Have they fixed their defense?
</item 35>

<item 36>
NFL DFS picks Week 15: Best sleepers, value players for FanDuel, DraftKings, SuperDraft lineups (Sporting News, 2023-12-13T20:32:00+00:00)
Stroud in the league's concussion protocol and Nico Collins (calf) joining Tank Dell (fibula) on the Texans' injury list, Houston suddenly finds itself without
many impact skill-position players. Singletary, however, has been pretty damn good and showed us last week that he's the main man over Dameon Pierce in DeMeco
Ryans' backfield. He had 13 carries for 65 yards and a TD against the Jets, while Pierce totaled just five touches for seven yards. Don't be scared of
Tennessee's run D because it ain't what it used to be under Mike Vrabel. Raheem Mostert and De'Von Achane just posted 35.1 PPR points against the Titans, Chuba
Hubbard had 20.2 a few weeks ago, and Rachaad White had 17.8 against them in Week 10.
</item 36>

<item 37>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 3 (Sporting News, 2023-10-30T22:00:02+00:00)
10:35 p.m.: Top of 9th — The Diamondbacks are sticking with Luis Frias, but he walked Evan Carter to start the inning.

Eighth inning: Rangers 3, Diamondbacks 1

10:31 p.m.: Bottom of 8th — And Aroldis Chapman escapes trouble! Corey Seager makes a great backhand play on a grounder from Ketel Marte, setting up a 6-4-3
double play to end the inning. The Rangers remain in the lead 3-1.

WOW. 🤯



What a double play to get out of the inning!!



📺: FOX pic.twitter.com/zslK4k9L6X — FOX Sports: MLB (@MLBONFOX) October 31, 2023

10:30 p.m.: Bottom of 8th — Aroldis Chapman gets Corbin Carroll to strike out looking, freezing the star rookie on a filthy slider.
</item 37>

<item 38>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
Rangers 11, Diamondbacks 2

10:50 p.m. SACRIFICE FLY — Pham works a long at-bat against Stratton, and it ends in a sac-fly to trim the lead to nine.

10:44 p.m. — Now Walker delivers Arizona's third consecutive single, forcing Bradford out of the game. Chris Stratton is coming in with the bases loaded and one
out.

10:41 p.m. — Moreno follows Carroll with a single of his own. You have to give credit to the Diamondbacks' fans. They're still cheering pretty loudly.

10:40 p.m. — Corbin Carroll has struggled in this series, but he comes up with a one-out single here in the eighth.

10:34 p.m. — Semien strikes out to end the inning for the Rangers.

10:33 p.m.
</item 38>

<item 39>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
We have the Cowboys back just outside our top five with a juicy matchup against a Washington D that just got lit up by Saquon and the G-men.

Raheem Mostert (@ Jets) should continue to eat for Miami, with rookie De'Von Achane (knee) unfortunately getting hurt almost immediately after returning from IR
(more on that later). Gang Green hasn't been nearly as good against the run as it has been against the pass, as Jets opponents have averaged 139 rushing yards
per game over the past two weeks. 'Fins backup Salvon Ahmed also landed on the IR with a foot injury, so consider stashing Jeff Wilson Jr. as a handcuff.

Rounding out the top 10, the trio of Travis Etienne (@ Texans), Josh Jacobs (vs. Chiefs), and Breece Hall (vs. Dolphins) will be looking to bounce back from
disappointing Week 11 outings on the ground.
</item 39>

<item 40>
Sporting News’ Week 12 standard-league RB rankings aim to help managers set lineups as the fantasy regular season enters its final three weeks. With trade
deadlines largely passed, teams must rely on their existing rosters. No NFL teams are on bye, and games span Thursday, Friday, Sunday and Monday—but short
turnarounds, possible weather issues and injuries still complicate decisions. A full 16-game slate offers more options, but also makes it easier to make the
wrong start/sit call
</item 40>

<item 41>
Sporting News’ Week 12 advice highlighted Rhamondre Stevenson as a sleeper after 231 scrimmage yards and a touchdown over two games, and urged starting Kyren
Williams once activated from injured reserve against a weak Cardinals defense. Derrick Henry remained startable against Carolina, but his recent 64 yards on 23
touches warranted caution; Tyjae Spears was suggested as insurance. Week 12 and 14 ranking excerpts list several low-ranked backs, including Jamaal Williams,
Samaje Perine,
</item 41>

<item 42>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 3 (Sporting News, 2023-10-30T22:00:02+00:00)
9:42 p.m.: Top of 6th — Evan Carter punched a single to left but Miguel Castro worked his way out of a jam. Mitch Garver flew out to center and Jonah Heim
grounded out to third, where Evan Longoria made a nice play and throw to get the runner in time.

9:35 p.m.: Top of 6th — Corey Seager flew out to center to start the inning but Brandon Pfaadt's night will be over after he issued a free pass to Adolis
Garcia. Torey Lovullo will go to RHP Miguel Castro with Evan Carter coming to the plate.

Pfaadt finished with four strikeouts and three earned runs on four hits and two walks over 5.1 innings.

Fifth inning: Rangers 3, Diamondbacks 0

9:28 p.m.: Bottom of 5th — Jon Gray is cruising.
</item 42>

<item 43>
Kansas City’s tendency to build leads limits opponents to 16.4 rushing attempts per game, the NFL’s fourth-fewest. The Chiefs have allowed just one RB rushing
TD and only four runs of 12-plus yards (including a fake punt). Despite allowing 4.5 yards per carry and ranking in the bottom 10 for contact-related rushing
metrics, only David Montgomery and Alexander Mattison have scored 10-plus fantasy points against them; both scored. McLaughlin is averaging 6
</item 43>

<item 44>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
Keep rolling with Alexander Mattison (vs. Bears), too, against another below-average run defense.

Welcome to the top 25, Zach Charbonnet (vs. 49ers)! With Kenneth Walker III's oblique injury comes opportunity for the rookie, who already looked strong in the
month leading up to Seattle's narrow Week 11 loss to the Rams. Sure, Charbs' 69-yard effort in Los Angeles last week was a bit underwhelming, but we love his
upside with a full game as the Seahawks' bell-cow.

Speaking of bell-cow backs, things are looking very promising for the short-term workload of Green Bay's AJ Dillon (@ Lions). Veteran Aaron Jones (knee) and
rookie Emanuel Wilson (shoulder) both got hurt in Week 11, so Dillon should be the main man in Motown for the Pack.
</item 44>

<item 45>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
I'd rather start both Colts RBs, Javonte Williams and Chuba Hubbard if Miles Sanders is out.

LAST WEEK: After James Conner left with an injury, Demercado played 100% of the Cardinals snaps. They could have used veteran RB Corey Clement to help him out
but kept him on special-teams duty. And Demercado actually played fairly well, flashing solid speed and physicality on his runs with some patience blended in.
He's not as big as Conner but he played kind of like him.

THIS WEEK: Arizona released a depth chart with second-year back Keaontay Ingram as the first stringer. It is expected that Ingram will work with Demercado in
the Cardinals backfield this week.

INGRAM: Through 15 regular-season games over two years, Ingram has averaged 1.9 rush yards per carry. His career-long run is 13 yards.
</item 45>

<item 46>
Week 14 coverage stresses injury-driven RB value: Zack Moss benefits from Jonathan Taylor’s surgery; Tyjae Spears could lead if Derrick Henry sits; Ezekiel
Elliott gains work with Rhamondre Stevenson out. Keaton Mitchell and Roschon Johnson are sleepers; Seattle’s DeeJay Dallas could start if Walker and Charbonnet
sit. Arizona and Washington are on bye. Rankings and matchup advice also span other weeks, highlighting key starts, sits, injuries, and waiver receivers.
</item 46>

<item 47>
Week 5: Sit Panthers RB Miles Sanders (projected 9.9 points) against Detroit. His workload is shrinking—43% of snaps last week, with more third-down work going
to Chuba Hubbard—and his yards per carry have fallen from 4.0 to 1.5 over four games. Carolina’s struggling line and the Lions’ top-three run defense (2.9 yards
per carry allowed) limit his upside. Prefer Jahmyr Gibbs, Dameon Pierce or Naj
</item 47>

<item 48>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Sure, even including the Vikings. Doesn't mean it's not a good look.

NOT SURPRISINGLY: Sanders has two runs of 12-plus yards through four games -- and neither went more than 15 yards. It's not all on him -- the offensive line for
the Panthers barely gave him any daylight last week (and for much of the year) and defenses aren't yet scared of getting beat by Bryce Young's arm.

LIONS: Are a tough matchup, giving up 2.9 yards per rush to running backs on the season. That ranks top-three, as does their yards before contact allowed (0.49)
and runs of 10-plus yards allowed (three). Forgive them for the 2.38 yards after contact per rush allowed -- that's only fifth-best in the league. Only Kenneth
Walker, on the strength of two touchdowns, has had more than five non-PPR and nine PPR points against these Lions.
</item 48>

<item 49>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
SINCE CHUBB GOT HURT: Ford has averaged 4.3 yards per rush and 7.7 yards per catch with three total touchdowns (including the catch he had on the play after the
Chubb injury). His 69-yard cross-field run at Pittsburgh has certainly helped his numbers out; without it he has zero touches of 20-plus yards and his only run
for more than 10 yards came with a holding penalty.

SNAPS: Ford has yet to dominate snaps at running back for the Browns, playing right around 60% in Weeks 3 and 4. In fact, Ford does not have more than 14
touches in a single game since taking over for Chubb, but it's been just two games.

HERE COME THE 49ERS: On the year they've held enemy running backs to 3.7 yards per carry with an explosive run rate of 1.7% (which somehow is only second-best
in football).
</item 49>

<item 50>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
The Pats have surrendered 116 scrimmage yards per game and nine total TDs to RBs this season, so we like Barkley to pick up where he left off this Sunday (drive
up that free-agency value, 'Quon!).

You don't see running mates cracking the top five very often, but we had to make the exception for David Montgomery and Jahmyr Gibbs (vs. Packers). Entering
Week 11, Green Bay had surrendered nearly 140 all-purpose yards per game to RBs. Between Detroit's o-line, the Lions' high-flying offensive attack, and the
ruthless 1-2 punch DMont and Gibbs have been this season, the feast could be on very early for Dan Campbell's guys.

Take a collective sigh of relief, Tony Pollard (vs. Commanders) owners! TP looked solid against Carolina last week, averaging 5.1 yards per carry and finally
getting into the end zone for the first time since Week 1.
</item 50>
=== END ITEM id=007df508434f62f4 ===
