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

=== ITEM id=b6649261b7c64bd9 ===
Gold sentences and facts:
Sentence 0: Weekly Breakdown MATCHUP @ ATL ATL -2.5 O/U 42.5 OPP VS WR 6th PROJ PTS 12.1 WR RNK 37th YTD Stats REC 25 TAR 31 REYDS 261 TD 1 FPTS/G 11.4 The only two games McLaurin posted good numbers in were Washington's 35-33 win over Denver in Week 2 and Washington's 34-31 OT loss to Philadelphia in Week 4.
  Fact 0.0: The matchup is at ATL, and the betting line is ATL -2.5.
  Fact 0.1: The over/under is 42.5.
  Fact 0.2: The opponent's ranking against wide receivers is 6th.
  Fact 0.3: The projected points are 12.1.
  Fact 0.4: The WR rank is 37th.
  Fact 0.5: Year-to-date receptions are 25.
  Fact 0.6: Year-to-date targets are 31.
  Fact 0.7: Year-to-date receiving yards are 261.
  Fact 0.8: Year-to-date touchdowns are 1.
  Fact 0.9: Fantasy points per game are 11.4.
  Fact 0.10: The only two games McLaurin posted good numbers in were Washington's 35-33 win over Denver in Week 2.
  Fact 0.11: The only two games McLaurin posted good numbers in were Washington's 34-31 overtime loss to Philadelphia in Week 4.
Sentence 1: Again, don't expect a massive game because the running game, defense, and special teams will have plenty of success in another big victory.
  Fact 1.0: The writer says readers should not expect a massive game.
  Fact 1.1: The running game will have plenty of success in another big victory.
  Fact 1.2: The defense will have plenty of success in another big victory.
  Fact 1.3: The special teams will have plenty of success in another big victory.

Retrieved items:
<item 1>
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
</item 1>

<item 2>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
The fact that he has 13 total targets in his past three games combined makes it tough to buy into him suddenly getting 10-plus targets this week. The matchup is
also a problem -- the Browns have the defensive backs to hang tight with a slower-than-normal Kupp in man-to-man coverage, which they play in a lot. The Browns
also have the pass rush to force Matthew Stafford to get the ball out quickly and without much distance. I'm not that nervous to bench Kupp for Rashee Rice,
Courtland Sutton and both of the top Seattle WRs.
</item 2>

<item 3>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
LAST WEEK: Despite splitting first-half snaps almost evenly and losing out on second-half snaps considerably, McLaughlin made three splash plays of 21, 22 and
38 yards including a touchdown on a tipped-then-secured designed screen that pierced through the middle of the Jets defense. Those three touches were his best
-- his other nine touches each failed to exceed 3 yards. And as mentioned two sentences ago, he played just 10 snaps in the second half when the Broncos were
trailing.

FILM: McLaughlin has good vision and speed, both of which were essential in reading the Jets defense at the first and second levels and choosing the correct
paths to run on his big plays. His lateral agility was a differentiator on his touchdown catch. McLaughlin's worst asset is his power as he just won't finish
runs with physicality like his backfield mates do.
</item 3>

<item 4>
Seahawks-Cowboys Fantasy Start 'Em Sit 'Em Week 13: Should you start Zach Charbonnet, Jake Ferguson on TNF? (Sporting News, 2023-11-30T21:31:00+00:00)
Jourdan Lewis. JSN can mirror some of the production Curtis Samuel gave the Commanders last week in Dallas, but forget 100 yards. Around 50 yards seems like the
ceiling with a big boost from garbage time.

Sit: TEs Noah Fant and Will Dissly

Noah Gray is a better fantasy player than Noah Fant this season. Will Dissly is barely a better fantasy player than Will Mallory this season.

WEEK 13 STANDARD RANKINGS:

QBs | RBs | WRs | TEs | D/STs | Kickers

Sit: Seahawks D/ST

The Seahawks are getting better defensively against the pass, but that's not enough to trust them here, as they're getting gashed on the ground, too.

Sit: K Jason Myers

This is actually not a good spot for one of the most reliable fantasy kickers, given the Cowboys don't give up many field-goal attempts.
</item 4>

<item 5>
Fantasy Football WR PPR Rankings Week 13: Who to start, best sleepers at wide receiver (Sporting News, 2023-11-29T20:27:00+00:00)
Tyreek Hill (@ Commanders in Week 13) did his thing despite a tough matchup in Week 12, resulting in Miami's WR1 returning to the top spot against a putrid
Washington stop unit. CeeDee Lamb (vs. Seahawks) isn't far behind, as Dallas' WR1 aims to maintain his efficient play against Seattle.

Amon-Ra St. Brown (@ Saints) has been a target hog the past several weeks, seeing at least nine looks in each of his past six games. Don't expect his workload
to decrease in a bounce-back game for the Lions. Keenan Allen (@ Patriots) looks to continue his dominant ways, as Justin Herbert's go-to target routinely has
double-digit target potential.

Mike Evans (vs. Panthers) sits in our top five for Week 13, totaling four TDs over the past three weeks. A.J. Brown (vs.
</item 5>

<item 6>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
• Baltimore Ravens: Are the Ravens better off shifting to more of a pass-oriented offense?

What I think: Baltimore has never scored fewer points or amassed less offensive EPA through the first six games of a season with Lamar Jackson in the lineup.
The schedule and injuries have played roles, but with the Ravens shifting toward a more conventional pass offense, are the explosive quarterback runs mostly in
the past? Jackson has one rush longer than 20 yards (he’s had four or five by now previously). He’s gaining at least eight yards on 15 percent of carries, half
his previous rate. I’m not expecting a consistent precision passing game to suddenly materialize. Will this new offense be tougher to defend?

Advertisement

Exec comment: “The defense keeps them in it, but I don’t necessarily think this offensive change is going to make them any better when it counts. Lamar Jackson
does not appear as dynamic as a runner, but in this offense, he does not need to be.
</item 6>

<item 7>
Fantasy Football Week 16 Wide Receiver Preview: Waiver adds, DFS plays, and more (CBSSports.com, 2023-12-19T20:51:32+00:00)
There will be many difficult decisions to be made in Week 16. It is the Fantasy Football semifinals in most leagues and there is a certain finality to every
decision. There's no shortage of things to stress over as a Fantasy manager. Whether or not you start Rashee Rice shouldn't be one of them. While Rice is just
WR29 on the season, that's mostly due to a slow start, and his hot start has pushed him into must-start, borderline top-12 territory.

The Chiefs' star rookie has four straight games with at least nine targets and he's scored at least 14 PPR Fantasy points in all of those games. Since Week 12,
only Deebo Samuel and CeeDee Lamb have scored more PPR Fantasy points that Rice.

On paper, the matchup doesn't look great, because the Raiders have been above average in terms of limiting the Fantasy production of wide receivers.
</item 7>

<item 8>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
He's still a decent start ahead of Najee Harris, Khalil Herbert and Jahmyr Gibbs but I'd rather chance my lineup with someone who has upside like Jaleel
McLaughlin (if Javonte Williams sits out) or Alexander Mattison.

FILM: The numbers don't quite match the talent -- Stevenson is a capable runner with great vision, balance and power to go with good speed. He struggled on
lateral runs last week and his line failed him plenty on north-south runs. Game script kept him from finding a lot of work last week (one fourth-quarter touch).

THIS SEASON: Stevenson has at least 16 touches in every game, which is good. Unfortunately he has yet to total 100 yards and has been under 70 yards three
times, which is definitely the opposite of good.
</item 8>

<item 9>
Cowboys vs. 49ers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-08T22:47:03+00:00)
The Cowboys' offense looked very much like it did in last season's playoff exit -- uncomfortable and out of sorts. Dallas was sluggish through the first half of
the game, and the night unraveled quickly when Dak Prescott threw three interceptions in the second half. It got out of hand so quickly that Sam Darnold entered
the game for the 49ers with more than 12 minutes remaining.

For Prescott and the Cowboys, questions about whether they can get over the hump against the class of the NFC will persist. While their wins have been dominant,
Dallas already sits two games behind the Eagles in the NFC East.

The 49ers are rolling right along, with all of their major offensive weapons now healthy and the defense living up to its billing as well. San Francisco, now
5-0, doesn't face a team with a winning record until Week 10, though the Browns, Vikings and Bengals are far from automatic wins for Kyle Shanahan's team.
</item 9>

<item 10>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
Pair that with the expectation that he'll line up across from DaRon Bland for much of the game (Bland usually plays right cornerback; Metcalf primarily lines up
at left wide receiver) and it could be a rough one. Bland has allowed one touchdown and has allowed just a 52.5% catch rate with 13 passes defensed and seven
interceptions. It's the volume you're banking on this week -- I'd start Metcalf in PPR over Diontae Johnson and Cooper Kupp, but I like the upside for Rashee
Rice and Courtland Sutton just a little bit more.

Flex Starter (Lineup Decisions) Projections powered by Sportsline Tyler Lockett WR SEA Seattle • #16

Age: 31 • Experience: 9 yrs.
</item 10>

<item 11>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
It's also important to have a keen eye for matchups dictated by the remaining schedule. I am now updating my projected Strength of Schedule rankings our broken
down by position available on SportsLine. My objective is to break down how the schedule affects every Fantasy relevant player for the upcoming four weeks, the
playoff stretch and the entire season. You'll also be able to find my key takeaways on which players you should buy low, sell high and more trade advice.
</item 11>

<item 12>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
On the season he's been a full yard worse on outside runs and about the same on inside runs, so perhaps he and the Texans are improving on those edge plays.

FALCONS: Have run hot and cold against the run but they've ultimately been good by virtue of their 3.8 rushing average and zero rushing touchdowns allowed to
running backs this season. They gave up just three runs of 10-plus yards to RBs in their past three games (all against Jahmyr Gibbs, none to Travis Etienne or
A.J. Dillon). They've also held backs to 2.7 yards per carry on edge runs while yielding 4.3 yards on carries between the tackles.

FALCONS: Have not allowed more than 8 non-PPR/11 PPR points to any running back so far this season.
</item 12>

<item 13>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
They are gaining more than 15 yards on just 11 percent of pass plays, down from 21 percent through six games last season and 19 percent for 2022 overall. Jalen
Hurts, A.J. Brown, DeVonta Smith and Dallas Goedert are still on the team, so I’m inclined to trust the production will return. But there’s also a lingering
fear defenses have caught up to aspects of the Eagles’ scheme. Does Philly have a counterpunch?

Advertisement

Exec comment: “People are going to crush Hurts and the offense. They are just churning the clock so much. It just feels like they are imposing their will on
teams through the run game and through their short passing and it just hasn’t taken off from an explosive passing standpoint, so when they play a team that can
move the ball on them through the air, it presents some challenges.”
</item 13>

<item 14>
Fantasy Football WR PPR Rankings Week 14: Who to start, best sleepers at wide receiver (Sporting News, 2023-12-07T22:11:00+00:00)
Bills

65 Tutu Atwell, Rams @ Ravens

66 Treylon Burks, Titans @ Dolphins

67 Josh Reynolds, Lions @ Bears

68 Nick Westbrook-Ikhine, Titans @ Dolphins

69 Cedric Tillman, Browns vs. Jaguars

70 Marquez Valdes-Scantling, Chiefs vs. Bills

71 Dontayvion Wicks, Packers @ Giants

72 Hunter Renfrow, Raiders vs. Vikings

73 Darnell Mooney, Bears vs. Lions

74 Skyy Moore, Chiefs vs. Bills

75 Kalif Raymond, Lions @ Bears

76 A.T. Perry, Saints vs. Panthers

77 Cedrick Wilson, Dolphins vs. Titans

78 Trenton Irwin, Bengals vs. Colts

79 Michael Gallup, Cowboys vs.
</item 14>

<item 15>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
With upside an issue, think of Howell as a sleeper with 20-point potential. I'd rather start Jordan Love, Jared Goff or Justin Fields, but taking Howell over
Dak Prescott and Joe Burrow isn't crazy given their matchups and/or situations.

LAST WEEK: Bounced back from a horrid four-INT loss in Week 3 to complete nearly 71% of his throws for 290 yards with one touchdown and a very clutch 40 rushing
yards at Philly. This was the most efficient game of his young career, but it was also the busiest game of his career as he threw 41 passes and ran six times.
Playing into overtime helped his cause.

HOWELL: Has one game out of five as a pro with multiple passing touchdowns, and two others with one rushing and one passing score.

BEARS: Are one of the easiest matchups for a quarterback.
</item 15>

<item 16>
Seahawks-Cowboys Fantasy Start 'Em Sit 'Em Week 13: Should you start Zach Charbonnet, Jake Ferguson on TNF? (Sporting News, 2023-11-30T21:31:00+00:00)
This is the good advice that you should take: Be wary of anyone who's rushed for just 47 yards two straight weeks despite getting significant duty with Kenneth
Walker III (oblique) on the shelf. Charbonnet's also not doing much in the passing game, and this is as bad of a matchup as San Francisco was last week. You
should do better, even in a big bye.

WEEK 13 FANTASY ADVICE:

Sleepers | Busts | Projections | Start-sit

Start: WR DK Metcalf

Metcalf can flash big plays and stay involved in games...until he disappears when Smith can't get the ball to him. Smith might be judicious about throwing his
way with second-year corner sensation DaRon Bland in coverage. That said, you simply can't sit DeKaylin Zacharius against anyone because of his big-game
ability.
</item 16>

<item 17>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
• Detroit Lions: Have they fixed their defense?

What I think: The Lions are 11.3 EPA per game better on defense from last season to this season, the second-largest gain for any team since last season. The
schedule has something to do with that, but the 2022 defense was so bad, it couldn’t stop Carolina. Detroit will win the NFC North and return to the playoffs,
which will make this season successful no matter what happens from there. But we won’t find out until the postseason just how much better the defense might be,
because the remaining schedule features so many weak offenses. That includes Chicago twice, Green Bay, Denver and Las Vegas.

Exec comment: “Yes, I do buy them. This is a league full of teams who do not really know who they are week to week. Detroit knows who they are, and they play to
their identity. Anytime you know who you are and play to that style, you have a chance to be dangerous.”
</item 17>

<item 18>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Maybe the Patriots will turn to another running back in hopes of finding anything that can help take pressure off of their depleted passing game. I can't
recommend Stevenson as a start until we see proof of him playing well -- a favorable road matchup alone isn't enough. I'd rather start Jerome Ford, Zack Moss
and D'Onta Foreman.

LAST WEEK: Was the first time Stevenson did not have 16 or more touches in a game. He had eight carries and no receptions. He also played a season-low 50% of
the snaps but did handle 10 of 16 snaps on third/fourth downs. Stevenson started and played the first two series, then Elliott started off the next two series,
but they rotated in and out for each other the whole game. Elliott continued to be the Patriots RB of choice in the two-minute offense to end the first half.

STEVENSON: Nothing has changed in terms of his efficiency.
</item 18>

<item 19>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
SINCE CHUBB GOT HURT: Ford has averaged 4.3 yards per rush and 7.7 yards per catch with three total touchdowns (including the catch he had on the play after the
Chubb injury). His 69-yard cross-field run at Pittsburgh has certainly helped his numbers out; without it he has zero touches of 20-plus yards and his only run
for more than 10 yards came with a holding penalty.

SNAPS: Ford has yet to dominate snaps at running back for the Browns, playing right around 60% in Weeks 3 and 4. In fact, Ford does not have more than 14
touches in a single game since taking over for Chubb, but it's been just two games.

HERE COME THE 49ERS: On the year they've held enemy running backs to 3.7 yards per carry with an explosive run rate of 1.7% (which somehow is only second-best
in football).
</item 19>

<item 20>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
They were even less kind to Geno Smith, and this week shouldn't be much different. Tack on the tough assignment in Stephon Gilmore in coverage (unless the
Cowboys use shadow coverage for the first time this year), and Lockett could be in for another lean night. I don't mind him as a WR3 over Drake London, DeAndre
Hopkins and Diontae Johnson, but I'd start Rashee Rice and Adam Thielen over Lockett.

Sit Him (Lineup Decisions) Projections powered by Sportsline Jake Ferguson TE DAL Dallas • #87

Age: 24 • Experience: 2 yrs.
</item 20>

<item 21>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
It was also his third game out of four with four or fewer targets.

BOOM/BUST INDEED: Davis has a massive ADOT of 16.8 yards (top-10 among 96 receivers with at least 10 targets this season), but he also has a minuscule target
share of 13.6% and a target per route run rate of 13.4% (86th out of those 96 receivers). He's clearly a role player with a big-time skill-set that isn't leaned
on too much.

JAGUARS: Statistically are top-three in catch rate allowed to wideouts on throws of 15-plus Air Yards (29.4%) with seven passes defensed, but dead-last in yards
per catch (43.8!) and YAC/reception (15.0!) on those passes that are completed. They have done a nice job staying close in coverage on those throws.
</item 21>

<item 22>
Fantasy Injury Updates Week 10: News on Justin Jefferson, Ja'Marr Chase, T.J. Hockenson & Curtis Samuel (Sporting News, 2023-11-11T21:17:00+00:00)
Jefferson (hamstring) is officially listed as "questionable" for Sunday's game against the Saints. Kickoff is slated for 1 p.m. ET, but fantasy owners won't
have to wait long for news on the star receiver. In order to be eligible to play, Jefferson will need to be activated by 4 p.m. ET on Saturday. Earlier in the
week head coach Kevin O'Connell said that it would be "a little aggressive" for Jefferson to get back on the field this week. However, the receiver's three
straight limited practices were enough for the team to at least weigh the decision, but thankfully, an early answer awaits.

WEEK 10 FANTASY ADVICE:

Sleepers | Busts | Projections | Start 'em, sit 'em

Jefferson's fantasy outlook is always through the roof, but it will be interesting to see if that changes with Josh Dobbs under center instead of Kirk Cousins.
</item 22>

<item 23>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
Weekly Breakdown MATCHUP @ DAL DAL -9 O/U 47.5 OPP VS WR 10th PROJ PTS 10.6 WR RNK 31st YTD Stats REC 54 TAR 79 REYDS 575 TD 4 FPTS/G 12.5 Lockett has
seven-plus targets in four of his past five, but he still doesn't have as many as Metcalf's gotten in those games. He also doesn't see nearly as many deep
throws as Metcalf -- literally two targets in his past two games traveled 15 or more Air Yards. Obviously he has potential to always pop off for a big game like
he did against a tough Browns defense five weeks ago, but recent matchups against the Niners, Rams and Ravens weren't kind to Lockett. They were even less kind
to Geno Smith, and this week shouldn't be much different.
</item 23>

<item 24>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Start 'em 10.0-7.00 6.99 - 5.01 5.00 - 0 Sit 'em

Sit Him (Lineup Decisions) Projections powered by Sportsline Jaleel McLaughlin RB DEN Denver • #38

Age: 23 • Experience: Rookie Weekly Breakdown MATCHUP @ KC KC -10.5 O/U 47 OPP VS RB 6th PROJ PTS 11.8 RB RNK 26th YTD Stats RUYDS 160 REC 7 REYDS 46 TD 3
FPTS/G 9.3 There isn't a Broncos running back you'll have much confidence in starting because they'll all split the proverbial pie too much. I'd start
McLaughlin over Williams, but I would rather start Brian Robinson, Alexander Mattison, Rachaad White, Jerome Ford and Rhamondre Stevenson.
</item 24>

<item 25>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
They also blitz at about the league average rate. In theory this should not be a difficult matchup for Prescott, but

KELLEN MOORE: Prescott's QB coach and/or playcaller for the prior five seasons will be coaching the Chargers offense on Sunday, but he's sure to have spilled
the beans on Prescott's tendencies. We've seen offensive coordinators come back to wreck their old teams all the time and could see it again on Sunday.

FANTASY: The only quarterback to not get at least 22 Fantasy points against the Chargers was Raiders rookie Aidan O'Connell.
</item 25>

<item 26>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Fantasy Football is all about the matchups. Even though you drafted your team with certain hopes and intentions, your weekly lineup decisions shouldn't be
determined by the order you picked your players in. You need to check who your players play and make sure you've got the right guys in -- and the wrong guys
out.

It's too early to be absolutely sure on which matchups will be easy and which ones will be tough, but we can take some educated guesses based on healthy
personnel, defensive schemes, track records and key details of offenses. The things we know can help us minimize the impact of the things we don't know. This
should lead to better decisions being made.

We'll go through every game and highlight the players who aren't obvious starts and sits (because you don't need to be told to start Justin Jefferson). You
should feel more comfortable starting or sitting players based on the information given, and feeling comfortable with your Fantasy lineup before the games start
is the best feeling in the world.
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
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
There's nothing to suggest Moss is struggling, which means his playing time doesn't figure to dwindle.

THIS WEEK: Colts coach Shane Steichen said he's ramping up Taylor's workload in practice, and the official team website believes Taylor's snap share will
increase both this week and as the season goes on. But Moss still figures to be the lead back and handle a majority of high-value touches.

JAGUARS: Last week's showing against a Bills run defense that was disinterested in running the ball helped push their run defense numbers to new heights. On the
season they've given up one touchdown on the ground, 3.6 yards per carry, a 6.0% explosive run rate and 2.27 yards after contact per rush to running backs. Only
the explosive run rate doesn't register among the top-six across the league.
</item 28>

<item 29>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
I'd rather start Breece Hall, Rhamondre Stevenson, Dameon Pierce and Jaleel McLaughlin (if Javonte Williams sits out).

LAST WEEK: Harris had his first game with over 100 total yards against the Texans and averaged 5.1 yards per rush, just shy of the season-high he technically
had on six carries against the 49ers in Week 1. A 32-yard reception helped him cross the triple-digit barrier.

HARRIS: This might shock you, but Harris is averaging 4.3 yards per run this year with a 12.2% explosive run rate. Would you believe the explosive run rate,
which reflects the frequency of his 12-plus-yard runs, is fifth-best among 44 qualifying running backs?! He's also 13th in avoided tackle rate and top-10 in
yards after contact per carry at 3.53.

TOUCHDOWNS: Harris has zero.
</item 29>

<item 30>
North Texas vs. SMU odds, props, predictions: Red hot Mustangs could overpower not-so-Mean Green (Sporting News, 2023-11-07T21:01:59+00:00)
The Mustangs own a five-game winning streak, and in his past four games Stone has thrown 122 passes, 10 for touchdowns and none for interceptions. He’s also run
it in twice.

He threw for 300 yards against Prairie View A&M, and in this golden four-game stretch he’s accumulated 1,171 aerial yards.

Receivers RJ Maryland and Jordan Hudson have five TD catches apiece, and Roderick Daniels Jr. has four. Three others have two. Jaylan Knighton (511 yards, four
TDs) paces the ground game.

However, Stone’s sterling development might have found a speed bump last week at Rice when he left early in the fourth quarter after getting hit hard. He zipped
to the locker room and returned, minus his helmet.

If concussion protocol restricts him from playing Friday, look for redshirt freshman Kevin Jennings to start for SMU.
</item 30>

<item 31>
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
</item 31>

<item 32>
Fantasy Football WR PPR Rankings Week 14: Who to start, best sleepers at wide receiver (Sporting News, 2023-12-07T22:11:00+00:00)
Colts

50 Odell Beckham Jr., Ravens vs. Rams

51 Jonathan Mingo, Panthers @ Saints

52 Jameson Williams, Lions @ Bears

53 Xavier Gipson, Jets vs. Texans

54 Jalen Guyton, Chargers vs. Broncos

55 Darius Slayton, Giants vs. Packers

56 Quentin Johnston, Chargers vs. Broncos

57 Trey Palmer, Buccaneers @ Falcons

58 K.J. Osborn, Vikings @ Raiders

59 JuJu Smith-Schuster, Patriots @ Steelers

60 DJ Chark, Panthers @ Saints

61 Wan'Dale Robinson, Giants vs. Packers

62 Khalil Shakir, Bills @ Chiefs

63 Alec Pierce, Colts @ Bengals

64 Justin Watson, Chiefs vs.
</item 32>

<item 33>
Cowboys vs. 49ers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-08T22:47:03+00:00)
Not allowing even a field goal is a huge win for Dallas.

8:56 p.m. — The 49ers are excelling on third down early in this game, and Purdy flips it to Kyle Juszczyk to keep the Niners' drive alive on 3rd & 1.

8:54 p.m. — Now Kearse lines up offsides... That extends the drive for the 49ers, who aren't moving as freely as they were on that opening drive.

8:50 p.m. — Jayron Kearse comes through with the Cowboys' first sack of the night, but Deebo Samuel makes up 11 of the 12 yards San Francisco needs on the next
play.

8:46 p.m. — There's the first catch of the night for Lamb, but he doesn't get the first down and Dak Prescott is sacked by Nick Bosa to quickly end the drive.
This 49ers defense has picked up right where it left off against the Cowboys in January.
</item 33>

<item 34>
Fantasy Football RB PPR Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:09:00+00:00)
Rams) and think he has the potential to smash Los Angeles at home this week. The speedster has quietly racked up over 300 yards and two TDs over the Ravens'
past four games, and with Lamar Jackson facing Aaron Donald and a still-talented pass-rush, John Harbaugh's squad might turn to the rookie to move the chains
between the 20s. All we need is one or two big chunk gains to make him a worthwhile start — he can run friggin' 22 miles per hour!

WEEK 14 DFS:

DK lineup | FD lineup | Best values | Best stacks

Who are the biggest potential fantasy RB busts in Week 14?

While he just barely cracks our top 25 thanks to his passing-down usage, James Cook (@ Chiefs) doesn't thrill us at Arrowhead against the pissed-off defending
champs.
</item 34>

<item 35>
Fantasy Football QB Rankings Week 14: Who to start, best sleepers at quarterback (Sporting News, 2023-12-07T22:06:00+00:00)
Not far behind sits Tua Tagovailoa (vs. Titans), who shredded the Commanders' defense to the tune of 280 yards and two TDs in Sunday's blowout. Another juicy
matchup awaits against a lackluster Tennessee coverage unit. Dak Prescott (vs. Eagles) remains a top-three play in Sunday's rematch versus the Eagles, a team he
torched for 374 yards and three TDs in a narrow 28-23 loss in Week 9.

Jalen Hurts (@ Cowboys) and the Eagles look to get back on track in a pivotal NFC East clash in Dallas, facing a Cowboys defense that let Geno Smith post
top-end QB1 numbers against them last week. Patrick Mahomes (vs. Bills) is in line to put up strong numbers in a potential shootout against Buffalo, and
although his receiving corps has its issues, the reigning MVP is still a top-five play this week.

Lamar Jackson (vs.
</item 35>

<item 36>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
The hope is we keep seeing that for Smith, especially if the game is competitive like most Falcons games tend to be. He certainly hasn't done anything to lose
his role. I don't mind chancing it with Smith as a streaming tight end, though I just don't have the conviction to start him over Pitts.

LAST WEEK: Was the second time in three weeks where Smith outproduced Pitts, but the first time it was so lopsided. The difference in snaps played and routes
run is marginal -- Pitts did more of both -- but Smith is taking advantage of shorter routes with a quarterback who doesn't like to challenge downfield all that
much. What's more, Smith averaged more yards per catch not just in Week 4 but also in Week 2, and he was behind Pitts by less than a yard in Week 3 when both
had at least eight targets.

FILM ON PITTS: There's no change in his explosiveness whatsoever.
</item 36>

<item 37>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
It was the first time he had a double-digit ADOT and more than six targets. He lined up wide on the majority of snaps (66.7%) and hitches were still his route
of choice but there was more diversity there than before. It's also notable Flowers did this while sharing the field with Odell Beckham and Rashod Bateman back
on the field.

TITANS: Run defense started the season strong but got smashed last week by Zack Moss and the Colts to the tune of 6.3 yards per carry and four explosive runs
(they had allowed two total headed into the game). Moss beat a stacked box on his 56-yard TD scamper. And even when Richardson wasn't on the field the Colts
averaged 4.7 yards per run against Tennessee.
</item 37>

<item 38>
Fantasy Football RB Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:07:00+00:00)
Christian McCaffrey (vs. Seahawks in Week 14) retains his spot at No. 1, especially considering he's playing at home against a Seattle team he just roughed up
for 139 yards and two TDs on Thanksgiving. We're also sticking with Austin Ekeler (vs. Broncos) even though he has managed just 2.99 yards per carry since
returning from injury just eight games ago. If Denver's abysmal run D doesn't cure what ails him, Ek's getting demoted for the fantasy playoffs.

Travis Etienne Jr. (@ Browns) draws a tough matchup on paper, but the Rams' Kyren Williams (@ Ravens) might beg to differ. Williams put 112 total yards and a TD
on Cleveland in Week 13, and with Etienne's usage rate and the Jags hitting their stride offensively as of late, we're confident in the third-year back's
ranking at No. 3.
</item 38>

<item 39>
Fantasy Football RB Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:07:00+00:00)
Good luck, check back often, and enjoy the remainder of the first week of December!

Which RBs are on bye in Week 14?

After a six-team byepocalypse in Week 13, only the Cardinals and Commanders will be off this coming weekend. That takes lead backs Brian Robinson Jr. and James
Conner off the table, plus Antonio Gibson for those in deep leagues.

WEEK 14 STANDARD RANKINGS:

QBs | WRs | TEs | D/STs | Kickers

One thing that stinks for fantasy is that both Washington and Arizona have been defensive turnstiles. Many of the stud running backs have tough matchups in Week
14, but it's only right that many of the elite backs must beat the best defenses to lift fantasy squads to the big dance.

WEEK 14 PPR RANKINGS:

QBs | RBs | WRs | TEs | D/STs | Kickers

Who are the best fantasy RBs in Week 14?
</item 39>

<item 40>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
Can't say the same against the run as the Redbirds rank in the bottom five in pretty much every single run defense metric except yards after contact per rush
(where they're league average). A running back has scored 17 or more PPR points in four of their past five against the Cardinals, and eight in 12 games have hit
at least 15 PPR points. With Pickett nursing an ankle injury we could see the Steelers run the ball aplenty.
</item 40>

<item 41>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
It's been a journey back. He's going to get there."

FILM ON SMITH: From what I see, Smith is running shorter routes and is getting open faster than Pitts. That's earned him some targets from Ridder, who seemed to
have better timing with Smith than Pitts. Smith is not drawing any kind of tight coverage like Pitts either, mostly because he's staying closer to the line of
scrimmage. But after the catch Smith has been a handful, breaking three tackles just last week and picking up extra yards with it. He's not fast, but he's
faster than Pitts, and for at least last week and Week 2 it changed the calculus for how the Falcons divvied up targets.

TEXANS: Have had a bundle of troubles with tight ends, giving up an 84% catch rate and 6.76 YAC/reception to the position, both bottom-six in the league.
</item 41>

<item 42>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Only Joshua Dobbs, who ran for 55 yards, has scored double-digit Fantasy points against the Niners (18 points). Not that the Cowboys have been tested much --
Daniel Jones, Zach Wilson and the Patriots QBs are the other guys they've man-handled.

O-LINE: San Francisco has allowed a pass rush pressure on 36.4% of their snaps, which sounds like a lot but it's just a shade worse than league average. That
number is weighted by the Giants' decision to blitz on 84.6% of Purdy's dropbacks in Week 2, creating an inflated pass rush pressure rate. Despite the Giants'
efforts, Purdy still threw for 310 yards and two touchdowns in a game he didn't have Brandon Aiyuk in.

COWBOYS: Have become one of the most aggressive defenses in the league, ranking third from the bottom in zone coverage snaps.
</item 42>

<item 43>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Sit Him (Lineup Decision) Projections powered by Sportsline Tank Dell WR HOU Houston • #13

Age: 24 • Experience: Rookie Weekly Breakdown MATCHUP @ ATL ATL -2 O/U 41.5 OPP VS WR 8th PROJ PTS 11 WR RNK 27th YTD Stats REC 16 TAR 24 REYDS 267 TD 2 FPTS/G
14 Dell's upside for one huge catch keeps him in play as a middle-of-the-pack flex, but you should be willing to consider other receivers with safer floors and
nearly as much upside. And if the game is low-scoring or a one-sided win for Houston (don't laugh, they just did it last week), it further lowers Dell's
ceiling. I'd rather start Romeo Doubs, Christian Watson and Adam Thielen.

LAST WEEK: The Texans didn't need him!
</item 43>

<item 44>
Cowboys vs. 49ers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-08T22:47:03+00:00)
Jerry Jones said earlier in the week that Sunday night's game would show him how the Cowboys stack up against the NFL's best.

The answer? Not very well.

Everything that could go wrong for Dallas on Sunday did go wrong, in a game that confirmed a 49ers team that ended the Cowboys' season in each of the last two
years remains a level above its NFC counterpart.

The 49ers carved up Dallas' defense on the opening drive, and that was a sign of what was to come. Brock Purdy threw four touchdowns in the 42-10 rout,
including three to George Kittle. Christian McCaffrey scored a touchdown for a 14th consecutive game as all of San Francisco's offensive weapons got involved.

MORE: Comparing stats for NFC stars Nick Bosa, Micah Parsons

Defensively, the 49ers were relentless. Nobody had a larger impact than Fred Warner, who finished the night with an interception, sack and forced fumble in a
swarming performance.
</item 44>

<item 45>
Prisco's Week 12 NFL picks: Jaguars beat Texans in AFC South battle, Saints get key divisional win vs. Falcons (CBSSports.com, 2023-11-23T21:30:38+00:00)
Dak Prescott plays well again. Cowboys roll.

Pick: Cowboys 32, Commanders 16 (Result: Cowboys 45-10)

Thursday, 8:20 p.m. ET (NBC, fubo)

This is a huge division game for two teams that have had a good rivalry over the past decade. The Seahawks are coming off a bad loss to the Rams, while the
49ers are coming off two dominant victories. Geno Smith is banged up, so his health is key. The 49ers have the look of a Super team again. They show it here.

Pick: 49ers 28, Seahawks 19 (Result: 49ers 31-13)

Friday, 3 p.m. ET (Amazon Prime Video)

This Friday game the day after Thanksgiving isn't what it was expected to be with the Jets being an offensive disaster.
</item 45>

<item 46>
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
</item 46>

<item 47>
Fantasy Football WR PPR Rankings Week 13: Who to start, best sleepers at wide receiver (Sporting News, 2023-11-29T20:27:00+00:00)
Falcons

13 Calvin Ridley, Jaguars vs. Bengals

14 Cooper Kupp, Rams vs. Browns

15 DeVonta Smith, Eagles vs. 49ers

16 DK Metcalf, Seahawks @ Cowboys

17 Chris Olave, Saints vs. Lions

18 Deebo Samuel, 49ers @ Eagles

19 DeAndre Hopkins, Titans vs. Colts

20 Courtland Sutton, Broncos @ Texans

21 Christian Kirk, Jaguars vs. Bengals

22 Terry McLaurin, Commanders vs. Dolphins

23 Nico Collins, Texans vs. Broncos

24 Rashee Rice, Chiefs @ Packers

25 Puka Nacua, Rams vs. Browns

26 Chris Godwin, Buccaneers vs. Panthers

27 Marquise Brown, Cardinals @ Steelers

28 Christian Watson, Packers vs. Chiefs

29 Adam Thielen, Panthers @ Buccaneers

30 Romeo Doubs, Packers vs.
</item 47>

<item 48>
Fantasy Football RB PPR Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:09:00+00:00)
Spears contributed 20 yards on the game-tying drive in the fourth quarter and another 27 yards in OT, but Mike Vrabel's squad ultimately lost. In what should be
a high-scoring game against the Super Bowl-hopeful 'Fins, we like Spears to be busy as rookie QB Will Levis's top check-down option -- assuming Henry
(head/neck) is out, of course.

Ezekiel Elliott (@ Steelers) is another potential fill-in who should produce at least flex-worthy stats this week. With Rhamondre Stevenson (ankle) on the
shelf, Elliott could see 20 touches. Similarly, Kenneth Gainwell (@ Cowboys) and Roschon Johnson (vs. Lions) could see big upticks in touches if D'Andre Swift
and D'Onta Foreman can't suit up, but we're not as confident those backs can produce given their matchups.
</item 48>

<item 49>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
Weekly Breakdown MATCHUP vs CAR TB -5.5 O/U 37 OPP VS WR 15th PROJ PTS 12.5 WR RNK 32nd YTD Stats REC 53 TAR 82 REYDS 606 TD 1 FPTS/G 11.2 Remember when Chris
Godwin was known for being a super-reliable SLOT receiver? Those were the days. This season he's lined up wide on 68% of his snaps. Can't help but think that's
caused the massive change in his production this year -- that and his quarterback isn't a serial slot-targeter (or a Hall of Famer). Godwin's been under 60
yards in five straight, hasn't had a game with even 10 PPR points since Week 8 and has one touchdown on the year despite being tied for 12th among all NFL
players in end-zone targets with nine.
</item 49>

<item 50>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
He's still worth trotting out there over Logan Thomas, Dallas Goedert and Cole Kmet, but keep expectations around 70 yards on six catches.

LAST WEEK: Came alive against the Texans' zone-heavy defense with season-highs in targets (11), catches (seven) and yards (87). This was his second game of his
last three where his target share was over 23%. It was nice to see him as a key part of the offense, but I can't help but notice he played a season-low 53% of
the snaps.

FILM: Two things helped Pitts out: One, he looked a little quicker off the snap and a little faster when running straight. He's still lumbering when he changes
directions in his routes but perhaps he's slowly getting healthier. Two, Desmond Ridder seemed very comfortable throwing into tighter windows to Pitts in zone
coverage as the two had some good timing down, mainly on dig and out-breaking routes.
</item 50>

<item 51>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
0-7.00 6.99 - 5.01 5.00 - 0 Sit 'em

The Lions need an answer for their ugly pass defense -- since their Week 9 bye they've been mostly great against the run (3.1 yards per carry allowed, one RB to
get 15-plus PPR points) but they rank bottom-six in completion rate allowed (68.4%), yards per attempt allowed (8.0), passing ADOT against (8.84 yards) and
defensive Expected Points Added (EPA) per dropback (-0.40, which is league-worst). And of their second-most eight passing touchdowns given up in three games,
five have come on passes of 15-plus Air Yards, which is tied for most in the league. They should catch a break with field stretcher Rashid Shaheed (thigh)
missing the matchup for New Orleans; Chris Olave looks like he will play.
</item 51>

<item 52>
DraftKings Picks Week 14: Best NFL DFS lineup advice for daily fantasy football tournaments (Sporting News, 2023-12-07T22:18:00+00:00)
Because we splurged for McCaffrey and Kamara, we had to sacrifice salary elsewhere, and London is a high-upside option even in an offense that doesn't throw the
ball with efficiency.

WR Jaxon Smith-Njigba, Seahawks @ 49ers ($4,100). Is a takeover underway in the Seahawks offense? Smith-Njigba is coming off a game against the Cowboys that saw
him collect seven-of-11 targets for 62 yards. It's a step up from a disappointing outing against San Francisco, but Tyler Lockett's involvement seems to be
lessening as of late with the rookie stepping up. It wasn't a great day for the Seattle offense on Thanksgiving against the Niners, but the Seahawks should put
up a better effort against a divisional opponent they know so well. If they're trailing, JSN should see action with a negative game script.
</item 52>

<item 53>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Only the explosive run rate doesn't register among the top-six across the league.

Start Him In PPR (Lineup Decisions) Projections powered by Sportsline Michael Pittman WR IND Indianapolis • #11

Age: 26 • Experience: 4 yrs. Weekly Breakdown MATCHUP @ JAC JAC -4 O/U 45.5 OPP VS WR 18th PROJ PTS 13.1 WR RNK 21st YTD Stats REC 31 TAR 46 REYDS 297 TD 1
FPTS/G 13.7 If you're starting Pittman you're banking on him and Minshew landing on the same page a bunch. It also helps the cause that the Jaguars aren't
exactly terrible against the run (3.6 yards per carry allowed), meaning that the Colts can't easily dominate on the ground for four quarters.
</item 53>

<item 54>
Fantasy Football WR PPR Rankings Week 13: Who to start, best sleepers at wide receiver (Sporting News, 2023-11-29T20:27:00+00:00)
With the Ravens, Bills, Vikings, Raiders, Giants, and Bears idle in Week 13, that means Davante Adams, Stefon Diggs, Justin Jefferson, DJ Moore, Zay Flowers,
Jakobi Meyers, and Jordan Addison are among the most notable wideouts omitted from our rankings. Deep-league owners will also be without Odell Beckham Jr., K.J.
Osborn, Gabe Davis, Jalin Hyatt, and Khalil Shakir.

WEEK 13 PPR RANKINGS:

QBs | RBs | TEs | D/STs | Kickers

Unfortunately, we also won't get to pick on the poor WR defenses of the Giants and Vikings, but it's a relief to see the Ravens' shut-down secondary on the
sidelines.

WEEK 13 STANDARD RANKINGS:

QBs | RBs | WRs | TEs | D/STs | Kickers

Who are the best fantasy WRs in Week 13?
</item 54>

<item 55>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
He is regulated to pass from the pocket, but you are taking away the biggest weapon the offense had when you do that. Odell (Beckham) is not that guy anymore.
Who are you truly afraid of on that offense? Nobody but Lamar, and if you are not using Lamar in a certain capacity, he becomes just like the rest of these
quarterbacks around the league — hit or miss.”

• Jacksonville Jaguars: Are they ready for prime time?

What I think: Trevor Lawrence’s knee injury was the big concern coming out of Sunday. If he’s out, expectations shift dramatically. More than the other AFC
contenders, the Jaguars seem early in their life cycle, still finding their way. That makes them a little harder to trust in big spots but also leaves greater
space for growth. Let’s hope those test results on Lawrence’s knee come back clear.

Exec comment: “I like Jacksonville. Doug (Pederson) has a championship pedigree. This team is relatively young. They are scrappy.
</item 55>

<item 56>
Fantasy Football RB Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:07:00+00:00)
Eagles

59 Samaje Perine, Broncos @ Chargers

60 Matt Breida, Giants vs. Packers

61 Chase Edmonds, Buccaneers @ Falcons

62 Boston Scott, Eagles @ Cowboys

63 Jamaal Williams, Saints vs. Panthers
</item 56>

<item 57>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
I'd expect that to be out the window now -- Flacco wasn't shy about chucking the rock deep with the Jets, attempting passes of 15-plus Air Yards on 20 percent
of his throws, and he had no problem focusing on one primary receiver (Garrett Wilson had 8, 14 and 11 targets in Flacco's starts). The hope is that both Flacco
and Cooper are experienced and capable enough to develop rhythm to salvage the Browns passing game. It's the only thing to buy into here as the Rams have
allowed the 12th fewest Fantasy points to wide receivers on the season and happen to have done well against deep throws against wide receivers (40% completion
rate allowed, two touchdowns, both top six on the season). Cooper's volume should hopefully push him to a decent Fantasy stat line. I'd give him a whirl over
Terry McLaurin, Marquise Brown and Diontae Johnson.
</item 57>

<item 58>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
But there's something else -- Love was pass rush ignorant, meaning he didn't let the Lions' pressure scare him, even if it did wind up overwhelming him for some
early-game sacks.

RAIDERS: Deserve credit for trying -- in the past two weeks they lead the NFL in pass rush pressure rate and are 10th in blitz rate. Playing weaker offensive
lines in Pittsburgh and L.A. have helped boost those numbers, but quarterbacks are still finding success to the tune of 13.9 yards per catch and 7.07
YAC/reception over those two games, both bottom-three in the league. And, both quarterbacks the Raiders played in Weeks 3 and 4 each posted at least 22 Fantasy
points (Kenny Pickett, Justin Herbert without his second-best receiver and without his top running back).

RAIDERS: The hunch is the Raiders will keep bringing the blitz and play a lot of gutsy man coverage behind it.
</item 58>

<item 59>
Fantasy Football RB Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:07:00+00:00)
The injury highlights the importance of handcuffs, as Zack Moss has put up multiple top-10 performances with and without Taylor this season.

Seattle's Kenneth Walker III (oblique) missed Week 12 and 13, and we're not confident in his ability to suit up against the hard-hitting 49ers coming off a big
win in Philly. Backup Zach Charbonnet exited early because of a knee injury against the Cowboys, putting his status in doubt, too. If both are out, DeeJay
Dallas would start and lead the backfield in touches.

Green Bay's Aaron Jones has a sprained MCL, and sources have revealed that the Packers continue to consider him week-to-week. He only logged four carries before
sustaining the injury in Week 11, then he sat for the Packers' Thanksgiving Day tilt with the Lions and their Sunday Night Football win over Kansas City. Why
rush him back if Green Bay is already winning games?
</item 59>

<item 60>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
PURDY: Has hit at least 20 Fantasy points in 8 of his 9 regular-season starts, and it really should be 9 for 9 because of that first touchdown that was ruled a
lateral back in Week 2. If you include the two playoff games he completed, Purdy has delivered at least 20 in 9 of 11 games. And in 5 of those 9 he hit at least
23 Fantasy points including each of his past two games.

COWBOYS: Dallas' defense lost top cornerback Trevon Diggs and they're still red hot. They lead the league in pass rush pressure rate this season (55.6%) and
they're in the top-10 in blitz rate (31.9%). It's that pressure that's helped the Cowboys rank in the top-five in completion rate allowed (57.4%), passing
touchdowns allowed (two) and missed tackles on pass plays (just five, that's best in football).
</item 60>

<item 61>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
The uncertainty of how the Panthers will operate moving forward with Brown basically calling the offense without any oversight keeps these players are risky
Fantasy propositions, though it helps a lot that the Buccaneers are dealing with injuries that hurt their run defense (Lavonte David and Devin White will miss
the game) and keep their pass defense from improving (Jamel Dean will miss the game).
</item 61>

<item 62>
Christmas Day preview: 49ers, Ravens square off in potential Super Bowl sneak peek (Yardbarker, 2023-12-24T23:34:39+00:00)
The Ravens defense has allowed the fewest points per game this season (16.1) and second-fewest total yards (4,030), while San Francisco's unit ranks second in
points (16.7) and 10th in yardage (310 per game).

The 49ers defense might be slightly inferior statistically, but it could have more of an impact in this matchup. San Francisco has racked up an NFL-leading 25
turnovers and has given up the second-fewest rushing yards (1,252), which should help slow down the team with the league's most effective running game.
</item 62>

<item 63>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
By the end of the game McLaurin's body language seemed dispirited.

COMMANDERS: Throw to their wideouts on 58.7% of their targets, which is below league average (but not as bad as, say, the Falcons at 36.4%). What makes that
number worse is that McLaurin has just one more target (31) than Jahan Dotson (30), who has three more targets than Curtis Samuel (27). They're all nearly even
after five games and each of them has had a turn leading in targets at least once.

FALCONS: Are expected to play a heavy dose of zone coverage, if only because the Commanders have struggled to be explosive against zone coverage this year.
Atlanta also gave a full dose of snaps last week to outside cornerback Jeff Okudah, who wasn't flawless but does offer another sizable body to help against
stronger perimeter receivers. Between Okudah and A.J.
</item 63>

<item 64>
Fantasy Football Week 16 Wide Receiver Preview: Waiver adds, DFS plays, and more (CBSSports.com, 2023-12-19T20:51:32+00:00)
Projected stats for all starting quarterbacks are available at Sportsline.
</item 64>

<item 65>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
LAST WEEK: Was the benefactor of Dak Prescott taking what the Patriots defense gave him, mostly utilizing Ferguson as a short-area target to fire the ball to
when the pressure was quick off the snap. But there were a couple of throws where Prescott read the defense well and found Ferguson for pretty good gains. All
told Ferguson led the Cowboys with seven targets and seven catches for 77 yards in three quarters of work.

THIS WEEK: The 49ers figure to unleash its pass rush on Prescott with zone coverage behind it, which only makes sense given how Prescott has handled the pass
rush pressure this year. It should mean more short throws for Ferguson.

49ERS: Are tops in football in catch rate allowed to tight ends (48.6%) and YAC/reception allowed (1.29 yards). They're also top-five in yards per catch (7.1).
</item 65>

<item 66>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
His high-value touch share is the icing on the cake and hopefully can lead to him scoring just over 12 PPR points for the second week in a row. I'd take my
chances with him over low-upside running backs like Gus Edwards, Antonio Gibson and Jonathan Taylor (for now he's low-upside).

LAST WEEK: I surmised that Flowers would be targeted more if the Ravens run game couldn't get going. Sure enough, it didn't, and Flowers saw a season-high 11
targets at Pittsburgh. Unfortunately, Flowers underwhelmingly caught just five balls for 73 yards with two drops that would have pushed his yardage over 100 had
he held on to both targets.

AIR YARDS: Flowers was targeted downfield more last week than in any game this season with a 15.27 Average Depth of Target (ADOT). It was the first time he had
a double-digit ADOT and more than six targets.
</item 66>

<item 67>
Fantasy Football RB PPR Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:09:00+00:00)
WEEK 14 STANDARD RANKINGS:

QBs | RBs | WRs | TEs | D/STs | Kickers

Who are the best fantasy RBs in Week 14?

Christian McCaffrey (vs. Seahawks in Week 14) has given us no reason to stop believing in him as the best overall player in the NFL, so he stays atop this list.
Austin Ekeler (vs. Broncos) has started to give us some pause as of late, as he's averaged fewer than 3.0 yards per carry since coming off IR eight games ago,
but a juicy home matchup against Denver should be his get-right game. Clear skies ahead, Ek owners — the Broncos have surrendered the most PPR points in the NFL
to RBs, and L.A. faces them twice between now and the fantasy title week.

With Jacksonville playing very well over the past month, we're all-in on Travis Etienne Jr. (@ Browns) even in a tough matchup.
</item 67>

<item 68>
Fantasy Football WR PPR Rankings Week 14: Who to start, best sleepers at wide receiver (Sporting News, 2023-12-07T22:11:00+00:00)
What are the biggest WR injuries in Week 14?

In Week 13, Demario Douglas (concussion) and Rashid Shaheed (thigh) missed game action, and Tank Dell (leg), Amari Cooper (concussion), Christian Watson
(hamstring), and Marquise Brown (heel) exited early from their respective games.

UPDATE: Christian Kirk suffered a groin injury on Monday night, and he figures to be more doubtful than questionable for this week's game against Cleveland. If
he's out, Zay Jones and Tim Jones will see more targets, but with Trevor Lawrence (ankle) also hurt, it's tough to count on either.

UPDATE: Douglas (concussion) has been ruled OUT for Week 14.

As usual, we'll update these WR PPR rankings throughout the week, so check back for the latest player movement and analysis.
</item 68>

<item 69>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
They weren't awful against Dallas last week on a per-touch basis, but neither finished with more than 12 touches. Even worse, no Carolina back has enjoyed a
60-yard rushing game since Oct. 15. Bad offensive line, negative game scripts, awful coaching — it's all bad, man!

What are the biggest RB injuries in Week 12?

Second-year Seahawks back Kenneth Walker III suffered an oblique injury in Week 11 that the ever-hip Pete Carroll referred to as "legit." KW3 has a better
chance of missing multiple weeks than he does at suiting up for Seattle's Thanksgiving Day game against Fred Warner and the 49ers. If Zach Charbonnet somehow
finds himself on your waiver wire, an early Merry Christmas to you if you have the FAAB or a high waiver priority.

The hits just keep on coming for the Packers' Aaron Jones, who suffered a knee injury but seems to have at least caught a break in the sense that he didn't tear
his ACL.
</item 69>

<item 70>
NFL Week 13 injuries: Browns to start Joe Flacco with Dorian Thompson-Robinson out, Saints' Olave questionable (CBSSports.com, 2023-12-01T22:52:36+00:00)
Washington could be without its starting center this weekend as it plays host to Miami. Larsen, who missed Wednesday's practice due to a knee injury, was
limited on Friday and is officially listed as questionable. Meanwhile, the Commanders will play Week 13 without Forbes Jr., who has been sidelined since
suffering an elbow injury against the Giants in Week 11. Head coach Ron Rivera called the injury "significant" earlier this week.

Broncos at Texans (-3)

Denver's lone player with an injury designation for Week 13 is Mathis, who did not practice Friday after being limited on Thursday. Outside of him, the Broncos
are healthy heading into this matchup with Houston. Wideouts Jerry Jeudy (groin) and Marvin Mims Jr. (hamstring) were both full participants on Friday after
being limited on Thursday.

Dell logged back-to-back days as a limited participant in practice to end the week and is officially questionable.
</item 70>

<item 71>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
STEELERS: Run defense has improved considerably over their past two games, giving up just 3.5 yards per tote and 2.22 yards after contact per run against the
Raiders and Texans. That could open up more targets for Flowers.

STEELERS: Haven't seen many WR screens but the ones they've defended have yielded a pathetic 13.75 YAC/reception. This is an exploitable play for Flowers.

DEEP BALL: The Steelers haven't been so hot here either, allowing 16 of 33 targets of 15-plus Air Yards to be completed for 22.5 yards per catch and for three
touchdowns. This is an exploitable play for Flowers, who has caught 4 of 5 deep passes for a sizzling 136 yards.

HISTORY: In five career games against Pittsburgh, Lamar Jackson has thrown four career touchdowns. At least all of them went to his wideouts.
</item 71>

<item 72>
NFL Best Bets Week 9: Colts clobber Panthers, Dolphins drop Chiefs in Germany (Sporting News, 2023-11-03T20:56:00+00:00)
Expect more of the same from QB Justin Herbert and his stud back against the Jets, who have allowed 46 receiving yards per game to RBs (sixth-most in the NFL).
They'll try to shut him down this Sunday, but it would feel so empty without AE!

Jahan Dotson, WR, Commanders @ Patriots — OVER 45.5 receiving yards

We've come full circle with Dotson, who made our preseason sleepers column then faded into early-season obscurity only to emerge again over the past two weeks.
Curtis Samuel was clearly not right last week, and the second-year wideout more than made up for it. Dotson caught 8-of-10 targets for 108 yards and a TD, a
stellar encore to his Week 7 line of five catches for 43 yards. The banged-up Patriots defense will be primarily focused on stopping stud Commanders receiver
Terry McLaurin, which should open up plenty of opportunities for Dotson.
</item 72>

<item 73>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Weekly Breakdown MATCHUP vs JAC BUF -5.5 O/U 48.5 OPP VS WR 11th PROJ PTS 12.6 WR RNK 31st YTD Stats REC 12 TAR 18 REYDS 220 TD 3 FPTS/G 13 Until his role
changes, Davis will be the same kind of Fantasy option every week -- one big play and he's a stud, one or two misses and he's a dud. The Jaguars have done well
against deep-ball receivers but not enough to the point where benching Davis is a good idea. He's toward the top of the flex mix ahead of Tank Dell, Tutu
Atwell, Christian Watson and Jerry Jeudy.

LAST WEEK: Kept playing up to his boom/bust ceiling by catching a long touchdown. That's three straight games with a score. It was also his third game out of
four with four or fewer targets.
</item 73>

<item 74>
North Texas vs. SMU odds, props, predictions: Red hot Mustangs could overpower not-so-Mean Green (Sporting News, 2023-11-07T21:01:59+00:00)
By happy coincidence, no doubt for second-year SMU boss Rhett Lashlee, the defense has flexed over that span, yielding just 668 total yards, 39 total first
downs and a mere four TDs.

When last seen at Gerald J. Ford Stadium, two weeks ago, rain might have kept fans away as only 20,800 filled the 32,000-capacity barn for SMU’s 69-10
homecoming belting of Tulsa.

Stone, playing near where he was raised, threw touchdown strikes of 74, 62 and 17 yards. By halftime, it was 52-3, the most Division I points tallied in the
first 30 minutes this year.

The 6-foot-2 sophomore from Dallas has been heating up lately, perfect timing to continue improving SMU’s bowl prospects after a 2-2 start that included keen
tests (and defeats) at Oklahoma and TCU.
</item 74>

<item 75>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
And truthfully, the only quarters they've actually played heavy zone have been at the end of blowout wins over the Giants and Jets. If they keep that up they'd
look completely different than in their playoff meeting against Purdy in January when they played heavy zone for nearly 86% of their snaps.

PURDY: Has been sensational against both man and zone coverages this season. His completion rate and yards per attempt are noticeably higher against zone, but
four of his five passing touchdowns have come versus man coverage. However, Purdy's been at his worst when pressured (like most quarterbacks), completing 48.6%
of his throws for 5.6 yards per attempt with a gaudy 18.9% off-target rate.

LAST YEAR IN THE PLAYOFFS: The Cowboys pressured Purdy on 48.5% of his drop backs despite blitzing just 21.2% of the time.
</item 75>

<item 76>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Start 'em 10.0-7.00 6.99 - 5.01 5.00 - 0 Sit 'em

Sit Him (Lineup Decisions) Projections powered by Sportsline Terry McLaurin WR WAS Washington • #17

Age: 28 • Experience: 5 yrs. Weekly Breakdown MATCHUP @ ATL ATL -2.5 O/U 42.5 OPP VS WR 6th PROJ PTS 12.1 WR RNK 37th YTD Stats REC 25 TAR 31 REYDS 261 TD 1
FPTS/G 11.4 The only two games McLaurin posted good numbers in were Washington's 35-33 win over Denver in Week 2 and Washington's 34-31 OT loss to Philadelphia
in Week 4. This matchup has an over/under of 42.5 points, tied for fourth-lowest of the week.
</item 76>

<item 77>
Seahawks-Cowboys Fantasy Start 'Em Sit 'Em Week 13: Should you start Zach Charbonnet, Jake Ferguson on TNF? (Sporting News, 2023-11-30T21:31:00+00:00)
When the Seahawks and Cowboys meet in Dallas on "Thursday Night Football" to open NFL Week 13 (8:15 p.m. ET, Amazon Prime Video), it will be a prime-time
matchup featuring two potential playoff teams and plenty of key fantasy football start 'em, sit 'em question marks.

With a game total of 47.5 and the Cowboys favored by three field goals, it may be another rout for the home team against a weaker opponent. Dallas has some
red-hot fantasy assets, while Seattle's struggling offensive skill players might be best suited for fantasy benches.
</item 77>

<item 78>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
Fantasy Football is all about the matchups. Even though you drafted your team with certain hopes and intentions, your weekly lineup decisions shouldn't be
determined by the order you picked your players in. You need to check who your players play and make sure you've got the right guys in -- and the wrong guys
out.

It's too early to be absolutely sure on which matchups will be easy and which ones will be tough, but we can take some educated guesses based on healthy
personnel, defensive schemes, track records and key details of offenses. The things we know can help us minimize the impact of the things we don't know. This
should lead to better decisions being made.

We'll go through every game and highlight the players who aren't obvious starts and sits (because you don't need to be told to start Christian McCaffrey).
</item 78>

<item 79>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
Easy peasy!

Start 'em 10.0-7.00 6.99 - 5.01 5.00 - 0 Sit 'em

Both teams had a week of rest, so don't treat this like a typical Thursday game. But do expect the Cowboys defense to keep the pressure on Geno Smith and a
Seattle offense that's struggled to gain consistency over the last month. Smith actually did OK completing passes last week when pressured (60% completion rate)
but not at an efficient level (5.4 yards per attempt). Just two QBs have exceeded 250 yards and four QBs have thrown multiple touchdowns against Dallas this
year; I don't like Smith's chances to do either, which hurts any upside case for any Seahawks receiver. By the way, Curtis Samuel was the first receiver to get
100 yards on the Cowboys this year, and it took him 12 targets and 9 catches to get there.
</item 79>

<item 80>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Weekly Breakdown MATCHUP vs WAS ATL -2.5 O/U 42.5 OPP VS TE 10th PROJ PTS 10.3 TE RNK 9th YTD Stats REC 18 TAR 32 REYDS 208 TD 0 FPTS/G 7.8 If last week had
been Week 1 then I would have been encouraged by Pitts' performance and would probably keep expectations high. But we've seen four really measly weeks from
Pitts before Week 5, so forgive me for not rushing back to him as a must-start tight end. The truth is that the matchup is a little tougher for him and for
Ridder, plus teams have beaten the Commanders on deep shots to wide receivers, not lumbering tight ends, so I'm not convinced Pitts will maintain his target
share or develop more explosive plays.
</item 80>

<item 81>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
He also ducked under an end-zone target instead of leaping for it. It's worth noting that a 36-yard crosser he ran against the Chargers flies in the face of
this as he separated from man coverage with speed and technique, then turned upfield and ran outside before racing past a defender and diving for the pylon.

OSBORN: Has a 50% catch rate on the year and that includes whether he faces zone coverage or man coverage. He sees more targets per route run against man
coverage and averages more yards per catch and yards after catch against man coverage. Over his career, targets do seem to come more frequently against man
coverage and he has been more explosive with them.

BEARS: Play zone coverage at the fourth-highest rate of any defense this season (79.2%). And because Cousins is much more explosive of a passer against man
coverage, expect Chicago to keep up their zone defense.
</item 81>

<item 82>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Between Okudah and A.J. Terrell there isn't a matchup that's great for McLaurin.

McLAURIN: Has an impressive 91.3% catch rate versus zone coverage this year, but is averaging just 9.3 yards per catch with it on a sub-9.0 ADOT. His target
share is below 20% regardless of the kind of coverage he sees.

Start Him (Lineup Decisions) Projections powered by Sportsline Logan Thomas TE WAS Washington • #82

Age: 32 • Experience: 9 yrs. Weekly Breakdown MATCHUP @ ATL ATL -2.5 O/U 42.5 OPP VS TE 31st PROJ PTS 8.4 TE RNK 11th YTD Stats REC 18 TAR 25 REYDS 183 TD 2
FPTS/G 11.6 Streaming Thomas is worth the risk considering how the Falcons have let up numbers to tight ends.
</item 82>

<item 83>
Fantasy Football WR PPR Rankings Week 13: Who to start, best sleepers at wide receiver (Sporting News, 2023-11-29T20:27:00+00:00)
Jaguars

49 Robert Woods, Texans vs. Broncos

50 Jonathan Mingo, Panthers @ Buccaneers

51 Jameson Williams, Lions @ Saints

52 Zay Jones, Jaguars vs. Bengals

53 Tutu Atwell, Rams vs. Browns

54 Greg Dortch, Cardinals @ Steelers

55 Jalen Guyton, Chargers @ Patriots

56 Lynn Bowden Jr., Saints vs. Lions

57 Quentin Johnston, Chargers @ Patriots

58 Justin Watson, Chiefs @ Packers

59 Treylon Burks, Titans vs. Colts

60 Josh Reynolds, Lions @ Saints

61 Keith Kirkwood, Saints vs. Lions

62 Cedric Tillman, Browns @ Rams

63 Trey Palmer, Buccaneers vs. Panthers

64 A.T. Perry, Saints vs. Lions

65 Michael Gallup, Cowboys vs. Seahawks

66 JuJu Smith-Schuster, Patriots vs.
</item 83>

<item 84>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Sure, even including the Vikings. Doesn't mean it's not a good look.

NOT SURPRISINGLY: Sanders has two runs of 12-plus yards through four games -- and neither went more than 15 yards. It's not all on him -- the offensive line for
the Panthers barely gave him any daylight last week (and for much of the year) and defenses aren't yet scared of getting beat by Bryce Young's arm.

LIONS: Are a tough matchup, giving up 2.9 yards per rush to running backs on the season. That ranks top-three, as does their yards before contact allowed (0.49)
and runs of 10-plus yards allowed (three). Forgive them for the 2.38 yards after contact per rush allowed -- that's only fifth-best in the league. Only Kenneth
Walker, on the strength of two touchdowns, has had more than five non-PPR and nine PPR points against these Lions.
</item 84>

<item 85>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
On the flip side, three of the four quarterbacks Chicago faced found three touchdowns on their limited throws.

Start Him (Lineup Decisions) Projections powered by Sportsline Terry McLaurin WR WAS Washington • #17

Age: 28 • Experience: 5 yrs. Weekly Breakdown MATCHUP vs CHI WAS -6 O/U 44.5 OPP VS WR 19th PROJ PTS 15.2 WR RNK 21st YTD Stats REC 21 TAR 26 REYDS 212 TD 1
FPTS/G 12.1 The Commanders may wish to win this one with a big dose of the run game (Brian Robinson is a must-start), but if the Bears put up any offense at
all, McLaurin will be in position to put up nice numbers. He's a low-end WR2 worth the nod over George Pickens, Zay Flowers, Drake London and Jahan Dotson.
</item 85>

<item 86>
Christmas Day preview: 49ers, Ravens square off in potential Super Bowl sneak peek (Yardbarker, 2023-12-24T23:34:39+00:00)
The 23-year-old ranks first in the NFL in QBR (76) and touchdown passes (29) while ranking third in passing yards (3,795), all of which are especially
impressive considering he's coming off offseason elbow surgery.

Jackson might not be posting the ridiculous numbers he did during his 2019 MVP campaign, but the adjustment in his play style in his first season under OC Todd
Monken has led to sustainable, winning football. Nevertheless, Baltimore needs an upset win for Jackson to capture another MVP Award, as he has thrown for 3,105
yards and 17 touchdowns while adding 741 yards on the ground with five scores this season.

49ers RB Christian McCaffrey: If Purdy wasn't playing at such a high level — and the MVP wasn't a quarterback-driven award — it'd be difficult to argue against
McCaffrey taking home the honors.
</item 86>

<item 87>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
That included in the second half when he saw one target and couldn't catch it. He definitely wasn't shadowed by anyone and was almost never double-teamed,
though there were a couple of routes where a safety was in proximity. It could have had more to do with the Texans attacking the middle of the field against the
Falcons' zone coverage.

SAINTS: Have played the fifth-fewest snaps of zone coverage this season and have ignored tendencies some quarterbacks have had through the early portion of the
season. It's just what they like to do. Stud cornerback Marshon Lattimore has not followed receivers much this season, playing 87% of his snaps at right
cornerback (to the left of the quarterback). Their other primary outside corner, Paulson Adebo, has allowed a 50% catch rate on the season with minimal YAC.
</item 87>

<item 88>
Cowboys vs. 49ers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-08T22:47:03+00:00)
8:27 p.m. — A little bit of chaos as Deebo Samuel drops a ball that was pretty close to being a fumble, but it's all a non-issue as Dallas is hit with an
offsides penalty. The 49ers are right about in field goal range.

8:25 p.m. — After a facemask penalty and a nine-yard pass to Brandon Aiyuk, the 49ers are already over midfield.

8:23 p.m. — Kickoff is a bit on the later end, but we are about to get underway. The 49ers will start with the ball.

8:10 p.m. — Jerry Jones said this week that this game will be a test of how the Cowboys match up with the NFL's best, as if there wasn't already pressure on
Dallas to show something after the 49ers knocked them out of the playoffs in back-to-back years.

7:56 p.m. — Frank Gore and Vernon Davis are in the house!
</item 88>

<item 89>
Fantasy Football Week 16 Wide Receiver Preview: Waiver adds, DFS plays, and more (CBSSports.com, 2023-12-19T20:51:32+00:00)
Weekly Breakdown MATCHUP @ MIA MIA -1.5 O/U 51 OPP VS WR 15th PROJ PTS 19.4 WR RNK 2nd YTD Stats REC 103 TAR 141 REYDS 1306 TD 10 FPTS/G 21.6 The choice between
Lamb and Tyreek Hill will not be an easy one. The tiebreaker for me is that Lamb is $900 cheaper and Hill may still not be 100% by the time the Cowboys and
Dolphins kick off. Last week was the first time since Week 9 that Lamb failed to reach the end zone and the second time since Week 5 that he didn't score at
least 17 PPR Fantasy points.

Contrarian DFS Play (WR Preview) Projections powered by Sportsline Jaylen Waddle WR MIA Miami • #17

Age: 25 • Experience: 3 yrs.
</item 89>

<item 90>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
His career-long run is 13 yards. This past preseason Ingram did rock for 4.4 yards per run but no carry went more than 11 yards. His 2022 preseason wasn't
better than his 2023 preseason.

THIRD DOWNS: Demercado has worked as the Cardinals third-down guy since Week 2, playing 74% of those snaps. He's also had some reps in their two-minute offense.
It's not a stretch to say he's been Arizona's passing downs RB. That should remain as part of his role moving forward. But honestly, unless Ingram gets a hot
hand early, Demercado should be given a chance to work running downs too.

RAMS: Have taken a step forward as a decent run defense. In their past three games, they're holding running backs to 3.6 yards per carry and are better than
league average in yards before and after contact as well as in missed tackles.
</item 90>

<item 91>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
The only rush defense metrics they're not top-five in are Defensive Rush EPA (just below league average), yards before contact per rush (0.88 yards, they're
sixth), yards after contact per rush (2.80, just above league average). They even lead the NFL in fewest missed tackles. Tony Pollard had an 8-29-0 rushing stat
line against them last week.

WHAT ABOUT THROUGH THE AIR? Even though the 49ers see the fifth-most RB targets per game, they're better than league average in catch rate allowed (75%) and
top-10 in both yards per catch (5.7) and YAC/reception (6.10) allowed to running backs. Pollard caught 4 of 5 passes for 35 yards last week.

P.J. WALKER: Has thrown 17.2% of his career pass attempts to running backs.
</item 91>

<item 92>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
LAST WEEK: Had a touchdown called back on a short designed screen and two more runs from 10 yards or closer get blown up. But at least he began to separate from
the other Texans rushers and finish with 24 carries and a catch for over 100 total yards, even if the runs weren't efficient.

FILM: Pierce's vision and burst helped him on plays outside of the tackles and in the screen game. He also did an admirable job fighting for extra yards play
after play. Houston's doing a great job utilizing him in spite of its offensive line issues, but those issues do show up frequently anytime he ran between the
tackles.

INSIDE/OUTSIDE: In total Pierce had 4.7 yards per run on outside plays with two explosive plays and 2.8 yards per run on inside plays with zero explosives in
Week 4.
</item 92>

<item 93>
Seahawks-Cowboys Fantasy Start 'Em Sit 'Em Week 13: Should you start Zach Charbonnet, Jake Ferguson on TNF? (Sporting News, 2023-11-30T21:31:00+00:00)
He should be good for a couple of field goals to complement the Cowboys' touchdowns.

Seahawks vs. Cowboys: DraftKings Showdown lineup

Captain (1.5X): Cowboys RB Tony Pollard $14,700

FLEX: Cowboys QB Dak Prescott $11,000

FLEX: Seahawks WR Tyler Lockett $7,200

FLEX: Cowboys TE Jake Ferguson $6,200

FLEX: Cowboys D/ST $5,600

FLEX: Seahawks WR Jaxon Smith-Njigba $5,200

Based on the analysis, it's fine to invest plenty in the Cowboys' running and intermediate passing games. Pollard would be a good correlated stack with the
Cowboys' defense. Here's hoping that Lockett and JSN will be the busiest Seahawks in second-half catchup mode.

Seahawks vs.
</item 93>

<item 94>
NFL DFS picks Week 15: Best sleepers, value players for FanDuel, DraftKings, SuperDraft lineups (Sporting News, 2023-12-13T20:32:00+00:00)
Buccaneers (DK: $3,000 | FD: $4,700 | SD: 1.8x)

NFL DFS Picks Week 15: D/ST sleepers, values for DraftKings, FanDuel

Los Angeles Rams vs. Commanders (DK: $3,100 | FD: $4,300)

The Rams got destroyed by MVP candidate Lamar Jackson and the high-flying Ravens in Week 14, but push that out of your memory banks. Before that game, Sean
McVay's squad had surrendered 20 or fewer points in four straight contests. Aaron Donald and company also have 17 sacks and six takeaways over their past six
games, so they'll be licking their chops looking across the line at Sam Howell this weekend. No QB has more interceptions than Howell, who has also taken 10
more sacks than any other signal-caller this season.
</item 94>

<item 95>
Fantasy Football WR PPR Rankings Week 13: Who to start, best sleepers at wide receiver (Sporting News, 2023-11-29T20:27:00+00:00)
Stroud's.

WEEK 13 FANTASY ADVICE: Sleepers | Busts | Projections | Start-sit

Who are the best fantasy WR sleepers, waiver pickups in Week 13?

Curtis Samuel (vs. Dolphins), Jayden Reed (vs. Chiefs), Lynn Bowden Jr. (vs. Lions), Jonathan Mingo (@ Buccaneers), Cedric Tillman (@ Rams), and DeVante Parker
(vs. Chargers) profile as this week's crop of sleepers and waiver-wire adds.

Samuel saw a heavy dosage of targets in Week 12, and with Washington passing at a high clip, another high-usage day could be in store. Reed's scored in three
straight games and while he has a higher ceiling in standard formats, he still has flex appeal in a potentially negative game script.

Bowden Jr., alongside A.T.
</item 95>

<item 96>
Prisco's Week 12 NFL picks: Jaguars beat Texans in AFC South battle, Saints get key divisional win vs. Falcons (CBSSports.com, 2023-11-23T21:30:38+00:00)
Thursday, 12:30 p.m. ET (Fox, fubo)

This is a big game in the division for both teams, a survival test for Green Bay and a big one for the Lions if they want to try and get home-field advantage in
the conference. The Lions have had defensive issues as of late and Jordan Love has played well the past two weeks. That will keep the Packers in this game, but
the Lions win it.

Pick: Lions 31, Packers 27 (Result: Packers 29, Lions 22)

Thursday, 4:30 p.m. ET (CBS, Paramount+)

The Commanders are coming off a dud last week against the Giants, while Dallas is flying high. The Cowboys are playing as well as any team in the league.
Washington's offensive line is an issue, which will lead to the Cowboys having a field day with their defensive front. Dak Prescott plays well again. Cowboys
roll.
</item 96>

<item 97>
NFL DFS picks Week 15: Best sleepers, value players for FanDuel, DraftKings, SuperDraft lineups (Sporting News, 2023-12-13T20:32:00+00:00)
Stroud in the league's concussion protocol and Nico Collins (calf) joining Tank Dell (fibula) on the Texans' injury list, Houston suddenly finds itself without
many impact skill-position players. Singletary, however, has been pretty damn good and showed us last week that he's the main man over Dameon Pierce in DeMeco
Ryans' backfield. He had 13 carries for 65 yards and a TD against the Jets, while Pierce totaled just five touches for seven yards. Don't be scared of
Tennessee's run D because it ain't what it used to be under Mike Vrabel. Raheem Mostert and De'Von Achane just posted 35.1 PPR points against the Titans, Chuba
Hubbard had 20.2 a few weeks ago, and Rachaad White had 17.8 against them in Week 10.
</item 97>

<item 98>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
BILLS: Got their first test against tight ends last week in Evan Engram and swarmed him -- he caught 4 of 8 targets for 28 yards. He is used similarly to
Waller, which makes Buffalo's game plan for slowing Waller down easy to carry over this week. Their pass rush should also impact the Giants passing game and may
force Waller to run shorter routes so he gets open quicker.

Start 'em 10.0-7.00 6.99 - 5.01 5.00 - 0 Sit 'em

Sit Him (Lineup Decisions) Projections powered by Sportsline Dak Prescott QB DAL Dallas • #4

Age: 30 • Experience: 8 yrs.
</item 98>

<item 99>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
Start 'em 10.0-7.00 6.99 - 5.01 5.00 - 0 Sit 'em

In three games since getting Chase Young, the Niners have allowed 30 points total, yielded just 3.3 yards per rush to RBs, 5.9 yards per attempt to QBs,
pressured quarterbacks at a 43.2% rate (without blitzing much!), accumulated 15 sacks and picked off four interceptions. As many problems as the Eagles present
with their offense, the Niners figure to be just as menacing with their collective defense. That will make things tough for the Eagles, whose defense played
over 90 snaps last Sunday and could be without a couple of starters in the front seven, and whose offense could be forced into an uncomfortable game script if
the Niners build a lead.
</item 99>

<item 100>
Cowboys vs. 49ers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-08T22:47:03+00:00)
9:37 p.m. — Deebo Samuel takes some big hits but gets the 49ers down to the one-yard line. San Francisco is knocking on the door again.

9:35 p.m. — The Cowboys had done a pretty nice job of containing McCaffrey to this point, but the former Pro-Bowler takes a screen pass for 19 yards to push the
Niners to the edge of the red zone.

9:31 p.m. — Aiyuk with a quick 15-yard catch to start the 49ers' drive. He's up to 35 yards on three catches.

49ers 14, Cowboys 7

9:27 p.m. TOUCHDOWN — KaVontae Turpin flashes his speed, gets separation, and hauls in Prescott's pass in the end zone! A perfectly drawn-up 26-yard play puts
Dallas right back in this game.
</item 100>

<item 101>
Fantasy Football WR PPR Rankings Week 13: Who to start, best sleepers at wide receiver (Sporting News, 2023-11-29T20:27:00+00:00)
Dolphins), Puka Nacua and Tutu Atwell (vs. Browns), Drake London (@ Jets), and Tyler Lockett and Jaxon Smith-Njigba (@ Cowboys) this week.

McLaurin's averaging just 42 receiving yards over his past three games, and a heavy dosage of Jalen Ramsey hinders his Week 13 fantasy value.

Nacua and Atwell see a Cleveland coverage unit who entered Week 12 allowing the fewest fantasy points per game to WRs. Heck, even Cooper Kupp, who hasn't looked
like himself of late, could underperform again.

We can't trust London and the rest of the Falcons passing offense against a well-rounded Jets defense. To make matters worse, he'll be matched up against Sauce
Gardner for most of the day, too.

Lockett and Smith-Njigba might be better suited for the bench in PPR leagues against a lockdown Dallas coverage unit.
</item 101>

<item 102>
Fantasy Football WR PPR Rankings Week 13: Who to start, best sleepers at wide receiver (Sporting News, 2023-11-29T20:27:00+00:00)
Geno Smith's struggles complicate their fantasy prospects, as well.

What are the biggest WR injuries in Week 13?

Entering Week 12, Tee Higgins (hamstring), Noah Brown (knee), Treylon Burks (concussion), and Kadarius Toney (ankle, hip) all failed to suit up due to nagging
injuries. For now, we've placed Higgins and Brown in our Week 13 list and omitted Burks and Toney. We'll also be eyeing the Chargers' Josh Palmer (knee), who's
eligible to come off the IR this week but probably won't suit up against New England.

Last week, the most notable WRs to exit their respective games with injuries include Chris Olave (concussion), Amari Cooper (ribs), Demario Douglas
(concussion), and Rashid Shaheed (thigh). We've left all four WRs out of our initial Week 13 list but will closely monitor their teams' injury reports to gauge
their playing prospects.
</item 102>

<item 103>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Plus the Browns just saw the Cowboys play 90% of their snaps in zone coverage and Purdy cooked them like BBQ chicken.

PURDY: Has been sensational against both man and zone coverages this season. His completion rate and yards per attempt are noticeably higher against zone, but
five of his seven passing touchdowns have come versus man coverage. However, Purdy's been at his worst when pressured (like most quarterbacks), completing 50%
of his throws for 6.7 yards per attempt with a gaudy 15.9% off-target rate. These stats are actually better than they were last week.

BROWNS: Rank third in pass rush pressure rate at 41.5% and blitz at an above-average 29.3% rate. Granted, the Cowboys ranked higher than that last week and got
beat anyway.
</item 103>

<item 104>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
GO DEEPER Behind the AI magic that lets Amazon's Prime Vision show the NFL like never before

• Buffalo Bills: Are the defensive injuries too much to overcome?

What I think: The rest of the conference is the key variable. The Bills are diminished. They have imperfections. But Buffalo already defeated the Dolphins. The
other AFC teams aren’t exactly peaking. Kansas City and Cincinnati appear easier to defend this season than in the recent past. We’ll see how well the Dolphins
hold up. This can still be Buffalo’s season.

Exec comment: “Matt Milano and Tre’Davious White, those are huge injuries for that football team. The Bills are not as dominant as they felt going into it with
so many injuries on defense. But the division they are in, they will still be able to slug it out and get to where they need to go. Nobody has really emerged in
the AFC to unseat these teams at the top.”
</item 104>

<item 105>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
I think he'll continue to see high-value targets near the end zone and, hopefully, a small uptick in targets. I'd start him as a No. 2 receiver over Terry
McLaurin, any Broncos wideouts and any Packers wideouts.

LAST WEEK: Was so close to having a monster game. He was the designed target on a trick play and saw the ball fall just past his outstretched hands in the end
zone. He also had two targets inside the 10-yard line (his first two of the season) and two end-zone targets including the aforementioned trick play (his first
two of the season). The heavy dose of targets inside the 10 and into the end zone are positive signs that the Titans are trying to get him going as a playmaker.

FILM: Hopkins might be 31 years old but he moved really, really well, creating separation with outstanding footwork and having just enough speed to stay a step
ahead of defenders.
</item 105>

<item 106>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
McDANIEL: Prefers to use two running backs from game to game, and in Miami's past three games there's been a relatively close split in carries between two backs
(18 and 13 in Week 3, 8 and 7 in Week 4, 11 and 10 in Week 5).

LAST YEAR: Wilson was efficient in his eight games in Miami, averaging 4.7 yards per carry with three touchdowns and just over 60 total yards per matchup. That
includes two games he barely played in (under 20 snaps) -- take those out and he averaged 78.2 total yards per game.

SALVON AHMED? Was a healthy scratch last week and figures to be no better than a special-teams player this week. In fact, in the seven games Raheem Mostert,
Wilson and Ahmed were all active for with the Dolphins last year, Ahmed played 18 offensive snaps and 25 special-teams snaps.
</item 106>

<item 107>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
That includes allowing an 89% catch rate on 18 total targets to Colts and Jaguars' tight ends in Weeks 2 and 3 for 9.9 yards per catch and 7.2 YAC/reception.
These numbers were a byproduct of the amount of zone coverage they played against both teams, leaving the short middle of the field open. Houston has played the
third-most zone coverage of any team this year and should do so again.

Start 'em 10.0-7.00 6.99 - 5.01 5.00 - 0 Sit 'em

Flex Starter in PPR (Lineup Decisions) Projections powered by Sportsline Zay Flowers WR BAL Baltimore • #4

Age: 23 • Experience: Rookie We've come to love (or hate) Ravens-Steelers games for their tough defense and low-scoring battles.
</item 107>

<item 108>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
We’ve seen the Buffalo Bills incur devastating injuries. Here we’ll address 10 teams with the shortest Super Bowl odds, running through what I think and what
NFL insiders have to say.

The full Pick Six menu this week:

• Unanswered questions for contenders

• When “playing to win” goes too far

• Championship roster, rookie kicker

• Do they make wristbands for coaches?

• Giants, Vikings and winning too soon

• Two-minute drill: Wackiest win in a while

GO DEEPER The Eagles' 'tush push' play is taking over the NFL. But is it working?

1. Where do the top 10 current Super Bowl contenders stand one-third of the way through the season? Let’s hit key questions facing the Chiefs, Eagles, 49ers,
Bills, Bengals, Cowboys, Ravens, Lions, Dolphins and Jaguars.

You can scroll through the latest Super Bowl future odds from BetMGM below.

• San Francisco 49ers: What do they have in Purdy?
</item 108>

<item 109>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Perhaps it's all health related and Thomas' volume from last week will stick.

ZONE COVERAGE: Atlanta usually plays a lot of zone coverage early on and if it works they stick with it for the whole game (Week 5 was an example of that). In
Weeks 3 and 4 against the Lions and Jaguars they played much more man coverage, especially when they needed a fourth-quarter turnover. And because Howell is
much less explosive against zone looks, I expect the Falcons to stick with zone much more this week.

Start Him (Lineup Decisions) Projections powered by Sportsline Kyle Pitts TE ATL Atlanta • #8

Age: 23 • Experience: 3 yrs.
</item 109>

<item 110>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
He's been so consistent and the 49ers are so loaded, but this is just one of those rare matchups where there's too much downside to buy into Purdy. After
ranking him high early in the week I've moved him behind Anthony Richardson, Jordan Love and Trevor Lawrence, but still ahead of Joe Burrow, Dak Prescott and
Daniel Jones.

LAST WEEK: Purdy's been a find ever since the 49ers put him on the field but last week he executed their offense flawlessly. Seriously -- he missed on one
throw. And for the second time this season, Purdy threw a pass that was ruled a lateral for a touchdown, robbing his Fantasy managers of precious points. Of
course, it helped that he played Arizona, a defense that has taken a step back in pressuring quarterbacks.
</item 110>

<item 111>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Weekly Breakdown MATCHUP vs CAR MIA -13.5 O/U 48.5 OPP VS RB 31st PROJ PTS 7 RB RNK NR YTD Stats RUYDS 0 REC 0 REYDS 0 TD 0 FPTS/G 0 Once it's clear that Wilson
will play, the matchup combined with the Dolphins' approach to utilize multiple backs should put Wilson in position to have some good opportunities. Remember,
Wilson's injury was to his abdomen, not his legs, so there might not be much of a limit on how much work he'll do (though it's unlikely he'll have a ton of
touches). I'd take my chances with him over Samaje Perine, Jerick McKinnon and Antonio Gibson.

WILSON: Started practicing this week after being sidelined with finger and abdomen injuries since late August.
</item 111>

<item 112>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Bringing back guard Teven Jenkins might help a little, but they're still a struggling unit.

DEEP BALL: Washington ranks bottom-five in attempts, yards per catch and touchdowns allowed on pass plays of 15-plus Air Yards over the past three weeks. This
is an area Fields can exploit -- he's tied for the most touchdowns on throws of 15-plus Air Yards this season than Fields with four and is around league-average
in completion rate, attempts per game and Expected Points Added (EPA) per drop back.

LAST SEASON: Washington got a season-best 57.1% pass rush pressure rate on Fields and blitzed him on 40.5% of his drop backs. Fields had one passing touchdown
and one interception and still had nearly 20 Fantasy points because he ran for 88 yards.

RUSHING: Fields followed up a Week 3 game with seven designed runs with just two designed runs in Week 4 for two total yards.
</item 112>

<item 113>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Both scored.

BRONCOS: When McLaughlin, Williams and Perine were all part of the Broncos game plan in their Week 3 blowout loss, Williams had the most work (13 touches) and
the most PPR points (8.5). The only time a Denver back had 15-plus touches came in Week 1 when Williams had 17 against the Raiders (and had 9.7 PPR points, a
season-high).
</item 113>

<item 114>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Weekly Breakdown MATCHUP vs SF SF -7 O/U 37 OPP VS RB 11th PROJ PTS 12.2 RB RNK 24th YTD Stats RUYDS 186 REC 10 REYDS 77 TD 3 FPTS/G 13.6 In non-PPR there's
almost no way you can feel good about starting Ford given the matchup and his own inefficiency. In PPR you can hope for another game with five catches, which
honestly isn't a stretch since he just had one against a good defense two games ago. Maybe he's good enough to start as an end-of-the-barrel RB2, but I'd feel
better going with Rachaad White, Alexander Mattison or D'Onta Foreman.
</item 114>

<item 115>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
THE JETS: Have given up over 16 Fantasy points to a quarterback ONCE all season -- Dak Prescott in Week 2. The other three they faced, including Josh Allen in
Week 1 and Patrick Mahomes last Sunday, were under 16 Fantasy points.

PASS RUSH: The Jets tend to get to the quarterback without blitzing (19.5% blitz rate is bottom-five), getting some pressure on 41.6% of their snaps so far this
year, which is third-best in the league. And it's been consistent -- their only "low" game was at Dallas and they still bugged Prescott 32.5% of the time.
That's a lot.

O-LINE: Denver's front five allows the sixth-highest pass rush pressure rate this year at 39.5%. The Bears had pressure on 32.3% of their dropbacks against
Denver last week, their second-highest of the season (they did blitz a bunch).
</item 115>

<item 116>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
Brown, Jahmyr Gibbs, Alvin Kamara, Chris Olave (if he passes concussion protocol), David Montgomery, Sam LaPorta, Taysom Hill SITS: Derek Carr, both DSTs

Derek Carr, both DSTs SLEEPERS: Juwan Johnson

Start 'em 10.0-7.00 6.99 - 5.01 5.00 - 0 Sit 'em

The Falcons defense finally had a strong showing against the Saints last week, but they got a little lucky because so many players from New Orleans left with
injuries. In the three games prior their defense had a knack for making mediocre offenses look amazing (Will Levis' breakout game, Josh Dobbs' first game with
the Vikings, Kyler Murray's first game with the Cardinals).
</item 116>

<item 117>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Seven of his nine touchdowns have headed that way too. This is a problem for Wilson.

Start 'em 10.0-7.00 6.99 - 5.01 5.00 - 0 Sit 'em

Start Him (Lineup Decisions) Projections powered by Sportsline Jake Ferguson TE DAL Dallas • #87

Age: 24 • Experience: 2 yrs. The only reason to give Ferguson the nod is because he's a safety valve for Prescott to lean on. It's a volume play where you're
counting on Ferguson to catch six or seven balls and average around 10 yards per catch. It makes him much more appealing in PPR than non-PPR, which is why I'm
OK starting him over Dallas Goedert and Kyle Pitts.
</item 117>

<item 118>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
Weekly Breakdown MATCHUP @ DAL DAL -9 O/U 47.5 OPP VS WR 17th PROJ PTS 11.1 WR RNK 22nd YTD Stats REC 43 TAR 80 REYDS 678 TD 3 FPTS/G 12.9 Metcalf has at least
nine targets in each of his past three games and in five of his past six. That kind of usage, especially in a game where the Seahawks figure to pass a bunch,
makes him a borderline must-start. But on the 12 targets he's seen that have traveled at least 15 Air Yards over the past four weeks, Metcalf has caught just
three. More alarming: Five of the targets were knocked away by defenders who were right on him when the ball arrived. He's not really zooming past anyone these
days, and he's not winning contested catches regularly either.
</item 118>

<item 119>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
I'm pretty certain they're not bad enough to make Tim Boyle look like Tim Tebow or even Tim Hasselbeck, but I do wonder if they're juuust bad enough to give
better-than-normal numbers to Garrett Wilson and Breece Hall. Reinforcements along the O-line should help the Jets' cause against a Falcons defense that's
blitzed at a league-average rate, is eighth-lowest in pass rush pressure rate and is fifth-lowest in sacks (28).
</item 119>

<item 120>
FanDuel Picks Week 15: Best NFL DFS lineup advice for daily fantasy football tournaments (Sporting News, 2023-12-13T20:28:00+00:00)
He shouldn't have any problems continuing that run against the Cardinals on Sunday.

WEEK 15 PPR RANKINGS:

QBs | RBs | WRs | TEs | D/STs | Kickers

WR Puka Nacua, Rams vs. Commanders ($8,000). Usually, one of Nacua or Kupp has a big day, but this week it could both. Either way, we're on the Nacua train
heading into Sunday since the rookie has been by far the L.A.'s most consistent weapon all season. Even with Kupp back in the fold, Stafford continues to trust
Nacua. He's not seeing the 15-20 targets a game like earlier in the year, but the rookie is making the most of his seven-plus opportunities a game. Against a
terrible defense, both receivers should see plenty of chances to make their mark on the game.
</item 120>

<item 121>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
However, even a moderate MCL sprain could mean a multi-week absence for the injury-prone veteran back, especially in a lost season for the 4-6 Pack. Rookie
Emanuel Wilson also hurt his shoulder in Week 11, so AJ Dillon could be getting the keys to Green Bay's backfield castle (although it's more of an oversized
shack, at this point).

Dolphins rookie De'Von Achane, who looked like the runaway Offensive Rookie of the Year earlier this season, looked to have aggravated his MCL injury upon his
Week 11 return against the Raiders. Achane has a chance to return for Miami's Week 12 tilt with the Jets on Friday, but we wouldn't be surprised if the 7-3
'Fins play it safe and keep him out until he's back to 100 percent. Meanwhile, Miami placed backup Salvon Ahmed on IR with a foot injury, so Jeff Wilson Jr.
could be back in play as a handcuff stash.
</item 121>

<item 122>
NFL power rankings: Lions, 49ers level up; Texans jump Bengals, Bills; Jets, Patriots sink to bottom for Week 11 (Sporting News, 2023-11-13T21:54:00+00:00)
Their playoff hopes look much better after their stunning comeback vs. the Ravens.

9. Jacksonville Jaguars 6-3 (4)

The Jaguars got an NFC wake-up call against the 49ers, who were much more prepared after a Week 9 bye than they were. Jacksonville needs to forget that debacle
and get back on track, stat. The team gets a division double vs. Tennessee and Houston before facing Cincinnati.

10. Dallas Cowboys 6-3 (11)

The Cowboys took advantage of their "no contest" vs. the Giants at home with Dak Prescott continuing to ball as a passer and runner. They need to keep the
defense and running game success, too, in bigger games going forward.

MORE: Inside the Cowboys historic offensive explosion vs. Giants

11.
</item 122>

<item 123>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
But the biggest detriment is that he can't consistently overcome bad blocking, which has been a consistent problem for the Denver O-line all year and certainly
something that impacted Javonte Williams in his first handful of games.

WHEN TRAILING: When the Jets were up by eight or more points in the second half, McLauglhin played 4 of 15 snaps and had two carries. That's in line with a
trend we've seen from Denver all year: Of the 117 snaps they've played when down by eight or more points, McLaughlin has played 26 snaps (13 touches, seven at
Chicago), Williams has played 27 snaps (15 touches, almost all against Miami) and Samaje Perine has played 58 snaps (13 touches) -- more than both backs
combined. The only guy who's averaged a strong number on the ground in this specific situation? You guessed it -- McLaughlin (6.1 yards per carry).
</item 123>

<item 124>
NFL DFS picks Week 15: Best sleepers, value players for FanDuel, DraftKings, SuperDraft lineups (Sporting News, 2023-12-13T20:32:00+00:00)
Fire him up in what should be a pass-heavy matchup at Lambeau.

Demarcus Robinson, Rams vs. Commanders (DK: $3,600 | FD: $5,600 | SD: 1.7x)

Robinson has become one of Matthew Stafford's most trusted receivers, drawing a 21.8-percent target share over the past two weeks. And the veteran has made the
most of his opportunities, collecting seven catches for 101 yards and two TDs during that span. The Commanders are terrible at defending the pass — even worse
than they were earlier in the season since they shipped out multiple impact pass-rushers. Washington has surrendered the most FanDuel points and second-most
DraftKings points to wide receivers this season. Run DMC into your DFS lineups this weekend.

More solid Week 15 WR values: Amari Cooper, Browns vs.
</item 124>

<item 125>
Fantasy Football RB PPR Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:09:00+00:00)
Buccaneers

54 Justice Hill, Ravens vs. Rams

55 Rico Dowdle, Cowboys vs. Eagles

56 Kenneth Gainwell, Eagles @ Cowboys

57 Khalil Herbert, Bears vs. Lions

58 Tank Bigsby, Jaguars @ Browns

59 Samaje Perine, Broncos @ Chargers

60 Chase Edmonds, Buccaneers @ Falcons

61 Boston Scott, Eagles @ Cowboys

62 Matt Breida, Giants vs. Packers

63 Jamaal Williams, Saints vs. Panthers
</item 125>

<item 126>
Christmas Day preview: 49ers, Ravens square off in potential Super Bowl sneak peek (Yardbarker, 2023-12-24T23:34:39+00:00)
Christmas Day isn't just for the NBA, as the NFL is set to air an exciting triple-header featuring fierce division clashes and a highly anticipated matchup we
could see again on Super Bowl Sunday. Here are the top players and storylines to monitor for Monday's slate.

Las Vegas Raiders (6-8) at Kansas City Chiefs (9-5) | 1 p.m. ET

New chapter in Patrick Mahomes-Maxx Crosby rivalry: This hasn't been as much of a rivalry between the teams as of late, with Kansas City holding a 10-1 record
over the Raiders since Mahomes became its starting quarterback. Yet it has sparked an exciting feud between the two-time Super Bowl MVP and the two-time Pro
Bowler Crosby, who has five sacks in nine career games against the Chiefs.

Mahomes and Crosby might not like facing one another, though it's clear there's mutual respect between the two, which only makes their rivalry more intriguing
to watch.

Can Raiders QB Aidan O’Connell earn next season’s starting job?
</item 126>

<item 127>
Cowboys vs. 49ers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-08T22:47:03+00:00)
They'll start the second half with the ball.

9:56 p.m. — 49ers edge rusher Drake Jackson is walking off after requiring some medical attention on the field.

9:52 p.m. — The 49ers tried to put something together, but a third down pass to Aiyuk was too low. Dallas has a minute to try and get something before halftime.

9:45 p.m. — The Cowboys looked better on third down on their last drive, but Prescott's third down pass to Ferguson is short of the line to gain and ends this
drive quickly. The 49ers will have a couple minutes to blow this game open before halftime.

49ers 21, Cowboys 7

9:38 p.m. TOUCHDOWN — McCaffrey pushes through for the touchdown. That's his 14th consecutive game finding the end zone, and it puts the 'Niners back up two
scores.

9:37 p.m.
</item 127>

<item 128>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Brissett didn't throw downfield as much as Walker, contributing to a higher ADOT for Walker, but not by much (8.8 to 8.3). Both quarterbacks were right around
6.5 yards per pass attempt.

49ERS: Oh yeah, the matchup isn't great. No team allows fewer yards per catch to wideouts than the Niners (9.7), and they're thrown at a ton by offenses that
have to play from behind. Only three receivers -- Puka Nacua (20 targets), Marquise Brown (10 targets) and Michael Wilson (two touchdowns) have had more than 15
PPR points against them. And only one other receiver -- Tutu Atwell (nine target) -- had more than 12 PPR points.
</item 128>

<item 129>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Or Denver. Or Chicago. You get the gist. The Cardinals pass rush shouldn't be too dangerous and Burrow, now over a month into his season, figures to eventually
show some signs of improvement with his health. In no way is he a must start, and there's plenty of good reason to go with Trevor Lawrence, Russell Wilson, C.J.
Stroud and even Joshua Dobbs over him, but there's some mild appeal that should at least keep him in lineups over Dak Prescott and Daniel Jones.

LAST WEEK: Looked like a quarterback playing on one leg. Burrow didn't get much into his throws, didn't challenge downfield much, got the ball out as fast as he
could and was sensitive to pass rush pressure. Even when the game was in garbage time Burrow couldn't get much going.
</item 129>

<item 130>
Seahawks-Cowboys Fantasy Start 'Em Sit 'Em Week 13: Should you start Zach Charbonnet, Jake Ferguson on TNF? (Sporting News, 2023-11-30T21:31:00+00:00)
Again, you can't expect more than WR3 production, which is where his overall scoring has been in 2023.

Start: WR Tyler Lockett

While Metcalf is WR34 in terms of total points this season in half-point PPR, Lockett is only two notches higher at WR32. They finished as WR13 and WR18,
respectively, last season, so it's a big dropoff. Lockett also has a decent matchup vs. Stephon Gilmore. He, like Metcalf, remains a volume-based WR3.

WEEK 13 PPR RANKINGS:

QBs | RBs | WRs | TEs | D/STs | Kickers

Sit: WR Jaxon Smith-Njigba

Smith-Njigba can be a bit interesting if you are desperate in a deeper league because he has the matchup on par with the other two wideouts vs. Jourdan Lewis.
</item 130>

<item 131>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
We have the Cowboys back just outside our top five with a juicy matchup against a Washington D that just got lit up by Saquon and the G-men.

Raheem Mostert (@ Jets) should continue to eat for Miami, with rookie De'Von Achane (knee) unfortunately getting hurt almost immediately after returning from IR
(more on that later). Gang Green hasn't been nearly as good against the run as it has been against the pass, as Jets opponents have averaged 139 rushing yards
per game over the past two weeks. 'Fins backup Salvon Ahmed also landed on the IR with a foot injury, so consider stashing Jeff Wilson Jr. as a handcuff.

Rounding out the top 10, the trio of Travis Etienne (@ Texans), Josh Jacobs (vs. Chiefs), and Breece Hall (vs. Dolphins) will be looking to bounce back from
disappointing Week 11 outings on the ground.
</item 131>

<item 132>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
PAST THREE WEEKS: McLaurin has led all Commanders wide receivers in targets and all Commanders players in receptions. He's the No. 1 guy, and his big Week 4
game (8-86-0 with an offensive fumble recovery for a touchdown) would have been even bigger if Sam Howell had better ball placement on a deep pass McLaurin was
open for.

BEARS: Are expected to play again without top outside cornerback Jaylon Johnson and safety Eddie Jackson. Not that those two absences led to a bonanza from
Broncos receivers; Russell Wilson spread the ball around. But if McLaurin remains the target leader then he'll have the best shot at a big game. Rookies Tyrique
Stevenson and Terell Smith figure to line up across from McLaurin the most.
</item 132>

<item 133>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
O-LINE: It's possible that injuries that go as far back as to Week 2 along with some declining play from Tyler Biadasz and Terence Steele could be contributing
factors for Prescott's low ADOT. He doesn't want to get hit, so he's getting the ball out as fast as he can. Even against the 49ers he sped up his motion and
overshot those targets. He's just not as comfortable and the offense isn't adjusting well enough.

CHARGERS: Traditionally play a good amount of zone coverage but have changed it up more often this season and used more man-to-man, including versus Miami in
Week 1. But despite some headliners in the front seven and 16 sacks in their past three games, the Chargers rank fourth-worst in pass rush pressure rate at
29.5% this season. They also blitz at about the league average rate.
</item 133>

<item 134>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
Don't worry — we'll steer you in the right direction and keep you apprised of all the information you'll need throughout the week.

WEEK 12 PPR RANKINGS:

QBs | RBs | WRs | TEs | D/STs | Kickers

Who are the best fantasy RBs in Week 12?

As always, Christian McCaffrey (@ Seahawks in Week 12) heads the list as the most matchup-proof running back in the NFL. Right behind him, Austin Ekeler (vs.
Ravens) will look to bounce back after an uncharacteristically rough showing in Green Bay last week.

Against the Commanders last week, Saquon Barkley (vs. Patriots) looked as good as we've seen him this season (140 total yards, two TDs).
</item 134>

<item 135>
NFL awards odds: Six longshots bettors should consider for MVP, OPOY, DPOY and more (Sporting News, 2023-12-05T20:45:25+00:00)
But there is a solid chance he does not hit that mark. Of Miami's five remaining opponents, four have pass defenses ranked in the league's top eight. If he
slows down, someone like CeeDee Lamb could catch up.

Based on his current season average, Lamb is on track for close to 1,600 yards, but based on his production over the last seven games, he could finish with
closer to 1,800 yards.

He will probably need Hill to fade down the stretch to have a shot. But if Hill does and he continues to produce, Lamb could steal OPOY from Hill.

Defensive Player of the Year

Current favorite(s): Micah Parsons , Myles Garrett , and T.J. Watt

, Myles Garrett , and T.J. Watt Longshot: Danielle Hunter

Hunter leads the league in tackles for a loss and is third in sacks with 13.5 (behind Khalil Mack and Watt).
</item 135>

<item 136>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
Power backs have enjoyed the most success against the Lions, as evidenced last week by Chicago's Roschon Johnson averaging 5.0 yards per carry and D'Onta
Foreman finding paydirt.

WEEK 12 DFS:

DK lineup | FD lineup | Best values | Best stacks

Who are the biggest potential RB busts in Week 12?

We don't quite have the intestinal fortitude to bench Derrick Henry (vs. Panthers), but we must absolutely temper our expectations with the dude at this point.
Over the past two weeks, he has tallied just 64 total yards on 23 touches (2.8 yards per touch). Carolina served as Tony Pollard's get-right game last week, so
fire King Henry up if you have him. If he falters against the Panthers, you better have a backup plan moving forward (picking up Tyjae Spears as insurance is a
good place to start).
</item 136>

<item 137>
Christmas Day preview: 49ers, Ravens square off in potential Super Bowl sneak peek (Yardbarker, 2023-12-24T23:34:39+00:00)
McCaffrey, who seems poised to win the Offensive Player of the Year Award, leads the NFL in rushing (1,292 yards) and total yards per game (128.6) this season
and is tied for first in touchdowns (20).

Ravens TE Isaiah Likely thriving in the starting role: The Ravens offense hasn't lost a step since losing one of the team's top weapons in tight end Mark
Andrews (ankle) in Week 11, largely due to Likely's emergence.

The second-year tight end has averaged 64.3 yards over his last three games, which is particularly noteworthy since Andrews averaged 54.4 yards per game before
sustaining his injury.

Should we expect a defensive battle?: While both teams boast offenses that rank in the top five in yardage and scoring, this may not turn into a shootout.
</item 137>

<item 138>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
You should feel more comfortable starting or sitting players based on the information given, and feeling comfortable with your Fantasy lineup before the games
start is the best feeling in the world.

It's also important to have a keen eye for matchups dictated by the remaining schedule. I am now updating my projected Strength of Schedule rankings broken down
by position available on SportsLine. My objective is to break down how the schedule affects every Fantasy relevant player for the upcoming four weeks, the
playoff stretch and the entire season. You'll also be able to find my key takeaways on which players you should buy low, sell high and more trade advice. If
you'd like to try out SportsLine, use the promo code RICHARD at checkout and you'll pay just a dollar for the first month. Easy peasy!
</item 138>

<item 139>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Granted, the Cowboys ranked higher than that last week and got beat anyway.

LAMAR JACKSON: Faced the Browns in their last game, saw a ton of man coverage and was pressured a bunch and he still threw two touchdowns and completed 79% of
his throws for 9.8 yards per attempt. And he did it without his starting left tackle and two of his top receivers. His defense turning over an ill-prepared
Browns offense helped a bunch.

Sit Him (Lineup Decisions) Projections powered by Sportsline Jerome Ford RB CLE Cleveland • #34

Age: 24 • Experience: 2 yrs.
</item 139>

<item 140>
Fantasy Football WR PPR Rankings Week 13: Who to start, best sleepers at wide receiver (Sporting News, 2023-11-29T20:27:00+00:00)
Bowden Jr., alongside A.T. Perry and Keith Kirkwood, are the only healthy Saints WRs right now, and a favorable matchup against Detroit gives each some flex
value in deep leagues. Mingo also draws a plus matchup against a reeling Buccaneers secondary, as a potential negative game script should boost his Week 13
fantasy ceiling.

Tillman is another talented rookie who's getting more run as the season progresses, and although P.J. Walker's struggled under center, Tillman is set up for a
high-usage day against the Rams with Amari Cooper (ribs) banged up.

WEEK 13 DFS:

DK lineup | FD lineup | Best stacks | Best values

Who are the biggest potential WR busts in Week 13?

Beware of Terry McLaurin (vs. Dolphins), Puka Nacua and Tutu Atwell (vs.
</item 140>

<item 141>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
No one else has had more than 86.

STARTS: Dak Prescott, CeeDee Lamb, Tony Pollard, DK Metcalf (low-end WR2), Jake Ferguson, Cowboys DST

Dak Prescott, CeeDee Lamb, Tony Pollard, DK Metcalf (low-end WR2), Jake Ferguson, Cowboys DST SITS: Tyler Lockett (flex at best), Geno Smith, Jaxon
Smith-Njigba, Zach Charbonnet, Michael Gallup, Seahawks DST

Tyler Lockett (flex at best), Geno Smith, Jaxon Smith-Njigba, Zach Charbonnet, Michael Gallup, Seahawks DST SLEEPERS: Brandin Cooks

Start Him (Lineup Decisions) Projections powered by Sportsline DK Metcalf WR SEA Seattle • #14

Age: 26 • Experience: 5 yrs.
</item 141>

<item 142>
Fantasy Football RB Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:07:00+00:00)
It wouldn't make much sense for a four-win team to rush back its franchise player.

Patriots dual-purpose back Rhamondre Stevenson (ankle) suffered an injury on a nasty hip-drop tackle in New England's Week 13 loss to the Chargers. Bill
Belichick and company already noted that 'Mondre would miss multiple weeks, so we're bumping Ezekiel Elliott way up against the Steelers.

D'Andre Swift took a hard hit and exited Philadelphia's game late against the 49ers, but it's tough to know if he's actually hurt or was just kept out because
of the lopsided score. If Swift can't go in Week 14 against Dallas, Kenneth Gainwell and Boston Scott will split touches, with Gainwell likely garnering flex
value.

Jonathan Taylor underwent thumb surgery last week and is expected to miss a few weeks. Tough for Taylor owners to ride the home stretch of the regular season
without JT, but at least they could get him back for the end of the fantasy playoffs.
</item 142>

<item 143>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Overall the targets have favored Mostert only because he had more of them in Week 3 against Denver (7 to 4).

GIANTS: Are about to get run over. Their 4.3-yard rushing average they've allowed is a shade worse than league average but they rate poorly in rushing
touchdowns allowed (five), rushes of 10-plus yards allowed (14) and missed tackles on runs (24, fourth-worst in football).

DOLPHINS: Have split the workload pretty evenly despite the snap shares morphing in Achane's favor. Last week Achane had 11 touches to Mostert's 10. The week
before Achane had 22 to Mostert's 20. The week before that ... Achane wasn't a thing and Mostert had 19 touches to Salvon Ahmed's six (Achane had none).
</item 143>

<item 144>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
BILLS: Lost top cornerback Tre'Davious White to a torn Achilles last week which means some combination of Christian Benford, Dane Jackson and Kaiir Elam (who
had been benched for the first four games) will work at outside cornerback with Taron Johnson in the slot. That looks good, but the Bills pass rush is among the
fiercest in football with a top-10 pass rush pressure rate (38.2%) without blitzing much (15.3% blitz rate is second-lowest in football). Unfortunately, pass
rush terror Greg Rousseau won't play for the Bills, lowering their dominance in this area.

Flex Starter (Lineup Decisions) Projections powered by Sportsline Gabe Davis WR BUF Buffalo • #13

Age: 24 • Experience: 4 yrs.
</item 144>

<item 145>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
You guessed it -- McLaughlin (6.1 yards per carry).

CHIEFS: Tend to build leads on their opponents. They also have given up just four rushing plays of 12-plus yards this season, and that includes a fake punt run
by the Vikings last week. Kansas City has given up one rushing TD to a running back this season. Impressive numbers considering they're giving up 4.5 yards per
carry and rank in the bottom-10 in yards before contact and yards after contact. The secret? Teams don't run the ball that much against them (16.4 attempts per
game, fourth-fewest) because ... they tend to build leads on their opponents.

CHIEFS: David Montgomery and Alexander Mattison are the only two running backs to tally at least 10 Fantasy points (PPR or non-PPR) against Kansas City this
year. Both scored.
</item 145>

<item 146>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
The Commanders clearly value the position in their offense, Thomas sees the most throws from Howell, and if Atlanta plays heavy zone coverage then it should
mean a bunch of underneath throws for Thomas to take in. You're hoping for at least seven targets here, which is possible. He's worth the nod over Jake
Ferguson, Dalton Schultz and Tyler Conklin, and it's close in full PPR over Kyle Pitts.

LAST WEEK: Thomas was a big-time benefactor of the Commanders chasing points against Chicago's heavy zone coverage, seeing 10 of his 11 targets once the Bears
built a 17-point lead in the first half. A 24-yard catch on the final play of the first half against prevent defense didn't hurt either.

FALCONS: See the third-most targets per game to tight ends (9.0) which in turn has made them bottom-five in raw stats like total catches and yards allowed.
</item 146>

<item 147>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
LAST WEEK: The Texans didn't need him! Houston built a nice lead thanks to its defense and held on without having to throw the ball a ton.

FILM: The Steelers really emphasized not getting beat deep by Dell, often using a safety over the top to his side of the field to deter C.J. Stroud from even
thinking about throwing at him. It worked out for the Steelers because Dell had zero deep targets, and it worked for the Texans because Nico Collins beat soft
coverage a bunch including on a 24-yard deep ball (Dell drew triple coverage!) and on his long touchdown score (Dell got a safety to cheat over to his side).

FALCONS: Should be able to deploy the same type of defensive coverage with a safety cheating over to Dell's side of the field. They could also stick outside
cornerback A.J. Terrell on Collins and make things a little harder on the Texans.
</item 147>

<item 148>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
TOUCHDOWNS: Harris has zero. Somehow it gets worse: He has one carry inside the 15-yard line. The Steelers have run the second-fewest red-zone plays (18, one
more than New England) and second-fewest plays inside the 5-yard line (two, one more than New England). The Steelers have played four games! This is nuts.

RAVENS: Have yet to allow a rushing score to a running back this year. They've been otherwise solid against RBs, holding them to 4.0 yards per carry on the
season and roughly league-average in other metrics including missed tackles (15).
</item 148>

<item 149>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
It gets worse: The Panthers offense can't score and their run defense is so bad, leaving pass-negative game scripts for their opponents. Just two teams (the
Saints and Dolphins) have rostered multiple receivers with 10-plus PPR points against the Panthers in 2023. I'd sit Godwin for Josh Downs, Brandin Cooks,
Christian Watson and Curtis Samuel (especially if PPR).

Start 'em 10.0-7.00 6.99 - 5.01 5.00 - 0 Sit 'em

I wouldn't expect the Rams offensive line to handle the Browns' defensive front like they did the Cardinals' last week, but it must be mentioned that the Browns
run defense isn't anywhere near as dominant as it was earlier this year.
</item 149>

<item 150>
Fantasy Football RB Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:07:00+00:00)
Texans), and we think they will be rewarded for their patience. Houston has surrendered 111.8 scrimmage yards per game to RBs this season, and DeMeco Ryans'
unit has also allowed 14 total rushing TDs on the year. We like Hall's upside even more than we like stud dual-purpose backs Alvin Kamara (vs. Panthers) and
Saquon Barkley (vs. Packers), but just barely. Kamara and Barkley both have strong matchups, with Carolina and Green Bay both sitting in the bottom 10 in the
NFL in standard fantasy points allowed to RBs.

WEEK 14 FANTASY ADVICE:

Sleepers | Busts | Projections | Start-sit

Who are the best fantasy RB sleepers, waiver pickups in Week 14?
</item 150>

<item 151>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Weekly Breakdown MATCHUP @ JAC JAC -4 O/U 44.5 OPP VS RB 7th PROJ PTS 8.8 RB RNK 20th YTD Stats RUYDS 445 REC 8 REYDS 72 TD 4 FPTS/G 21.4 The Colts have an edge
with their offensive line getting a step on the Jaguars' front; Moss already averages 2.13 yards before contact and the Jags give up 1.35 yards before contact
(and 1.94 yards before contact on power-scheme runs). It's purely a hunch but because Taylor is still ramping up and it takes as many as four weeks to "get
right," Moss should lead the way and could see as many as 15 touches. I'd start Moss as an RB2 over Rhamondre Stevenson, Emari Demercado and Taylor.
</item 151>

<item 152>
NFL Week 13 injuries: Browns to start Joe Flacco with Dorian Thompson-Robinson out, Saints' Olave questionable (CBSSports.com, 2023-12-01T22:52:36+00:00)
Cardinals at Steelers (-5.5)

Despite missing the entire week of practice, the Cardinals are holding out hope for Brown to play by listing him as questionable. McBride is also questionable
after being limited on Thursday and Friday, but told reporters that he's "good to go."

Pittsburgh has listed Adams as its lone player with a game designation to wrap up the week. Safety Minkah Fitzpatrick (hamstring) practiced fully throughout the
week, carries no designation, and told reporters Friday that he will play this weekend.

Colts (-1) at Titans

Colts : CB JuJu Brents (quad), RB Jonathan Taylor (thumb) OUT

: CB JuJu Brents (quad), RB Jonathan Taylor (thumb) OUT Titans: WR Treylon Burks (concussion) QUESTIONABLE

Indianapolis ruled out Brents and Taylor after they both missed the entire week of practice.
</item 152>

<item 153>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Tack on the ascending secondary the Falcons seem to have and the Commanders' diffusion of targets and McLaurin is at best a low-end flex. I'd rather roll the
dice on Drake London, Tyler Lockett or Garrett Wilson.

LAST WEEK: Hopeful that his target edge over his teammates would keep growing, and even in a favorable game script where the Commanders were trailing by three
scores before halftime, McLaurin only saw five targets against the Bears' heavy zone coverage.

FILM: On the 10 third-down routes McLaurin ran last week, he drew extra coverage on four of them, got open on two of them (Howell threw elsewhere) and was a
decoy on Curtis Samuel's touchdown. What happened? Sam Howell was getting rid of the ball quickly and to shorter distances as the Bears were getting some
pressure on him. By the end of the game McLaurin's body language seemed dispirited.
</item 153>

<item 154>
Fantasy Football WR PPR Rankings Week 14: Who to start, best sleepers at wide receiver (Sporting News, 2023-12-07T22:11:00+00:00)
Which WRs are on bye in Week 14?

The final set of bye weeks sees only the Commanders and Cardinals idle, resulting in the losses of Terry McLaurin, Marquise Brown, Jahan Dotson, Curtis Samuel,
Rondale Moore, and Greg Dortch.

WEEK 14 PPR RANKINGS:

QBs | RBs | TEs | D/STs | Kickers

Even worse, Washington and Arizona sit as two of the weakest pass defenses in the league, so fantasy owners won't be able to count on big stats from their
receivers going against the Commanders and Cardinals.

WEEK 14 STANDARD RANKINGS:

QBs | RBs | WRs | TEs | D/STs | Kickers

Who are the best fantasy WRs in Week 14?

The league's leading receiver, Tyreek Hill (vs.
</item 154>

<item 155>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
The Commanders offensive line has had some ugly showings lately against the Cowboys (four sacks, 49% pass rush pressure rate allowed), the Giants (four sacks,
32.7% pressure rate allowed) and the Seahawks (three sacks, 46.8% pressure rate allowed). Somehow these results are better than what they were allowing through
much of the first two months of the year. Sam Howell getting the ball out faster has been a positive in this regard but a negative for his numbers in three of
his past four games (the one game he did really well in was sort of fluky). The matchup is a good test for the Dolphins pass rush post-Phillips, one that it
should pass without giving up much in the way of deep completions.

STARTS: Tyreek Hill, Jaylen Waddle, Raheem Mostert, Tua Tagovailoa, Terry McLaurin (low-end WR2),
</item 155>

<item 156>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
Tua Tagovailoa, Terry McLaurin (low-end WR2), De'Von Achane (low-end RB2), Dolphins DST

Tyreek Hill, Jaylen Waddle, Raheem Mostert, Tua Tagovailoa, Terry McLaurin (low-end WR2), De'Von Achane (low-end RB2), Dolphins DST SITS: Sam Howell (low-end
starter at best), Brian Robinson (desperation RB starter), Logan Thomas (PPR bye-week replacement), Antonio Gibson (PPR bye-week replacement), Commanders DST

Sam Howell (low-end starter at best), Brian Robinson (desperation RB starter), Logan Thomas (PPR bye-week replacement), Antonio Gibson (PPR bye-week
replacement), Commanders DST SLEEPERS: Curtis Samuel (especially PPR), Jahan Dotson (non-PPR only)

Start 'em 10.0-7.00 6.99 - 5.01 5.
</item 156>

<item 157>
Seahawks-Cowboys Fantasy Start 'Em Sit 'Em Week 13: Should you start Zach Charbonnet, Jake Ferguson on TNF? (Sporting News, 2023-11-30T21:31:00+00:00)
The nature of the zone defense is to limit big plays. Plus, between Lamb, Pollard, the tight ends, and younger receivers, Cooks won't be needed much.

Start: TE Jake Ferguson

Ferguson has slumped the past two weeks, catching a combined four-of-eight targets for 67 yards and no TDs against the Commanders and Panthers. He should be
more active here working the middle of the field, as the Seahawks' TE defense is a bit inflated by the numbers. This is definitely set up to be more of a
Ferguson game than a Cooks game.

Start: Cowboys D/ST

They are once again the top-scoring fantasy defense thanks to six massive outings, including the past two games. Dallas will get it done vs. Geno.

Start: K Brandon Aubrey

Aubrey has been elite as a rookie with his field-goal production.
</item 157>

<item 158>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
MATCHUPS: Each top-target earning wide receiver that plays mostly outside (like McLaurin) has found at least 10 PPR points in every game against the Bears. That
includes Rashee Rice in Week 3 (7 targets, 5-59-0), Courtland Sutton in Week 4 (5 targets, 3-27-1), Romeo Doubs in Week 1 (5 targets, 4-26-2) and Mike Evans in
Week 2 (8 targets, 6-171-1). Note that these receivers combined to catch 18 of 25 targets (72%) against Chicago.
</item 158>

<item 159>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
On the season he's totaled 28 rushes for 134 yards and a score.

Sneaky Sleeper (Lineup Decisions) Projections powered by Sportsline Sam Howell QB WAS Washington • #14

Age: 23 • Experience: 2 yrs. Weekly Breakdown MATCHUP vs CHI WAS -6 O/U 44.5 OPP VS QB 31st PROJ PTS 21.3 QB RNK 14th YTD Stats PAYDS 961 RUYDS 82 TD 5 INT 5
FPTS/G 16.1 The Commanders like limiting Howell's pass attempts in general -- he's only thrown over 31 times in high-scoring shootouts like in Weeks 2 and 4.
While there's potential for that on Thursday, it's not a certainty. Howell could just as easily put up nominal stats to help the Commanders bring home a win.
</item 159>

<item 160>
Seahawks-Cowboys Fantasy Start 'Em Sit 'Em Week 13: Should you start Zach Charbonnet, Jake Ferguson on TNF? (Sporting News, 2023-11-30T21:31:00+00:00)
The Seahawks have now joined the bottom five teams in giving up fantasy points to running backs. Pollard has come on the past two weeks against the Panthers and
Commanders after sliding into RB2 range. Pollard scoots to something like 80 and a score. Dowdle is a stretch to get mop-up production, however,

Start: WR CeeDee Lamb

Lamb can eat again in the slot against Jamal Adams, as he avoids the Seahawks' better cornerbacks on the outside. Again, don't expect a massive game because the
running game, defense, and special teams will have plenty of success in another big victory.

Sit: WR Brandin Cooks

Cooks is the one Cowboy to fade this week vs. rookie Devon Witherspoon, who's quickly emerging as the Seahawks' best corner. The nature of the zone defense is
to limit big plays.
</item 160>

<item 161>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Even if you take out the Bears game the Chiefs have yielded a 56.8% catch rate and 2.93 YAC/reception with a 10.9 receiving average to the Lions, Jaguars and
Jets. Drill down even further and they're great against outside receivers like Addison in terms of catch rate (45.8%) and YAC/reception (2.86), but they have
allowed 15.0 yards per catch specifically to outside receivers. It's the only saving grace Addison has.

Start 'em 10.0-7.00 6.99 - 5.01 5.00 - 0 Sit 'em

Start Him (Lineup Decisions) Projections powered by Sportsline Garrett Wilson WR NYJ N.Y. Jets • #17

Age: 23 • Experience: 2 yrs.
</item 161>

<item 162>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
That might hurt Flowers' chances of scoring -- it will probably take a little luck, which isn't necessarily too big of an ask given how the Steelers secondary
has played recently. If you start Flowers, you're counting on the Steelers run defense staying strong and the Ravens using Flowers to create solid plays as a
run-game extension and/or you're hoping for a splash play. That makes him a risky flex with a much safer floor in PPR than half- or non-PPR. In the
catch-counting formats I'll start him over Tank Dell, the Broncos WRs, Jordan Addison and George Pickens.

FLOWERS: Has seen his target share increase in competitive Ravens games (not like Week 4's blowout win) and especially when the Ravens run game isn't overly
efficient (Weeks 1 and 3). Of his 29 targets, 18 have been on throws of 3 or fewer Air Yards and half of those have been WR screens.
</item 162>

<item 163>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
Keep rolling with Alexander Mattison (vs. Bears), too, against another below-average run defense.

Welcome to the top 25, Zach Charbonnet (vs. 49ers)! With Kenneth Walker III's oblique injury comes opportunity for the rookie, who already looked strong in the
month leading up to Seattle's narrow Week 11 loss to the Rams. Sure, Charbs' 69-yard effort in Los Angeles last week was a bit underwhelming, but we love his
upside with a full game as the Seahawks' bell-cow.

Speaking of bell-cow backs, things are looking very promising for the short-term workload of Green Bay's AJ Dillon (@ Lions). Veteran Aaron Jones (knee) and
rookie Emanuel Wilson (shoulder) both got hurt in Week 11, so Dillon should be the main man in Motown for the Pack.
</item 163>

<item 164>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
BEARS: Are one of the easiest matchups for a quarterback. They rank in the bottom-seven in completion rate allowed (70.1%), yards per catch allowed (12.2),
Yards After Catch per reception (YAC/reception) allowed (6.26, second-most) and missed tackles (52). One more factor: Chicago ranks poorly in pass rush pressure
rate, blitz rate and has just two sacks all season.

HOWELL: When not pressured has completed 73.8% of his throws for 7.2 yards per attempt with a 9.7% off-target rate. None of these are particularly impressive --
they're all about league-average -- but that's still a plus for Howell considering this week's matchup.

PASS ATTEMPTS: Through four weeks the Bears are seeing an average of 31.8 pass attempts against them per game. Even in a game the Bears led for much of last
week, the Broncos tried just 28 throws.
</item 164>

<item 165>
Fantasy Football RB Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:07:00+00:00)
Could this be the weekend that Keaton Mitchell (vs. Rams) gets back into RB2 range for the Ravens? Los Angeles might find itself spying Lamar Jackson and Gus
Edwards so often that the speedy rookie busts a couple of big runs. Mitchell has racked up 330 yards and two TDs since he broke out four games ago, but the
majority of that damage (134 yards and a TD) came in the initial breakout against Seattle. He has still yet to see 12 touches in a game, something we can't
imagine will be the case by the end of the regular season.

We also think Roschon Johnson (vs. Lions) could have a chance to take over lead-back duties in Chicago, as both Khalil Herbert and D'Onta Foreman have battled
injuries and inconsistent touches this season.
</item 165>

<item 166>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
Steve Spagnuolo's defense has been blitzing its tails off over the past two weeks (nearly 50% of their snaps against the Eagles and Raiders), so the hunch is
they'll apply maximum pressure to that O-line in an effort to make Love more off-target than he's been and, hopefully, get some turnovers. Only one receiver has
had more than 15 PPR points against the Chiefs in their past four games (Jakobi Meyers last week), making it tough to expect grand games from Love's favorite
targets. I'd expect shutdown cornerback L'Jarius Sneed to line up across from Christian Watson the most -- and Jayden Reed the least.
</item 166>

<item 167>
Christmas Day preview: 49ers, Ravens square off in potential Super Bowl sneak peek (Yardbarker, 2023-12-24T23:34:39+00:00)
Can QB Jalen Hurts and the Eagles offense finally bounce back?: Philadelphia's defense isn't the only unit that needs to rebound, as the offense has struggled
mightily over the last three games, with Hurts' ineffectiveness playing a significant role. After averaging the third-most points in the NFL over the first 11
games (28.2), the Eagles have scored four offensive touchdowns during their current skid, three of which came via the "tush push."

The Eagles may have difficulty throwing against a solid Giants pass defense, though they could alleviate some of their offensive woes by running the ball
efficiently. New York gives up 131.6 rushing yards per game, the fourth-most in the league.

Does Giants QB Tommy DeVito have any magic left?: The Giants may have a terrible offense, but this unit has operated at its best under DeVito, an undrafted
rookie and native of Cedar Grove, New Jersey.
</item 167>

<item 168>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
LAST WEEK: Total disaster. In a gamescript that actually gave Minnesota a chance to -- gasp! -- run the ball, Kirk Cousins barely threw the ball and Addison
went catchless on one target. There was also a major reduction in snaps played, down to 58%. His season-low was 56% from Week 1.

MATCHUP: With the Vikings capable of running the ball, the offense went with heavier formations. Backup tight end Josh Oliver played about as many snaps as he
did in Week 1 and third tight end Johnny Mundt saw a season-high 17% of snaps. Week 4 was the first time all year the Vikings DIDN'T throw the ball on at least
69% of their snaps.

THIRD MAN: Last week did affirm that Addison may actually be the No. 3 wide receiver in the offense behind Justin Jefferson and K.J.
</item 168>

<item 169>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
That one went for 32 yards against the Eagles in Week 1. Since then his longest reception has been for seven yards.

SAINTS: Are sixth-best in rushing average to RBs (3.6) and are top-10 in basically every single run defense metric you could think of, including missed tackles
with just nine on the year. The only rusher to exceed 10 Fantasy points against them, PPR or not, was Derrick Henry in Week 1. He had 13 PPR points. No one's
run for a touchdown on them either.

SAINTS: Aren't quite as impressive against running backs through the air, but they're not awful. Figure them as league average across the board except in
YAC/reception (8.53), but that was due to a massive catch-and-run by Henry in Week 1.
</item 169>

<item 170>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Fantasy Football is all about the matchups. Even though you drafted your team with certain hopes and intentions, your weekly lineup decisions shouldn't be
determined by the order you picked your players in. You need to check who your players play and make sure you've got the right guys in -- and the wrong guys
out.

It's too early to be absolutely sure on which matchups will be easy and which ones will be tough, but we can take some educated guesses based on healthy
personnel, defensive schemes, track records and key details of offenses. The things we know can help us minimize the impact of the things we don't know. This
should lead to better decisions being made.

We'll go through every game and highlight the players who aren't obvious starts and sits (because you don't need to be told to start Justin Jefferson). You
should feel more comfortable starting or sitting players based on the information given, and feeling comfortable with your Fantasy lineup before the games start
is the best feeling in the world.
</item 170>

<item 171>
Fantasy Football Week 16 Wide Receiver Preview: Waiver adds, DFS plays, and more (CBSSports.com, 2023-12-19T20:51:32+00:00)
I'm hoping for a bounce back in Week 16. Dontayvion Wicks WR GB Green Bay • #13

Age: 22 • Experience: Rookie Weekly Breakdown MATCHUP @ CAR GB -5 O/U 37.5 OPP VS WR 22nd WR RNK 35th ROSTERED 15% YTD Stats REC 31 TAR 49 REYDS 491 TD 1 FPTS/G
6.5 If Christian Watson and Jayden Reed remain out then Wicks might just be the best option available. He should certainly be started in more leagues than he is
currently rostered in. His seven targets in Week 15 were a career high and part of a trend. His snap share has increased for three weeks in a row.

WR Preview DFS Plays

Top DFS Play (WR Preview) Projections powered by Sportsline CeeDee Lamb WR DAL Dallas • #88

Age: 24 • Experience: 4 yrs.
</item 171>

<item 172>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
STEVENSON: Nothing has changed in terms of his efficiency. We can blame the offensive line to some degree but Stevenson has averaged 0.97 yards before contact
per rush this season. That ranks 30th out of 41 qualifying running backs. And if you think that's bad then consider his yards after contact per rush average of
1.79, which is dead last among those same 41 qualifiers.

EXPLOSIVE RUNS: Stevenson has one (1) explosive carry of 12 or more yards. It was against Miami. It went 12 yards. This is a big change from 2022 when he had 21
explosive runs and an explosive run rate of 10%, which was eighth-best.

RECEIVING: Is averaging 3.6 targets per game and catching 67% of them but is getting just 7.3 yards per catch and has one (1) explosive catch of 16 or more
yards.
</item 172>

<item 173>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
FILM ON PITTS: There's no change in his explosiveness whatsoever. He's running at a slower-than-expected pace, but the Jaguars still paid him plenty of
attention defensively, creating a double-whammy that left him without many targets. His longest opportunity was a deep ball from Desmond Ridder that was
well-placed and perfectly leapt for by Pitts, but he couldn't secure it to the ground, nor was he separated from cornerback Tyson Campbell at all. Pitts was
best on shorter routes against zone coverage.

ARTHUR SMITH: Said this week that Pitts isn't at 100%, adding " there are certain things, you see him, and he's doing really well right now and there are
certain things that he can't [do well]. It's been a journey back. He's going to get there."
</item 173>

<item 174>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
If they're ailing, the Rams would be smart to try and use the run game early and often. Expect a low-scoring game.

STARTS: Kyren Williams, Amari Cooper, Puka Nacua, David Njoku, Jerome Ford,

Kyren Williams, Amari Cooper, Puka Nacua, David Njoku, Jerome Ford, SITS: Cooper Kupp (flex at best), Kareem Hunt, Tutu Atwell, Tyler Higbee, Royce Freeman,
both QBs, both DSTs (low-end options)

Cooper Kupp (flex at best), Kareem Hunt, Tutu Atwell, Tyler Higbee, Royce Freeman, both QBs, both DSTs (low-end options) SLEEPERS: Elijah Moore (PPR flex)

Start Him (Lineup Decisions) Projections powered by Sportsline Amari Cooper WR CLE Cleveland • #2

Age: 29 • Experience: 9 yrs.
</item 174>

<item 175>
Fantasy Football WR PPR Rankings Week 14: Who to start, best sleepers at wide receiver (Sporting News, 2023-12-07T22:11:00+00:00)
WEEK 14 DFS:

DK lineup | FD lineup | Best values | Best stacks

Who are the biggest potential WR busts in Week 14?

It's tough to trust Calvin Ridley (@ Browns), Drake London (vs. Buccaneers), Jordan Addison (@ Raiders), and Jayden Reed (@ Giants) this week. Although Ridley
has produced of late, a brutal matchup against a Browns coverage unit that entered Week 13 allowing the second-fewest fantasy points per game (FPPG) to WRs
raises a red flag, and it's only compounded by the loss of Trevor Lawrence (ankle). London's week-to-week output is way too unpredictable, and with the fantasy
season on the line for some of you, there's no reason to roll London out.

Addison is likely to take a step back with Jefferson back in the fold, while the Packers' receiving situation is too dispersed to put faith into Reed in PPR
formats, though he might get a boost with Christian Watson (hamstring) banged up.
</item 175>

<item 176>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Weekly Breakdown MATCHUP @ WAS WAS -6 O/U 44.5 OPP VS QB 23rd PROJ PTS 17.3 QB RNK 10th YTD Stats PAYDS 861 RUYDS 134 TD 8 INT 5 FPTS/G 20.4 This isn't that big
of a step-up in competition for Fields, but it is for his offensive line. The deep-ball opportunities are a huge plus if Fields has good protection like he had
last week. But if the short-week preparation doesn't scare you a little, his lack of rushing should since we're effectively starting him only for his passing
chops. I'm not sure I'm comfortable with that. Anthony Richardson and Jordan Love have more potential than Fields this week, but guys like Russell Wilson,
Trevor Lawrence, Dak Prescott and Jared Goff don't. You just might not have a better option than Fields.
</item 176>

<item 177>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
Even concepts like utilizing Jalen Hurts' mobility on downfield throws and targets to D'Andre Swift are things the Niners have dealt with successfully this
season. Not that you'll sit any of your usual Eagles starters in Fantasy, but some might underwhelm given the circumstances. P.S.: They play at Dallas next
week.

STARTS: Jalen Hurts, Christian McCaffrey, A.J. Brown, DeVonta Smith, Brock Purdy, Brandon Aiyuk, Deebo Samuel, George Kittle, D'Andre Swift, 49ers DST

Jalen Hurts, Christian McCaffrey, A.J.
</item 177>

<item 178>
Fantasy Football Week 16 Wide Receiver Preview: Waiver adds, DFS plays, and more (CBSSports.com, 2023-12-19T20:51:32+00:00)
Weekly Breakdown MATCHUP @ NYJ NYJ -3 O/U 37 OPP VS WR 14th WR RNK 30th ROSTERED 58% YTD Stats REC 56 TAR 77 REYDS 549 TD 5 FPTS/G 11 Samuel was the top waiver
wire add at wide receiver last week as well, but he still sits at just 57% rostered. He has three straight games with double-digit Fantasy points and he's
topped 19 in two of those games. The matchup isn't great but it's easier for him than it is for Terry McLaurin and Jahan Dotson.
</item 178>

<item 179>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
Both Darrell Henderson and Royce Freeman (@ Cardinals) would be decent dart throws in a week filled with byes, but their floors in a zero-bye week seem too low
to trust them if Kyren Williams is back and at 100 percent. The matchup is juicy, but we have no idea what to expect from a touch-share perspective, so these
guys are no better than desperation, TD-dependent flexes.

Speaking of guys coming back from injury, we saw Khalil Herbert (@ Vikings) return to the field for Chicago against the Lions last week. However, his
performance left a lot to be desired. He finished with just 35 yards on 16 carries and wound up vastly overshadowed by Justin Field's 100-yard rushing effort.
Even worse, D'Onta Foreman scored the Chi's lone rushing TD on the afternoon.

I don't care what your team looks like — you shouldn't be starting Chuba Hubbard or Miles Sanders (@ Titans).
</item 179>

<item 180>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
The Cowboys wound up paying the price through the air for playing a ton of zone coverage instead. It was suggested by a friend that they didn't want to get
burned by long runs by Christian McCaffrey. I guess that worked. The combination of the 49ers defense running hot and the Browns offense figuring to get stuffed
should make for at least a game script for Purdy to have decent numbers. I'm not making the mistake again of benching Purdy -- I'd start him over Trevor
Lawrence, Geno Smith and Jared Goff.

LAST WEEK: Took on one of the toughest pass rushes in football and slayed them for four touchdowns on just 24 pass attempts. Of his seven incompletions, one was
dropped, two were batted at the line of scrimmage, another was a throwaway and two more were defensed. Purdy was off-target on 0.0% of his throws.
</item 180>

<item 181>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Weekly Breakdown MATCHUP vs NO NO -1.5 O/U 42.5 OPP VS WR 14th PROJ PTS 12.8 WR RNK 23rd YTD Stats REC 25 TAR 36 REYDS 467 TD 3 FPTS/G 17.9 I'm not sure the
Saints will back off of their aggressive man-to-man coverage even if Stroud's stats suggest they should, and that could open the door for Collins to pick up
some targets. Unfortunately, neither of his matchups are particularly favorable. I could see Collins getting a lot of short targets and for that reason alone
I'd be OK starting him as a flex option in PPR ahead of Tyler Lockett and Chris Godwin, but behind Jakobi Meyers, Jaylen Waddle and Gabe Davis.

LAST WEEK: Even in a game where the Texans lost Tank Dell to a concussion before the half, Collins couldn't get much going.
</item 181>

<item 182>
Cowboys vs. 49ers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-08T22:47:03+00:00)
— The Purdy-to-Aiyuk connection continues to get stronger. Aiyuk goes for 23 yards to give the 49ers some breathing room after opening their drive with a false
start.

49ers 21, Cowboys 10

10:17 p.m. FIELD GOAL — The 49ers' defense tightens the screws and limits Dallas to a field goal. Brandon Aubrey drills it from 50 yards out, and it's down to a
21-10 lead for San Francisco.

10:13 p.m. — Prescott hits CeeDee Lamb for a big 29-yard gain. That quickly takes the Cowboys into 49ers territory to start the second half.

End of first half: 49ers 21, Cowboys 7

9:58 p.m. — San Francisco's defense is all over the Cowboys yet again. It's Dre Greenlaw's turn to sack Prescott, and Dallas is waving the white flag on the
half.
</item 182>

<item 183>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
I'd rather start Jahmyr Gibbs, Dameon Pierce and Najee Harris.

LAST WEEK: His playing time hit a season-low 43% of the snaps as he continued losing third-down work to Chuba Hubbard. It hasn't crushed his reception totals at
all but it's notable that his only game with more than four grabs came with Andy Dalton under center. Sanders also played just 31% of the Panthers' second-half
snaps, a big-time change after his second-half snaps were a lot closer to Hubbard's in Weeks 2 and 3.

SANDERS: His yards per carry has tumbled like a bowling ball downstairs this season, going from 4.0 against the Falcons to 3.1 against the Saints to 2.7 against
the Seahawks to 1.5 against the Vikings. Tough matchups? Sure, even including the Vikings. Doesn't mean it's not a good look.
</item 183>

<item 184>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Then Prescott HAD to throw deep to try and climb back into the game and got sloppy on two of his interceptions (a third bounced off of Michael Gallup's hands).
He didn't even play the last 12 minutes of the game and the Cowboys got blown out.

THIS SEASON: Prescott's completion rate is fine (69.4%) and his off-target rate is low (8.1%). So what's the problem? Prescott's ADOT is 6.5, ranking 28th among
33 qualifying quarterbacks. He's actually second-to-last in pass attempts of 10-plus Air Yards; only Daniel Jones has thrown fewer. And the scary part is that
his ADOT was over a yard lower (5.4) going into last week's game, so the Cowboys tried to let him air it out and the plan completely backfired.
</item 184>

<item 185>
Fantasy Football WR PPR Rankings Week 14: Who to start, best sleepers at wide receiver (Sporting News, 2023-12-07T22:11:00+00:00)
Broncos) caught just five-of-nine targets last week, but as L.A.'s only reliable receiving option, a get-right game feels likely this week. Justin Jefferson (@
Raiders) is set to suit up for the first time since Week 5, and as we alluded to earlier, he's a must-start whenever he's active.

Stefon Diggs (@ Chiefs) hasn't totaled 100-plus receiving yards in any of his past six games, but he has every chance to get back on track against a Chiefs
coverage unit that showed some leaks in Sunday's loss to the Packers.

WEEK 14 FANTASY ADVICE:

Sleepers | Busts | Projections | Start-sit

Who are the best fantasy WR sleepers, waiver pickups in Week 14?

Elijah Moore (vs. Jaguars), Noah Brown (@ Jets), Odell Beckham Jr. (vs. Rams), Jonathan Mingo (@ Saints), and Xavier Gipson (vs.
</item 185>

<item 186>
Fantasy Football WR PPR Rankings Week 14: Who to start, best sleepers at wide receiver (Sporting News, 2023-12-07T22:11:00+00:00)
The league's leading receiver, Tyreek Hill (vs. Titans in Week 14), stands as the unquestioned WR1 for Week 14 after torching the Commanders to the tune of five
catches, 157 yards, and two TDs. CeeDee Lamb (vs. Eagles) and the Cowboys look to avenge their road loss to the Eagles in Week 9, as Dallas' WR1 routinely has
double-digit reception potential.

Amon-Ra St. Brown (@ Bears) was relatively quiet this past week, but he's likely to rebound against a Bears defense that he totaled nine catches for 95 yards
against in Week 11. A.J. Brown (@ Cowboys) reached the century mark for the first time in four games in Week 13, and another high-usage day looks to be in store
for a potential shootout.

Keenan Allen (vs. Broncos) caught just five-of-nine targets last week, but as L.A.
</item 186>

<item 187>
Fantasy Football WR PPR Rankings Week 14: Who to start, best sleepers at wide receiver (Sporting News, 2023-12-07T22:11:00+00:00)
Colts

79 Michael Gallup, Cowboys vs. Eagles

80 Brandon Powell, Vikings @ Raiders

81 Chris Moore, Titans @ Dolphins

82 Rashod Bateman, Ravens vs. Rams
</item 187>

<item 188>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
Weekly Breakdown MATCHUP @ LAR LAR -3.5 O/U 40.5 OPP VS WR 3rd PROJ PTS 11.4 WR RNK 23rd YTD Stats REC 47 TAR 86 REYDS 765 TD 2 FPTS/G 12.3 It appears Cooper
will play through a rib injury he suffered last week, and it also appears he'll catch passes from new Browns quarterback Joe Flacco. This is actually a great
thing for Cooper; over his past two weeks his ADOT sat at 7.57 yards, which was roughly half of what it was in his first nine games at 15.42 yards. Clearly, the
Browns wanted Cooper to run shorter routes and make things easier on rookie QB Dorian Thompson-Robinson.
</item 188>

<item 189>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
He has more upside than Jerry Jeudy, Jahan Dotson and Tutu Atwell but I'd rather take a shot on Drake London, Terry McLaurin or Chris Godwin.

LAST WEEK: Over 19 snaps without Justin Jefferson last week, Osborn ran 18 routes and caught both of his two targets for 30 total yards. The receiving average
was delightful, but the small-sample target share (12.5%) was saddening. What's funny is that Osborn's target share was much higher when Jefferson was playing
(23.3%) but his receiving average tanked (6.3).

FILM: Osborn didn't beat coverage with his speed last week and his burst and agility were just OK. His 22-yard catch came on a Kirk Cousins scramble where he
waited in a spot and Cousins hit him, then Osborn ran inside instead of outside where he might have been able to score.
</item 189>

<item 190>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
COLLINS: It's minor but Collins does see a higher target per route run rate against man coverage (25%) than zone (22.2%). He also has a higher catch rate
(87.5%) and higher receiving average (23.3) against man than zone (65.4% and 17.8). However, he's run nearly four times as many routes against zone coverage
compared to man.

MATCHUPS: It's also worth pointing out that Collins' two really big games came in Week 2 (vs. Indianapolis) and Week 4 (vs. Pittsburgh), both teams that rank in
the bottom-10 in Fantasy points allowed to wide receivers. The Saints are in the top half.

STROUD: Has been outstanding against man coverage all year, completing a higher rate of passes (67.6%) for 3.5 more yards per attempt (11.1) than versus zone
(7.6).
</item 190>

<item 191>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Weekly Breakdown MATCHUP @ LAC DAL -2.5 O/U 51 OPP VS QB 21st PROJ PTS 18.9 QB RNK 15th YTD Stats PAYDS 1061 RUYDS 45 TD 5 INT 4 FPTS/G 13.8 Trusting Prescott
is a tall task, even in what looks like a favorable matchup. The Cowboys might pivot to a slower approach with Tony Pollard handling the run game more than he
has been over the past couple of games. That could take pressure off of Prescott, but it doesn't mean he'll unload statistically. I'd rather start Sam Howell,
Jared Goff and Matthew Stafford.

LAST WEEK: A nightmare scenario as Prescott tried to get aggressive on downfield throws early and missed until he hit KaVontae Turpin for a 26-yard touchdown.
</item 191>

<item 192>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
STEVENSON: The Patriots front five has gone through all kinds of issues and as a result have contributed to Stevenson averaging 0.98 yards before contact per
rush this season. That ranks 29th out of 44 qualifying running backs. And if you think that's bad then consider his yards after contact per rush average of
1.75, which is dead-last among those same 44 qualifiers.

EXPLOSIVE RUNS: Stevenson has one (1) explosive carry of 12 or more yards. It was against Miami. It went 12 yards. This is a big change from 2022 when he had 21
explosive runs and an explosive run rate of 10%, which was eighth-best.

RECEIVING: Is averaging 4.0 targets per game and catching 75% of them but is getting just 7.3 yards per catch and has one (1) explosive catch of 16 or more
yards.
</item 192>

<item 193>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
His off-target rate in the fourth was 9.1%, which was closer to what he had averaged in his first three games (13.6%).

BRONCOS: Have allowed season-best Fantasy numbers to each of the past three quarterbacks they've played this season. They're a terrific matchup for anybody
right now. Remember this when we talk about the Jets.

COMMANDERS: Sport a slightly below-average pass rush pressure rate thanks to only one game all year with a rate over 30% (52.7% at Denver, and Wilson still had
a great game even if you take away a Hail Mary touchdown catch). They rank seventh in sacks (13) and 13h in pressures (53), which again floats around league
average.

BEARS: Rank league-worst in pass rush pressure rate allowed at 47.4% of their snaps -- nearly one out of every two drop backs is pressured.
</item 193>

<item 194>
Fantasy Football WR PPR Rankings Week 13: Who to start, best sleepers at wide receiver (Sporting News, 2023-11-29T20:27:00+00:00)
A.J. Brown (vs. 49ers) faces a sound San Francisco coverage unit in Sunday's NFC Championship rematch, but his ability to dominate in the red zone still makes
him a top-10 PPR play. Ja'Marr Chase (@ Jaguars) averaged over 20 yards per reception in Week 12, and although the drop-off from Joe Burrow to Jake Browning is
massive, Chase still has WR1 upside given his usage.

Michael Pittman Jr. (@ Texans) faces a Texans' pass defense that's been shredded the past few weeks, so another 100-yard receiving day could be in store. Jaylen
Waddle (@ Commanders) is also looking to post his second consecutive 100-plus yard day, which could come to fruition against a struggling Commanders' coverage
unit. Tank Dell (vs. Broncos) continues to rise up our PPR rankings, rounding out our top 10 as a trusted option of C.J. Stroud's.
</item 194>

<item 195>
Seahawks-Cowboys Fantasy Start 'Em Sit 'Em Week 13: Should you start Zach Charbonnet, Jake Ferguson on TNF? (Sporting News, 2023-11-30T21:31:00+00:00)
Seahawks vs. Cowboys: FanDuel single-game lineup

MVP (1.5X): Cowboys RB Tony Pollard $14,500

AnyFLEX: Cowboys QB Dak Prescott $17,500

AnyFLEX: Seahawks WR Tyler Lockett $11,000

AnyFLEX: Cowboys TE Jake Ferguson $9,000

AnyFLEX: Seahawks WR Jaxon Smith-Njigba $8,000

This construction maxes out the salary on FD and is very similar to the DK philosophy of focusing on Pollard, this time not stacking with the defense.
</item 195>

<item 196>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
But just three players have averaged over 4.0 yards per carry: Joe Mixon (4.5 yards per run, didn't have 100 total yards, didn't score), Zack Moss (4.1 yards
per run, ran for 122 yards on 30 carries and caught a touchdown) and Pierre Strong (9.8 yards per carry, most of it coming in garbage time last week).

HISTORY: Harris had over 120 total yards and a touchdown in a Week 17 win in Baltimore last year. He also scored on them with exactly 50 total yards against
them in at home in Week 14. He has posted at least 10 non-PPR points in 3 of 4 career games.
</item 196>

<item 197>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
But they float around league average in catch rate allowed (77.8%, below league average) and yards per catch (8.9, better than league average). However, no team
has allowed more first-down receptions to tight ends (17). Keep in mind, this defense hasn't seen tight ends better than Evan Engram, Sam LaPorta or Dalton
Schultz.

COMMANDERS: Throw to their tight ends on 26.3% of their throws, fourth-most in football. But that hasn't always meant a huge target share for Thomas. In Weeks 1
and 5 he saw at least 22.9% of Sam Howell's targets. He left Week 2 after suffering a concussion and was absent in Week 3; then was not part of the game plan
much in Week 4 (7.7% target share against Philadelphia). Perhaps it's all health related and Thomas' volume from last week will stick.
</item 197>

<item 198>
Fantasy Football RB Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:07:00+00:00)
Why rush him back if Green Bay is already winning games?

D'Onta Foreman (ankle) missed Chicago's game before the bye, and his status remains unclear heading into Week 14. If he's healthy, he'll likely start in
Chicago's backfield, but it's anyone's guess how carries will be divvied up after Roschon Johnson surprisingly led the way in Week 12.

We'll be updating these standard RB rankings all week, so check back for the latest player movement.

Fantasy RB Rankings Week 14: Who to start, sit at running back

Rankings based on standard, non-PPR scoring

Rank Player

1 Christian McCaffrey, 49ers vs. Seahawks

2 Austin Ekeler, Chargers vs. Broncos

3 Travis Etienne, Jaguars @ Browns

4 David Montgomery, Lions @ Bears

5 Raheem Mostert, Dolphins vs. Titans

6 De'Von Achane, Dolphins vs.
</item 198>

<item 199>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
Weekly Breakdown MATCHUP vs SEA DAL -9 O/U 47.5 OPP VS TE 1st PROJ PTS 8.3 TE RNK 11th YTD Stats REC 40 TAR 58 REYDS 421 TD 4 FPTS/G 9.6 If you start Ferguson,
you're basically hoping for a touchdown grab or for him to see a ton of targets in a come-from-behind effort. The Cowboys are expected to lead this matchup
pretty handily, which can squash the upside for a lot of yardage from Ferguson. As for his chances of scoring, 37% of his targets (7 of 19) over the past five
weeks have come in the red zone. That's good. But the Seahawks have allowed one touchdown to a tight end all season (David Njoku, Week 8)! Mark Andrews had a
great game against Seattle, but even he didn't score.
</item 199>

<item 200>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
At least all of them went to his wideouts. All were in the red zone, none were on deep throws and none were on WR screens.

Sit Him (Lineup Decisions) Projections powered by Sportsline Najee Harris RB PIT Pittsburgh • #22

Age: 25 • Experience: 3 yrs. Weekly Breakdown MATCHUP vs BAL BAL -4 O/U 38 OPP VS RB 12th PROJ PTS 9.3 RB RNK 30th YTD Stats RUYDS 210 REC 4 REYDS 34 TD 0
FPTS/G 7.1 The Steelers' lack of scoring opportunities really crushes the upside for Harris, who admittedly has improved this season and could be on his way to
being a reliable RB2. The Ravens have been pretty good against the run but they can give up some numbers. Harris is a volume-based back who is at best a low-end
starting option given everything that's going on.
</item 200>
=== END ITEM id=b6649261b7c64bd9 ===
