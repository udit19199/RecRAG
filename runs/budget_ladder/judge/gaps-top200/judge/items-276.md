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

=== ITEM id=ed61d627661e2e50 ===
Gold sentences and facts:
Sentence 0: 10:59 p.m. — The Cowboys are moving the ball now, when it's a bit too late.
  Fact 0.0: At 10:59 p.m., the Cowboys are moving the ball.
  Fact 0.1: The Cowboys are moving the ball when it is a bit too late.
Sentence 1: Mixon has been forced to step up without Burrow under center, doubling as a runner and receiver for Cincinnati.
  Fact 1.0: Mixon has been forced to step up.
  Fact 1.1: Burrow is not under center.
  Fact 1.2: Mixon is forced to step up without Burrow under center.
  Fact 1.3: Mixon doubles as a runner for Cincinnati.
  Fact 1.4: Mixon doubles as a receiver for Cincinnati.

Retrieved items:
<item 1>
Seahawks-Cowboys Fantasy Start 'Em Sit 'Em Week 13: Should you start Zach Charbonnet, Jake Ferguson on TNF? (Sporting News, 2023-11-30T21:31:00+00:00)
When the Seahawks and Cowboys meet in Dallas on "Thursday Night Football" to open NFL Week 13 (8:15 p.m. ET, Amazon Prime Video), it will be a prime-time
matchup featuring two potential playoff teams and plenty of key fantasy football start 'em, sit 'em question marks.

With a game total of 47.5 and the Cowboys favored by three field goals, it may be another rout for the home team against a weaker opponent. Dallas has some
red-hot fantasy assets, while Seattle's struggling offensive skill players might be best suited for fantasy benches.
</item 1>

<item 2>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
If that doesn't make you feel good about Conner, then you'll especially dislike that he's averaged 0.42 yards before contact on his runs since Murray's return,
good for 44th out of 47 running backs (Breece Hall and Derrick Henry had it worse). Pittsburgh's unit held the Bengals and Browns in consecutive weeks to 0.5
yards before contact or less. If you start Conner, don't expect an efficient day and pray to Ye Olde Fantasy Gods for a garbage-time touchdown. I'd rather trust
Jaylen Warren, Chuba Hubbard and A.J. Dillon.

Start 'em 10.0-7.00 6.99 - 5.01 5.00 - 0 Sit 'em

Expect plenty of rushing.
</item 2>

<item 3>
Fantasy Football RB Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:07:00+00:00)
Patriots

22 Jerome Ford, Browns vs. Jaguars

23 Alexander Mattison, Vikings @ Raiders

24 Najee Harris, Steelers vs. Patriots

25 Ezekiel Elliott, Patriots @ Steelers

26 Gus Edwards, Ravens vs. Rams

27 James Cook, Bills @ Chiefs

28 Zack Moss, Colts @ Bengals

29 Keaton Mitchell, Ravens vs. Rams

30 AJ Dillon, Packers @ Giants

31 Dameon Pierce, Texans @ Jets

32 Aaron Jones, Packers @ Giants

33 Clyde Edwards-Helaire, Chiefs vs. BIlls

34 Jerick McKinnon, Chiefs vs. Bills

35 Roschon Johnson, Bears vs. Lions

36 Tyjae Spears, Titans @ Dolphins

37 Kareem Hunt, Browns vs. Jaguars

38 Tyler Allgeier, Falcons vs. Buccaneers

39 Chuba Hubbard, Panthers @ Saints

40 D'Onta Foreman, Bears vs.
</item 3>

<item 4>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
But there's something else -- Love was pass rush ignorant, meaning he didn't let the Lions' pressure scare him, even if it did wind up overwhelming him for some
early-game sacks.

RAIDERS: Deserve credit for trying -- in the past two weeks they lead the NFL in pass rush pressure rate and are 10th in blitz rate. Playing weaker offensive
lines in Pittsburgh and L.A. have helped boost those numbers, but quarterbacks are still finding success to the tune of 13.9 yards per catch and 7.07
YAC/reception over those two games, both bottom-three in the league. And, both quarterbacks the Raiders played in Weeks 3 and 4 each posted at least 22 Fantasy
points (Kenny Pickett, Justin Herbert without his second-best receiver and without his top running back).

RAIDERS: The hunch is the Raiders will keep bringing the blitz and play a lot of gutsy man coverage behind it.
</item 4>

<item 5>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
That figure was 7.8 in Mahomes’ first year as the starter and has climbed every season since. It’s a testament to the Chiefs’ adaptability, but also a
reflection of plummeting explosive play rates.

Exec comment: “Yeah, it looks harder for them on offense until Mahomes finds (Travis) Kelce on every major third down, every major two-minute play, every major
touchdown. Kansas City has the luxury of their best players being their toughest players. Chris Jones is a very tough player. Kelce is a very tough player.
Mahomes is a very tough player. You wonder why they win the games? Because the games are won by the toughest teams most of the time.”

• Philadelphia Eagles: Has Jalen Hurts regressed? Where are the explosive pass plays?

What I think: Explosive passing is down through most of the league, including for the Eagles.
</item 5>

<item 6>
Cowboys vs. 49ers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-08T22:47:03+00:00)
MORE: Why Brock Purdy remains one of the NFL's cheapest starting quarterbacks

The Sporting News tracked live scoring updates and highlights from "Sunday Night Football" between the Cowboys and 49ers. Check out all of the key moments you
might have missed.

Cowboys vs. 49ers final score

1 2 3 4 F Cowboys 0 7 3 0 10 49ers 7 14 7 14 42

Cowboys vs. 49ers results, highlights from 'Sunday Night Football'

(All times Eastern)

Final: 49ers 42, Cowboys 10

11:26 p.m. — That'll do it! The 49ers trounce the Cowboys and reassert themselves as one of the NFL's most dominant teams. Through five games, San Francisco is
unbeaten.

11:24 p.m. — These teams are trading possessions as the clock winds down.
</item 6>

<item 7>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
Before the third-and-1 play, the Bengals call a timeout, their second of the half.

10:46 p.m.: A crucial turnover this late in the game. Allen hits Kincaid up the middle, but as the tight end is flipped up in the air, he loses his grasp on the
ball, and the Bengals recover it at the Cincinnati 13.

10:44 p.m.: The Bills try some trickery on first down with a lateral and flea flicker, but Allen fires it empty down the right side. He then scrambles for nine
before he's stopped by Mike Hilton. He sneaks for a yard as the Bills pick up the first at the Cincinnati 22.

Third quarter

10:40 p.m.: Back-to-back plays with Cook, with him rushing for three then catching a pass for six to bring up third-and-1 at the Bengals' 35.
</item 7>

<item 8>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
: Mixon gets five yards on a run outside to the right, he's pushed out of bounds, but that will do it. The Bengals can kneel the game out and will win 24-18.

11:19 p.m.: Mixon rushes for four yards to bring up a third-and-4 at the Bills' 37, and bring up the two-minute warning. A first down will win the game for the
Bengals, since Buffalo cannot stop the clock. A stop on third will bring up an interesting decision for Zac Taylor and Cincinnati.

11:17 p.m.: Mixon rushes for two yards after the big gain, and the Bills use their final timeout with 2:37 left.

11:17 p.m.: Feels like a time to run the ball, right? Well, not to the Bengals, who trust Burrow to air out a deep pass to Boyd for 32 yards to the Bills 43.
</item 8>

<item 9>
2024 NFL Mock Draft: Bengals' Joe Burrow gets another playmaker; four QBs go in Round 1, but Pats opt for WR (CBSSports.com, 2023-11-17T20:07:09+00:00)
From From Carolina Panthers Round 1 - Pick 1 Caleb Williams QB USC • Jr • 6'1" / 215 lbs Projected Team Chicago PROSPECT RNK 2nd POSITION RNK 1st Justin Fields
is expected to return to the field this week, but is it too little, too late? Chicago will have a chance to take a quarterback No. 1 overall and it may be too
much to pass up a second consecutive year.

Round 1 - Pick 2 Drake Maye QB North Carolina • Soph • 6'4" / 230 lbs Projected Team N.Y. Giants PROSPECT RNK 5th POSITION RNK 2nd There was doubt about Daniel
Jones' viability as a long-term starter when he signed his extension. Following his ACL injury, there is no less concern.
</item 9>

<item 10>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
LAST WEEK: Kmet kept rolling as Justin Fields' second-favorite target, turning five throws into a 5-42-1 stat line versus a Commanders defense that had shut
down the Cardinals, Bills and Eagles tight ends to start the season.

PAST TWO GAMES: Really since the Bears told Chase Claypool to take a hike, Kmet has become a focal point of the offense. He's averaged seven targets per game
with a 24.6% target share to go along with four red-zome targets and three end-zone targets. He's second to D.J. Moore in all of those categories except
red-zone targets, where he's first -- and by a lot (no one else has more than one, including Moore).

BEARS: May need Kmet as a short-area target to help make up for some of the run game as the Bears are expected to not only be without Khalil Herbert but also
rookie Roschon Johnson.
</item 10>

<item 11>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
49ers

26 Javonte Williams, Broncos vs. Browns

27 AJ Dillon, Packers @ Lions

28 Jerome Ford, Browns @ Broncos

29 Devin Singletary, Texans vs. Jaguars

30 Kareem Hunt, Browns @ Broncos

31 James Cook, Bills @ Eagles

32 Jaylen Warren, Steelers @ Bengals

33 Najee Harris, Steelers @ Bengals

34 Khalil Herbert, Bears @ Vikings

35 Tyler Allgeier, Falcons vs. Saints

36 Chuba Hubbard, Panthers @ Titans

37 Ezekiel Elliott, Patriots @ Giants

38 Latavius Murray, Bills @ Eagles

39 Roschon Johnson, Bears @ Vikings

40 Joshua Kelley, Chargers vs. Ravens

41 Keaton Mitchell, Ravens @ Chargers

42 Ty Chandler, Vikings vs. Bears

43 Dameon Pierce, Texans vs.
</item 11>

<item 12>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Plus the Browns just saw the Cowboys play 90% of their snaps in zone coverage and Purdy cooked them like BBQ chicken.

PURDY: Has been sensational against both man and zone coverages this season. His completion rate and yards per attempt are noticeably higher against zone, but
five of his seven passing touchdowns have come versus man coverage. However, Purdy's been at his worst when pressured (like most quarterbacks), completing 50%
of his throws for 6.7 yards per attempt with a gaudy 15.9% off-target rate. These stats are actually better than they were last week.

BROWNS: Rank third in pass rush pressure rate at 41.5% and blitz at an above-average 29.3% rate. Granted, the Cowboys ranked higher than that last week and got
beat anyway.
</item 12>

<item 13>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
That one went for 32 yards against the Eagles in Week 1. Since then his longest reception has been for seven yards.

PATRIOTS: Have run one (1) play inside the opponents' five-yard line this entire season. That should help explain the lack of touchdowns for Stevenson.

RAIDERS: Rank in the bottom 10 versus RBs in yards per carry allowed (4.3) and yards after contact per rush allowed (3.04). But they're also in the top-10 in
most rush attempts by RBs faced (24.4 per game) and they've given up just three rushing touchdowns and an explosive run on 4.9% of their snaps (that's actually
10th best). And would you believe only one running back has scored more than 15 PPR points against the Raiders this season? It's James Cook.
</item 13>

<item 14>
NFL Week 13 injuries: Browns to start Joe Flacco with Dorian Thompson-Robinson out, Saints' Olave questionable (CBSSports.com, 2023-12-01T22:52:36+00:00)
Bengals at Jaguars (-8.5), Monday

Bengals : CB Cam Taylor-Britt (quad/ankle), D'Ante Smith (knee), Jay Tufele (illness) OUT

: CB Cam Taylor-Britt (quad/ankle), D'Ante Smith (knee), Jay Tufele (illness) OUT Jaguars: CB Tyson Campbell (hamstring), RB Travis Etienne (ribs), TE Brenton
Strange (foot), TE Luke Farrell (toe) QUESTIONABLE

The Bengals got good news on the injury front ahead of Monday's game against the Jaguars. Wide receiver Tee Higgins (hamstring/ankle) and linebacker Logan
Wilson (ankle/foot) are set to play, according to head coach Zac Taylor. Higgins and Wilson were full participants in practice. Cornerback Cam Taylor-Britt hurt
his foot in practice and is out.
</item 14>

<item 15>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Tannehill could have more time to throw accurately.

Start 'em 10.0-7.00 6.99 - 5.01 5.00 - 0 Sit 'em

Sneaky Sleeper (Lineup Decisions) Projections powered by Sportsline Joe Burrow QB CIN Cincinnati • #9

Age: 27 • Experience: 4 yrs. Weekly Breakdown MATCHUP @ ARI CIN -3 O/U 44.5 OPP VS QB 25th PROJ PTS 20.8 QB RNK 19th YTD Stats PAYDS 728 RUYDS 3 TD 2 INT 2
FPTS/G 8.9 Look, if there's a matchup Burrow could piece together a decent stat line in, this would be it. Or Denver. Or Chicago. You get the gist.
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
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
Brown, DeVonta Smith, Brock Purdy, Brandon Aiyuk, Deebo Samuel, George Kittle, D'Andre Swift, 49ers DST SITS: Eagles DST

Start 'em 10.0-7.00 6.99 - 5.01 5.00 - 0 Sit 'em

Jordan Love has posted 20-plus Fantasy points in three straight games, but it's his past two where there's been some real improvement in his play including a
low 8.3% off-target rate to go with a 68.1% completion rate and 8.2 yards per attempt. The step-up in competition to the Chiefs will clearly impact him and his
offensive line, which played better in their games against the Chargers and Lions.
</item 17>

<item 18>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
SINCE CHUBB GOT HURT: Ford has averaged 4.3 yards per rush and 7.7 yards per catch with three total touchdowns (including the catch he had on the play after the
Chubb injury). His 69-yard cross-field run at Pittsburgh has certainly helped his numbers out; without it he has zero touches of 20-plus yards and his only run
for more than 10 yards came with a holding penalty.

SNAPS: Ford has yet to dominate snaps at running back for the Browns, playing right around 60% in Weeks 3 and 4. In fact, Ford does not have more than 14
touches in a single game since taking over for Chubb, but it's been just two games.

HERE COME THE 49ERS: On the year they've held enemy running backs to 3.7 yards per carry with an explosive run rate of 1.7% (which somehow is only second-best
in football).
</item 18>

<item 19>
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
</item 19>

<item 20>
Seahawks-Cowboys Fantasy Start 'Em Sit 'Em Week 13: Should you start Zach Charbonnet, Jake Ferguson on TNF? (Sporting News, 2023-11-30T21:31:00+00:00)
Here's looking at who to start in seasonal leagues and DFS lineups from the latest edition of TNF:

MORE THURSDAY NIGHT FOOTBALL:

DK lineup | FD lineup | ATS pick | Best props

Seahawks: Who to start, sit in fantasy football on TNF

Sit: QB Geno Smith

Smith has dropped from the top 12 last season to cumulative QB20 in 2023. He's had two great starts and three so-so ones, but the rest has been forgettable. The
Cowboys have allowed only two strong fantasy performances by quarterbacks, (Brock Purdy and Jalen Hurts), and we don't expect Smith to make it three.

Sit: RB Zach Charbonnet

There was a black fly in the Charbonnet against the 49ers last week.
</item 20>

<item 21>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
I'd rather start both Colts RBs, Javonte Williams and Chuba Hubbard if Miles Sanders is out.

LAST WEEK: After James Conner left with an injury, Demercado played 100% of the Cardinals snaps. They could have used veteran RB Corey Clement to help him out
but kept him on special-teams duty. And Demercado actually played fairly well, flashing solid speed and physicality on his runs with some patience blended in.
He's not as big as Conner but he played kind of like him.

THIS WEEK: Arizona released a depth chart with second-year back Keaontay Ingram as the first stringer. It is expected that Ingram will work with Demercado in
the Cardinals backfield this week.

INGRAM: Through 15 regular-season games over two years, Ingram has averaged 1.9 rush yards per carry. His career-long run is 13 yards.
</item 21>

<item 22>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
BILLS: Got their first test against tight ends last week in Evan Engram and swarmed him -- he caught 4 of 8 targets for 28 yards. He is used similarly to
Waller, which makes Buffalo's game plan for slowing Waller down easy to carry over this week. Their pass rush should also impact the Giants passing game and may
force Waller to run shorter routes so he gets open quicker.

Start 'em 10.0-7.00 6.99 - 5.01 5.00 - 0 Sit 'em

Sit Him (Lineup Decisions) Projections powered by Sportsline Dak Prescott QB DAL Dallas • #4

Age: 30 • Experience: 8 yrs.
</item 22>

<item 23>
FanDuel Picks Week 14: Best NFL DFS lineup advice for daily fantasy football tournaments (Sporting News, 2023-12-07T22:17:00+00:00)
WEEK 14 FANTASY ADVICE:

Sleepers | Busts | Projections | Start-sit

FanDuel Picks Week 14: NFL DFS lineup for GPP tournaments

Sunday main slate, $60,000 budget

QB Gardner Minshew, Colts @ Bengals ($6,900). Minshew Mania is eyeing a postseason spot and has the Colts with a 7-5 record heading into the final few weeks of
the season. Now he gets a Bengals team that's limping to the finish thanks to Joe Burrow's thumb injury that cost him the season. The Colts are a motivated
bunch in a tight AFC South, while evidence continues to mount that they knocked the Shane Steichen hire out of the park. Minshew is a capable fantasy starter,
as shown by his 312 yards and two TDs last week, and he's certainly worth another DFS flier in a week that offers very few worthwhile value options.

RB Joe Mixon, Bengals vs.
</item 23>

<item 24>
Cowboys vs. 49ers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-08T22:47:03+00:00)
11:24 p.m. — These teams are trading possessions as the clock winds down. There was a brief skirmish officials had to break up as frustrations mount for Dallas.

11:14 p.m. — A sack by Kevin Givens ends Rush's first drive of the night and sets up a Bryan Anger punt. Backups are in nearly all around for the 49ers.

11:09 p.m. — Cooper Rush is in the game for the Cowboys...

11:07 p.m. — Mitch Wishnowsky with an excellent punt for the 49ers, who are just trying to get through the rest of the game injury-free.

11:04 p.m. — Sam Darnold has entered the game with 49ers. So, that's where we are with 12 minutes still on the clock.

11:00 p.m. INTERCEPTION — So much for that.
</item 24>

<item 25>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
They weren't awful against Dallas last week on a per-touch basis, but neither finished with more than 12 touches. Even worse, no Carolina back has enjoyed a
60-yard rushing game since Oct. 15. Bad offensive line, negative game scripts, awful coaching — it's all bad, man!

What are the biggest RB injuries in Week 12?

Second-year Seahawks back Kenneth Walker III suffered an oblique injury in Week 11 that the ever-hip Pete Carroll referred to as "legit." KW3 has a better
chance of missing multiple weeks than he does at suiting up for Seattle's Thanksgiving Day game against Fred Warner and the 49ers. If Zach Charbonnet somehow
finds himself on your waiver wire, an early Merry Christmas to you if you have the FAAB or a high waiver priority.

The hits just keep on coming for the Packers' Aaron Jones, who suffered a knee injury but seems to have at least caught a break in the sense that he didn't tear
his ACL.
</item 25>

<item 26>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
However, even a moderate MCL sprain could mean a multi-week absence for the injury-prone veteran back, especially in a lost season for the 4-6 Pack. Rookie
Emanuel Wilson also hurt his shoulder in Week 11, so AJ Dillon could be getting the keys to Green Bay's backfield castle (although it's more of an oversized
shack, at this point).

Dolphins rookie De'Von Achane, who looked like the runaway Offensive Rookie of the Year earlier this season, looked to have aggravated his MCL injury upon his
Week 11 return against the Raiders. Achane has a chance to return for Miami's Week 12 tilt with the Jets on Friday, but we wouldn't be surprised if the 7-3
'Fins play it safe and keep him out until he's back to 100 percent. Meanwhile, Miami placed backup Salvon Ahmed on IR with a foot injury, so Jeff Wilson Jr.
could be back in play as a handcuff stash.
</item 26>

<item 27>
Fantasy Football RB PPR Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:09:00+00:00)
Eagles

15 Kyren Williams, Rams @ Ravens

16 Joe Mixon, Bengals vs. Colts

17 Javonte Williams, Broncos @ Chargers

18 Derrick Henry, Titans @ Dolphins

19 D'Andre Swift, Eagles @ Cowboys

20 Jaylen Warren, Steelers vs. Patriots

21 Alexander Mattison, Vikings @ Raiders

22 Jerome Ford, Browns vs. Jaguars

23 Kenneth Walker III, Seahawks

24 Najee Harris, Steelers vs. Patriots

25 James Cook, Bills @ Chiefs

26 Zack Moss, Colts @ Bengals

27 Keaton Mitchell, Ravens vs. Rams

28 AJ Dillon, Packers @ Giants

29 Ezekiel Elliott, Patriots @ Steelers

30 Aaron Jones, Packers @ Giants

31 Jerick McKinnon, Chiefs @ Bills

32 Tyjae Spears, Titans @ Dolphins

33 Gus Edwards, Ravens vs. Rams

34 Dameon Pierce, Texans @ Jets

35 Roschon Johnson, Bears vs.
</item 27>

<item 28>
Fantasy Football RB PPR Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:09:00+00:00)
Kansas City's front-seven has been tough against speedsters and more vulnerable to power backs, and the 5-11, 190-pound Cook 100 percent falls into the former
category. Temper your expectations.

We feel the same way about Zach Charbonnet (@ 49ers). It's great that the Week 13 injury he sustained on Thursday night was just a bruise, but it's not great
that he now faces a 49ers defense that already stifled him on Thanksgiving. You're probably starting him if Kenneth Walker III remains out with his oblique
injury, but consider other options if you have the depth. The floor and ceiling remain low against this uber-confident Niners D.

Tyler Allgeier (vs. Buccaneers) continues to see his role diminish for the NFC South-leading Falcons, with dum-dum coach Arthur Smith finally realizing that
Bijan Robinson gives the ATL the best chance at continued success.
</item 28>

<item 29>
Cowboys vs. 49ers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-08T22:47:03+00:00)
11:00 p.m. INTERCEPTION — So much for that. Oren Burks gets the 49ers' third interception of the night as Prescott continues to struggle against this San
Francisco defense.

10:59 p.m. — The Cowboys are moving the ball now, when it's a bit too late. Tony Pollard rips off a 26-yard run to finally break through.

49ers 42, Cowboys 10

10:53 p.m. TOUCHDOWN — And just like that, Jordan Mason runs in for another 49ers touchdown! This is ugly on all levels for the Cowboys, and Leighton Vander
Esch is now down as well. 42-10, 49ers.

10:52 p.m. INTERCEPTION — Fred Warner now has a sack, forced fumble and an interception tonight. A pass from Prescott is deflected into his hands, and the 49ers
have another instant scoring opportunity.
</item 29>

<item 30>
NFL Week 13 injuries: Browns to start Joe Flacco with Dorian Thompson-Robinson out, Saints' Olave questionable (CBSSports.com, 2023-12-01T22:52:36+00:00)
For Taylor, he underwent surgery on his thumb this week and is expected to miss at least a couple of weeks, which will thrust Zack Moss into a more prominent
role in the Colts backfield.

Burks is the only Titan to have an injury designation entering the weekend, but the wideout was a full participant in Friday's practice. However, he will need
to clear the final stages of concussion protocol in order to play.

Dolphins (-9.5) at Commanders

Every player who the Dolphins listed as questionable for Sunday's game against Washington was able to practice on a limited basis on Friday. That includes
Cotton and Lamm, who both were DNPs earlier in the week. Rookie running back De'Von Achane was a full participant in Friday's practice and head coach Mike
McDaniel said he will play this week after missing time with a knee injury.

Washington could be without its starting center this weekend as it plays host to Miami.
</item 30>

<item 31>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
10:19 p.m.: A healthy Burrow can be a game-changer for the Bengals, and he shows it on third-and-4, scrambling out of the pocket and picking up seven yards and
the first to keep the drive going.

10:18 p.m.: Bengals feeding Mixon to start the drive, with him rushing for three then catching a pass for three to set up a third-and-4.

10:17 p.m.: Williams returns the kickoff to the 16, but a penalty pushes the spot back to the Cincinnati 8.

10:13 p.m. Bills scoring play: Allen, on a third-and-9, tries to connect with Davis in the end zone, but the ball falls incomplete. Tyler Bass drills the
34-yard field goal to at least get the Bills a few points. Bengals 21, Bills 10

10:12 p.m.: Pressure to Allen has limited him on each of the past two passes.
</item 31>

<item 32>
NFL power rankings: Lions, 49ers level up; Texans jump Bengals, Bills; Jets, Patriots sink to bottom for Week 11 (Sporting News, 2023-11-13T21:54:00+00:00)
32. Carolina Panthers 1-8 (31)

The Panthers found better defense and special teams to keep them in the game in Chicago, but Bryce Young still can't unlock a limited passing game and the
offensive line and running game hasn't help nearly enough.
</item 32>

<item 33>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
That takes this game to the two-minute warning.

9:36 p.m.: The Bengals get within a yard, with Burrow firing a short pass over the middle to Boyd, who picks up nine yards to set up a fourth-and-1, and another
decision for Cincinnati at the Bills' 36.

9:32 p.m.: Back-to-back incompletions from Burrow out to Hudson and Chase to start the drive. Third-and-10 coming up.

9:31 p.m.: Irwin returns the punt nine yards to the Bills' 45 yards. Back-to-back Cincinnati drives starting in Buffalo territory.

9:30 p.m.: Huge sack by the Bengals as BJ Hill gets to Allen at the Bills' 8. Buffalo will have to punt. Huge three-and-out after a disappointing Bengals'
offensive possession.

9:28 p.m.: Cook rushes for six to start the drive, then picks up two yards to the 17 to set up a third-and-2.
</item 33>

<item 34>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
Burrow and Boyd get the @Bengals past midfield on the first play of the drive



📺: #BUFvsCIN on NBC

📱: Stream on #NFLPlus https://t.co/T6GLEfxpQv pic.twitter.com/SOTyFnyzp7 — NFL (@NFL) November 6, 2023

11:16 p.m.: Bengals start the drive at the 25.

11:13 p.m. Bills scoring play: There's the big strike Bills fans have been waiting for. Allen fires a deep shot to Diggs, who beat rookie corner DJ Turner for
the 17-yard touchdown. The Bills convert on the two-point conversion, throwing again to Diggs to make it a six-point game. Bengals 24, Bills 18

11:12 p.m.: Bills move quickly into the red zone, as Allen connects with Shakir for three yards then a short pass to Murray for six yards.
</item 34>

<item 35>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
I'd rather start Jahmyr Gibbs, Dameon Pierce and Najee Harris.

LAST WEEK: His playing time hit a season-low 43% of the snaps as he continued losing third-down work to Chuba Hubbard. It hasn't crushed his reception totals at
all but it's notable that his only game with more than four grabs came with Andy Dalton under center. Sanders also played just 31% of the Panthers' second-half
snaps, a big-time change after his second-half snaps were a lot closer to Hubbard's in Weeks 2 and 3.

SANDERS: His yards per carry has tumbled like a bowling ball downstairs this season, going from 4.0 against the Falcons to 3.1 against the Saints to 2.7 against
the Seahawks to 1.5 against the Vikings. Tough matchups? Sure, even including the Vikings. Doesn't mean it's not a good look.
</item 35>

<item 36>
NFL power rankings: Lions, 49ers level up; Texans jump Bengals, Bills; Jets, Patriots sink to bottom for Week 11 (Sporting News, 2023-11-13T21:54:00+00:00)
But the reeling defense and pass protection continue to be un-winnable assets.

24. Atlanta Falcons 4-5 (20)

The Falcons were forced into another QB change because of injury. They found a few more answers offensively but that position still made it an overall mess. The
defense also doesn't seem to be well prepared to different styles of offenses.

25. Green Bay Packers 3-6 (25)

The Packers saw some improved work from Jordan Love and his young weapons as they spread the ball well in the passing game, but the run defense woes and key
holes in coverage have all but doomed their playoff hopes.

26. Los Angeles Rams 3-6 (26)

The Rams are hoping to find a few more answers during a bye, as Sean McVay has seen his good coaching job earlier in the season go by the wayside with key
offensive injuries.
</item 36>

<item 37>
NFL Week 13 injuries: Browns to start Joe Flacco with Dorian Thompson-Robinson out, Saints' Olave questionable (CBSSports.com, 2023-12-01T22:52:36+00:00)
Washington could be without its starting center this weekend as it plays host to Miami. Larsen, who missed Wednesday's practice due to a knee injury, was
limited on Friday and is officially listed as questionable. Meanwhile, the Commanders will play Week 13 without Forbes Jr., who has been sidelined since
suffering an elbow injury against the Giants in Week 11. Head coach Ron Rivera called the injury "significant" earlier this week.

Broncos at Texans (-3)

Denver's lone player with an injury designation for Week 13 is Mathis, who did not practice Friday after being limited on Thursday. Outside of him, the Broncos
are healthy heading into this matchup with Houston. Wideouts Jerry Jeudy (groin) and Marvin Mims Jr. (hamstring) were both full participants on Friday after
being limited on Thursday.

Dell logged back-to-back days as a limited participant in practice to end the week and is officially questionable.
</item 37>

<item 38>
NFL power rankings: Lions, 49ers level up; Texans jump Bengals, Bills; Jets, Patriots sink to bottom for Week 11 (Sporting News, 2023-11-13T21:54:00+00:00)
21. New York Jets 4-5 (18)

Aaron Rodgers can't come back soon enough, and going for a December miracle might be too late after two straight key losses to the Chargers and Raiders. Zach
Wilson will always cap the potential of a talented offense that keeps making mistakes. The Bills and Dolphins in back-to-back division games next might be their
season.

22. Denver Broncos 4-5 (24)

The Broncos got another big win against a AFC power, sandwiching their Week 9 bye with upsets over the Chiefs and Bills. The offense has hit a balanced grooved
with Russell Wilson and the defense is making a lot more plays, too.

23. Washington Commanders 4-5 (21)

The Commanders should be pleased about Sam Howell and the offense showing more fight with additional weapons and the running backs look better all-around again.
But the reeling defense and pass protection continue to be un-winnable assets.

24.
</item 38>

<item 39>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
Steve Spagnuolo's defense has been blitzing its tails off over the past two weeks (nearly 50% of their snaps against the Eagles and Raiders), so the hunch is
they'll apply maximum pressure to that O-line in an effort to make Love more off-target than he's been and, hopefully, get some turnovers. Only one receiver has
had more than 15 PPR points against the Chiefs in their past four games (Jakobi Meyers last week), making it tough to expect grand games from Love's favorite
targets. I'd expect shutdown cornerback L'Jarius Sneed to line up across from Christian Watson the most -- and Jayden Reed the least.
</item 39>

<item 40>
2024 NFL Mock Draft: Bengals' Joe Burrow gets another playmaker; four QBs go in Round 1, but Pats opt for WR (CBSSports.com, 2023-11-17T20:07:09+00:00)
From From Cleveland Browns Round 1 - Pick 24 Bralen Trice EDGE Washington • Jr • 6'4" / 274 lbs Projected Team Houston PROSPECT RNK 26th POSITION RNK 5th DeMeco
Ryans is not going to settle for one or two pass rushers. He wants an Army. Bralen Trice paired with Jonathan Greenard and Will Anderson Jr. is a solid
foundation.

Round 1 - Pick 25 Denzel Burke CB Ohio State • Jr • 6'1" / 190 lbs Projected Team Miami PROSPECT RNK 36th POSITION RNK 6th Injuries have plagued Miami's
cornerback room. So the Dolphins add more depth in the form of Ohio State's Denzel Burke.
</item 40>

<item 41>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Sure, even including the Vikings. Doesn't mean it's not a good look.

NOT SURPRISINGLY: Sanders has two runs of 12-plus yards through four games -- and neither went more than 15 yards. It's not all on him -- the offensive line for
the Panthers barely gave him any daylight last week (and for much of the year) and defenses aren't yet scared of getting beat by Bryce Young's arm.

LIONS: Are a tough matchup, giving up 2.9 yards per rush to running backs on the season. That ranks top-three, as does their yards before contact allowed (0.49)
and runs of 10-plus yards allowed (three). Forgive them for the 2.38 yards after contact per rush allowed -- that's only fifth-best in the league. Only Kenneth
Walker, on the strength of two touchdowns, has had more than five non-PPR and nine PPR points against these Lions.
</item 41>

<item 42>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
Two touchdowns.



Strap in folks!



via @NFL pic.twitter.com/uzNNA2IqSr — Sunday Night Football on NBC (@SNFonNBC) November 6, 2023

8:37 p.m.: Allen scrambles out of the pocket, then flips a 15-yard pass out to Khalil Shakir for 22 yards up to the Bengals' 15. He follows that up by
connecting with Kincaid for 13 yards out to the Cincinnati 2. These offenses are moving fast.

8:35 p.m.: Stop if you've heard this before: Allen to Stefon Diggs. The dynamic duo connect for nine yards up the middle on a third-and-5, then they connect
again for a huge 34-yard strike, with Diggs catching a short pass and carving through the left sideline down to the Bengals' 37.

Stefon Diggs is built different!
</item 42>

<item 43>
NFL power rankings: Lions, 49ers level up; Texans jump Bengals, Bills; Jets, Patriots sink to bottom for Week 11 (Sporting News, 2023-11-13T21:54:00+00:00)
Their defense should be getting a little better to support their often explosive offense. They should feel good about a Week 11 rebound vs. the Raiders.

7. Pittsburgh Steelers 6-3 (9)

The Steelers are playing the way Mike Tomlin wants, with the running game rolling to big totals with Jaylen Warren and Najee Harris and the defense doing what
it needs, more so vs. pass than run, in key moments. You can't argue with the overachieving results.

8. Cleveland Browns 6-3 (10)

The Browns proved they can win games with defense in another way, with big plays. They also have more offensive pop when Deshaun Watson plays well and the
running game doesn't slump. Their playoff hopes look much better after their stunning comeback vs. the Ravens.

9.
</item 43>

<item 44>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
Now they'll take on a Bengals offense that was borderline lucky to even score 10 points last week against the Steelers. Two of Ja'Marr Chase's four receptions
were tipped by Steelers first, then the Bengals' longest pass play was on a designed dump-off pass to Joe Mixon for 39 yards. Jake Browning had his moments
evading the pass rush but his arm strength is just not very good. Expect the Jaguars to bring plenty of heat to Browning, then lean into Travis Etienne on the
ground to bring home a win.
</item 44>

<item 45>
Cowboys vs. 49ers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-08T22:47:03+00:00)
8:27 p.m. — A little bit of chaos as Deebo Samuel drops a ball that was pretty close to being a fumble, but it's all a non-issue as Dallas is hit with an
offsides penalty. The 49ers are right about in field goal range.

8:25 p.m. — After a facemask penalty and a nine-yard pass to Brandon Aiyuk, the 49ers are already over midfield.

8:23 p.m. — Kickoff is a bit on the later end, but we are about to get underway. The 49ers will start with the ball.

8:10 p.m. — Jerry Jones said this week that this game will be a test of how the Cowboys match up with the NFL's best, as if there wasn't already pressure on
Dallas to show something after the 49ers knocked them out of the playoffs in back-to-back years.

7:56 p.m. — Frank Gore and Vernon Davis are in the house!
</item 45>

<item 46>
Fantasy Football RB PPR Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:09:00+00:00)
Spears contributed 20 yards on the game-tying drive in the fourth quarter and another 27 yards in OT, but Mike Vrabel's squad ultimately lost. In what should be
a high-scoring game against the Super Bowl-hopeful 'Fins, we like Spears to be busy as rookie QB Will Levis's top check-down option -- assuming Henry
(head/neck) is out, of course.

Ezekiel Elliott (@ Steelers) is another potential fill-in who should produce at least flex-worthy stats this week. With Rhamondre Stevenson (ankle) on the
shelf, Elliott could see 20 touches. Similarly, Kenneth Gainwell (@ Cowboys) and Roschon Johnson (vs. Lions) could see big upticks in touches if D'Andre Swift
and D'Onta Foreman can't suit up, but we're not as confident those backs can produce given their matchups.
</item 46>

<item 47>
Cowboys vs. 49ers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-08T22:47:03+00:00)
9:37 p.m. — Deebo Samuel takes some big hits but gets the 49ers down to the one-yard line. San Francisco is knocking on the door again.

9:35 p.m. — The Cowboys had done a pretty nice job of containing McCaffrey to this point, but the former Pro-Bowler takes a screen pass for 19 yards to push the
Niners to the edge of the red zone.

9:31 p.m. — Aiyuk with a quick 15-yard catch to start the 49ers' drive. He's up to 35 yards on three catches.

49ers 14, Cowboys 7

9:27 p.m. TOUCHDOWN — KaVontae Turpin flashes his speed, gets separation, and hauls in Prescott's pass in the end zone! A perfectly drawn-up 26-yard play puts
Dallas right back in this game.
</item 47>

<item 48>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
The Bengals defense has really only let up big games to receivers who catch touchdowns.

LOCKETT: Already the team leader in target share for the season, Lockett sees more targets on a route-run basis against man coverage (28%) compared to zone
(21%). He also does better with them, averaging a full 2.0 more yards per catch and with a much higher explosive play rate (14.3% compared to 5.0% against
zone).

Start 'em 10.0-7.00 6.99 - 5.01 5.00 - 0 Sit 'em

Sneaky Sleeper (Lineup Decisions) Projections powered by Sportsline Jeff Wilson RB MIA Miami • #23

Age: 28 • Experience: 6 yrs.
</item 48>

<item 49>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
There isn’t a Josh Allen on the Giants or Vikings.

Minnesota in particular finds itself in an interesting spot, with Kirk Cousins approaching free agency and playing well enough, most likely, to keep the Vikings
from climbing too high in the draft order.

Advertisement

“They already gave a contract to (tight end) T.J. Hockenson, and they are going to give one to (receiver) Justin Jefferson,” an exec said. “Now, what? Are you
going into the rookie pool and taking the fourth-best quarterback in the draft? You can look like Atlanta with (Desmond) Ridder pretty quick.”

6. Two-minute drill: There were already many ways to win a game before the Dolphins invented another one.

The Dolphins were one of 223 teams since 2000 to be favored by at least 13.5 points in a regular-season or playoff game. Seventeen of those 223 teams fell
behind by 14 or more. Six of the 17 won anyway.
</item 49>

<item 50>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
Burrow completed 31-of-44 passes for 348 yards with a pair of touchdowns, while Allen went 26-for-38 with 258 passing yards, one passing touchdown and an
interception. He also rushed eight times for 44 yards and another score.

With the win, the Bengals move into the final wild-card spot behind the Steelers and Browns, while the Bills are bumped down to the outside-looking-in of the
AFC playoff race.

Sporting News tracked live scores and highlights from the "Sunday Night Football" matchup. Follow for updates throughout the Bills-Bengals matchup.

Bills vs. Bengals score

1 2 3 4 F Bills 7 0 3 8 18 Bengals 14 7 0 3 24

Bills vs. Bengals live updates, highlights from 'Sunday Night Football'

(All times Eastern)

Fourth quarter

11:21 p.m.
</item 50>

<item 51>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
They also blitz at about the league average rate. In theory this should not be a difficult matchup for Prescott, but

KELLEN MOORE: Prescott's QB coach and/or playcaller for the prior five seasons will be coaching the Chargers offense on Sunday, but he's sure to have spilled
the beans on Prescott's tendencies. We've seen offensive coordinators come back to wreck their old teams all the time and could see it again on Sunday.

FANTASY: The only quarterback to not get at least 22 Fantasy points against the Chargers was Raiders rookie Aidan O'Connell.
</item 51>

<item 52>
2024 NFL Mock Draft: Bengals' Joe Burrow gets another playmaker; four QBs go in Round 1, but Pats opt for WR (CBSSports.com, 2023-11-17T20:07:09+00:00)
The Jaguars have to figure out their protection issues this offseason, though.

Round 1 - Pick 28 Kingsley Suamataia OT BYU • Soph • 6'6" / 325 lbs Projected Team San Francisco PROSPECT RNK 37th POSITION RNK 7th San Francisco needs to make
multiple changes to its offensive line this offseason. Replacing Colton McKivitz with Kingsley Suamataia is Stage 1 of the transformation.

Round 1 - Pick 29 Kalen King CB Penn State • Jr • 5'11" / 190 lbs Projected Team Baltimore PROSPECT RNK 8th POSITION RNK 1st Marlon Humphrey and the entire
Baltimore secondary has struggled to stay healthy. Kalen King adds some depth to the unit.
</item 52>

<item 53>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
As recently as 2020 he leaned on Hunter Henry while with the Chargers, and even in two of his hey-day years with the Bills did he work tightly with Charles
Clay. He shouldn't be a detriment.

THIS SEASON: Waller has the highest target share on the G-Men, but it's 20.8%. His ADOT also sits at 8.9, and both that number and the target share got lifted
up by the Giants' decision to force-feed targets to Waller last week. He also ran more downfield routes than we're used to seeing. If the Giants stick with this
then Waller can meet some of his lofty expectations. But I think if Brian Daboll had it his way he'd try to find explosive plays from all of his receivers and
spread the ball around.
</item 53>

<item 54>
NFL power rankings: Lions, 49ers level up; Texans jump Bengals, Bills; Jets, Patriots sink to bottom for Week 11 (Sporting News, 2023-11-13T21:54:00+00:00)
They also seemed invigorated for Jonathan Gannon on defense and special teams. Look for the Cardinals to finish strong and play a whole lot of spoiler.

30. New England Patriots 2-8 (28)

The Patriots tried to win a game by hiding Mac Jones and their quarterbacks in general. They almost pulled it off with the running game dominating and
short-handed defense making a lot of plays, but they didn't see the results in Germany ahead of a tough bye for Bill Belichick.

31. New York Giants 2-8 (30)

The Giants can just flush away this season without Daniel Jones and Tyrod Taylor. The injuries go to their offense early and remained relentless, and now their
defense is falling apart, too. The question is, will Brian Daboll get a massive mulligan after his rookie playoff leadership?

32.
</item 54>

<item 55>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
That's a huge penalty as it backs the Bills out of field-goal range back to the Bengals' 48. NBC's Terry McAulay says that Allen threw it well past Davis, which
is what made it intentional grounding.

9:47 p.m.: Two more completions to Kincaid, first for four then another for no gain. But Taylor-Britt is injured on the second pass, and the Bengals have to use
a timeout to look him over on the field.

9:45 p.m.: Bills start at the 25, and Allen wastes no time getting Buffalo up the field. He finds Shakir for 22 yards to the 47, then hits Kincaid for 11 to get
Buffalo in Cincinnati territory at the 42.

9:44 p.m. Bengals scoring play: Sample lines up in the backfield, darts out, catches a short pass and races it to the end zone to add to Cincinnati's lead.
</item 55>

<item 56>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
Fans expected this to be an offensive showdown against two premier quarterbacks. And after the first three drives of the game, it sure appeared that's how it
would go. The Bengals scored an opening-drive touchdown on just nine plays, matched quickly by a Bills' scoring drive of seven plays and 3:15. The Bengals
re-took the lead on a 5:28 scoring drive to wrap up the first.

From there, however, "Mad Scientist" Lou Anarumo's defense kept Josh Allen and the Bills off balance offensively for most of the remainder of the game. The next
four drives of the half went punt, interception, punt, end of half.

Burrow and the Bengals, meanwhile, hit a few bumps in Buffalo territory, but scored a touchdown on their final drive of of the first half to take a two-score
lead into the locker room.
</item 56>

<item 57>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
The Cowboys wound up paying the price through the air for playing a ton of zone coverage instead. It was suggested by a friend that they didn't want to get
burned by long runs by Christian McCaffrey. I guess that worked. The combination of the 49ers defense running hot and the Browns offense figuring to get stuffed
should make for at least a game script for Purdy to have decent numbers. I'm not making the mistake again of benching Purdy -- I'd start him over Trevor
Lawrence, Geno Smith and Jared Goff.

LAST WEEK: Took on one of the toughest pass rushes in football and slayed them for four touchdowns on just 24 pass attempts. Of his seven incompletions, one was
dropped, two were batted at the line of scrimmage, another was a throwaway and two more were defensed. Purdy was off-target on 0.0% of his throws.
</item 57>

<item 58>
NFL power rankings: Lions, 49ers level up; Texans jump Bengals, Bills; Jets, Patriots sink to bottom for Week 11 (Sporting News, 2023-11-13T21:54:00+00:00)
They need Matthew Stafford to help save face the rest of the way or the season will look a lot like 2022.

27. Tennessee Titans 3-6 (27)

Will Levis is going through rookie lumps after his dazzling debut as the brutal offensive line woes exacerbated by injuries are getting to him and the entire
Titans offense. The Titans still need to keep starting him, because they can't overcome those systemic problems or those in overall pass defense.

28. Chicago Bears 3-7 (29)

The Bears don't care how they win, but they should be pleased their running game and defense bailed out their limited passing game with Tyson Bagent to secure
another win in Week 10. They will hope to finish strong with Justin Fields soon.

29. Arizona Cardinals 2-8 (32)

The Cardinals got an immediate spark for their offense with Kyler Murray and James Conner back.
</item 58>

<item 59>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
But just three players have averaged over 4.0 yards per carry: Joe Mixon (4.5 yards per run, didn't have 100 total yards, didn't score), Zack Moss (4.1 yards
per run, ran for 122 yards on 30 carries and caught a touchdown) and Pierre Strong (9.8 yards per carry, most of it coming in garbage time last week).

HISTORY: Harris had over 120 total yards and a touchdown in a Week 17 win in Baltimore last year. He also scored on them with exactly 50 total yards against
them in at home in Week 14. He has posted at least 10 non-PPR points in 3 of 4 career games.
</item 59>

<item 60>
Bills vs. Chargers odds, props, predictions: Buffalo faces struggling L.A. with eyes on AFC playoff picture (Sporting News, 2023-12-21T19:35:54+00:00)
Before Week 15, Cook hadn’t rushed more than 17 times in a game. After carrying 25 times vs. Dallas (and earning AFC Offensive Player of the Week status), BIlls
fans must be extremely hopeful that their offensive attack continues to involve Cook handling more than 20 rushes per game.

Cook’s 179-yard outburst coupled with backup Ty Johnson’s shoulder injury in Week 15 should both contribute to Cook garnering 20-plus touches this week.

Chargers betting news: Los Angeles limps toward the finish line

The Chargers were supposed to be good but are not. It seemed unlikely that coach Brandon Staley was going to be their guy past this year, especially on the
heels of their crushing playoff exit in Jacksonville where they blew a 27-point lead and lost in historic fashion. However, giving up 63 points to a team that
had just been shut out 3-0 four days earlier was enough to cause Los Angeles ownership to hit the shred button.
</item 60>

<item 61>
2024 NFL Mock Draft: Bengals' Joe Burrow gets another playmaker; four QBs go in Round 1, but Pats opt for WR (CBSSports.com, 2023-11-17T20:07:09+00:00)
The Saints have a quality rotation of rushers until JT Tuimoloau eventually takes over.

From From Houston Texans Round 1 - Pick 20 Chop Robinson EDGE Penn State • Jr • 6'3" / 254 lbs Projected Team Arizona PROSPECT RNK 29th POSITION RNK 6th Arizona
adds an edge rusher with higher upside to Jonathan Gannon's defense.

Round 1 - Pick 21 Jayden Daniels QB LSU • Sr • 6'4" / 210 lbs Projected Team Minnesota PROSPECT RNK 76th POSITION RNK 8th The Joshua Dobbs story has been fun
but the reality is that Kirk Cousins will be a free agent after the season and the organization could opt for a change. Jayden Daniels has been one of the most
productive quarterbacks in football.
</item 61>

<item 62>
2023 NFL Week 11 injury roundup: Rams WR Cooper Kupp, Seahawks RB Kenneth Walker III among stars to exit (CBSSports.com, 2023-11-19T23:51:49+00:00)
The former All-Pro, who battled a lingering hamstring injury earlier this year, received attention on the sidelines after limping off, then left the game for
further evaluation in the locker room. He was ruled questionable to return. NFL Media reported on Monday that Kupp suffered a low ankle sprain and will be
evaluated going forward.

Darius Slayton (Giants) had a big impact against the Commanders, hauling in a deep score from Tommy DeVito, before exiting with an arm injury. He was ruled out
for the remainder of the contest halfway through the third quarter.

EDGE

Joey Bosa (Chargers) appeared to injure his right leg or foot while held in a block during a first-quarter pass-rushing attempt against the Packers. He limped
to the sidelines and was carted to the locker room, then ruled questionable to return.
</item 62>

<item 63>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
8:13 p.m.: Think the Bengals' fans are ready for this game? They're striping the stadium.

A look at the Paycor striping pic.twitter.com/9VsW19qGZ1 — Jay Morrison (@ByJayMorrison) November 6, 2023

8:12 p.m.: We're just minutes away from the start of this highly anticipated "Sunday Night Football" matchup.

Sunday Night Football's kicking into high gear!@carrieunderwood pic.twitter.com/7FlQhb198m — Sunday Night Football on NBC (@SNFonNBC) November 6, 2023

8:09 p.m.: Jason Garrett keeps it from being a clean sweep on the FNIA panel. He's the lone analyst that picks the Bills to beat the Bengals.
</item 63>

<item 64>
Cowboys vs. 49ers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-08T22:47:03+00:00)
49ers 35, Cowboys 10

10:47 p.m. TOUCHDOWN — Purdy hits Kyle Juszczyk for the 49ers' fifth touchdown of the night. That's four touchdowns for Purdy alone, and San Francisco is
pouring it all on the Cowboys.

End of third quarter: 49ers 28, Cowboys 10

10:43 p.m. — San Francisco is moving the ball inch-by-inch now, and the 'Niners are a yard away from making this a 25-point game.

10:38 p.m. — The 49ers are on the verge of entering the red zone after a 19-yard catch by Jauan Jennings. Purdy is up to 242 yards to go along with his three
touchdowns.

10:32 p.m. INTERCEPTION — Prescott heaves it downfield under pressure and it's intercepted by Tashaun Gipson.
</item 64>

<item 65>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
: Bengals try for a quarterback sneak, but he's stopped just short. Cincinnati then takes a delay of game, and Cincinnati is now backed up to a third-and-5.

9:16 p.m.: Hudson remains active in the passing game, catching a nine-yard pass from Burrow to start the drive. The Bills use their first timeout with 8:17 left
as the Bengals prepare for a second-and-1 from the Bills' 23.

9:15 p.m.: Allen makes his first mistake of the game. Taylor-Britt leaps in front of Gabe Davis and picks up his third interception of the season (Allen's ninth
of the year). That will give the Bengals excellent field position at the Bills' 32.

9:14 p.m.: Allen starts the drive trying again to connect with Harty on a deep shot, but it's overthrown.

9:11 p.m.: Burrow clearly wanted to go for it, but the Bengals decide to punt.
</item 65>

<item 66>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
Even concepts like utilizing Jalen Hurts' mobility on downfield throws and targets to D'Andre Swift are things the Niners have dealt with successfully this
season. Not that you'll sit any of your usual Eagles starters in Fantasy, but some might underwhelm given the circumstances. P.S.: They play at Dallas next
week.

STARTS: Jalen Hurts, Christian McCaffrey, A.J. Brown, DeVonta Smith, Brock Purdy, Brandon Aiyuk, Deebo Samuel, George Kittle, D'Andre Swift, 49ers DST

Jalen Hurts, Christian McCaffrey, A.J.
</item 66>

<item 67>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
We have the Cowboys back just outside our top five with a juicy matchup against a Washington D that just got lit up by Saquon and the G-men.

Raheem Mostert (@ Jets) should continue to eat for Miami, with rookie De'Von Achane (knee) unfortunately getting hurt almost immediately after returning from IR
(more on that later). Gang Green hasn't been nearly as good against the run as it has been against the pass, as Jets opponents have averaged 139 rushing yards
per game over the past two weeks. 'Fins backup Salvon Ahmed also landed on the IR with a foot injury, so consider stashing Jeff Wilson Jr. as a handcuff.

Rounding out the top 10, the trio of Travis Etienne (@ Texans), Josh Jacobs (vs. Chiefs), and Breece Hall (vs. Dolphins) will be looking to bounce back from
disappointing Week 11 outings on the ground.
</item 67>

<item 68>
NFL power rankings: Lions, 49ers level up; Texans jump Bengals, Bills; Jets, Patriots sink to bottom for Week 11 (Sporting News, 2023-11-13T21:54:00+00:00)
They can win with offense or defense. Dan Campbell is coach of the year.

4. San Francisco 49ers 6-3 (8)

The 49ers had a surprise offensive get-well game in Jacksonville with Brock Purdy leading the way and all his key supporting weapons doing damage, even without
Christian McCaffrey scoring. The biggest development was the defense going back to dominating a good offense.

5. Baltimore Ravens 7-3 (2)

The Ravens' offense is just fine with the running and passing of Lamar Jackson, but he still can't afford to make big mistakes, which he did vs. the Browns. The
defense needs to pick up the pieces, too, stat, ahead of facing the Bengals on a short week.

6. Miami Dolphins 6-3 (6)

The Dolphins got a much-needed bye to figure out how to beat the better teams in the league.
</item 68>

<item 69>
Prisco's Week 12 NFL picks: Jaguars beat Texans in AFC South battle, Saints get key divisional win vs. Falcons (CBSSports.com, 2023-11-23T21:30:38+00:00)
Dak Prescott plays well again. Cowboys roll.

Pick: Cowboys 32, Commanders 16 (Result: Cowboys 45-10)

Thursday, 8:20 p.m. ET (NBC, fubo)

This is a huge division game for two teams that have had a good rivalry over the past decade. The Seahawks are coming off a bad loss to the Rams, while the
49ers are coming off two dominant victories. Geno Smith is banged up, so his health is key. The 49ers have the look of a Super team again. They show it here.

Pick: 49ers 28, Seahawks 19 (Result: 49ers 31-13)

Friday, 3 p.m. ET (Amazon Prime Video)

This Friday game the day after Thanksgiving isn't what it was expected to be with the Jets being an offensive disaster.
</item 69>

<item 70>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
He played just 16% of the snaps to Zack Moss' 80%, and Moss handled nearly every third down, fourth down and snap inside the 10-yard line. Of note, Taylor
played just three second-half snaps.

FILM: Taylor looked as big and strong as I remember, and he wasn't shy about contact at all. I liked how he fought for yardage on pretty much every carry. He
did seem rusty when it came to processing his blocking and figuring out where to run -- it felt more like he ran up the backs of his linemen more than scan for
space to make cuts and elude defenders. It was a good first step.

FILM: Moss, meanwhile, had consistently great vision and used his combination of speed and power to crash through the Titans' front, especially when they
stacked the box against him on his 56-yard touchdown run.
</item 70>

<item 71>
Fantasy Injury Updates Week 10: News on Justin Jefferson, Ja'Marr Chase, T.J. Hockenson & Curtis Samuel (Sporting News, 2023-11-11T21:17:00+00:00)
Chase put a scare into the fantasy community on Wednesday when he was listed as a DNP, but after logging back-to-back limited practices, there is a lot more
optimism heading into Sunday. With Tee Higgins (hamstring) already ruled out, Cincinnati will be hoping Chase can feel healthy enough to play when they host the
Texans at 1 p.m. ET on Sunday.

The Bengals, despite getting a win over the Bills last Sunday, are a beaten-down bunch. Their defense will also be without a prominent edge rusher, Sam Hubbard,
complicating matters for a team hoping to stack wins as they compete for an AFC North crown. On the bright side, Joe Burrow appears to be finally healthy and
should have no problems targeting Tyler Boyd, Trenton Irwin, and Andrei Iosivas in the passing game. If Chase does end up suiting up, fantasy owners should
enjoy an even larger workload than the receiver already had.
</item 71>

<item 72>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
Stefon Diggs is built different! 😤 pic.twitter.com/ETX4EgKc41 — Sunday Night Football on NBC (@SNFonNBC) November 6, 2023

8:34 p.m.: Allen starts the Bills' drive off by finding Dalton Kincaid for a quick pass of five yards out of an RPO. He tries to hit him again on second down,
but can't connect.

8:33 p.m.: Ty Johnson returns the kickoff out to the Bills' 15, where Josh Allen and Co. will start their drive.

8:30 p.m. Bengals scoring play: Smith gets his first touchdown of the year, making a leaping grab over Jordan Poyer for a 7-yard touchdown. Bengals 7, Bills 0

Bengals fans can't ask for a better start. #RuleTheJungle
</item 72>

<item 73>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
Bills will have 1:37 with one timeout left in the half. Bengals 21, Bills 7

9:41 p.m.: Burrow dances out of traffic in the pocket and throws a perfect deep shot to Boyd, but he just loses the handle on it at the 2-yard line. Third-and-7
for Cincinnati.

9:40 p.m.: Bills looking to keep some time on the clock. Mixon picks up three yards to the 21, and the Bills use their second timeout right away.

9:37 p.m.: Bengals decide to go for it, and it works out. Chase sneaks past the defender, catches a pass from Burrow and takes it 11 yards to the Bills' 25.
That takes this game to the two-minute warning.

9:36 p.m.
</item 73>

<item 74>
NFL power rankings: Lions, 49ers level up; Texans jump Bengals, Bills; Jets, Patriots sink to bottom for Week 11 (Sporting News, 2023-11-13T21:54:00+00:00)
Stroud leading their offense and now they've found some running game, too. The defense is just making enough plays to put them in position to win high-scoring
games. Houston is a legitimate playoff contender under rookie coach DeMeco Ryans.

14. Cincinnati Bengals 5-4 (7)

The Bengals are battling some key injuries, leaving them much less room for error. Unfortunately, Joe Burrow made key mistakes and the defense wilted against
run and pass at home in the loss to the Texans.

15. Buffalo Bills 5-5 (12)

The Bills fell right into the trap game against the Broncos at home, losing because of more mistakes from Josh Allen. The defense can't tolerate those mistakes
with all of its injuries.

16.
</item 74>

<item 75>
FanDuel Picks Week 14: Best NFL DFS lineup advice for daily fantasy football tournaments (Sporting News, 2023-12-07T22:17:00+00:00)
RB Joe Mixon, Bengals vs. Colts ($7,200). Mixon has been forced to step up without Burrow under center, doubling as a runner and receiver for Cincinnati. Jake
Browning has relied heavily upon the veteran RB, evidenced by Mixon's two touchdowns on Monday night against the Jaguars. Burrow's injury has made Mixon
arguably the Bengals' top fantasy option now. We'll gladly insert the RB into the lineup in a good matchup against a Indianapolis team that's had some issues
defending RBs, notably getting torched by Derrick Henry and Tyjae Spears one week ago.

WEEK 14 DFS:

DK lineup | Best values | Best stacks

RB Breece Hall, Jets vs. Texans ($6,400). It's Week 14 and there is a Jets player in this DFS lineup. How bad can it get? The good news is that it can always
get worse, and Hall's role in this offense makes him a worthy dart throw in this lineup.
</item 75>

<item 76>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
It gets worse: The Panthers offense can't score and their run defense is so bad, leaving pass-negative game scripts for their opponents. Just two teams (the
Saints and Dolphins) have rostered multiple receivers with 10-plus PPR points against the Panthers in 2023. I'd sit Godwin for Josh Downs, Brandin Cooks,
Christian Watson and Curtis Samuel (especially if PPR).

Start 'em 10.0-7.00 6.99 - 5.01 5.00 - 0 Sit 'em

I wouldn't expect the Rams offensive line to handle the Browns' defensive front like they did the Cardinals' last week, but it must be mentioned that the Browns
run defense isn't anywhere near as dominant as it was earlier this year.
</item 76>

<item 77>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
Cover 7 | Monday A daily NFL destination that provides in-depth analysis of football’s biggest stories. Each Monday, Mike Sando breaks down the six most
impactful takeaways from the week.

The San Francisco 49ers entered Week 6 riding a 15-game winning streak and looking unstoppable with a young quarterback, Brock Purdy, who was making the game
look easy. They exited with a 19-17 defeat at Cleveland, injuries to key players and, for the first time this season, a question mark or two.

Advertisement

With the previously unbeaten Philadelphia Eagles also losing ugly Sunday, this edition of the Pick Six column addresses key questions facing Super Bowl
favorites with one-third of the 18-week regular season nearly complete.

So far this season, we’ve seen the Miami Dolphins set NFL records for offense, only to lose by four touchdowns in their lone game against a true contender.
We’ve seen the Kansas City Chiefs win with defense, sometimes in spite of their offense. We’ve seen the Buffalo Bills incur devastating injuries.
</item 77>

<item 78>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
They have done a nice job staying close in coverage on those throws.

ZONE COVERAGE: Jacksonville ranks fifth in zone coverage rate (78.5%) and figures to play a lot of it to keep eyes on Josh Allen and deter him from throwing
deep. They did the same to Patrick Mahomes in Week 2.

Start 'em 10.0-7.00 6.99 - 5.01 5.00 - 0 Sit 'em

Sit Him (Lineup Decisions) Projections powered by Sportsline Dameon Pierce RB HOU Houston • #31

Age: 23 • Experience: 2 yrs.
</item 78>

<item 79>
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
</item 79>

<item 80>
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
</item 80>

<item 81>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
: Much ado was made about the tight end position last week when Irv Smith Jr. fumbled in the red zone. Today, the first tight end to get involved in the game is
Tanner Hudson, who catches a six-yard pass and gets the first down.

8:26 p.m.: Williams gets the first two carries of the game by a Bengal, and he rushes right up the middle for seven yards on first down and then a pickup of one
trying to bounce outside.

8:24 p.m.: Burrow starts the game with a quick checkdown pass to Joe Mixon, who takes it up the field eight yards. He then catches another short pass and takes
it up 15 yards to the Bengals' 47.

8:23 p.m.: Trayveon Williams returns the ball out to the 24, where the Bengals will start on offense.

8:20 p.m.: The Bengals won the toss, and decided to take the ball on offense to start the game.

8:13 p.m.
</item 81>

<item 82>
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
</item 82>

<item 83>
2024 NFL Mock Draft: Bengals' Joe Burrow gets another playmaker; four QBs go in Round 1, but Pats opt for WR (CBSSports.com, 2023-11-17T20:07:09+00:00)
Round 1 - Pick 4 Olumuyiwa Fashanu OT Penn State • Jr • 6'6" / 317 lbs Projected Team Arizona PROSPECT RNK 3rd POSITION RNK 1st When a new homeowner moves in,
they often have a different vision of how to decorate the space. Jonathan Gannon and Monti Ossenfort are the new homeowners and they could move on from D.J.
Humphries and save money toward the salary cap while likely upgrading at the position.

Round 1 - Pick 5 Dallas Turner EDGE Alabama • Jr • 6'4" / 252 lbs Projected Team Chicago PROSPECT RNK 14th POSITION RNK 3rd Chicago traded for and signed Montez
Sweat to a lucrative contract extension but Yannick Ngakoue has given them nothing. The addition of Dallas Turner allows them to have a potentially dynamic duo.
</item 83>

<item 84>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
Keep rolling with Alexander Mattison (vs. Bears), too, against another below-average run defense.

Welcome to the top 25, Zach Charbonnet (vs. 49ers)! With Kenneth Walker III's oblique injury comes opportunity for the rookie, who already looked strong in the
month leading up to Seattle's narrow Week 11 loss to the Rams. Sure, Charbs' 69-yard effort in Los Angeles last week was a bit underwhelming, but we love his
upside with a full game as the Seahawks' bell-cow.

Speaking of bell-cow backs, things are looking very promising for the short-term workload of Green Bay's AJ Dillon (@ Lions). Veteran Aaron Jones (knee) and
rookie Emanuel Wilson (shoulder) both got hurt in Week 11, so Dillon should be the main man in Motown for the Pack.
</item 84>

<item 85>
NFL Best Bets Week 9: Colts clobber Panthers, Dolphins drop Chiefs in Germany (Sporting News, 2023-11-03T20:56:00+00:00)
The Raiders just fired their head coach and GM and demoted starting QB Jimmy Garoppolo after appearing lost on Monday night, while the Giants just got Daniel
Jones back after scoring a combined 33 points across three miserable performances in a row. Oh, and Darren Waller, the G-men's best pass-catcher, is hurt.

On top of all that, the Giants and Raiders have both been pretty good on the defensive side of the football as of late, so expect Danny Dimes and Aidan
O'Connell to have a tough time finding any kind of rhythm in the passing game. This won't be a fun one to watch, but it should be a fun result for UNDER
bettors.

FINAL SCORE PREDICTION: Raiders 17, Giants 13

Other Week 9 over/unders we like: Colts at Panthers: OVER 44; Commanders at Patriots: OVER 41; Saints OVER 25.5 vs.
</item 85>

<item 86>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
Buffalo picked up a field goal on the first drive of the second half and held the Bengals to just three points in the second half, but it wasn't until 3:32 left
that Allen finally got the Bills back into the end zone, with a 17-yard strike to Diggs and a subsequent 2-point try to make it a six-point game.

MORE: Watch 'Sunday Night Football' live with Fubo (free trial)

The Bengals had the ball back with 3:32 left, but put the trust in No. 9, having him start the put-away drive with a 32-yard deep shot to Tyler Boyd to put the
Bengals quickly in Buffalo territory. Joe Mixon ran three times to pick up the final first down needed to allow Burrow to kneel out the contest.

In a highly anticipated rematch between Allen and Burrow, it was the Bengals' signal-caller that once again came out the better in both the win column and the
statsheet.
</item 86>

<item 87>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Only Joshua Dobbs, who ran for 55 yards, has scored double-digit Fantasy points against the Niners (18 points). Not that the Cowboys have been tested much --
Daniel Jones, Zach Wilson and the Patriots QBs are the other guys they've man-handled.

O-LINE: San Francisco has allowed a pass rush pressure on 36.4% of their snaps, which sounds like a lot but it's just a shade worse than league average. That
number is weighted by the Giants' decision to blitz on 84.6% of Purdy's dropbacks in Week 2, creating an inflated pass rush pressure rate. Despite the Giants'
efforts, Purdy still threw for 310 yards and two touchdowns in a game he didn't have Brandon Aiyuk in.

COWBOYS: Have become one of the most aggressive defenses in the league, ranking third from the bottom in zone coverage snaps.
</item 87>

<item 88>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
Latavius Murray gets his first carry and picks up two and the first down to the Bengals' 48.

11:04 p.m.: Allen goes right back to his trusted tight end, even after the fumble, with Kincaid catching a nine-yard pass to start the drive. Allen then runs
right, dodging a tackle from Sam Hubbard, to pick up seven and the first at the Bills' 41.

11:03 p.m.: Bills will take the touchback, and start the drive from the 25.

11 p.m. Bengals scoring play: Burrow misses Mixon trying to get him on a swing pass. Cincinnati opts for the field goal at the 2-yard line to make it a
two-touchdown advantage with 8:08 left to play. Bengals 24, Bills 10

10:59 p.m.
</item 88>

<item 89>
Cowboys vs. 49ers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-08T22:47:03+00:00)
For a Cowboys team that has embarrassed a few opponents this year, they might be on the bad end of an ugly game here.

49ers 28, Cowboys 10

10:27 p.m. TOUCHDOWN — Not one, not two, THREE touchdowns for George Kittle. The 49ers have everything working offensively tonight, and any Kittle fantasy
owners are thrilled.

10:25 p.m. — Aiyuk's loss is Deebo Samuel's gain. Samuel goes 43 yards on the very next play, which tells you how automatic the 49ers' offense is right now. San
Francisco is in the red zone looking to make this a three-score game.

10:23 p.m. — An offensive holding call wipes out a 40-yard gain from Aiyuk. Wow. That's a momentum swing. Spencer Burford is the culprit.

10:21 p.m. — The Purdy-to-Aiyuk connection continues to get stronger.
</item 89>

<item 90>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
D.J. Turner is expected to replace Awuzie.

GENO SMITH: Has a 47.8% completion rate and a lowly 4.1 yards per attempt average against man coverage so far this season. He's also barely thrown deep (4.3% of
his attempts went 20-plus Air Yards). A huge reason for the low numbers is because his pass protection has been dreadful. The anticipated return of left tackle
Charles Cross should help him have more time, which in turn helps his receivers.

OUTSIDE WRs: Have caught just 50% of their targets against the Bengals this season, third-lowest in football. However, when those receivers have caught the ball
they've averaged 17.9 yards per catch, which is the third-most in the league. The Bengals defense has really only let up big games to receivers who catch
touchdowns.
</item 90>

<item 91>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
And truthfully, the only quarters they've actually played heavy zone have been at the end of blowout wins over the Giants and Jets. If they keep that up they'd
look completely different than in their playoff meeting against Purdy in January when they played heavy zone for nearly 86% of their snaps.

PURDY: Has been sensational against both man and zone coverages this season. His completion rate and yards per attempt are noticeably higher against zone, but
four of his five passing touchdowns have come versus man coverage. However, Purdy's been at his worst when pressured (like most quarterbacks), completing 48.6%
of his throws for 5.6 yards per attempt with a gaudy 18.9% off-target rate.

LAST YEAR IN THE PLAYOFFS: The Cowboys pressured Purdy on 48.5% of his drop backs despite blitzing just 21.2% of the time.
</item 91>

<item 92>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
: Burrow clearly wanted to go for it, but the Bengals decide to punt. Brad Robbins boots it up, and Hardy fair catches the ball at the Bills' 12.

9:10 p.m.: Brutal false start penalty by Alex Cappa backs up the Bengals, and while Burrow connects with Drew Sample for six, the Bengals are still two yards
shy of the marker. Fourth-and-2 coming up, and a decision for Cincinnati at the Bills' 48.

9:08 p.m.: Bengals keep leaning on the running game with Mixon picking up two, then Williams rushing for five to bring up a third-and-3 at the Bills' 49.

9:07 p.m.: Chase is tackled for a loss of two, but Mixon makes up for it right away, following Orlando Brown up the middle for a pickup of 12 yards for a first
down up to the Bengals' 44.

9:05 p.m.: The Bengals' offense picks up right where it left off.
</item 92>

<item 93>
Cowboys vs. 49ers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-08T22:47:03+00:00)
— The Cowboys have a first down! And it only took 17+ minutes. Dallas is still operating in its own territory, but it feels like points are needed on this drive
to keep the game within reach.

49ers 14, Cowboys 0

9:14 p.m. TOUCHDOWN — That was quick! Purdy hits Kittle after some trickery, and it's a two-score night for the tight end. 49ers lead, 14-0.

9:13 p.m. — The Cowboys are forced to punt out of their own end zone after Fred Warner sacks Prescott. Warner now has a sack and a fumble. The 49ers will have
strong field position.

9:10 p.m. FUMBLE — Oh no again! They're trading fumbles! Jourdan Lewis takes the ball right out of McCaffrey's arms and spoils the 49ers' hopes of making this a
14-0 game.
</item 93>

<item 94>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Both scored.

BRONCOS: When McLaughlin, Williams and Perine were all part of the Broncos game plan in their Week 3 blowout loss, Williams had the most work (13 touches) and
the most PPR points (8.5). The only time a Denver back had 15-plus touches came in Week 1 when Williams had 17 against the Raiders (and had 9.7 PPR points, a
season-high).
</item 94>

<item 95>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
could be back in play as a handcuff stash.

Bears veteran D'Onta Foreman injured his ankle in Week 11. He could miss some time now that Khalil Herbert and Roschon Johnson are both back in action for
Chicago. The best runner on the Bears, however, is QB Justin Fields when he's active.

Texans back Dameon Pierce returned to practice late last week, but he remained out with his ankle injury against the Cardinals. We could see him return to the
field this weekend, but for now, we're keeping him off our rankings until we hear more positive news. Either way, it seems Devin Singletary is the new RB1 in
this breakout offense.

We'll be updating these standard RB rankings all week, so check back for the latest player movement.
</item 95>

<item 96>
Cowboys vs. 49ers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-08T22:47:03+00:00)
Not allowing even a field goal is a huge win for Dallas.

8:56 p.m. — The 49ers are excelling on third down early in this game, and Purdy flips it to Kyle Juszczyk to keep the Niners' drive alive on 3rd & 1.

8:54 p.m. — Now Kearse lines up offsides... That extends the drive for the 49ers, who aren't moving as freely as they were on that opening drive.

8:50 p.m. — Jayron Kearse comes through with the Cowboys' first sack of the night, but Deebo Samuel makes up 11 of the 12 yards San Francisco needs on the next
play.

8:46 p.m. — There's the first catch of the night for Lamb, but he doesn't get the first down and Dak Prescott is sacked by Nick Bosa to quickly end the drive.
This 49ers defense has picked up right where it left off against the Cowboys in January.
</item 96>

<item 97>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
He's the lone analyst that picks the Bills to beat the Bengals.

Almost a Bengals sweep... 👀 pic.twitter.com/KDh3awFV2y — Sunday Night Football on NBC (@SNFonNBC) November 6, 2023

7:56 p.m.: Before the game, former punter Kevin Huber and former long-snapper Clark Harris are recognized on the jumbotron. The two are Cincinnati legends, with
Huber having played in the most games as a Bengal (216 games) and Harris ranking fourth (202 games). The two are the rulers of the jungle for the game.

7:45 p.m.: Rasul Douglas will be playing, but The Athletic's Joe Buscaglia is reporting Dane Jackson is getting more of the first-team snaps during warmups.

6:50 p.m.: As expected, Hamlin is officially listed as inactive for the game.

6:47 p.m.: Hamlin running out onto the field before the game.

6:29 p.m.
</item 97>

<item 98>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
Both Darrell Henderson and Royce Freeman (@ Cardinals) would be decent dart throws in a week filled with byes, but their floors in a zero-bye week seem too low
to trust them if Kyren Williams is back and at 100 percent. The matchup is juicy, but we have no idea what to expect from a touch-share perspective, so these
guys are no better than desperation, TD-dependent flexes.

Speaking of guys coming back from injury, we saw Khalil Herbert (@ Vikings) return to the field for Chicago against the Lions last week. However, his
performance left a lot to be desired. He finished with just 35 yards on 16 carries and wound up vastly overshadowed by Justin Field's 100-yard rushing effort.
Even worse, D'Onta Foreman scored the Chi's lone rushing TD on the afternoon.

I don't care what your team looks like — you shouldn't be starting Chuba Hubbard or Miles Sanders (@ Titans).
</item 98>

<item 99>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
LAST WEEK: Total disaster. In a gamescript that actually gave Minnesota a chance to -- gasp! -- run the ball, Kirk Cousins barely threw the ball and Addison
went catchless on one target. There was also a major reduction in snaps played, down to 58%. His season-low was 56% from Week 1.

MATCHUP: With the Vikings capable of running the ball, the offense went with heavier formations. Backup tight end Josh Oliver played about as many snaps as he
did in Week 1 and third tight end Johnny Mundt saw a season-high 17% of snaps. Week 4 was the first time all year the Vikings DIDN'T throw the ball on at least
69% of their snaps.

THIRD MAN: Last week did affirm that Addison may actually be the No. 3 wide receiver in the offense behind Justin Jefferson and K.J.
</item 99>

<item 100>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
THE JETS: Have given up over 16 Fantasy points to a quarterback ONCE all season -- Dak Prescott in Week 2. The other three they faced, including Josh Allen in
Week 1 and Patrick Mahomes last Sunday, were under 16 Fantasy points.

PASS RUSH: The Jets tend to get to the quarterback without blitzing (19.5% blitz rate is bottom-five), getting some pressure on 41.6% of their snaps so far this
year, which is third-best in the league. And it's been consistent -- their only "low" game was at Dallas and they still bugged Prescott 32.5% of the time.
That's a lot.

O-LINE: Denver's front five allows the sixth-highest pass rush pressure rate this year at 39.5%. The Bears had pressure on 32.3% of their dropbacks against
Denver last week, their second-highest of the season (they did blitz a bunch).
</item 100>

<item 101>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Consider Lockett more of a top-30 receiver who you should sit for Zay Flowers and Gabe Davis but start over Chris Godwin, Nico Collins, Garrett Wilson and Drake
London.

BENGALS: Consistently tailor their defensive coverage to the weaknesses of the offenses they face. So when a quarterback struggles against zone coverage,
they'll play more zone. This worked in their favor in all but one game this year (Ravens, Week 2). Cincinnati also has turned on the juice for their pass rush,
getting a pressure rate of over 40% in each of their past three games, all versus teams with suspect offensive lines.

BENGALS: Are expected to be without top cornerback Chidobe Awuzie, and they also are rotating one of their safety spots between Nick Scott and Jordan Battle.
D.J. Turner is expected to replace Awuzie.
</item 101>

<item 102>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
GO DEEPER Behind the AI magic that lets Amazon's Prime Vision show the NFL like never before

• Buffalo Bills: Are the defensive injuries too much to overcome?

What I think: The rest of the conference is the key variable. The Bills are diminished. They have imperfections. But Buffalo already defeated the Dolphins. The
other AFC teams aren’t exactly peaking. Kansas City and Cincinnati appear easier to defend this season than in the recent past. We’ll see how well the Dolphins
hold up. This can still be Buffalo’s season.

Exec comment: “Matt Milano and Tre’Davious White, those are huge injuries for that football team. The Bills are not as dominant as they felt going into it with
so many injuries on defense. But the division they are in, they will still be able to slug it out and get to where they need to go. Nobody has really emerged in
the AFC to unseat these teams at the top.”
</item 102>

<item 103>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
That included in the second half when he saw one target and couldn't catch it. He definitely wasn't shadowed by anyone and was almost never double-teamed,
though there were a couple of routes where a safety was in proximity. It could have had more to do with the Texans attacking the middle of the field against the
Falcons' zone coverage.

SAINTS: Have played the fifth-fewest snaps of zone coverage this season and have ignored tendencies some quarterbacks have had through the early portion of the
season. It's just what they like to do. Stud cornerback Marshon Lattimore has not followed receivers much this season, playing 87% of his snaps at right
cornerback (to the left of the quarterback). Their other primary outside corner, Paulson Adebo, has allowed a 50% catch rate on the season with minimal YAC.
</item 103>

<item 104>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
He's been so consistent and the 49ers are so loaded, but this is just one of those rare matchups where there's too much downside to buy into Purdy. After
ranking him high early in the week I've moved him behind Anthony Richardson, Jordan Love and Trevor Lawrence, but still ahead of Joe Burrow, Dak Prescott and
Daniel Jones.

LAST WEEK: Purdy's been a find ever since the 49ers put him on the field but last week he executed their offense flawlessly. Seriously -- he missed on one
throw. And for the second time this season, Purdy threw a pass that was ruled a lateral for a touchdown, robbing his Fantasy managers of precious points. Of
course, it helped that he played Arizona, a defense that has taken a step back in pressuring quarterbacks.
</item 104>

<item 105>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
He's still a decent start ahead of Najee Harris, Khalil Herbert and Jahmyr Gibbs but I'd rather chance my lineup with someone who has upside like Jaleel
McLaughlin (if Javonte Williams sits out) or Alexander Mattison.

FILM: The numbers don't quite match the talent -- Stevenson is a capable runner with great vision, balance and power to go with good speed. He struggled on
lateral runs last week and his line failed him plenty on north-south runs. Game script kept him from finding a lot of work last week (one fourth-quarter touch).

THIS SEASON: Stevenson has at least 16 touches in every game, which is good. Unfortunately he has yet to total 100 yards and has been under 70 yards three
times, which is definitely the opposite of good.
</item 105>

<item 106>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
He catches a nine-yard pass after Burrow rolls out to his right. Mixon then picks up the first by rushing for three yards to the Bills' 42.

8:44 p.m.: Burrow tries to connect with Ja'Marr Chase, but the throw is broken up. However, Burrow is roughed on the play, and the Bengals move up 15 yards.

8:43 p.m.: Williams with a solid return, moving up to the Cincinnati 31 to start the drive.

8:39 p.m. Bills scoring play: Allen rushes in for two yards, and is flagged for taunting as he runs in through the right side with 6:03 left in the first
quarter. All offense so far. Bengals 7, Bills 7

Two drives. Two touchdowns.



Strap in folks!
</item 106>

<item 107>
Fantasy Injury Updates Week 10: News on Justin Jefferson, Ja'Marr Chase, T.J. Hockenson & Curtis Samuel (Sporting News, 2023-11-11T21:17:00+00:00)
Jefferson (hamstring) is officially listed as "questionable" for Sunday's game against the Saints. Kickoff is slated for 1 p.m. ET, but fantasy owners won't
have to wait long for news on the star receiver. In order to be eligible to play, Jefferson will need to be activated by 4 p.m. ET on Saturday. Earlier in the
week head coach Kevin O'Connell said that it would be "a little aggressive" for Jefferson to get back on the field this week. However, the receiver's three
straight limited practices were enough for the team to at least weigh the decision, but thankfully, an early answer awaits.

WEEK 10 FANTASY ADVICE:

Sleepers | Busts | Projections | Start 'em, sit 'em

Jefferson's fantasy outlook is always through the roof, but it will be interesting to see if that changes with Josh Dobbs under center instead of Kirk Cousins.
</item 107>

<item 108>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
This team is relatively young. They are scrappy. The fact that they have been there before gives them a chance. I think the quarterback is growing.”

• Cincinnati Bengals: Can Joe Burrow hold up for a full season?

What I think: Burrow is looking healthier over the past two weeks. The bye week comes at a great time for Burrow to get even healthier, but check out the
schedule on the other side: San Francisco, Buffalo, Houston, Baltimore, Pittsburgh and Jacksonville. Cincy still has a second game with the Steelers, plus games
against Kansas City and Cleveland. I’m worried Burrow will wear down against these defenses.

Exec comment: “You cannot always expect Joe Burrow to create magic with a bottom-half offensive line. The line is my concern all the way.”

Advertisement

2. Are teams sometimes going too far playing to win? The Eagles come to mind after falling 20-14 to the Jets.
</item 108>

<item 109>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
While it's true that the Broncos have given up just one rushing touchdown in their past six games, it's also true they've let up 5.4 yards per carry in those
same six games. Bank on the Texans giving Singletary more work on the ground to pace their offense. I'd start him over Jerome Ford, Javonte Williams and Joe
Mixon.

Start 'em 10.0-7.00 6.99 - 5.01 5.00 - 0 Sit 'em

The Patriots have seemingly backed off of being blitz-heavy over their past three games, perhaps because they realized they can get similar payoffs without it
(only three of their past nine sacks have come on blitzes). They also have an inflated sack total because they recorded six against the Giants -- they have no
more than three in any other game this year including zero against the Colts in Week 10.
</item 109>

<item 110>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Even when the game was in garbage time Burrow couldn't get much going.

AIR YARDS LAST WEEK: Burrow was 1 for 4 on throws of 10-plus Air Yards and 0 for 2 on throws of 15-plus Air Yards.

AIR YARDS THIS SEASON: Burrow has been 11 for 38 on throws of 10-plus Air Yards and 2 for 22 on throws of 15-plus Air Yards.

TOUCHDOWNS: Burrow has thrown just two scores this season. Both came against Baltimore in Week 2, both were throws inside the five-yard line, both were to Tee
Higgins. That's it. Even his red-zone stats are unfathomable -- he's completed 7 of 15 passes in the red zone. At least 9 of those 15 throws went into the end
zone.
</item 110>

<item 111>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
STEVENSON: Nothing has changed in terms of his efficiency. We can blame the offensive line to some degree but Stevenson has averaged 0.97 yards before contact
per rush this season. That ranks 30th out of 41 qualifying running backs. And if you think that's bad then consider his yards after contact per rush average of
1.79, which is dead last among those same 41 qualifiers.

EXPLOSIVE RUNS: Stevenson has one (1) explosive carry of 12 or more yards. It was against Miami. It went 12 yards. This is a big change from 2022 when he had 21
explosive runs and an explosive run rate of 10%, which was eighth-best.

RECEIVING: Is averaging 3.6 targets per game and catching 67% of them but is getting just 7.3 yards per catch and has one (1) explosive catch of 16 or more
yards.
</item 111>

<item 112>
Fantasy Football RB Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:07:00+00:00)
Eagles

59 Samaje Perine, Broncos @ Chargers

60 Matt Breida, Giants vs. Packers

61 Chase Edmonds, Buccaneers @ Falcons

62 Boston Scott, Eagles @ Cowboys

63 Jamaal Williams, Saints vs. Panthers
</item 112>

<item 113>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Purdy was off-target on 0.0% of his throws.

FANTASY: Has hit at least 20 Fantasy points in 9 of his 10 regular-season starts, and it really should be 10 for 10 because of a touchdown that was ruled a
lateral back in Week 2. If you include the two playoff games he completed, Purdy has delivered at least 20 in 10 of 12 games. And in six of those 10 he hit at
least 23 Fantasy points including each of his past three games.

BROWNS: Have played the least amount of zone coverage snaps of any team in football this season, and they've done it consistently. There isn't a game this
season where they've played even 65% of zone coverage snaps, and there have been only three quarters when they've called more than 70% of their snaps in zone
coverage.
</item 113>

<item 114>
NFL power rankings: Lions, 49ers level up; Texans jump Bengals, Bills; Jets, Patriots sink to bottom for Week 11 (Sporting News, 2023-11-13T21:54:00+00:00)
Week 10 in the NFL had some of the league's best teams not playing. But that didn't stop the excitement, with five teams winning on walk-off field goals and
more games coming right down to the wire.

With that, there were some surprising results and expected domination. Some favorites dug deep to win. Some underdogs turned in shocking upsets.

Putting the latest wins and losses into a blender, here's Sporting News' updated look at how all teams stack up against each other, 1-32 going into Week 11:

NFL WEEK 11 PICKS: Straight up | Against the spread

NFL power rankings Week 11

1. Philadelphia Eagles 8-1 (previous week: 1)

The Eagles enjoyed a bye trying to get a little healthier for the more difficult stretch run in a top-heavy NFC as they have tough games at the Chiefs (the
Super Bowl 57 rematch), vs. the Bills, vs.
</item 114>

<item 115>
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
</item 115>

<item 116>
Cowboys vs. 49ers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-08T22:47:03+00:00)
End of first quarter: 49ers 7, Cowboys 0

9:04 p.m. — Confirmed: 49ers ball. San Francisco has an instant opportunity here.

9:01 p.m. FUMBLE — Oh no! Pollard gets the ball knocked out deep in the Cowboys' own territory, and it looks like it was recovered by the 49ers. Officials are
checking to make sure nobody was out of bounds, but that ball was very much out of Pollard's control. The 49ers could be set up in the red zone.

8:59 p.m. — The drive completely falls apart for the 49ers. A delay of game penalty sets San Francisco back, and Christian McCaffrey is dropped for a five-yard
loss on 3rd & 15. Not allowing even a field goal is a huge win for Dallas.

8:56 p.m.
</item 116>

<item 117>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
It's been a journey back. He's going to get there."

FILM ON SMITH: From what I see, Smith is running shorter routes and is getting open faster than Pitts. That's earned him some targets from Ridder, who seemed to
have better timing with Smith than Pitts. Smith is not drawing any kind of tight coverage like Pitts either, mostly because he's staying closer to the line of
scrimmage. But after the catch Smith has been a handful, breaking three tackles just last week and picking up extra yards with it. He's not fast, but he's
faster than Pitts, and for at least last week and Week 2 it changed the calculus for how the Falcons divvied up targets.

TEXANS: Have had a bundle of troubles with tight ends, giving up an 84% catch rate and 6.76 YAC/reception to the position, both bottom-six in the league.
</item 117>

<item 118>
Cowboys vs. 49ers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-08T22:47:03+00:00)
The 49ers knocked the Cowboys out of the playoffs in both of the last two seasons, so a win for Dallas on Sunday could be helpful just from a psychological
standpoint.
</item 118>

<item 119>
NFL power rankings: Lions, 49ers level up; Texans jump Bengals, Bills; Jets, Patriots sink to bottom for Week 11 (Sporting News, 2023-11-13T21:54:00+00:00)
the Bills, vs. 49ers and at the Cowboys in the next four. They still look like the conference team to beat as they have proved they still win in many ways
around Jalen Hurts.

2. Kansas City Chiefs 7-2 (3)

The Chiefs had a pretty good week off given they jumped back into the AFC's top seed and home-field advantage spot with the Ravens losing. They already are
rolling defensively and expect them to figure out a lot more around Patrick Mahomes after the key Andy Reid bye.

3. Detroit Lions 7-2 (5)

The Lions are becoming like the Eagles, and that's what makes them the second-best team in the NFC. They can win shootouts with Jared Goff, Amon-Ra St. Brown
and their passing game. They also can dominate with the running game. They can win with offense or defense. Dan Campbell is coach of the year.

4.
</item 119>

<item 120>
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
</item 120>

<item 121>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Overall the targets have favored Mostert only because he had more of them in Week 3 against Denver (7 to 4).

GIANTS: Are about to get run over. Their 4.3-yard rushing average they've allowed is a shade worse than league average but they rate poorly in rushing
touchdowns allowed (five), rushes of 10-plus yards allowed (14) and missed tackles on runs (24, fourth-worst in football).

DOLPHINS: Have split the workload pretty evenly despite the snap shares morphing in Achane's favor. Last week Achane had 11 touches to Mostert's 10. The week
before Achane had 22 to Mostert's 20. The week before that ... Achane wasn't a thing and Mostert had 19 touches to Salvon Ahmed's six (Achane had none).
</item 121>

<item 122>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Or Denver. Or Chicago. You get the gist. The Cardinals pass rush shouldn't be too dangerous and Burrow, now over a month into his season, figures to eventually
show some signs of improvement with his health. In no way is he a must start, and there's plenty of good reason to go with Trevor Lawrence, Russell Wilson, C.J.
Stroud and even Joshua Dobbs over him, but there's some mild appeal that should at least keep him in lineups over Dak Prescott and Daniel Jones.

LAST WEEK: Looked like a quarterback playing on one leg. Burrow didn't get much into his throws, didn't challenge downfield much, got the ball out as fast as he
could and was sensitive to pass rush pressure. Even when the game was in garbage time Burrow couldn't get much going.
</item 122>

<item 123>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
• San Francisco 49ers: What do they have in Purdy?

What I think: Let’s start with what the 49ers do not have in Purdy. They do not have an AFC North-certified, weatherproof Ben Roethlisberger clone able to
overpower the elements, break away from defensive linemen and thrive in the conditions Purdy faced against Cleveland. What they do have is a good, young
quarterback well-suited to run Kyle Shanahan’s offense at a high level by making quick decisions when given time to find open receivers.

Exec comment: “The 49ers knew they needed a good quarterback to win the Super Bowl, and they knew they could help Purdy be that. Give him a great receiving
tight end, two good receivers and a great halfback who fits the system, and they’ll get someone open on every pass play. But then Deebo Samuel gets hurt,
Christian McCaffrey gets hurt, and now we don’t have as many guys open.
</item 123>

<item 124>
NFL power rankings: Lions, 49ers level up; Texans jump Bengals, Bills; Jets, Patriots sink to bottom for Week 11 (Sporting News, 2023-11-13T21:54:00+00:00)
the Patriots. At least Jonathan Taylor is doing his normal things and the defense is playing well again while Gardner Minshew looks meh.

18. Los Angeles Chargers 4-5 (17)

The Chargers got well offensively with Justin Herbert, Keenan Allen and Austin Ekeler against the Lions. But the defense went back to crumbling vs. big pass
plays and added wilting against the run. The pressure is right back on Brandon Staley with a trip to Green Bay next.

20. Tampa Bay Buccaneers 4-5 (23)

Baker Mayfield and the offense is back on track to move the ball well after a brief midseason slump. They're still not lighting it up, but the Bucs are back to
playing smart complementary football with their defense rebounding and still might have found a long-term QB answer.

21.
</item 124>

<item 125>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
PURDY: Has hit at least 20 Fantasy points in 8 of his 9 regular-season starts, and it really should be 9 for 9 because of that first touchdown that was ruled a
lateral back in Week 2. If you include the two playoff games he completed, Purdy has delivered at least 20 in 9 of 11 games. And in 5 of those 9 he hit at least
23 Fantasy points including each of his past two games.

COWBOYS: Dallas' defense lost top cornerback Trevon Diggs and they're still red hot. They lead the league in pass rush pressure rate this season (55.6%) and
they're in the top-10 in blitz rate (31.9%). It's that pressure that's helped the Cowboys rank in the top-five in completion rate allowed (57.4%), passing
touchdowns allowed (two) and missed tackles on pass plays (just five, that's best in football).
</item 125>

<item 126>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
Brown, Jahmyr Gibbs, Alvin Kamara, Chris Olave (if he passes concussion protocol), David Montgomery, Sam LaPorta, Taysom Hill SITS: Derek Carr, both DSTs

Derek Carr, both DSTs SLEEPERS: Juwan Johnson

Start 'em 10.0-7.00 6.99 - 5.01 5.00 - 0 Sit 'em

The Falcons defense finally had a strong showing against the Saints last week, but they got a little lucky because so many players from New Orleans left with
injuries. In the three games prior their defense had a knack for making mediocre offenses look amazing (Will Levis' breakout game, Josh Dobbs' first game with
the Vikings, Kyler Murray's first game with the Cardinals).
</item 126>

<item 127>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
But Burrow to Higgins again, this time for nine yards, to set up a third-and-5 from the Bills' 37.

10:33 p.m.: Mixon takes a checkdown for five yards, then Higgins hauls in an 11-yard pass to move up to the Bills' 42.

10:28 p.m.: Irwin fair catches the punt at the Bengals' 42. Could be a pivotal drive for both teams, with the Bengals leading by two scores with 5:06 left in
the third.

10:27 p.m.: Allen is flushed out of the pocket and tries to pick up yardage, but he's brought down by Trey Hendrickson for only a yard. Bills will have to punt
the ball away.

10:26 p.m.: Allen throws a quick pass out to Cooks for four, then misses a quick strike to Diggs on the left side. Third-and-6 coming up.
</item 127>

<item 128>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Then Prescott HAD to throw deep to try and climb back into the game and got sloppy on two of his interceptions (a third bounced off of Michael Gallup's hands).
He didn't even play the last 12 minutes of the game and the Cowboys got blown out.

THIS SEASON: Prescott's completion rate is fine (69.4%) and his off-target rate is low (8.1%). So what's the problem? Prescott's ADOT is 6.5, ranking 28th among
33 qualifying quarterbacks. He's actually second-to-last in pass attempts of 10-plus Air Yards; only Daniel Jones has thrown fewer. And the scary part is that
his ADOT was over a yard lower (5.4) going into last week's game, so the Cowboys tried to let him air it out and the plan completely backfired.
</item 128>

<item 129>
NFL power rankings: Lions, 49ers level up; Texans jump Bengals, Bills; Jets, Patriots sink to bottom for Week 11 (Sporting News, 2023-11-13T21:54:00+00:00)
MORE: Inside the Cowboys historic offensive explosion vs. Giants

11. Seattle Seahawks 6-3 (13)

The Seahawks needed every ounce of their offense around Geno Smith to rally to beat the Commanders, but the get-well performance worked well for him, Kenneth
Walker and the wide receivers. The defense could be more consistent.

12. Minnesota Vikings 6-4 (14)

The new man on the Vikings, Josh Dobbs, keeps producing the same results they were enjoying offensively with Kirk Cousins, thanks to more help from the running
game for Kevin O'Connell and the defense overall under Brian Flores. Their 0-3 and 1-4 starts are distant memories as the Vikings look for a sixth straight win
in Week 11 vs. Denver.

13. Houston Texans 5-4 (16)

The Texans are looking great with C.J. Stroud leading their offense and now they've found some running game, too.
</item 129>

<item 130>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
He also ducked under an end-zone target instead of leaping for it. It's worth noting that a 36-yard crosser he ran against the Chargers flies in the face of
this as he separated from man coverage with speed and technique, then turned upfield and ran outside before racing past a defender and diving for the pylon.

OSBORN: Has a 50% catch rate on the year and that includes whether he faces zone coverage or man coverage. He sees more targets per route run against man
coverage and averages more yards per catch and yards after catch against man coverage. Over his career, targets do seem to come more frequently against man
coverage and he has been more explosive with them.

BEARS: Play zone coverage at the fourth-highest rate of any defense this season (79.2%). And because Cousins is much more explosive of a passer against man
coverage, expect Chicago to keep up their zone defense.
</item 130>

<item 131>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
He then find Kincaid again, who dives ahead for 11 yards to Cincinnati's 48 to keep the drive moving downfield.

10:07 p.m.: Bills flagged for ineligible receiver downfield that brings up a second-and-10, but Allen goes right back to Diggs to bring up a third-and-4.

10:06 p.m.: Sean McDermott talked about avoiding third-and-longs, and the Bills look ready to try and do just that, starting the drive off with a five-yard pass
to Diggs to bring up a second-and-5.

10:05 p.m.: Shakir brings the ball out to the 26 to start the drive.

Second quarter

9:51 p.m.: The clock winds, and that will end the first half. Bengals head to the locker room leading 21-7.

9:49 p.m.: Allen airs the ball out deep down the left side, and after some discussion, officials rule the play as intentional grounding.
</item 131>

<item 132>
2024 NFL Mock Draft: Bengals' Joe Burrow gets another playmaker; four QBs go in Round 1, but Pats opt for WR (CBSSports.com, 2023-11-17T20:07:09+00:00)
The addition of Dallas Turner allows them to have a potentially dynamic duo.

Round 1 - Pick 6 Joe Alt OT Notre Dame • Jr • 6'7" / 322 lbs Projected Team Green Bay PROSPECT RNK 7th POSITION RNK 3rd The David Bakhtiari experience may be
over in Green Bay but there is a tantalizing off-ramp with the addition of Joe Alt.

Round 1 - Pick 7 JC Latham OT Alabama • Jr • 6'6" / 360 lbs Projected Team L.A. Rams PROSPECT RNK 6th POSITION RNK 2nd Los Angeles' offensive tackles have had
two of the highest beaten rates in the NFL this season, according to TruMedia. JC Latham allows them to upgrade on one side of the line.
</item 132>

<item 133>
NFL power rankings: Lions, 49ers level up; Texans jump Bengals, Bills; Jets, Patriots sink to bottom for Week 11 (Sporting News, 2023-11-13T21:54:00+00:00)
The defense can't tolerate those mistakes with all of its injuries.

16. Las Vegas Raiders 5-5 (22)

The Raiders are hot, having won two consecutive games for interim coach Antonio Pierce, bringing up flashbacks to the playoff push they made with Rich Bisaccia
in 2021. They are right back in the AFC wild-card race with the Dolphins, Chiefs, Vikings ahead.

17. New Orleans Saints 5-5 (15)

The Saints will go into a bye not knowing what do at quarterback. with Derek Carr further hurting his right shoulder and needed to be checked for a concussion.
Jameis Winston did provide a spark, too little too late at Minnesota. But the division lead is precarious with poor QB play overall.

19. Indianapolis Colts 5-5 (19)

The Colts stopped scoring at least 20 points in every game during their ugly, run-heavy victory in Germany vs. the Patriots.
</item 133>

<item 134>
Cowboys vs. 49ers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-08T22:47:03+00:00)
1 seed is undoubtedly in the back of their minds.

6:45 p.m. — The run of great prime-time weather continues, as it's set to be in the high 70s and sunny in Santa Clara tonight. No excuses for these powerful
offenses.

What channel is Cowboys vs. 49ers on today?

Game: Cowboys vs. 49ers

Cowboys vs. 49ers Date: Sunday, Oct. 8

Sunday, Oct. 8 TV channel: NBC

NBC Live stream: Peacock | NBCSports.com | Fubo (U.S.) | DAZN (Canada)

Cowboys vs, 49ers can be watched on NBC, which has long held the broadcast rights to "Sunday Night Football."

Mike Tirico (play-by-play) and Cris Collinsworth (color analyst) will be on the call from Levi's Stadium while Melissa Stark will serve as the sideline
reporter.
</item 134>

<item 135>
Seahawks-Cowboys Fantasy Start 'Em Sit 'Em Week 13: Should you start Zach Charbonnet, Jake Ferguson on TNF? (Sporting News, 2023-11-30T21:31:00+00:00)
Seahawks vs. Cowboys: FanDuel single-game lineup

MVP (1.5X): Cowboys RB Tony Pollard $14,500

AnyFLEX: Cowboys QB Dak Prescott $17,500

AnyFLEX: Seahawks WR Tyler Lockett $11,000

AnyFLEX: Cowboys TE Jake Ferguson $9,000

AnyFLEX: Seahawks WR Jaxon Smith-Njigba $8,000

This construction maxes out the salary on FD and is very similar to the DK philosophy of focusing on Pollard, this time not stacking with the defense.
</item 135>

<item 136>
2024 NFL Mock Draft: Bengals' Joe Burrow gets another playmaker; four QBs go in Round 1, but Pats opt for WR (CBSSports.com, 2023-11-17T20:07:09+00:00)
So the Dolphins add more depth in the form of Ohio State's Denzel Burke.

Round 1 - Pick 26 Tyler Nubin S Minnesota • Sr • 6'2" / 210 lbs Projected Team Seattle PROSPECT RNK 44th POSITION RNK 2nd Seattle adds a ballhawk who can help
capitalize on the chaos created by a surprisingly active defensive front over the past month. The Seahawks have already invested in the unit with the additions
of Riq Woolen and Devon Witherspoon in back-to-back years.

Round 1 - Pick 27 Rome Odunze WR Washington • Jr • 6'3" / 215 lbs Projected Team Jacksonville PROSPECT RNK 31st POSITION RNK 6th Jacksonville clears the deck
and starts anew with Calvin Ridley and Rome Odunze. The Jaguars have to figure out their protection issues this offseason, though.
</item 136>

<item 137>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
#RuleTheJungle



via @NFL pic.twitter.com/DKh9g4zugl — Sunday Night Football on NBC (@SNFonNBC) November 6, 2023

8:28 p.m.: Mixon gets his first rush of the game for three yards up the middle, then Burrow gets Smith involved, throwing a short pass to him. He takes it up to
the Bills' 7 for 11 yards, and the Bengals are at a first-and-goal.

8:28 p.m.: Burrow dodges a sack in the backfield, rolls out to his left and flips a pass to Tee Higgins for 18 yards up to the Bills' 21. Bengals are rolling
early.

Joe Burrow came ready for primetime! 💯

📺: NBC & Peacock



(Via: NFL)pic.twitter.com/bBnw5i4CvV — Sunday Night Football on NBC (@SNFonNBC) November 6, 2023

8:27 p.m.
</item 137>

<item 138>
2024 NFL Mock Draft: Bengals' Joe Burrow gets another playmaker; four QBs go in Round 1, but Pats opt for WR (CBSSports.com, 2023-11-17T20:07:09+00:00)
Buffalo adds him in the first round to fill out its secondary.

Round 1 - Pick 18 Keon Coleman WR Florida State • Jr • 6'4" / 215 lbs Projected Team Cincinnati PROSPECT RNK 16th POSITION RNK 3rd Tee Higgins and Cincinnati
will likely part ways after the season, which creates a need in that offense. Keon Coleman is a big-bodied receiver who can win jump balls down the field.

Round 1 - Pick 19 JT Tuimoloau EDGE Ohio State • Jr • 6'4" / 270 lbs Projected Team New Orleans PROSPECT RNK 15th POSITION RNK 4th New Orleans adds a powerful
rusher to its repertoire. Cam Jordan is 34 years old and has two years remaining on his contract. The Saints have a quality rotation of rushers until JT
Tuimoloau eventually takes over.
</item 138>

<item 139>
Fantasy Football RB Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:07:00+00:00)
The injury highlights the importance of handcuffs, as Zack Moss has put up multiple top-10 performances with and without Taylor this season.

Seattle's Kenneth Walker III (oblique) missed Week 12 and 13, and we're not confident in his ability to suit up against the hard-hitting 49ers coming off a big
win in Philly. Backup Zach Charbonnet exited early because of a knee injury against the Cowboys, putting his status in doubt, too. If both are out, DeeJay
Dallas would start and lead the backfield in touches.

Green Bay's Aaron Jones has a sprained MCL, and sources have revealed that the Packers continue to consider him week-to-week. He only logged four carries before
sustaining the injury in Week 11, then he sat for the Packers' Thanksgiving Day tilt with the Lions and their Sunday Night Football win over Kansas City. Why
rush him back if Green Bay is already winning games?
</item 139>

<item 140>
Cowboys vs. 49ers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-08T22:47:03+00:00)
This 49ers defense has picked up right where it left off against the Cowboys in January.

8:44 p.m. — Dallas' second drive starts out with Tony Pollard getting dropped for a loss.

8:40 p.m. — Big-time stop by the Cowboys' defense as Johnathan Hankins deflects Purdy's third down pass with his helmet and forces a punt.

8:36 p.m. — The 49ers' defense was all over Dallas on that drive. Three plays, two incompletions, and now the Cowboys will punt it right back.

49ers 7, Cowboys 0

8:30 p.m. TOUCHDOWN — Purdy finds a wide open Kittle in the end zone for the score! That was a well-scripted opening drive by Kyle Shanahan, and San Francisco
has an early 7-0 lead.

8:27 p.m.
</item 140>

<item 141>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Maybe the Patriots will turn to another running back in hopes of finding anything that can help take pressure off of their depleted passing game. I can't
recommend Stevenson as a start until we see proof of him playing well -- a favorable road matchup alone isn't enough. I'd rather start Jerome Ford, Zack Moss
and D'Onta Foreman.

LAST WEEK: Was the first time Stevenson did not have 16 or more touches in a game. He had eight carries and no receptions. He also played a season-low 50% of
the snaps but did handle 10 of 16 snaps on third/fourth downs. Stevenson started and played the first two series, then Elliott started off the next two series,
but they rotated in and out for each other the whole game. Elliott continued to be the Patriots RB of choice in the two-minute offense to end the first half.

STEVENSON: Nothing has changed in terms of his efficiency.
</item 141>

<item 142>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
Bengals 24, Bills 10

10:59 p.m.: Another toss play outside to Mixon goes for a loss of three, but Burrow finds Smith, who picks up eight yards to the Bills' 2 before he steps out of
bounds. Third-and-goal at the 2, with the Bengals knocking on the door.

10:57 p.m.: Burrow to Higgins has been the top combination all night, and it is again on the third down play. They connect for 18 yards, with Higgins catching a
slant and races it to the Buffalo 7. First-and-goal with less than 10 minutes to play.

10:56 p.m.: Mixon picks up four yards on a run up the middle, but Burrow throws the ball away on the second-and-6. Bengals use their third and final timeout
with 10:19 left before a third-and-6 play.

10:53 p.m.
</item 142>

<item 143>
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
</item 143>

<item 144>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
: Hamlin running out onto the field before the game.

6:29 p.m.: Damar Hamlin won't be playing against the Bengals, but he is working out on the field in Cincinnati.

Damar Hamlin is not expected to be active tonight, but is out on the field for a workout, taking in his return to Paycor Stadium. pic.twitter.com/nYzR62iTWl —
Lindsey Thiry (@LindseyThiry) November 5, 2023

6:19 p.m.: Joe Burrow arriving to the locker room with diamond headphones ahead of tonight's game.

Busted out the diamond striped headphones for SNF 🥶 pic.twitter.com/G7DXUAEpPo — Cincinnati Bengals (@Bengals) November 5, 2023

What channel is Bills vs. Bengals on today?

Game: Bills at Bengals

Bills at Bengals Date: Sunday, Nov. 5

Sunday, Nov.
</item 144>

<item 145>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
The Pats have surrendered 116 scrimmage yards per game and nine total TDs to RBs this season, so we like Barkley to pick up where he left off this Sunday (drive
up that free-agency value, 'Quon!).

You don't see running mates cracking the top five very often, but we had to make the exception for David Montgomery and Jahmyr Gibbs (vs. Packers). Entering
Week 11, Green Bay had surrendered nearly 140 all-purpose yards per game to RBs. Between Detroit's o-line, the Lions' high-flying offensive attack, and the
ruthless 1-2 punch DMont and Gibbs have been this season, the feast could be on very early for Dan Campbell's guys.

Take a collective sigh of relief, Tony Pollard (vs. Commanders) owners! TP looked solid against Carolina last week, averaging 5.1 yards per carry and finally
getting into the end zone for the first time since Week 1.
</item 145>

<item 146>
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
</item 146>

<item 147>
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
</item 147>

<item 148>
NFL DFS picks Week 15: Best sleepers, value players for FanDuel, DraftKings, SuperDraft lineups (Sporting News, 2023-12-13T20:32:00+00:00)
— with each hit typically netting at least 16-22 fantasy points. Throughout the year, we've been consistently ahead of the game on breakouts like Puka Nacua,
Kyren Williams, and Tank Dell, among many others.

Take a look at our collection of hits from last week:

Pos. Player Wk. 14 Game DK Price Pts QB Baker Mayfield Buccaneers at Falcons $5,300 20.1 QB Russell Wilson Broncos at Chargers $5,800 19.5 QB Gardner Minshew
Colts at Bengals $5,400 16.1 RB Joe Mixon Bengals vs. Colts $6,100 21.5 RB Javonte Williams Broncos at Chargers $5,800 18.1 WR Garrett Wilson Jets vs. Texans
$5,500 23.1 WR Rashee Rice Chiefs vs.
</item 148>

<item 149>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
Allen then sneaks to the left side to pick up three and the first down to bring the third quarter to an end.

10:39 p.m.: Allen is putting on the superhero cape to start the drive, powering his way for a 10-yard run to start the drive then hitting Kincaid for 11 yards
to quickly get the Bills back into Cincinnati territory at the 44.

10:36 p.m.: The Bengals try for it on fourth down, but while Burrow connects with Sample, he's brought down three yards shy of the marker. The Bills take over
at their own 35.

10:34 p.m.: Burrow can't connect with Boyd, and it's now fourth-and-5. The Bengals keep the offense out there, but use a timeout with 2:21 left in the third.

10:33 p.m.: Jordan Poyer blows up a pitch to Mixon, bringing him down for a loss of four.
</item 149>

<item 150>
Seahawks-Cowboys Fantasy Start 'Em Sit 'Em Week 13: Should you start Zach Charbonnet, Jake Ferguson on TNF? (Sporting News, 2023-11-30T21:31:00+00:00)
The Seahawks have now joined the bottom five teams in giving up fantasy points to running backs. Pollard has come on the past two weeks against the Panthers and
Commanders after sliding into RB2 range. Pollard scoots to something like 80 and a score. Dowdle is a stretch to get mop-up production, however,

Start: WR CeeDee Lamb

Lamb can eat again in the slot against Jamal Adams, as he avoids the Seahawks' better cornerbacks on the outside. Again, don't expect a massive game because the
running game, defense, and special teams will have plenty of success in another big victory.

Sit: WR Brandin Cooks

Cooks is the one Cowboy to fade this week vs. rookie Devon Witherspoon, who's quickly emerging as the Seahawks' best corner. The nature of the zone defense is
to limit big plays.
</item 150>

<item 151>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Only one pass has been dropped on third down. It's been a drain on his Fantasy production.

PRESSURE: Lawrence is neither getting good pass protection nor thriving while under pressure. Statistically he's a mix of average and bad with his 45.7%
completion rate, 6.7 yards per attempt and 14.3% off-target rate when defenders get near him. But the worst number is his EPA per dropback of minus-0.72; only
Jimmy Garoppolo, Deshaun Watson and Ryan Tannehill are worse there. That means he's hurting his team more than helping when pressured. And to tie in this point
with the prior one, he also happens to be among the least-blitzed quarterbacks on third downs this year.
</item 151>

<item 152>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
They are gaining more than 15 yards on just 11 percent of pass plays, down from 21 percent through six games last season and 19 percent for 2022 overall. Jalen
Hurts, A.J. Brown, DeVonta Smith and Dallas Goedert are still on the team, so I’m inclined to trust the production will return. But there’s also a lingering
fear defenses have caught up to aspects of the Eagles’ scheme. Does Philly have a counterpunch?

Advertisement

Exec comment: “People are going to crush Hurts and the offense. They are just churning the clock so much. It just feels like they are imposing their will on
teams through the run game and through their short passing and it just hasn’t taken off from an explosive passing standpoint, so when they play a team that can
move the ball on them through the air, it presents some challenges.”
</item 152>

<item 153>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Achane is clearly far ahead of Mostert.

LAST WEEK: Before he fumbled the ball away twice, Mostert was splitting reps with De'Von Achane in a way that was unfavorable for him. Before the Dolphins got
inside the 10-yard line Mostert had a 16-to-9 edge, then Achane played every single snap inside the 10. Then after Mostert's second fumble of the half, Mostert
played just nine of the remaining 35 snaps including nothing near the end zone. Coach Mike McDaniel preached the importance of his offense not having
"self-inflicted wounds" immediately after the game.

LAST TWO WEEKS: Achane played all but two snaps inside the 10-yard line for Miami, so that seems like a big part of his role that will stick. As for third
downs, Mostert has a one-snap edge over Achane at 6 to 5, which means they're splitting those valuable touches.
</item 153>

<item 154>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
They're also top-five in yards per catch (7.1). These numbers are even more amazing when you realize tight ends have averaged 8.8 targets per game against the
Niners this season, third-most in football. Tyler Higbee and Darren Waller were completely humbled, but Zach Ertz had 11 PPR points last week and nearly caught
a touchdown. Pat Freiermuth did catch a touchdown in Week 1 to earn him seven PPR points.

Sit Him (Lineup Decisions) Projections powered by Sportsline Brock Purdy QB SF San Francisco • #13

Age: 24 • Experience: 2 yrs. It's safe to expect Purdy to feel a lot of pressure against the Cowboys, and throwing in man coverage behind it could create some
havoc that could speed up Purdy.
</item 154>

<item 155>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
9:05 p.m.: The Bengals' offense picks up right where it left off. Burrow starts the third drive by firing a quick pass to Higgins on a curl route for a pickup
of 12 to the 34.

9:03 p.m.: Trenton Irwin returns the kick to the Bengals' 22.

9:02 p.m.: Allen goes for a deep shot, but he can't connect with Deonte Hardy. Offensive holding is declined, and the Bills will be the first to punt tonight.

9:01 p.m.: Bills now facing their longest third-down of the day. Cook lost a yard, then Allen is chased out of the pocket and just gets a throw off to Kincaid
before he's sacked. Third-and-11 coming up.

9 p.m.: Allen tries to connect with Trent Sherfield, but Cam Taylor-Britt is called for pass interference. That will move the Bills up 17 yards to the Bills'
44.
</item 155>

<item 156>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Weekly Breakdown MATCHUP @ LAC DAL -2.5 O/U 51 OPP VS QB 21st PROJ PTS 18.9 QB RNK 15th YTD Stats PAYDS 1061 RUYDS 45 TD 5 INT 4 FPTS/G 13.8 Trusting Prescott
is a tall task, even in what looks like a favorable matchup. The Cowboys might pivot to a slower approach with Tony Pollard handling the run game more than he
has been over the past couple of games. That could take pressure off of Prescott, but it doesn't mean he'll unload statistically. I'd rather start Sam Howell,
Jared Goff and Matthew Stafford.

LAST WEEK: A nightmare scenario as Prescott tried to get aggressive on downfield throws early and missed until he hit KaVontae Turpin for a 26-yard touchdown.
</item 156>

<item 157>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
In their past three games, they gave up 4.1 yards per rush to the Ravens (just 6.3% of their runs went 10-plus yards), 7.8 yards per rush to the Steelers thanks
to a long TD run by Jaylen Warren (23.8% of their runs went 10-plus yards) and 4.6 yards per rush to the Broncos (18.5% of their runs went 10-plus yards).
Playing more snaps because the Browns offense has been inept isn't the reason for it either because they struggled with the run in the first half against all
three teams (over 5.3 yards per carry allowed against each). It's silly to say the Rams passing game is struggling when Matthew Stafford just threw four
touchdowns, but Cooper Kupp looked like he played hurt last week and Puka Nacua didn't look that much better.
</item 157>

<item 158>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
9:25 p.m.: Brown is called for a false start on the field goal try, which was good from 55. The Bengals will have to punt. Bills will start from their own 9.

9:24 p.m.: Burrow is sacked by Leonard Floyd as he tried to escape at the Bills 37. Offensive holding is declined, and the Bengals will try for a field goal to
make it a two-score game.

9:23 p.m.: Bengals get five yards back on an offsides by the Bills, which they'll accept despite an 8-yard grab by the Irwin. Third-and-10 coming up.

9:19 p.m.: Cincinnati keeps heading in the wrong direction. Burrow scrambles for a first down, but it's coming back on offensive holding. Now a third-and-15
from the Bills' 37.

9:18 p.m.: Bengals try for a quarterback sneak, but he's stopped just short.
</item 158>

<item 159>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Brissett didn't throw downfield as much as Walker, contributing to a higher ADOT for Walker, but not by much (8.8 to 8.3). Both quarterbacks were right around
6.5 yards per pass attempt.

49ERS: Oh yeah, the matchup isn't great. No team allows fewer yards per catch to wideouts than the Niners (9.7), and they're thrown at a ton by offenses that
have to play from behind. Only three receivers -- Puka Nacua (20 targets), Marquise Brown (10 targets) and Michael Wilson (two touchdowns) have had more than 15
PPR points against them. And only one other receiver -- Tutu Atwell (nine target) -- had more than 12 PPR points.
</item 159>

<item 160>
2023 NFL Week 11 injury roundup: Rams WR Cooper Kupp, Seahawks RB Kenneth Walker III among stars to exit (CBSSports.com, 2023-11-19T23:51:49+00:00)
Smith did return, however, for the final drive of the game in the losing effort. Head coach Pete Carroll said that Smith will "make it back." When asked if that
means for Thursday's matchup against San Francisco, the coach said, "I would think so."

Sam Howell (Commanders) received medical attention on the sidelines after enduring several hard hits to the upper body on a touchdown run against the Giants. He
was quickly cleared of a potential concussion, however, and remained in the game. Veteran journeyman Jacoby Brissett is Washington's backup.

RB

Aaron Jones (Packers) suited up against the Chargers despite a lingering hamstring issue, only to manage just five carries before suffering a knee injury. The
former Pro Bowler needed help to leave the field and was then carted to the locker room, replaced by A.J. Dillon.
</item 160>

<item 161>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
That will move the Bills up 17 yards to the Bills' 44.

First quarter

8:56 p.m.: James Cook gets his first rush of the game, picking up two yards. That will bring this quarter to an end.

8:55 p.m.: Bills will take the ball at the 25 on the fair catch at the 2. Just 0:35 left in a high-scoring first quarter.

8:52 p.m. Bengals scoring play: Hand-off to Mixon, and he bulldozes his way up the middle for the 2-yard touchdown to give Cincinnati the lead again. Bengals
14, Bills 7

8:51 p.m.: Cincinnati tries twice to get it to Chase, first with Chase being tackled at the 2 on a wide receiver screen and then a leaping grab for Chase in the
end zone, where he can't quite hold on after the catch.

8:49 p.m.
</item 161>

<item 162>
NFL Best Bets Week 9: Colts clobber Panthers, Dolphins drop Chiefs in Germany (Sporting News, 2023-11-03T20:56:00+00:00)
Expect more of the same from QB Justin Herbert and his stud back against the Jets, who have allowed 46 receiving yards per game to RBs (sixth-most in the NFL).
They'll try to shut him down this Sunday, but it would feel so empty without AE!

Jahan Dotson, WR, Commanders @ Patriots — OVER 45.5 receiving yards

We've come full circle with Dotson, who made our preseason sleepers column then faded into early-season obscurity only to emerge again over the past two weeks.
Curtis Samuel was clearly not right last week, and the second-year wideout more than made up for it. Dotson caught 8-of-10 targets for 108 yards and a TD, a
stellar encore to his Week 7 line of five catches for 43 yards. The banged-up Patriots defense will be primarily focused on stopping stud Commanders receiver
Terry McLaurin, which should open up plenty of opportunities for Dotson.
</item 162>

<item 163>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
Weekly Breakdown MATCHUP @ PIT PIT -5.5 O/U 41 OPP VS RB 8th PROJ PTS 10.1 RB RNK 27th YTD Stats RUYDS 526 REC 14 REYDS 36 TD 2 FPTS/G 10.3 Kyler Murray's
return has changed the math on Conner's expectations. In three games, Arizona has become pass-heavy (63.7% pass rate) -- a stark contrast from Conner's five
games before injury (55.6% pass rate). And while Conner has had some red-zone carries in those games with Murray, his O-line hasn't kept him clean, especially
near the goal line. Meanwhile Murray has a rushing touchdown in three straight games. Conner will face his former team, one that has held all but four running
backs to less than 15 PPR points this year, and the ones who notched 15-plus scored a touchdown.
</item 163>

<item 164>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
Weekly Breakdown MATCHUP vs DEN HOU -3.5 O/U 47 OPP VS RB 22nd PROJ PTS 8.7 RB RNK 19th YTD Stats RUYDS 489 REC 18 REYDS 113 TD 3 FPTS/G 8.8 Singletary
disappointed because he didn't get many carries last week, but that's uncharacteristic of the Texans offense. Some of that was made up for with receptions,
giving him weak yardage totals without a touchdown. Rest assured, Singletary is still clearly Houston's lead back -- he played 81% of their snaps and dominated
third downs and snaps inside the 5, even though it appeared Pierce rotated drives with him starting with the third one. The matchup is pretty good as Denver's
run defense is the only element that hasn't improved much this season.
</item 164>

<item 165>
2024 NFL Mock Draft: Bengals' Joe Burrow gets another playmaker; four QBs go in Round 1, but Pats opt for WR (CBSSports.com, 2023-11-17T20:07:09+00:00)
Jayden Daniels has been one of the most productive quarterbacks in football.

Round 1 - Pick 22 Emeka Egbuka WR Ohio State • Jr • 6'1" / 206 lbs Projected Team Dallas PROSPECT RNK 20th POSITION RNK 4th Dallas retools at wide receiver with
CeeDee Lamb and Emeka Egbuka. The franchise has struggled to find a reliable complement to Lamb since the departure of Amari Cooper.

Round 1 - Pick 23 Taliese Fuaga OL Oregon State • Jr • 6'6" / 334 lbs Projected Team Pittsburgh PROSPECT RNK 17th POSITION RNK 1st Pittsburgh probably has some
offensive soul-searching ahead but there is no question that the addition of more protection is a sound investment.
</item 165>

<item 166>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
LAST WEEK: The Texans didn't need him! Houston built a nice lead thanks to its defense and held on without having to throw the ball a ton.

FILM: The Steelers really emphasized not getting beat deep by Dell, often using a safety over the top to his side of the field to deter C.J. Stroud from even
thinking about throwing at him. It worked out for the Steelers because Dell had zero deep targets, and it worked for the Texans because Nico Collins beat soft
coverage a bunch including on a 24-yard deep ball (Dell drew triple coverage!) and on his long touchdown score (Dell got a safety to cheat over to his side).

FALCONS: Should be able to deploy the same type of defensive coverage with a safety cheating over to Dell's side of the field. They could also stick outside
cornerback A.J. Terrell on Collins and make things a little harder on the Texans.
</item 166>

<item 167>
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
</item 167>

<item 168>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
10:53 p.m.: Burrow finally connects on the big shot to Chase. His star wide receiver finds some open space, and he catches a 32-yard pass up to the Bills' 29.

10:52 p.m.: Why run it on third-and-1, when Burrow can call a play action then connect with Hudson for 17 yards up to the Cincinnati 39.

Tanner Hudson had 4 total catches this season entering today.



He has 4 in this game alone 😱



📺: #BUFvsCIN on NBC

📱: Stream on #NFLPlus https://t.co/T6GLEfxpQv pic.twitter.com/HnhhsUL8In — NFL (@NFL) November 6, 2023

10:50 p.m.: Irv Smith drops a pass on first down, but who else but Higgins makes a leaping grab for nine yards over the first down marker.
</item 168>

<item 169>
Fantasy Football RB Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:07:00+00:00)
It wouldn't make much sense for a four-win team to rush back its franchise player.

Patriots dual-purpose back Rhamondre Stevenson (ankle) suffered an injury on a nasty hip-drop tackle in New England's Week 13 loss to the Chargers. Bill
Belichick and company already noted that 'Mondre would miss multiple weeks, so we're bumping Ezekiel Elliott way up against the Steelers.

D'Andre Swift took a hard hit and exited Philadelphia's game late against the 49ers, but it's tough to know if he's actually hurt or was just kept out because
of the lopsided score. If Swift can't go in Week 14 against Dallas, Kenneth Gainwell and Boston Scott will split touches, with Gainwell likely garnering flex
value.

Jonathan Taylor underwent thumb surgery last week and is expected to miss a few weeks. Tough for Taylor owners to ride the home stretch of the regular season
without JT, but at least they could get him back for the end of the fantasy playoffs.
</item 169>

<item 170>
Cowboys vs. 49ers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-08T22:47:03+00:00)
A perfectly drawn-up 26-yard play puts Dallas right back in this game.

KaVontae Turpin shows off the wheels and gets in the end zone 💨 @KaVontaeTurpin



📺: #DALvsSF on NBC

📱: Stream on #NFLPlus https://t.co/gzzkvIRUdj pic.twitter.com/1bwEuaj5pN — NFL (@NFL) October 9, 2023

9:24 p.m. — Prescott hits Jake Ferguson for a big third down conversion, and then some. That's 20 yards.

9:23 p.m. — Tony Pollard has had a tough night so far, with just 10 yards on six touches.

9:22 p.m. — Prescott fires a nice pass to Cooks to give the Cowboys another first down.

9:20 p.m. — The Cowboys have a first down! And it only took 17+ minutes.
</item 170>

<item 171>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
O-LINE: It's possible that injuries that go as far back as to Week 2 along with some declining play from Tyler Biadasz and Terence Steele could be contributing
factors for Prescott's low ADOT. He doesn't want to get hit, so he's getting the ball out as fast as he can. Even against the 49ers he sped up his motion and
overshot those targets. He's just not as comfortable and the offense isn't adjusting well enough.

CHARGERS: Traditionally play a good amount of zone coverage but have changed it up more often this season and used more man-to-man, including versus Miami in
Week 1. But despite some headliners in the front seven and 16 sacks in their past three games, the Chargers rank fourth-worst in pass rush pressure rate at
29.5% this season. They also blitz at about the league average rate.
</item 171>

<item 172>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
McDANIEL: Prefers to use two running backs from game to game, and in Miami's past three games there's been a relatively close split in carries between two backs
(18 and 13 in Week 3, 8 and 7 in Week 4, 11 and 10 in Week 5).

LAST YEAR: Wilson was efficient in his eight games in Miami, averaging 4.7 yards per carry with three touchdowns and just over 60 total yards per matchup. That
includes two games he barely played in (under 20 snaps) -- take those out and he averaged 78.2 total yards per game.

SALVON AHMED? Was a healthy scratch last week and figures to be no better than a special-teams player this week. In fact, in the seven games Raheem Mostert,
Wilson and Ahmed were all active for with the Dolphins last year, Ahmed played 18 offensive snaps and 25 special-teams snaps.
</item 172>

<item 173>
Cowboys vs. 49ers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-08T22:47:03+00:00)
The crew is entering their second season together after Tirico replaced play-by-play legend Al Michaels while Stark took over for Michele Tafoya.

Fans can also stream the game via Peacock or NBCSports.com with a subscription, along with Fubo, which offers a free trial.

Viewers in Canada can stream every NFL game via DAZN.

Cowboys vs. 49ers start time

Date: Sunday, Oct. 8

Sunday, Oct. 8 Start time: 8:20 p.m. ET (5:20 p.m. CT)

Sunday night's game between the Cowboys and 49ers is set to kick off at 8:20 p.m. ET (5:20 p.m. local time) from Levi's Stadium in Santa Clara, Calif.

The 49ers and Cowboys have a long history with one another, but San Francisco has gotten the better of Dallas in each of their last two meetings.
</item 173>

<item 174>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
Especially when you face a defensive coordinator who says, ‘You show me you can beat me throwing the ball outside the numbers — best of luck, and to do that,
you are going to have to take a five-step drop and I’m going to have Myles Garrett chasing you every play.'”

Advertisement

• Kansas City Chiefs: Is the explosive passing game gone for good?

What I think: The Chiefs have never scored less per game on offense through six games or a full season since Patrick Mahomes became their quarterback. They have
also never enjoyed larger average point differentials (9.8 per game), because their defense is so much better. I think the pass offense will become slightly
more explosive as Mahomes gets reps with his receivers, but I’m not expecting a huge shift.

The Chiefs are averaging 9.5 plays per touchdown drive when starting at least 70 yards from the opponent’s goal line, per TruMedia.
</item 174>

<item 175>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
COLLINS: It's minor but Collins does see a higher target per route run rate against man coverage (25%) than zone (22.2%). He also has a higher catch rate
(87.5%) and higher receiving average (23.3) against man than zone (65.4% and 17.8). However, he's run nearly four times as many routes against zone coverage
compared to man.

MATCHUPS: It's also worth pointing out that Collins' two really big games came in Week 2 (vs. Indianapolis) and Week 4 (vs. Pittsburgh), both teams that rank in
the bottom-10 in Fantasy points allowed to wide receivers. The Saints are in the top half.

STROUD: Has been outstanding against man coverage all year, completing a higher rate of passes (67.6%) for 3.5 more yards per attempt (11.1) than versus zone
(7.6).
</item 175>

<item 176>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
At least 9 of those 15 throws went into the end zone.

PASS RUSH: Bengals opponents have started to sniff out Burrow's issues and have come after him. The Browns and Titans had a pass rush pressure rate between 38&
and 42% in their wins over Cincy with high blitz rates (at least 31% each). Compare that to the Rams and Ravens, who barely brought pressure or blitzes and
either lost or nearly lost to the Bengals.

CARDINALS: Are dead-last in blitz rate this season (14%) and third-to-worst in pass rush pressure rate (28%). They actually had nine sacks after Weeks 1 and 2
but have had three since against the Cowboys and 49ers. Arizona seems to prefer using just four rushers to affect the quarterback, something that should be
helpful to Burrow this week.
</item 176>

<item 177>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
The only rush defense metrics they're not top-five in are Defensive Rush EPA (just below league average), yards before contact per rush (0.88 yards, they're
sixth), yards after contact per rush (2.80, just above league average). They even lead the NFL in fewest missed tackles. Tony Pollard had an 8-29-0 rushing stat
line against them last week.

WHAT ABOUT THROUGH THE AIR? Even though the 49ers see the fifth-most RB targets per game, they're better than league average in catch rate allowed (75%) and
top-10 in both yards per catch (5.7) and YAC/reception (6.10) allowed to running backs. Pollard caught 4 of 5 passes for 35 yards last week.

P.J. WALKER: Has thrown 17.2% of his career pass attempts to running backs.
</item 177>

<item 178>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
LAST WEEK: Was the benefactor of Dak Prescott taking what the Patriots defense gave him, mostly utilizing Ferguson as a short-area target to fire the ball to
when the pressure was quick off the snap. But there were a couple of throws where Prescott read the defense well and found Ferguson for pretty good gains. All
told Ferguson led the Cowboys with seven targets and seven catches for 77 yards in three quarters of work.

THIS WEEK: The 49ers figure to unleash its pass rush on Prescott with zone coverage behind it, which only makes sense given how Prescott has handled the pass
rush pressure this year. It should mean more short throws for Ferguson.

49ERS: Are tops in football in catch rate allowed to tight ends (48.6%) and YAC/reception allowed (1.29 yards). They're also top-five in yards per catch (7.1).
</item 178>

<item 179>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
8:49 p.m.: Bengals just miss out on another touchdown. Burrow escapes the pocket, then gets the ball out to Higgins who dives for the pylon. However, Higgins is
ruled out at the 2.

8:48 p.m.: Make it back-to-back firsts for the Bengals, as Hudson gets his second catch of the day, this one for 13 yards to the Bills' 14.

8:47 p.m.: Bengals stay perfect on third downs, with Tyler Boyd catching a pass in front of the sideline for 15 yards up to the Bills' 27.

8:46 p.m.: Bengals have their longest third-down attempt of the day. Mixon rushes for no gain, and Burrow can't connect with Smith after he gets flushed out of
the pocket. Third-and-10 coming up.

8:44 p.m.: Andrei Iosivas is getting involved in the passing game after back-to-back weeks with a touchdown.
</item 179>

<item 180>
Fantasy Injury Updates Week 10: News on Justin Jefferson, Ja'Marr Chase, T.J. Hockenson & Curtis Samuel (Sporting News, 2023-11-11T21:17:00+00:00)
In addition, K.J. Osborn (concussion) is also listed as "questionable," though his status steadily improved throughout the week from DNP on Wednesday to full
practice on Friday. If Jefferson is back, he's a must-start. If Jefferson is out but Osborn returns, both Osborn and Jordan Addison are worth using.

WEEK 10 PPR RANKINGS:

QBs | RBs | WRs | TEs | D/STs | Kickers

Is Ja'Marr Chase playing Week 10?

UPDATE: ESPN's Jeremy Fowler reported late Saturday that the Bengals are "hopeful" that Chase will play against Houston, but they won't know for sure until
after a pre-game workout.

UPDATE 2: Chase is officially ACTIVE.

Chase (back) appears ready to take his status down to kickoff. According to The Athletic's Dianna Russini, the Bengals' star receiver will work out on Sunday
morning and his status will be determined afterward.
</item 180>

<item 181>
Cowboys vs. 49ers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-08T22:47:03+00:00)
7:56 p.m. — Frank Gore and Vernon Davis are in the house! A couple greats from the 49ers' last golden era under Jim Harbaugh.

Frank Gore and Vernon Davis in the building for SNF 🔥 pic.twitter.com/XMKgK4aeaF — OurSF49ers (@OurSf49ers) October 8, 2023

7:36 p.m. — CeeDee Lamb is coming off back-to-back games with only four catches. Is he due for a huge performance tonight?

7:11 p.m. — New 49ers acquisition Randy Gregory is officially inactive against his former team.

7:01 p.m. — The Eagles are going to win in Los Angeles, so the 49ers need a win to keep pace atop the NFC. After they had to play the last two NFC championship
games on the road, the No. 1 seed is undoubtedly in the back of their minds.

6:45 p.m.
</item 181>

<item 182>
Cowboys vs. 49ers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-08T22:47:03+00:00)
The Cowboys' offense looked very much like it did in last season's playoff exit -- uncomfortable and out of sorts. Dallas was sluggish through the first half of
the game, and the night unraveled quickly when Dak Prescott threw three interceptions in the second half. It got out of hand so quickly that Sam Darnold entered
the game for the 49ers with more than 12 minutes remaining.

For Prescott and the Cowboys, questions about whether they can get over the hump against the class of the NFC will persist. While their wins have been dominant,
Dallas already sits two games behind the Eagles in the NFC East.

The 49ers are rolling right along, with all of their major offensive weapons now healthy and the defense living up to its billing as well. San Francisco, now
5-0, doesn't face a team with a winning record until Week 10, though the Browns, Vikings and Bengals are far from automatic wins for Kyle Shanahan's team.
</item 182>

<item 183>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
LAST WEEK: Despite splitting first-half snaps almost evenly and losing out on second-half snaps considerably, McLaughlin made three splash plays of 21, 22 and
38 yards including a touchdown on a tipped-then-secured designed screen that pierced through the middle of the Jets defense. Those three touches were his best
-- his other nine touches each failed to exceed 3 yards. And as mentioned two sentences ago, he played just 10 snaps in the second half when the Broncos were
trailing.

FILM: McLaughlin has good vision and speed, both of which were essential in reading the Jets defense at the first and second levels and choosing the correct
paths to run on his big plays. His lateral agility was a differentiator on his touchdown catch. McLaughlin's worst asset is his power as he just won't finish
runs with physicality like his backfield mates do.
</item 183>

<item 184>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
Folks, the Bengals are back.

When Cincinnati began the season 1-3, including a pair of blowout losses in which they scored just three points in each game against the Browns and Titans, it
sure seemed Joe Burrow's calf injury would wind up holding the team back in what appeared to be one of their best chances to finally win that elusive Super
Bowl.

Since that loss to Tennessee, it's been the Bengals of old. And that team showed up again on "Sunday Night Football" against the Bills. Cincinnati jumped out to
an first-half, 21-7 lead against Buffalo, and the defense did the rest, limiting the Bills to just 11 points the rest of the game as the Bengals won their
fourth straight, beating the Bills 24-18.

MORE: Is Damar Hamlin playing vs. Bengals on SNF?

Fans expected this to be an offensive showdown against two premier quarterbacks.
</item 184>

<item 185>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
But the biggest detriment is that he can't consistently overcome bad blocking, which has been a consistent problem for the Denver O-line all year and certainly
something that impacted Javonte Williams in his first handful of games.

WHEN TRAILING: When the Jets were up by eight or more points in the second half, McLauglhin played 4 of 15 snaps and had two carries. That's in line with a
trend we've seen from Denver all year: Of the 117 snaps they've played when down by eight or more points, McLaughlin has played 26 snaps (13 touches, seven at
Chicago), Williams has played 27 snaps (15 touches, almost all against Miami) and Samaje Perine has played 58 snaps (13 touches) -- more than both backs
combined. The only guy who's averaged a strong number on the ground in this specific situation? You guessed it -- McLaughlin (6.1 yards per carry).
</item 185>

<item 186>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
On the season he's been a full yard worse on outside runs and about the same on inside runs, so perhaps he and the Texans are improving on those edge plays.

FALCONS: Have run hot and cold against the run but they've ultimately been good by virtue of their 3.8 rushing average and zero rushing touchdowns allowed to
running backs this season. They gave up just three runs of 10-plus yards to RBs in their past three games (all against Jahmyr Gibbs, none to Travis Etienne or
A.J. Dillon). They've also held backs to 2.7 yards per carry on edge runs while yielding 4.3 yards on carries between the tackles.

FALCONS: Have not allowed more than 8 non-PPR/11 PPR points to any running back so far this season.
</item 186>

<item 187>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
Start 'em 10.0-7.00 6.99 - 5.01 5.00 - 0 Sit 'em

In three games since getting Chase Young, the Niners have allowed 30 points total, yielded just 3.3 yards per rush to RBs, 5.9 yards per attempt to QBs,
pressured quarterbacks at a 43.2% rate (without blitzing much!), accumulated 15 sacks and picked off four interceptions. As many problems as the Eagles present
with their offense, the Niners figure to be just as menacing with their collective defense. That will make things tough for the Eagles, whose defense played
over 90 snaps last Sunday and could be without a couple of starters in the front seven, and whose offense could be forced into an uncomfortable game script if
the Niners build a lead.
</item 187>

<item 188>
NFL DFS picks Week 15: Best sleepers, value players for FanDuel, DraftKings, SuperDraft lineups (Sporting News, 2023-12-13T20:32:00+00:00)
Stroud in the league's concussion protocol and Nico Collins (calf) joining Tank Dell (fibula) on the Texans' injury list, Houston suddenly finds itself without
many impact skill-position players. Singletary, however, has been pretty damn good and showed us last week that he's the main man over Dameon Pierce in DeMeco
Ryans' backfield. He had 13 carries for 65 yards and a TD against the Jets, while Pierce totaled just five touches for seven yards. Don't be scared of
Tennessee's run D because it ain't what it used to be under Mike Vrabel. Raheem Mostert and De'Von Achane just posted 35.1 PPR points against the Titans, Chuba
Hubbard had 20.2 a few weeks ago, and Rachaad White had 17.8 against them in Week 10.
</item 188>

<item 189>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Granted, the Cowboys ranked higher than that last week and got beat anyway.

LAMAR JACKSON: Faced the Browns in their last game, saw a ton of man coverage and was pressured a bunch and he still threw two touchdowns and completed 79% of
his throws for 9.8 yards per attempt. And he did it without his starting left tackle and two of his top receivers. His defense turning over an ill-prepared
Browns offense helped a bunch.

Sit Him (Lineup Decisions) Projections powered by Sportsline Jerome Ford RB CLE Cleveland • #34

Age: 24 • Experience: 2 yrs.
</item 189>

<item 190>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
Third-and-6 coming up. Bills wind up using their first timeout with 5:54 left in the half and the play clock down to three seconds.

10:22 p.m.: Burrow again looks Chase's way, and again comes up empty. He has just three catches for nine yards on seven targets. Robbins' punt spots the Bills
at their own 9.

10:21 p.m.: Burrow goes for the deep shot to Chase, but the throw is just a bit short, and the contact with Dane Jackson breaks up the pass. Mixon then catches
a dump-off pass, but is brought down for a loss of a yard. Third-and-11 coming up.

10:20 p.m.: Higgins catches a short pass, but makes a few players miss, moving all the way up to the Cincinnati 43.

10:19 p.m.
</item 190>

<item 191>
Christmas Day preview: 49ers, Ravens square off in potential Super Bowl sneak peek (Yardbarker, 2023-12-24T23:34:39+00:00)
Can QB Jalen Hurts and the Eagles offense finally bounce back?: Philadelphia's defense isn't the only unit that needs to rebound, as the offense has struggled
mightily over the last three games, with Hurts' ineffectiveness playing a significant role. After averaging the third-most points in the NFL over the first 11
games (28.2), the Eagles have scored four offensive touchdowns during their current skid, three of which came via the "tush push."

The Eagles may have difficulty throwing against a solid Giants pass defense, though they could alleviate some of their offensive woes by running the ball
efficiently. New York gives up 131.6 rushing yards per game, the fourth-most in the league.

Does Giants QB Tommy DeVito have any magic left?: The Giants may have a terrible offense, but this unit has operated at its best under DeVito, an undrafted
rookie and native of Cedar Grove, New Jersey.
</item 191>

<item 192>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
His off-target rate in the fourth was 9.1%, which was closer to what he had averaged in his first three games (13.6%).

BRONCOS: Have allowed season-best Fantasy numbers to each of the past three quarterbacks they've played this season. They're a terrific matchup for anybody
right now. Remember this when we talk about the Jets.

COMMANDERS: Sport a slightly below-average pass rush pressure rate thanks to only one game all year with a rate over 30% (52.7% at Denver, and Wilson still had
a great game even if you take away a Hail Mary touchdown catch). They rank seventh in sacks (13) and 13h in pressures (53), which again floats around league
average.

BEARS: Rank league-worst in pass rush pressure rate allowed at 47.4% of their snaps -- nearly one out of every two drop backs is pressured.
</item 192>

<item 193>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
Can't say the same against the run as the Redbirds rank in the bottom five in pretty much every single run defense metric except yards after contact per rush
(where they're league average). A running back has scored 17 or more PPR points in four of their past five against the Cardinals, and eight in 12 games have hit
at least 15 PPR points. With Pickett nursing an ankle injury we could see the Steelers run the ball aplenty.
</item 193>

<item 194>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
He and his fresh legs are back just in time as rookie sensation De'Von Achane hit Injured Reserve this week with a knee injury.

DOLPHINS: Aren't quite the bastion of rushing that some headlines have made them out to be, but they're just over league average in rush rate at 43.7% and above
league average in RB runs per game at 22.6. All of these numbers are weighted heavily by their 50-point win over Denver in Week 3 when they ran the ball 42
times with their running backs. Their 7.6 yard per carry average is due to Achane's breakout start more than anything else.
</item 194>

<item 195>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
Easy peasy!

Start 'em 10.0-7.00 6.99 - 5.01 5.00 - 0 Sit 'em

Both teams had a week of rest, so don't treat this like a typical Thursday game. But do expect the Cowboys defense to keep the pressure on Geno Smith and a
Seattle offense that's struggled to gain consistency over the last month. Smith actually did OK completing passes last week when pressured (60% completion rate)
but not at an efficient level (5.4 yards per attempt). Just two QBs have exceeded 250 yards and four QBs have thrown multiple touchdowns against Dallas this
year; I don't like Smith's chances to do either, which hurts any upside case for any Seahawks receiver. By the way, Curtis Samuel was the first receiver to get
100 yards on the Cowboys this year, and it took him 12 targets and 9 catches to get there.
</item 195>

<item 196>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
You guessed it -- McLaughlin (6.1 yards per carry).

CHIEFS: Tend to build leads on their opponents. They also have given up just four rushing plays of 12-plus yards this season, and that includes a fake punt run
by the Vikings last week. Kansas City has given up one rushing TD to a running back this season. Impressive numbers considering they're giving up 4.5 yards per
carry and rank in the bottom-10 in yards before contact and yards after contact. The secret? Teams don't run the ball that much against them (16.4 attempts per
game, fourth-fewest) because ... they tend to build leads on their opponents.

CHIEFS: David Montgomery and Alexander Mattison are the only two running backs to tally at least 10 Fantasy points (PPR or non-PPR) against Kansas City this
year. Both scored.
</item 196>

<item 197>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Weekly Breakdown MATCHUP vs NO NO -1.5 O/U 42.5 OPP VS WR 14th PROJ PTS 12.8 WR RNK 23rd YTD Stats REC 25 TAR 36 REYDS 467 TD 3 FPTS/G 17.9 I'm not sure the
Saints will back off of their aggressive man-to-man coverage even if Stroud's stats suggest they should, and that could open the door for Collins to pick up
some targets. Unfortunately, neither of his matchups are particularly favorable. I could see Collins getting a lot of short targets and for that reason alone
I'd be OK starting him as a flex option in PPR ahead of Tyler Lockett and Chris Godwin, but behind Jakobi Meyers, Jaylen Waddle and Gabe Davis.

LAST WEEK: Even in a game where the Texans lost Tank Dell to a concussion before the half, Collins couldn't get much going.
</item 197>

<item 198>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
: Pressure to Allen has limited him on each of the past two passes. He avoided a sack by dumping a quick pass, incomplete, off to Cooks, then tries quickly to
throw a pass to Cook, who is tackled for a gain of just a yard.

10:10 p.m.: Allen rifles a pass to Diggs over the head of Nick Scott for a 15-yard pickup to the Bengals' 33. He dumps it off to Cook on the next play for a
pickup of eight. Cook rushes for seven to get the first down and move into the red zone for the first time since the Bills' opening drive, setting up Buffalo at
the Cincinnati 17 with a first down.

10:08 p.m.: The Allen-to-Kincaid connection keeps working. He scrambles to the right, then finds Kincaid at the 41 for a nine-yard pickup and a first down to
the Bills' 41.
</item 198>

<item 199>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
Bears

43 Dameon Pierce, Texans vs. Jaguars

44 Royce Freeman, Rams @ Cardinals

45 Jeff Wilson Jr., Dolphins @ Jets

46 Rico Dowdle, Cowboys vs. Commanders

47 Antonio Gibson, Commanders @ Cowboys

48 Miles Sanders, Panthers @ Titans

49 Tyjae Spears, Titans vs. Panthers

50 Clyde Edwards-Helaire, Chiefs @ Raiders

51 Dalvin Cook, Jets vs. Dolphins

52 Zack Moss, Colts vs. Buccaneers

53 Kenneth Gainwell, Eagles vs. Bills

54 Tony Jones Jr., Cardinals vs. Rams

55 Elijah Mitchell, 49ers @ Seahawks

56 Jaleel McLaughlin, Broncos vs. Browns

57 Justice Hill, Ravens @ Chargers

58 Chase Edmonds, Buccaneers @ Colts

59 Boston Scott, Eagles vs.
</item 199>

<item 200>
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
</item 200>
=== END ITEM id=ed61d627661e2e50 ===
