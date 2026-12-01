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

=== ITEM id=6ad0584ed13199ac ===
Gold sentences and facts:
Sentence 0: 10:03 p.m.: Love hits Dillon out in the front, who makes his defender miss before racing beyond the marker for a first down.
  Fact 0.0: At 10:03 p.m., Love hits Dillon out in the front.
  Fact 0.1: Dillon makes his defender miss.
  Fact 0.2: Dillon races beyond the marker for a first down.
Sentence 1: 7:06 p.m. – Anthony Hankerson gets two first downs for the Buffs on a four-yard run and a 12-yard run.
  Fact 1.0: At 7:06 p.m., Anthony Hankerson gets two first downs for the Buffs.
  Fact 1.1: Anthony Hankerson's first downs come on a four-yard run.
  Fact 1.2: Anthony Hankerson's first downs come on a 12-yard run.

Retrieved items:
<item 1>
FanDuel Picks Week 15: Best NFL DFS lineup advice for daily fantasy football tournaments (Sporting News, 2023-12-13T20:28:00+00:00)
For those unfamiliar, SuperDraft's DFS scoring involves point multipliers as opposed to traditional salary-capped or tiered contests. A winning lineup will
likely feature a strong mix of stud fantasy contributors with 1x-1.6x boosts, as well as matchup-based sleepers with larger multipliers. Each player is assigned
a scoring multiplier based on their value as determined by SuperDraft. Users can roster any player in their lineup with no restrictions.

MORE: Win BIG with SuperDraft! Get a free $10 deposit when you use promo code "TSN"!

Here are the most notable scoring rules for SuperDraft NFL contests: Half-point PPR, four-point passing TDs, two-point bonuses for 100 rushing yards, 100
receiving yards, and 300 passing yards.
</item 1>

<item 2>
Fantasy Football RB Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:07:00+00:00)
It's make-or-break time in fantasy land. Only one week stands between now and the fantasy football playoffs, so every decision we make could be the difference
between an optimal finish and a womp-womp ending. Our Week 14 fantasy RB rankings for standard leagues will help steer your fantasy ship to the smoothest
possible sailing, guiding you to the running back studs, sleepers, busts, and injuries of note going into the most important week of the regular season.

The rollercoaster that the 2023 season has been rolled on through Week 13, with yet another fresh batch of injuries. Luckily for us, we have strong stomachs
(and we're not above taking offers from potential sponsors, TUMS and Kaopectate!). So, like always, we will navigate through the injuries to provide you with
the most up-to-date information and analysis.

Let's get to our Week 14 RB rankings and hopefully help you close out the regular season in style.
</item 2>

<item 3>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
The 2017 Eagles won a Super Bowl with rookie Jake Elliott performing well. The 2012 Super Bowl champion Ravens had rookie Justin Tucker, while the 2006 Patriots
trusted rookie Stephen Gostkowski.

4. Do they make wristbands for head coaches? That is not the only question facing the Broncos.

Denver Broncos coach Sean Payton has made clear his frustration with quarterback Russell Wilson in myriad ways, including when he suggested Wilson could at some
point wear a wristband if it would help speed up communication in the huddle.

We joked on the Football GM Podcast that the head coach himself could have used a wristband to assist with game management after the Broncos called timeout
before punting with 22 seconds left in the first half of a 19-8 defeat at Kansas City in Week 6. Payton said he thought Denver was heading into third down, not
fourth, when he called timeout, helping the Chiefs’ drive to a field goal.

It wasn’t an isolated miscue.
</item 3>

<item 4>
Alcoholism, Ayahuasca and the Enlightenment of an N.F.L. Player (The New York Times, 2023-12-15T21:32:52+00:00)
It’s hard. This s— is hard. And it’s not just (the losses). I’m 32, not this young spring chicken anymore. You know, s— hurts all the time. But my perspective
is I get to play a game that I love, and I’m healthy enough to play. Every time you come out of a game, that’s a win in its own way.”

GO DEEPER Bills training camp preview: Is 2023 final run for Micah Hyde-Jordan Poyer tandem?

Poyer’s commitment is such that last season, when a rib injury precluded him from airplane travel, he took a 32-hour round-trip drive to play in a game in
Kansas City. He wants to lift a Lombardi Trophy badly, as much as ever. But if it doesn’t happen, he believes he can handle the disappointment better.

On Fridays this season, Poyer, fellow safety Taylor Rapp and assistant strength coach Will Greenberg play crystal bowls at Bills headquarters.
</item 4>

<item 5>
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
</item 5>

<item 6>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
STARTS: Bijan Robinson, Garrett Wilson, Breece Hall, Drake London, Jets DST, Falcons DST

Bijan Robinson, Garrett Wilson, Breece Hall, Drake London, Jets DST, Falcons DST SITS: Kyle Pitts, Tyler Conklin, Tyler Allgeier, both QBs

Start 'em 10.0-7.00 6.99 - 5.01 5.00 - 0 Sit 'em

Pittsburgh's biggest change in offensive scheme last week involved Kenny Pickett throwing over the middle much more than before (Pat Freiermuth benefitted). But
they also ran the ball effectively at Cincinnati -- Najee Harris had one of his best games this year. Expect more of the same against the Cardinals this week.
Arizona has allowed five touchdowns to tight ends over its past five games but actually has been relatively efficient defending them otherwise.
</item 6>

<item 7>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
Even concepts like utilizing Jalen Hurts' mobility on downfield throws and targets to D'Andre Swift are things the Niners have dealt with successfully this
season. Not that you'll sit any of your usual Eagles starters in Fantasy, but some might underwhelm given the circumstances. P.S.: They play at Dallas next
week.

STARTS: Jalen Hurts, Christian McCaffrey, A.J. Brown, DeVonta Smith, Brock Purdy, Brandon Aiyuk, Deebo Samuel, George Kittle, D'Andre Swift, 49ers DST

Jalen Hurts, Christian McCaffrey, A.J.
</item 7>

<item 8>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
At least all of them went to his wideouts. All were in the red zone, none were on deep throws and none were on WR screens.

Sit Him (Lineup Decisions) Projections powered by Sportsline Najee Harris RB PIT Pittsburgh • #22

Age: 25 • Experience: 3 yrs. Weekly Breakdown MATCHUP vs BAL BAL -4 O/U 38 OPP VS RB 12th PROJ PTS 9.3 RB RNK 30th YTD Stats RUYDS 210 REC 4 REYDS 34 TD 0
FPTS/G 7.1 The Steelers' lack of scoring opportunities really crushes the upside for Harris, who admittedly has improved this season and could be on his way to
being a reliable RB2. The Ravens have been pretty good against the run but they can give up some numbers. Harris is a volume-based back who is at best a low-end
starting option given everything that's going on.
</item 8>

<item 9>
NFL awards odds: Six longshots bettors should consider for MVP, OPOY, DPOY and more (Sporting News, 2023-12-05T20:45:25+00:00)
As for this season, not so much.

Sean Payton should be at the forefront of the conversation. It's one thing to turn around a team that was dreadful last season. But he has taken one that got
off to a horrible start and turned things around in-season.

Oh — and he has resurrected Russell Wilson's career.

That alone should put him at the top of the list, but he may need to get Denver into the playoffs to convince voters.

Comeback Player of the Year

Current favorite: Demar Hamlin

Longshot: Russell Wilson

Coming back from a life-threatening injury like a cardiac arrest makes Hamlin a great candidate to win CPOY. However, it would be understandable if voters were
to look elsewhere since Hamlin has seldom been active on game day and rarely seen the field.

It will depend on how vital voters deem playing to be.

Wilson was supposed to be the next great franchise quarterback for the Broncos when they acquired him prior to last season.
</item 9>

<item 10>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Even if you take out the Bears game the Chiefs have yielded a 56.8% catch rate and 2.93 YAC/reception with a 10.9 receiving average to the Lions, Jaguars and
Jets. Drill down even further and they're great against outside receivers like Addison in terms of catch rate (45.8%) and YAC/reception (2.86), but they have
allowed 15.0 yards per catch specifically to outside receivers. It's the only saving grace Addison has.

Start 'em 10.0-7.00 6.99 - 5.01 5.00 - 0 Sit 'em

Start Him (Lineup Decisions) Projections powered by Sportsline Garrett Wilson WR NYJ N.Y. Jets • #17

Age: 23 • Experience: 2 yrs.
</item 10>

<item 11>
NFL awards odds: Six longshots bettors should consider for MVP, OPOY, DPOY and more (Sporting News, 2023-12-05T20:45:25+00:00)
1 seed in the conference.

Compared to the 49ers, Cowboys and Eagles, Goff and the Lions may have the easiest schedule to finish the season.

But bettors should also pay attention to C.J. Stroud. He leads the league in passing yards, is one of four quarterbacks eho have started the whole season with a
passer rating over 100, and his touchdown to interception ratio is the best in the NFL (4 to 1)

As for the value of his play, Stroud has taken one of the worst teams in the NFL (11 total wins the last three seasons) and turned it into a playoff contender
and potential division champion.

Offensive Player of the Year

Current favorite: Tyreek Hill

Longshot: CeeDee Lamb

There's a good reason why Tyreek Hill is such a heavy favorite to win OPOY. The Dolphins wide receiver is on track to become the first player with 2,000-plus
receiving yards in a single season.
</item 11>

<item 12>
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
</item 12>

<item 13>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
Nobody has really emerged in the AFC to unseat these teams at the top.”

• Miami Dolphins: Has Tua Tagovailoa proven he’s built to last?

What I think: It was tough watching Tagovailoa last season without worrying for his physical well-being. I’ve never felt that way watching him so far this
season, and will feel even better if he plays a full game against Philadelphia in Week 7. New England, Kansas City, the Jets (twice), Washington, Tennessee,
Dallas, Baltimore and Buffalo will all get their shots at Tagovailoa. I’m cautiously optimistic, but think there will be games when defense muddy the picture
sufficiently to create turnovers.

Exec comment: “Interesting team. They put up 70 on Denver and should have put up 70 on the Giants. No one can keep up with that kind of firepower. But they also
haven’t really beaten anyone. They were down 14 points to Carolina.
</item 13>

<item 14>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
What do the Giants’ and Vikings’ ownerships think?

“The best first year can be that 7-10 season where you show some promise,” a veteran coach with experience on a half-dozen teams said. “The Giants won a bunch
of games early, people were heaping praise on the head coach, people get the expectation of what the quarterback can be. But oftentimes, you know different
internally because you know the house you are living in. You are inside the walls every single day and you know where the roof leaks, where the foundation is
cracked.”

Buffalo managed such a situation well. The Bills surprisingly reached the playoffs in their first season under Sean McDermott, a euphoric moment after a 17-year
playoff drought. They went 6-10 the next year, then began a steady rise behind Josh Allen and a top defense. There isn’t a Josh Allen on the Giants or Vikings.
</item 14>

<item 15>
NFL power rankings: Lions, 49ers level up; Texans jump Bengals, Bills; Jets, Patriots sink to bottom for Week 11 (Sporting News, 2023-11-13T21:54:00+00:00)
Their defense should be getting a little better to support their often explosive offense. They should feel good about a Week 11 rebound vs. the Raiders.

7. Pittsburgh Steelers 6-3 (9)

The Steelers are playing the way Mike Tomlin wants, with the running game rolling to big totals with Jaylen Warren and Najee Harris and the defense doing what
it needs, more so vs. pass than run, in key moments. You can't argue with the overachieving results.

8. Cleveland Browns 6-3 (10)

The Browns proved they can win games with defense in another way, with big plays. They also have more offensive pop when Deshaun Watson plays well and the
running game doesn't slump. Their playoff hopes look much better after their stunning comeback vs. the Ravens.

9.
</item 15>

<item 16>
Major NASCAR Snubs as Autosport Releases the Top 50 Motorsport Drivers in 2023 (Essentially Sports, 2023-12-21T23:41:30+00:00)
Autosport has revealed its annual list of the 2023’s Top 50 drivers. The renowned motorsports publishing brand has continued the tradition since 2002, and every
year, the announcement creates some suspense within the racing community. Highlighting the 50 standout performers in motorsports for the year, Autosport has
included several NASCAR drivers in the prestigious list.

America’s Favorite Video Today

William Byron leads the list of NASCAR drivers with a 12th-place ranking as Kyle Larson and 2023 Cup Series champion Ryan Blaney join him. The scarcity of
NASCAR drivers in the rankings has raised some eyebrows. With the year producing numerous cases of NASCAR drivers standing out with their consistency and skills
behind the steering wheel, let us look at some of the major exclusions from Autosport’s Top 50 Drivers of 2023.

1. Chris Buescher

ADVERTISEMENT Article continues below this ad

RFK Racing found a fresh breath of motivation this year.
</item 16>

<item 17>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Sure, even including the Vikings. Doesn't mean it's not a good look.

NOT SURPRISINGLY: Sanders has two runs of 12-plus yards through four games -- and neither went more than 15 yards. It's not all on him -- the offensive line for
the Panthers barely gave him any daylight last week (and for much of the year) and defenses aren't yet scared of getting beat by Bryce Young's arm.

LIONS: Are a tough matchup, giving up 2.9 yards per rush to running backs on the season. That ranks top-three, as does their yards before contact allowed (0.49)
and runs of 10-plus yards allowed (three). Forgive them for the 2.38 yards after contact per rush allowed -- that's only fifth-best in the league. Only Kenneth
Walker, on the strength of two touchdowns, has had more than five non-PPR and nine PPR points against these Lions.
</item 17>

<item 18>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
Receiving Yards Through Six NFL Games Rk Player Season Yds 1 Don Hutson 1942 819 2 Tyreek Hill 2023 812 3 Wes Welker 2011 785 4 Elroy Hirsch 1951 766 5 Santana
Moss 2005 743 6 DeAndre Hopkins 2015 726 7 Raymond Berry 1960 725 8 Jerry Rice 1986 723 9 Bob Boyd 1954 718 10 Bobby Mitchell 1962 714

• Jared Goff is enjoying the second-best start to a season for his career from a statistical standpoint, behind only his 2018 Super Bowl season with the Rams.
With the Lions at 5-1 and Goff heading toward a likely contract extension, could another team come after his injured backup, former University of Tennessee
quarterback Hendon Hooker?
</item 18>

<item 19>
NASCAR offseason news roundup: Short track testing in Phoenix, new spotters for stars, more moves for 2024 (CBSSports.com, 2023-12-07T20:15:30+00:00)
"I think the cars can be quieter just to help the fan experience."

Notable crew changes

Not one, but two of the biggest stars in NASCAR will have new eyes in the sky in 2024, as the spotters for both Chase Elliott and Ryan Blaney announced they
will be stepping down. Eddie D'Hondt announced Saturday he would not return as Elliott's spotter next season, followed Monday by Josh Williams announcing he
would step down as Blaney's spotter.

According to Bob Pockrass of Fox Sports, former NASCAR Xfinity Series driver Tim Fedewa, the longtime spotter for Kevin Harvick, will take over as the spotter
for Blaney next season. A possible landing spot for Williams exists at Spire Motorsports, as Williams has previously spotted for Zane Smith in the Craftsman
Truck Series.

Spire Motorsports announced a number of personnel moves this week, hiring Stephen Doran as the crew chief for Smith's No.
</item 19>

<item 20>
Fantasy Football RB Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:07:00+00:00)
Texans), and we think they will be rewarded for their patience. Houston has surrendered 111.8 scrimmage yards per game to RBs this season, and DeMeco Ryans'
unit has also allowed 14 total rushing TDs on the year. We like Hall's upside even more than we like stud dual-purpose backs Alvin Kamara (vs. Panthers) and
Saquon Barkley (vs. Packers), but just barely. Kamara and Barkley both have strong matchups, with Carolina and Green Bay both sitting in the bottom 10 in the
NFL in standard fantasy points allowed to RBs.

WEEK 14 FANTASY ADVICE:

Sleepers | Busts | Projections | Start-sit

Who are the best fantasy RB sleepers, waiver pickups in Week 14?
</item 20>

<item 21>
Major NASCAR Snubs as Autosport Releases the Top 50 Motorsport Drivers in 2023 (Essentially Sports, 2023-12-21T23:41:30+00:00)
USA Today via Reuters Jul 30, 2023; Richmond, Virginia, USA; NASCAR Cup Series driver Chris Buescher (17) celebrates in Victory Lane after winning the Cook Out
400 at Richmond Raceway. Mandatory Credit: Amber Searls-USA TODAY Sports

Overall, he has been one of the season’s standout performers and displayed incredible grit and consistency throughout the year. His performances in 2023 make a
strong case for a place in the best 50 drivers of the year.

2. Denny Hamlin

Finding a fan of Denny Hamlin in the NASCAR fandom is a tough task. Continuously surrounded by controversy, Joe Gibbs Racing‘s #11 Toyota Camry driver has been
subject to a lot of criticism. However, his ability as a race car driver has never been in doubt. As the season entered its decisive phase of the playoffs, it
seemed like 2023 would be the year Hamlin’s championship drought finally ended.
</item 21>

<item 22>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
On the season he's been a full yard worse on outside runs and about the same on inside runs, so perhaps he and the Texans are improving on those edge plays.

FALCONS: Have run hot and cold against the run but they've ultimately been good by virtue of their 3.8 rushing average and zero rushing touchdowns allowed to
running backs this season. They gave up just three runs of 10-plus yards to RBs in their past three games (all against Jahmyr Gibbs, none to Travis Etienne or
A.J. Dillon). They've also held backs to 2.7 yards per carry on edge runs while yielding 4.3 yards on carries between the tackles.

FALCONS: Have not allowed more than 8 non-PPR/11 PPR points to any running back so far this season.
</item 22>

<item 23>
Hottest seat on each NFC team: Buns burning for these four head coaches (Yardbarker, 2023-11-30T22:29:33+00:00)
GREEN BAY PACKERS | Wide receiver Christian Watson: The popular choice to emerge as the team's No. 1 wideout, he has underachieved in his second season,
outshined by fellow 2022 draftee Romeo Doubs (seven TDs) and rookie Jayden Reed (five TDs). Watson had his best game in Week 12 (five receptions, 94 yards, one
TD), but was nearly invisible before that, recording 16 catches (257 yards) and two TDs over seven games.

MINNESOTA VIKINGS | Running back Alexander Mattison: He has floundered in his first season as the starter, producing zero rushing TDs on a career-best 13.2
attempts a game and ranking 22nd among qualified backs in yards per carry (3.8). He's still getting more snaps than second-year RB Ty Chandler, but the Vikings
will likely look for a replacement this offseason if Mattison doesn't show more.
</item 23>

<item 24>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
FILM ON PITTS: There's no change in his explosiveness whatsoever. He's running at a slower-than-expected pace, but the Jaguars still paid him plenty of
attention defensively, creating a double-whammy that left him without many targets. His longest opportunity was a deep ball from Desmond Ridder that was
well-placed and perfectly leapt for by Pitts, but he couldn't secure it to the ground, nor was he separated from cornerback Tyson Campbell at all. Pitts was
best on shorter routes against zone coverage.

ARTHUR SMITH: Said this week that Pitts isn't at 100%, adding " there are certain things, you see him, and he's doing really well right now and there are
certain things that he can't [do well]. It's been a journey back. He's going to get there."
</item 24>

<item 25>
MVPs for all 16 AFC teams at the midpoint (Yardbarker, 2023-11-09T21:51:02+00:00)
He appears fully recovered now, though, as the Bengals (5-3) have won four straight. During their win streak, Burrow has thrown for 1,133 yards, 10 touchdowns
and just two interceptions.

PITTSBURGH STEELERS | Linebacker T.J. Watt: The Steelers are the first team in NFL history to be outgained by their opponents in each of their first eight games
and have a winning record (5-3). It hasn’t been pretty to watch, but Pittsburgh always makes plays when needed. The player who seems to make the most is Watt.
The 2021 NFL Defensive Player of the Year is tied for second-most sacks (9.5) in the league. He also has two forced fumbles, three fumble recoveries and one
interception. — Aaron Becker

AFC South

HOUSTON TEXANS | QB C.J. Stroud: Stroud is having one of the best statistical rookie seasons of all time.
</item 25>

<item 26>
Fantasy Football WR PPR Rankings Week 13: Who to start, best sleepers at wide receiver (Sporting News, 2023-11-29T20:27:00+00:00)
Geno Smith's struggles complicate their fantasy prospects, as well.

What are the biggest WR injuries in Week 13?

Entering Week 12, Tee Higgins (hamstring), Noah Brown (knee), Treylon Burks (concussion), and Kadarius Toney (ankle, hip) all failed to suit up due to nagging
injuries. For now, we've placed Higgins and Brown in our Week 13 list and omitted Burks and Toney. We'll also be eyeing the Chargers' Josh Palmer (knee), who's
eligible to come off the IR this week but probably won't suit up against New England.

Last week, the most notable WRs to exit their respective games with injuries include Chris Olave (concussion), Amari Cooper (ribs), Demario Douglas
(concussion), and Rashid Shaheed (thigh). We've left all four WRs out of our initial Week 13 list but will closely monitor their teams' injury reports to gauge
their playing prospects.
</item 26>

<item 27>
2023 NFL Week 11 injury roundup: Rams WR Cooper Kupp, Seahawks RB Kenneth Walker III among stars to exit (CBSSports.com, 2023-11-19T23:51:49+00:00)
Smith did return, however, for the final drive of the game in the losing effort. Head coach Pete Carroll said that Smith will "make it back." When asked if that
means for Thursday's matchup against San Francisco, the coach said, "I would think so."

Sam Howell (Commanders) received medical attention on the sidelines after enduring several hard hits to the upper body on a touchdown run against the Giants. He
was quickly cleared of a potential concussion, however, and remained in the game. Veteran journeyman Jacoby Brissett is Washington's backup.

RB

Aaron Jones (Packers) suited up against the Chargers despite a lingering hamstring issue, only to manage just five carries before suffering a knee injury. The
former Pro Bowler needed help to leave the field and was then carted to the locker room, replaced by A.J. Dillon.
</item 27>

<item 28>
NFL roundup: Pats hit new low as Lions reach 9-3 for first time since 1962 (The Guardian, 2023-12-03T22:11:26+00:00)
The AFC East-leading Dolphins are 9-3 for the first time since 2001. Tua Tagovailoa was turnover-free after giving the ball away four times over the past two
games. De’Von Achane ran for two touchdowns in his return after missing five of the past six with a knee injury. The Commanders have lost four in a row.
Washington’s Sam Howell threw a pick-six for a third consecutive game.

Atlanta Falcons 13-8 New York Jets

Desmond Ridder threw a 20-yard touchdown pass to MyCole Pruitt and the Atlanta Falcons took over sole possession of first place in the NFC South by slogging
their way to an ugly victory over the punchless New York Jets.

The Falcons (6-6) have back-to-back wins for the first time since opening the season with victories over Carolina and Green Bay. Atlanta entered tied atop the
division with New Orleans, who lost to Detroit.
</item 28>

<item 29>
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
</item 29>

<item 30>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
UNCATCHABLE: Of the 43 targets Garrett Wilson has seen from Zach Wilson, 14 of them (33%) have been uncatchable.

EAGLES: Have let up a slew of receiving numbers by virtue of seeing so many passes thrown against them (27.4 targets per game just to wide receivers). So
naturally they rank in the bottom five in catches allowed, YAC allowed and touchdowns allowed. But on per-target metrics they're doing all right. A 60.6%
completion rate allowed is 10th-best, 11.4 yards per catch allowed is seventh-best and 4.06 YAC/reception is on par with the league average.

PASS RUSH: As overworked as the Eagles secondary has been, their pass rush has been solid. Against soft O-lines in Washington and L.A., the Eagles have put
pressure on at a rate of 37.6% and have blitzed 33.3% of snaps.
</item 30>

<item 31>
Fantasy Football Week 16 Wide Receiver Preview: Waiver adds, DFS plays, and more (CBSSports.com, 2023-12-19T20:51:32+00:00)
Projected stats for all starting quarterbacks are available at Sportsline.
</item 31>

<item 32>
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
</item 32>

<item 33>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Maybe the Patriots will turn to another running back in hopes of finding anything that can help take pressure off of their depleted passing game. I can't
recommend Stevenson as a start until we see proof of him playing well -- a favorable road matchup alone isn't enough. I'd rather start Jerome Ford, Zack Moss
and D'Onta Foreman.

LAST WEEK: Was the first time Stevenson did not have 16 or more touches in a game. He had eight carries and no receptions. He also played a season-low 50% of
the snaps but did handle 10 of 16 snaps on third/fourth downs. Stevenson started and played the first two series, then Elliott started off the next two series,
but they rotated in and out for each other the whole game. Elliott continued to be the Patriots RB of choice in the two-minute offense to end the first half.

STEVENSON: Nothing has changed in terms of his efficiency.
</item 33>

<item 34>
NFL DFS picks Week 15: Best sleepers, value players for FanDuel, DraftKings, SuperDraft lineups (Sporting News, 2023-12-13T20:32:00+00:00)
This year, we're also incorporating SuperDraft into our weekly DFS column. For those unfamiliar, SuperDraft's DFS scoring involves point multipliers as opposed
to traditional salary-capped or tiered contests. A winning lineup will likely feature a strong mix of stud fantasy contributors with 1x-1.6x boosts, as well as
matchup-based sleepers with larger multipliers. Each player is assigned a scoring multiplier based on their value as determined by SuperDraft. So, the sleepers
who carry lower salaries in DK/FD have higher boosts on SD. The best part: SuperDraft users can roster any player with no restrictions.

MORE SUPERDRAFT DFS: How to play SuperDraft

Now, to our picks. Below we will reveal our Week 15 DFS sleepers and values at each position. Good luck, have fun, and enjoy what will undoubtedly be another
wild week!

All player values are from DraftKings, FanDuel, and SuperDraft.
</item 34>

<item 35>
NFL DFS picks Week 15: Best sleepers, value players for FanDuel, DraftKings, SuperDraft lineups (Sporting News, 2023-12-13T20:32:00+00:00)
Antonio Gibson, Commanders at Rams (DK: $5,200 | FD: $5,600 | SD: 1.4x)

Aaron Donald and friends will be attacking the pocket early and often in pursuit of Sam Howell, who has been sacked 10 more times than any other QB. Dump-offs
and screens will be plentiful for Gibson, who comes at a major discount, at least in PPR formats.

More solid Week 15 RB values: Ezekiel Elliott, Patriots vs. Chiefs (DK: $5,800 | FD: $6,500 | SD: 1.35x); Jerick McKinnon, Chiefs at Patriots (DK: $5,100 | FD:
$5,500 | SD: 1.45x); Jordan Mason, 49ers at Cardinals (DK: $4,600 | FD: $4,200 | SD: 1.6x); Tyler Allgeier, Falcons at Panthers (DK: $4,
</item 35>

<item 36>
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
</item 36>

<item 37>
NASCAR offseason news roundup: Short track testing in Phoenix, new spotters for stars, more moves for 2024 (CBSSports.com, 2023-12-07T20:15:30+00:00)
71 Chevrolet and Luke Lambert as the crew chief of the No. 77 for Carson Hocevar. Doran joins Spire from Stewart-Haas Racing, where he was an engineer on the
No. 4 team, while Lambert moves to Spire after being crew chief of the No. 42 at Legacy Motor Club in 2023.

In addition, Spire has also hired Doug Duchardt, whose career in racing has included stints at General Motors and Chip Ganassi Racing, as its new team
president.

Drivers on the move



Unbeknownst to most at last Sunday's Washington Commanders game, many in NASCAR became aware of a part of Joe Gibbs Racing's 2024 plans in the Xfinity Series
and the apparent hiring of a Cup veteran.
</item 37>

<item 38>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Only Joshua Dobbs, who ran for 55 yards, has scored double-digit Fantasy points against the Niners (18 points). Not that the Cowboys have been tested much --
Daniel Jones, Zach Wilson and the Patriots QBs are the other guys they've man-handled.

O-LINE: San Francisco has allowed a pass rush pressure on 36.4% of their snaps, which sounds like a lot but it's just a shade worse than league average. That
number is weighted by the Giants' decision to blitz on 84.6% of Purdy's dropbacks in Week 2, creating an inflated pass rush pressure rate. Despite the Giants'
efforts, Purdy still threw for 310 yards and two touchdowns in a game he didn't have Brandon Aiyuk in.

COWBOYS: Have become one of the most aggressive defenses in the league, ranking third from the bottom in zone coverage snaps.
</item 38>

<item 39>
Why is Brock Purdy called Mr. Irrelevant? Story behind 49ers QB's nickname explained (Sportskeeda, 2023-10-10T22:30:20+00:00)
No quarterback has done better than Brock Purdy in his Draft class.

Expand Tweet

Grading the QBs in Brock Purdy's draft class

Now that we've listed the QBs selected ahead of Brock Purdy in his Draft class, it's high time we grade them. We'll start from the top.

1. Kenny Pickett, Pittsburgh Steelers, Pick 20 - B

Pickett is the starting quarterback for the Pittsburgh Steelers, and he has done a decent job in Pittsburgh. The University of Pittsburgh alum is a home-grown
talent, and the fans are behind him. While he hasn't done anything special in the NFL just yet, he's one of just four QBs in the 2022 class that is currently an
undisputed starter in the NFL.

2. Desmond Ridder, Atlanta Falcons, Pick 74 - C

Ridder earned the starting quarterback job for the Falcons ahead of the 2023 NFL season.
</item 39>

<item 40>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
As we trot into Turkey Day week, only three more regular-season weeks remain until the fantasy football playoffs. Every decision — from the tough starts to the
difficult sits; the savvy waiver adds to the costly drops — can ultimately decide whether your team is a contender or a pretender. Our Week 12 fantasy RB
rankings for standard leagues will help guide you to the right moves and hopefully land you a big "W" for which to be thankful.

Trade deadlines have passed in most leagues, so the majority of fantasy owners must soldier on toward the home stretch with the main core they have built to
this point. On a positive note, we have no byes to worry about this — just plenty of short turnarounds, some potential weather concerns, and of course, the
dreaded injury bug. Fortunately for us, we have been ahead of the curve with sleepers and breakouts all season, so we're more prepared to weather any storm than
the average fantasy Joe.
</item 40>

<item 41>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
THREE WEEKS IN A ROW: With seven or fewer targets, Goedert has failed to get even 50 yards receiving. His target volume dipped from seven in Weeks 2 and 3 to
four in Week 4. Goedert had the same amount of targets as D'Andre Swift.

NICK SIRIANNI: The Eagles coach again said "[w]e need to get him the football," citing that plays designed for him wound up going to other Eagles because of how
defenses played Goedert.

FILM: If there's something teams are doing to take away Goedert, I didn't see it on any of his nine third-down routes last week. Goedert still looked sluggish
in his movements and didn't run a ton of deeper routes, though there were a couple where he did get open but Jalen Hurts had better opportunities elsewhere.
</item 41>

<item 42>
Patriots vs. Steelers FanDuel Picks: NFL DFS lineup advice for Week 14 TNF single-game tournaments (Sporting News, 2023-12-07T21:26:00+00:00)
Expect the RB to be fed a ton. Whether that results in a touchdown remains to be seen, but if anyone is scoring a TD on the Pats roster Thursday night, it's
Elliott.

FLEX RB Najee Harris, Steelers ($14,000). Much like the Patriots, this Steelers offense will want to establish the ground game, and that starts with Harris. It
wasn't long ago that the RB was the subject of major criticism for looking slow and ineffective, but that narrative has flipped in a big way. With an average of
15 carries per game in the past five, we can expect at least that and maybe more from a Pittsburgh team that is starting Mitch Trubisky on Thursday night. As an
added bonus, Harris is also the preferred goal-line back, scoring in three of those games. The Patriots' defense doesn't give up much, making Harris our best
bet for success in an old-fashioned defensive struggle between two of the worst offenses the NFL has to offer.
</item 42>

<item 43>
Fantasy Injury Updates Week 10: News on Justin Jefferson, Ja'Marr Chase, T.J. Hockenson & Curtis Samuel (Sporting News, 2023-11-11T21:17:00+00:00)
If he's out, Boyd is a must-start, and you can try one of Cincinnati's secondary receivers in deep leagues.

WEEK 10 STANDARD RANKINGS:

QBs | RBs | WRs | TEs | D/STs | Kickers

Is T.J. Hockenson playing Week 10?

UPDATE: NFL Network's Ian Rapoport reported Sunday morning that Hockenson is expected to play against New Orleans.

UPDATE 2: Hockenson is officially ACTIVE.

Hockenson (ribs) is listed as "questionable" for Week 10, but he's already said he plans to play on Sunday. The tight end has dealt with his fair share of
injury woes this season, however, he's yet to miss a game.
</item 43>

<item 44>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
O-LINE: It's possible that injuries that go as far back as to Week 2 along with some declining play from Tyler Biadasz and Terence Steele could be contributing
factors for Prescott's low ADOT. He doesn't want to get hit, so he's getting the ball out as fast as he can. Even against the 49ers he sped up his motion and
overshot those targets. He's just not as comfortable and the offense isn't adjusting well enough.

CHARGERS: Traditionally play a good amount of zone coverage but have changed it up more often this season and used more man-to-man, including versus Miami in
Week 1. But despite some headliners in the front seven and 16 sacks in their past three games, the Chargers rank fourth-worst in pass rush pressure rate at
29.5% this season. They also blitz at about the league average rate.
</item 44>

<item 45>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
He's been so consistent and the 49ers are so loaded, but this is just one of those rare matchups where there's too much downside to buy into Purdy. After
ranking him high early in the week I've moved him behind Anthony Richardson, Jordan Love and Trevor Lawrence, but still ahead of Joe Burrow, Dak Prescott and
Daniel Jones.

LAST WEEK: Purdy's been a find ever since the 49ers put him on the field but last week he executed their offense flawlessly. Seriously -- he missed on one
throw. And for the second time this season, Purdy threw a pass that was ruled a lateral for a touchdown, robbing his Fantasy managers of precious points. Of
course, it helped that he played Arizona, a defense that has taken a step back in pressuring quarterbacks.
</item 45>

<item 46>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
It's a far cry from Week 1.

MINSHEW: Clearly more of a developed downfield thrower than Anthony Richardson and has thrown at Pittman on 26.4% of his routes run including four red-zone
targets and an end-zone target. Even last week when Minshew played less than a half Pittman saw a target once every five routes he ran with Minshew.

JAGUARS: Rank fifth with a 77.7% zone coverage rate, and they've consistently played a lot of zone in every game. They were also busted up by outside receivers
(over 17.0 yards per catch) last week against Buffalo and two weeks ago against the Texans. Pittman tends to play outside more than in the slot. Finally, an
outside receiver has scored at least once against the Jags in every game this season, including Pittman back in Week 1.
</item 46>

<item 47>
He’s Hockey’s Brightest Young Star. This Is What Makes His Shot So Special. (The New York Times, 2023-11-17T21:47:19+00:00)
“My name’s Connor,” said the other, standing shorter and extending his.

“All right, well we’re just going to go out and I’m going to do an evaluation on you and do some shooting and have some fun, and I’ll make suggestions but I’m
not here to change anything,” Turk said, giving the two boys his usual spiel and thinking nothing of it.

That evaluation is what he calls an “NHL protocol observation assessment,” which runs new clients through specific drills that allow him to visualize their
shooting actions from a technical standpoint (he calls each player’s shot “like a fingerprint”).

That starts with Turk throwing some pucks down in the slot and simply asking them to shoot them stationary so he can watch their body formation, hip and
shoulder positions, spine angles and puck preparation and positioning, paying particular attention to where the puck starts in their stance versus where it
finishes.

Advertisement

On that day, Nate (Danielson, the Red Wings’ 2023 No.
</item 47>

<item 48>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
PITTMAN: Tends to do better against zone coverage than man, though he was much better last year than this year. This year he's actually been about even in catch
rate and yards per catch against man and zone coverage but does have a higher explosive play rate against zone (9.7% compared to 6.7% against man). That tracks
back to last year, by the way -- his explosive play rate was nearly twice as high against zone than man.

Start 'em 10.0-7.00 6.99 - 5.01 5.00 - 0 Sit 'em

Flex Starter In PPR (Lineup Decisions) Projections powered by Sportsline Nico Collins WR HOU Houston • #12

Age: 24 • Experience: 3 yrs.
</item 48>

<item 49>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
However, even a moderate MCL sprain could mean a multi-week absence for the injury-prone veteran back, especially in a lost season for the 4-6 Pack. Rookie
Emanuel Wilson also hurt his shoulder in Week 11, so AJ Dillon could be getting the keys to Green Bay's backfield castle (although it's more of an oversized
shack, at this point).

Dolphins rookie De'Von Achane, who looked like the runaway Offensive Rookie of the Year earlier this season, looked to have aggravated his MCL injury upon his
Week 11 return against the Raiders. Achane has a chance to return for Miami's Week 12 tilt with the Jets on Friday, but we wouldn't be surprised if the 7-3
'Fins play it safe and keep him out until he's back to 100 percent. Meanwhile, Miami placed backup Salvon Ahmed on IR with a foot injury, so Jeff Wilson Jr.
could be back in play as a handcuff stash.
</item 49>

<item 50>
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
</item 50>

<item 51>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
Three of the seven teams passed, resulting in one first down, one sack and Hurts’ interception. Of these three teams, only the Eagles lost the game.

3. The 49ers lost Sunday when their rookie kicker missed from 41 yards. Is San Francisco wise trusting a championship roster to a rookie’s foot come playoff
time?

The 49ers raised eyebrows among some when they used their second-highest pick in the 2023 draft — a third-round choice, 99th overall — for a kicker. The
selection of Michigan’s Jake Moody gave the 49ers a cost-effective successor to veteran Robbie Gould. General manager John Lynch called Moody a potentially
“foundational” player whose stock in the draft was so high, other teams were trying to trade ahead of San Francisco for a shot at him.

Who do you want lining up the potential winning kick in a Super Bowl?
</item 51>

<item 52>
NFL DFS picks Week 15: Best sleepers, value players for FanDuel, DraftKings, SuperDraft lineups (Sporting News, 2023-12-13T20:32:00+00:00)
— with each hit typically netting at least 16-22 fantasy points. Throughout the year, we've been consistently ahead of the game on breakouts like Puka Nacua,
Kyren Williams, and Tank Dell, among many others.

Take a look at our collection of hits from last week:

Pos. Player Wk. 14 Game DK Price Pts QB Baker Mayfield Buccaneers at Falcons $5,300 20.1 QB Russell Wilson Broncos at Chargers $5,800 19.5 QB Gardner Minshew
Colts at Bengals $5,400 16.1 RB Joe Mixon Bengals vs. Colts $6,100 21.5 RB Javonte Williams Broncos at Chargers $5,800 18.1 WR Garrett Wilson Jets vs. Texans
$5,500 23.1 WR Rashee Rice Chiefs vs.
</item 52>

<item 53>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
Revisiting the NBA caricature back in time, the New York Knicks became the first all-Black team in 1979. But their fans made their disapproval very apparent.
“It wasn’t so much New York attitudes, but fans around the league let you know how they felt about you as an opponent and as a Black man as well,” Knicks star
Earl Monroe told Newsday.

USA Today via Reuters May 15, 2021; San Antonio, Texas, USA; Phoenix Suns forward Torrey Craig (12) and San Antonio Spurs forward Keldon Johnson (3) fight for
loose ball as Suns guards Devin Booker (1) and Chris Paul (3) look on in the third quarterat AT&T Center. Mandatory Credit: Scott Wachter-USA TODAY Sports

We could list out all the scandals, fights, and controversies here, but you get the idea.
</item 53>

<item 54>
Fantasy Injury Updates Week 10: News on Justin Jefferson, Ja'Marr Chase, T.J. Hockenson & Curtis Samuel (Sporting News, 2023-11-11T21:17:00+00:00)
Chase put a scare into the fantasy community on Wednesday when he was listed as a DNP, but after logging back-to-back limited practices, there is a lot more
optimism heading into Sunday. With Tee Higgins (hamstring) already ruled out, Cincinnati will be hoping Chase can feel healthy enough to play when they host the
Texans at 1 p.m. ET on Sunday.

The Bengals, despite getting a win over the Bills last Sunday, are a beaten-down bunch. Their defense will also be without a prominent edge rusher, Sam Hubbard,
complicating matters for a team hoping to stack wins as they compete for an AFC North crown. On the bright side, Joe Burrow appears to be finally healthy and
should have no problems targeting Tyler Boyd, Trenton Irwin, and Andrei Iosivas in the passing game. If Chase does end up suiting up, fantasy owners should
enjoy an even larger workload than the receiver already had.
</item 54>

<item 55>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
He has more upside than Jerry Jeudy, Jahan Dotson and Tutu Atwell but I'd rather take a shot on Drake London, Terry McLaurin or Chris Godwin.

LAST WEEK: Over 19 snaps without Justin Jefferson last week, Osborn ran 18 routes and caught both of his two targets for 30 total yards. The receiving average
was delightful, but the small-sample target share (12.5%) was saddening. What's funny is that Osborn's target share was much higher when Jefferson was playing
(23.3%) but his receiving average tanked (6.3).

FILM: Osborn didn't beat coverage with his speed last week and his burst and agility were just OK. His 22-yard catch came on a Kirk Cousins scramble where he
waited in a spot and Cousins hit him, then Osborn ran inside instead of outside where he might have been able to score.
</item 55>

<item 56>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
I'd rather start both Colts RBs, Javonte Williams and Chuba Hubbard if Miles Sanders is out.

LAST WEEK: After James Conner left with an injury, Demercado played 100% of the Cardinals snaps. They could have used veteran RB Corey Clement to help him out
but kept him on special-teams duty. And Demercado actually played fairly well, flashing solid speed and physicality on his runs with some patience blended in.
He's not as big as Conner but he played kind of like him.

THIS WEEK: Arizona released a depth chart with second-year back Keaontay Ingram as the first stringer. It is expected that Ingram will work with Demercado in
the Cardinals backfield this week.

INGRAM: Through 15 regular-season games over two years, Ingram has averaged 1.9 rush yards per carry. His career-long run is 13 yards.
</item 56>

<item 57>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
STEVENSON: Nothing has changed in terms of his efficiency. We can blame the offensive line to some degree but Stevenson has averaged 0.97 yards before contact
per rush this season. That ranks 30th out of 41 qualifying running backs. And if you think that's bad then consider his yards after contact per rush average of
1.79, which is dead last among those same 41 qualifiers.

EXPLOSIVE RUNS: Stevenson has one (1) explosive carry of 12 or more yards. It was against Miami. It went 12 yards. This is a big change from 2022 when he had 21
explosive runs and an explosive run rate of 10%, which was eighth-best.

RECEIVING: Is averaging 3.6 targets per game and catching 67% of them but is getting just 7.3 yards per catch and has one (1) explosive catch of 16 or more
yards.
</item 57>

<item 58>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
(Top photo: Dustin Satloff / Getty Images)

The Football 100, the definitive ranking of the NFL’s best 100 players of all time, goes on sale this fall. Pre-order it here.
</item 58>

<item 59>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
He's still a decent start ahead of Najee Harris, Khalil Herbert and Jahmyr Gibbs but I'd rather chance my lineup with someone who has upside like Jaleel
McLaughlin (if Javonte Williams sits out) or Alexander Mattison.

FILM: The numbers don't quite match the talent -- Stevenson is a capable runner with great vision, balance and power to go with good speed. He struggled on
lateral runs last week and his line failed him plenty on north-south runs. Game script kept him from finding a lot of work last week (one fourth-quarter touch).

THIS SEASON: Stevenson has at least 16 touches in every game, which is good. Unfortunately he has yet to total 100 yards and has been under 70 yards three
times, which is definitely the opposite of good.
</item 59>

<item 60>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
Especially when you face a defensive coordinator who says, ‘You show me you can beat me throwing the ball outside the numbers — best of luck, and to do that,
you are going to have to take a five-step drop and I’m going to have Myles Garrett chasing you every play.'”

Advertisement

• Kansas City Chiefs: Is the explosive passing game gone for good?

What I think: The Chiefs have never scored less per game on offense through six games or a full season since Patrick Mahomes became their quarterback. They have
also never enjoyed larger average point differentials (9.8 per game), because their defense is so much better. I think the pass offense will become slightly
more explosive as Mahomes gets reps with his receivers, but I’m not expecting a huge shift.

The Chiefs are averaging 9.5 plays per touchdown drive when starting at least 70 yards from the opponent’s goal line, per TruMedia.
</item 60>

<item 61>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
The Pats have surrendered 116 scrimmage yards per game and nine total TDs to RBs this season, so we like Barkley to pick up where he left off this Sunday (drive
up that free-agency value, 'Quon!).

You don't see running mates cracking the top five very often, but we had to make the exception for David Montgomery and Jahmyr Gibbs (vs. Packers). Entering
Week 11, Green Bay had surrendered nearly 140 all-purpose yards per game to RBs. Between Detroit's o-line, the Lions' high-flying offensive attack, and the
ruthless 1-2 punch DMont and Gibbs have been this season, the feast could be on very early for Dan Campbell's guys.

Take a collective sigh of relief, Tony Pollard (vs. Commanders) owners! TP looked solid against Carolina last week, averaging 5.1 yards per carry and finally
getting into the end zone for the first time since Week 1.
</item 61>

<item 62>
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
</item 62>

<item 63>
Are NBA Christmas Day Games a Better Tradition Than NFL Thanksgiving Day Games? (Essentially Sports, 2023-12-25T21:27:33+00:00)
Are the NFL’s new decisions threatening the NBA’s Christmas Day dominance?

The enduring success and importance of Christmas Day games suggest that this 77-year-old tradition will continue for the foreseeable future. However, the NFL’s
recent decisions could threaten the NBA’s stronghold on Christmas. Traditionally, the NFL has avoided Christmas Day games that fall outside of their
broadcasting window. However, last year the NFL averaged 22.1 million viewers on Christmas Day games, and 2023 could be even bigger.

via Reuters REUTERS/Kai Pfaffenbach |

The NFL has lined up a mouth-watering slate for Christmas. Superstars like Patrick Mahomes, Brock Purdy and Jalen Hurts are all set to take the field on
Christmas. According to some estimations, the NFL’s total viewership during the festive period could outperform that of the NBA by almost 75 million viewers.
This creates a huge dilemma for the NBA, as traditionally they have maintained a firm grip on Christmas.
</item 63>

<item 64>
Why is Brock Purdy called Mr. Irrelevant? Story behind 49ers QB's nickname explained (Sportskeeda, 2023-10-10T22:30:20+00:00)
Deebo Samuel or Odell Beckham Jr.? Check out our experts' Start/Sit projections for Week 16

NFL Predictions 2023-24 × Game Rules Prizes How to Play Join our free-to-play NFL prediction game & stand a chance to win incredible prizes Login is mandatory
to be eligible for prizes Terms & Conditions For more information, check out our For Top 10 on the Leaderboard How to claim prize + - Only Top 10 ranked winners
in the Leaderboard are eligible for rewards 1. Winners will have to update their phone number and email ID on their profile page before 1st April 2024. Not
doing so, will make them ineligible for prizes. 2. Sportskeeda's team will contact the winners (from email-id: [email protected] ) on their updated email ID
after 1st April. Please note that next set of instructions will be sent to the updated Email IDs only. Steps to Update Profile Details 1.
</item 64>

<item 65>
NASCAR offseason news roundup: Short track testing in Phoenix, new spotters for stars, more moves for 2024 (CBSSports.com, 2023-12-07T20:15:30+00:00)
After running the car full-time in 2023, it was announced Thursday that A.J. Allmendinger would go back to full-time Xfinity Series racing for Kaulig in 2024,
though he will continue to run a partial Cup schedule.

The assumption of many had been that the No. 16 would be taken over by Ty Dillon, but that assumption may have been premature. Weaver shared in a recent thread
on X that information suggesting Dillon had been hired to drive the No. 16 was "incorrect," casting ambiguity on both who will join Daniel Hemric at Kaulig next
season as well as the exact plans of Dillon, who has bounced from team to team since Germain Racing shut down following the 2020 season.

Nuts and Bolts
</item 65>

<item 66>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
With Pickett nursing an ankle injury we could see the Steelers run the ball aplenty.

STARTS: Najee Harris, Kyler Murray, Trey McBride, Marquise Brown, Pat Freiermuth, Diontae Johnson (PPR flex), Jaylen Warren (PPR only), Steelers DST

Najee Harris, Kyler Murray, Trey McBride, Marquise Brown, Pat Freiermuth, Diontae Johnson (PPR flex), Jaylen Warren (PPR only), Steelers DST SITS: Kenny
Pickett, James Conner, Rondale Moore, Cardinals DST

Kenny Pickett, James Conner, Rondale Moore, Cardinals DST SLEEPERS: Greg Dortch (PPR only), George Pickens

Sit Him (Lineup Decisions) Projections powered by Sportsline James Conner RB ARI Arizona • #6

Age: 28 • Experience: 7 yrs.
</item 66>

<item 67>
Travis Kelce admits the NFL is overdoing it with their Taylor Swift coverage (The Independent - Life and Style, 2023-10-04T19:58:00+00:00)
“The Taylor Swift and Travis Kelce news has been a pop cultural moment we’ve leaned into in real time, as it’s an intersection of sport and entertainment, and
we’ve seen an incredible amount of positivity around the sport.”

“The vast majority of our content has remained focused on the game, our players and variety of other initiatives, including our Toy Story Funday Football
alt-cast, the international games and more,” they continued.
</item 67>

<item 68>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
He got open on a handful of third-down plays when he didn't get a target last week.

TANNEHILL: Is the top problem Hopkins has right now. Hopkins' 38-yard deep-ball catch last week could have been as many as 50 yards if Tannehill hit him in
stride, and the gimmick-play touchdown would have obviously been a massive point-getter had Tannehill been slightly more on-target there. There was even a
target into the end zone that was a miscommunication between Hopkins and Tannehill. On the season Tannehill has a 13% off-target rate but over the past two
games that number has ballooned to 18%, which is ... yikes.

TITANS: The second problem Hopkins has right now is a Titans offense that's stayed true to their run-first preference -- at least when they win.
</item 68>

<item 69>
MVPs for all 16 AFC teams at the midpoint (Yardbarker, 2023-11-09T21:51:02+00:00)
JACKSONVILLE JAGUARS | RB Travis Etienne: QB Trevor Lawrence hasn’t quite taken the step forward everyone thought he would, but fortunately for the Jags,
Etienne is emerging as one of the top RBs in the league. He has rushed for multiple touchdowns in three of his past four games and scored a touchdown in five of
the team’s six wins. Etienne ranks third the NFL in rushing touchdowns (seven) and sixth in rushing yards (583).

TENNESSEE TITANS | DT Jeffery Simmons: There haven’t been too many bright spots for the Titans, but Simmons continues to be a wrecking ball on the defensive
line. He leads the team in tackles for loss (six) and ranks second in sacks (4.5). If not for Simmons, Tennessee’s defense would rank a heck of a lot lower than
20th in yards allowed per game (337.8). — Michael Gallagher
</item 69>

<item 70>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
And truthfully, the only quarters they've actually played heavy zone have been at the end of blowout wins over the Giants and Jets. If they keep that up they'd
look completely different than in their playoff meeting against Purdy in January when they played heavy zone for nearly 86% of their snaps.

PURDY: Has been sensational against both man and zone coverages this season. His completion rate and yards per attempt are noticeably higher against zone, but
four of his five passing touchdowns have come versus man coverage. However, Purdy's been at his worst when pressured (like most quarterbacks), completing 48.6%
of his throws for 5.6 yards per attempt with a gaudy 18.9% off-target rate.

LAST YEAR IN THE PLAYOFFS: The Cowboys pressured Purdy on 48.5% of his drop backs despite blitzing just 21.2% of the time.
</item 70>

<item 71>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
I'd rather start Breece Hall, Rhamondre Stevenson, Dameon Pierce and Jaleel McLaughlin (if Javonte Williams sits out).

LAST WEEK: Harris had his first game with over 100 total yards against the Texans and averaged 5.1 yards per rush, just shy of the season-high he technically
had on six carries against the 49ers in Week 1. A 32-yard reception helped him cross the triple-digit barrier.

HARRIS: This might shock you, but Harris is averaging 4.3 yards per run this year with a 12.2% explosive run rate. Would you believe the explosive run rate,
which reflects the frequency of his 12-plus-yard runs, is fifth-best among 44 qualifying running backs?! He's also 13th in avoided tackle rate and top-10 in
yards after contact per carry at 3.53.

TOUCHDOWNS: Harris has zero.
</item 71>

<item 72>
NFL roundup: Pats hit new low as Lions reach 9-3 for first time since 1962 (The Guardian, 2023-12-03T22:11:26+00:00)
The 49ers spent an offseason chirping at the Birds – Samuel called one Eagles cornerback “trash” – and then entered the Linc as a rare betting favorite against
a 10-win team at home.

The Eagles (10-2) suffered a scare when Hurts jogged off the field in the fourth and went straight to the locker room. He was cleared to play and returned to
action with about 10 minutes left. It was not immediately clear when Hurts was injured.

By the time last season’s NFL MVP runner-up returned, the Eagles trailed 35-13 and were on their way toward their first home loss of the season. Hurts did hit
DeVonta Smith for a two-yard TD on his return drive. He finished 26-of-45 passing for 298 yards. Purdy put the finishing touches on the win with a 46-yard TD to
Samuel.

Perhaps all that braggadocio paid off for the 49ers.
</item 72>

<item 73>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
PURDY: Has hit at least 20 Fantasy points in 8 of his 9 regular-season starts, and it really should be 9 for 9 because of that first touchdown that was ruled a
lateral back in Week 2. If you include the two playoff games he completed, Purdy has delivered at least 20 in 9 of 11 games. And in 5 of those 9 he hit at least
23 Fantasy points including each of his past two games.

COWBOYS: Dallas' defense lost top cornerback Trevon Diggs and they're still red hot. They lead the league in pass rush pressure rate this season (55.6%) and
they're in the top-10 in blitz rate (31.9%). It's that pressure that's helped the Cowboys rank in the top-five in completion rate allowed (57.4%), passing
touchdowns allowed (two) and missed tackles on pass plays (just five, that's best in football).
</item 73>

<item 74>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
It was the first time he had a double-digit ADOT and more than six targets. He lined up wide on the majority of snaps (66.7%) and hitches were still his route
of choice but there was more diversity there than before. It's also notable Flowers did this while sharing the field with Odell Beckham and Rashod Bateman back
on the field.

TITANS: Run defense started the season strong but got smashed last week by Zack Moss and the Colts to the tune of 6.3 yards per carry and four explosive runs
(they had allowed two total headed into the game). Moss beat a stacked box on his 56-yard TD scamper. And even when Richardson wasn't on the field the Colts
averaged 4.7 yards per run against Tennessee.
</item 74>

<item 75>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
Payton is the only other coach with more than one such game over the past three-plus seasons.

The irony is rich in Denver, where Payton’s predecessor, Nathaniel Hackett, was mocked for his game management so thoroughly, the team made him hire veteran
assistant Jerry Rosburg to help him after only three games (Denver was 2-1 at that point). The Broncos under Hackett had trouble getting out of the huddle on
time.

Hackett took the hit for those issues, but when the problem recurred under Payton, the blame shifted to Wilson, the common denominator.

Advertisement

All of this is pointing toward a future in Denver that includes Payton but not Wilson. Payton’s game plans over the past two weeks were conservative enough to
suggest the coach was publicly demonstrating he does not think he can run his offense as currently configured, despite some success on the ground. These game
plans were conservative enough to signal a potential in-season quarterback change.
</item 75>

<item 76>
MVPs for all 16 AFC teams at the midpoint (Yardbarker, 2023-11-09T21:51:02+00:00)
Stroud: Stroud is having one of the best statistical rookie seasons of all time. He ranks in the top 10 in passing yards (2,270), touchdown passes (14) and
passer rating (102.9), and has only thrown one interception. The Texans (4-4) aren’t close to a .500 team without him.

INDIANAPOLIS COLTS | RB Zack Moss: With Jonathan Taylor missing the first four weeks of the season, Moss stepped up in a big way. After not playing in Week 1,
he rushed for 445 yards and scored four touchdowns over his next four games to help Indy win three of four and stay in the thick of the AFC South. Moss is
second in the NFL in rushing, 37 yards behind San Francisco's Christian McCaffrey.
</item 76>

<item 77>
Fantasy Football RB Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:07:00+00:00)
Titans

6 De'Von Achane, Dolphins vs. Titans

7 Breece Hall, Jets vs. Texans

8 Jahmyr Gibbs, Lions @ Bears

9 Alvin Kamara, Saints vs. Panthers

10 Saquon Barkley, Giants vs. Packers

11 Tony Pollard, Cowboys vs. Eagles

12 Bijan Robinson, Falcons vs. Buccaneers

13 Derrick Henry, Titans @ Dolphins

14 Kyren Williams, Rams @ Ravens

15 Josh Jacobs, Raiders vs. VIkings

16 Rachaad White, Buccaneers @ Falcons

17 Joe Mixon, Bengals vs. Colts

18 D'Andre Swift, Eagles @ Cowboys

19 Javonte Williams, Broncos @ Chargers

20 Kenneth Walker III, Seahawks @ 49ers

21 Jaylen Warren, Steelers vs. Patriots

22 Jerome Ford, Browns vs.
</item 77>

<item 78>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
New York has subsequently walked back some of their statements about a possible retool. They’re still aiming to compete in ’24 even if they’re signaling they
won’t blow away the top of the free agent market.

First-year president of baseball operations David Stearns has twice publicly said he anticipates Alonso being the Opening Day first baseman in Queens. That
won’t stop teams from trying, but an offseason deal looks decidedly unlikely.

Others of note

A’s: Seth Brown

Braves: Vaughn Grissom

Brewers: Adrian Houser, Devin Williams, Brandon Woodruff

Cardinals: Alec Burleson, Tommy Edman, Nolan Gorman, Tyler O’Neill

Giants: J.D.
</item 78>

<item 79>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
This team is relatively young. They are scrappy. The fact that they have been there before gives them a chance. I think the quarterback is growing.”

• Cincinnati Bengals: Can Joe Burrow hold up for a full season?

What I think: Burrow is looking healthier over the past two weeks. The bye week comes at a great time for Burrow to get even healthier, but check out the
schedule on the other side: San Francisco, Buffalo, Houston, Baltimore, Pittsburgh and Jacksonville. Cincy still has a second game with the Steelers, plus games
against Kansas City and Cleveland. I’m worried Burrow will wear down against these defenses.

Exec comment: “You cannot always expect Joe Burrow to create magic with a bottom-half offensive line. The line is my concern all the way.”

Advertisement

2. Are teams sometimes going too far playing to win? The Eagles come to mind after falling 20-14 to the Jets.
</item 79>

<item 80>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
Both Darrell Henderson and Royce Freeman (@ Cardinals) would be decent dart throws in a week filled with byes, but their floors in a zero-bye week seem too low
to trust them if Kyren Williams is back and at 100 percent. The matchup is juicy, but we have no idea what to expect from a touch-share perspective, so these
guys are no better than desperation, TD-dependent flexes.

Speaking of guys coming back from injury, we saw Khalil Herbert (@ Vikings) return to the field for Chicago against the Lions last week. However, his
performance left a lot to be desired. He finished with just 35 yards on 16 carries and wound up vastly overshadowed by Justin Field's 100-yard rushing effort.
Even worse, D'Onta Foreman scored the Chi's lone rushing TD on the afternoon.

I don't care what your team looks like — you shouldn't be starting Chuba Hubbard or Miles Sanders (@ Titans).
</item 80>

<item 81>
Shohei Ohtani rumors tracker: Latest news, updates on free agent's MLB future (Sporting News, 2023-11-27T21:20:11+00:00)
We have been promised very little of that, though. ESPN’s Jeff Passan reported this: “If visits between Ohtani and a team are reported publicly, it will be held
against the team.”

So, yeah. Probably won’t hear a ton, but that won’t stop the speculation. And it won’t stop us from passing along what precious few nuggets that are scattered
about.

MORE: Way-too-early MLB Power Rankings for 2024

Shohei Ohtani free agent rumors and updates

Ohtani has an 'affinity' for Boston, it seems

Date: Nov. 27

Source: Jeff Passan, ESPN

Hope everyone enjoyed the Thanksgiving holiday. Us baseball writers are pleased that Ohtani didn't decide to sign while the turkey was still warm. This isn't
exactly "breaking news" because rumors have been swirling, but it's an aside from an in-the-know reporter that just might give one fan base a little too much
hope and excitement.
</item 81>

<item 82>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
Losing Jonathan Taylor stings for the Colts but Zack Moss was unreal in his efficiency between Weeks 2 through 5 when Taylor was either out or barely played
(5.0 yards per carry is a generic example), and he's only been a little bit worse (4.4 yards per carry) since Taylor took a larger chunk of the workload
starting in Week 6. Meanwhile, Derrick Henry was back in a familiar spot of handling plenty of carries against an inferior opponent, scoring twice and tallying
76 rush yards. Anytime he's in a close game or a Titans win, he tends to do well. The Colts rank in the bottom-five in Fantasy points allowed per game this
season while the Titans are closer to league-average, but both are in the top-six in RB rush attempts per game against (at least 24.0 each) in their past four
games.
</item 82>

<item 83>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Only one pass has been dropped on third down. It's been a drain on his Fantasy production.

PRESSURE: Lawrence is neither getting good pass protection nor thriving while under pressure. Statistically he's a mix of average and bad with his 45.7%
completion rate, 6.7 yards per attempt and 14.3% off-target rate when defenders get near him. But the worst number is his EPA per dropback of minus-0.72; only
Jimmy Garoppolo, Deshaun Watson and Ryan Tannehill are worse there. That means he's hurting his team more than helping when pressured. And to tie in this point
with the prior one, he also happens to be among the least-blitzed quarterbacks on third downs this year.
</item 83>

<item 84>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
His career-long run is 13 yards. This past preseason Ingram did rock for 4.4 yards per run but no carry went more than 11 yards. His 2022 preseason wasn't
better than his 2023 preseason.

THIRD DOWNS: Demercado has worked as the Cardinals third-down guy since Week 2, playing 74% of those snaps. He's also had some reps in their two-minute offense.
It's not a stretch to say he's been Arizona's passing downs RB. That should remain as part of his role moving forward. But honestly, unless Ingram gets a hot
hand early, Demercado should be given a chance to work running downs too.

RAMS: Have taken a step forward as a decent run defense. In their past three games, they're holding running backs to 3.6 yards per carry and are better than
league average in yards before and after contact as well as in missed tackles.
</item 84>

<item 85>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
could be back in play as a handcuff stash.

Bears veteran D'Onta Foreman injured his ankle in Week 11. He could miss some time now that Khalil Herbert and Roschon Johnson are both back in action for
Chicago. The best runner on the Bears, however, is QB Justin Fields when he's active.

Texans back Dameon Pierce returned to practice late last week, but he remained out with his ankle injury against the Cardinals. We could see him return to the
field this weekend, but for now, we're keeping him off our rankings until we hear more positive news. Either way, it seems Devin Singletary is the new RB1 in
this breakout offense.

We'll be updating these standard RB rankings all week, so check back for the latest player movement.
</item 85>

<item 86>
Michigan didn't need Jim Harbaugh against Penn State, but Ohio State is a different game (Sporting News, 2023-11-11T21:32:44+00:00)
Was this old-school Big Ten football or Big Ten West football in disguise?

Michigan's defense clamped on Penn State quarterback Drew Allar (10 of 22, 70 yards, TD), and the Nittany Lions had one play of more than 20 yards. Corum closed
the drama with a 30-yard TD.

The same-old questions about Nittany Lions coach James Franklin in big games resurfaced, but those are back-page headlines in the Big Ten East race. The quirky
tiebreaker involving Big Ten West opponents? That's out the door. The winner-take-all showdown between Ohio State and Michigan? There are a full two weeks of
anticipation for that now.

Harbaugh reportedly watched the game from the team hotel, and now the leading piece of drama returns. Moore's postgame emotion was a headline, but there is a
reality that set in through a brutal watch of a second half.

McCarthy is a leader.
</item 86>

<item 87>
NFL DFS picks Week 15: Best sleepers, value players for FanDuel, DraftKings, SuperDraft lineups (Sporting News, 2023-12-13T20:32:00+00:00)
Texans $5,500 23.1 WR Rashee Rice Chiefs vs. Bills $5,400 19.2 WR Courtland Sutton Broncos at Chargers $6,100 15.2 TE Isaiah Likely Ravens vs. Rams $3,500 19.3
DST Cleveland Browns vs. Jaguars $3,000 12.0

Now that's what we call a strong week! We averaged over 19 DK points per position player and 18.4 per position while spending just under $5,200 per pick.
Rostering that kind of cheap production allowed us to find consistent weekly studs at other positions while setting us apart from the pack through lineup
variance.

Win BIG with SuperDraft! Get a free $10 deposit when you use promo code "TSN"!

Let's shower, rinse, repeat! This year, we're also incorporating SuperDraft into our weekly DFS column.
</item 87>

<item 88>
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
</item 88>

<item 89>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
But just three players have averaged over 4.0 yards per carry: Joe Mixon (4.5 yards per run, didn't have 100 total yards, didn't score), Zack Moss (4.1 yards
per run, ran for 122 yards on 30 carries and caught a touchdown) and Pierre Strong (9.8 yards per carry, most of it coming in garbage time last week).

HISTORY: Harris had over 120 total yards and a touchdown in a Week 17 win in Baltimore last year. He also scored on them with exactly 50 total yards against
them in at home in Week 14. He has posted at least 10 non-PPR points in 3 of 4 career games.
</item 89>

<item 90>
NFL awards odds: Six longshots bettors should consider for MVP, OPOY, DPOY and more (Sporting News, 2023-12-05T20:45:25+00:00)
Not only has he produced at a high level, but his play has been instrumental in the Vikings turning things around after a 1-4 start.

He may not have the name recognition that Parsons, Garrett and Watt have, but he has played as well, if not better, this season. If he can continue to produce,
he at least deserves to be in the conversation, if not win.

Coach of the Year

Current favorite: Dan Campbell +200 (via DraftKings)

Longshot: Sean Payton +2200 (via DraftKings)

Campbell has done a tremendous job with the Lions, but it is fair to wonder if he's the betting favorite because of how well he has done his job this season or
over the last two. This year, the team benefited from the groundwork laid last season.

If there were a reward for the best coach over two seasons, he would deserve it. As for this season, not so much.
</item 90>

<item 91>
FanDuel Picks Week 14: Best NFL DFS lineup advice for daily fantasy football tournaments (Sporting News, 2023-12-07T22:17:00+00:00)
A winning lineup will likely feature a strong mix of stud fantasy contributors with 1x-1.6x boosts, as well as matchup-based sleepers with larger multipliers.
Each player is assigned a scoring multiplier based on their value as determined by SuperDraft. Users can roster any player in their lineup with no restrictions.

MORE: Win BIG with SuperDraft! Get a free $10 deposit when you use promo code "TSN"!

Here are the most notable scoring rules for SuperDraft NFL contests: Half-point PPR, four-point passing TDs, two-point bonuses for 100 rushing yards, 100
receiving yards, and 300 passing yards.
</item 91>

<item 92>
DraftKings Picks Week 14: Best NFL DFS lineup advice for daily fantasy football tournaments (Sporting News, 2023-12-07T22:18:00+00:00)
If they're trailing, JSN should see action with a negative game script.

WEEK 14 STANDARD RANKINGS:

QBs | RBs | WRs | TEs | D/STs | Kickers

TE Brevin Jordan, Texans @ Jets ($3,100). Jordan was a great streaming option and fill-in for the crowd that lost Dalton Schultz (hamstring) on Sunday, hauling
in three-of-four targets for 64 yards against the Broncos. If Schultz is out again, Jordan is a serviceable option that has touchdown upside against a reeling
Jets team that is busy booking vacations or plotting how to find themselves on a different roster in 2024. If Schultz does play, we'll pivot to the Jets' Tyler
Conklin, who is $100 less and has plenty of opportunity in an even better matchup.

FLEX WR Jameson Williams, Lions @ Bears ($3,500).
</item 92>

<item 93>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
They have done a nice job staying close in coverage on those throws.

ZONE COVERAGE: Jacksonville ranks fifth in zone coverage rate (78.5%) and figures to play a lot of it to keep eyes on Josh Allen and deter him from throwing
deep. They did the same to Patrick Mahomes in Week 2.

Start 'em 10.0-7.00 6.99 - 5.01 5.00 - 0 Sit 'em

Sit Him (Lineup Decisions) Projections powered by Sportsline Dameon Pierce RB HOU Houston • #31

Age: 23 • Experience: 2 yrs.
</item 93>

<item 94>
FanDuel Picks Week 15: Best NFL DFS lineup advice for daily fantasy football tournaments (Sporting News, 2023-12-13T20:28:00+00:00)
White stockholders are feeling pretty good right now after singing his praises all offseason. The RB has rewarded them with eight straight games of at least
double-digit fantasy performances, including three straight games with at least 100 total yards. Tampa has handed the ball off to White 60 times over that
stretch, something that has ticked up with each passing week. As arguably the top option in the Bucs' offense, we'd be crazy to stand in the way of White
against a vulnerable Packers defense in Week 15.

WEEK 15 DFS:

DK lineup | Best values | Best stacks

RB Breece Hall, Jets @ Dolphins ($7,500). Did the Jets offense find something against the Texans? We're not quite buying in yet, but it does appear that New
York's coaches figured they should stop coaching scared.
</item 94>

<item 95>
Fantasy Football RB Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:07:00+00:00)
We'll talk more about Derrick Henry (concussion) in the injury section, but we can say with confidence here and now that Tyjae Spears (@ Dolphins) should be the
hottest waiver-wire pickup of Week 14. Tennessee is a run-first offense and King Henry might be sidelined with a head injury, so Spears could very well pick up
where he left off against Indy last weekend. The young back averaged 4.7 yards per carry (just shy of his 5.1 YPC entering the week) en route to 88 yards.

Another backup getting a boost this week is the Patriots' Ezekiel Elliott (@ Steelers), who will assume lead-back duties after Rhamondre Stevenson went down
with a pretty bad ankle injury in Week 13. Zeke might put in a vintage performance considering James Conner just went back to Pittsburgh and hung 105 yards and
two TDs on his old squad.

Could this be the weekend that Keaton Mitchell (vs.
</item 95>

<item 96>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
LAST WEEK: The Texans didn't need him! Houston built a nice lead thanks to its defense and held on without having to throw the ball a ton.

FILM: The Steelers really emphasized not getting beat deep by Dell, often using a safety over the top to his side of the field to deter C.J. Stroud from even
thinking about throwing at him. It worked out for the Steelers because Dell had zero deep targets, and it worked for the Texans because Nico Collins beat soft
coverage a bunch including on a 24-yard deep ball (Dell drew triple coverage!) and on his long touchdown score (Dell got a safety to cheat over to his side).

FALCONS: Should be able to deploy the same type of defensive coverage with a safety cheating over to Dell's side of the field. They could also stick outside
cornerback A.J. Terrell on Collins and make things a little harder on the Texans.
</item 96>

<item 97>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
veterans. The numbers stack up pretty evenly across various distance cutoffs. Based on these numbers, there’s no statistical indication rookies are less
effective in the postseason.

“Playoff teams have a different aura, different feel in the locker room,” a veteran evaluator said. “Percentages are one thing, but who is the guy who trots out
there to try the game-winner? It’s a different pressure shooting free throws up by 20, down by 20, than in that type of situation.”

Advertisement

Fans might recall rookie kickers missing playoff kicks: Rodrigo Blankenship with the Colts in 2020, Harrison Butker with the Chiefs in 2017, Nate Kaeding with
the Chargers in 2005. But the NFL has seen plenty of rookies kick effectively in the postseason as well. Evan McPherson made all 14 postseason tries with the
2021 Super Bowl Bengals. The 2017 Eagles won a Super Bowl with rookie Jake Elliott performing well.
</item 97>

<item 98>
MVPs for all 16 AFC teams at the midpoint (Yardbarker, 2023-11-09T21:51:02+00:00)
NEW ENGLAND PATRIOTS | S Jabrill Peppers: There hasn't been much to get excited about in New England, but the versatile defensive back is a bright spot and a
respected voice in the locker room. Peppers has 54 tackles — three for loss — one interception, one forced fumble and a team-leading six passes defended. For a
team facing as many uncertainties as the Patriots are, Peppers is a solid piece to build around in the short term. — Colum Dell

AFC West

DENVER BRONCOS | CB Patrick Surtain II: In eight games, the 23-year-old budding star has one interception and eight passes defended, tied for 11th in the NFL.
Don’t be surprised if he earns a second straight Pro Bowl nod.

KANSAS CITY CHIEFS | QB Patrick Mahomes: A shaky receiving corps hasn’t fazed Mahomes.
</item 98>

<item 99>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
The Eagles come to mind after falling 20-14 to the Jets.

Most would agree teams have gotten smarter in their handling of fourth-down situations, going for it when it makes sense, instead of punting almost out of
habit. Making the aggressive play to win can absolutely be the smart play, regardless of results. It’s progress when teams seriously wrestle with these
questions, not just on fourth down, but in all aspects of their strategy.

But when the Eagles tossed a killer interception on third-and-9 from their own 46-yard line while protecting a 14-12 lead against the Jets with two minutes left
in the fourth quarter, a longtime NFL exec reached out with a question: “Have we come too far with coaches wanting to ‘win’ the game instead of sometimes being
more traditional?”

His point: Philadelphia could have run the ball on third-and-9, then punted from around midfield.
</item 99>

<item 100>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
TOUCHDOWNS: Harris has zero. Somehow it gets worse: He has one carry inside the 15-yard line. The Steelers have run the second-fewest red-zone plays (18, one
more than New England) and second-fewest plays inside the 5-yard line (two, one more than New England). The Steelers have played four games! This is nuts.

RAVENS: Have yet to allow a rushing score to a running back this year. They've been otherwise solid against RBs, holding them to 4.0 yards per carry on the
season and roughly league-average in other metrics including missed tackles (15).
</item 100>

<item 101>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
But there's something else -- Love was pass rush ignorant, meaning he didn't let the Lions' pressure scare him, even if it did wind up overwhelming him for some
early-game sacks.

RAIDERS: Deserve credit for trying -- in the past two weeks they lead the NFL in pass rush pressure rate and are 10th in blitz rate. Playing weaker offensive
lines in Pittsburgh and L.A. have helped boost those numbers, but quarterbacks are still finding success to the tune of 13.9 yards per catch and 7.07
YAC/reception over those two games, both bottom-three in the league. And, both quarterbacks the Raiders played in Weeks 3 and 4 each posted at least 22 Fantasy
points (Kenny Pickett, Justin Herbert without his second-best receiver and without his top running back).

RAIDERS: The hunch is the Raiders will keep bringing the blitz and play a lot of gutsy man coverage behind it.
</item 101>

<item 102>
Fantasy Football RB PPR Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:09:00+00:00)
Happy December, fantasy friends! We have somehow reached the final week of the fantasy football regular season, so the running back decisions we make in our PPR
leagues this week could very well impact our playoff fate. Our Week 14 fantasy RB PPR rankings will help you optimize your lineup at RB1, RB2, and flex heading
into this crucial weekend.

It hasn't been all holly, jolly this season — in fact, it has often been a bumpy sleigh ride. We've suffered a plethora of injuries to stud RBs the past few
weeks, but we keep rolling with the punches and always do our best to stay two steps ahead of our opponents. One major positive is that only two teams will be
on bye this week, a welcome relief after the six-team byepocalypse that was Week 13. Still, the injury-ravaged teams will have trouble replacing their studs and
the deep squads will have difficult start 'em, sit 'em decisions to make.
</item 102>

<item 103>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
That one went for 32 yards against the Eagles in Week 1. Since then his longest reception has been for seven yards.

PATRIOTS: Have run one (1) play inside the opponents' five-yard line this entire season. That should help explain the lack of touchdowns for Stevenson.

RAIDERS: Rank in the bottom 10 versus RBs in yards per carry allowed (4.3) and yards after contact per rush allowed (3.04). But they're also in the top-10 in
most rush attempts by RBs faced (24.4 per game) and they've given up just three rushing touchdowns and an explosive run on 4.9% of their snaps (that's actually
10th best). And would you believe only one running back has scored more than 15 PPR points against the Raiders this season? It's James Cook.
</item 103>

<item 104>
Christmas Day preview: 49ers, Ravens square off in potential Super Bowl sneak peek (Yardbarker, 2023-12-24T23:34:39+00:00)
McCaffrey, who seems poised to win the Offensive Player of the Year Award, leads the NFL in rushing (1,292 yards) and total yards per game (128.6) this season
and is tied for first in touchdowns (20).

Ravens TE Isaiah Likely thriving in the starting role: The Ravens offense hasn't lost a step since losing one of the team's top weapons in tight end Mark
Andrews (ankle) in Week 11, largely due to Likely's emergence.

The second-year tight end has averaged 64.3 yards over his last three games, which is particularly noteworthy since Andrews averaged 54.4 yards per game before
sustaining his injury.

Should we expect a defensive battle?: While both teams boast offenses that rank in the top five in yardage and scoring, this may not turn into a shootout.
</item 104>

<item 105>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Only the explosive run rate doesn't register among the top-six across the league.

Start Him In PPR (Lineup Decisions) Projections powered by Sportsline Michael Pittman WR IND Indianapolis • #11

Age: 26 • Experience: 4 yrs. Weekly Breakdown MATCHUP @ JAC JAC -4 O/U 45.5 OPP VS WR 18th PROJ PTS 13.1 WR RNK 21st YTD Stats REC 31 TAR 46 REYDS 297 TD 1
FPTS/G 13.7 If you're starting Pittman you're banking on him and Minshew landing on the same page a bunch. It also helps the cause that the Jaguars aren't
exactly terrible against the run (3.6 yards per carry allowed), meaning that the Colts can't easily dominate on the ground for four quarters.
</item 105>

<item 106>
MVPs for all 16 AFC teams at the midpoint (Yardbarker, 2023-11-09T21:51:02+00:00)
MIAMI DOLPHINS | WR Tyreek Hill: Arguably the best wide receiver in the NFL, Hill has somehow reached a new level of dominance in his age-29 season. The
seven-time Pro Bowler leads the NFL in receiving yards (1,076) and TD catches (eight). As long as the Dolphins maintain their success on offense down the
stretch, Hill should earn Offensive Player of the Year honors. He's on pace to break Calvin Johnson's season record for receiving yards (1,964).



NEW YORK JETS | LB Quincy Williams: While his brother, Quinnen, may be the better-known Jets defender in the family, Williams — the AFC Defensive Player of the
Month for October — is also making a name for himself. Aside from being the fifth-highest-rated linebacker in the NFL by Pro Football Focus, Williams is tied
for 17th in tackles (74) and tied for ninth in TFLs (nine) among all defenders.
</item 106>

<item 107>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
He and his fresh legs are back just in time as rookie sensation De'Von Achane hit Injured Reserve this week with a knee injury.

DOLPHINS: Aren't quite the bastion of rushing that some headlines have made them out to be, but they're just over league average in rush rate at 43.7% and above
league average in RB runs per game at 22.6. All of these numbers are weighted heavily by their 50-point win over Denver in Week 3 when they ran the ball 42
times with their running backs. Their 7.6 yard per carry average is due to Achane's breakout start more than anything else.
</item 107>

<item 108>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
They are gaining more than 15 yards on just 11 percent of pass plays, down from 21 percent through six games last season and 19 percent for 2022 overall. Jalen
Hurts, A.J. Brown, DeVonta Smith and Dallas Goedert are still on the team, so I’m inclined to trust the production will return. But there’s also a lingering
fear defenses have caught up to aspects of the Eagles’ scheme. Does Philly have a counterpunch?

Advertisement

Exec comment: “People are going to crush Hurts and the offense. They are just churning the clock so much. It just feels like they are imposing their will on
teams through the run game and through their short passing and it just hasn’t taken off from an explosive passing standpoint, so when they play a team that can
move the ball on them through the air, it presents some challenges.”
</item 108>

<item 109>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
As recently as 2020 he leaned on Hunter Henry while with the Chargers, and even in two of his hey-day years with the Bills did he work tightly with Charles
Clay. He shouldn't be a detriment.

THIS SEASON: Waller has the highest target share on the G-Men, but it's 20.8%. His ADOT also sits at 8.9, and both that number and the target share got lifted
up by the Giants' decision to force-feed targets to Waller last week. He also ran more downfield routes than we're used to seeing. If the Giants stick with this
then Waller can meet some of his lofty expectations. But I think if Brian Daboll had it his way he'd try to find explosive plays from all of his receivers and
spread the ball around.
</item 109>

<item 110>
Why is Brock Purdy called Mr. Irrelevant? Story behind 49ers QB's nickname explained (Sportskeeda, 2023-10-10T22:30:20+00:00)
Eight quarterbacks were selected before Purdy in the 2023 NFL Draft. Their names are Kenny Pickett (Pittsburgh Steelers), Desmond Ridder (Atlanta Falcons),
Malik Willis (Tennessee Titans), Matt Corral (Carolina Panthers), Bailey Zappe (New England Patriots), Sam Howell (Washington Commanders), Chris Oladokun
(Pittsburgh Steelers) and Skylar Thompson (Miami Dolphins). As you can tell, the "Mr. Irrelevant" of this Draft has had, by far, the best NFL career so far from
the bunch.

Which way should Giants next year? Fire up our 2024 NFL Draft Simulator to get NY back in contention

The 2022 NFL Draft's Mr. Irrelevant is the franchise QB of one of the best teams in the NFL, the San Francisco 49ers. Since breaking into the starting lineup,
Purdy has made a mockery of his "Mr. Irrelevant" tag.
</item 110>

<item 111>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
That figure was 7.8 in Mahomes’ first year as the starter and has climbed every season since. It’s a testament to the Chiefs’ adaptability, but also a
reflection of plummeting explosive play rates.

Exec comment: “Yeah, it looks harder for them on offense until Mahomes finds (Travis) Kelce on every major third down, every major two-minute play, every major
touchdown. Kansas City has the luxury of their best players being their toughest players. Chris Jones is a very tough player. Kelce is a very tough player.
Mahomes is a very tough player. You wonder why they win the games? Because the games are won by the toughest teams most of the time.”

• Philadelphia Eagles: Has Jalen Hurts regressed? Where are the explosive pass plays?

What I think: Explosive passing is down through most of the league, including for the Eagles.
</item 111>

<item 112>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
Randy Mueller raised the thought last week, recalling examples from his career as a GM when offering a pick one round higher than a prospect’s actual draft
round proved alluring. Detroit used a third-round choice for Hooker, who is recovering from ACL surgery. Hooker would have been valued higher if healthy. Could
that be true again at some point in the future?

• News that Indianapolis Colts rookie quarterback Anthony Richardson might undergo season-ending shoulder surgery could carry a silver lining. Richardson got to
play enough for the Colts to evaluate where he stands, but if he shuts it down for the season, neither he nor the team would have to suffer through a full
season of growing pains. Gardner Minshew’s three-pick game against Jacksonville on Sunday works against the idea Indy is better positioned to compete with the
journeyman in the lineup, but most coaches and execs I’ve spoken with believe that to be the case in the short term.
</item 112>

<item 113>
NFL roundup: Pats hit new low as Lions reach 9-3 for first time since 1962 (The Guardian, 2023-12-03T22:11:26+00:00)
Carolina Panthers 18–21 Tampa Bay Buccaneers

Tampa Bay’s Mike Evans scored on a 75-yard reception and joined Jerry Rice as the only players in NFL history to string together 10 consecutive seasons with
1,000-plus yards receiving. Evans finished with seven receptions for 162 yards, increasing his season totals to 61 catches for 1,012 yards and 10 touchdowns.
Rice has the league record of 11 straight seasons with more than 1,000 yards receiving. The Bucs won for only the second time in the past eight games. Carolina
scored late to pull within a field goal, but No 1 overall draft pick Bryce Young threw an interception to end any chance of coming from behind to win in the
Panthers’ debut under interim coach Chris Tabor.
</item 113>

<item 114>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
PITTS: Continues to harvest a high ADOT -- last week it was 11.36 yards and on the season it's 11.72, the highest among all qualifying tight ends. He also has
the lowest catch rate (56.3%) and worst YAC/reception average (1.33 yards) among all qualifying tight ends. Of his 208 yards, just 24 have come after the catch.

COMMANDERS: Play zone coverage at a slightly lower-than-league-average rate, typically turning to man coverage as soon as games get sideways (like in the second
quarter last week or the fourth quarter against the Bills). Opponents average 32.0 pass attempts per game against them, ninth-fewest in football, and against
tight ends that line up in the slot or out wide like Pitts, the Commanders rank among the top-five in yards per catch, YAC/reception and have yet to allow a
reception of 20-plus yards.
</item 114>

<item 115>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
TITANS PAST TWO: Against the Bengals and Colts, the Titans allowed at least 2.79 yards before contact per rush in each game and were decimated by zone-scheme
runs (at least 6.0 rush yards per carry by RBs).

RAVENS RUN GAME: Have called zone runs half as many times as power runs even though they average a half-yard better per carry on zone runs. They'd be smart to
do more of that this week against Tennessee. Hill has the team's best rushing average and highest rush EPA on zone runs.

HILL: In the three games he's played the most snaps in (Weeks 1, 2 and 5), he's played 24 of a possible 43 third-down snaps (56%) and 14 of 20 snaps inside the
10. He's smaller than Gus Edwards, but faster and more versatile, and it's given him extended opportunities for high-value touches.
</item 115>

<item 116>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
He's still worth trotting out there over Logan Thomas, Dallas Goedert and Cole Kmet, but keep expectations around 70 yards on six catches.

LAST WEEK: Came alive against the Texans' zone-heavy defense with season-highs in targets (11), catches (seven) and yards (87). This was his second game of his
last three where his target share was over 23%. It was nice to see him as a key part of the offense, but I can't help but notice he played a season-low 53% of
the snaps.

FILM: Two things helped Pitts out: One, he looked a little quicker off the snap and a little faster when running straight. He's still lumbering when he changes
directions in his routes but perhaps he's slowly getting healthier. Two, Desmond Ridder seemed very comfortable throwing into tighter windows to Pitts in zone
coverage as the two had some good timing down, mainly on dig and out-breaking routes.
</item 116>

<item 117>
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
</item 117>

<item 118>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
• Detroit Lions: Have they fixed their defense?

What I think: The Lions are 11.3 EPA per game better on defense from last season to this season, the second-largest gain for any team since last season. The
schedule has something to do with that, but the 2022 defense was so bad, it couldn’t stop Carolina. Detroit will win the NFC North and return to the playoffs,
which will make this season successful no matter what happens from there. But we won’t find out until the postseason just how much better the defense might be,
because the remaining schedule features so many weak offenses. That includes Chicago twice, Green Bay, Denver and Las Vegas.

Exec comment: “Yes, I do buy them. This is a league full of teams who do not really know who they are week to week. Detroit knows who they are, and they play to
their identity. Anytime you know who you are and play to that style, you have a chance to be dangerous.”
</item 118>

<item 119>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
The hardcore football fans are pretty much done with the NFL harping about Travis Kelce and Taylor Swift. Reality TV star Rachel Lindsay, a longtime NFL fan,
recently slammed the “obnoxious” coverage, highlighting the “exhausting” uptick in Swifties obsessing over football. But that’s just one example of how fans are
finding this fixation a little too disrespectful towards the sport.

America’s Favorite Video Today

From the league’s humble beginnings in 1920 to the $18 billion juggernaut that it is today, the ride has been rocky with more than just a few small bumps along
the road. But with the ambitious target that NFL Commissioner, Roger Goodell, has set for 2027, is there a new strategy in the 104-year-old league’s master plan
to dominate the world sporting scene?

Why the ‘Traylor’ saga will be the key to Roger Goodell’s $27 billion target?
</item 119>

<item 120>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Start 'em 10.0-7.00 6.99 - 5.01 5.00 - 0 Sit 'em

Sit Him (Lineup Decisions) Projections powered by Sportsline Miles Sanders RB CAR Carolina • #6

Age: 26 • Experience: 5 yrs. Weekly Breakdown MATCHUP @ DET DET -10 O/U 45 OPP VS RB 5th PROJ PTS 9.9 RB RNK 25th YTD Stats RUYDS 158 REC 15 REYDS 81 TD 1
FPTS/G 10.7 If you start Sanders, you're hoping he finds room for a few long plays, perhaps through the air, and a touchdown. I definitely buy into the Lions
run defense to keep Sanders grounded, and his playing time seems to be slipping away. I'd rather start Jahmyr Gibbs, Dameon Pierce and Najee Harris.
</item 120>

<item 121>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Jonnu even has more red-zone targets than Pitts (by one, three to two). The matchup could create some receiving opportunities, so maybe he catches five passes
for 50 yards, but that's not anything to be excited about. I'd rather start Jake Ferguson, Zach Ertz and Dallas Goedert.

Sneaky Sleeper (Lineup Decisions) Projections powered by Sportsline Jonnu Smith TE ATL Atlanta • #81

Age: 28 • Experience: 7 yrs. Weekly Breakdown MATCHUP vs HOU ATL -2 O/U 41.5 OPP VS TE 18th PROJ PTS 5.2 TE RNK 24th YTD Stats REC 15 TAR 20 REYDS 179 TD 0
FPTS/G 8.2 I feel like Smith is doing what Pitts is supposed to do: get open and make plays after the catch.
</item 121>

<item 122>
Fantasy Football RB PPR Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:09:00+00:00)
(@ Browns) even in a tough matchup. Trevor Lawrence and his high-flying offense should dominate the time of possession against the Joe Flacco-led Browns,
leaving ETN plenty of opportunities to add to his per-game PPR average of 17.4 points (third best in the NFL entering Week 13).

Guess who's back? Back again? Achane's back — tell a friend! Stud rookie De'Von Achane (vs. Titans) went right back to roughing up the opposition in his Week 13
return from a knee injury that sidelined him one week prior. The potential league-winner casually put up 103 yards and two TDs on the Commanders, and we can't
help but place him and running mate Raheem Mostert in the top five this week despite a somewhat-tough matchup with Tennessee.
</item 122>

<item 123>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
Billionaire entrepreneur Mark Cuban, who paid $1.8 million (approx.) in penalties on behalf of his team, the Dallas Mavericks, fondly remembered the former NBA
commissioner David Stern, on his death in January 2020. Stern came and instituted an anti-drug agreement and even banned All-Star player Michal Richardson for
life for drug abuse. The revitalized image of the NBA helped rake in the moolah from sponsors and made it more appealing to fans. He even went against the tide
to open up the Olympic basketball competition to NBA players resulting in the famous “Dream Team” of 1992. America has never failed to win a medal in the 19
Olympic basketball games that it has played since then.

ADVERTISEMENT Article continues below this ad

The NFL has had its fair share of, um, let’s say, “bumps” down the road as well.
</item 123>

<item 124>
Who’s the next Gawn, Grundy or Dusty? AFL’s talent guru names top 40 draft prospects and compares them to current stars (The Roar | Sports Writers Blog,
2023-11-15T23:48:27+00:00)
A very clean ball handler with a dazzling burst of speed, he was a consistent performer across all four matches for the Allies, averaging 16.5 disposals at 80
percent efficiency. His speed and power really shone through at the national Draft Combine where he was ranked second in the 20m sprint (2.92 seconds) and
standing vertical jump (78cm) as well as being third in the running vertical jump (95cm) which confirmed his elite athletic profile.

Weapon: Speed and ball use

AFL player comparison: Dan Houston (Port Adelaide)

Will Green

State: Victoria Metro

State League Club: Northern Knights

Community Club: Northcote

Date of Birth: 08/09/05

Height: 204cm

Developing tall who impressed throughout the year with his ruck craft, marking and mobility when playing for the Northern Knights, Victoria Metro and the
Australia under-18 team.
</item 124>

<item 125>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
LAST WEEK: Despite splitting first-half snaps almost evenly and losing out on second-half snaps considerably, McLaughlin made three splash plays of 21, 22 and
38 yards including a touchdown on a tipped-then-secured designed screen that pierced through the middle of the Jets defense. Those three touches were his best
-- his other nine touches each failed to exceed 3 yards. And as mentioned two sentences ago, he played just 10 snaps in the second half when the Broncos were
trailing.

FILM: McLaughlin has good vision and speed, both of which were essential in reading the Jets defense at the first and second levels and choosing the correct
paths to run on his big plays. His lateral agility was a differentiator on his touchdown catch. McLaughlin's worst asset is his power as he just won't finish
runs with physicality like his backfield mates do.
</item 125>

<item 126>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
Six of the 17 won anyway. The Dolphins were the only one of those 223 teams to win and cover the spread, which was 13.5 for this game.

• Six catches for 163 yards and a touchdown against Carolina left the Dolphins’ Tyreek Hill with 812 yards through the first six games. That ranks second in NFL
history to Hall of Famer Don Hutson, who had 819 yards through six with Green Bay in 1942.
</item 126>

<item 127>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
• Baltimore Ravens: Are the Ravens better off shifting to more of a pass-oriented offense?

What I think: Baltimore has never scored fewer points or amassed less offensive EPA through the first six games of a season with Lamar Jackson in the lineup.
The schedule and injuries have played roles, but with the Ravens shifting toward a more conventional pass offense, are the explosive quarterback runs mostly in
the past? Jackson has one rush longer than 20 yards (he’s had four or five by now previously). He’s gaining at least eight yards on 15 percent of carries, half
his previous rate. I’m not expecting a consistent precision passing game to suddenly materialize. Will this new offense be tougher to defend?

Advertisement

Exec comment: “The defense keeps them in it, but I don’t necessarily think this offensive change is going to make them any better when it counts. Lamar Jackson
does not appear as dynamic as a runner, but in this offense, he does not need to be.
</item 127>

<item 128>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
The Jets would have taken possession with barely more than a minute remaining, no timeouts and Zach Wilson behind center facing a ferocious Eagles pass rush.
Was having Hurts pass in a situation when gaining a first down is unlikely the smart play under the circumstances?

“Are coaches not willing to go against the slight statistical benefit that WPA (win probability added) provides?” the exec asked. “Is it no longer OK to let
your defense win the game when it clearly has a huge talent/performance advantage? This Eagles game was 14-12, not 37-35.”

Critics attuned to the trend toward aggressiveness pounce when teams pass up chances to go for the kill. Coaches know team owners tend to be fans, not football
strategists. They know owners listen to these criticisms. That can provide an incentive to make the aggressive play, to go down swinging.

“Everybody thinks they are playing Brady, Manning or Rodgers in two-minute,” a veteran coach said.
</item 128>

<item 129>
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
</item 129>

<item 130>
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
</item 130>

<item 131>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
These game plans were conservative enough to signal a potential in-season quarterback change. Denver faces Green Bay and Kansas City over the next two weeks
before heading into its Week 9 bye.

5. You play to win the game, but can you win too quickly? The Giants and Vikings are test cases.

The New York Giants and Minnesota Vikings exceeded expectations under first-year head coaches in 2022. Both reached the playoffs. Both are struggling in their
second seasons, facing difficult questions about the future. Would they have been better off enjoying only moderate success early? That could depend on how well
the football leadership has communicated with ownership.

Every head coach and general manager wants to win as much as possible, but the goal is to build for the long term, which can require time to do things with
sustainability in mind. Bad teams that win right away can reset expectations for fans and ownership, making it less practical to take one step backward in the
short term for a better shot at taking two steps forward down the line.
</item 131>

<item 132>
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
</item 132>

<item 133>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
D.J. Turner is expected to replace Awuzie.

GENO SMITH: Has a 47.8% completion rate and a lowly 4.1 yards per attempt average against man coverage so far this season. He's also barely thrown deep (4.3% of
his attempts went 20-plus Air Yards). A huge reason for the low numbers is because his pass protection has been dreadful. The anticipated return of left tackle
Charles Cross should help him have more time, which in turn helps his receivers.

OUTSIDE WRs: Have caught just 50% of their targets against the Bengals this season, third-lowest in football. However, when those receivers have caught the ball
they've averaged 17.9 yards per catch, which is the third-most in the league. The Bengals defense has really only let up big games to receivers who catch
touchdowns.
</item 133>

<item 134>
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
</item 134>

<item 135>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
Who do you want lining up the potential winning kick in a Super Bowl? It’s an interesting question in a season that has seen Moody and Saints rookie Blake Grupe
miss game-winning tries, but the data could be on the 49ers’ side.

FGA Dist Rookies Veterans <33 Yds 97% [31-32] 94% [330-351] 34-44 Yds 75% [21-28] 82% [230-279] 45-50 Yds 78% [7-9] 73% [121-165] 51-55 Yds 100% [8-8] 59%
[33-56] 56+ Yds 0% [0-1] 55% [6-11] Totals 86% [67-78] 84% [720-862]

The table above shows field-goal make rates in the postseason since 2000 for rookie kickers vs. veterans.
</item 135>

<item 136>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
He played just 16% of the snaps to Zack Moss' 80%, and Moss handled nearly every third down, fourth down and snap inside the 10-yard line. Of note, Taylor
played just three second-half snaps.

FILM: Taylor looked as big and strong as I remember, and he wasn't shy about contact at all. I liked how he fought for yardage on pretty much every carry. He
did seem rusty when it came to processing his blocking and figuring out where to run -- it felt more like he ran up the backs of his linemen more than scan for
space to make cuts and elude defenders. It was a good first step.

FILM: Moss, meanwhile, had consistently great vision and used his combination of speed and power to crash through the Titans' front, especially when they
stacked the box against him on his 56-yard touchdown run.
</item 136>

<item 137>
NFL DFS picks Week 15: Best sleepers, value players for FanDuel, DraftKings, SuperDraft lineups (Sporting News, 2023-12-13T20:32:00+00:00)
Stroud in the league's concussion protocol and Nico Collins (calf) joining Tank Dell (fibula) on the Texans' injury list, Houston suddenly finds itself without
many impact skill-position players. Singletary, however, has been pretty damn good and showed us last week that he's the main man over Dameon Pierce in DeMeco
Ryans' backfield. He had 13 carries for 65 yards and a TD against the Jets, while Pierce totaled just five touches for seven yards. Don't be scared of
Tennessee's run D because it ain't what it used to be under Mike Vrabel. Raheem Mostert and De'Von Achane just posted 35.1 PPR points against the Titans, Chuba
Hubbard had 20.2 a few weeks ago, and Rachaad White had 17.8 against them in Week 10.
</item 137>

<item 138>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
I'm pretty certain they're not bad enough to make Tim Boyle look like Tim Tebow or even Tim Hasselbeck, but I do wonder if they're juuust bad enough to give
better-than-normal numbers to Garrett Wilson and Breece Hall. Reinforcements along the O-line should help the Jets' cause against a Falcons defense that's
blitzed at a league-average rate, is eighth-lowest in pass rush pressure rate and is fifth-lowest in sacks (28).
</item 138>

<item 139>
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
</item 139>

<item 140>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
• San Francisco 49ers: What do they have in Purdy?

What I think: Let’s start with what the 49ers do not have in Purdy. They do not have an AFC North-certified, weatherproof Ben Roethlisberger clone able to
overpower the elements, break away from defensive linemen and thrive in the conditions Purdy faced against Cleveland. What they do have is a good, young
quarterback well-suited to run Kyle Shanahan’s offense at a high level by making quick decisions when given time to find open receivers.

Exec comment: “The 49ers knew they needed a good quarterback to win the Super Bowl, and they knew they could help Purdy be that. Give him a great receiving
tight end, two good receivers and a great halfback who fits the system, and they’ll get someone open on every pass play. But then Deebo Samuel gets hurt,
Christian McCaffrey gets hurt, and now we don’t have as many guys open.
</item 140>

<item 141>
Christmas Day preview: 49ers, Ravens square off in potential Super Bowl sneak peek (Yardbarker, 2023-12-24T23:34:39+00:00)
Can QB Jalen Hurts and the Eagles offense finally bounce back?: Philadelphia's defense isn't the only unit that needs to rebound, as the offense has struggled
mightily over the last three games, with Hurts' ineffectiveness playing a significant role. After averaging the third-most points in the NFL over the first 11
games (28.2), the Eagles have scored four offensive touchdowns during their current skid, three of which came via the "tush push."

The Eagles may have difficulty throwing against a solid Giants pass defense, though they could alleviate some of their offensive woes by running the ball
efficiently. New York gives up 131.6 rushing yards per game, the fourth-most in the league.

Does Giants QB Tommy DeVito have any magic left?: The Giants may have a terrible offense, but this unit has operated at its best under DeVito, an undrafted
rookie and native of Cedar Grove, New Jersey.
</item 141>

<item 142>
Fantasy Football RB PPR Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:09:00+00:00)
Spears contributed 20 yards on the game-tying drive in the fourth quarter and another 27 yards in OT, but Mike Vrabel's squad ultimately lost. In what should be
a high-scoring game against the Super Bowl-hopeful 'Fins, we like Spears to be busy as rookie QB Will Levis's top check-down option -- assuming Henry
(head/neck) is out, of course.

Ezekiel Elliott (@ Steelers) is another potential fill-in who should produce at least flex-worthy stats this week. With Rhamondre Stevenson (ankle) on the
shelf, Elliott could see 20 touches. Similarly, Kenneth Gainwell (@ Cowboys) and Roschon Johnson (vs. Lions) could see big upticks in touches if D'Andre Swift
and D'Onta Foreman can't suit up, but we're not as confident those backs can produce given their matchups.
</item 142>

<item 143>
Christmas Day preview: 49ers, Ravens square off in potential Super Bowl sneak peek (Yardbarker, 2023-12-24T23:34:39+00:00)
The 23-year-old ranks first in the NFL in QBR (76) and touchdown passes (29) while ranking third in passing yards (3,795), all of which are especially
impressive considering he's coming off offseason elbow surgery.

Jackson might not be posting the ridiculous numbers he did during his 2019 MVP campaign, but the adjustment in his play style in his first season under OC Todd
Monken has led to sustainable, winning football. Nevertheless, Baltimore needs an upset win for Jackson to capture another MVP Award, as he has thrown for 3,105
yards and 17 touchdowns while adding 741 yards on the ground with five scores this season.

49ers RB Christian McCaffrey: If Purdy wasn't playing at such a high level — and the MVP wasn't a quarterback-driven award — it'd be difficult to argue against
McCaffrey taking home the honors.
</item 143>

<item 144>
NFL DFS picks Week 15: Best sleepers, value players for FanDuel, DraftKings, SuperDraft lineups (Sporting News, 2023-12-13T20:32:00+00:00)
It's somehow already mid-December, meaning millions of fantasy football owners just reached their respective "offseason." Luckily for those who missed the
playoffs, there's Week 15 DFS. We hold the key to consistent daily fantasy success: pinpointing and playing the cheapest sleepers and highest-ceiling value
plays each week.

Every Tuesday, we scour DraftKings, FanDuel, and SuperDraft for affordable sleepers and under-the-radar value plays that will set you apart from the DFS pack.
By finding stud production at modest prices, we allow ourselves plenty of remaining budget to afford elite weekly performers at other roster spots. When our
studs and our sleepers hit, we usually win.

We do all the leg work for you -- poring over the player pools, like my daughter searching the Target Christmas catalog — then we handpick the most promising
sleepers and tell you why they're worth drafting to your next DFS squad.
</item 144>

<item 145>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
COLLINS: It's minor but Collins does see a higher target per route run rate against man coverage (25%) than zone (22.2%). He also has a higher catch rate
(87.5%) and higher receiving average (23.3) against man than zone (65.4% and 17.8). However, he's run nearly four times as many routes against zone coverage
compared to man.

MATCHUPS: It's also worth pointing out that Collins' two really big games came in Week 2 (vs. Indianapolis) and Week 4 (vs. Pittsburgh), both teams that rank in
the bottom-10 in Fantasy points allowed to wide receivers. The Saints are in the top half.

STROUD: Has been outstanding against man coverage all year, completing a higher rate of passes (67.6%) for 3.5 more yards per attempt (11.1) than versus zone
(7.6).
</item 145>

<item 146>
Fantasy Football RB PPR Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:09:00+00:00)
Tampa Bay has a pretty good run defense, so Allgeier can't be trusted outside of a desperate flex play with his nine average touches over the past two weeks.

What are the biggest RB injuries in Week 14?

Derrick Henry (head/neck), Rhamondre Stevenson (ankle), Kenneth Walker III (oblique), Aaron Jones (knee), D'Onta Foreman (ankle), and D'Andre Swift
(undisclosed) are all "questionable," at best, to suit up this week. We know for sure Stevenson will be out, but we'll have to monitor the injury reports
throughout the week for the rest.

Jonathan Taylor (thumb) underwent surgery last week and will miss the next few weeks, opening the door for Zack Moss to resume his role as Indy's super-sub lead
back.

We'll be updating these RB PPR rankings all week, so check back for the latest player movement.
</item 146>

<item 147>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
That included in the second half when he saw one target and couldn't catch it. He definitely wasn't shadowed by anyone and was almost never double-teamed,
though there were a couple of routes where a safety was in proximity. It could have had more to do with the Texans attacking the middle of the field against the
Falcons' zone coverage.

SAINTS: Have played the fifth-fewest snaps of zone coverage this season and have ignored tendencies some quarterbacks have had through the early portion of the
season. It's just what they like to do. Stud cornerback Marshon Lattimore has not followed receivers much this season, playing 87% of his snaps at right
cornerback (to the left of the quarterback). Their other primary outside corner, Paulson Adebo, has allowed a 50% catch rate on the season with minimal YAC.
</item 147>

<item 148>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
If that doesn't make you feel good about Conner, then you'll especially dislike that he's averaged 0.42 yards before contact on his runs since Murray's return,
good for 44th out of 47 running backs (Breece Hall and Derrick Henry had it worse). Pittsburgh's unit held the Bengals and Browns in consecutive weeks to 0.5
yards before contact or less. If you start Conner, don't expect an efficient day and pray to Ye Olde Fantasy Gods for a garbage-time touchdown. I'd rather trust
Jaylen Warren, Chuba Hubbard and A.J. Dillon.

Start 'em 10.0-7.00 6.99 - 5.01 5.00 - 0 Sit 'em

Expect plenty of rushing.
</item 148>

<item 149>
Are NBA Christmas Day Games a Better Tradition Than NFL Thanksgiving Day Games? (Essentially Sports, 2023-12-25T21:27:33+00:00)
This season, NFL’s Thanksgiving Day games created history. Across all the three games, the NFL recorded an average viewership of 34.1 million. These figures
surpassed last year’s record viewership of 33.6 million. Furthermore, the combined unduplicated audience for all three games reached 133 million, marking the
second-highest total audience on Thanksgiving, surpassed only by last year’s numbers.

These figures paint a pretty one-sided picture, but the choice is much more nuanced. Comparing the NBA Christmas Day Games and NFL Thanksgiving Day Games comes
down to personal preference. Each tradition holds its own significance, adding to the diverse fabric of American sports culture. Whether one prefers the slam
dunks and three-pointers of the NBA or the hard-hitting action on the football field, both traditions offer a festive and entertaining way to celebrate holidays
with family and friends.

Are the NFL’s new decisions threatening the NBA’s Christmas Day dominance?
</item 149>

<item 150>
NFL roundup: Pats hit new low as Lions reach 9-3 for first time since 1962 (The Guardian, 2023-12-03T22:11:26+00:00)
Brock Purdy threw for 314 yards and four touchdowns, Deebo Samuel scored three TDs and Eagles quarterback Jalen Hurts was checked for a concussion in the San
Francisco 49ers’ 42-19 win over Philadelphia on Sunday.

The fiery NFC championship game rematch also featured 49ers’ touchdowns on six straight possessions and a pair of ejections that showed this year’s title game
may not run again through Philly, after all.

49ers' Dre Greenlaw has been disqualified from tonight's game after this incident on the Eagles sideline. pic.twitter.com/2N4W17N8u9 — FOX Sports: NFL
(@NFLonFOX) December 3, 2023

The 49ers (9-3) left Philly 10 months ago battered in the NFC championship game behind injuries to Purdy and his backup, and they never stood a chance in a 31-7
loss.
</item 150>

<item 151>
Fantasy Injury Updates Week 10: News on Justin Jefferson, Ja'Marr Chase, T.J. Hockenson & Curtis Samuel (Sporting News, 2023-11-11T21:17:00+00:00)
Jefferson (hamstring) is officially listed as "questionable" for Sunday's game against the Saints. Kickoff is slated for 1 p.m. ET, but fantasy owners won't
have to wait long for news on the star receiver. In order to be eligible to play, Jefferson will need to be activated by 4 p.m. ET on Saturday. Earlier in the
week head coach Kevin O'Connell said that it would be "a little aggressive" for Jefferson to get back on the field this week. However, the receiver's three
straight limited practices were enough for the team to at least weigh the decision, but thankfully, an early answer awaits.

WEEK 10 FANTASY ADVICE:

Sleepers | Busts | Projections | Start 'em, sit 'em

Jefferson's fantasy outlook is always through the roof, but it will be interesting to see if that changes with Josh Dobbs under center instead of Kirk Cousins.
</item 151>

<item 152>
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
</item 152>

<item 153>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Brissett didn't throw downfield as much as Walker, contributing to a higher ADOT for Walker, but not by much (8.8 to 8.3). Both quarterbacks were right around
6.5 yards per pass attempt.

49ERS: Oh yeah, the matchup isn't great. No team allows fewer yards per catch to wideouts than the Niners (9.7), and they're thrown at a ton by offenses that
have to play from behind. Only three receivers -- Puka Nacua (20 targets), Marquise Brown (10 targets) and Michael Wilson (two touchdowns) have had more than 15
PPR points against them. And only one other receiver -- Tutu Atwell (nine target) -- had more than 12 PPR points.
</item 153>

<item 154>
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
</item 154>

<item 155>
Fantasy Football RB Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:07:00+00:00)
The injury highlights the importance of handcuffs, as Zack Moss has put up multiple top-10 performances with and without Taylor this season.

Seattle's Kenneth Walker III (oblique) missed Week 12 and 13, and we're not confident in his ability to suit up against the hard-hitting 49ers coming off a big
win in Philly. Backup Zach Charbonnet exited early because of a knee injury against the Cowboys, putting his status in doubt, too. If both are out, DeeJay
Dallas would start and lead the backfield in touches.

Green Bay's Aaron Jones has a sprained MCL, and sources have revealed that the Packers continue to consider him week-to-week. He only logged four carries before
sustaining the injury in Week 11, then he sat for the Packers' Thanksgiving Day tilt with the Lions and their Sunday Night Football win over Kansas City. Why
rush him back if Green Bay is already winning games?
</item 155>

<item 156>
Fantasy Injury Updates Week 10: News on Justin Jefferson, Ja'Marr Chase, T.J. Hockenson & Curtis Samuel (Sporting News, 2023-11-11T21:17:00+00:00)
ET, according to ESPN's Jeremy Fowler. The receiver was limited in practice thanks to the toe injury that has plagued him since leaving Week 8's game against
the Eagles, but barring a setback, he will return to action this weekend.

The receiver was working his way into flex territory with a couple of good performances before picking up the injury. However, we wouldn't consider him to be
worthy of a fantasy start this week unless you're in a bind. It's unclear whether Samuel will regain the same workload or if he'll be playing in limited action
as he works his way back. Jamison Crowder emerged in Samuel's absence and Jahan Dotson has seen his production drastically increase, as well. The wait-and-see
approach is the preferred one heading into Week 10.
</item 156>

<item 157>
Fantasy Football RB Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:07:00+00:00)
It wouldn't make much sense for a four-win team to rush back its franchise player.

Patriots dual-purpose back Rhamondre Stevenson (ankle) suffered an injury on a nasty hip-drop tackle in New England's Week 13 loss to the Chargers. Bill
Belichick and company already noted that 'Mondre would miss multiple weeks, so we're bumping Ezekiel Elliott way up against the Steelers.

D'Andre Swift took a hard hit and exited Philadelphia's game late against the 49ers, but it's tough to know if he's actually hurt or was just kept out because
of the lopsided score. If Swift can't go in Week 14 against Dallas, Kenneth Gainwell and Boston Scott will split touches, with Gainwell likely garnering flex
value.

Jonathan Taylor underwent thumb surgery last week and is expected to miss a few weeks. Tough for Taylor owners to ride the home stretch of the regular season
without JT, but at least they could get him back for the end of the fantasy playoffs.
</item 157>

<item 158>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
The only rush defense metrics they're not top-five in are Defensive Rush EPA (just below league average), yards before contact per rush (0.88 yards, they're
sixth), yards after contact per rush (2.80, just above league average). They even lead the NFL in fewest missed tackles. Tony Pollard had an 8-29-0 rushing stat
line against them last week.

WHAT ABOUT THROUGH THE AIR? Even though the 49ers see the fifth-most RB targets per game, they're better than league average in catch rate allowed (75%) and
top-10 in both yards per catch (5.7) and YAC/reception (6.10) allowed to running backs. Pollard caught 4 of 5 passes for 35 yards last week.

P.J. WALKER: Has thrown 17.2% of his career pass attempts to running backs.
</item 158>

<item 159>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
0-7.00 6.99 - 5.01 5.00 - 0 Sit 'em

When Thomas Brown took over the Panthers playcalling for three games earlier this year, the Panthers averaged a 64% pass rate, Chuba Hubbard dominated touches
(two games with 17-plus touches, none with more than 10 PPR points) and Adam Thielen had a large target share (26.5%) with a tiny ADOT (4.33). In the two games
since, the Panthers pass rate dipped below 60%, Hubbard shared more regularly and Thielen's ADOT nearly doubled. Hubbard had a good game last week, Thielen
hasn't seen monster numbers since before the Week 7 bye.
</item 159>

<item 160>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Overall the targets have favored Mostert only because he had more of them in Week 3 against Denver (7 to 4).

GIANTS: Are about to get run over. Their 4.3-yard rushing average they've allowed is a shade worse than league average but they rate poorly in rushing
touchdowns allowed (five), rushes of 10-plus yards allowed (14) and missed tackles on runs (24, fourth-worst in football).

DOLPHINS: Have split the workload pretty evenly despite the snap shares morphing in Achane's favor. Last week Achane had 11 touches to Mostert's 10. The week
before Achane had 22 to Mostert's 20. The week before that ... Achane wasn't a thing and Mostert had 19 touches to Salvon Ahmed's six (Achane had none).
</item 160>

<item 161>
FanDuel Picks Week 14: Best NFL DFS lineup advice for daily fantasy football tournaments (Sporting News, 2023-12-07T22:17:00+00:00)
The season of giving is here as we wind down the 2023 NFL season. We've already given you winners and losers, highs and lows, sleepers and busts, and a few
moments to forget, but we hope to keep giving you more of the positives to look back on as the season enters its final weeks. If you need to scratch that
fantasy itch with your season-long league coming to an end, look no further than our FanDuel DFS lineup for Week 14, which will ideally provide us with enough
cash to boost the economy this holiday season.

Before we break down our picks and strategy, here are the most notable scoring rules for FanDuel contests: four-point passing TDs and half-point PPR.
</item 161>

<item 162>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
He's the lone analyst that picks the Bills to beat the Bengals.

Almost a Bengals sweep... 👀 pic.twitter.com/KDh3awFV2y — Sunday Night Football on NBC (@SNFonNBC) November 6, 2023

7:56 p.m.: Before the game, former punter Kevin Huber and former long-snapper Clark Harris are recognized on the jumbotron. The two are Cincinnati legends, with
Huber having played in the most games as a Bengal (216 games) and Harris ranking fourth (202 games). The two are the rulers of the jungle for the game.

7:45 p.m.: Rasul Douglas will be playing, but The Athletic's Joe Buscaglia is reporting Dane Jackson is getting more of the first-team snaps during warmups.

6:50 p.m.: As expected, Hamlin is officially listed as inactive for the game.

6:47 p.m.: Hamlin running out onto the field before the game.

6:29 p.m.
</item 162>

<item 163>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
By the end of the game McLaurin's body language seemed dispirited.

COMMANDERS: Throw to their wideouts on 58.7% of their targets, which is below league average (but not as bad as, say, the Falcons at 36.4%). What makes that
number worse is that McLaurin has just one more target (31) than Jahan Dotson (30), who has three more targets than Curtis Samuel (27). They're all nearly even
after five games and each of them has had a turn leading in targets at least once.

FALCONS: Are expected to play a heavy dose of zone coverage, if only because the Commanders have struggled to be explosive against zone coverage this year.
Atlanta also gave a full dose of snaps last week to outside cornerback Jeff Okudah, who wasn't flawless but does offer another sizable body to help against
stronger perimeter receivers. Between Okudah and A.J.
</item 163>

<item 164>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
But they float around league average in catch rate allowed (77.8%, below league average) and yards per catch (8.9, better than league average). However, no team
has allowed more first-down receptions to tight ends (17). Keep in mind, this defense hasn't seen tight ends better than Evan Engram, Sam LaPorta or Dalton
Schultz.

COMMANDERS: Throw to their tight ends on 26.3% of their throws, fourth-most in football. But that hasn't always meant a huge target share for Thomas. In Weeks 1
and 5 he saw at least 22.9% of Sam Howell's targets. He left Week 2 after suffering a concussion and was absent in Week 3; then was not part of the game plan
much in Week 4 (7.7% target share against Philadelphia). Perhaps it's all health related and Thomas' volume from last week will stick.
</item 164>

<item 165>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
They weren't awful against Dallas last week on a per-touch basis, but neither finished with more than 12 touches. Even worse, no Carolina back has enjoyed a
60-yard rushing game since Oct. 15. Bad offensive line, negative game scripts, awful coaching — it's all bad, man!

What are the biggest RB injuries in Week 12?

Second-year Seahawks back Kenneth Walker III suffered an oblique injury in Week 11 that the ever-hip Pete Carroll referred to as "legit." KW3 has a better
chance of missing multiple weeks than he does at suiting up for Seattle's Thanksgiving Day game against Fred Warner and the 49ers. If Zach Charbonnet somehow
finds himself on your waiver wire, an early Merry Christmas to you if you have the FAAB or a high waiver priority.

The hits just keep on coming for the Packers' Aaron Jones, who suffered a knee injury but seems to have at least caught a break in the sense that he didn't tear
his ACL.
</item 165>

<item 166>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
He is regulated to pass from the pocket, but you are taking away the biggest weapon the offense had when you do that. Odell (Beckham) is not that guy anymore.
Who are you truly afraid of on that offense? Nobody but Lamar, and if you are not using Lamar in a certain capacity, he becomes just like the rest of these
quarterbacks around the league — hit or miss.”

• Jacksonville Jaguars: Are they ready for prime time?

What I think: Trevor Lawrence’s knee injury was the big concern coming out of Sunday. If he’s out, expectations shift dramatically. More than the other AFC
contenders, the Jaguars seem early in their life cycle, still finding their way. That makes them a little harder to trust in big spots but also leaves greater
space for growth. Let’s hope those test results on Lawrence’s knee come back clear.

Exec comment: “I like Jacksonville. Doug (Pederson) has a championship pedigree. This team is relatively young. They are scrappy.
</item 166>

<item 167>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
We'll be updating these standard RB rankings all week, so check back for the latest player movement.

Fantasy RB Rankings Week 12: Who to start, sit at running back

Rankings based on standard, non-PPR scoring

Rank Player

1 Christian McCaffrey, 49ers @ Seahawks

2 Austin Ekeler, Chargers vs. Ravens

3 Saquon Barkley, Giants vs. Patriots

4 David Montgomery, Lions vs. Packers

5 Jahmyr Gibbs, Lions vs. Packers

6 Tony Pollard, Cowboys vs. Commanders

7 Raheem Mostert, Dolphins @ Jets

8 Travis Etienne, Jaguars @ Texans

9 Josh Jacobs, Raiders vs. Chiefs

10 Breece Hall, Jets vs.
</item 167>

<item 168>
NASCAR offseason news roundup: Short track testing in Phoenix, new spotters for stars, more moves for 2024 (CBSSports.com, 2023-12-07T20:15:30+00:00)
Every year, the wintertime and the NASCAR offseason is a welcome -- but very short -- respite from what is otherwise a demanding, year-long grind of racing.
Come 2024, that grind is soon to begin again, and exactly what it looks like will be based in large part on these months where driver lineups, crew lineups and
rules packages are set.

With much activity going on within the confines of race shops across NASCAR, here are some major storylines for the week of Dec. 4 as the offseason continues.

Offseason testing in Phoenix

One month after Ryan Blaney was crowned the Cup Series champion and the 2023 season was completed out west, Blaney and a select group of other drivers and teams
returned to Phoenix Raceway for a two-day test as NASCAR looked at a number of aerodynamic and technical changes for the Next Gen car.
</item 168>

<item 169>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
STEVENSON: The Patriots front five has gone through all kinds of issues and as a result have contributed to Stevenson averaging 0.98 yards before contact per
rush this season. That ranks 29th out of 44 qualifying running backs. And if you think that's bad then consider his yards after contact per rush average of
1.75, which is dead-last among those same 44 qualifiers.

EXPLOSIVE RUNS: Stevenson has one (1) explosive carry of 12 or more yards. It was against Miami. It went 12 yards. This is a big change from 2022 when he had 21
explosive runs and an explosive run rate of 10%, which was eighth-best.

RECEIVING: Is averaging 4.0 targets per game and catching 75% of them but is getting just 7.3 yards per catch and has one (1) explosive catch of 16 or more
yards.
</item 169>

<item 170>
NFL Best Bets Week 9: Colts clobber Panthers, Dolphins drop Chiefs in Germany (Sporting News, 2023-11-03T20:56:00+00:00)
Expect more of the same from QB Justin Herbert and his stud back against the Jets, who have allowed 46 receiving yards per game to RBs (sixth-most in the NFL).
They'll try to shut him down this Sunday, but it would feel so empty without AE!

Jahan Dotson, WR, Commanders @ Patriots — OVER 45.5 receiving yards

We've come full circle with Dotson, who made our preseason sleepers column then faded into early-season obscurity only to emerge again over the past two weeks.
Curtis Samuel was clearly not right last week, and the second-year wideout more than made up for it. Dotson caught 8-of-10 targets for 108 yards and a TD, a
stellar encore to his Week 7 line of five catches for 43 yards. The banged-up Patriots defense will be primarily focused on stopping stud Commanders receiver
Terry McLaurin, which should open up plenty of opportunities for Dotson.
</item 170>

<item 171>
Patriots vs. Steelers FanDuel Picks: NFL DFS lineup advice for Week 14 TNF single-game tournaments (Sporting News, 2023-12-07T21:26:00+00:00)
MORE SUPERDRAFT DFS: How to play SuperDraft

Champion (+50% points): RB Najee Harris, Steelers (Multiplier 1.9x)

Co-Champ (+25% points): RB Ezekiel Elliott, Patriots (Multiplier 1.4x)

Super FLEX: QB Mitch Trubisky, Steelers (Multiplier 1.15x)

Super FLEX: TE Pat Freiermuth, Steelers (Multiplier 1.35x)

Super FLEX: K Chris Boswell, Steelers (Multiplier 1.8x)

Super FLEX: K Chad Ryland, Patriots (Multiplier 1.8x)

This week's SuperDraft lineup features our first "Co-Champ," which gives us 25 percent more points for our player of choice. With the ground game being a point
of emphasis, we're focused on the RBs for those two top spots, while filling in the lineup with both kickers alongside a Trubisky-Freiermuth stack.
</item 171>

<item 172>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
The October 1 matchup between the Chiefs and the Jets drew 27 million viewers. And became the most-watched Sunday TV show since the last Super Bowl! And the
last Super Bowl had an actual concert by Rihanna.

Revealed: The Dark Side Of Pat McAfee & Why Rob Gronkowski Is In The Firing Line

Kaepernick, who? Deflategate, what? In the media frenzy surrounding the two lovebirds, other issues get thrown out of the window. How can fans forget that the
NFL is also organizing games outside the American borders with a view to garnering international appeal? The NFL has scheduled 5 games abroad this season. It is
also addressing the concussion controversies. It recently added both new concussion rules and a new $100 million initiative called “Play Smart, Play Safe,” to
make the sport safer for players. And all the effort is showing.
</item 172>

<item 173>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
However, the NFL does not just want to stop at $18 billion. It wants to become a $27 billion league in 4 years. But it must address a few skeletons in its
closet before reaching that goal.

If you were around in the 1970s (that would make you at least 50 years old today), you would know that the NBA did not have the mass appeal that it enjoys now.
With average game attendance hovering around 8,000 a game, it was one of the darkest periods of the basketball league. Drug abuse, brawls on the hardwood court
that sometimes spilled over onto coaches and players – it wasn’t a pretty sight. As reported in the Washington Post, even though there are no reliable figures
on cocaine use by players, “estimates by people in the game range from 40 percent to 75 percent.”
</item 173>

<item 174>
Fantasy Football RB Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:07:00+00:00)
3.

We have two sets of teammates in our top 10 this week: Detroit's David Montgomery and Jahmyr Gibbs (@ Bears) and Miami's Raheem Mostert and De'Von Achane (vs.
Titans). Both duos have such solid workloads in high-flying, run-first offenses — and such juicy matchups — that we can't imagine any of these studs finishing
outside the elite eight. DMont and Gibbs combined for 193 yards and two TDs when they faced Chicago in Week 11. Tennessee just surrendered 31 points to Indy, so
we know Miami will be dominating the time of possession and running early and often against Will Levis and company.

Jets fans will be hoping for some Breece Lightning from stud second-year back Breece Hall (vs. Texans), and we think they will be rewarded for their patience.
</item 174>

<item 175>
Fantasy Injury Updates Week 10: News on Justin Jefferson, Ja'Marr Chase, T.J. Hockenson & Curtis Samuel (Sporting News, 2023-11-11T21:17:00+00:00)
After turning in three limited practices this week, we'll trust that Hockenson is ready to go, especially since he continued to play through the ailment in Week
9 as a big part of the offense with Josh Dobbs under center.

As long as Hockenson is playing, he's not being benched in any fantasy format. The tight end projects as a top option at the position and remains the Vikings'
leader in targets with 80 on the season. Dobbs enjoyed targeting the tight ends in Arizona and continued that trend in his Minnesota debut. The floor for
Hockenson is equivalent to that of a rooftop bar.

WEEK 10 DFS: DK lineup | FD lineup | Best values | Best stacks

Is Curtis Samuel playing Week 10?

UPDATE: Samuel is officially ACTIVE.

Samuel (toe) is expected to play on Sunday when the Commanders take on the Seahawks at 4:25 p.m. ET, according to ESPN's Jeremy Fowler.
</item 175>

<item 176>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
He also ducked under an end-zone target instead of leaping for it. It's worth noting that a 36-yard crosser he ran against the Chargers flies in the face of
this as he separated from man coverage with speed and technique, then turned upfield and ran outside before racing past a defender and diving for the pylon.

OSBORN: Has a 50% catch rate on the year and that includes whether he faces zone coverage or man coverage. He sees more targets per route run against man
coverage and averages more yards per catch and yards after catch against man coverage. Over his career, targets do seem to come more frequently against man
coverage and he has been more explosive with them.

BEARS: Play zone coverage at the fourth-highest rate of any defense this season (79.2%). And because Cousins is much more explosive of a passer against man
coverage, expect Chicago to keep up their zone defense.
</item 176>

<item 177>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
The hope is we keep seeing that for Smith, especially if the game is competitive like most Falcons games tend to be. He certainly hasn't done anything to lose
his role. I don't mind chancing it with Smith as a streaming tight end, though I just don't have the conviction to start him over Pitts.

LAST WEEK: Was the second time in three weeks where Smith outproduced Pitts, but the first time it was so lopsided. The difference in snaps played and routes
run is marginal -- Pitts did more of both -- but Smith is taking advantage of shorter routes with a quarterback who doesn't like to challenge downfield all that
much. What's more, Smith averaged more yards per catch not just in Week 4 but also in Week 2, and he was behind Pitts by less than a yard in Week 3 when both
had at least eight targets.

FILM ON PITTS: There's no change in his explosiveness whatsoever.
</item 177>

<item 178>
NFL awards odds: Six longshots bettors should consider for MVP, OPOY, DPOY and more (Sporting News, 2023-12-05T20:45:25+00:00)
NFL award longshots can be easy to overlook since each has a favorite(s). The longshot may be playing well, but other players have commanded the spotlight,
making it easier for them to go unnoticed.

Whatever the reason, they have not gotten the credit they deserve. However, with five weeks left in the regular season, there is plenty of time for a longshot
to become a contender.

But if you wait too long before placing a bet, your payout will be a lot less than if you were to roll the dice on a longshot right now.

Longshots to consider for NFL MVP, OPOY, DPOY, Coach of the Year and Comeback POY

There is always a reason why a player or several players have relatively short odds — they've been the best at their position throughout the season.
Consequently, there is just as good a reason why longshots have odds as long as they do.
</item 178>

<item 179>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
It was also his third game out of four with four or fewer targets.

BOOM/BUST INDEED: Davis has a massive ADOT of 16.8 yards (top-10 among 96 receivers with at least 10 targets this season), but he also has a minuscule target
share of 13.6% and a target per route run rate of 13.4% (86th out of those 96 receivers). He's clearly a role player with a big-time skill-set that isn't leaned
on too much.

JAGUARS: Statistically are top-three in catch rate allowed to wideouts on throws of 15-plus Air Yards (29.4%) with seven passes defensed, but dead-last in yards
per catch (43.8!) and YAC/reception (15.0!) on those passes that are completed. They have done a nice job staying close in coverage on those throws.
</item 179>

<item 180>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
$28 billion. And just like that, their target will be met.

USA Today via Reuters NFL, American Football – Taylor Swift reacts while sitting next to Donna Kelce watching the Kansas City Chiefs vs Chicago Bears game
during the first half at GEHA Field at Arrowhead Stadium, Kansas City, Missouri, USA | Image Credits: Denny Medley-USA TODAY Sports/Reuters

And while analysts like Stephen A. Smith may go around telling people they should be embarrassed of themselves for getting so invested in someone else’s
relationship, it is good business for the NFL. TMZ reported that #87’s jersey sales skyrocketed 400% and his Instagram followers by 276%. Yahoo Finance reported
a 53% rise in viewership among teen girls. Who would have thought in their wildest dreams that the NFL would manage to rope in this part of the population? The
October 1 matchup between the Chiefs and the Jets drew 27 million viewers.
</item 180>

<item 181>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
I think he'll continue to see high-value targets near the end zone and, hopefully, a small uptick in targets. I'd start him as a No. 2 receiver over Terry
McLaurin, any Broncos wideouts and any Packers wideouts.

LAST WEEK: Was so close to having a monster game. He was the designed target on a trick play and saw the ball fall just past his outstretched hands in the end
zone. He also had two targets inside the 10-yard line (his first two of the season) and two end-zone targets including the aforementioned trick play (his first
two of the season). The heavy dose of targets inside the 10 and into the end zone are positive signs that the Titans are trying to get him going as a playmaker.

FILM: Hopkins might be 31 years old but he moved really, really well, creating separation with outstanding footwork and having just enough speed to stay a step
ahead of defenders.
</item 181>

<item 182>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
That one went for 32 yards against the Eagles in Week 1. Since then his longest reception has been for seven yards.

SAINTS: Are sixth-best in rushing average to RBs (3.6) and are top-10 in basically every single run defense metric you could think of, including missed tackles
with just nine on the year. The only rusher to exceed 10 Fantasy points against them, PPR or not, was Derrick Henry in Week 1. He had 13 PPR points. No one's
run for a touchdown on them either.

SAINTS: Aren't quite as impressive against running backs through the air, but they're not awful. Figure them as league average across the board except in
YAC/reception (8.53), but that was due to a massive catch-and-run by Henry in Week 1.
</item 182>

<item 183>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
And all the effort is showing.

According to Joe Pompliano, “The NFL will bring in $20 billion in revenue this year, more than the Premier League, La Liga, Bundesliga, Serie A, and Ligue 1
combined.” Coming to the strategy part, a curious mind would perhaps think can they take a leaf out of the NBA’s playbook and reinvigorate its appeal as it aims
to conquer international audiences?

Can the NFL take a leaf out of the NBA’s grisly past and glorious recovery?

The NFL is already the world’s richest league. Calling it an incredible feat would be a gross understatement. Consider this: the English Premier League, which
is broadcast in over 212 territories, has a revenue of just $6 billion, while football games are primarily viewed in America only. However, the NFL does not
just want to stop at $18 billion.
</item 183>

<item 184>
NFL awards odds: Six longshots bettors should consider for MVP, OPOY, DPOY and more (Sporting News, 2023-12-05T20:45:25+00:00)
But rather than lead the team back to prominence, Wilson was terrible and so was Denver.

This season, Wilson has played well even when the Broncos have not. He is not producing mind-blowing stat lines, but he is keeping his team competitive, playing
efficiently and not making many mistakes.

Until his three-interception day last week, he had the best touchdown-to-interception ratio in the league. But even with those picks, his is still second-best.
</item 184>

<item 185>
MVPs for all 16 AFC teams at the midpoint (Yardbarker, 2023-11-09T21:51:02+00:00)
He’s third in the NFL in passing yards (2,442), fourth in TD passes (17) and third in QBR (73). The 28-year-old might capture his third MVP, as oddschecker
notes he’s favored to win the award again.

LAS VEGAS RAIDERS | Defensive end Maxx Crosby: Despite a weak supporting cast, Crosby thrives. He has 9.5 of the Raiders’ 24 sacks and is tied for the league
lead in tackles for loss (13). If the two-time Pro Bowler keeps dominating, he will generate more Defensive Player of the Year buzz.

LOS ANGELES CHARGERS | WR Keenan Allen: The 31-year-old is the centerpiece of the offense and leads the team in yards receiving (720) and receptions (62).
Through Week 9, Pro Football Focus gave him a receiving grade of 84.6, eighth among WRs.
</item 185>

<item 186>
NFL awards odds: Six longshots bettors should consider for MVP, OPOY, DPOY and more (Sporting News, 2023-12-05T20:45:25+00:00)
So, keep your bets small, or use a bonus bet (if you have one available), on longshots. If they do go on to win, smile all the way to the bank while you tell
everyone, "I told you so."

RELATED: Best NFL Betting sites | How to bet on the NFL

NFL MVP

Current favorite(s): Brock Purdy , Dak Prescott , Jalen Hurts

, Dak Prescott , Jalen Hurts Longshot(s): C.J. Stroud , Jared Goff

The MVP often ends up being someone, typically the quarterback, from one of the top-seeded teams. Hence, Brock Purdy, Dak Prescott and Jalen Hurts sit atop
betting boards after Week 13.

But, by that logic, Jared Goff should be in the conversation. He has played well this season — his Lions are 9-3, poised to win the NFC South and in contention
for the No. 1 seed in the conference.
</item 186>

<item 187>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Purdy was off-target on 0.0% of his throws.

FANTASY: Has hit at least 20 Fantasy points in 9 of his 10 regular-season starts, and it really should be 10 for 10 because of a touchdown that was ruled a
lateral back in Week 2. If you include the two playoff games he completed, Purdy has delivered at least 20 in 10 of 12 games. And in six of those 10 he hit at
least 23 Fantasy points including each of his past three games.

BROWNS: Have played the least amount of zone coverage snaps of any team in football this season, and they've done it consistently. There isn't a game this
season where they've played even 65% of zone coverage snaps, and there have been only three quarters when they've called more than 70% of their snaps in zone
coverage.
</item 187>

<item 188>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Achane is clearly far ahead of Mostert.

LAST WEEK: Before he fumbled the ball away twice, Mostert was splitting reps with De'Von Achane in a way that was unfavorable for him. Before the Dolphins got
inside the 10-yard line Mostert had a 16-to-9 edge, then Achane played every single snap inside the 10. Then after Mostert's second fumble of the half, Mostert
played just nine of the remaining 35 snaps including nothing near the end zone. Coach Mike McDaniel preached the importance of his offense not having
"self-inflicted wounds" immediately after the game.

LAST TWO WEEKS: Achane played all but two snaps inside the 10-yard line for Miami, so that seems like a big part of his role that will stick. As for third
downs, Mostert has a one-snap edge over Achane at 6 to 5, which means they're splitting those valuable touches.
</item 188>

<item 189>
Fantasy Football WR PPR Rankings Week 13: Who to start, best sleepers at wide receiver (Sporting News, 2023-11-29T20:27:00+00:00)
A.J. Brown (vs. 49ers) faces a sound San Francisco coverage unit in Sunday's NFC Championship rematch, but his ability to dominate in the red zone still makes
him a top-10 PPR play. Ja'Marr Chase (@ Jaguars) averaged over 20 yards per reception in Week 12, and although the drop-off from Joe Burrow to Jake Browning is
massive, Chase still has WR1 upside given his usage.

Michael Pittman Jr. (@ Texans) faces a Texans' pass defense that's been shredded the past few weeks, so another 100-yard receiving day could be in store. Jaylen
Waddle (@ Commanders) is also looking to post his second consecutive 100-plus yard day, which could come to fruition against a struggling Commanders' coverage
unit. Tank Dell (vs. Broncos) continues to rise up our PPR rankings, rounding out our top 10 as a trusted option of C.J. Stroud's.
</item 189>

<item 190>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
LAST WEEK: Total disaster. In a gamescript that actually gave Minnesota a chance to -- gasp! -- run the ball, Kirk Cousins barely threw the ball and Addison
went catchless on one target. There was also a major reduction in snaps played, down to 58%. His season-low was 56% from Week 1.

MATCHUP: With the Vikings capable of running the ball, the offense went with heavier formations. Backup tight end Josh Oliver played about as many snaps as he
did in Week 1 and third tight end Johnny Mundt saw a season-high 17% of snaps. Week 4 was the first time all year the Vikings DIDN'T throw the ball on at least
69% of their snaps.

THIRD MAN: Last week did affirm that Addison may actually be the No. 3 wide receiver in the offense behind Justin Jefferson and K.J.
</item 190>

<item 191>
Fantasy Injury Updates Week 10: News on Justin Jefferson, Ja'Marr Chase, T.J. Hockenson & Curtis Samuel (Sporting News, 2023-11-11T21:17:00+00:00)
After turning back the clocks last week, it now gets darker earlier for the foreseeable future. That darkness allows us to see the stars on a clear night, so
it's only natural to wonder if the pass-catching stars will shine bright in Week 10 of the NFL season. We already know Tee Higgins and Nico Collins are OUT,
while Justin Jefferson, Ja'Marr Chase, and T.J. Hockenson are among the other star pass-catchers beaten up heading into the week. Can we expect them on the
field when the action kicks off Sunday?

Below, we'll give you the latest news on these ailing pass-catchers and break down how their injuries could potentially affect the Week 10 fantasy landscape.

WEEK 10 INJURY UPDATES: Early WRs | RBs

Is Justin Jefferson playing Week 10?

UPDATE: The Vikings will not activate Jefferson before Sunday's game and have officially ruled him OUT, according to NFL Network's Tom Pelissero.
</item 191>

<item 192>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
From Colin Kaepernick taking a knee during the national anthem to protest against racism, to domestic violence by players, to the Deflategate and Bountygate
scandals. But there have been bigger crises as well. The Union of Concerned Scientists accused the NFL of trying to intimidate scientists studying the link
between CTE and pro football. The NFL is already way past other leagues in terms of revenue, and now with the pivotal shift in its strategy, “America’s favorite
pastime” is on its way to world domination.

ADVERTISEMENT Article continues below this ad

Editorial Disclaimer: The views expressed are those of the author and do not necessarily reflect the views of EssentiallySports.

Watch This Story: Will Patrick Mahomes Eclipse Tom Brady as the NFL Goat? Travis Kelce Responds
</item 192>

<item 193>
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
</item 193>

<item 194>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
In their past three games, they gave up 4.1 yards per rush to the Ravens (just 6.3% of their runs went 10-plus yards), 7.8 yards per rush to the Steelers thanks
to a long TD run by Jaylen Warren (23.8% of their runs went 10-plus yards) and 4.6 yards per rush to the Broncos (18.5% of their runs went 10-plus yards).
Playing more snaps because the Browns offense has been inept isn't the reason for it either because they struggled with the run in the first half against all
three teams (over 5.3 yards per carry allowed against each). It's silly to say the Rams passing game is struggling when Matthew Stafford just threw four
touchdowns, but Cooper Kupp looked like he played hurt last week and Puka Nacua didn't look that much better.
</item 194>

<item 195>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
GO DEEPER Behind the AI magic that lets Amazon's Prime Vision show the NFL like never before

• Buffalo Bills: Are the defensive injuries too much to overcome?

What I think: The rest of the conference is the key variable. The Bills are diminished. They have imperfections. But Buffalo already defeated the Dolphins. The
other AFC teams aren’t exactly peaking. Kansas City and Cincinnati appear easier to defend this season than in the recent past. We’ll see how well the Dolphins
hold up. This can still be Buffalo’s season.

Exec comment: “Matt Milano and Tre’Davious White, those are huge injuries for that football team. The Bills are not as dominant as they felt going into it with
so many injuries on defense. But the division they are in, they will still be able to slug it out and get to where they need to go. Nobody has really emerged in
the AFC to unseat these teams at the top.”
</item 195>

<item 196>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
Keep rolling with Alexander Mattison (vs. Bears), too, against another below-average run defense.

Welcome to the top 25, Zach Charbonnet (vs. 49ers)! With Kenneth Walker III's oblique injury comes opportunity for the rookie, who already looked strong in the
month leading up to Seattle's narrow Week 11 loss to the Rams. Sure, Charbs' 69-yard effort in Los Angeles last week was a bit underwhelming, but we love his
upside with a full game as the Seahawks' bell-cow.

Speaking of bell-cow backs, things are looking very promising for the short-term workload of Green Bay's AJ Dillon (@ Lions). Veteran Aaron Jones (knee) and
rookie Emanuel Wilson (shoulder) both got hurt in Week 11, so Dillon should be the main man in Motown for the Pack.
</item 196>

<item 197>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Perhaps it's all health related and Thomas' volume from last week will stick.

ZONE COVERAGE: Atlanta usually plays a lot of zone coverage early on and if it works they stick with it for the whole game (Week 5 was an example of that). In
Weeks 3 and 4 against the Lions and Jaguars they played much more man coverage, especially when they needed a fourth-quarter turnover. And because Howell is
much less explosive against zone looks, I expect the Falcons to stick with zone much more this week.

Start Him (Lineup Decisions) Projections powered by Sportsline Kyle Pitts TE ATL Atlanta • #8

Age: 23 • Experience: 3 yrs.
</item 197>

<item 198>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
I'd rather start Jahmyr Gibbs, Dameon Pierce and Najee Harris.

LAST WEEK: His playing time hit a season-low 43% of the snaps as he continued losing third-down work to Chuba Hubbard. It hasn't crushed his reception totals at
all but it's notable that his only game with more than four grabs came with Andy Dalton under center. Sanders also played just 31% of the Panthers' second-half
snaps, a big-time change after his second-half snaps were a lot closer to Hubbard's in Weeks 2 and 3.

SANDERS: His yards per carry has tumbled like a bowling ball downstairs this season, going from 4.0 against the Falcons to 3.1 against the Saints to 2.7 against
the Seahawks to 1.5 against the Vikings. Tough matchups? Sure, even including the Vikings. Doesn't mean it's not a good look.
</item 198>

<item 199>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Plus the Browns just saw the Cowboys play 90% of their snaps in zone coverage and Purdy cooked them like BBQ chicken.

PURDY: Has been sensational against both man and zone coverages this season. His completion rate and yards per attempt are noticeably higher against zone, but
five of his seven passing touchdowns have come versus man coverage. However, Purdy's been at his worst when pressured (like most quarterbacks), completing 50%
of his throws for 6.7 yards per attempt with a gaudy 15.9% off-target rate. These stats are actually better than they were last week.

BROWNS: Rank third in pass rush pressure rate at 41.5% and blitz at an above-average 29.3% rate. Granted, the Cowboys ranked higher than that last week and got
beat anyway.
</item 199>

<item 200>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
It's been a journey back. He's going to get there."

FILM ON SMITH: From what I see, Smith is running shorter routes and is getting open faster than Pitts. That's earned him some targets from Ridder, who seemed to
have better timing with Smith than Pitts. Smith is not drawing any kind of tight coverage like Pitts either, mostly because he's staying closer to the line of
scrimmage. But after the catch Smith has been a handful, breaking three tackles just last week and picking up extra yards with it. He's not fast, but he's
faster than Pitts, and for at least last week and Week 2 it changed the calculus for how the Falcons divvied up targets.

TEXANS: Have had a bundle of troubles with tight ends, giving up an 84% catch rate and 6.76 YAC/reception to the position, both bottom-six in the league.
</item 200>
=== END ITEM id=6ad0584ed13199ac ===
