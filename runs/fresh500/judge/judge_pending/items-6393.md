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

This file has 2 items.

=== ITEM id=b9662befc8a89d29 ===
Gold sentences and facts:
Sentence 0: That's four touchdowns for Purdy alone, and San Francisco is pouring it all on the Cowboys.
  Fact 0.0: Purdy alone has four touchdowns.
  Fact 0.1: San Francisco is pouring it all on the Cowboys.
Sentence 1: However, Purdy's been at his worst when pressured (like most quarterbacks), completing 50% of his throws for 6.7 yards per attempt with a gaudy 15.9% off-target rate.
  Fact 1.0: Purdy has been at his worst when pressured.
  Fact 1.1: Most quarterbacks have been at their worst when pressured.
  Fact 1.2: Purdy completes 50% of his throws when pressured.
  Fact 1.3: Purdy averages 6.7 yards per attempt when pressured.
  Fact 1.4: Purdy has a gaudy 15.9% off-target rate when pressured.

Retrieved items:
<item 1>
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
</item 1>

<item 2>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
WILSON: His numbers when pressured don't look bad over the course of the season, but they're weighted by his numbers against the Raiders in Week 1. In his past
three games when he threw a lot against Washington, Miami and Chicago, Wilson completed 56.4% of his passes when pressured for 8.0 yards per attempt with a
better-than-most 5.1% TD rate and a great off-target rate of 2.6%. Of those numbers, only his off-target rate is somehow better when pressured than not
pressured; the rest are all much better when he has time. He shouldn't have much time this week.

DEEP BALL: The Jets are also pretty good versus throws of 15-plus Air Yards, giving up just a 40.7% completion rate with four interceptions and an in-context
low number of 23.1 yards per grab (seventh-best).
</item 2>

<item 3>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
The Cowboys wound up paying the price through the air for playing a ton of zone coverage instead. It was suggested by a friend that they didn't want to get
burned by long runs by Christian McCaffrey. I guess that worked. The combination of the 49ers defense running hot and the Browns offense figuring to get stuffed
should make for at least a game script for Purdy to have decent numbers. I'm not making the mistake again of benching Purdy -- I'd start him over Trevor
Lawrence, Geno Smith and Jared Goff.

LAST WEEK: Took on one of the toughest pass rushes in football and slayed them for four touchdowns on just 24 pass attempts. Of his seven incompletions, one was
dropped, two were batted at the line of scrimmage, another was a throwaway and two more were defensed. Purdy was off-target on 0.0% of his throws.
</item 3>

<item 4>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
In his NFL career, Walker has thrown specifically to wide receivers on 71.2% of his throws, which basically the only good thing you can take away from this
paragraph.

COOPER: In effectively 30 career games without Dak Prescott, Derek Carr or Deshaun Watson on the field (meaning he played with a backup), Cooper has 13
touchdowns (seven from Brissett) and seven with 100-plus yards (four with Brissett). More importantly, Cooper had at least 15 PPR points in 13 of the 30 games
(six with Brissett), so 43% of the time.

BRISSETT VS WALKER: Comparing their play over the past four seasons, Brissett had a considerably higher completion rate (63% to 57.5%) with a lower interception
rate (1.7% to 4.8%) and lower off-target rate (10.3% to 18.9%).
</item 4>

<item 5>
Why is Brock Purdy called Mr. Irrelevant? Story behind 49ers QB's nickname explained (Sportskeeda, 2023-10-10T22:30:20+00:00)
He hasn't been spectacular this season, but at least he's starting games at the highest level.

3. Malik Willis, Tennessee Titans, Pick 86 - D

Willis is the QB2 or QB3 in Tennessee, depending on who you ask. That's interesting, considering that some draft analysts thought him the most naturally gifted
QB in the 2022 Draft class. Unfortunately, he is fighting a losing battle in Tennessee, as the franchise drafted the highly rated Will Levis to take his place.
A "D" grade might even be generous.

4. Matt Corral, Carolina Panthers, Pick 94 - E

The Panthers have mainly ignored Coral as they elected to trade up to number one for Bryce Young in the 2023 Draft. This tells you about the franchise's faith
in the Ole Miss alum. Coral left the franchise ahead of his sophomore season.

5.
</item 5>

<item 6>
Prisco's Week 12 NFL picks: Jaguars beat Texans in AFC South battle, Saints get key divisional win vs. Falcons (CBSSports.com, 2023-11-23T21:30:38+00:00)
Jake Browning starts, but we have no real idea what he can do. The Steelers defense is good. We know that. The Steelers fired offensive coordinator Matt Canada
this week to hopefully liven up the offense. Kenny Pickett needs to play better now. He will here as the Steelers take it.

Pick: Steelers 23, Bengals 21

Sunday, 1 p.m. ET (CBS, Paramount+)

This is for first place in the division, with the Texans owning the Jaguars in recent years, winning 10 of 11 and blowing them out earlier this year. But the
Jaguars got back on track last week and Trevor Lawrence played well. That will continue here as the Jaguars take command of the division.

Pick: Jaguars 27, Texans 23

If you want a more analytical approach to your NFL picks, then I highly suggest that you check out the SportsLine Projection Model, which has been on fire this
year.
</item 6>

<item 7>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
THE JETS: Have given up over 16 Fantasy points to a quarterback ONCE all season -- Dak Prescott in Week 2. The other three they faced, including Josh Allen in
Week 1 and Patrick Mahomes last Sunday, were under 16 Fantasy points.

PASS RUSH: The Jets tend to get to the quarterback without blitzing (19.5% blitz rate is bottom-five), getting some pressure on 41.6% of their snaps so far this
year, which is third-best in the league. And it's been consistent -- their only "low" game was at Dallas and they still bugged Prescott 32.5% of the time.
That's a lot.

O-LINE: Denver's front five allows the sixth-highest pass rush pressure rate this year at 39.5%. The Bears had pressure on 32.3% of their dropbacks against
Denver last week, their second-highest of the season (they did blitz a bunch).
</item 7>

<item 8>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
He's been so consistent and the 49ers are so loaded, but this is just one of those rare matchups where there's too much downside to buy into Purdy. After
ranking him high early in the week I've moved him behind Anthony Richardson, Jordan Love and Trevor Lawrence, but still ahead of Joe Burrow, Dak Prescott and
Daniel Jones.

LAST WEEK: Purdy's been a find ever since the 49ers put him on the field but last week he executed their offense flawlessly. Seriously -- he missed on one
throw. And for the second time this season, Purdy threw a pass that was ruled a lateral for a touchdown, robbing his Fantasy managers of precious points. Of
course, it helped that he played Arizona, a defense that has taken a step back in pressuring quarterbacks.
</item 8>

<item 9>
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
</item 9>

<item 10>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
PURDY: Has hit at least 20 Fantasy points in 8 of his 9 regular-season starts, and it really should be 9 for 9 because of that first touchdown that was ruled a
lateral back in Week 2. If you include the two playoff games he completed, Purdy has delivered at least 20 in 9 of 11 games. And in 5 of those 9 he hit at least
23 Fantasy points including each of his past two games.

COWBOYS: Dallas' defense lost top cornerback Trevon Diggs and they're still red hot. They lead the league in pass rush pressure rate this season (55.6%) and
they're in the top-10 in blitz rate (31.9%). It's that pressure that's helped the Cowboys rank in the top-five in completion rate allowed (57.4%), passing
touchdowns allowed (two) and missed tackles on pass plays (just five, that's best in football).
</item 10>

<item 11>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
Especially when you face a defensive coordinator who says, ‘You show me you can beat me throwing the ball outside the numbers — best of luck, and to do that,
you are going to have to take a five-step drop and I’m going to have Myles Garrett chasing you every play.'”

Advertisement

• Kansas City Chiefs: Is the explosive passing game gone for good?

What I think: The Chiefs have never scored less per game on offense through six games or a full season since Patrick Mahomes became their quarterback. They have
also never enjoyed larger average point differentials (9.8 per game), because their defense is so much better. I think the pass offense will become slightly
more explosive as Mahomes gets reps with his receivers, but I’m not expecting a huge shift.

The Chiefs are averaging 9.5 plays per touchdown drive when starting at least 70 yards from the opponent’s goal line, per TruMedia.
</item 11>

<item 12>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
Easy peasy!

Start 'em 10.0-7.00 6.99 - 5.01 5.00 - 0 Sit 'em

Both teams had a week of rest, so don't treat this like a typical Thursday game. But do expect the Cowboys defense to keep the pressure on Geno Smith and a
Seattle offense that's struggled to gain consistency over the last month. Smith actually did OK completing passes last week when pressured (60% completion rate)
but not at an efficient level (5.4 yards per attempt). Just two QBs have exceeded 250 yards and four QBs have thrown multiple touchdowns against Dallas this
year; I don't like Smith's chances to do either, which hurts any upside case for any Seahawks receiver. By the way, Curtis Samuel was the first receiver to get
100 yards on the Cowboys this year, and it took him 12 targets and 9 catches to get there.
</item 12>

<item 13>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
Weekly Breakdown MATCHUP @ HOU HOU -3.5 O/U 47 OPP VS QB 10th PROJ PTS 17.8 QB RNK 10th YTD Stats PAYDS 2199 RUYDS 266 TD 21 INT 4 FPTS/G 20.4 There's no
denying that he is now among the most efficient quarterbacks in the league. He's top five among qualifying quarterbacks in completion rate at 68.3%, he's first
in TD rate at 6.3%, he's fourth in off-target rate (7.8%) and he's clearly worked out his issues with his offensive line because he's landed the fourth-longest
time-to-throw average (3.14 seconds). And yet he's done this without firing downfield a ton (32nd in passing ADOT at 6.7 yards)!
</item 13>

<item 14>
Prisco's Week 12 NFL picks: Jaguars beat Texans in AFC South battle, Saints get key divisional win vs. Falcons (CBSSports.com, 2023-11-23T21:30:38+00:00)
Dak Prescott plays well again. Cowboys roll.

Pick: Cowboys 32, Commanders 16 (Result: Cowboys 45-10)

Thursday, 8:20 p.m. ET (NBC, fubo)

This is a huge division game for two teams that have had a good rivalry over the past decade. The Seahawks are coming off a bad loss to the Rams, while the
49ers are coming off two dominant victories. Geno Smith is banged up, so his health is key. The 49ers have the look of a Super team again. They show it here.

Pick: 49ers 28, Seahawks 19 (Result: 49ers 31-13)

Friday, 3 p.m. ET (Amazon Prime Video)

This Friday game the day after Thanksgiving isn't what it was expected to be with the Jets being an offensive disaster.
</item 14>

<item 15>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Purdy was off-target on 0.0% of his throws.

FANTASY: Has hit at least 20 Fantasy points in 9 of his 10 regular-season starts, and it really should be 10 for 10 because of a touchdown that was ruled a
lateral back in Week 2. If you include the two playoff games he completed, Purdy has delivered at least 20 in 10 of 12 games. And in six of those 10 he hit at
least 23 Fantasy points including each of his past three games.

BROWNS: Have played the least amount of zone coverage snaps of any team in football this season, and they've done it consistently. There isn't a game this
season where they've played even 65% of zone coverage snaps, and there have been only three quarters when they've called more than 70% of their snaps in zone
coverage.
</item 15>

<item 16>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
His off-target rate in the fourth was 9.1%, which was closer to what he had averaged in his first three games (13.6%).

BRONCOS: Have allowed season-best Fantasy numbers to each of the past three quarterbacks they've played this season. They're a terrific matchup for anybody
right now. Remember this when we talk about the Jets.

COMMANDERS: Sport a slightly below-average pass rush pressure rate thanks to only one game all year with a rate over 30% (52.7% at Denver, and Wilson still had
a great game even if you take away a Hail Mary touchdown catch). They rank seventh in sacks (13) and 13h in pressures (53), which again floats around league
average.

BEARS: Rank league-worst in pass rush pressure rate allowed at 47.4% of their snaps -- nearly one out of every two drop backs is pressured.
</item 16>

<item 17>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
COLLINS: It's minor but Collins does see a higher target per route run rate against man coverage (25%) than zone (22.2%). He also has a higher catch rate
(87.5%) and higher receiving average (23.3) against man than zone (65.4% and 17.8). However, he's run nearly four times as many routes against zone coverage
compared to man.

MATCHUPS: It's also worth pointing out that Collins' two really big games came in Week 2 (vs. Indianapolis) and Week 4 (vs. Pittsburgh), both teams that rank in
the bottom-10 in Fantasy points allowed to wide receivers. The Saints are in the top half.

STROUD: Has been outstanding against man coverage all year, completing a higher rate of passes (67.6%) for 3.5 more yards per attempt (11.1) than versus zone
(7.6).
</item 17>

<item 18>
North Texas vs. SMU odds, props, predictions: Red hot Mustangs could overpower not-so-Mean Green (Sporting News, 2023-11-07T21:01:59+00:00)
North Texas betting news: There’s no 'D' in Mean Green

This will be a challenge for North Texas because SMU possesses a top-10 defense, allowing foes only 0.251 points per play; which only stiffens (to 0.185) when
the Ponies play at home.

The North Texas defense is 12th from the D-I basement, giving up 0.501 ppp; and an even looser 0.533 on the highway.

SMU’s 20th-rated offense (0.483) sharpens to a ridiculous 0.662 at home—the only squads more efficient in their own yards are USC (0.780), LSU (0.762), Oregon
(0.712) and Washington (0.690).

The definition of élite.

Until he had two passes picked off last Saturday in a 38-20 defeat to UTSA, junior QB Chandler Jones had thrown 262 passes through seven games with 19 TDs and
no interceptions.
</item 18>

<item 19>
Cowboys vs. 49ers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-08T22:47:03+00:00)
49ers 35, Cowboys 10

10:47 p.m. TOUCHDOWN — Purdy hits Kyle Juszczyk for the 49ers' fifth touchdown of the night. That's four touchdowns for Purdy alone, and San Francisco is
pouring it all on the Cowboys.

End of third quarter: 49ers 28, Cowboys 10

10:43 p.m. — San Francisco is moving the ball inch-by-inch now, and the 'Niners are a yard away from making this a 25-point game.

10:38 p.m. — The 49ers are on the verge of entering the red zone after a 19-yard catch by Jauan Jennings. Purdy is up to 242 yards to go along with his three
touchdowns.

10:32 p.m. INTERCEPTION — Prescott heaves it downfield under pressure and it's intercepted by Tashaun Gipson.
</item 19>

<item 20>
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
</item 20>

<item 21>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Plus the Browns just saw the Cowboys play 90% of their snaps in zone coverage and Purdy cooked them like BBQ chicken.

PURDY: Has been sensational against both man and zone coverages this season. His completion rate and yards per attempt are noticeably higher against zone, but
five of his seven passing touchdowns have come versus man coverage. However, Purdy's been at his worst when pressured (like most quarterbacks), completing 50%
of his throws for 6.7 yards per attempt with a gaudy 15.9% off-target rate. These stats are actually better than they were last week.

BROWNS: Rank third in pass rush pressure rate at 41.5% and blitz at an above-average 29.3% rate. Granted, the Cowboys ranked higher than that last week and got
beat anyway.
</item 21>

<item 22>
Why is Brock Purdy called Mr. Irrelevant? Story behind 49ers QB's nickname explained (Sportskeeda, 2023-10-10T22:30:20+00:00)
Coral left the franchise ahead of his sophomore season.

5. Bailey Zappe, New England Patriots, Pick 137 - C-

Mac Jones' backup plays for the worst Patriots team of the past twenty years. It's not a dream spot for the Western Kentucky alum.

6. Sam Howell, Washington Commanders, Pick 144 - B

Howell is the franchise quarterback for the usually trigger-happy Washington Commanders franchise. This shows that the Commanders' new ownership group has faith
in Howell's ability to quarterback the team. He gets a positive grade for that sole reason.

7. Chris Oladokun, Pittsburgh Steelers, Pick 241 - F

Oladokun is yet to make a start in the NFL. He'll be rated an F until he changes that. However, that won't be on the team that drafted him, as he was waived by
the Steelers a while ago.

8.
</item 22>

<item 23>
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
</item 23>

<item 24>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
They also blitz at about the league average rate. In theory this should not be a difficult matchup for Prescott, but

KELLEN MOORE: Prescott's QB coach and/or playcaller for the prior five seasons will be coaching the Chargers offense on Sunday, but he's sure to have spilled
the beans on Prescott's tendencies. We've seen offensive coordinators come back to wreck their old teams all the time and could see it again on Sunday.

FANTASY: The only quarterback to not get at least 22 Fantasy points against the Chargers was Raiders rookie Aidan O'Connell.
</item 24>

<item 25>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
They are gaining more than 15 yards on just 11 percent of pass plays, down from 21 percent through six games last season and 19 percent for 2022 overall. Jalen
Hurts, A.J. Brown, DeVonta Smith and Dallas Goedert are still on the team, so I’m inclined to trust the production will return. But there’s also a lingering
fear defenses have caught up to aspects of the Eagles’ scheme. Does Philly have a counterpunch?

Advertisement

Exec comment: “People are going to crush Hurts and the offense. They are just churning the clock so much. It just feels like they are imposing their will on
teams through the run game and through their short passing and it just hasn’t taken off from an explosive passing standpoint, so when they play a team that can
move the ball on them through the air, it presents some challenges.”
</item 25>

<item 26>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Only Joshua Dobbs, who ran for 55 yards, has scored double-digit Fantasy points against the Niners (18 points). Not that the Cowboys have been tested much --
Daniel Jones, Zach Wilson and the Patriots QBs are the other guys they've man-handled.

O-LINE: San Francisco has allowed a pass rush pressure on 36.4% of their snaps, which sounds like a lot but it's just a shade worse than league average. That
number is weighted by the Giants' decision to blitz on 84.6% of Purdy's dropbacks in Week 2, creating an inflated pass rush pressure rate. Despite the Giants'
efforts, Purdy still threw for 310 yards and two touchdowns in a game he didn't have Brandon Aiyuk in.

COWBOYS: Have become one of the most aggressive defenses in the league, ranking third from the bottom in zone coverage snaps.
</item 26>

<item 27>
Why is Brock Purdy called Mr. Irrelevant? Story behind 49ers QB's nickname explained (Sportskeeda, 2023-10-10T22:30:20+00:00)
Eight quarterbacks were selected before Purdy in the 2023 NFL Draft. Their names are Kenny Pickett (Pittsburgh Steelers), Desmond Ridder (Atlanta Falcons),
Malik Willis (Tennessee Titans), Matt Corral (Carolina Panthers), Bailey Zappe (New England Patriots), Sam Howell (Washington Commanders), Chris Oladokun
(Pittsburgh Steelers) and Skylar Thompson (Miami Dolphins). As you can tell, the "Mr. Irrelevant" of this Draft has had, by far, the best NFL career so far from
the bunch.

Which way should Giants next year? Fire up our 2024 NFL Draft Simulator to get NY back in contention

The 2022 NFL Draft's Mr. Irrelevant is the franchise QB of one of the best teams in the NFL, the San Francisco 49ers. Since breaking into the starting lineup,
Purdy has made a mockery of his "Mr. Irrelevant" tag.
</item 27>

<item 28>
Why is Brock Purdy called Mr. Irrelevant? Story behind 49ers QB's nickname explained (Sportskeeda, 2023-10-10T22:30:20+00:00)
Irrelevant" tag. The Iowa State University alum was the first Mr. Irrelevant to make a forward pass in a regular season game successfully, and it has been up
from there.

Purdy finished his rookie season with five consecutive regular-season victories, completing a 10-game winning streak by San Francisco to close the season. He
carried on his regular season form to the postseason, leading the 49ers to an NFC Championship Game against the Philadelphia Eagles. Unfortunately, Purdy got
hurt in the game, as the 49ers fell just short of a Super Bowl LVII appearance.

So far, Purdy has started the 2023 NFL season where he left off, opening the season with a 5-0 record. The San Francisco 49ers are the only franchise currently
unbeaten in 2023 alongside their NFC foes, the Philadelphia Eagles. No quarterback has done better than Brock Purdy in his Draft class.
</item 28>

<item 29>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
They're also top-five in yards per catch (7.1). These numbers are even more amazing when you realize tight ends have averaged 8.8 targets per game against the
Niners this season, third-most in football. Tyler Higbee and Darren Waller were completely humbled, but Zach Ertz had 11 PPR points last week and nearly caught
a touchdown. Pat Freiermuth did catch a touchdown in Week 1 to earn him seven PPR points.

Sit Him (Lineup Decisions) Projections powered by Sportsline Brock Purdy QB SF San Francisco • #13

Age: 24 • Experience: 2 yrs. It's safe to expect Purdy to feel a lot of pressure against the Cowboys, and throwing in man coverage behind it could create some
havoc that could speed up Purdy.
</item 29>

<item 30>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
And truthfully, the only quarters they've actually played heavy zone have been at the end of blowout wins over the Giants and Jets. If they keep that up they'd
look completely different than in their playoff meeting against Purdy in January when they played heavy zone for nearly 86% of their snaps.

PURDY: Has been sensational against both man and zone coverages this season. His completion rate and yards per attempt are noticeably higher against zone, but
four of his five passing touchdowns have come versus man coverage. However, Purdy's been at his worst when pressured (like most quarterbacks), completing 48.6%
of his throws for 5.6 yards per attempt with a gaudy 18.9% off-target rate.

LAST YEAR IN THE PLAYOFFS: The Cowboys pressured Purdy on 48.5% of his drop backs despite blitzing just 21.2% of the time.
</item 30>

<item 31>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
The only rush defense metrics they're not top-five in are Defensive Rush EPA (just below league average), yards before contact per rush (0.88 yards, they're
sixth), yards after contact per rush (2.80, just above league average). They even lead the NFL in fewest missed tackles. Tony Pollard had an 8-29-0 rushing stat
line against them last week.

WHAT ABOUT THROUGH THE AIR? Even though the 49ers see the fifth-most RB targets per game, they're better than league average in catch rate allowed (75%) and
top-10 in both yards per catch (5.7) and YAC/reception (6.10) allowed to running backs. Pollard caught 4 of 5 passes for 35 yards last week.

P.J. WALKER: Has thrown 17.2% of his career pass attempts to running backs.
</item 31>

<item 32>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Weekly Breakdown MATCHUP @ LAC DAL -2.5 O/U 51 OPP VS QB 21st PROJ PTS 18.9 QB RNK 15th YTD Stats PAYDS 1061 RUYDS 45 TD 5 INT 4 FPTS/G 13.8 Trusting Prescott
is a tall task, even in what looks like a favorable matchup. The Cowboys might pivot to a slower approach with Tony Pollard handling the run game more than he
has been over the past couple of games. That could take pressure off of Prescott, but it doesn't mean he'll unload statistically. I'd rather start Sam Howell,
Jared Goff and Matthew Stafford.

LAST WEEK: A nightmare scenario as Prescott tried to get aggressive on downfield throws early and missed until he hit KaVontae Turpin for a 26-yard touchdown.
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
Cowboys vs. 49ers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-08T22:47:03+00:00)
The Cowboys' offense looked very much like it did in last season's playoff exit -- uncomfortable and out of sorts. Dallas was sluggish through the first half of
the game, and the night unraveled quickly when Dak Prescott threw three interceptions in the second half. It got out of hand so quickly that Sam Darnold entered
the game for the 49ers with more than 12 minutes remaining.

For Prescott and the Cowboys, questions about whether they can get over the hump against the class of the NFC will persist. While their wins have been dominant,
Dallas already sits two games behind the Eagles in the NFC East.

The 49ers are rolling right along, with all of their major offensive weapons now healthy and the defense living up to its billing as well. San Francisco, now
5-0, doesn't face a team with a winning record until Week 10, though the Browns, Vikings and Bengals are far from automatic wins for Kyle Shanahan's team.
</item 34>

<item 35>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
However, he is nowhere near as impressive when he's pressured, completing 48.1% of his throws for a weak 4.3 yards per attempt.

Start 'em 10.0-7.00 6.99 - 5.01 5.00 - 0 Sit 'em

Start Him (Lineup Decisions) Projections powered by Sportsline Brock Purdy QB SF San Francisco • #13

Age: 24 • Experience: 2 yrs. Weekly Breakdown MATCHUP @ CLE SF -7 O/U 37 OPP VS QB 1st PROJ PTS 16.5 QB RNK 11th YTD Stats PAYDS 1271 RUYDS 24 TD 11 INT 0
FPTS/G 23.4 I thought Purdy would have a hard time last week against a defense that pressured the quarterback and played a lot of man coverage.
</item 35>

<item 36>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
The Jets would have taken possession with barely more than a minute remaining, no timeouts and Zach Wilson behind center facing a ferocious Eagles pass rush.
Was having Hurts pass in a situation when gaining a first down is unlikely the smart play under the circumstances?

“Are coaches not willing to go against the slight statistical benefit that WPA (win probability added) provides?” the exec asked. “Is it no longer OK to let
your defense win the game when it clearly has a huge talent/performance advantage? This Eagles game was 14-12, not 37-35.”

Critics attuned to the trend toward aggressiveness pounce when teams pass up chances to go for the kill. Coaches know team owners tend to be fans, not football
strategists. They know owners listen to these criticisms. That can provide an incentive to make the aggressive play, to go down swinging.

“Everybody thinks they are playing Brady, Manning or Rodgers in two-minute,” a veteran coach said.
</item 36>

<item 37>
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
</item 37>

<item 38>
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
</item 38>

<item 39>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Then Prescott HAD to throw deep to try and climb back into the game and got sloppy on two of his interceptions (a third bounced off of Michael Gallup's hands).
He didn't even play the last 12 minutes of the game and the Cowboys got blown out.

THIS SEASON: Prescott's completion rate is fine (69.4%) and his off-target rate is low (8.1%). So what's the problem? Prescott's ADOT is 6.5, ranking 28th among
33 qualifying quarterbacks. He's actually second-to-last in pass attempts of 10-plus Air Yards; only Daniel Jones has thrown fewer. And the scary part is that
his ADOT was over a yard lower (5.4) going into last week's game, so the Cowboys tried to let him air it out and the plan completely backfired.
</item 39>

<item 40>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
The Eagles come to mind after falling 20-14 to the Jets.

Most would agree teams have gotten smarter in their handling of fourth-down situations, going for it when it makes sense, instead of punting almost out of
habit. Making the aggressive play to win can absolutely be the smart play, regardless of results. It’s progress when teams seriously wrestle with these
questions, not just on fourth down, but in all aspects of their strategy.

But when the Eagles tossed a killer interception on third-and-9 from their own 46-yard line while protecting a 14-12 lead against the Jets with two minutes left
in the fourth quarter, a longtime NFL exec reached out with a question: “Have we come too far with coaches wanting to ‘win’ the game instead of sometimes being
more traditional?”

His point: Philadelphia could have run the ball on third-and-9, then punted from around midfield.
</item 40>

<item 41>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
That figure was 7.8 in Mahomes’ first year as the starter and has climbed every season since. It’s a testament to the Chiefs’ adaptability, but also a
reflection of plummeting explosive play rates.

Exec comment: “Yeah, it looks harder for them on offense until Mahomes finds (Travis) Kelce on every major third down, every major two-minute play, every major
touchdown. Kansas City has the luxury of their best players being their toughest players. Chris Jones is a very tough player. Kelce is a very tough player.
Mahomes is a very tough player. You wonder why they win the games? Because the games are won by the toughest teams most of the time.”

• Philadelphia Eagles: Has Jalen Hurts regressed? Where are the explosive pass plays?

What I think: Explosive passing is down through most of the league, including for the Eagles.
</item 41>

<item 42>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
LAST WEEK: Was the benefactor of Dak Prescott taking what the Patriots defense gave him, mostly utilizing Ferguson as a short-area target to fire the ball to
when the pressure was quick off the snap. But there were a couple of throws where Prescott read the defense well and found Ferguson for pretty good gains. All
told Ferguson led the Cowboys with seven targets and seven catches for 77 yards in three quarters of work.

THIS WEEK: The 49ers figure to unleash its pass rush on Prescott with zone coverage behind it, which only makes sense given how Prescott has handled the pass
rush pressure this year. It should mean more short throws for Ferguson.

49ERS: Are tops in football in catch rate allowed to tight ends (48.6%) and YAC/reception allowed (1.29 yards). They're also top-five in yards per catch (7.1).
</item 42>

<item 43>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
• San Francisco 49ers: What do they have in Purdy?

What I think: Let’s start with what the 49ers do not have in Purdy. They do not have an AFC North-certified, weatherproof Ben Roethlisberger clone able to
overpower the elements, break away from defensive linemen and thrive in the conditions Purdy faced against Cleveland. What they do have is a good, young
quarterback well-suited to run Kyle Shanahan’s offense at a high level by making quick decisions when given time to find open receivers.

Exec comment: “The 49ers knew they needed a good quarterback to win the Super Bowl, and they knew they could help Purdy be that. Give him a great receiving
tight end, two good receivers and a great halfback who fits the system, and they’ll get someone open on every pass play. But then Deebo Samuel gets hurt,
Christian McCaffrey gets hurt, and now we don’t have as many guys open.
</item 43>

<item 44>
Why is Brock Purdy called Mr. Irrelevant? Story behind 49ers QB's nickname explained (Sportskeeda, 2023-10-10T22:30:20+00:00)
8. Skylar Thompson, Miami Dolphins, Pick 247 - D

Thompson is the third-string QB for the Miami Dolphins heading into 2023. He could be eligible for a Super Bowl ring if the Dolphins go all the way.

9. Brock Purdy, San Francisco 49ers, Pick 262 - A+

Arguably the best "Mr. Irrelevant" of all time. If Brock Purdy stays healthy in San Francisco, he can become one of his generation's finest QBs. We know it's
cliché at this point, but we might have the next Tom Brady right in front of us!

Deebo Samuel or Odell Beckham Jr.?
</item 44>

<item 45>
NFL DFS picks Week 15: Best sleepers, value players for FanDuel, DraftKings, SuperDraft lineups (Sporting News, 2023-12-13T20:32:00+00:00)
All player values are from DraftKings, FanDuel, and SuperDraft. All stats are from NFL.com and Pro Football Reference.

NFL DFS Picks Week 15: QB sleepers, values for DraftKings, FanDuel, SuperDraft

Brock Purdy, 49ers at Cardinals (DK: $6,800 | FD: $8,400 | SD: 1.2x)

We usually don't feature players with salaries higher than $6,200 on DK and $8,000 on FD, but $6,800 on DK just seems like a massive value for the MVP
frontrunner. Purdy has been scorching, with 57.9 DK points over San Francisco's past two games and at least 23.8 in five of the Niners' past six. The Cards rank
among the 10 most generous defenses to QBs on DK, so we're all over the young gunslinger in the desert this weekend.
</item 45>

<item 46>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
In their past three games, they gave up 4.1 yards per rush to the Ravens (just 6.3% of their runs went 10-plus yards), 7.8 yards per rush to the Steelers thanks
to a long TD run by Jaylen Warren (23.8% of their runs went 10-plus yards) and 4.6 yards per rush to the Broncos (18.5% of their runs went 10-plus yards).
Playing more snaps because the Browns offense has been inept isn't the reason for it either because they struggled with the run in the first half against all
three teams (over 5.3 yards per carry allowed against each). It's silly to say the Rams passing game is struggling when Matthew Stafford just threw four
touchdowns, but Cooper Kupp looked like he played hurt last week and Puka Nacua didn't look that much better.
</item 46>

<item 47>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Only one pass has been dropped on third down. It's been a drain on his Fantasy production.

PRESSURE: Lawrence is neither getting good pass protection nor thriving while under pressure. Statistically he's a mix of average and bad with his 45.7%
completion rate, 6.7 yards per attempt and 14.3% off-target rate when defenders get near him. But the worst number is his EPA per dropback of minus-0.72; only
Jimmy Garoppolo, Deshaun Watson and Ryan Tannehill are worse there. That means he's hurting his team more than helping when pressured. And to tie in this point
with the prior one, he also happens to be among the least-blitzed quarterbacks on third downs this year.
</item 47>

<item 48>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
O-LINE: It's possible that injuries that go as far back as to Week 2 along with some declining play from Tyler Biadasz and Terence Steele could be contributing
factors for Prescott's low ADOT. He doesn't want to get hit, so he's getting the ball out as fast as he can. Even against the 49ers he sped up his motion and
overshot those targets. He's just not as comfortable and the offense isn't adjusting well enough.

CHARGERS: Traditionally play a good amount of zone coverage but have changed it up more often this season and used more man-to-man, including versus Miami in
Week 1. But despite some headliners in the front seven and 16 sacks in their past three games, the Chargers rank fourth-worst in pass rush pressure rate at
29.5% this season. They also blitz at about the league average rate.
</item 48>

<item 49>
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
</item 49>

<item 50>
Why is Brock Purdy called Mr. Irrelevant? Story behind 49ers QB's nickname explained (Sportskeeda, 2023-10-10T22:30:20+00:00)
San Francisco 49ers franchise QB Brock Purdy is arguably the best quarterback in the 2022 NFL Draft class. The 2022 Mr. Irrelevant has had a dream start to his
NFL career, remaining unbeaten and being one of the better young shot callers in the league. But why is Purdy known as "Mr. Irrelevant" if he was pivotal for
the 49ers?

Well, Mr. Irrelevant is the nickname given to the final pick of the NFL Draft. The Mr. Irrelevant title has been a staple of NFL Drafts since the 1976 Draft.

70% Win (110-25-1) 70% Win (110-25-1) 70% Win (110-25-1) Unlock Free tips from our Experts Get Picks Now

Grading Brock Purdy's draft class: How many QBs have done better than the 49ers QB so far?

Eight quarterbacks were selected before Purdy in the 2023 NFL Draft.
</item 50>
=== END ITEM id=b9662befc8a89d29 ===

=== ITEM id=ec6a31e13db47145 ===
Gold sentences and facts:
Sentence 0: The highly anticipated criminal trial for Sam Bankman-Fried, former CEO of bankrupt crypto exchange FTX, started Tuesday to determine whether he’s guilty of seven counts of fraud and conspiracy.
  Fact 0.0: The highly anticipated criminal trial for Sam Bankman-Fried started on Tuesday.
  Fact 0.1: Sam Bankman-Fried is the former CEO of bankrupt crypto exchange FTX.
  Fact 0.2: The trial is to determine whether Bankman-Fried is guilty of seven counts of fraud and conspiracy.
Sentence 1: But “all of that, all of it, was built on lies,” Rehn declared to the jury.
  Fact 1.0: Rehn declared to the jury that all of that, all of it, was built on lies.
Sentence 2: And after Bankman-Fried left Jane Street, the high-frequency trading firm where the former billionaire got his start in finance after MIT, he persuaded Yedidia to join him as a trader at Alameda and then as a developer at FTX.
  Fact 2.0: Bankman-Fried left Jane Street.
  Fact 2.1: Jane Street is a high-frequency trading firm.
  Fact 2.2: The former billionaire got his start in finance at Jane Street, after MIT.
  Fact 2.3: Bankman-Fried persuaded Yedidia to join him as a trader at Alameda.
  Fact 2.4: After the Alameda role, Bankman-Fried persuaded Yedidia to join him as a developer at FTX.
Sentence 3: The prosecution painted Bankman-Fried as someone who knowingly committed fraud to achieve great wealth, power and influence, while the defense countered that the FTX founder acted in good faith, never meant to commit fraud or steal and basically got in over his head.
  Fact 3.0: The prosecution painted Bankman-Fried as someone who knowingly committed fraud to achieve great wealth, power and influence.
  Fact 3.1: The defense countered that the FTX founder acted in good faith.
  Fact 3.2: The defense countered that the FTX founder never meant to commit fraud or steal.
  Fact 3.3: The defense countered that the FTX founder basically got in over his head.

Retrieved items:
<item 1>
Is Sam Bankman-Fried a bad ‘man’ or a good ‘boy’? Lawyers swap opening statements before first witnesses take the stand (Fortune, 2023-10-04T23:32:53+00:00)
“One year ago, it looked like the defendant was on the top of the world,” began Thane Rehn, a prosecutor for the government, in his opening statement. The
former CEO of FTX oversaw a supposedly thriving crypto exchange, jetted between international locales, and hobnobbed with celebrities like Tom Brady and Larry
David. He repeatedly emphasized to customers that their money was safe and secure.

But “all of that, all of it, was built on lies,” Rehn declared to the jury. “Behind the curtains, he was not what he appeared to be.” What followed was a
roughly 30-minute story that repeatedly emphasized how Bankman-Fried allegedly stole customer funds to facilitate his jet-setting lifestyle, donate millions to
political candidates, and finance risky bets.

The key to his alleged scheme? Alameda Research, a crypto hedge fund he also owned, argued Rehn.
</item 1>

<item 2>
Sam Bankman-Fried was a terrible boyfriend (The Verge, 2023-10-10T23:50:21+00:00)
It was that Ellison’s calculations assumed Alameda could borrow $1.8 billion in normal dollars and $1.5 billion in crypto from FTX. The spreadsheet makes this
clear with a row labeled “FTX borrows,” which Ellison said were customer funds.

Meanwhile, echoing Bankman-Fried and Ellison’s romantic relationship, FTX was keeping cozy private ties with Alameda yet publicly holding it at arm’s length. On
January 14th, 2022, Bankman-Fried tweeted, “We’re launching a $2b venture fund: FTX Ventures!” Those funds came from Alameda, Ellison testified. But
Bankman-Fried didn’t want to go public with the source of the funds. He said he thought Alameda’s brand was less good, and he didn’t want his name associated
with it. Alameda also bought Robinhood shares for Bankman-Fried, who moved them to a vehicle called “Emergent Fidelity Technologies” to avoid association with
Alameda.
</item 2>

<item 3>
Sex, Signal messages, and sabotaging FTX's code: SBF execs and Bahamas roommates tell all in court (Cnbc | World Business News Leader,
2023-10-06T20:17:00+00:00)
Witness Adam Yedidia answers questions during Sam Bankman-Fried fraud trial over the collapse of FTX, the bankrupt cryptocurrency exchange, at Federal Court in
New York City, October 5, 2023, in this courtroom sketch. Jane Rosenberg | Reuters

Two of Sam Bankman-Fried's former friends from MIT, who also worked at crypto exchange FTX while living with the company's founder in the Bahamas, took the
stand in a Manhattan courtroom this week to testify against their former classmate, confidant, and boss — a man who allegedly ran a crypto empire that defrauded
thousands of customers out of billions of dollars. Gary Wang, the lesser-known co-founder of FTX, was asked by Assistant U.S. Attorney Nicolas Roos on Thursday,
"Did you commit financial crimes while working at FTX?" "Yes," responded Wang.
</item 3>

<item 4>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
Jacquelyn has been on the ground at the Southern District of New York courthouse, listening in to the trial in the same room as Bankman-Fried, so there was lots
to talk about.

TechCrunch+

TC+ subscribers get access to in-depth commentary, analysis and surveys — which you know if you’re already a subscriber. If you’re not, consider signing up.
Here are a few highlights from this week:

Inside the SBF trial: Rebecca and Jacquelyn report on the second day of the SBF and FTX trial. The prosecution painted Bankman-Fried as someone who knowingly
committed fraud to achieve great wealth, power and influence, while the defense countered that the FTX founder acted in good faith, never meant to commit fraud
or steal and basically got in over his head.
</item 4>

<item 5>
In the end, the FTX trial was about the friends screwed along the way (The Verge, 2023-10-26T12:00:00+00:00)
That was before he realized FTX had stolen customer funds — at which point, he resigned.

Gary Wang, the co-founder of FTX and Alameda Research and another college roommate. He took the stand after Yedidia and sang like a canary about the secret
privileges he’d created for Alameda in the FTX code.

Nishad Singh, a longtime family friend, who copped to what sounded an awful lot like classic embezzlement. He said he’d backdated transactions on FTX to help
create doctored balance sheets to show to investors. He pleaded guilty to six charges, including wire fraud, money laundering, and conspiracy counts around his
political donations.

Caroline Ellison, Bankman-Fried’s ex-girlfriend. She told us about the seven phony balance sheets she’d created. She was clear: Alameda took customer funds;
Bankman-Fried knew about it and even invested them against her advice.

Joe Bankman, Bankman-Fried’s father.
</item 5>

<item 6>
Sex, Signal messages, and sabotaging FTX's code: SBF execs and Bahamas roommates tell all in court (Cnbc | World Business News Leader,
2023-10-06T20:17:00+00:00)
Sam Bankman-Fried, the founder of bankrupt cryptocurrency exchange FTX, is seen during a hearing as a U.S judge revoked his bail, at a courthouse in New York,
U.S., August 11, 2023 in this courtroom sketch. Jane Rosenberg | Reuters

$65 billion line of credit

For months, Bankman-Fried has known that Wang and Ellison, who were integral members of his personal and professional inner circles, had turned on him. Both
pleaded guilty in December and have since been cooperating with the U.S. attorney's office in Manhattan. Wang's testimony, which stretched into Friday, was
given under a cooperation agreement with the government. Ellison is expected to take the stand under a similar arrangement.

U.S.
</item 6>

<item 7>
Sex, Signal messages, and sabotaging FTX's code: SBF execs and Bahamas roommates tell all in court (Cnbc | World Business News Leader,
2023-10-06T20:17:00+00:00)
Ellison is expected to take the stand under a similar arrangement.

U.S. District Judge Lewis Kaplan presides as Gary Wang testifies during the fraud trial of Sam Bankman-Fried over the collapse of FTX, the bankrupt
cryptocurrency exchange, at Federal Court in New York City, U.S., October 6, 2023 in this courtroom sketch. Jane Rosenberg | Reuters

Born in China, Wang moved to the U.S. at age 7, and grew up in Minnesota before going to the Massachusetts Institute of Technology to study math and computer
science. He worked at Google after college. Wang, who first met Bankman-Fried during high school at a summer camp, owned 10% of Alameda, while his boss owned
the other 90%. Wang told the court about the advantages that Alameda received by having code baked into FTX's software that allowed special access to the crypto
exchange.
</item 7>

<item 8>
Sex, Signal messages, and sabotaging FTX's code: SBF execs and Bahamas roommates tell all in court (Cnbc | World Business News Leader,
2023-10-06T20:17:00+00:00)
That was all done by Bankman-Fried, he testified. In early 2020, Wang said he discovered for the first time Alameda's negative balance exceeded FTX's revenue,
an indication that Alameda was taking customer funds. Wang said he brought this to Bankman-Fried's attention several times. In late 2021, Wang discovered
Alameda had withdrawn $3 billion from its $65 billion line of credit. Wang's compensation was a base salary of $200,000 per year plus stock. He owned roughly
17% of FTX. Even though they were co-founders, "ultimately it was Sam's decision to make" when there were disagreements, he said.
</item 8>

<item 9>
SBF’s trial starts soon, but how did he — and FTX — get here? (TechCrunch, 2023-10-01T14:00:29+00:00)
SBF’s trial has started, this is how he and FTX got here

The highly anticipated criminal trial for Sam Bankman-Fried, former CEO of bankrupt crypto exchange FTX, started Tuesday to determine whether he’s guilty of
seven counts of fraud and conspiracy. And as one former federal prosecutor put it: “The odds seem to be stacked against him at this point.”

The 31-year-old co-founded FTX in 2019; within a few years the once third-largest crypto exchange’s valuation hit $32 billion at its peak. It’s now trying to
claw back any funds to distribute to creditors.

But how did the once third-largest crypto exchange get here?

Before FTX, Bankman-Fried co-founded crypto-trading firm Alameda Research in 2017. He co-founded FTX in 2019 as a complement to Alameda, to help bring in
revenue and liquidity for the trading arm.
</item 9>

<item 10>
The jury finally hears from Sam Bankman-Fried (The Verge, 2023-10-28T00:12:41+00:00)
Then, Nishad Singh, about a month after founding Alameda Research. Finally, Caroline Ellison.

Not having a risk team, when you are any kind of financial anything, is certainly a choice

Though Bankman-Fried was the CEO, and also the majority owner, he wanted to be clear: he did not supervise Wang’s direct work. Anyway, after a bunch of wildly
successful arbitrage — 50 percent to 100 percent annualized returns, per his testimony — he decided to found a cryptocurrency exchange, FTX. He figured he’d
fail; that there was only a 20 percent chance of success. Bankman-Fried did not define what he expected the time period to be on this estimate, but arguably 20
percent was a much higher chance of success than FTX would enjoy once Alameda dipped into the customer deposits.

By the way, because he was such a good guy, Bankman-Fried made a point of “periodically” handling support tickets himself.
</item 10>
=== END ITEM id=ec6a31e13db47145 ===
