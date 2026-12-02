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

=== ITEM id=a9d6d5caaa9e66e1 ===
Gold sentences and facts:
Sentence 0: 10:20 p.m. — Pittsburgh kills off the Nieto penalty, but seconds after going back to even strength, Letang picks up a cross-checking minor.
  Fact 0.0: At 10:20 p.m., Pittsburgh killed off the Nieto penalty.
  Fact 0.1: Seconds after Pittsburgh went back to even strength, Letang picked up a cross-checking minor.
Sentence 1: 7:14 p.m. PENALTY – On the very first play of the game, Ole Miss's o-line is called for a false start.
  Fact 1.0: At 7:14 p.m., a penalty was called.
  Fact 1.1: The penalty was on the very first play of the game.
  Fact 1.2: Ole Miss's o-line was called for a false start.

Retrieved items:
<item 1>
Michigan sign-stealing scandal winners and losers, from Jim Harbaugh to Tony Petitti (Sporting News, 2023-11-11T22:50:13+00:00)
Will Harbaugh finally take the parachute to the NFL? Those are questions bound to come up at the end of the 2023 season.

BENDER: Michigan will need Jim Harbaugh against Ohio State

Big Ten

This is the fourth football scandal in less than a calendar year.

Three former Iowa football players and a student manager were charged in an illegal sports wagering scandal. Several student-athletes face allegations of
placing bets on games in which they played in. Northwestern coach Pat Fitzgerald was fired on July 10 after a hazing investigation into the program. Fitzgerald
is suing the university for wrongful termination. Michigan State fired Mel Tucker on Sept. 27 after allegations of sexual misconduct from Brenda Tracy, a
speaker on sexual assault awareness.

Now, Michigan has a scandal on the field, and they countered with allegations that Ohio State and Rutgers leaked Michigan's signs to Purdue in last year's Big
Ten championship game.
</item 1>

<item 2>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
9:35 p.m. — The Saints stop the Jaguars on third down, forcing yet another punt.

9:32 p.m. — Two completions, two first downs for the Jaguars. Most importantly, Kirk and Engram both got out of bounds, stopping the clock. The Jaguars have all
three timeouts with under two minutes to go.

Jaguars 14, Saints 6

9:29 p.m. — Field goal! Grupe hits his second field goal of the night, and the Saints add another three points to their score.

9:29 p.m. — New Orleans electing for the points, as Grupe comes out for a 35-yard attempt.

9:26 p.m. — The third down struggles continue for the Saints. Carr scrambles on third-and-eight, but only picks up three yards. It's clear that Carr and his
receivers aren't quite on the same page.
</item 2>

<item 3>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
8:34 p.m. — Rust opening the scoring for the Penguins to start the year has become a trend. The winger has potted the first goal in the team's opener in each of
the last three seasons.

8:30 p.m. — Moments after the Rust tally, Crosby nearly doubles the Penguins' lead on a breakaway, but his backhand attempt was stuffed by Mrazek's pad.

Penguins 1, Blackhawks 0

8:29 p.m. — GOAL! Right after the Penguins killed off the Eller minor, Pittsburgh gets on the board first courtesy of Bryan Rust. Kris Letang throws a shot on
net that Rust tips up and over the shoulder of the Blackhawks goaltender. It was not originally called a goal on the ice, but after review, it's 1-0 Penguins
with 12:56 remaining in the frame.
</item 3>

<item 4>
Bears vs. Panthers live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-11-09T23:04:33+00:00)
— And now this one is officially over. The Bears pick up their third win of the season, while Carolina drops to 1-8 and faces more tough questions about Bryce
Young and the offense.

11:08 p.m. — Bagent hits Mooney for the first down on 3rd & 7, and the Panthers now won't be able to stop the clock.

11:06 p.m. — Pineiro's attempt is SHORT from 59 yards out. The gamble fails for Frank Reich. The Panthers will hope to get the ball back.

11:04 p.m. — Young is very nearly intercepted on 3rd & 10, and the Panthers say they've seen enough of the offense. Eddy Pineiro is attempting a 59-yard field
goal to tie the game.

11:00 p.m. — Miles Sanders gets himself wide open on fourth down to extend the drive.
</item 4>

<item 5>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
It was Paulson Adebo that punched the ball out. New Orleans gets the ball right back at their own 41-yard line.

8:33 p.m. — Missed field goal! Grupe pushes his attempt to the right, and the Saints come up with nothing on their opening drive. The rookie has now missed
three of his last five kicks.

8:33 p.m. — Jacksonville blitzes on third-and-seven and the pressure forces Carr to throw the ball away. New Orleans will have to settle for a 51-yard field
goal attempt by rookie Blake Grupe.

8:29 p.m. — Carr uses his legs to pick up another first down and get across midfield. The Saints QB certainly isn't known for scrambling, but he gets the job
done by rolling out to his right and rushing for a gain of 10 yards.

8:28 p.m.
</item 5>

<item 6>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
Bedard was as advertised in his NHL debut. The Chicago rookie led all players on his club in shots on goal, recording five in his first game on 11 shot
attempts. His 21:29 time on ice was second to only Seth Jones, as Chicago head coach Luke Richardson did not hold the 18-year-old back. He did struggle in the
faceoff dot, winning just two of 13 draws, but it was a strong first impression at the NHL level.

For the Penguins, the third period struggles from last season have seemingly carried over to start this year. Last year, Pittsburgh finished tied for the most
losses after taking a lead into the third period. The crew followed that trend on Tuesday night, letting a 2-1 lead to start the final frame slip away.

Bedard and the Blackhawks are back in action on national TV tomorrow, as Chicago heads to Boston for a Wednesday night date with the Bruins.

MORE: Watch Blackhawks vs.
</item 6>

<item 7>
Michigan sign-stealing scandal winners and losers, from Jim Harbaugh to Tony Petitti (Sporting News, 2023-11-11T22:50:13+00:00)
That ruling showed Petitti is not afraid to take on one of the Big Two within the conference. In a letter to Michigan, Petitti tried to dispel those notions.
Via The Athletic's Nicole Auerbach:

“The Conference does not play favorites among its members, nor does it take actions towards its members based on prejudgment or bias. Failing to act under the
extraordinary circumstances here could lead other Conference members to reasonably conclude that the conference has chosen to favor the University over all
other members.”

Tony Petitti, in letter to Michigan, says that the school initially refused to consent to the Big Ten obtaining the spreadsheet and other documents from the
NCAA related to its investigation.



Also makes point to say he's not playing favorites. pic.twitter.com/OgTvTNY1QI — Nicole Auerbach (@NicoleAuerbach) November 10, 2023

Most speculation pinned a potential Harbaugh suspension at two games knowing that the regular-season finale against No.
</item 7>

<item 8>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
Williams threw another interception on the following drive, the first time he had ever thrown three picks in a single game in his career, and Notre Dame again
cashed in the turnover for seven more points.

Late in the fourth quarter, with USC desperately trying to stay in the game, Watts recovered a fumble after a reception by Mario Williams and raced it into the
end zone. Following that turnover, with his team trailing 48-20, Lincoln Riley pulled the starters. The backup running back fumbled the ball on USC's final
drive, forced by — guess who — Watts, and Notre Dame ran down the clock from there.

"Just thank you to all my teammates," Watts said after the game. "None of that would have happened without them. All the pressure they brought, the good
coverage down the field."

In a season in which so much has been made of USC's defensive woes holding back the offense, it was the other way around on Saturday.
</item 8>

<item 9>
Ole Miss vs. Georgia live score, updates, highlights from Week 11 college football game (Sporting News, 2023-11-11T22:23:02+00:00)
6 p.m. – The Rebels are ready.

5:30 p.m. – Will we see Brock Bowers return for his final home game? The tight end is a game-time decision but could return after a high ankle sprain sustained
a month ago.

No. 19 out for warmups pic.twitter.com/tXyTEzATk7 — Brooks Austin (@BrooksAustinBA) November 11, 2023

5:15 p.m. – The weather in Athens is anything but ideal for a top-10 matchup. It'll be in the 40s with a chance of rainfall throughout the evening. But is that
better for the Dawgs? Last time ESPN's College Gameday was in town for a crucial SEC matchup, Georgia beat Tennessee on a rainy afternoon. Kirby Smart and his
crew seem to only get better in rough weather.

What channel is Ole Miss vs. Georgia on today?
</item 9>

<item 10>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
With it being fourth down, McManus comes out for a field goal.

9:38 p.m. — Interception! Marcus Lattimore comes up with a massive play for the Saints, picking off Lawrence down inside the 10-yard line with just 34 seconds
to go in the half. Lawrence was looking for Agnew, but Lattimore dove in front of the receiver for the pick. The officials are going to review to see if
Lattimore maintained possession, otherwise it may be an incomplete pass.

9:36 p.m. — Fake punt! Not so fast! Pederson dips into bag of tricks and calls for the fake punt. Logan Cooke connects with Tim Jones for a 17-yard gain, and
the Jaguars keep possession. That took some stones on Pederson's part, but it pays off, giving Lawrence and the offense a chance to find the end zone before the
end of the half.

9:35 p.m.
</item 10>

<item 11>
Michigan sign-stealing scandal winners and losers, from Jim Harbaugh to Tony Petitti (Sporting News, 2023-11-11T22:50:13+00:00)
According to ESPN.com, Stalions allegedly purchased tickets to more than 35 games involving Big Ten and potential CFP opponents.

Photos also surfaced os a person who resembles Stalions on the Central Michigan sideline during the Chippewas' opener against Michigan State on Sept. 1. Central
Michigan has yet to confirm who that person was, another layer to a wild Stalions story that has supplied endless meme and conspiracy material on social media.

Stalions might be the fall guy who saved Michigan from further wrath from the Big Ten and NCAA or the reason the Wolverines' national championship season
unraveled. That fate is yet to be determined, but at minimum he will be one of those controversial names we'll never forget, like Harvey Updyke and Nevin
Shapiro.

Jim Harbaugh

On one hand, Harbaugh could serve his second suspension within one season and further NCAA punishment could be coming down the line.
</item 11>

<item 12>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
7:54 p.m.: USC will begin its next drive at its own 33 with 6:38 left in the first quarter.

7:53 p.m.: The Fighting Irish will be forced to punt the ball away after Estime rushed for only a yard and Hartman's next pass was incomplete out to Rico Flores
Jr.

7:51 p.m.: Estime fights his way a yard past the first-down marker for a pickup of 11 to kick off Notre Dame's drive. He then catches a pass for four yards to
set up a second-and-6.

7:47 p.m.: The Trojans get the connection between Williams and Tahj Washington, but the wide receiver is stopped three yards shy of the first-down marker to
bring out the punting unit. Notre Dame fair catches the punt at its own 14.

7:46 p.m.: Following a rush of four by Williams, USC is called for a snap infraction to bring up a second-and-11.
</item 12>

<item 13>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
Can't say the same against the run as the Redbirds rank in the bottom five in pretty much every single run defense metric except yards after contact per rush
(where they're league average). A running back has scored 17 or more PPR points in four of their past five against the Cardinals, and eight in 12 games have hit
at least 15 PPR points. With Pickett nursing an ankle injury we could see the Steelers run the ball aplenty.
</item 13>

<item 14>
Michigan conquers Ohio State again, but the story is far from over for 2023 Wolverines (Sporting News, 2023-11-25T23:20:56+00:00)
"For the big boys, for Blake, for myself, that's music to our ears that he has the confidence in us to go get the extra yard or two yards. That's who we are."

Michigan played to win the game. Ohio State, not so much. The Buckeyes settled for a 52-yard field goal late in the first half, which Jayden Fielding missed
wide left.

Even when Ohio State tied the score at 17-17 with 6:08 left in the third quarter on an up-tempo drive that featured eight straight run plays and a TreVeyon
Henderson touchdown, Michigan answered. The Wolverines scored on every drive in the second half – three field goals and a touchdown.

"It goes back to how they prepare, how they attack things and how they work," Moore said. "I would be doing them a disservice if I went out there and was
conservative."

Say what you will about the adults who were involved in the in-person scouting scandal.
</item 14>

<item 15>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
Foye Oluokun makes a house call off the deflection ‼️ #JAXvsNO on Prime Video

Also available on #NFLPlus https://t.co/89nUeCngbn pic.twitter.com/6dwZB25nxD — NFL (@NFL) October 20, 2023

10:12 p.m. — An interesting play call for the Jaguars on third down just now. Needing six yards at their own 29, the call from the sidelines is a draw, and
Etienne Jr. comes up less than a yard short of a first down. Pederson elects not to go for it, and the Jaguars will punt away. Jacksonville is playing a
dangerous game, letting New Orleans stick around.

Jaguars 17, Saints 9

10:06 p.m. — Field goal! Grupes improves to three of four on the night, booting a 42-yarder.
</item 15>

<item 16>
Michigan sign-stealing scandal winners and losers, from Jim Harbaugh to Tony Petitti (Sporting News, 2023-11-11T22:50:13+00:00)
Penn State-Ohio State (5.3), Colorado-Oregon (5.2) and Ohio State-Notre Dame (5.1) make up that list. Michigan-Penn State should join that list on Saturday, but
the intrigue around The Game this year could double all of those games.

Last year's matchup drew an 8.05 with 17.1 million viewers. Michigan won the last two meetings and has a chance to win three in a row in the rivalry for the
first time since 1995-97. Ohio State is No. 1 in the College Football Playoff rankings. Harbaugh (2-5) and Day (1-2) both have losing records in this rivalry
matchup, and the Big Ten East, CFP and perhaps national championship are on the line.

Will this game draw a 10 Nielsen rating and 20 million viewers? It's not out of the question, and there will be enough WWE-like promos leading up to this game
to get both fan-bases frothing.
</item 16>

<item 17>
Ole Miss vs. Georgia live score, updates, highlights from Week 11 college football game (Sporting News, 2023-11-11T22:23:02+00:00)
7. The Dawgs have showed no signs of slowing down, scoring 31 answered points against Ole Miss.

He's still HIM



Watch live on ESPN#GoDawgs pic.twitter.com/B5aa6zGpOV — Georgia Football (@GeorgiaFootball) November 12, 2023

9:48 p.m. – With his 51-yard run to help wrap up the third quarter, Kendall Milton sets a career-high in single-game rushing yards. He has 127 yards entering
the final frame.

End of third quarter: Ole Miss 14, Georgia 38

9:37 p.m. – Dart is down after combining with Zion Logue and Daylen Everette. He enters the injury tent and is replaced by Spencer Sanders.

Ole Miss 14, Georgia 38

9:32 p.m. FIELD GOAL – Peyton Woodring adds three for the Bulldogs with a 27-yard field goal, his first attempt of the night.

9:29 p.m.
</item 17>

<item 18>
Michigan didn't need Jim Harbaugh against Penn State, but Ohio State is a different game (Sporting News, 2023-11-11T21:32:44+00:00)
McCarthy is a leader. Corum (26–145, 2 TDs) and Edwards (10-52, TD) can grind on anybody. The defense now has allowed just 7.5 points per game.

But the Wolverines will not be able to beat Ohio State the same way they beat Penn State. That 20-yard box will stretch across the entire country, and it
requires a coach ready to make those legacy-defining decisions. The Buckeyes have Heisman Trophy candidate Marvin Harrison Jr., and he was the separator when
Ohio State beat Penn State 20-12 on Oct. 21. The Buckeyes have a top-five defense, too, and all of the back-and-forth rage between those rivals will reach a
1970s pitch – 1973 for those who know – as they barrel toward another 11-0 vs. 11-0 showdown at the Big House.

Who is the good guy? Who is the villain?
</item 18>

<item 19>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
Rust gets the Penguins their first of the season 🚨 pic.twitter.com/RKNyaJT0LD — B/R Open Ice (@BR_OpenIce) October 11, 2023

8:28 p.m. — It's a strong showing from the top PP unit for the Blackhawks, but Bedard and Co. can't capitalize on the man advantage. Chicago had four shots on
goal, including a Bedard one-timer that was stopped by the pad of Mrazek.

8:26 p.m. — Penguins forward Lars Eller is called for goalie interference, as he clips the leg of Petr Mrazek in the crease. The Blackhawks head to the first
power play of the game about five minutes into the period.

8:23 p.m. — Through the first four minutes, it's been a back-and-forth affair. Neither team have been able to sustain much pressure. Most of Chicago's shot
attempts have been from the outside, making it easy on Tristan Jarry.
</item 19>

<item 20>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
The Saints have been held without a touchdown through the first three quarters, but are knocking on the door with third-and-one.

10:32 p.m. — Rayshawn Jenkins take a bad penalty in the end zone for the Jaguars, hitting Foster Moreau late on an incomplete pass. The Saints move up to just
two yards out.

10:31 p.m. — Taysom Hill gets the call on back-to-back plays for the Saints. Taking it himself each time, he picks up gains of one and five to move the chains.

10:26 p.m. — Allen continues to be aggressive on fourth down. After a Kamara catch comes up two yards short, he takes a handoff on fourth down and moves the
chains. New Orleans has the ball at the Jaguars' nine-yard line with just over two minutes to go in the quarter.

10:25 p.m.
</item 20>

<item 21>
Ole Miss vs. Georgia live score, updates, highlights from Week 11 college football game (Sporting News, 2023-11-11T22:23:02+00:00)
A dominant win over the Rebels surely inspires some confidence with two regular season games left. We'll see if the victory was enough to overtake Ohio State as
the top team in College Football Playoff rankings.

MORE: Watch Ole Miss vs. Georgia live with Fubo (free trial)

The Sporting News tracked live updates and highlights from Ole Miss-Georgia game.

Ole Miss vs. Georgia score

Q1 Q2 Q3 Q4 F Ole Miss 7 7 0 3 17 Georgia 14 14 10 14 52

Ole Miss vs. Georgia results, highlights from Week 11 game

(All times Eastern)

10:24 p.m. – That'll do it. The SEC East champions make a statement win against Ole Miss to extend its win streak to 27.

Ole Miss 17, Georgia 52

10:14 p.m. TOUCHDOWN – Still, there's no stopping the Dawgs.
</item 21>

<item 22>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
— Pete Thamel (@PeteThamel) November 9, 2023

Big Ten commissioner to miss College Football Playoff meeting Thursday

Tony Pettiti is set to be absent from the College Football Playoff meeting set to take place in Dallas on Thursday. That leads to further speculation that
punishment could be coming soon in Michigan's sign-stealing scandal.

Big Ten commish Tony Petitti will NOT be in Dallas for today’s @CFBPlayoff meeting. — Heather Dinich (@CFBHeather) November 9, 2023

Wednesday, Nov. 8

Ohio State denies having shared Michigan's play signals with Purdue

Ohio State coach Ryan Day was asked about the allegations that Ohio State had given information about Michigan's signs to Purdue before the Big Ten championship
game in 2022. He denied them forthright.

“I can tell you this right now that nobody here did any of that,” Day said, per the Columbus Dispatch.
</item 22>

<item 23>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
Penguins.

The game can be streamed through ESPN+, or with Fubo, which offers a free trial.

MORE: NHL predictions 2023-24: Awards, playoff projections, Stanley Cup pick

In Canada, Sportsnet will be bringing the action to TVs. TVA Sports also will have the game for the French-speaking audience. Cord cutters can catch the action
through Sportsnet+.

NHL Opening Night schedule 2023

The Blackhawks-Penguins game is sandwiched between two other opening night matchups.

The first game on the docket was a matchup between the Predators and the Lightning. Tampa Bay is starting this year without star goaltender Andrei Vasilevskiy,
who is expected to miss the first two months of the season after undergoing back surgery.

After the Blackhawks-Penguins contest, the Golden Knights vs. Kraken will wrap up the evening. Before the game in Vegas, the Golden Knights will hold a ceremony
to raise their 2023 Stanley Cup banner.

Tuesday, Oct. 10
</item 23>

<item 24>
Michigan sign-stealing scandal winners and losers, from Jim Harbaugh to Tony Petitti (Sporting News, 2023-11-11T22:50:13+00:00)
Helmet technology

CBSSports.com reported on Oct. 20 that the NCAA rules committee is giving teams the option of coach-to-player helmet communication to relay plays from the
sideline during bowl season this year. Tablets will inevitably follow, and here is the sliver of good that will come from this scandal.

It's about damn time. Death to sandwich-board playcalling, please. Bring on those playsheets where coaches simply have to cover their mouth. This is one
instance where emulating the NFL game is overdue.

Sherrone Moore

If Moore is going to be a head coach, then Saturday’s victory against the Nittany Lions was a fitting audition. The Wolverines rushed for 227 yards – including
32 straight run plays – in grinding out a top-10 victory at one of the toughest environments in the FBS at Beaver Stadium.

Moore was emotional - complete with NSFW language – in the aftermath.

Sherrone Moore filled in for Jim Harbaugh as Michigan's coach today.
</item 24>

<item 25>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
9:42 p.m.: Trading PI calls, as now Notre Dame is penalized for pass interference after Williams tried to find Rice on a deep shot down the middle. Morrison is
called for the penalty, his third of the night. USC moves back to its own 43.

9:40 p.m.: USC is called for its second offensive pass interference penalty, with Mario Williams being flagged after a 10-yard catch by Washington. The Trojans
will now have a first-and-25.

9:37 p.m.: Another short pass by Hartman, and Calen Bullock makes a great open-field play to tackle Ford after just a yard. Notre Dame punts, and Branch returns
it 21 yards up to his team's 43.

9:36 p.m.: Faison manages to get a yard on a short pass, then Love picks up four on the ground to set up a third-and-5 at the Notre Dame 30.

9:32 p.m.
</item 25>

<item 26>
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
</item 26>

<item 27>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
The second quarter will begin with Notre Dame on a third-and-4.

8:07 p.m.: Notre Dame will begin its drive at its own 36 after Devyn Ford returned the kickoff 28 yards.

8:04 p.m. USC scoring play: Three short plays by the Trojans, and the offense stalls at the Notre Dame 8, bringing up a fourth-and-5. Denis Lynch drills the
25-yard field goal to put USC on the board. Notre Dame 7, USC 3

8:02 p.m.: Michael Jackson catches a pass from Williams and heads up 12 yards, but Morrison is called for a personal foul that moves USC all the way up to the
Notre Dame 13 and gives the Trojans an automatic first-and-10.

8:01 p.m.
</item 27>

<item 28>
Chiefs vs. Packers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-12-03T23:00:04+00:00)
Should've been a pass interference. It wasn't, though. And now, Kansas City could be on the brink of losing.

11:22 p.m.: Whole lot of laundry left back on the field. Looked like Rashee Rice may have fumbled the rock while scampering down the field. However, he was
ruled down with contact. At which point Pacheco threw a punch at Nixon, prompting an ejection. Nice...

11:18 p.m.: Referees make a baffling unnecessary roughness call on Jonathan Owens, gifting the Chiefs an extra 20 yards. That could prove vital.

11:14 p.m.: FIELD GOAL! And it's good! Right down the middle! What a kick by Carlson. Packers lead grows back to eight.

Packers 27, Chiefs 19

11:12 p.m.
</item 28>

<item 29>
Michigan sign-stealing scandal winners and losers, from Jim Harbaugh to Tony Petitti (Sporting News, 2023-11-11T22:50:13+00:00)
ESPN reported that Big Ten coaches and athletic directors encouraged Big Ten commissioner Petitti to act last week, but that resulted in action before the NCAA
investigation concluded.

Do you wonder what the SEC and commissioner Greg Sankey privately think about all this? For the Big Ten, it is an ugly run of bad behavior on and off the field
for a conference that is welcoming four new members next season in Oregon, UCLA, USC and Washington.

To be determined

Michigan

Michigan is 10-0 and on track to meet No. 1 Ohio State for another blockbuster matchup in college football’s best rivalry. On the field, the Wolverines remain
on track for a third straight Big Ten championship and shot at the College Football Playoff.

But this is about more than football.

Will more penalties come from the Big Ten and NCAA as a result of the in-person scouting scandal that has not left the college football consciousness this
month? Will the Harbaugh-Petitti battle lead to an unsettling end for Michigan?
</item 29>

<item 30>
Ole Miss vs. Georgia live score, updates, highlights from Week 11 college football game (Sporting News, 2023-11-11T22:23:02+00:00)
Get up, 478.

Javon Bullard with the INT pic.twitter.com/BKFncvddTK — Dayne Young (@dayneyoung) November 12, 2023

Ole Miss 14, Georgia 28

8:22 p.m.TOUCHDOWN – Kendall Milton runs in the score! After review, his touchdown stands, and it's his fifth-straight game with one. The Dawgs take a
two-possession lead with only a few minutes until halftime.

Ole Miss 14, Georgia 21

8:07 p.m. TOUCHDOWN – Edwards runs in his second touchdown of the night! It follows a 41-yard connection from Beck to McConkey. Georgia takes its second
seven-point lead of the evening. Just less than 10 minutes remain in the first half.

Filthy route from Ladd McConkey🤧🤧
</item 30>

<item 31>
Ole Miss vs. Georgia live score, updates, highlights from Week 11 college football game (Sporting News, 2023-11-11T22:23:02+00:00)
9:29 p.m. – Forty-three yards for Dominic Lovett just might seal the deal for Georgia. His gain, and a personal foul against Ole Miss, sets the Bulldogs up
within the Rebels' red zone.

Ole Miss 14, Georgia 35

9:17 p.m. TOUCHDOWN – Milton takes it home again! His 33-yard touchdown extends Georgia's lead to 21. Nine minutes are left in the third quarter. Can Ole Miss
find some momentum and rally?

9:07 p.m. – He fakes it! Fraser Masin, the Ole Miss punter, run it himself for 24 yards to the 50. A personal foul pushes the Rebels back to their own 35, and
it's first and 25.

9:06 p.m. – Down goes Dart! CJ Allen reached the Rebels' quarterback for the sack.

End of second quarter: Ole Miss 14, 28

8:39 p.m.
</item 31>

<item 32>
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
</item 32>

<item 33>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
Jason Dickinson buries the crazy carom to give Chicago the late lead in Pittsburgh!#Blackhawks pic.twitter.com/rSxEzSnylC — Hockey Daily 365 l NHL Highlights &
News (@HockeyDaily365) October 11, 2023

10:36 p.m. — Mrazek records another sensational save, this time on Guentzel. Karlsson makes an excellent backhand pass down to Guentzel at the dot for a
one-timer, but Mrazek pushes over and snags the shot. He's been the best player on either side tonight.

Penguins 2, Blackhawks 2

10:31 p.m. — GOAL! We have a tied game in Pittsburgh as Guttman gets the equalizer for Chicago. He found a soft spot in the Penguins defense in the slot, gets a
pass from Jones and makes no mistake, beating Jarry by the glove. It's 2-2 with 9:55 left in regulation.
</item 33>

<item 34>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
However, left guard Emmanuel Pregnon is called for offensive holding, bringing the play all the way back and making it a second-and-20 for the Trojans.

8:27 p.m.: Williams rewards the decision to go for it, as he keeps the ball on an option and picks up eight yards up to the Notre Dame 38.

8:25 p.m.: This time, Lloyd's going backwards as DJ Brown makes an impressive solo tackle to bring him down three yards behind the line of scrimmage. USC punts
the ball away, but Notre Dame is called for running into the kicker, which sets up a fourth-and-1. The Trojans will go for it.

8:24 p.m.: Williams tries to connect with Rice on a deep shot after off-setting penalties reset the downs, but the two can't connect. Lloyd picks up seven yards
bouncing out to the right and beating two defenders to move into Notre Dame territory.

8:22 p.m.
</item 34>

<item 35>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
9:15 p.m. — Olave is the target again on third down, but Carr's pass attempt is broken up by Tre Herndon. The Saints have to punt the ball away as the second
quarter reaches the halfway point, with 7:17 left in the half.

9:12 p.m. — On the first offensive play of the drive, Carr dumps it off to Kamara, who runs for a gain of 21 yards.

9:10 p.m. — The New Orleans defense comes up with a big stop, forcing the Jaguars to a three-and-out. The Saints get the ball back unscathed after failing on
the fourth down attempt.

9:05 p.m. — The Saints cannot convert on fourth down, as Carr's pass attempt to Chris Olave is tipped away from the receiver. The Jaguars get the bal at their
own 44.

9:05 p.m.
</item 35>

<item 36>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
: False start moves USC back again, the second false start penalty on this drive. Williams finds Jackson for eight yards, but it brings up a fourth-and-9 and
the Trojans' offense stays out there. Notre Dame calls a timeout.

10:28 p.m.: Williams evades several defenders before eventually getting sacked for a loss of two. He then fires an incompletion as USC faces another crucial
third-down, this one from 12 yards out.

10:26 p.m.: A rush for a loss of one and a false start penalty backed up USC inside its own 5. Williams picks up six yards to set up a third-and-9 at the 11. He
then connects with Jackson for a 10-yard pass up the middle to keep the drive going with just under seven minutes to play.

10:23 p.m.: The past two special teams play have been dynamic, but this one is stopped up short as Branch is tackled at the USC 20.
</item 36>

<item 37>
Michigan didn't need Jim Harbaugh against Penn State, but Ohio State is a different game (Sporting News, 2023-11-11T21:32:44+00:00)
Who is the good guy? Who is the villain? Ohio State and Michigan locked in their answers a long time ago. More than 17 million people watched last year's
matchup – a 45-23 Michigan victory where Stalions' involvement continues to be scrutinized through a double-barrel Big Ten and NCAA investigation. Big Ten
commissioner Tony Petitti's ruling sent a shockwave through the conference Friday, mainly because the third game means Harbaugh will not be on the sideline for
The Game. Early forecasts say 20 million will tune in for The Game this year.

Will Harbaugh really not be there? That is for the courts to decide, but Moore’s comments suggest Harbaugh, president Santa Ono and athletic director Warde
Manuel are on a united front; consequences be damned in 2024 and beyond.

In the short term? The College Football Playoff committee could slide Michigan up to No. 2 now, and the debate with the Buckeyes and No.
</item 37>

<item 38>
College football odds, lines, schedule for Week 6: Texas, Alabama, Notre Dame among favorites in ranked games (CBSSports.com, 2023-10-01T22:41:50+00:00)
Georgia's two SEC victories have both required the Bulldogs to win in comeback fashion -- first at home against South Carolina in Week 3 and then at Auburn in
Week 5. Georgia is still the heavy favorite for its first ranked matchup of the season, but coach Kirby Smart and company shouldn't sleep on the Wildcats.
Kentucky's win against Florida in Week 5 saw running back Ray Davis take off for 280 yards and three touchdowns rushing, a mark that could have been much more
considering Davis eclipsed the 200-yard mark well before halftime.

No. 23 LSU (-6.5) at No. 21 Missouri: While LSU has already gone from a trendy CFP pick to a two-loss team, Mizzou finds itself looking to improve on an
impressive start that already includes a win against defending Big 12 champion and longtime former conference-mate Kansas State in Week 3. LSU is looking to
right the ship on defense after a pair of shaky defensive performances.
</item 38>

<item 39>
Ole Miss vs. Georgia live score, updates, highlights from Week 11 college football game (Sporting News, 2023-11-11T22:23:02+00:00)
Filthy route from Ladd McConkey🤧🤧



pic.twitter.com/4fXroDphi3 — PFF College (@PFF_College) November 12, 2023

Ole Miss 14, Georgia 14

7:59 p.m. TOUCHDOWN – It's Judkins again! He runs it in for four yards to tie up the game early in the second quarter. There was a flag on the play, but it was
on the Georgia defense for having 12 players on the field.

End of first quarter: Ole Miss 7, Georgia 14

Ole Miss 7, Georgia 14

7:45 p.m. TOUCHDOWN – All Georgia needs is a minute, and it's got another one on the board! Beck finds Ladd McConkey for a 29-yard touchdown. With 3:09 left in
the first frame, the Bulldogs have a seven-point lead.

7:40 p.m.
</item 39>

<item 40>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
It led to two fourth quarter touchdowns by New Orleans that tied the game with less than six minutes to go, and the momentum had fully shifted at Caesers
SuperDome to the home side.

That was until Christian Kirk came through for the Jaguars. After the two sides exchanged punts, the wide receiver broke loose for a 44-yard touchdown,
re-taking the lead for Jacksonville with 3:08 left to go.

The Saints nearly tied the game up in the final seconds of the game. Tight end Foster Moreau had a touchdown in his fingertips on third-and-goal, but he could
not come up with the catch. A pass to Chris Olave on fourth down was broken up, as the Jags held on for the win.

POWER RANKINGS: Where Saints, Jaguars check in among NFL's best teams entering Week 7

The Sporting News provided updates and highlights from Jaguars vs. Saints on Week 7 "Thursday Night Football."

Jaguars vs.
</item 40>

<item 41>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
10:01 p.m.: Williams finds Jackson open right over the middle for 10 yards and the first down. The Trojans keep the up-tempo moving, but he is sacked for a loss
of eight by Marist Liufau, dropping him back to the USC 44.

9:59 p.m.: A batted pass and a rush for four by Lloyd bring up a third-and-6 for the Trojans from their own 32. Notre Dame uses its first timeout of the half
before the Trojans can get that third-down play off.

9:58 p.m.: Williams comes out of the gate firing, hitting Washington on the sideline at the 38 for 13 yards and a first down.

9:58 p.m.: USC will start at its own 25.

9:53 p.m. Notre Dame scoring play: Hartman uncorks a deep ball down the middle of the field and finds the speedy Tyree on the run.
</item 41>

<item 42>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
8:01 p.m.: Singer makes a 13-yard catch, but he's called for pushing off Morrison and is flagged for offensive pass interference, backing the Trojans up to the
Notre Dame 39 and bringing up a first-and-25.

8 p.m.: Jones picks up three on the ground, then Williams dumps the pass off to Zachariah Branch, who races up for a pick up of seven yards for another first
down.

7:58 p.m.: Williams fires a strike up the middle to Dorian Singer to the Notre Dame 35 following a pickup of one on the ground by Jones, and the Trojan offense
is rolling.

7:56 p.m.: Williams is flushed out of the pocket and scrambles for a gain of 11. Notre Dame is called for a defensive holding penalty on the play as well that
adds to it for the Trojans, who have now moved all the way up to the Notre Dame 46.

7:54 p.m.
</item 42>

<item 43>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
8:55 p.m. — The Jaguars bring out a little razzle dazzle. Kirk takes a handoff, tosses it back to Lawrence and the QB finds Agnew for nine yards.

End of the first quarter: Jaguars 7, Saints 3

8:52 p.m. — Lawrence connects with Kirk for nine yards on third-and-three, and that's how the first quarter ends.

Jaguars 7, Saints 3

8:47 p.m. — Field goal! Grupe knocks down the 23-yard chip shot, and New Orleans is on the board with 1:26 left in the first quarter.

8:46 p.m. — Despite the excellent field position, the Saints cannot convert six yards out and instead have to settle for three points.

8:44 p.m. — A Kamara completion goes for seven yards, and the Saints have first-and-goal at the Jaguars six-yard line.

8:40 p.m. — Fumble!
</item 43>

<item 44>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
— GOAL! Perry finds Foligno for the empty net goal. The veteran line gave the Blackhawks the lead, and then the unit ices the game with 1:27 to go.

10:47 p.m. — Penguins head coach Mike Sullivan pulls Jarry for the extra attacker with over two minutes to go.

Blackhawks 3, Penguins 2

10:40 p.m. — GOAL! Chicago takes its first lead of the game thanks to Jason Dickinson. Nick Foligno drops a pass on a zone entry to Perry, who tries to get a
shot on net, but it deflects to the middle and Dickinson snaps it home. The Penguins, who struggled with third period leads last year, have given up three
unanswered and find themselves down one with 4:33 to go.
</item 44>

<item 45>
Michigan didn't need Jim Harbaugh against Penn State, but Ohio State is a different game (Sporting News, 2023-11-11T21:32:44+00:00)
Will Harbaugh be on the field before the end of the regular season? The Big Ten made a Friday ruling that will prohibit Harbaugh from being on the field for the
final three regular-season games as a result of the in-person scouting and sign-stealing scandal that led to the resignation of staffer Conor Stallions. ESPN
reported there will be a temporary restraining order hearing on Nov. 17 that will answer that question.

On the field, Michigan answered the question about its College Football Playoff. Sort of. The Wolverines proved they could beat Penn State (8-2, 5-2) in a
20-yard box. Neither team completed a pass of 20 yards or more. Michigan trailed 3-0 after the first quarter. The Wolverines had eight carries for 10 yards, and
Penn State's Abdul Carter set the tone with a jarring hit on Blake Corum that nearly resulted in a fumble.

Michigan took control with the running game.
</item 45>

<item 46>
Fantasy Football TE PPR Rankings Week 14: Who to start, best sleepers at tight end (Sporting News, 2023-12-07T22:14:00+00:00)
Seahawks

7 Isaiah Likely, Ravens vs. Rams

8 Cole Kmet, Bears vs. Lions

9 Jake Ferguson, Cowboys vs. Eagles

10 Dallas Goedert, Eagles @ Cowboys

11 Kyle Pitts, Falcons vs. Buccaneers

12 Gerald Everett, Chargers vs. Broncos

13 Evan Engram, Jaguars @ Browns

14 Brevin Jordan, Texans @ Jets

15 Tyler Conklin, Jets vs. Texans

16 Cade Otton, Buccaneers @ Falcons

17 Tanner Hudson, Bengals vs. Colts

18 Pat Freiermuth, Steelers vs. Patriots

19 Tucker Kraft, Packers @ Giants

20 Chigoziem Okonkwo, Titans @ Dolphins

21 Dawson Knox, Bills @ Chiefs

22 Jonnu Smith, Falcons vs. Buccaneers

23 Juwan Johnson, Saints vs. Panthers

24 Michael Mayer, Raiders vs.
</item 46>

<item 47>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
TOUCHDOWNS: Harris has zero. Somehow it gets worse: He has one carry inside the 15-yard line. The Steelers have run the second-fewest red-zone plays (18, one
more than New England) and second-fewest plays inside the 5-yard line (two, one more than New England). The Steelers have played four games! This is nuts.

RAVENS: Have yet to allow a rushing score to a running back this year. They've been otherwise solid against RBs, holding them to 4.0 yards per carry on the
season and roughly league-average in other metrics including missed tackles (15).
</item 47>

<item 48>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
get nothing generated and the drive ends in a three-and-out. Carr tried his first deep ball of the night, but it appeared Olave pulled up on the route,
increasing the frustration of the Saints QB.

10:42 p.m. — Once again, it's the Saints defense that comes through for New Orleans. The unit gets Lawrence to scramble twice, but the Jaguars can't come up
with a first down and are forced to punt. The only reason why the Saints are still in this game is because of Allen's defense.

Jaguars 24, Saints 16

10:38 p.m. — Touchdown! Hill, who got the Saints near the goal line, punches it in from a yard out, thanks to an excellent block from defensive lineman Khalen
Saunders. By far, the best drive of the night for New Orleans, and the offense converts on fourth down to six points.
</item 48>

<item 49>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
It's 2-2 with 9:55 left in regulation.

Tie game with less than half the period to go 👀 pic.twitter.com/uqB1Z2Bnol — B/R Open Ice (@BR_OpenIce) October 11, 2023

10:24 p.m. — The Blackhawks can't take advantage of a power play again, dropping to 0 for 4 tonight on the PP. Pittsburgh remains ahead 2-1 with 13:43 left in
the period.

10:20 p.m. — Pittsburgh kills off the Nieto penalty, but seconds after going back to even strength, Letang picks up a cross-checking minor. Chicago goes right
back to the man advantage.

10:19 p.m. — Corey Perry had not just one, but two point-blank chances in front of the Pittsburgh net, but he put the puck right into the midsection of Jarry
both times.

10:17 p.m.
</item 49>

<item 50>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
9:32 p.m.: Tyree returns the punt two yards up to the Notre Dame 25, where the Fighting Irish will begin their drive.

9:31 p.m.: USC goes three-and-out quickly, with Williams throwing an incompletion, a pass for a loss of four and another incompletion. Trojans still looking
lost on offense.

9:29 p.m.: Branch boots the 50-yard punt, but he's able to hop back on it and ensure USC retains possession. The Trojans will begin the drive from their own 30.

9:28 p.m.: Evans was injured on the play, and though he was able to walk off the field, he had to go to the blue tent. Hartman then throws a short pass to
Holden Staes for three and misses him on the third-down try, forcing out the punting unit after a three-and-out.

9:26 p.m.
</item 50>

<item 51>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
Chiefs

10 Breece Hall, Jets vs. Dolphins

11 Rhamondre Stevenson, Patriots @ Giants

12 Alvin Kamara, Saints @ Falcons

13 Isiah Pacheco, Chiefs @ Raiders

14 Brian Robinson Jr., Commanders @ Cowboys

15 Bijan Robinson, Falcons vs. Saints

16 Jonathan Taylor, Colts vs. Buccaneers

17 James Conner, Cardinals vs. Rams

18 D'Andre Swift, Eagles vs. Bills

19 Joe Mixon, Bengals vs. Steelers

20 Derrick Henry, Titans vs. Panthers

21 Rachaad White, Buccaneers @ Colts

22 Kyren Williams, Rams @ Cardinals

23 Alexander Mattison, Vikings vs. Bears

24 Gus Edwards, Ravens @ Chargers

25 Zach Charbonnet, Seahawks vs. 49ers

26 Javonte Williams, Broncos vs.
</item 51>

<item 52>
Colorado vs. UCLA live score, updates, highlights from Week 9 college football game (Sporting News, 2023-10-28T22:08:03+00:00)
– UCLA misses the field goal! RJ Lopez's 24-yard attempt hits the left upright and is no good. The Bruins keep a one-point lead with a 1:37 left in the second
quarter.

9:03 p.m. PENALTY – Shilo Sanders is ejected for targeting after a hit on Carsen Ryan. He will be out for the remainder of the game.

Shilo Sanders was disqualified for targeting after this hit pic.twitter.com/1EJ7IOdKKs — FOX College Football (@CFBONFOX) October 29, 2023

8:58 p.m. – Colorado goes three-and-out, unable to score on any turnovers. For UCLA, Garbers is back, and he takes a 17-yard run to the UCLA 37 for a first
down.

8:51 p.m. INTERCEPTION – Third times a charm! Collin Schlee, who came in for Garbers, is interception by Hunter.
</item 52>

<item 53>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
7:37 p.m.: Williams fires a strike to Brendan Rice for a pickup of 11 yards to pick up the first down, but he then over-shoots Lake McRee and is picked off by
Xavier Watts. Watts takes the ball all the way back to the USC 12.

7:35 p.m.: First offensive play of the game is a run up the middle by MarShawn Lloyd, but he picks up just a yard. Caleb Williams scrambles on the next play,
and gets out of bounds for no gain.

7:35 p.m.: USC will start with the ball at the 25.

7:29 p.m.: Just about time for the start of USC-Notre Dame. The stadium is dark as the fans welcome the Fighting Irish to the field.

7:03 p.m.
</item 53>

<item 54>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
'Tis the season for horrors, and the Jaguars left New Orleans surviving a late scare against the Saints on "Thursday Night Football." '

Jacksonville improved to 5-2 on the season, as Doug Pederson's crew held off a late comeback attempt from New Orleans, emerging with a 31-24 victory. The win
pushes the Jaguars' winning streak to four games, while the loss dropped the Saints' record to 3-4.

The Jaguars controlled a majority of the game, getting out to an early lead in the first half and entering the fourth quarter up 24-9. At the time, the Saints
offense was completely out of sync, as quarterback Derek Carr had just thrown a pick-six to Foye Oluokun and was struggling to connect with any of his key
weapons, outside of running back Alvin Kamara.

However, Trevor Lawrence and the Jags let the Saints stick around, failing to put away the opposition.
</item 54>

<item 55>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
He tries to find Evans up the middle, but Christian Roland-Wallace swats the ball out of Evans' hands to force the three-and-out.

8:31 p.m.: This time, Jones is halted almost as soon as he picked up the handoff from Williams, getting brought down by JD Bertrand for a loss of four and
giving the Fighting Irish the ball at their own 33.

8:31 p.m.: Jones is stopped a yard short on the third-down run, and the Trojans again face a fourth-and-1. The offense stays out on the field.

8:30 p.m.: Branch shows off his explosiveness, blazing ahead for 17 yards to set up a much more manageable third-and-3 at the Fighting Irish 31.

8:28 p.m.: Following an incompletion, Williams appeared to score a 38-yard rushing touchdown to tie the game at 10.
</item 55>

<item 56>
Bills vs. Bengals live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-05T23:47:00+00:00)
He's the lone analyst that picks the Bills to beat the Bengals.

Almost a Bengals sweep... 👀 pic.twitter.com/KDh3awFV2y — Sunday Night Football on NBC (@SNFonNBC) November 6, 2023

7:56 p.m.: Before the game, former punter Kevin Huber and former long-snapper Clark Harris are recognized on the jumbotron. The two are Cincinnati legends, with
Huber having played in the most games as a Bengal (216 games) and Harris ranking fourth (202 games). The two are the rulers of the jungle for the game.

7:45 p.m.: Rasul Douglas will be playing, but The Athletic's Joe Buscaglia is reporting Dane Jackson is getting more of the first-team snaps during warmups.

6:50 p.m.: As expected, Hamlin is officially listed as inactive for the game.

6:47 p.m.: Hamlin running out onto the field before the game.

6:29 p.m.
</item 56>

<item 57>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
USC's defense held Notre Dame to just 251 total yards of offense, 51 fewer than the offensive yards by the Trojans. Notre Dame was only three-for-10 on third
down compared to six-of-13 by USC. But a 5-0 turnover margin will be difficult for any team to overcome, and it frequently helped Notre Dame have only a short
field to work with. The Fighting Irish, on average, started drives at their own 47, while the Trojans began drives on average at their own 28.

Watts made the headline-grabbing plays, but a massive part of the Fighting Irish's defensive success came in the trenches. The defensive line by Notre Dame
tallied six sacks of Williams and three more hits as it frequently pressed the Trojan quarterback. Williams finished the game just 23-for-37 with 199 passing
yards with one passing touchdown and three picks.

The Sporting News tracked updates and highlights from Saturday's Week 7 game between USC and Notre Dame.
</item 57>

<item 58>
Ole Miss vs. Georgia live score, updates, highlights from Week 11 college football game (Sporting News, 2023-11-11T22:23:02+00:00)
The SEC East champs put on a show, to say the least. Georgia dominated against ninth-ranked Ole Miss, coming up with a 52-17 win to earn a date with Alabama in
the SEC Championship Game in December. All-American tight end Brock Bowers returned to the field for his final homestead only 26 days after TightRope surgery.
Starting against the Rebels, he had three catches for 34 yards, adding a touchdown in the fourth quarter. He missed just two games after suffering the high
ankle sprain against Vanderbilt on Oct. 14. Georgia didn't need him, though, as the running backs had themselves a night for both teams. Kendall Milton and
Daijun Edwards scored two touchdowns each as the Bulldogs finished with 300 rushing yards. Milton ended the night with a career-high 127 yards. For Ole Miss,
Quinshon Judkins scored the only two touchdowns and finished with 75 yards.
</item 58>

<item 59>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
First game, first point, first win.

Connor Bedard's debut did not disappoint on Tuesday, as the Chicago rookie helped the Blackhawks to a 4-2 win over the Penguins on opening night.

The Blackhawks rallied from a 2-0 deficit, scoring four unanswered goals to pick up the victory in Pittsburgh.

Bryan Rust opened the scoring for the Penguins in the first period, and a Sidney Crosby goal in the second doubled the Pittsburgh lead. However, Bedard helped
set up a Ryan Donato goal in the middle frame to get the Blackhawks on the board, picking up his first NHL point in the process.

In the third period, Cole Guttman potted the equalizer for Chicago early in the frame. With less than five minutes left in regulation, Jason Dickinson fired
home a shot from the slot that gave Chicago its first lead of the night. A Nick Foligno empty net goal sealed the deal for the Blackhawks.

Bedard was as advertised in his NHL debut.
</item 59>

<item 60>
Michigan’s Rivals Fume About Sign-Stealing: ‘This Was Damn Near Espionage’ (The New York Times, 2023-11-03T22:07:31+00:00)
The Big Ten does have the ability to act under its sportsmanship policy, but that doesn’t mean that it would want to act quickly or decisively before the NCAA
completes its entire investigation and allows Michigan a chance to respond to its findings.

This is an unprecedented situation; whatever Petitti decides to do (or not do) will set a precedent. The Big Ten itself doesn’t have investigators, so it needs
to rely upon the NCAA to do that part — and to determine who else was involved in the alleged scouting scheme. It’s not clear exactly what the coaches would
want the league to do to punish Michigan; banning the team from competing in the Big Ten championship, for example, would harm players who had nothing to do
with the sign-stealing apparatus.

A source briefed on the coaches’ call said Big Ten coaches are concerned about whether Michigan “should represent the Big Ten.”

“No matter what happens, if Michigan continues to move forward, the clouds will follow,” the source said.
</item 60>

<item 61>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
8:22 p.m.: Williams connects with Mario Williams right at the line of scrimmage to convert the third-and-4 at the USC 45.

8:21 p.m.: Jet sweep by Washington picks up 10 to the USC 35, following by a rush of six by Jones right up the middle. Trojans now have 47 yards on the ground
as they look to wake their offense up in the first half.

8:20 p.m.: USC will start its drive from its own 25.

8:16 p.m. Notre Dame scoring play: On a third-and-7, Hartman throws a short pass out to Mitchell Evans, who is stopped right away only for a gain of five. Notre
Dame is forced to settle for the 36-yard field goal, which Spencer Shrader successfully boots. Notre Dame 10, USC 3

8:14 p.m.
</item 61>

<item 62>
Ole Miss vs. Georgia live score, updates, highlights from Week 11 college football game (Sporting News, 2023-11-11T22:23:02+00:00)
7:22 p.m. – Quinshon Judkins gets into the end zone, but holding is called on Ole Miss. It takes over at Georgia's 15.

7:19 p.m. – Jaxson Dart completes pass to Caden Prieskorn for a 33-yard play. The Rebels enter Georgia's redzone at the five-yard line.

7:14 p.m. PENALTY – On the very first play of the game, Ole Miss's o-line is called for a false start.

6:50 p.m. – Beware the Rebs.

6:45 p.m. – Back to back to back. With Missouri's defeat of Tennessee, Georgia clinches the SEC East title for its third-straight and sixth time in seven
seasons.

6:35 p.m. – The celebs have arrived. On Georgia's sidelines are Bubba Watson, AJ Minter, Kelee Ringo and Stetson Bennett, to name a few.
</item 62>

<item 63>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
ET, 7 p.m. CT in Chicago.

The game is being played at PPG Paints Arena in Pittsburgh, Pa.

MORE: Ranking the NHL's top 50 players for the 2023-24 season

What channel is Blackhawks vs. Penguins on today?

TV Channel (U.S): ESPN

ESPN TV Channel (Canada): Sportsnet, TVA Sports

Sportsnet, TVA Sports Live stream (U.S.): ESPN+, Fubo

ESPN+, Fubo Live stream (Canada): Sportsnet+

ESPN has coverage of the Blackhawks vs. Penguins game on Tuesday evening. The Pittsburgh-Chicago contest is one of three games that the network has on opening
night.

ESPN's "A-team" will be on the call for Bedard's debut, as Sean McDonough (play-by-play), Ray Ferraro (analyst) and Emily Kaplan (reporter) will be the
broadcast team for Blackhawks vs. Penguins.
</item 63>

<item 64>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
However, the Blackhawks are challenging the play for offside. Marcus Pettersson had to reach for the puck along the blue line and it may have come out of the
zone.

9:27 p.m. — Jarry keeps the shutout going with two real strong saves on Johnson. A shot from the point was tipped by an unmanned Johnson at the top of the
crease. When that didn't go, he got a second whack at the loose puck, but Jarry stuck out the leg to make the stop.

9:23 p.m. — Reilly Smith, who was traded to the Penguins this offseason from the Golden Knights, is denied by the glove of Mrazek off the rush. Smith had a puck
trickle to him on the right side, but he shot it right into the mitt of the Blackhawks goaltender.
</item 64>

<item 65>
Michigan didn't need Jim Harbaugh against Penn State, but Ohio State is a different game (Sporting News, 2023-11-11T21:32:44+00:00)
Michigan took control with the running game. Donovan Edwards ripped off a 22-yard run, and Corum added a 44-yard run to set up a 3-yard TD run. Edwards added a
22-yard TD run on the next drive. The same “Lightning and Lightning” tandem that burned the Nittany Lions last year staked Michigan to a 14-9 halftime lead.

MORE: Michigan got off easy with Harbaugh suspension

Then, the Wolverines took the ball out of quarterback J.J. McCarthy's hand. The Wolverines had 30 rushing attempts and zero passing attempts save a pass to
tight end Colston Loveland that drew a pass interference call. McCarthy finished 7 of 8 passing for 60 yards in what has to be the most conservative
play-calling victory in a top-10 showdown in recent memory. Was this old-school Big Ten football or Big Ten West football in disguise?
</item 65>

<item 66>
Ole Miss vs. Georgia live score, updates, highlights from Week 11 college football game (Sporting News, 2023-11-11T22:23:02+00:00)
End of second quarter: Ole Miss 14, 28

8:39 p.m. INTERCEPTION – Oh how the tables turn. Beck throws his own miscue, which deflects off receivers' hands for an interception by Daijahn Anthony.

Pick going into the locker room! @daijahn5 | ESPN pic.twitter.com/GQfhipcsK7 — Ole Miss Football (@OleMissFB) November 12, 2023

8:34 p.m. INTERCEPTION – Dart misses his target, and it's intercepted! Javon Bullard grabs his second pick in two games. The Dawgs take over at the Rebels'
45-yard line with only a minute remaining in the second quarter.

Get up, 478.
</item 66>

<item 67>
Can Alabama make College Football Playoff? How Texas, Oregon losses could impact Tide's 2023 chances (Sporting News, 2023-12-01T22:23:03+00:00)
No. 8 Alabama (Saturday, 4 p.m., CBS)

No. 1 Georgia vs. No. 8 Alabama (Saturday, 4 p.m., CBS) ACC: No. 4 Florida State vs. No. 14 Louisville (Saturday, 8 p.m., ABC)

No. 4 Florida State vs. No. 14 Louisville (Saturday, 8 p.m., ABC) Big Ten: No. 2 Michigan vs. vs. No. 16 Iowa (Saturday, 8 p.m., FOX)

In what has become an annual tradition, Alabama coach Nick Saban might have to do some politicking to get the Crimson Tide into the CFP conversation even with a
victory against Georgia.

The Bulldogs are 5.5-point favorites against Alabama in the SEC championship game at Mercedes-Benz Stadium in Atlanta, so all of this might be a moot point. Yet
Alabama does have a path back to the CFP if they knock off the top-ranked team in the country.
</item 67>

<item 68>
Michigan sign-stealing scandal winners and losers, from Jim Harbaugh to Tony Petitti (Sporting News, 2023-11-11T22:50:13+00:00)
1 Ohio State is a huge television draw and Petitti has a background in TV with the MLB Network. Petitti went heavy-handed instead, maybe a little too heavy
considering the pending legal response from Michigan.

This no doubt is risky on several fronts. The Big Ten made it clear that they still have not linked Harbaugh to any wrongdoing and that this an institutional
penalty based on the findings. The NCAA also will continue its investigation into the Wolverines. The timing of Friday's announcement also was poor – less than
24 hours before the game against Penn State. Petitti upheld sportsmanship within the conference, but it could lead to a long-term rift with Michigan.

Regardless, Petitti did the right thing.

DECOURCY: Michigan got off easy with Harbaugh suspension

Ohio State-Michigan TV ratings

With or without Harbaugh, The Game will draw ridiculous television ratings.

According to Sports Media Watch, three college football games have drew a Nielsen rating of 5.0 or better this season.
</item 68>

<item 69>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
— If it feels like Sidney Crosby, Kris Letang and Evgeni Malkin have been in Pittsburgh forever, that's because it had. The trio are set to surpass Yankees
legend Derek Jeter, Mariano Rivera and Jorge Posada as the longest-tenured trio of teammates in North American sports history.

Ready for the Big Three to take the ice for their 18th season together.



Sidney Crosby, Evgeni Malkin and Kris Letang are set to surpass the New York Yankees’ Derek Jeter, Mariano Rivera and Jorge Posada as the longest-tenured trio
of teammates in NHL, MLB, NBA and NFL history. pic.twitter.com/bvcWZOw7kO — Pens Inside Scoop (@PensInsideScoop) October 10, 2023

6:45 p.m. — All the buzz has been about Bedard leading up the matchup, but there's a new Penguin on the roster.
</item 69>

<item 70>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
pic.twitter.com/6TWSCfXUlR — Steven Ellis (@SEllisHockey) October 11, 2023

8:47 p.m. — Noel Acciari and Tyler Johnson collide in the neutral zone, and Johnson is left leaking from the bridge of his nose. Initially Acciari is assessed a
double minor for high-sticking, but after reviewing the play, no penalty was killed. The officials deemed that the stick was not above the shoulders, therefore,
no infraction.

8:46 p.m. — The Blackhawks kill off the Kaiser minor. Pittsburgh managed to get three shots on Mrazek, but could not build on its lead.

8:43 p.m. — Karlsson dances by Cole Guttman at the blue line, walks into the slot and lets one rip, but Mrazek stares it down the whole way, making the glove
stop on the Penguins defenseman.
</item 70>

<item 71>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
Erik Karlsson, who won his third Norris Trophy last season, was brought in this summer in a trade with the Sharks. It gives the Penguins a talented duo on the
blue line of Kris Letang and Karlsson, although the two likely won't be paired together.

Actually, this is exactly what we’ve been waiting for. pic.twitter.com/0ZJA4YRs6v — Pittsburgh Penguins (@penguins) October 10, 2023

6:30 p.m. — Connor Bedard is in the house for his NHL debut. It's the most anticipated first game for a rookie since Auston Matthews' debut in 2016.

Blackhawks vs. Penguins start time

Date: Tuesday, Oct. 11

Tuesday, Oct. 11 Time: 8 p.m. ET (7 p.m. CT)

The Blackhawks and Penguins are set for puck drop at 8 p.m. ET, 7 p.m. CT in Chicago.
</item 71>

<item 72>
VAR apology list in Premier League: Updated list of PGMOL apologies for referee mistakes in English football (Sporting News, 2023-09-30T21:27:02+00:00)
Soon after Jones was sent off in the first half, Luis Diaz scored to put Liverpool 1-0 up despite their disadvantage, but the flag went up for offside. Replay
seemed to show that Diaz was onside, but VAR Darren England ended his check without even drawing lines, and the decision stood.

The PGMOL issued a statement after the match stating the goal should have stood.

Manchester United 1-0 Wolves: August 14, 2023

After Onana clattered into Kalajdzic in the box, O'Neil thought a penalty would certainly be awarded. Instead, the Wolves manager received a yellow card on the
sidelines for his protests.

PGMOL's Jonathan Moss did apologise for the mistake after the match, which O'Neil said he appreciated.

Tottenham 2-1 Brighton: April 8, 2023

Chief Refereeing Officer Howard Webb had to give to Brighton an apology after they were denied a penalty in their away trip to Tottenham.
</item 72>

<item 73>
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
</item 73>

<item 74>
Ole Miss vs. Georgia live score, updates, highlights from Week 11 college football game (Sporting News, 2023-11-11T22:23:02+00:00)
7:40 p.m. – The Rebels go for it on 4th and three, but Dart throws it away. They turn the ball over on downs at the UGA 40.

Ole Miss 7, Georgia 7

7:31 p.m. TOUCHDOWN – A quick drive for the Bulldogs, and they're on the board! Beck flicks it to Daijun Edwards for a one-yard touchdown. It's tied up in
Athens with 7:28 on the clock in the first quarter.

7:29 p.m. – Carson Beck tosses to Rara Thomas, who gets a 44-yard gain. The Bulldogs have a first down at Ole Miss's 13.

Ole Miss 7, Georgia 0

7:23 p.m. TOUCHDOWN – Judkins tries again, and it's good! The Rebels get on the board in their first drive of the game with Judkins' 15-yard touchdown run.

7:22 p.m.
</item 74>

<item 75>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
It's clear that Carr and his receivers aren't quite on the same page. As the two-minute warning hits, it will be fourth-and-five for the Saints.

9:24 p.m. — This time, Allen's aggressive decision works, as the Saints get the first down thanks to a 17-yard catch and run by Kamara.

9:23 p.m. — The boos are raining down at the SuperDome, as it's another failed third down for the Saints. However, they are going to go for it on
fourth-and-three.

9:20 p.m. — The Saints defense comes through again for Dennis Allen and Co., forcing the second-straight, three-and-out for the Jaguars. A bad penalty by
Antonio Johnson on the punt gives the Saints extra yards, as he runs into returner Rashid Shaheed. It's a 15-yard penalty, and New Orleans starts at the
Jacksonville 46-yard line.

9:15 p.m.
</item 75>

<item 76>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
Jones then rushes for three yards.

7:45 p.m.: Austin Jones picks up just five on the first-down carry, but on the second-down play, Notre Dame's Benjamin Morris is called for defensive holding on
a pass attempt, giving USC the first down up to the 34.

7:44 p.m.: Zachariah Branch returns the kickoff out to the USC 19.

7:39 p.m. Notre Dame scoring play: The Fighting Irish are on the board first. Sam Hartman drops back and fires a pass to a leaping Gi'Bran Payne, who
back-pedals into the end zone for the 4-yard touchdown. Notre Dame 7, USC 0

7:39 p.m.: Back-to-back runs by Audric Estime pick up eight yards to set up a third-and-2.

7:37 p.m.
</item 76>

<item 77>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
He picks up five yards on successive carries to bring up a third-and-5.

Third quarter

10:05 p.m.: Estime ends the third quarter with an impressive run to the left, hitting the hole and ultimately being brought down at the Notre Dame 21 by Zion
Branch after a gain of 14.

10:04 p.m.: False start backs USC up before the punt. The punt from Eddie Czaplicki is still a good one as it goes out of bounds at the Notre Dame 7 with eight
seconds left in the third quarter.

10:03 p.m.: Notre Dame lets Williams have the 10-yard completion to Jackson on a wide receiver screen, but it will still bring up a Trojan punt.

10:02 p.m.: Notre Dame's defensive line gets to Williams again, this time it's Rylie Mills and Nana Osafo-Mensah bringing Williams down for a loss of eight, and
USC is backed up all the way to a third-and-28.
</item 77>

<item 78>
Dolphins vs. Eagles live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-22T23:28:04+00:00)
That's a pick six, and the Dolphins have tied the game just like that after the no-call.

10:22 p.m. — This looks more obvious than a certain penalty on James Bradberry from February.

Looks like the refs missed another facemask, this one on James Bradberry pic.twitter.com/fYYeWnEWaGhttps://t.co/54oa1jfeHf — Dov Kleiman (@NFL_DovKleiman)
October 23, 2023

10:20 p.m. — James Bradberry appears to get ahold of Cedrick Wilson's face mask on 4th & 3, but no flag flies. The Dolphins turn it over on downs.

10:19 p.m. — Tyreek Hill just can't hang onto what would've been a big-time catch. It's not a fumble, but it is a fourth down for the Dolphins. They'll go for
it.

10:16 p.m.
</item 78>

<item 79>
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
</item 79>

<item 80>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
8:40 p.m. — Fumble! Tevaughn Campbell runs into Agnew on the punt, forcing the Jaguars returner to muff the ball and the Saints recover yet again. Back-to-back
breaks for New Orleans, who takes over possession deep into Jacksonville territory with 3:36 left in the first quarter.

Jamal Agnew was ready to receive the punt but his own teammate came in and just completely took him out.



Some messy football.pic.twitter.com/UxavIZXbZf — Ari Meirov (@MySportsUpdate) October 20, 2023

8:40 p.m. — The Saints can't take advantage of the fumble, as the Jaguars force a three-and-out.

8:37 p.m. — Fumble! On the Jaguars first offensive play after the missed Saints field goal, Kirk loses control of the ball after securing a catch and the Saints
come up with the recovery. It was Paulson Adebo that punched the ball out.
</item 80>

<item 81>
College football odds, lines, schedule for Week 6: Texas, Alabama, Notre Dame among favorites in ranked games (CBSSports.com, 2023-10-01T22:41:50+00:00)
14 North Carolina (-8.5)

Colorado (-5) at Arizona State

No. 2 Michigan (-20) at Minnesota

Purdue at Iowa (-3.5)

Arkansas at No. 16 Ole Miss (-12)

No. 24 Fresno State (-5.5) at Wyoming

Georgia Tech at No. 17 Miami (-18)

No. 15 Oregon State (-9) at Cal

Arizona at No. 9 USC (-22)

Wake Forest at Clemson (-20.5)
</item 81>

<item 82>
Bears vs. Panthers live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-11-09T23:04:33+00:00)
The Bears will punt, giving the Panthers a chance to tie the game or more.

10:46 p.m. — Bagent finds Kmet for a first down and more. Another nice play by Kmet, who has become a trusted target for Bagent in these four starts for the
rookie.

Bears 16, Panthers 13

10:42 p.m. FIELD GOAL — Pineiro's kick is good, and the Panthers now trail by a field goal.

10:41 p.m. — Young's pass to Marshall is incomplete on third down. Marshall was well-defended, but he probably should've had that. It'll be a field goal try for
Carolina.

10:38 p.m. — You have to give some credit to Carolina's offense for converting, as Young finds Tremble for the first down on 4th & 6. The Panthers turn a 1st &
30 into a fresh set of downs.

10:37 p.m.
</item 82>

<item 83>
Michigan didn't need Jim Harbaugh against Penn State, but Ohio State is a different game (Sporting News, 2023-11-11T21:32:44+00:00)
I did this for you, for this university, the president, our AD. We've got the best players, best university, and the best alumni in the country. I love these
guys. These f------ guys right here. These guys right here. These guys did it."

MORE: Sherrone Moore gives tearful interview after Penn State win

Whoa, let's add the FCC standards to the Wolverines' list of potential violations. If Michigan (10-0, 7-0 Big Ten) was not the college football heel heading
into the final two weeks of the regular season, then they are public enemy No. 1 now. It might be “Michigan vs. Everybody,” and everybody has the same question.

Will Harbaugh be on the field before the end of the regular season?
</item 83>

<item 84>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
📺: ESPN, ESPN+ pic.twitter.com/Qsk9Jgfp1c — Pittsburgh Penguins (@penguins) October 10, 2023

#Blackhawks Opening Night lineup vs. Penguins:

Hall-Bedard-Donato

T. Johnson-Reichel-Raddysh

Katchouk-Guttman-Athanasiou

Perry-Dickinson-Foligno



Vlasic-Jones

Korchinski-Murphy

Tinordi-Kaiser



Mrazek

Söderblom



Extras: Entwistle, R. Johnson, Zaitsev — Charlie Roumeliotis (@CRoumeliotis) October 10, 2023

7:50 p.m. — Bedard isn't the only rookie making their debut tonight. Blackhawks defenseman Kevin Korchinski is playing in his first NHL game tonight. Korchinski
was the No.
</item 84>

<item 85>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
A MASSIVE stop for the Saints defense on 4th and inches 😱#JAXvsNO on Prime Video

Also available on #NFLPlus https://t.co/89nUeCngbn pic.twitter.com/hkRxyrs29q — NFL (@NFL) October 20, 2023

10:53 p.m. — Etienne Jr. gets three straight runs, but on third down, he is tackled inches short of a first down. Pederson is electing to keep the offense out
there.

10:50 p.m. — The Saints can't catch a break. The defense stops the Jaguars on third down, but Paulson Adebo is called for pass interference, giving Jacksonville
the automatic first down. The pass looked high, so Adebo felt it was uncatchable, but the officials disagree.

10:47 p.m. — After a promising last drive, Carr and Co. get nothing generated and the drive ends in a three-and-out.
</item 85>

<item 86>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
10:17 p.m. — The Blackhawks are going to their third power play of the night as Matt Nieto is called for hooking just 2:28 into the third.

10:14 p.m. — The third period is a go from Pittsburgh with the Penguins holding onto a one-goal lead.

End of the second period: Penguins 2, Blackhawks 1

9:56 p.m. — Both teams get on the board in the middle frame, but it's the Penguins that remain ahead going into the final period. Bedard looks to be improving
every shift and he picks up his first NHL point on the Donato goal.

9:54 p.m. — An awful line change by the Blackhawks allows Malkin to send Smith on a breakaway, but Mrazek comes up with the stop.

Penguins 2, Blackhawks 1

9:47 p.m. — GOAL!
</item 86>

<item 87>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
Notre Dame 10, USC 3

8:14 p.m.: Make it back-to-back plays as Faison is handed the ball on a reverse, fooling the USC defense, and freeing up space down the right sideline to move
up 16 yards to the UCS 26.

Big gain for @NDFootball with the reverse!



📺: NBC & Peacock pic.twitter.com/WJ2scejhXs — NBC Sports (@NBCSports) October 15, 2023

8:13 p.m.: The Fighting Irish kick off the second quarter with a big play, with Chris Tyree catching a short pass and taking it up the field 16 yards behind a
few blockers to pick up the first down and move up to the Notre Dame 42.

First quarter

8:09 p.m.: Jeremiyah Love loses a yard, but Hartman helps pick it back up and more with a completion out to Jordan Faison to pick up seven.
</item 87>

<item 88>
Michigan sign-stealing scandal winners and losers, from Jim Harbaugh to Tony Petitti (Sporting News, 2023-11-11T22:50:13+00:00)
Will the Harbaugh-Petitti battle lead to an unsettling end for Michigan? President Santa Ono and athletic director Warde Manuel have voiced their support for
Harbaugh, but that has been more about due process than admitting to any wrongdoing.

It has thrust the Wolverines – a talented team led by J.J. McCarthy, Blake Corum and a defense that allows 7.5 points per game – into a villain role, complete
with visits from Ric Flair. That only works when you are winning. One loss, and all this could unravel, and the Terps and Buckeyes still remain on the schedule.

Will a national championship outweigh the stain on their reputation? The answer is almost always yes for the fans, but the program might feel a different
long-term result.
</item 88>

<item 89>
Michigan conquers Ohio State again, but the story is far from over for 2023 Wolverines (Sporting News, 2023-11-25T23:20:56+00:00)
Marvin Harrison Jr. had five catches for 118 yards and a TD, but Michigan ran seven minutes off the clock after that with a field goal. That will be the other
point of criticism for Day and defensive coordinator Jim Knowles.

MORE: Will Texas A&M pursue Ryan Day?

Ohio State had one minute to score in the end, but Michigan safety Rod Moore, a Clayton, Ohio, product, came up with the game-sealing interception in yet
another recurring theme from the 1990s.

The Wolverines aren't just winning this game now. They expect to win this game. Just like last year, McCarthy and Corum took turns repeating the famous Kobe
Bryant mantra in the post-game press conference.

"The job is not finished," McCarthy said. "We've been here before."

"We've been going through things all year, so we know how to stick together and play for each other and always have our brother's back," Corum said.
</item 89>

<item 90>
Ole Miss vs. Georgia live score, updates, highlights from Week 11 college football game (Sporting News, 2023-11-11T22:23:02+00:00)
What channel is Ole Miss vs. Georgia on today?

TV channel : ESPN

: ESPN Live stream: ESPN App, Fubo

Ole Miss vs. Georgia will be televised on ESPN with the trio of Chris Fowler, Kirk Herbstreit and Holly Rowe on the call.

Streaming will be available through the ESPN app or Fubo, which offers a free trial.

MORE: Who are the top four teams in the College Football Playoff rankings?

Ole Miss vs. Georgia start time

Date : Saturday, Nov. 11

: Saturday, Nov. 11 Kickoff: 7 p.m. ET

The final game of the season in Sanford Stadium takes place Saturday, Nov. 11. Kickoff between the hedges will be at 7 p.m. ET.
</item 90>

<item 91>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
veterans. The numbers stack up pretty evenly across various distance cutoffs. Based on these numbers, there’s no statistical indication rookies are less
effective in the postseason.

“Playoff teams have a different aura, different feel in the locker room,” a veteran evaluator said. “Percentages are one thing, but who is the guy who trots out
there to try the game-winner? It’s a different pressure shooting free throws up by 20, down by 20, than in that type of situation.”

Advertisement

Fans might recall rookie kickers missing playoff kicks: Rodrigo Blankenship with the Colts in 2020, Harrison Butker with the Chiefs in 2017, Nate Kaeding with
the Chargers in 2005. But the NFL has seen plenty of rookies kick effectively in the postseason as well. Evan McPherson made all 14 postseason tries with the
2021 Super Bowl Bengals. The 2017 Eagles won a Super Bowl with rookie Jake Elliott performing well.
</item 91>

<item 92>
Colorado vs. UCLA live score, updates, highlights from Week 9 college football game (Sporting News, 2023-10-28T22:08:03+00:00)
It didn't help that the Colorado running game was absent in the second half. Sanders handed the ball off only four times through the final two quarters, with
the first one coming halfway into the final frame; the Buffaloes scored their only touchdown on that drive. They finished with 38 rushing yards, the lowest in a
game this season.

Safety Shilo Sanders missed much of the game after being ejected late in the first half for targeting, but Travis Hunter shined in his second game back on the
field after injury. He recorded the game's two picks.

Colorado's quest for bowl eligibility continues after dropping to 4-4. Two of the Buffs' final four opponents -- Oregon State and Utah, are ranked.

MORE: Watch Colorado vs. UCLA live with Fubo (free trial)

The Sporting News tracked highlights and updates from the Colorado-UCLA game.

Colorado vs.
</item 92>

<item 93>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
Erik Karlsson with the moves 👀#LetsGoPens | #NHLFaceoff pic.twitter.com/GCWVIGnAS2 — Hockey Daily 365 l NHL Highlights & News (@HockeyDaily365) October 11, 2023

8:41 p.m. — Pittsburgh heads to its first power play of the game, as Wyatt Kaiser trips up Malkin in the neutral zone. This will be the first time seeing Erik
Karlsson running the power play for the Penguins, taking Letang's place on the top unit with Crosby, Malkin, Guentzel and Rickard Rakell.

8:36 p.m. — Evgeni Malkin makes a beautiful saucer pass to Jake Guentzel cutting the net, but the Penguins winger could not elevate the puck over the shoulder
of Mrazek. At the other end, Taylor Raddysh took a feed from behind the net, but put it right in the midsection of Jarry.

8:34 p.m.
</item 93>

<item 94>
Ole Miss vs. Georgia live score, updates, highlights from Week 11 college football game (Sporting News, 2023-11-11T22:23:02+00:00)
Unfortunately for Rebels, injury continues to plague them after Micah Pettus, the team's top lineman, was ruled out with a broken foot bone he sustained during
practice. Quarterback Jaxson Dart left the game at the end of the third quarter after a hit from two Georgia defenders. He held his collarbone as he entered the
injury tent. He was taken back to the locker room for further examination and did not return to the game, leaving it in the hands of Spencer Sanders. Before his
exit, Dart passed for 112 yards and one interception. Sanders finished it up with 61 yards on four completions. For the Dawgs, Carson Beck finished with 306
yards, two touchdowns and one interception. It's the fourth game this season with over 300 yards and at least two touchdowns. In its trip to the SEC
Championship for the third-straight year, Georgia will face Alabama, who it lost to in 2021.
</item 94>

<item 95>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
Public reprimands/fines are common penalties under B1G sportsmanship policy. — Adam Rittenberg (@ESPNRittenberg) November 9, 2023

Michigan's 10-page letter to Big Ten released

Yahoo Sports' Dan Wetzel posted Michigan's full 10-page letter to the Big Ten on X (formerly Twitter). The letter outlines Michigan's belief that the Big Ten
would be acting too hastily in suspending Harbaugh or levying any punishment toward Michigan before the completion of a full NCAA investigation.

In the letter, Michigan said the university has not had the chance to review all the evidence and respond, which oversteps the due process allowed for Michigan.
It said Pettiti should not have unilateral authority to punish violations without first having a completed investigation and then a response from the Compliance
and Reinstatement Committee, which would recommend penalties for rules violations.
</item 95>

<item 96>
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
</item 96>

<item 97>
Ole Miss vs. Georgia live score, updates, highlights from Week 11 college football game (Sporting News, 2023-11-11T22:23:02+00:00)
TOUCHDOWN – Still, there's no stopping the Dawgs. Andrew Paul runs in a 4-yard touchdown to further add to Georgia's lead, which now stands at 52-14. Four
minutes and 12 seconds remain on the clock.

Ole Miss 17, Georgia 45

8:05 p.m. FIELD GOAL – Caden Davis knocks in a 29-yard field goal to add three more points. The Rebels still trail Georgia heavily.

9:59 p.m. – Dayton Wade, are you kidding?! The receiver makes an incredible one-handed catch on the five-yard pass from Sanders. You'll have to see this one to
believe it.

Ole Miss 14, Georgia 45

9:50 p.m. TOUCHDOWN – Brock Bowers is back! Beck finds the tight end on a 8-yard pass for his first touchdown since Oct. 7.
</item 97>

<item 98>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
Petr Mrazek with a nifty glove stop on Reilly Smith#Blackhawks | #NHLFaceoff pic.twitter.com/AkE9PEgRrZ — Hockey Daily 365 l NHL Highlights & News
(@HockeyDaily365) October 11, 2023

9:21 p.m. — Pittsburgh kills off the Carter minor. Chicago made it fairly easy on that power play, putting just one shot on net and spending a majority of the
man advantage passing around the perimeter.

9:19 p.m. — Jeff Carter gives the Blackhawks an early power play, as the Penguins veteran is called for holding the stick of Korchinski. Chicago gets its second
crack on the man advantage.

9:15 p.m. — Puck is down for the second period in Pittsburgh.

End of the first period: Penguins 1, Blackhawks 0

8:56 p.m. — The first 20 minutes features tons of shot attempts, but Rust's tally is the only one on the scoreboard.
</item 98>

<item 99>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
The Saints get the ball to start the half, in desperate need of generating anything on offense.

End of first half: Jaguars 17, Saints 6

9:44 p.m. — Carr fumbles the ball, it's recovered by one of his lineman, and that's how the first half ends. A fitting end for the Saints, who could get nothing
going on offense, leaving the field to boos from the New Orleans fans.

Jaguars 17, Saints 6

9:42 p.m. — Field goal! McManus sinks his first attempt of the night, extending the Jaguars lead to 11 with just 32 seconds left in the half. Pederson's
aggression pays off, as the fake punt leads to three points.

9:41 p.m. — Call reversed! After review, the officials deem the ball hit the ground as Lattimore was trying to make the completion, ruling the play an
incomplete pass rather than an interception.
</item 99>

<item 100>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
— Chicago kills off the delay of game penalty, so it's back to even strength. For all the star power on the top unit, the Pittsburgh power play has not been as
crisp as expected.

Penguins 2, Blackhawks 0

9:42 p.m. — GOAL! Crosby's goal stands, as the official determine the play was onside. A great cycle from Pittsburgh results in the captain putting home his
first of the year with 8:04 to go. With the unsuccessful challenge, the Blackhawks are hit with a delay of game penalty, so the Penguins get the goal and a
power play.

JUST CROSBY DOING HIS THING 💥 pic.twitter.com/AN0gLjd2lY — B/R Open Ice (@BR_OpenIce) October 11, 2023

9:39 p.m. — The Penguins may have doubled their lead, as Crosby sends a loose puck into the wide open net for the score off a give-and-go with Guentzel.
</item 100>
=== END ITEM id=a9d6d5caaa9e66e1 ===
